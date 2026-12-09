"""Part B2: QLoRA instruction fine-tuning of the base model with TRL's SFTTrainer.

The base model is loaded in 4-bit NF4 and frozen; only the LoRA adapter (Adapter B from the assignment) is
trained and saved. The base weights are never written to the project.
"""

from __future__ import annotations

import csv
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, prepare_model_for_kbit_training
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, set_seed
from trl import SFTConfig, SFTTrainer

from src import config, modeling
from src import hf_runtime

GIB = 2**30


# --------------------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class AdapterConfig:
    """Adapter B (balanced) from the assignment. Do not change these values to make training fit."""

    name: str = "B"
    r: int = 16
    lora_alpha: int = 32
    target_modules: tuple[str, ...] = ("q_proj", "v_proj")
    lora_dropout: float = 0.05
    bias: str = "none"

    def to_lora_config(self) -> LoraConfig:
        return LoraConfig(
            r=self.r, lora_alpha=self.lora_alpha, target_modules=list(self.target_modules),
            lora_dropout=self.lora_dropout, bias=self.bias, task_type="CAUSAL_LM",
        )


@dataclass(frozen=True)
class TrainingSettings:
    """Conservative starting configuration for a 12 GiB laptop GPU and a ~113-example dataset."""

    seed: int = config.TRAINING_SEED
    num_train_epochs: float = 3.0
    per_device_train_batch_size: int = 4
    per_device_eval_batch_size: int = 4
    gradient_accumulation_steps: int = 4
    learning_rate: float = 2e-4
    lr_scheduler_type: str = "cosine"
    warmup_steps: float = 0.1  # a float below 1 is a fraction of the total optimizer steps
    weight_decay: float = 0.0
    max_grad_norm: float = 0.3
    optim: str = "paged_adamw_8bit"
    max_length: int = 512
    gradient_checkpointing: bool = True
    logging_steps: int = 1

    @property
    def effective_batch_size(self) -> int:
        return self.per_device_train_batch_size * self.gradient_accumulation_steps


def choose_compute_dtype() -> tuple[torch.dtype, str]:
    """bfloat16 when the GPU supports it, otherwise float16 (documented alternative)."""
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return torch.bfloat16, "bfloat16 (supported by this GPU)"
    return torch.float16, "float16 (bfloat16 is not supported by this GPU, documented fallback)"


def make_bnb_config(compute_dtype: torch.dtype) -> BitsAndBytesConfig:
    """4-bit NF4 with double quantization, as specified."""
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )


# --------------------------------------------------------------------------------------
# Module inspection (never assume projection names)
# --------------------------------------------------------------------------------------
def inspect_modules(model, adapter: AdapterConfig) -> dict:
    """List the linear layers by leaf name and size the LoRA adapter that the targets would create."""
    by_suffix: dict[str, list[tuple[int, int]]] = {}
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear):
            by_suffix.setdefault(name.rsplit(".", 1)[-1], []).append((module.in_features, module.out_features))
    missing = [t for t in adapter.target_modules if t not in by_suffix]
    targets, total = {}, 0
    for target in adapter.target_modules:
        shapes = by_suffix.get(target, [])
        lora_params = sum(adapter.r * (i + o) for i, o in shapes)  # A: r x in, B: out x r
        total += lora_params
        targets[target] = {
            "modules": len(shapes), "shapes_in_out": sorted({s for s in shapes}), "lora_parameters": lora_params,
        }
    return {
        "linear_module_names": {k: len(v) for k, v in sorted(by_suffix.items())},
        "targets": targets,
        "missing_targets": missing,
        "expected_lora_parameters": total,
    }


def inspect_architecture_without_weights(model_id: str, adapter: AdapterConfig) -> dict:
    """Inspect module names on the meta device: needs only config.json, allocates no memory."""
    cfg = hf_runtime.hf_load(AutoConfig.from_pretrained, model_id)
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(cfg)
    report = inspect_modules(model, adapter)
    report.update(
        architecture=type(model).__name__, model_type=cfg.model_type, layers=cfg.num_hidden_layers,
        hidden_size=cfg.hidden_size, attention_heads=cfg.num_attention_heads, key_value_heads=cfg.num_key_value_heads,
        total_parameters=sum(p.numel() for p in model.parameters()),  # tied tensors counted once
    )
    return report


# --------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------
def load_pairs(path: Path) -> list[dict]:
    """Read a JSONL file of {"instruction", "response"} rows."""
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    for row in rows:
        if set(row) != {"instruction", "response"}:
            raise ValueError(f"unexpected keys in {path}: {sorted(row)}")
    return rows


def to_conversation(pair: dict) -> list[dict]:
    """One pair as a chat: a user turn followed by the assistant turn."""
    return [{"role": "user", "content": pair["instruction"]}, {"role": "assistant", "content": pair["response"]}]


def encode_pair(tokenizer, pair: dict) -> dict:
    """Token ids and labels for one pair; the loss is computed on the assistant reply and its end token only.

    The text comes from the model's chat template (without the template's default system turn, so training
    matches the prompts used for the baseline and for evaluation). The trailing newline the template adds
    after `<|im_end|>` is not trained on.
    """
    prompt = modeling.render_prompt(tokenizer, pair["instruction"])
    full = modeling.render_conversation(tokenizer, pair["instruction"], pair["response"])
    if not full.startswith(prompt):
        raise ValueError("the chat template does not render the prompt as a prefix of the conversation")
    completion = full[len(prompt):].rstrip("\n")
    prompt_ids = tokenizer(prompt, add_special_tokens=False).input_ids
    completion_ids = tokenizer(completion, add_special_tokens=False).input_ids
    return {
        "input_ids": prompt_ids + completion_ids,
        "labels": [-100] * len(prompt_ids) + completion_ids,
        "_prompt": prompt, "_completion": completion, "_full": full,
    }


def build_dataset(pairs: list[dict], tokenizer) -> tuple[Dataset, list[dict]]:
    """Tokenised dataset (input_ids, labels) plus the encoded rows kept for validation."""
    encoded = [encode_pair(tokenizer, p) for p in pairs]
    dataset = Dataset.from_list([{"input_ids": e["input_ids"], "labels": e["labels"]} for e in encoded])
    return dataset, encoded


def validate_encoding(tokenizer, pairs: list[dict], encoded: list[dict], max_length: int) -> dict:
    """Check the training format on every example, not on a sample."""
    eos = tokenizer.eos_token
    n = len(pairs)
    template_ok = sum(1 for e in encoded if e["_full"] == e["_prompt"] + e["_completion"] + "\n")
    joint_ok = sum(
        1 for e in encoded
        if tokenizer(e["_prompt"] + e["_completion"], add_special_tokens=False).input_ids == e["input_ids"]
    )
    eos_ok = sum(1 for e in encoded if e["_completion"].endswith(eos) and e["input_ids"][-1] == tokenizer.eos_token_id)
    answer_ok = sum(
        1 for p, e in zip(pairs, encoded) if e["_completion"] == p["response"] + eos
    )
    lengths = [len(e["input_ids"]) for e in encoded]
    loss_tokens = [sum(1 for x in e["labels"] if x != -100) for e in encoded]
    no_system = sum(1 for e in encoded if "<|im_start|>system" not in e["_full"])
    return {
        "examples": n,
        "chat_template_rendering_matches": f"{template_ok}/{n}",
        "no_system_turn": f"{no_system}/{n}",
        "joint_tokenisation_equals_separate": f"{joint_ok}/{n}",
        "reply_ends_with_eos_token": f"{eos_ok}/{n}",
        "trained_reply_equals_response_plus_eos": f"{answer_ok}/{n}",
        "truncated_by_max_length": sum(1 for x in lengths if x > max_length),
        "max_length": max_length,
        "sequence_tokens": {"mean": round(sum(lengths) / n, 1), "max": max(lengths), "min": min(lengths)},
        "loss_tokens_per_example_mean": round(sum(loss_tokens) / n, 1),
        "loss_token_share": round(sum(loss_tokens) / sum(lengths), 3),
        "eos_token": eos,
        "pad_token": tokenizer.pad_token,
        "passes": all(count == n for count in (template_ok, no_system, joint_ok, eos_ok, answer_ok))
        and all(x <= max_length for x in lengths),
    }


# --------------------------------------------------------------------------------------
# Model, trainer and run
# --------------------------------------------------------------------------------------
def load_quantized_model(model_id: str, bnb_config: BitsAndBytesConfig, compute_dtype: torch.dtype):
    """Load the base model in 4-bit onto the GPU. `use_kernels=False` avoids Hub downloads at load time."""
    model = hf_runtime.hf_load(
        AutoModelForCausalLM.from_pretrained,
        model_id,
        quantization_config=bnb_config,
        dtype=compute_dtype,
        device_map={"": 0},
        use_kernels=False
    )
    model.config.use_cache = False  # incompatible with gradient checkpointing
    return model


def make_sft_config(settings: TrainingSettings, compute_dtype: torch.dtype, output_dir: Path) -> SFTConfig:
    return SFTConfig(
        output_dir=str(output_dir),
        seed=settings.seed,
        data_seed=settings.seed,
        num_train_epochs=settings.num_train_epochs,
        per_device_train_batch_size=settings.per_device_train_batch_size,
        per_device_eval_batch_size=settings.per_device_eval_batch_size,
        gradient_accumulation_steps=settings.gradient_accumulation_steps,
        learning_rate=settings.learning_rate,
        lr_scheduler_type=settings.lr_scheduler_type,
        warmup_steps=settings.warmup_steps,
        weight_decay=settings.weight_decay,
        max_grad_norm=settings.max_grad_norm,
        optim=settings.optim,
        bf16=compute_dtype == torch.bfloat16,
        fp16=compute_dtype == torch.float16,
        gradient_checkpointing=settings.gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        max_length=settings.max_length,
        packing=False,
        logging_steps=settings.logging_steps,
        eval_strategy="epoch",
        save_strategy="no",  # the adapter is saved explicitly after training
        report_to="none",
        disable_tqdm=True,
        dataloader_num_workers=0,
    )


def _gib(value: int) -> float:
    return round(value / GIB, 3)


def _history_rows(log_history: list[dict]) -> list[dict]:
    """Training and evaluation log rows; an evaluation repeated at the same step (the final one) is kept once."""
    keys = ["step", "epoch", "loss", "grad_norm", "learning_rate", "eval_loss", "eval_runtime", "mean_token_accuracy",
            "eval_mean_token_accuracy"]
    rows, seen_eval_steps = [], set()
    for entry in log_history:
        if "eval_loss" in entry:
            if entry["step"] in seen_eval_steps:
                continue
            seen_eval_steps.add(entry["step"])
        if "loss" in entry or "eval_loss" in entry:
            rows.append({k: entry.get(k) for k in keys})
    return rows


def write_training_log(rows: list[dict], path: Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def verify_saved_adapter(adapter_dir: Path, adapter: AdapterConfig, expected_parameters: int) -> dict:
    """Confirm the saved directory holds only the adapter (no base weights) and matches the configuration."""
    from safetensors import safe_open

    files = {p.name: p.stat().st_size for p in Path(adapter_dir).iterdir() if p.is_file()}
    saved = json.loads((Path(adapter_dir) / "adapter_config.json").read_text(encoding="utf-8"))
    with safe_open(str(Path(adapter_dir) / "adapter_model.safetensors"), framework="pt") as handle:
        keys = list(handle.keys())
        parameters = sum(math.prod(handle.get_slice(k).get_shape()) for k in keys)
        dtypes = sorted({str(handle.get_tensor(k).dtype) for k in keys[:4]})
    return {
        "files": files,
        "total_size_mib": round(sum(files.values()) / 2**20, 2),
        "r": saved["r"], "lora_alpha": saved["lora_alpha"], "target_modules": sorted(saved["target_modules"]),
        "lora_dropout": saved["lora_dropout"], "bias": saved["bias"],
        "base_model_name_or_path": saved["base_model_name_or_path"],
        "tensors": len(keys), "tensor_parameters": parameters, "expected_parameters": expected_parameters,
        "tensor_dtypes_sample": dtypes,
        "matches_adapter_b": (
            saved["r"] == adapter.r and saved["lora_alpha"] == adapter.lora_alpha
            and sorted(saved["target_modules"]) == sorted(adapter.target_modules)
            and saved["lora_dropout"] == adapter.lora_dropout and saved["bias"] == adapter.bias
            and parameters == expected_parameters
        ),
        "contains_base_weights": any(size > 100 * 2**20 for size in files.values()),
    }


def run_training(
    adapter: AdapterConfig, settings: TrainingSettings, train_path: Path, eval_path: Path,
    adapter_dir: Path, report_path: Path, log_path: Path, model_id: str = config.BASE_MODEL_ID,
) -> dict:
    """Fine-tune, record metrics, save only the adapter, and return (and write) a report of what was measured."""
    set_seed(settings.seed)
    compute_dtype, dtype_note = choose_compute_dtype()
    tokenizer = hf_runtime.hf_load(AutoTokenizer.from_pretrained, model_id)
    train_pairs, eval_pairs = load_pairs(train_path), load_pairs(eval_path)
    train_ds, train_enc = build_dataset(train_pairs, tokenizer)
    eval_ds, eval_enc = build_dataset(eval_pairs, tokenizer)
    data_checks = {
        "train": validate_encoding(tokenizer, train_pairs, train_enc, settings.max_length),
        "eval": validate_encoding(tokenizer, eval_pairs, eval_enc, settings.max_length),
    }
    if not all(c["passes"] for c in data_checks.values()):
        raise RuntimeError(f"training data failed validation: {data_checks}")

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    load_start = time.perf_counter()
    model = load_quantized_model(model_id, make_bnb_config(compute_dtype), compute_dtype)
    load_seconds = time.perf_counter() - load_start
    footprint_gib = round(model.get_memory_footprint() / GIB, 3)
    peak_load_gib = _gib(torch.cuda.max_memory_allocated())
    module_report = inspect_modules(model, adapter)
    if module_report["missing_targets"]:
        raise RuntimeError(f"target modules not found in the loaded model: {module_report['missing_targets']}")

    model = prepare_model_for_kbit_training(
        model, use_gradient_checkpointing=settings.gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )
    trainer = SFTTrainer(
        model=model, args=make_sft_config(settings, compute_dtype, config.FINE_TUNED_DIR / "_trainer"),
        train_dataset=train_ds, eval_dataset=eval_ds, processing_class=tokenizer, peft_config=adapter.to_lora_config(),
    )
    trainable = sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)
    base_parameters = inspect_architecture_without_weights(model_id, adapter)["total_parameters"]  # true count, unpacked
    if trainable != module_report["expected_lora_parameters"]:
        raise RuntimeError(
            f"trainable parameters {trainable} differ from the {module_report['expected_lora_parameters']} "
            "expected for the target modules"
        )

    initial_eval = trainer.evaluate()  # step 0: the adapter is still an identity, so this is the base model's loss
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    train_output = trainer.train()
    torch.cuda.synchronize()
    train_seconds = time.perf_counter() - start
    peak_allocated, peak_reserved = torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()
    final_eval = trainer.evaluate()

    adapter_dir = Path(adapter_dir)
    adapter_dir.mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(str(adapter_dir))
    saved = verify_saved_adapter(adapter_dir, adapter, module_report["expected_lora_parameters"])

    history = _history_rows(trainer.state.log_history)
    train_tokens = sum(len(e["input_ids"]) for e in train_enc)
    steps = trainer.state.global_step
    report = {
        "model_id": model_id, "revision": modeling.resolve_revision(model_id),
        "adapter": asdict(adapter), "settings": asdict(settings),
        "effective_batch_size": settings.effective_batch_size,
        "compute_dtype": str(compute_dtype), "compute_dtype_note": dtype_note,
        "quantization": {"load_in_4bit": True, "bnb_4bit_quant_type": "nf4", "bnb_4bit_use_double_quant": True,
                         "bnb_4bit_compute_dtype": str(compute_dtype)},
        "data_checks": data_checks, "module_inspection": module_report,
        "trainable_parameters": trainable, "base_model_parameters": base_parameters,
        "trainable_percent": round(100 * trainable / base_parameters, 4),
        "optimizer_steps": steps, "steps_per_epoch": round(steps / settings.num_train_epochs, 2),
        "train_examples": len(train_ds), "eval_examples": len(eval_ds),
        "train_tokens_per_epoch": train_tokens,
        "model_load_seconds": round(load_seconds, 1), "quantized_model_footprint_gib": footprint_gib,
        "peak_allocated_gib_during_load": peak_load_gib,
        "training_seconds": round(train_seconds, 1),
        "training_seconds_excluding_eval": round(
            train_seconds - sum(e["eval_runtime"] or 0 for e in history if e.get("eval_loss") is not None
                                and e["step"] != 0), 1),
        "tokens_per_second": round(train_tokens * settings.num_train_epochs / train_seconds, 1),
        "peak_allocated_gib_during_training": _gib(peak_allocated),
        "peak_reserved_gib_during_training": _gib(peak_reserved),
        "gpu": torch.cuda.get_device_name(0), "gpu_total_gib": _gib(torch.cuda.get_device_properties(0).total_memory),
        "initial_eval_loss": initial_eval["eval_loss"], "final_eval_loss": final_eval["eval_loss"],
        "final_train_loss_reported": train_output.training_loss,
        "history": history, "saved_adapter": saved,
        "adapter_dir": str(config.relative(adapter_dir)),
    }
    write_training_log(history, log_path)
    Path(report_path).parent.mkdir(parents=True, exist_ok=True)
    Path(report_path).write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    return report
