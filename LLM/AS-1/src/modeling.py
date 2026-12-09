"""Model loading, architecture inspection, prompt rendering and timed text generation.

Used by Part A Step 2 (baseline) and reused by Part B3 (adapter evaluation) and Part C (inference
benchmarks), so every stage measures generation the same way.
"""

from __future__ import annotations

import json
import re
import statistics
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch
from src import hf_runtime
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

GIB = 2**30
# ChatML system block that the Qwen chat template inserts when the caller supplies no system message.
_TEMPLATE_DEFAULT_SYSTEM = re.compile(r"^<\|im_start\|>system\n.*?<\|im_end\|>\n", re.DOTALL)


# --------------------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------------------
def resolve_revision(model_id: str) -> str | None:
    """Commit hash of the locally cached snapshot (the folder name inside the Hugging Face cache)."""
    try:
        return Path(snapshot_download(model_id, local_files_only=True)).name
    except Exception:
        return None


def load_tokenizer(model_id: str):
    """Load tokenizer with automatic online/offline fallback."""
    return hf_runtime.hf_load(
        AutoTokenizer.from_pretrained,
        model_id
    )


def load_model_bf16(model_id: str, device: str = "cuda:0"):
    """Load a causal LM in bfloat16 straight onto the GPU; weights are cached outside the project.

    `use_kernels=False` keeps stock PyTorch layers: Transformers 5.x would otherwise fetch precompiled
    kernels from the Hub at load time, which breaks offline use, runs downloaded code and would change
    what the benchmarks measure. Use the same setting for every model compared in Part C.
    """
    model = hf_runtime.hf_load(
        AutoModelForCausalLM.from_pretrained, 
        model_id, dtype=torch.bfloat16,
        device_map={"": device},
        use_kernels=False
)
    model.eval()
    return model


# --------------------------------------------------------------------------------------
# Architecture report
# --------------------------------------------------------------------------------------
def architecture_report(model, tokenizer, model_id: str) -> dict:
    """Parameter counts and structure measured from the loaded model (not copied from a model card)."""
    cfg = model.config
    unique_params = list(model.parameters())  # tied tensors appear once
    total = sum(p.numel() for p in unique_params)
    layers = model.model.layers
    input_embeddings, output_head = model.get_input_embeddings(), model.get_output_embeddings()
    dtype_params: Counter = Counter()
    for p in unique_params:
        dtype_params[str(p.dtype)] += p.numel()
    first_layer_linears = {
        name: tuple(module.weight.shape)
        for name, module in layers[0].named_modules()
        if isinstance(module, torch.nn.Linear)
    }
    head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    return {
        "model_id": model_id,
        "revision": resolve_revision(model_id),
        "architecture_class": type(model).__name__,
        "model_type": cfg.model_type,
        "total_parameters": total,
        "trainable_parameters_before_peft": sum(p.numel() for p in unique_params if p.requires_grad),
        "embedding_parameters": input_embeddings.weight.numel(),
        "decoder_layer_parameters": sum(p.numel() for p in layers.parameters()),
        "decoder_layers": len(layers),
        "decoder_layers_in_config": cfg.num_hidden_layers,
        "hidden_size": cfg.hidden_size,
        "intermediate_size": cfg.intermediate_size,
        "attention_heads": cfg.num_attention_heads,
        "key_value_heads": cfg.num_key_value_heads,
        "head_dim": head_dim,
        "vocab_size_config": cfg.vocab_size,
        "vocab_size_lm_head_output": output_head.weight.shape[0],
        "tokenizer_length": len(tokenizer),
        "tie_word_embeddings": bool(cfg.tie_word_embeddings),
        "lm_head_shares_embedding_tensor": output_head.weight.data_ptr() == input_embeddings.weight.data_ptr(),
        "max_position_embeddings": cfg.max_position_embeddings,
        "attention_implementation": getattr(cfg, "_attn_implementation", None),
        "parameters_by_dtype": dict(dtype_params),
        "linear_modules_in_first_layer": {name: list(shape) for name, shape in first_layer_linears.items()},
    }


def verify_bf16(model) -> dict:
    """Confirm every parameter and buffer really is bfloat16 and sits on the GPU."""
    param_dtypes = Counter(str(p.dtype) for p in model.parameters())
    buffer_dtypes = Counter(str(b.dtype) for b in model.buffers())
    devices = {str(p.device) for p in model.parameters()}
    return {
        "parameter_dtypes": dict(param_dtypes),
        "buffer_dtypes": dict(buffer_dtypes),
        "devices": sorted(devices),
        "all_parameters_bf16": set(param_dtypes) == {"torch.bfloat16"},
        "model_dtype": str(model.dtype),
    }


# --------------------------------------------------------------------------------------
# Prompt rendering
# --------------------------------------------------------------------------------------
def render_prompt(tokenizer, user_prompt: str, system_prompt: str | None = None) -> str:
    """Render one user turn with the model's chat template.

    With `system_prompt=None` the result contains no system turn: the Qwen template would otherwise
    insert its own default system sentence, which would violate the assignment's no-system-prompt rule.
    """
    messages = [{"role": "user", "content": user_prompt}]
    if system_prompt is not None:
        messages.insert(0, {"role": "system", "content": system_prompt})
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    if system_prompt is None:
        text = _TEMPLATE_DEFAULT_SYSTEM.sub("", text, count=1)
        if "<|im_start|>system" in text:
            raise ValueError("A system turn is still present after removing the template default")
    return text


def render_conversation(tokenizer, user_prompt: str, assistant_reply: str) -> str:
    """Render one complete user/assistant exchange with the chat template, without the default system turn.

    The result starts with exactly `render_prompt(tokenizer, user_prompt)`, so training and inference
    see the same prompt.
    """
    messages = [{"role": "user", "content": user_prompt}, {"role": "assistant", "content": assistant_reply}]
    text = tokenizer.apply_chat_template(messages, tokenize=False)
    return _TEMPLATE_DEFAULT_SYSTEM.sub("", text, count=1)


def rendering_comparison(tokenizer, user_prompt: str) -> dict:
    """Both renderings of one prompt, to show what the chat template does by default."""
    default = tokenizer.apply_chat_template(
        [{"role": "user", "content": user_prompt}], tokenize=False, add_generation_prompt=True
    )
    used = render_prompt(tokenizer, user_prompt)
    return {
        "template_default": default,
        "used_without_system": used,
        "template_injects_system": "<|im_start|>system" in default,
        "template_default_tokens": len(tokenizer(default, add_special_tokens=False).input_ids),
        "used_tokens": len(tokenizer(used, add_special_tokens=False).input_ids),
    }


# --------------------------------------------------------------------------------------
# Generation
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class GenerationSettings:
    """Decoding settings. Defaults give plain greedy decoding with no repetition penalty."""

    max_new_tokens: int = 300
    do_sample: bool = False
    num_beams: int = 1
    temperature: float = 1.0
    top_k: int = 50
    top_p: float = 1.0
    repetition_penalty: float = 1.0

    def to_generation_config(self, model, tokenizer) -> GenerationConfig:
        """Build a complete GenerationConfig from scratch so the model's sampling defaults never leak in."""
        eos = model.generation_config.eos_token_id
        return GenerationConfig(
            max_new_tokens=self.max_new_tokens,
            do_sample=self.do_sample,
            num_beams=self.num_beams,
            temperature=self.temperature,
            top_k=self.top_k,
            top_p=self.top_p,
            repetition_penalty=self.repetition_penalty,
            eos_token_id=eos,
            pad_token_id=tokenizer.pad_token_id,
        )


@dataclass
class GenerationResult:
    """One generation with the measurements the assignment asks for."""

    response: str
    input_tokens: int
    output_tokens: int  # includes the end-of-sequence token when the model emitted one
    generation_time_s: float
    tokens_per_second: float
    finish_reason: str  # "eos" (model finished) or "length" (hit max_new_tokens)
    peak_allocated_gib: float
    rendered_prompt: str = ""
    settings: dict = field(default_factory=dict)


def _eos_ids(model) -> set[int]:
    eos = model.generation_config.eos_token_id
    return set(eos) if isinstance(eos, (list, tuple)) else {eos}


def generate_text(
    model,
    tokenizer,
    user_prompt: str,
    settings: GenerationSettings | None = None,
    system_prompt: str | None = None,
    **generate_kwargs,
) -> GenerationResult:
    """Generate a reply to one user prompt and measure tokens, time, throughput and peak VRAM.

    Extra keyword arguments (for example `assistant_model` for speculative decoding) go to `generate`.
    Time covers `model.generate` only, with the GPU synchronised before and after.
    """
    settings = settings or GenerationSettings()
    rendered = render_prompt(tokenizer, user_prompt, system_prompt)
    inputs = tokenizer(rendered, return_tensors="pt", add_special_tokens=False).to(model.device)
    config = settings.to_generation_config(model, tokenizer)
    on_gpu = model.device.type == "cuda"
    if on_gpu:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    with torch.inference_mode():
        output = model.generate(**inputs, generation_config=config, **generate_kwargs)
    if on_gpu:
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    new_ids = output[0, inputs["input_ids"].shape[1]:]
    finished = bool(len(new_ids)) and new_ids[-1].item() in _eos_ids(model)
    return GenerationResult(
        response=tokenizer.decode(new_ids, skip_special_tokens=True).strip(),
        input_tokens=int(inputs["input_ids"].shape[1]),
        output_tokens=int(len(new_ids)),
        generation_time_s=elapsed,
        tokens_per_second=len(new_ids) / elapsed if elapsed > 0 else 0.0,
        finish_reason="eos" if finished else "length",
        peak_allocated_gib=(torch.cuda.max_memory_allocated() / GIB) if on_gpu else 0.0,
        rendered_prompt=rendered,
        settings=asdict(settings),
    )


def run_prompt_suite(
    model,
    tokenizer,
    prompts,
    settings: GenerationSettings | None = None,
    repeats: int = 3,
    warmup: bool = True,
    system_prompt: str | None = None,
    **generate_kwargs,
) -> list[dict]:
    """Run every prompt `repeats` times; keep the first response and report median timing.

    One untimed warm-up generation absorbs CUDA start-up cost. Repeats expose timing noise and let us
    check that deterministic decoding really returns identical text each time.
    """
    settings = settings or GenerationSettings()
    if warmup:
        generate_text(model, tokenizer, prompts[0].text, GenerationSettings(max_new_tokens=8),
                      system_prompt, **generate_kwargs)
    records = []
    for prompt in prompts:
        runs = [generate_text(model, tokenizer, prompt.text, settings, system_prompt, **generate_kwargs)
                for _ in range(repeats)]
        first = runs[0]
        times = [run.generation_time_s for run in runs]
        rates = [run.tokens_per_second for run in runs]
        records.append({
            "prompt_id": prompt.prompt_id,
            "topic": prompt.topic,
            "prompt": prompt.text,
            "rendered_prompt": first.rendered_prompt,
            "response": first.response,
            "input_tokens": first.input_tokens,
            "output_tokens": first.output_tokens,
            "finish_reason": first.finish_reason,
            "generation_time_s": statistics.median(times),
            "tokens_per_second": statistics.median(rates),
            "time_runs_s": [round(t, 4) for t in times],
            "tokens_per_second_runs": [round(r, 2) for r in rates],
            "repeats": repeats,
            "identical_text_across_repeats": len({run.response for run in runs}) == 1,
            "identical_output_tokens_across_repeats": len({run.output_tokens for run in runs}) == 1,
            "peak_allocated_gib": max(run.peak_allocated_gib for run in runs),
            "settings": first.settings,
        })
    return records


# --------------------------------------------------------------------------------------
# Saving
# --------------------------------------------------------------------------------------
def save_json(path: Path, payload) -> None:
    """Write JSON (UTF-8, readable)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def save_baseline_csv(records: list[dict], path: Path) -> None:
    """Flat CSV of the baseline: one row per prompt with the response and measurements."""
    import pandas as pd

    columns = ["prompt_id", "topic", "prompt", "response", "input_tokens", "output_tokens", "finish_reason",
               "generation_time_s", "tokens_per_second", "peak_allocated_gib", "identical_text_across_repeats"]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records)[columns].to_csv(path, index=False, encoding="utf-8")
