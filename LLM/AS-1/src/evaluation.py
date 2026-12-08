"""Part B3: compare the base model with the base model plus the trained QLoRA adapter on the same prompts.

Both sides use the same chat-template renderer (no system prompt), greedy decoding and token limits. The
adapter is attached to the unchanged base model, so any difference in the output comes from the adapter.
Quality judgements are qualitative; this module only generates, saves, describes (counts, no scores) and
checks that every quoted piece of evidence really occurs in the generated text.
"""

from __future__ import annotations

import gc
import json
import re
import time
from pathlib import Path

import pandas as pd
import torch
from peft import PeftModel

from src import config, fine_tuning, modeling

# Token limits: 300 is the Part A setting; the longer limit lets answers finish (all baseline answers hit 300).
SETTINGS = {
    "limit_300": modeling.GenerationSettings(max_new_tokens=300),
    "limit_1024": modeling.GenerationSettings(max_new_tokens=1024),
}

CRITERIA = (
    "Technical correctness",
    "Accuracy of design principle explanations",
    "Appropriate design terminology",
    "Completeness",
    "Relevance to the question",
    "Hallucination or unsupported statements",
    "Clarity of explanation",
)
VERDICTS = ("Fine-tuned better", "Baseline better", "Similar", "Mixed")

# Terms looked up in each answer for the descriptive table (presence only, not a quality score).
KEY_TERMS = {
    "P1": ["high-level", "low-level", "abstraction", "interface", "dependency injection", "coupling", "testab"],
    "P2": ["creational", "behavioral", "factory method", "abstract factory", "strategy", "context", "interface",
           "runtime", "polymorphism"],
    "P3": ["tight coupling", "dependency inversion", "dependency injection", "abstraction", "interface",
           "high-level", "low-level", "testab", "factory"],
}


def free_gpu() -> None:
    gc.collect()
    torch.cuda.empty_cache()


# --------------------------------------------------------------------------------------
# Generation
# --------------------------------------------------------------------------------------
def load_base(precision: str):
    """The original pretrained model: BF16 (as in Part A) or 4-bit NF4 (as it was seen during training)."""
    if precision == "bf16":
        return modeling.load_model_bf16(config.BASE_MODEL_ID)
    if precision == "nf4":
        dtype, _ = fine_tuning.choose_compute_dtype()
        model = fine_tuning.load_quantized_model(config.BASE_MODEL_ID, fine_tuning.make_bnb_config(dtype), dtype)
        model.config.use_cache = True  # the training loader turns the cache off
        model.eval()
        return model
    raise ValueError(precision)


def generate_all(model, tokenizer, prompts) -> dict[str, list[dict]]:
    """Greedy answers to every prompt at every token limit, one generation each (decoding is deterministic)."""
    out: dict[str, list[dict]] = {}
    for name, settings in SETTINGS.items():
        rows = []
        for prompt in prompts:
            result = modeling.generate_text(model, tokenizer, prompt.text, settings)
            rows.append({
                "prompt_id": prompt.prompt_id, "prompt": prompt.text, "rendered_prompt": result.rendered_prompt,
                "response": result.response, "input_tokens": result.input_tokens, "output_tokens": result.output_tokens,
                "finish_reason": result.finish_reason, "generation_time_s": round(result.generation_time_s, 2),
                "peak_allocated_gib": round(result.peak_allocated_gib, 3),
            })
        out[name] = rows
    return out


def run_precision(precision: str, adapter_dir: Path, tokenizer, prompts) -> dict:
    """Base answers, then adapter answers on the same loaded weights, plus a check that the wrapper is neutral."""
    model = load_base(precision)
    base = generate_all(model, tokenizer, prompts)
    peft_model = PeftModel.from_pretrained(model, str(adapter_dir), is_trainable=False)
    peft_model.eval()
    adapter = generate_all(peft_model, tokenizer, prompts)
    # With the adapter switched off the wrapped model must reproduce the base answers exactly.
    with peft_model.disable_adapter():
        disabled = [modeling.generate_text(peft_model, tokenizer, p.text, SETTINGS["limit_300"]).response
                    for p in prompts]
    neutral = disabled == [r["response"] for r in base["limit_300"]]
    del peft_model, model
    free_gpu()
    return {"precision": precision, "base": base, "adapter": adapter, "adapter_disabled_equals_base": neutral}


def save_results(results: dict[str, dict], out_dir: Path, meta: dict) -> list[Path]:
    """One file per model and precision, so base and fine-tuned outputs are never mixed."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for precision, res in results.items():
        for side, label in (("base", "baseline"), ("adapter", "finetuned")):
            path = out_dir / f"eval_{label}_{precision}.json"
            modeling.save_json(path, {
                **meta, "model": "base model" if side == "base" else "base model + Adapter B",
                "precision": precision, "generation_settings": {k: v.__dict__ for k, v in SETTINGS.items()},
                "outputs": res[side],
            })
            written.append(path)
    return written


# --------------------------------------------------------------------------------------
# Descriptive facts (counts, not quality scores)
# --------------------------------------------------------------------------------------
def describe(prompt_id: str, row: dict) -> dict:
    text = row["response"]
    lowered = text.lower()
    sentences = [s.strip().lower() for s in re.split(r"(?<=[.!?])\s+", text) if len(s.split()) >= 5]
    return {
        "words": len(text.split()),
        "tokens": row["output_tokens"],
        "ended_naturally": row["finish_reason"] == "eos",
        "code_blocks": text.count("```") // 2,
        "markdown_headings": sum(1 for line in text.splitlines() if line.lstrip().startswith("#")),
        "repeated_sentences": len(sentences) - len(set(sentences)),
        "terms_present": [t for t in KEY_TERMS[prompt_id] if t in lowered],
    }


def descriptive_table(results: dict, precision: str, limit: str) -> pd.DataFrame:
    rows = []
    for side, label in (("base", "Baseline"), ("adapter", "Fine-tuned")):
        for row in results[precision][side][limit]:
            rows.append({"prompt": row["prompt_id"], "model": label, **describe(row["prompt_id"], row)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# Qualitative review: structure, evidence check, table
# --------------------------------------------------------------------------------------
def all_texts(results: dict, precision: str, side: str, prompt_id: str) -> list[str]:
    return [r["response"] for limit in SETTINGS for r in results[precision][side][limit] if r["prompt_id"] == prompt_id]


def verify_evidence(review: dict, results: dict, precision: str = "bf16") -> pd.DataFrame:
    """Every quoted phrase must occur verbatim (ignoring whitespace) in the answer it is attributed to."""
    squash = lambda s: re.sub(r"\s+", " ", s).strip()
    rows = []
    for prompt_id, entry in review.items():
        texts = {"baseline": all_texts(results, precision, "base", prompt_id),
                 "fine_tuned": all_texts(results, precision, "adapter", prompt_id)}
        for criterion, item in entry["criteria"].items():
            if item["verdict"] not in VERDICTS:
                raise ValueError(f"{prompt_id}/{criterion}: unknown verdict {item['verdict']!r}")
            for side, quotes in item["evidence"].items():
                for quote in quotes:
                    found = any(squash(quote) in squash(t) for t in texts[side])
                    rows.append({"prompt": prompt_id, "criterion": criterion, "side": side, "quote": quote, "found": found})
    return pd.DataFrame(rows)


def build_comparison(review: dict, results: dict, precision: str, limit: str) -> pd.DataFrame:
    """Prompt | Baseline Output | Fine-tuned Output | Evaluation | Observation (full texts)."""
    rows = []
    for prompt_id, entry in review.items():
        base = next(r for r in results[precision]["base"][limit] if r["prompt_id"] == prompt_id)
        tuned = next(r for r in results[precision]["adapter"][limit] if r["prompt_id"] == prompt_id)
        evaluation = "\n".join(f"- {c}: {item['verdict']}. {item['comment']}" for c, item in entry["criteria"].items())
        rows.append({
            "Prompt": f"{prompt_id}: {base['prompt']}",
            "Baseline Output": base["response"], "Fine-tuned Output": tuned["response"],
            "Evaluation": evaluation, "Observation": entry["observation"],
        })
    return pd.DataFrame(rows)


def save_comparison(table: pd.DataFrame, review: dict, out_dir: Path, tag: str) -> list[Path]:
    out_dir = Path(out_dir)
    csv_path, md_path, json_path = (out_dir / f"comparison_table_{tag}.csv", out_dir / f"comparison_table_{tag}.md",
                                    out_dir / f"qualitative_review_{tag}.json")
    table.to_csv(csv_path, index=False, encoding="utf-8")
    cell = lambda s: str(s).replace("|", "\\|").replace("\n", "<br>")
    lines = ["| " + " | ".join(table.columns) + " |", "|" + "---|" * len(table.columns)]
    lines += ["| " + " | ".join(cell(v) for v in row) + " |" for row in table.itertuples(index=False)]
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    modeling.save_json(json_path, review)
    return [csv_path, md_path, json_path]
