"""Part C Step 3: 4-bit NF4 quantization, speculative decoding on the quantized target, and production cost.

Configurations (all use the same prompts, greedy decoding and token limit):
  1. base model, BF16
  2. base model, 4-bit NF4 (double quantization, BF16 compute)
  3. base model, 4-bit NF4 + speculative decoding with a BF16 draft model

Measurement is split in two so that each number comes from the cleanest possible setup:
  - isolated phase: one configuration alone on the GPU -> load time, weight memory, peak VRAM, outputs
  - timing phase: all models resident, runs interleaved and rotated -> throughput that GPU clock drift cannot bias
"""

from __future__ import annotations

import gc
import hashlib
import json
import random
import statistics
import time
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForCausalLM

from src import benchmarking as bm
from src import hf_runtime
from src import config, dataset_creation, fine_tuning, modeling
from src import speculative as sp

# The assignment's assumed hourly rates (INR). The machine used here has no assigned rate.
ASSUMED_RATES_INR_PER_HOUR = {"T4": 3.50, "A100": 12.00}


@dataclass(frozen=True)
class Variant:
    key: str
    label: str
    precision: str  # "bf16" or "nf4"
    speculative: bool = False


VARIANTS: tuple[Variant, ...] = (
    Variant("bf16", "1. BF16 baseline", "bf16"),
    Variant("nf4", "2. 4-bit NF4", "nf4"),
    Variant("nf4_spec", "3. 4-bit NF4 + speculative decoding", "nf4", speculative=True),
)


def cost_per_million_tokens(tokens_per_second: float, hourly_rate: float) -> float:
    """The assignment's formula: (1,000,000 / throughput) / 3600 x hourly rate."""
    return (1_000_000 / tokens_per_second) / 3600 * hourly_rate


# --------------------------------------------------------------------------------------
# Benchmark prompts: generated from the cleaned corpus, stored in a fixed file
# --------------------------------------------------------------------------------------
def select_prompts(corpus_dir: Path, spec_dir: Path, metadata_path: Path, per_area: int = 2, seed: int = 42) -> list[dict]:
    """Pick `per_area` corpus-grounded questions per knowledge area with a fixed seed.

    Candidates are the corpus-grounded questions of Part B1 (each one is answered by a passage of the cleaned corpus).
    Records on the topics of the three evaluation prompts are excluded so the benchmark does not repeat them, and
    within an area the chosen questions come from different question categories where possible.
    """
    corpus = dataset_creation.Corpus(corpus_dir)
    records, failures = dataset_creation.build_records(corpus, dataset_creation.load_specs(spec_dir))
    if failures:
        raise RuntimeError(f"specifications that could not be built: {failures}")
    meta = {r["id"]: r for r in map(json.loads, Path(metadata_path).read_text(encoding="utf-8").splitlines())}
    rng = random.Random(seed)
    chosen: list[dict] = []
    for area in dataset_creation.AREAS:
        pool = sorted((r for r in records if r.area == area and not meta[r.id]["topic_overlaps_eval_prompt"]),
                      key=lambda r: r.id)
        rng.shuffle(pool)
        picked, categories = [], set()
        for record in pool:
            if record.category not in categories:
                picked.append(record)
                categories.add(record.category)
            if len(picked) == per_area:
                break
        chosen += picked
    return [
        {"id": f"Q{n:02d}", "prompt": r.instruction, "area": r.area, "category": r.category,
         "complexity": r.complexity, "source_record": r.id,
         "sources": [{"doc_id": s["doc_id"], "page": s["page"], "section": s["section"]} for s in r.sources],
         "reference_passage": r.response}
        for n, r in enumerate(chosen, start=1)
    ]


def write_prompt_file(rows: list[dict], path: Path) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    path.write_text(text, encoding="utf-8", newline="\n")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_prompt_file(path: Path) -> tuple[list[dict], str]:
    text = Path(path).read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()], hashlib.sha256(text.encode("utf-8")).hexdigest()


class Prompt:
    """Minimal stand-in for `prompts.EvalPrompt` so the shared benchmarking functions accept file prompts."""

    def __init__(self, row: dict):
        self.prompt_id, self.text, self.topic = row["id"], row["prompt"], row["area"]


# --------------------------------------------------------------------------------------
# Loading and generation
# --------------------------------------------------------------------------------------
def free_gpu() -> None:
    gc.collect()
    torch.cuda.empty_cache()


def load_target(precision: str):
    """The Part A base model: BF16, or 4-bit NF4 (double quantization, BF16 compute). Returns (model, seconds)."""
    torch.cuda.synchronize()
    start = time.perf_counter()
    if precision == "bf16":
        model = modeling.load_model_bf16(config.BASE_MODEL_ID)
    else:
        dtype, _ = fine_tuning.choose_compute_dtype()
        model = hf_runtime.hf_load(
            AutoModelForCausalLM.from_pretrained,
            config.BASE_MODEL_ID, quantization_config=fine_tuning.make_bnb_config(dtype),
            dtype=dtype,
            device_map={"": 0},
            use_kernels=False
        )
        model.eval()
    torch.cuda.synchronize()
    return model, time.perf_counter() - start


def generate_variant(variant: Variant, models: dict, tokenizer, prompt: str, cfg: bm.DecodingConfig,
                     setting: sp.DraftSetting, max_new_tokens: int) -> bm.Generation:
    target = models[variant.precision]
    if variant.speculative:
        return sp.generate_assisted(target, models["draft"], tokenizer, prompt, cfg, setting, bm.BASE_SEED, max_new_tokens)
    return bm.generate_once(target, tokenizer, prompt, cfg, bm.BASE_SEED, max_new_tokens)


def measure_isolated(variant: Variant, tokenizer, prompts: list[Prompt], cfg: bm.DecodingConfig,
                     setting: sp.DraftSetting, max_new_tokens: int) -> dict:
    """One configuration alone on the GPU: load time (twice), weight memory, peak VRAM and one pass over the prompts."""
    free_gpu()
    baseline_mem = torch.cuda.memory_allocated()
    load_times = []
    models: dict = {}
    for attempt in range(2):  # the second load shows how much of the first was a cold disk read
        models.clear()
        free_gpu()
        torch.cuda.reset_peak_memory_stats()
        model, seconds = load_target(variant.precision)
        models[variant.precision] = model
        load_times.append(seconds)
    peak_load_gib = torch.cuda.max_memory_allocated() / 2**30
    draft_load_s = None
    if variant.speculative:
        start = time.perf_counter()
        models["draft"] = modeling.load_model_bf16(config.DRAFT_MODEL_ID)
        torch.cuda.synchronize()
        draft_load_s = time.perf_counter() - start
    weights_gib = (torch.cuda.memory_allocated() - baseline_mem) / 2**30
    generate_variant(variant, models, tokenizer, prompts[0].text, cfg, setting, 32)  # untimed warm-up
    torch.cuda.reset_peak_memory_stats()
    runs = [generate_variant(variant, models, tokenizer, p.text, cfg, setting, max_new_tokens) for p in prompts]
    peak_gib = torch.cuda.max_memory_allocated() / 2**30
    result = {
        "variant": variant.key, "load_seconds": load_times, "draft_load_seconds": draft_load_s,
        "weights_gib": weights_gib, "peak_during_load_gib": peak_load_gib, "peak_vram_gib": peak_gib,
        "runs": [{"prompt_id": p.prompt_id, "response": g.response, "input_tokens": g.input_tokens,
                  "output_tokens": g.output_tokens, "finish_reason": g.finish_reason, "latency_s": g.latency_s}
                 for p, g in zip(prompts, runs)],
    }
    models.clear()
    free_gpu()
    return result


def measure_timing(models: dict, tokenizer, prompts: list[Prompt], cfg: bm.DecodingConfig, setting: sp.DraftSetting,
                   repeats: int, max_new_tokens: int, variants=VARIANTS) -> list[dict]:
    """All models resident; for every prompt, the variants run in a rotating order for `repeats` rounds."""
    for variant in variants:  # untimed warm-up of every mode
        generate_variant(variant, models, tokenizer, prompts[0].text, cfg, setting, 48)
    records = []
    variants = list(variants)
    for prompt in prompts:
        runs: dict[str, list[bm.Generation]] = {v.key: [] for v in variants}
        for round_index in range(repeats):
            shift = round_index % len(variants)
            for v in variants[shift:] + variants[:shift]:
                runs[v.key].append(generate_variant(v, models, tokenizer, prompt.text, cfg, setting, max_new_tokens))
        for v in variants:
            r = runs[v.key]
            records.append({
                "prompt_id": prompt.prompt_id, "variant": v.key, "response": r[0].response,
                "input_tokens": r[0].input_tokens, "output_tokens": r[0].output_tokens,
                "finish_reason": r[0].finish_reason,
                "latency_s": statistics.median(x.latency_s for x in r),
                "latency_min_s": min(x.latency_s for x in r), "latency_max_s": max(x.latency_s for x in r),
                "latency_runs_s": [round(x.latency_s, 4) for x in r],
                "identical_text_across_repeats": len({x.response for x in r}) == 1,
            })
    return records


# --------------------------------------------------------------------------------------
# Summaries
# --------------------------------------------------------------------------------------
def summarise_variant(records: list[dict], isolated: dict, variant: Variant) -> dict:
    mine = [r for r in records if r["variant"] == variant.key]
    total_time = sum(r["latency_s"] for r in mine)
    total_out = sum(r["output_tokens"] for r in mine)
    iso = isolated[variant.key]
    tps = total_out / total_time
    return {
        "configuration": variant.label, "peak_vram_gib": iso["peak_vram_gib"], "weights_gib": iso["weights_gib"],
        "load_seconds_first": iso["load_seconds"][0], "load_seconds_second": iso["load_seconds"][1],
        "draft_load_seconds": iso["draft_load_seconds"],
        "input_tokens": sum(r["input_tokens"] for r in mine), "output_tokens": total_out,
        "total_generation_time_s": total_time, "throughput_tokens_per_s": tps,
        "median_prompt_throughput": statistics.median(r["output_tokens"] / r["latency_s"] for r in mine),
        "unfinished_answers": sum(1 for r in mine if r["finish_reason"] == "length"),
        **{f"cost_per_1M_tokens_inr_{name}": cost_per_million_tokens(tps, rate)
           for name, rate in ASSUMED_RATES_INR_PER_HOUR.items()},
    }


def reference_recall(output: str, reference: str) -> float:
    """Share of the reference passage's content words that appear in the output (a description, not accuracy)."""
    ref = dataset_creation.content_tokens(reference)
    return len(ref & dataset_creation.content_tokens(output)) / len(ref) if ref else float("nan")


def save_results(out_dir: Path, payload: dict, records: list[dict], summary: pd.DataFrame) -> list[Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [out_dir / "quantization_benchmark.json", out_dir / "per_prompt_results.csv",
             out_dir / "comparison_table.csv", out_dir / "comparison_table.md"]
    modeling.save_json(paths[0], payload | {"timing_records": records})
    pd.DataFrame(records).to_csv(paths[1], index=False, encoding="utf-8")
    summary.to_csv(paths[2], index=False, encoding="utf-8")
    cols = list(summary.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in summary.itertuples(index=False)]
    paths[3].write_text("\n".join(lines) + "\n", encoding="utf-8")
    return paths
