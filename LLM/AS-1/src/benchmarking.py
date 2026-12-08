"""Part C Step 1: reusable decoding benchmarks (greedy, beam search, top-k, top-p, temperature).

Every run uses the same model weights, the same chat-template renderer (no system prompt) and a freshly
built `GenerationConfig`, so the model's own sampling defaults (for Qwen: top_k, repetition penalty) can never
leak into a configuration. Sampling is seeded before every generation.
"""

from __future__ import annotations

import itertools
import json
import re
import statistics
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import pandas as pd
import torch
from transformers import GenerationConfig

from src import modeling

MAX_NEW_TOKENS = 150
BASE_SEED = 42


@dataclass(frozen=True)
class DecodingConfig:
    """One decoding strategy. Only the parameters that apply to the strategy are set."""

    key: str
    label: str
    do_sample: bool
    num_beams: int = 1
    temperature: float | None = None  # None: not used (deterministic decoding)
    top_k: int | None = None  # 0 disables top-k filtering for sampling
    top_p: float | None = None

    def generation_kwargs(self) -> dict:
        kwargs = {"do_sample": self.do_sample, "num_beams": self.num_beams, "repetition_penalty": 1.0}
        if self.do_sample:
            kwargs.update(temperature=self.temperature, top_k=self.top_k, top_p=self.top_p)
        return kwargs


# Pure strategies: top-k is switched off (0) and top-p is 1.0 wherever the strategy does not use them,
# so each row changes one thing relative to plain sampling at temperature 1.0.
DECODING_CONFIGS: tuple[DecodingConfig, ...] = (
    DecodingConfig("greedy", "Greedy", do_sample=False, num_beams=1),
    DecodingConfig("beam4", "Beam Search", do_sample=False, num_beams=4),
    DecodingConfig("top_k", "Top-K", do_sample=True, temperature=1.0, top_k=50, top_p=1.0),
    DecodingConfig("top_p", "Top-P", do_sample=True, temperature=1.0, top_k=0, top_p=0.90),
    DecodingConfig("temp_0.2", "Temp 0.2", do_sample=True, temperature=0.2, top_k=0, top_p=1.0),
    DecodingConfig("temp_0.7", "Temp 0.7", do_sample=True, temperature=0.7, top_k=0, top_p=1.0),
    DecodingConfig("temp_1.0", "Temp 1.0", do_sample=True, temperature=1.0, top_k=0, top_p=1.0),
)


def configuration_table(configs=DECODING_CONFIGS, max_new_tokens: int = MAX_NEW_TOKENS) -> pd.DataFrame:
    rows = []
    for c in configs:
        rows.append({"configuration": c.label, "do_sample": c.do_sample, "num_beams": c.num_beams,
                     "temperature": c.temperature, "top_k": c.top_k, "top_p": c.top_p,
                     "repetition_penalty": 1.0, "max_new_tokens": max_new_tokens})
    return pd.DataFrame(rows)


def build_generation_config(model, tokenizer, cfg: DecodingConfig, max_new_tokens: int) -> GenerationConfig:
    eos = model.generation_config.eos_token_id
    return GenerationConfig(
        max_new_tokens=max_new_tokens, eos_token_id=eos, pad_token_id=tokenizer.pad_token_id,
        **cfg.generation_kwargs(),
    )


def _eos_set(model) -> set[int]:
    eos = model.generation_config.eos_token_id
    return set(eos) if isinstance(eos, (list, tuple)) else {eos}


def seed_everything(seed: int) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@dataclass
class Generation:
    seed: int | None
    response: str
    input_tokens: int
    output_tokens: int  # up to and including the first end token, so beam-search padding is not counted
    finish_reason: str  # "eos" or "length"
    latency_s: float
    tokens_per_second: float
    peak_allocated_gib: float
    extra: dict = field(default_factory=dict)


def generate_once(model, tokenizer, prompt: str, cfg: DecodingConfig, seed: int,
                  max_new_tokens: int = MAX_NEW_TOKENS) -> Generation:
    """One timed generation. Latency covers `model.generate` only, with the GPU synchronised around it."""
    rendered = modeling.render_prompt(tokenizer, prompt)
    inputs = tokenizer(rendered, return_tensors="pt", add_special_tokens=False).to(model.device)
    gen_config = build_generation_config(model, tokenizer, cfg, max_new_tokens)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    if cfg.do_sample:
        seed_everything(seed)
    start = time.perf_counter()
    with torch.inference_mode():
        output = model.generate(**inputs, generation_config=gen_config)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    new_ids = output[0, inputs["input_ids"].shape[1]:].tolist()
    eos = _eos_set(model)
    finish = "length"
    for i, token in enumerate(new_ids):
        if token in eos:
            new_ids, finish = new_ids[: i + 1], "eos"
            break
    return Generation(
        seed=seed if cfg.do_sample else None,
        response=tokenizer.decode(new_ids, skip_special_tokens=True).strip(),
        input_tokens=int(inputs["input_ids"].shape[1]), output_tokens=len(new_ids), finish_reason=finish,
        latency_s=elapsed, tokens_per_second=len(new_ids) / elapsed if elapsed > 0 else 0.0,
        peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
    )


def warm_up(model, tokenizer, prompt: str, rounds: int = 2, max_new_tokens: int = 64) -> None:
    """Untimed generations with every configuration so GPU clocks and kernel selection settle before measuring."""
    for _ in range(rounds):
        for cfg in DECODING_CONFIGS:
            generate_once(model, tokenizer, prompt, cfg, BASE_SEED, max_new_tokens=max_new_tokens)


def gpu_state() -> dict:
    """Clocks, temperature, power and utilisation from nvidia-smi (context for how noisy timings can be)."""
    import subprocess

    fields = ["clocks.sm", "clocks.max.sm", "temperature.gpu", "power.draw", "utilization.gpu", "pstate"]
    try:
        out = subprocess.run(["nvidia-smi", f"--query-gpu={','.join(fields)}", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=15, check=True).stdout.strip().split(", ")
        return dict(zip(fields, out))
    except (OSError, subprocess.SubprocessError):
        return {}


def run_benchmark(model, tokenizer, prompts, configs=DECODING_CONFIGS, repeats: int = 5, seed: int = BASE_SEED,
                  max_new_tokens: int = MAX_NEW_TOKENS) -> list[dict]:
    """Every prompt under every configuration, `repeats` times each with the same seed.

    Repeats are interleaved and the configuration order is rotated each round, so slow drift in GPU speed
    cannot favour a configuration that always runs first or last. The first response is kept; the median
    latency is reported; identical text across repeats shows that seeded decoding is reproducible.
    """
    warm_up(model, tokenizer, prompts[0].text)
    configs = list(configs)
    records = []
    for prompt in prompts:
        runs: dict[str, list[Generation]] = {c.key: [] for c in configs}
        for round_index in range(repeats):
            shift = round_index % len(configs)
            for cfg in configs[shift:] + configs[:shift]:
                runs[cfg.key].append(generate_once(model, tokenizer, prompt.text, cfg, seed, max_new_tokens))
        for cfg in configs:
            r = runs[cfg.key]
            first = r[0]
            records.append({
                "prompt_id": prompt.prompt_id, "prompt": prompt.text, "config": cfg.key, "label": cfg.label,
                "settings": cfg.generation_kwargs() | {"max_new_tokens": max_new_tokens},
                "seed": first.seed, "response": first.response,
                "input_tokens": first.input_tokens, "output_tokens": first.output_tokens,
                "finish_reason": first.finish_reason,
                "latency_s": statistics.median(x.latency_s for x in r),
                "tokens_per_second": statistics.median(x.tokens_per_second for x in r),
                "latency_min_s": min(x.latency_s for x in r), "latency_max_s": max(x.latency_s for x in r),
                "latency_runs_s": [round(x.latency_s, 4) for x in r],
                "tokens_per_second_runs": [round(x.tokens_per_second, 2) for x in r],
                "repeats": repeats,
                "identical_text_across_repeats": len({x.response for x in r}) == 1,
                "identical_tokens_across_repeats": len({x.output_tokens for x in r}) == 1,
                "peak_allocated_gib": max(x.peak_allocated_gib for x in r),
            })
    return records


def run_seed_sweep(model, tokenizer, prompts, configs, seeds, max_new_tokens: int = MAX_NEW_TOKENS) -> list[dict]:
    """Different seeds for the sampling configurations: the evidence for diversity."""
    records = []
    for prompt, cfg in itertools.product(prompts, [c for c in configs if c.do_sample]):
        for seed in seeds:
            g = generate_once(model, tokenizer, prompt.text, cfg, seed, max_new_tokens)
            records.append({"prompt_id": prompt.prompt_id, "config": cfg.key, "label": cfg.label, "seed": seed,
                            "response": g.response, "output_tokens": g.output_tokens,
                            "finish_reason": g.finish_reason, "latency_s": g.latency_s,
                            "tokens_per_second": g.tokens_per_second})
    return records


# --------------------------------------------------------------------------------------
# Descriptive text measures (no quality scores)
# --------------------------------------------------------------------------------------
def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower())


def distinct_ngrams(text: str, n: int = 2) -> float:
    """Share of distinct word n-grams inside one response (lower means more repetition)."""
    w = _words(text)
    grams = list(zip(*[w[i:] for i in range(n)]))
    return len(set(grams)) / len(grams) if grams else 0.0


def word_jaccard(a: str, b: str) -> float:
    sa, sb = set(_words(a)), set(_words(b))
    return len(sa & sb) / len(sa | sb) if sa | sb else 1.0


def diversity_across_seeds(sweep: list[dict], primary: list[dict]) -> pd.DataFrame:
    """For each prompt and sampling configuration: how different are answers drawn with different seeds?

    The primary run (seed 42) is included so five samples are compared.
    """
    rows = []
    frame = pd.DataFrame(sweep)
    for (prompt_id, key), group in frame.groupby(["prompt_id", "config"], sort=False):
        texts = list(group["response"])
        prim = next(r for r in primary if r["prompt_id"] == prompt_id and r["config"] == key)
        texts = [prim["response"]] + texts
        pairs = list(itertools.combinations(texts, 2))
        rows.append({
            "prompt": prompt_id, "config": group["label"].iloc[0], "samples": len(texts),
            "distinct_responses": len(set(texts)),
            "mean_pairwise_word_jaccard": round(statistics.mean(word_jaccard(a, b) for a, b in pairs), 3),
            "mean_distinct_2gram_within_response": round(statistics.mean(distinct_ngrams(t) for t in texts), 3),
            "mean_output_tokens": round(statistics.mean([prim["output_tokens"]] + list(group["output_tokens"])), 1),
            "finished_naturally": sum(1 for f in [prim["finish_reason"]] + list(group["finish_reason"]) if f == "eos"),
        })
    return pd.DataFrame(rows)


def describe_response(text: str) -> dict:
    """Surface features of one answer (counts only)."""
    return {
        "words": len(text.split()), "code_blocks": text.count("```") // 2,
        "headings_or_bold": len(re.findall(r"^#{1,6} |\*\*", text, flags=re.MULTILINE)),
        "distinct_2gram": round(distinct_ngrams(text), 3),
        "non_ascii_share": round(sum(not c.isascii() for c in text) / max(len(text), 1), 4),
    }


# --------------------------------------------------------------------------------------
# Tables and saving
# --------------------------------------------------------------------------------------
def pivot_metric(records: list[dict], metric: str, configs=DECODING_CONFIGS) -> pd.DataFrame:
    frame = pd.DataFrame(records)
    table = frame.pivot(index="prompt_id", columns="label", values=metric)
    return table[[c.label for c in configs]]


def benchmark_table(records: list[dict], configs=DECODING_CONFIGS) -> pd.DataFrame:
    """Prompt | Greedy | Beam Search | Top-K | Top-P | Temp 0.2 | Temp 0.7 | Temp 1.0, each cell the full response
    followed by its measured input/output tokens, latency and tokens per second."""
    frame = pd.DataFrame(records)
    rows = []
    for prompt_id, group in frame.groupby("prompt_id", sort=True):
        row = {"Prompt": f"{prompt_id}: {group['prompt'].iloc[0]}"}
        for c in configs:
            r = group[group["config"] == c.key].iloc[0]
            row[c.label] = (
                f"{r['response']}\n\n[input {r['input_tokens']} tok | output {r['output_tokens']} tok | "
                f"finish {r['finish_reason']} | latency {r['latency_s']:.2f} s | {r['tokens_per_second']:.1f} tok/s"
                + (f" | seed {int(r['seed'])}" if pd.notna(r["seed"]) else "") + "]"
            )
        rows.append(row)
    return pd.DataFrame(rows)


def save_markdown_table(table: pd.DataFrame, path: Path) -> None:
    cell = lambda s: str(s).replace("|", "\\|").replace("\n", "<br>")
    lines = ["| " + " | ".join(table.columns) + " |", "|" + "---|" * len(table.columns)]
    lines += ["| " + " | ".join(cell(v) for v in row) + " |" for row in table.itertuples(index=False)]
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def save_results(out_dir: Path, payload: dict, records: list[dict], sweep: list[dict]) -> list[Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "json": out_dir / "decoding_benchmark.json", "csv": out_dir / "decoding_benchmark.csv",
        "table": out_dir / "benchmark_table.md", "sweep": out_dir / "seed_sweep.json",
    }
    modeling.save_json(paths["json"], payload | {"results": records})
    pd.DataFrame(records).drop(columns=["settings"]).to_csv(paths["csv"], index=False, encoding="utf-8")
    save_markdown_table(benchmark_table(records), paths["table"])
    modeling.save_json(paths["sweep"], sweep)
    return list(paths.values())
