"""Part C Step 2: speculative (assisted) decoding with a smaller draft model of the same family.

The draft model proposes several tokens; the target model checks them in one forward pass and keeps the longest
correct prefix plus one token of its own. With greedy decoding the result is the same text the target would
produce alone; with sampling the output distribution is the same but individual samples differ.

This module only uses the Transformers `assistant_model` API. It never falls back to another decoding method:
unsupported combinations raise an error.
"""

from __future__ import annotations

import itertools
import statistics
import time
from contextlib import contextmanager
from dataclasses import dataclass

import pandas as pd
import torch
from transformers import GenerationConfig
from transformers.generation.candidate_generator import AssistedCandidateGenerator
from transformers.generation.configuration_utils import GenerationMode

from src import benchmarking as bm
from src import modeling


# --------------------------------------------------------------------------------------
# Draft-length settings
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class DraftSetting:
    """How many tokens the draft proposes per round.

    `num_assistant_tokens` is read from the *draft model's* generation config. `confidence_threshold=None` keeps
    the library default (draft stops early when its confidence drops, threshold adapted online); 0.0 turns that
    off so exactly `num_assistant_tokens` tokens are proposed every round.
    """

    key: str
    label: str
    num_assistant_tokens: int
    confidence_threshold: float | None = 0.0


DRAFT_SETTINGS: tuple[DraftSetting, ...] = (
    DraftSetting("hf_default", "HF default (up to 20, adaptive)", 20, None),
    DraftSetting("k2", "fixed 2", 2),
    DraftSetting("k4", "fixed 4", 4),
    DraftSetting("k8", "fixed 8", 8),
    DraftSetting("k20", "fixed 20", 20),
)


def apply_draft_setting(draft, setting: DraftSetting) -> None:
    gc = draft.generation_config
    gc.num_assistant_tokens = setting.num_assistant_tokens
    gc.num_assistant_tokens_schedule = "constant"
    gc.assistant_confidence_threshold = setting.confidence_threshold


# --------------------------------------------------------------------------------------
# Compatibility
# --------------------------------------------------------------------------------------
def assisted_mode(cfg: bm.DecodingConfig, draft) -> GenerationMode:
    gen = GenerationConfig(**cfg.generation_kwargs(), max_new_tokens=8)
    return gen.get_generation_mode(draft)


def require_supported(cfg: bm.DecodingConfig, draft) -> None:
    """Raise instead of letting Transformers ignore the assistant (it does so for beam search)."""
    mode = assisted_mode(cfg, draft)
    if mode != GenerationMode.ASSISTED_GENERATION:
        raise ValueError(
            f"'{cfg.label}' resolves to generation mode '{mode.value}', not assisted generation: this Transformers "
            "version supports assisted generation only with greedy search and sampling, so the draft model would be "
            "ignored. Choose a supported strategy explicitly."
        )


def compatibility_report(target, draft, tokenizer, cfg: bm.DecodingConfig) -> dict:
    """Checks that the installed assisted-generation implementation can use this pair."""
    tgt_text, drf_text = target.config.get_text_config(), draft.config.get_text_config()
    tgt_gen, drf_gen = target.generation_config, draft.generation_config
    mode = assisted_mode(cfg, draft)
    return {
        "target_class": type(target).__name__, "draft_class": type(draft).__name__,
        "both_decoder_only": not (target.config.is_encoder_decoder or draft.config.is_encoder_decoder),
        "vocab_size_target": tgt_text.vocab_size, "vocab_size_draft": drf_text.vocab_size,
        "same_vocab_size_so_no_assistant_tokenizer_needed": tgt_text.vocab_size == drf_text.vocab_size,
        "eos_token_id_target": tgt_gen.eos_token_id, "eos_token_id_draft": drf_gen.eos_token_id,
        "same_eos": tgt_gen.eos_token_id == drf_gen.eos_token_id,
        "pad_token_id_target": tgt_gen.pad_token_id, "pad_token_id_draft": drf_gen.pad_token_id,
        "same_pad": tgt_gen.pad_token_id == drf_gen.pad_token_id,
        "draft_parameters": sum(p.numel() for p in draft.parameters()),
        "target_parameters": sum(p.numel() for p in target.parameters()),
        "draft_layers": drf_text.num_hidden_layers, "target_layers": tgt_text.num_hidden_layers,
        "draft_hidden_size": drf_text.hidden_size, "target_hidden_size": tgt_text.hidden_size,
        "generation_mode_for_strategy": mode.value,
        "strategy_supported_by_assisted_generation": mode == GenerationMode.ASSISTED_GENERATION,
        "devices": sorted({str(p.device) for p in itertools.chain(target.parameters(), draft.parameters())}),
    }


# --------------------------------------------------------------------------------------
# Acceptance behaviour
# --------------------------------------------------------------------------------------
@contextmanager
def record_rounds():
    """Record (drafted, accepted) for every verification round by wrapping the library's strategy-update hook.

    The wrapper only appends to a list and calls the original method, so generation is unchanged. It is used in
    separate untimed runs, never inside the timed repeats.
    """
    rounds: list[tuple[int, int]] = []
    original = AssistedCandidateGenerator.update_candidate_strategy

    def wrapper(self, input_ids, scores, num_matches):
        rounds.append((int(scores.shape[1] - 1), int(num_matches)))
        return original(self, input_ids, scores, num_matches)

    AssistedCandidateGenerator.update_candidate_strategy = wrapper
    try:
        yield rounds
    finally:
        AssistedCandidateGenerator.update_candidate_strategy = original


def summarise_rounds(rounds: list[tuple[int, int]], output_tokens: int) -> dict:
    drafted = sum(d for d, _ in rounds)
    accepted = sum(a for _, a in rounds)
    return {
        "verification_rounds": len(rounds), "drafted_tokens": drafted, "accepted_tokens": accepted,
        "acceptance_rate": accepted / drafted if drafted else float("nan"),
        "mean_drafted_per_round": drafted / len(rounds) if rounds else float("nan"),
        "mean_accepted_per_round": accepted / len(rounds) if rounds else float("nan"),
        "rounds_with_all_accepted": sum(1 for d, a in rounds if d and a == d),
        "rounds_with_none_accepted": sum(1 for d, a in rounds if a == 0),
        "target_passes_per_output_token": len(rounds) / output_tokens if output_tokens else float("nan"),
    }


# --------------------------------------------------------------------------------------
# Generation
# --------------------------------------------------------------------------------------
def generate_assisted(target, draft, tokenizer, prompt: str, cfg: bm.DecodingConfig, setting: DraftSetting,
                      seed: int, max_new_tokens: int = bm.MAX_NEW_TOKENS) -> bm.Generation:
    """Same measurement as `bm.generate_once`, but the target is assisted by the draft model."""
    require_supported(cfg, draft)
    apply_draft_setting(draft, setting)
    rendered = modeling.render_prompt(tokenizer, prompt)
    inputs = tokenizer(rendered, return_tensors="pt", add_special_tokens=False).to(target.device)
    gen_config = bm.build_generation_config(target, tokenizer, cfg, max_new_tokens)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    if cfg.do_sample:
        bm.seed_everything(seed)
    start = time.perf_counter()
    with torch.inference_mode():
        output = target.generate(**inputs, generation_config=gen_config, assistant_model=draft)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    new_ids = output[0, inputs["input_ids"].shape[1]:].tolist()
    eos = bm._eos_set(target)
    finish = "length"
    for i, token in enumerate(new_ids):
        if token in eos:
            new_ids, finish = new_ids[: i + 1], "eos"
            break
    return bm.Generation(
        seed=seed if cfg.do_sample else None, response=tokenizer.decode(new_ids, skip_special_tokens=True).strip(),
        input_tokens=int(inputs["input_ids"].shape[1]), output_tokens=len(new_ids), finish_reason=finish,
        latency_s=elapsed, tokens_per_second=len(new_ids) / elapsed if elapsed > 0 else 0.0,
        peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
    )


def warm_up(target, draft, tokenizer, prompt: str, cfg: bm.DecodingConfig, rounds: int = 2,
            max_new_tokens: int = 64) -> None:
    for _ in range(rounds):
        bm.generate_once(target, tokenizer, prompt, cfg, bm.BASE_SEED, max_new_tokens)
        for setting in DRAFT_SETTINGS:
            generate_assisted(target, draft, tokenizer, prompt, cfg, setting, bm.BASE_SEED, max_new_tokens)


def run_comparison(target, draft, tokenizer, prompts, cfg: bm.DecodingConfig, settings=DRAFT_SETTINGS,
                   repeats: int = 5, seed: int = bm.BASE_SEED, max_new_tokens: int = bm.MAX_NEW_TOKENS) -> list[dict]:
    """Target-only and every assisted setting, interleaved and rotated per round, for every prompt."""
    warm_up(target, draft, tokenizer, prompts[0].text, cfg)
    modes = ["target"] + [s.key for s in settings]
    by_key = {s.key: s for s in settings}
    records = []
    for prompt in prompts:
        runs: dict[str, list[bm.Generation]] = {m: [] for m in modes}
        for round_index in range(repeats):
            shift = round_index % len(modes)
            for mode in modes[shift:] + modes[:shift]:
                if mode == "target":
                    runs[mode].append(bm.generate_once(target, tokenizer, prompt.text, cfg, seed, max_new_tokens))
                else:
                    runs[mode].append(generate_assisted(target, draft, tokenizer, prompt.text, cfg, by_key[mode],
                                                        seed, max_new_tokens))
        for mode in modes:
            r = runs[mode]
            first = r[0]
            records.append({
                "prompt_id": prompt.prompt_id, "prompt": prompt.text, "mode": mode,
                "strategy": cfg.label, "seed": first.seed, "response": first.response,
                "input_tokens": first.input_tokens, "output_tokens": first.output_tokens,
                "finish_reason": first.finish_reason,
                "latency_s": statistics.median(x.latency_s for x in r),
                "tokens_per_second": statistics.median(x.tokens_per_second for x in r),
                "latency_min_s": min(x.latency_s for x in r), "latency_max_s": max(x.latency_s for x in r),
                "latency_runs_s": [round(x.latency_s, 4) for x in r],
                "tokens_per_second_runs": [round(x.tokens_per_second, 2) for x in r],
                "repeats": repeats,
                "identical_text_across_repeats": len({x.response for x in r}) == 1,
                "peak_allocated_gib": max(x.peak_allocated_gib for x in r),
            })
    return records


def measure_acceptance(target, draft, tokenizer, prompts, cfg: bm.DecodingConfig, settings=DRAFT_SETTINGS,
                       seed: int = bm.BASE_SEED, max_new_tokens: int = bm.MAX_NEW_TOKENS) -> list[dict]:
    """One untimed, instrumented assisted run per prompt and setting."""
    rows = []
    for prompt, setting in itertools.product(prompts, settings):
        with record_rounds() as rounds:
            g = generate_assisted(target, draft, tokenizer, prompt.text, cfg, setting, seed, max_new_tokens)
        rows.append({"prompt_id": prompt.prompt_id, "mode": setting.key, "response": g.response,
                     "output_tokens": g.output_tokens, "rounds": rounds,
                     **summarise_rounds(rounds, g.output_tokens)})
    return rows


# --------------------------------------------------------------------------------------
# Analysis helpers
# --------------------------------------------------------------------------------------
def pct_change(new: float, old: float) -> float:
    return (new - old) / old * 100 if old else float("nan")


def comparison_table(records: list[dict], mode: str) -> pd.DataFrame:
    """Per prompt: target vs assisted time, tokens, throughput, improvement (%) and VRAM for one draft setting."""
    frame = pd.DataFrame(records)
    rows = []
    for prompt_id, group in frame.groupby("prompt_id", sort=True):
        t = group[group["mode"] == "target"].iloc[0]
        s = group[group["mode"] == mode].iloc[0]
        rows.append({
            "prompt": prompt_id,
            "target_time_s": t["latency_s"], "speculative_time_s": s["latency_s"],
            "target_output_tokens": t["output_tokens"], "speculative_output_tokens": s["output_tokens"],
            "target_tokens_per_s": t["tokens_per_second"], "speculative_tokens_per_s": s["tokens_per_second"],
            "throughput_improvement_pct": pct_change(s["tokens_per_second"], t["tokens_per_second"]),
            "latency_change_pct": pct_change(s["latency_s"], t["latency_s"]),
            "target_peak_vram_gib": t["peak_allocated_gib"], "speculative_peak_vram_gib": s["peak_allocated_gib"],
        })
    return pd.DataFrame(rows)


def text_agreement(a: str, b: str) -> dict:
    """Identical?, number of leading words shared, and where the texts first differ."""
    wa, wb = a.split(), b.split()
    common = 0
    for x, y in zip(wa, wb):
        if x != y:
            break
        common += 1
    return {"identical": a == b, "common_prefix_words": common, "words_target": len(wa), "words_assisted": len(wb),
            "word_jaccard": round(bm.word_jaccard(a, b), 3)}


def expected_speedup(alpha: float, k: float, cost_ratio: float) -> float:
    """Model-based speed-up estimate from the speculative decoding paper (Leviathan et al., 2023).

    alpha: probability that a drafted token is accepted; k: tokens drafted per round; cost_ratio: time of one draft
    forward pass divided by one target forward pass. Ignores everything except forward passes.
    """
    if alpha >= 1.0:
        tokens = k + 1
    else:
        tokens = (1 - alpha ** (k + 1)) / (1 - alpha)
    return tokens / (k * cost_ratio + 1)


def save_results(out_dir, payload: dict, records: list[dict], acceptance: list[dict]) -> list:
    """Write JSON (everything), CSV (one row per prompt and mode) and a markdown comparison for every setting."""
    from pathlib import Path

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [out_dir / "speculative_benchmark.json", out_dir / "speculative_benchmark.csv",
             out_dir / "comparison_by_setting.md"]
    modeling.save_json(paths[0], payload | {"results": records, "acceptance": acceptance})
    pd.DataFrame(records).to_csv(paths[1], index=False, encoding="utf-8")
    blocks = []
    for setting in payload["draft_settings"]:
        table = comparison_table(records, setting["key"]).round(3)
        header = f"### Draft setting: {setting['label']}\n\n"
        lines = ["| " + " | ".join(table.columns) + " |", "|" + "---|" * len(table.columns)]
        lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in table.itertuples(index=False)]
        blocks.append(header + "\n".join(lines))
    paths[2].write_text("\n\n".join(blocks) + "\n", encoding="utf-8")
    return paths
