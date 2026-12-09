"""Model selection: Hub facts for candidates, VRAM-fit arithmetic and target/draft compatibility."""

from __future__ import annotations

import pandas as pd
from huggingface_hub import HfApi
from transformers import AutoConfig, AutoTokenizer
from src import hf_runtime

GIB = 2**30
PERMISSIVE_LICENSES = {"apache-2.0", "mit"}


def hub_status(timeout: float = 15.0) -> dict:
    """Check that the Hugging Face Hub is reachable."""
    return hf_runtime.initialize(timeout=timeout)


def hub_facts(repo_id: str) -> dict:
    """Parameter count, licence, gating and revision of a Hub model (metadata only; no weights)."""
    
    if hf_runtime.is_offline():
        raise RuntimeError(
            f"Hub metadata unavailable in offline mode: {repo_id}"
        )

    try:
        info = HfApi().model_info(repo_id)

    except Exception as exc:
        if hf_runtime.is_network_error(exc):
            hf_runtime.switch_to_offline(
                f"Hub metadata request failed: {exc}"
            )
        raise

    info = HfApi().model_info(repo_id)
    licence = next((tag.split(":", 1)[1] for tag in info.tags if tag.startswith("license:")), None)
    return {
        "model": repo_id,
        "parameters": info.safetensors.total if info.safetensors else None,
        "license": licence,
        "gated": bool(info.gated),
        "revision": info.sha,
    }


def candidate_table(
    drafts: dict[str, str | None], free_vram_gib: float, headroom_gib: float = 2.0
) -> pd.DataFrame:
    """Evaluate each target candidate (and its same-family draft) against the selection criteria.

    `drafts` maps a candidate to the smaller model that would serve as its speculative-decoding draft
    (None if the family has nothing smaller). Everything except `headroom_gib` comes from Hub metadata.
    BF16 weight memory is parameters x 2 bytes; `headroom_gib` covers the CUDA context, KV cache and
    activations and is a stated assumption that the baseline run replaces with measurements.
    """
    cache: dict[str, dict] = {}

    def facts(repo: str) -> dict:
        if repo not in cache:
            cache[repo] = hub_facts(repo)
        return cache[repo]

    rows = []
    for repo, draft in drafts.items():
        try:
            target = facts(repo)
            draft_facts = facts(draft) if draft else None
        except Exception as exc:  # network or access problem: keep the row, mark it unknown
            rows.append({"model": repo, "note": f"Hub query failed: {type(exc).__name__}"})
            continue
        weights = target["parameters"] * 2 / GIB
        draft_weights = draft_facts["parameters"] * 2 / GIB if draft_facts else 0.0
        needed = weights + draft_weights + headroom_gib
        rows.append({
            "model": repo,
            "params_B": round(target["parameters"] / 1e9, 2),
            "bf16_weights_GiB": round(weights, 2),
            "draft": draft,
            "draft_params_B": round(draft_facts["parameters"] / 1e9, 2) if draft_facts else None,
            "size_ratio": round(target["parameters"] / draft_facts["parameters"], 1) if draft_facts else None,
            "needs_target_plus_draft_GiB": round(needed, 2),
            "fits_BF16_with_draft": needed <= free_vram_gib,
            "license": target["license"],
            "permissive_license": target["license"] in PERMISSIVE_LICENSES,
            "gated": target["gated"],
            "has_draft": draft is not None,
            "revision": target["revision"][:8],
        })
    table = pd.DataFrame(rows)
    for column in ("fits_BF16_with_draft", "permissive_license", "gated", "has_draft"):
        if column not in table:
            table[column] = pd.NA
    table["passes_criteria"] = (
        table["fits_BF16_with_draft"].fillna(False).astype(bool)
        & table["permissive_license"].fillna(False).astype(bool)
        & table["has_draft"].fillna(False).astype(bool)
        & ~table["gated"].fillna(True).astype(bool)
    )
    return table


def check_peft_lora_compatibility(model_id: str, target_modules=("q_proj", "v_proj", "o_proj")) -> dict:
    """Check that PEFT can attach LoRA to this architecture with the installed library versions.

    Runs on CPU with a tiny randomly initialised model that has the same architecture class and layer
    layout as `model_id`, so no weights are loaded and no GPU memory is used. The real model's module
    names are checked separately from the loaded model (see `architecture_report`).
    """
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    real = hf_runtime.hf_load(AutoConfig.from_pretrained, model_id)
    
    tiny_cfg = real.__class__(
        vocab_size=512, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128,
    )
    tiny = AutoModelForCausalLM.from_config(tiny_cfg)
    base_params = sum(p.numel() for p in tiny.parameters())
    adapted = get_peft_model(
        tiny, LoraConfig(r=8, lora_alpha=16, target_modules=list(target_modules), task_type="CAUSAL_LM")
    )
    adapted.eval()
    with torch.no_grad():
        logits = adapted(input_ids=torch.randint(0, 512, (1, 8))).logits
    trainable = sum(p.numel() for p in adapted.parameters() if p.requires_grad)
    lora_modules = sorted({name.split(".")[-3] for name, _ in adapted.named_modules() if name.endswith(".lora_A")})
    return {
        "architecture_class": type(tiny).__name__,
        "target_modules_requested": list(target_modules),
        "lora_attached_to": lora_modules,
        "trainable_parameters": trainable,
        "total_parameters": sum(p.numel() for p in adapted.parameters()),
        "base_parameters": base_params,
        "forward_ok": bool(torch.isfinite(logits).all()),
    }


def check_draft_compatibility(target_id: str, draft_id: str) -> dict:
    """Speculative decoding needs identical vocabularies; compare tokenizers, templates and configs."""
    target_tok = hf_runtime.hf_load(AutoTokenizer.from_pretrained, target_id)
    draft_tok = hf_runtime.hf_load(AutoTokenizer.from_pretrained, draft_id)
    target_cfg = hf_runtime.hf_load(AutoConfig.from_pretrained, target_id)
    draft_cfg = hf_runtime.hf_load(AutoConfig.from_pretrained, draft_id)
    return {
        "target": target_id,
        "draft": draft_id,
        "tokenizer_class": type(target_tok).__name__,
        "tokenizer_length_target": len(target_tok),
        "tokenizer_length_draft": len(draft_tok),
        "vocab_identical": target_tok.get_vocab() == draft_tok.get_vocab(),
        "special_tokens_identical": target_tok.special_tokens_map == draft_tok.special_tokens_map,
        "chat_template_present": bool(target_tok.chat_template),
        "chat_template_identical": target_tok.chat_template == draft_tok.chat_template,
        "config_vocab_size_target": target_cfg.vocab_size,
        "config_vocab_size_draft": draft_cfg.vocab_size,
        "model_type_target": target_cfg.model_type,
        "model_type_draft": draft_cfg.model_type,
        "draft_is_smaller": draft_cfg.num_hidden_layers * draft_cfg.hidden_size**2
        < target_cfg.num_hidden_layers * target_cfg.hidden_size**2,
    }
