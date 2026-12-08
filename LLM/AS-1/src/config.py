"""Central configuration: every filesystem path used by Assignment 1B is defined here.

All paths are derived from this file's location (the AS-1 project root), so the
project can be moved or cloned anywhere without edits.
"""

from __future__ import annotations

import os
from pathlib import Path

# --- Project root and environment -----------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
VENV_DIR = PROJECT_ROOT.parent / ".venv"  # shared virtual environment (../.venv)

# --- Inputs ----------------------------------------------------------------
INSTRUCTIONS_DIR = PROJECT_ROOT / "instructions"  # supplied assignment files; read-only

DATA_DIR = PROJECT_ROOT / "data"
RAW_PDFS_DIR = DATA_DIR / "raw_pdfs"  # original PDFs; never modified
DOMAIN_CORPUS_DIR = DATA_DIR / "domain_corpus"  # cleaned .txt files (deliverable)
PROCESSED_DIR = DATA_DIR / "processed"  # intermediate cleaning artifacts
DATASETS_DIR = DATA_DIR / "datasets"  # instruction dataset and train/eval splits

# --- Code and notebook -----------------------------------------------------
SRC_DIR = PROJECT_ROOT / "src"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"
NOTEBOOK_PATH = NOTEBOOKS_DIR / "Assignment_1B.ipynb"

# --- Models: only LoRA adapters are stored inside the project --------------
MODELS_DIR = PROJECT_ROOT / "models"
ADAPTERS_DIR = MODELS_DIR / "adapters"

# --- Outputs ---------------------------------------------------------------
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
BASELINE_DIR = OUTPUTS_DIR / "baseline"
FINE_TUNED_DIR = OUTPUTS_DIR / "fine_tuned"
DECODING_DIR = OUTPUTS_DIR / "decoding"
SPECULATIVE_DECODING_DIR = OUTPUTS_DIR / "speculative_decoding"
QUANTIZATION_DIR = OUTPUTS_DIR / "quantization"
REPORTS_DIR = OUTPUTS_DIR / "reports"

# --- Named deliverable files ----------------------------------------------
INSTRUCTION_DATASET_PATH = DATASETS_DIR / "instruction_dataset.jsonl"
TRAIN_DATASET_PATH = DATASETS_DIR / "train.jsonl"
EVAL_DATASET_PATH = DATASETS_DIR / "eval.jsonl"
DATASET_METADATA_PATH = DATASETS_DIR / "dataset_metadata.jsonl"  # traceability; the JSONL files hold only instruction/response
DATASET_SPECS_DIR = DATASETS_DIR / "specifications"  # question and anchor specifications (generation inputs)
DATASET_REPORT_PATH = DATASETS_DIR / "dataset_report.json"
QUANTIZATION_PROMPTS_PATH = DATA_DIR / "benchmarks" / "quantization_prompts.jsonl"  # fixed Part C Step 3 prompts
HTML_EXPORT_PATH = REPORTS_DIR / "Assignment_1B.html"

# Part A Step 1 audit artifacts (under data/processed/).
SOURCE_MANIFEST_PATH = PROCESSED_DIR / "source_documents.json"
NOISE_REPORT_PATH = PROCESSED_DIR / "noise_patterns.json"
REMOVAL_LOG_PATH = PROCESSED_DIR / "removed_content.jsonl"
REJECTED_DOCS_PATH = PROCESSED_DIR / "rejected_documents.json"
LANGUAGE_REPORT_PATH = PROCESSED_DIR / "language_detection.json"
CLEANING_STATS_PATH = PROCESSED_DIR / "cleaning_statistics.csv"
CORPUS_MANIFEST_PATH = PROCESSED_DIR / "corpus_manifest.json"
CORPUS_VALIDATION_PATH = PROCESSED_DIR / "corpus_validation.json"
CLEANING_EVIDENCE_PATH = PROCESSED_DIR / "cleaning_evidence.json"

# Part A Step 2 baseline artifacts (under outputs/baseline/).
HARDWARE_REPORT_PATH = BASELINE_DIR / "hardware_report.json"
MODEL_SELECTION_PATH = BASELINE_DIR / "model_selection.json"
MODEL_ARCHITECTURE_PATH = BASELINE_DIR / "model_architecture.json"
BASELINE_OUTPUTS_CSV = BASELINE_DIR / "baseline_outputs.csv"
BASELINE_OUTPUTS_JSON = BASELINE_DIR / "baseline_outputs.json"

# One model family and tokenizer for the whole assignment. The draft model is for speculative decoding.
BASE_MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
DRAFT_MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"

# Part B2: the adapter (never the base weights) and the training records.
SOFTWARE_DESIGN_ADAPTER_DIR = ADAPTERS_DIR / "software_design_qlora"
TRAINING_REPORT_PATH = FINE_TUNED_DIR / "training_report.json"
TRAINING_LOG_PATH = FINE_TUNED_DIR / "training_log.csv"
TRAINING_SEED = 42

# Directories created by ensure_directories().
PROJECT_DIRS = (
    RAW_PDFS_DIR,
    DOMAIN_CORPUS_DIR,
    PROCESSED_DIR,
    DATASETS_DIR,
    NOTEBOOKS_DIR,
    SRC_DIR,
    ADAPTERS_DIR,
    BASELINE_DIR,
    FINE_TUNED_DIR,
    DECODING_DIR,
    SPECULATIVE_DECODING_DIR,
    QUANTIZATION_DIR,
    REPORTS_DIR,
)

# Import name -> pip name, for the notebook's dependency check.
REQUIRED_PACKAGES = {
    "torch": "torch",
    "transformers": "transformers",
    "peft": "peft",
    "trl": "trl",
    "bitsandbytes": "bitsandbytes",
    "accelerate": "accelerate",
    "datasets": "datasets",
    "pymupdf": "PyMuPDF",
    "langdetect": "langdetect",
    "rapidfuzz": "rapidfuzz",
    "pandas": "pandas",
    "matplotlib": "matplotlib",
}


def _is_inside_project(path: Path) -> bool:
    """Return True if `path` resolves to a location under the project root."""
    try:
        path.resolve().relative_to(PROJECT_ROOT)
    except ValueError:
        return False
    return True


def _configure_model_cache() -> Path:
    """Keep Hugging Face downloads outside the project; fail fast if overridden into it."""
    for var in ("HF_HOME", "HF_HUB_CACHE", "HF_DATASETS_CACHE", "TRANSFORMERS_CACHE"):
        value = os.environ.get(var)
        if value and _is_inside_project(Path(value).expanduser()):
            raise RuntimeError(
                f"{var}={value} points inside the project. Base model weights must "
                "stay outside AS-1; unset it or point it to a directory elsewhere."
            )
    hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    os.environ.setdefault("HF_HOME", str(hf_home))
    return hf_home.expanduser().resolve()


# Runs on import, before transformers is imported, so downloads use this cache.
HF_HOME = _configure_model_cache()


def _use_os_trust_store() -> bool:
    """Verify TLS against the operating system's certificate store (needed behind an inspecting proxy).

    Verification stays on; the proxy's CA is simply looked up where IT installed it instead of in certifi.
    """
    try:
        import truststore
    except ImportError:
        return False
    truststore.inject_into_ssl()
    return True


OS_TRUST_STORE_ACTIVE = _use_os_trust_store()


def ensure_directories() -> None:
    """Create every project directory that does not exist yet (idempotent)."""
    for directory in PROJECT_DIRS:
        directory.mkdir(parents=True, exist_ok=True)


def relative(path: Path) -> Path:
    """Return `path` relative to the project root for readable, portable output."""
    return Path(path).resolve().relative_to(PROJECT_ROOT)
