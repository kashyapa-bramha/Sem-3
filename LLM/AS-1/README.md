# Assignment 1B: Domain LLM Adaptation and Production Optimization

**Domain:** Software Design Principles (SOLID, object-oriented design patterns, software architecture, design quality attributes, coding best practices).

One model family is carried through the whole assignment: `Qwen/Qwen2.5-1.5B-Instruct` (target) with `Qwen/Qwen2.5-0.5B-Instruct` as the draft model for speculative decoding.

```text
PDFs -> cleaned corpus -> instruction dataset -> QLoRA adapter -> compared with the base model
                                      \-> decoding strategies -> speculative decoding -> 4-bit quantization and cost
```

The single consolidated submission is the notebook `notebooks/Assignment_1B.ipynb`. Reusable logic lives in `src/`.

**To run everything from the beginning, follow [EXECUTION_GUIDE.md](EXECUTION_GUIDE.md).**

---

## Status

| Part | Content | Code | Notebook section | State |
|---|---|---|---|---|
| A.1 | PDF extraction, cleaning, length / duplicate / language filters | `data_collection.py`, `data_cleaning.py` | Part A.1 | Executed |
| A.2 | Hardware validation, model selection, BF16 baseline on 3 prompts | `hardware.py`, `model_selection.py`, `modeling.py`, `prompts.py` | Part A.2 | Executed (14 of 14 validation checks) |
| B.1 | Instruction dataset from the corpus, validation, 80/20 split | `dataset_creation.py` | Part B Step 1 | Executed (142 pairs, 113 train / 29 eval) |
| B.2 | QLoRA fine-tuning, Adapter B | `fine_tuning.py` | Part B Step 2 | Executed |
| B.3 | Baseline vs fine-tuned comparison | `evaluation.py` | Part B Step 3 | **Incomplete**: generation cells written, comparison table, review and conclusion not written |
| C.1 | Decoding strategies and sampling | `benchmarking.py` | Part C Step 1 | Executed |
| C.2 | Speculative decoding | `speculative.py` | Part C Step 2 | Executed |
| C.3 | 4-bit quantization and production cost | `quantization.py` | Part C Step 3 | **Incomplete**: cells written, benchmark not completed, no results |
| Optional | Adapter + 4-bit + speculative decoding | none | Optional extension | Not implemented |

Nothing in a written observation is estimated: the numbers come from the executed outputs above each observation. Where a configuration could not be run it is reported as unavailable, not filled in.

---

## Results recorded so far

Measured on an NVIDIA RTX 3500 Ada Laptop GPU (12 GB). Speeds are indicative only: this GPU changes its clock speed during a run, and repeats of the same measurement varied by factors of 1.1 to 4.7.

| Step | Finding |
|---|---|
| A.1 | 6 PDFs (271 pages, 72,751 words) became 6 text files (234 pages, 64,257 words); nothing rejected; raw PDFs unchanged |
| A.2 | Baseline answers saved and validated; all three answers reach the 300-token limit and are cut off |
| B.1 | 142 corpus-grounded pairs, all verbatim from the corpus; train/eval share no question and no answer text. Answers are excerpts, so the dataset teaches corpus wording |
| B.2 | 2,179,072 trainable parameters (0.14%); validation loss 2.60 to 2.46 over 24 steps; peak memory about 3 GiB; adapter 4.2 MiB |
| C.1 | All responses reach the 150-token limit; sampling at temperature 1.0 or with top-k 50 produced factual errors (for example the Dependency Inversion Principle called "Don't Repeat Yourself"); **greedy decoding recommended** |
| C.2 | Speculative decoding was **slower than the target alone in every case** (-3% to -81%): a draft step costs about 1.04 of a target step and acceptance was 19% to 62%; the assisted text differed from the target's in 11 of 15 cases |

---

## Quick start

```powershell
cd <repo>\LLM\AS-1
..\.venv\Scripts\Activate.ps1                      # tested LLM environment (Python 3.12)
python -m pip install --index-url https://pypi.org/simple -r requirements.txt
```

Open `notebooks/Assignment_1B.ipynb`, select the **`LLM\.venv`** kernel, and run the sections in order. The guide gives, for every section, what it does, what it writes, what to expect and what to do when it fails.

The setup check accepts Python 3.12 or newer. Python 3.14 is not yet validated end to end for this project; install compatible ML packages in that kernel and verify CUDA and bitsandbytes before using it.

PyTorch is not in `requirements.txt` because the right CUDA build depends on your driver; the development environment has `torch 2.12.1+cu132`. `torch.cuda.is_available()` must be `True` before anything that loads a model.

---

## Project structure

```text
LLM/
|-- .venv/                         Python 3.12 environment used for everything
`-- AS-1/
    |-- README.md                  This file
    |-- EXECUTION_GUIDE.md         Step-by-step run and validation guide
    |-- requirements.txt
    |-- instructions/              Supplied assignment documents (read-only)
    |-- data/
    |   |-- raw_pdfs/              The 6 source PDFs (never modified)
    |   |-- source_register.csv    Source and licence register
    |   |-- domain_corpus/         Cleaned text, one file per PDF (A.1 output)
    |   |-- processed/             A.1 audit trail: statistics, removal log, language report, validation
    |   |-- datasets/
    |   |   |-- specifications/    Authored question and anchor specifications (B.1 input)
    |   |   |-- instruction_dataset.jsonl, train.jsonl, eval.jsonl   (only "instruction" and "response")
    |   |   |-- dataset_metadata.jsonl, dataset_report.json          (traceability and statistics)
    |   `-- benchmarks/            Fixed prompt file(s) for C.3
    |-- notebooks/
    |   `-- Assignment_1B.ipynb    The submission notebook
    |-- src/
    |   |-- config.py              Central paths, model ids, TLS setup
    |   |-- data_collection.py     PDF text extraction
    |   |-- data_cleaning.py       Noise removal, filters, validation
    |   |-- hardware.py            GPU inspection, BF16 and 4-bit checks
    |   |-- model_selection.py     Candidate scoring, draft-model compatibility
    |   |-- modeling.py            Model loading, prompt rendering, timed generation
    |   |-- prompts.py             The 3 evaluation prompts used in every part
    |   |-- dataset_creation.py    B.1
    |   |-- fine_tuning.py         B.2
    |   |-- evaluation.py          B.3
    |   |-- benchmarking.py        C.1
    |   |-- speculative.py         C.2
    |   `-- quantization.py        C.3
    |-- models/adapters/software_design_qlora/   Trained LoRA adapter only
    `-- outputs/
        |-- baseline/              A.2
        |-- fine_tuned/            B.2 report, loss curve, B.3 outputs
        |-- decoding/              C.1
        |-- speculative_decoding/  C.2
        |-- quantization/          C.3
        `-- reports/               HTML export
```

Paths are resolved from the project root by `src/config.py`; the notebook prints project-relative paths only.

---

## Design decisions that apply everywhere

- **Same prompts, same formatting.** The three evaluation prompts live in `src/prompts.py`. The chat template inserts a default system sentence when none is given; `modeling.render_prompt` removes it so that no system prompt is used in the baseline, in training, or in any benchmark.
- **Decoding built from scratch.** The model's own defaults (sampling, repetition penalty 1.1) are overridden in every run, so a setting never leaks in from the model configuration.
- **Fixed seeds.** Dataset split, training and every sampled generation use fixed seeds (42; extra seeds only for the diversity sweep).
- **Honest timing.** Time is measured around `generate` only, with the GPU synchronised, warm-up runs, repeated and order-rotated measurements, and the median reported with its spread.
- **No base-model weights in the project.** Weights live in the Hugging Face cache outside `AS-1`; only the LoRA adapter is saved under `models/adapters/`. `src/config.py` refuses a cache location inside the project.
- **Certificate verification stays on.** Behind a company proxy, Python is pointed at the Windows certificate store (`truststore`); verification is never disabled.
- **Cost uses only the assignment's rates.** The assignment assumes T4 at Rs 3.50/hour and A100 at Rs 12.00/hour. The machine used here is neither and no rate is invented for it (see C.3 in the guide).

---

## Known limitations and open items

1. **B.3 and C.3 are incomplete** (see Status). Their code runs have not completed end to end, so no result from them should be quoted.
2. **Two benchmark prompt files** exist in `data/benchmarks/`: `quantization_prompts.jsonl` (generated by the notebook's code from the cleaned corpus, used by C.3) and `benchmark_prompts.json` (not produced by the code). Decide which one is submitted and remove the other.
3. **The instruction dataset is extractive.** Questions and anchors were written by the AI coding assistant after reading the corpus; no external LLM was called, and each answer is copied verbatim from the corpus. Train and validation records come from the same six documents, so validation loss overstates generalisation.
4. **Timing noise.** All speed figures come from a laptop GPU with a varying clock; only comparisons made inside one run are meaningful.
5. **Small samples.** The qualitative comparisons use three prompts (ten in C.3) and one greedy answer per setting; verdicts were written by the AI assistant, not by a domain expert.
6. **Optional extension** is not implemented.

---

## Deliverables

| Deliverable | Location |
|---|---|
| Notebook with outputs and written inferences | `notebooks/Assignment_1B.ipynb` |
| HTML export | `outputs/reports/Assignment_1B.html` (create after a complete run) |
| Instruction dataset | `data/datasets/instruction_dataset.jsonl` (with `train.jsonl`, `eval.jsonl`) |
| Cleaned domain corpus | `data/domain_corpus/*.txt` |
| Trained LoRA adapter | `models/adapters/software_design_qlora/` |
| Benchmark results | `outputs/decoding/`, `outputs/speculative_decoding/`, `outputs/quantization/` |
