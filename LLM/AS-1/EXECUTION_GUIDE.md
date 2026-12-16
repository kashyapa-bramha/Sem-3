# Execution Guide: running Assignment 1B from the beginning

This guide covers both a full execution from a fresh kernel and the specific recovery path for restarting the kernel and resuming at Part C.3. Follow the relevant path in order. Every step says **what to run**, **what you should see** and **what to do if you do not**.

Values marked *(recorded run)* are what the author's run produced on an NVIDIA RTX 3500 Ada Laptop GPU (12 GB). Counts, parameter numbers and file sizes should match exactly; losses should match to about two decimals; **timings and tokens-per-second will differ** because laptop GPUs change their clock speed (the same measurement varied by factors of 1.1 to 4.7 between repeats in our runs).

> **Honest status of the project** (so you do not expect results that do not exist yet):
>
> - Complete and executed: Part A (A.1, A.2), B.1, B.2, C.1, C.2.
> - **B.3** (baseline vs fine-tuned): the generation and descriptive cells and `src/evaluation.py` exist, but the comparison table, the qualitative review and the conclusion are **not written**, and the generation cells have **not completed end to end yet** (the first attempt was interrupted). Expect to run them for the first time.
> - **C.3** (4-bit quantization and cost): the C.3 cells and `src/quantization.py` exist. A previous run has produced saved benchmark artifacts, but the current attempt stopped in the isolated phase with `AssertionError: another model is still on the GPU`. The recovery procedure in Section 3.1 explains how to restart the kernel and rerun C.3 without repeating Parts A, B, C.1 or C.2. Re-check the saved files and observations after the new run; do not assume old metrics describe the latest run.
> - **Optional extension**: not implemented.

---

## 0. What you need

| Item                          | Requirement                                                                                                                                                                                                                         |
| ----------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Operating system              | Windows with PowerShell (commands below are PowerShell)                                                                                                                                                                             |
| GPU                           | NVIDIA GPU with bfloat16 support (compute capability 8.0 or higher), recent driver. The recorded run used 12 GB; the largest section (C.3) keeps about 5 GB of model weights on the GPU at once (BF16 target, NF4 target and draft) |
| Python                        | **3.12 or newer**; the recorded run used 3.12.10 in `LLM\.venv`. Newer environments require compatible libraries and CUDA validation.                                                                                       |
| Disk                          | About 3.1 GB in the Hugging Face cache for the target model plus about 1 GB for the draft model, **outside** the project folder                                                                                               |
| Network                       | Needed for the first model download and for the Hub metadata check in section A.2                                                                                                                                                   |
| Inputs already in the project | `data/raw_pdfs/` (6 PDFs), `data/datasets/specifications/` (5 JSON files, the authored inputs of the instruction dataset), `instructions/`                                                                                    |

**While the heavy sections run, do not use the GPU for anything else** (games, other notebooks, other Python processes). Timing results are only meaningful on an otherwise idle GPU, and the laptop should be plugged in and not in a power-saving mode.

---

## 1. Environment

Paths below are relative to the project folder `LLM\AS-1`. The shared virtual environment is `LLM\.venv` (one level up).

### Step 1.1. Open the right folder

Open `LLM\AS-1` in VS Code, then open `notebooks/Assignment_1B.ipynb`.

### Step 1.2. Activate the **LLM** environment, not another one

```powershell
cd <path-to-repo>\LLM\AS-1
..\.venv\Scripts\Activate.ps1
python --version
python -c "import sys; print(sys.executable)"
```

Expected for the tested environment: `Python 3.12.x` and a path ending in `LLM\.venv\Scripts\python.exe`. Python 3.12 or newer passes the version check, but newer versions have not been validated end to end.

> **Common trap.** The repository root may contain a second environment (`Sem-3\.venv`, Python 3.14) that VS Code can select by default. Its Python version is acceptable, but this environment was missing PyTorch, Transformers, pandas and other dependencies when checked. Use the tested `LLM\.venv` or install and validate the dependencies in the selected environment before continuing.

### Step 1.3. Check the GPU and PyTorch

```powershell
nvidia-smi
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0), torch.cuda.is_bf16_supported())"
```

Expected *(recorded run)*: `2.12.1+cu132 True NVIDIA RTX 3500 Ada Generation Laptop GPU True`. **Do not continue if `is_available()` is `False`**; fix the PyTorch/CUDA installation first. Do not replace a working CUDA build of PyTorch with a CPU build.

### Step 1.4. Install the remaining packages

PyTorch is deliberately not in `requirements.txt` (the right CUDA build depends on your driver). Everything else is:

```powershell
python -m pip install --index-url https://pypi.org/simple -r requirements.txt
```

Expected: pip reports packages as already satisfied, or installs the missing ones. Libraries used in the recorded run: transformers 5.26.0, peft 0.22.0, trl 1.19.0, bitsandbytes 0.50.2, accelerate 1.16.0, datasets 5.2.0.

**Certificate or proxy errors.** If a download fails with `CERTIFICATE_VERIFY_FAILED ... self-signed certificate in certificate chain`, the network re-signs HTTPS traffic with a company certificate. `src/config.py` already tells Python to use the Windows certificate store when the `truststore` package is installed (it is listed in `requirements.txt`). Do not disable certificate verification. HTTP error 407 means the proxy wants credentials; fix that in the network/proxy settings and try again.

### Step 1.5. Select the notebook kernel

In VS Code: top-right of the notebook, **Select Kernel, Python Environments**, choose the entry for `LLM\.venv` (Python 3.12). If it is not listed, register it once:

```powershell
python -m ipykernel install --user --name llm-as1 --display-name "LLM AS-1 (.venv)"
```

then reload VS Code and select **LLM AS-1 (.venv)**.

### Step 1.6. Confirm the environment from inside the notebook

Run the first two code cells under **Part 0 - Setup**. Expected output includes:

- `Project root : AS-1`
- `HF cache outside project: True`
- `Python >= 3.12: True`
- `Missing packages: none`

`Using project venv (../.venv): False` identifies a different environment, not an unsupported Python version. If packages are missing, install them in the active kernel environment or select the tested environment (Step 1.5); then verify CUDA and bitsandbytes before running model workloads.

---

## 2. Optional: start from a clean state

If you want every result regenerated rather than reloaded, delete the **generated** files first. Run this yourself; nothing here touches the inputs. It keeps `data/raw_pdfs/`, `data/datasets/specifications/`, `instructions/`, `data/source_register.csv`, `src/`, the notebook and the Hugging Face model cache.

```powershell
cd <path-to-repo>\LLM\AS-1
Remove-Item data\domain_corpus\* -Exclude .gitkeep -Force
Remove-Item data\processed\*     -Exclude .gitkeep -Recurse -Force
Remove-Item data\datasets\*.jsonl, data\datasets\dataset_report.json -Force
Remove-Item data\benchmarks\*.jsonl -Force
Remove-Item models\adapters\software_design_qlora -Recurse -Force
foreach ($d in 'baseline','fine_tuned','decoding','speculative_decoding','quantization','reports') {
    Remove-Item "outputs\$d\*" -Exclude .gitkeep -Recurse -Force
}
```

If you skip this step, the benchmark sections of Part C **reuse their saved results** (see the table in Step 3, section C) instead of measuring again.

---

## 3. Running the notebook

Run the cells **top to bottom, one section at a time**: read the cell, run it, check the output against the "expect" lines below, then continue. Running the whole notebook with *Run All* should also work, but it takes a long time (in the recorded run the C.1 benchmark took about 40 minutes and the C.2 benchmark about 33 minutes) and a failure in the middle is harder to diagnose. B.3 and C.3 have never completed a full run, so expect to debug them.

Rules that save time:

- Later sections reuse names created by earlier cells (`config`, `pd`, `display`, `modeling`, `json`). A kernel restart clears all notebook variables and imported modules. For a **full run**, follow the section order in this guide. For the **C.3 recovery run**, use the exact restart sequence in Section 3.1; do not rerun Parts A, B, C.1 or C.2.
- The heavy sections should release their models when finished. If a cell fails after loading a model, **restart the kernel** before retrying, so model references and CUDA allocations are cleared.
- Do not edit `Assignment_1B.ipynb` from outside VS Code (a script, another editor) while it is open. VS Code can overwrite the file with its own copy and silently discard stored outputs.

### 3.1 Recovery procedure: restart the kernel and resume at C.3

Use this procedure when the C.3 isolated-phase cell fails with:

```text
AssertionError: another model is still on the GPU
```

A kernel restart clears Python model references and CUDA allocations owned by the notebook. You do **not** need to rerun the earlier experiments because their required outputs are saved on disk. You must, however, re-register the embedded modules and reinitialize the project environment because the restart clears imports and variables.

**Before restarting**

1. Save the notebook (`Ctrl+S`).
2. Do not delete the existing C.3 output files. The fresh run may replace them when `FORCE_RERUN_C3 = True`.
3. In VS Code, choose **Restart Kernel** from the notebook toolbar and confirm.

#### Recovery run — exact cells to execute

Run only the following code cells, in this order, in `notebooks/Assignment_1B.ipynb`. Cell numbers start at 1 and include Markdown cells; identify cells by section name and first line as well, because numbers can change when the notebook is edited.

**Stage 1 — Support Functions**

Under **Support Functions**, run the code cell for each section in order:

| Cell | Section                          | Identify by the first line             |
| ---: | -------------------------------- | -------------------------------------- |
|    3 | Module registration              | `import importlib.abc`               |
|    5 | Package initialization           | `%%embedded_module __init__`         |
|    7 | Project configuration            | `%%embedded_module config`           |
|    9 | Model access and runtime         | `%%embedded_module hf_runtime`       |
|   11 | Domain document collection       | `%%embedded_module data_collection`  |
|   13 | Corpus cleaning and validation   | `%%embedded_module data_cleaning`    |
|   15 | Hardware inspection              | `%%embedded_module hardware`         |
|   17 | Model selection                  | `%%embedded_module model_selection`  |
|   19 | Model loading and generation     | `%%embedded_module modeling`         |
|   21 | Evaluation prompts               | `%%embedded_module prompts`          |
|   23 | Instruction dataset preparation  | `%%embedded_module dataset_creation` |
|   25 | QLoRA fine-tuning                | `%%embedded_module fine_tuning`      |
|   27 | Baseline and adapter evaluation  | `%%embedded_module evaluation`       |
|   29 | Decoding benchmarks              | `%%embedded_module benchmarking`     |
|   31 | Speculative decoding             | `%%embedded_module speculative`      |
|   33 | Quantization and production cost | `%%embedded_module quantization`     |

Execute the cells in this table even if you are resuming only C.3. They register the Python modules used by the C.3 cells. Do not run the Markdown cells between them.

**Stage 2 — Assignment Workflow: Part 0 - Setup**

Execute the three code cells under **Part 0 - Setup**, in order:

| Cell | Identify by the code/comment                                         |
| ---: | -------------------------------------------------------------------- |
|   38 | `# Works whether the working directory is AS-1 or AS-1/notebooks.` |
|   39 | `import importlib.util` and the Python/dependency checks           |
|   40 | `# Hugging Face Online / Offline Execution Initialization`         |

Check cell 40 for the Hugging Face execution mode. It checks Hub access, not whether model files are cached. For an offline run, both the target and draft models must already be present in the local cache.

**Stage 3 — Part C Step 3: prepare the fixed prompts**

Under **PART C – Step 3 – 4-bit Quantization and Production Cost**, execute cell 91, identified by:

```python
# The fixed benchmark prompts: generated from the cleaned corpus (seed 42) and stored in a file.
```

This cell prepares or loads the ten fixed domain prompts and performs the prompt-file checks. Confirm that ten prompts are available before continuing. It also checks reproducible selection using the cleaned corpus, dataset specifications and dataset metadata, which must be present even when the prompt file already exists.

**Stage 4 — Verify GPU memory**

Execute cell 92, identified by:

```python
# GPU memory verification cell
```

Confirm that CUDA is available and BF16 is supported. Immediately before the isolated benchmark, the cell's **GPU allocated** value must be below **0.05 GiB** (approximately 51 MiB). This is memory allocated by the current PyTorch process, not total GPU usage. If it is higher, restart the notebook kernel and repeat the recovery steps. Other applications can consume GPU memory independently; check `nvidia-smi` and close competing workloads if needed.

**Stage 5 — Run the isolated phase**

Execute cell 93, identified by:

```python
# Isolated phase: each configuration alone on the GPU -> load time, weight memory, peak VRAM, outputs.
```

Set/keep `FORCE_RERUN_C3 = True` in the C.3 execution-control cell used by this notebook. This requests a fresh benchmark rather than reusing saved C.3 results. The isolated phase tests:

- BF16 baseline;
- 4-bit NF4;
- 4-bit NF4 + speculative decoding.

Each configuration is measured separately for model load time, weight memory, peak VRAM and generated outputs. Allow the cell to finish; do not interrupt it or start another GPU workload.

**Stage 6 — Complete the remaining C.3 cells**

After cell 93 completes successfully, execute the remaining cells in order:

| Cell | Identify by the exact comment / heading                                                                      | Purpose                                                                         |
| ---: | ------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------- |
|   94 | `# Timing phase: all models resident, configurations interleaved and rotated for every prompt, 3 repeats.` | Interleaved throughput and latency measurements.                                |
|   95 | `# The comparison table, per-prompt throughput and run-to-run spread.`                                     | Comparison table and per-prompt metrics.                                        |
|   96 | `# Output quality: compare the answers of the three configurations on the same prompts.`                   | Quality comparison using the same prompts.                                      |
|   97 | `### C.3 Observations and Recommendation`                                                                  | Markdown section; read and update the observations to match the latest results. |
|   98 | `# C.3 - Final benchmark observations and deployment recommendation`                                       | Cost calculation and deployment recommendation.                                 |
|   99 | `## Final Validation & Reproducibility Checks`                                                             | Markdown heading.                                                               |
|  100 | `# FINAL VALIDATION: C.3 Benchmark Results and Submission Artifacts`                                       | Final C.3 artifact and reproducibility checks.                                  |

Cells 97 and 99 are Markdown cells; they do not need to be executed. Review them and execute the code cells around them. If your notebook version numbers differ, use the comments/headings in the second column to identify the correct cells.

**Do not rerun these sections after the restart:**

- Part A.1 — Domain data collection and cleaning;
- Part A.2 — Baseline model output;
- Part B.1 — Instruction dataset;
- Part B.2 — QLoRA fine-tuning;
- Part B.3 — Baseline vs fine-tuned evaluation;
- Part C.1 — Decoding strategies;
- Part C.2 — Speculative decoding.

Their generated files and results are persisted on disk. Rerun them only if their source data, configuration, code or outputs have changed or are missing.

#### Expected C.3 output files

After a successful run, verify the files under `outputs/quantization/`, including:

- `quantization_benchmark.json`
- `comparison_table.csv`
- `comparison_table.md`
- `per_prompt_results.csv`

The JSON should contain the model/draft identifiers, quantization configuration, strategy, prompt-file reference and hash, GPU information, isolated measurements and timing records. The timing phase in this notebook stores one record per prompt/configuration with three repeat measurements inside each record; for ten prompts and three configurations, expect **30 records**, each with three latency samples (90 individual timed samples).

If the new run fails, do not set `FORCE_RERUN_C3 = False` merely to bypass the failed run. Fix the error, restart the kernel, repeat this recovery sequence and complete the benchmark before relying on its tables or recommendation.

### A.1 Domain data collection and cleaning (8 code cells)

**Does:** extracts the six PDFs page by page, cleans them, filters by length, duplication and language, and writes the corpus and an audit trail. The PDFs are only read.

**Writes:** `data/domain_corpus/*.txt` (6 files) and `data/processed/*` (statistics, removal log, language report, validation).

**Expect** *(recorded run)*:

- 6 PDFs (271 pages, 72,751 words) become 6 text files (234 pages, 64,257 words), a reduction of 11.7%.
- No document is rejected for length, duplication or language.
- All 14 automated corpus checks print `PASS`; the raw PDFs' SHA-256 hashes and modification times are unchanged.

**If it fails:** a missing PDF (`data/raw_pdfs/` must hold the six files) or a missing package (Step 1.4).

### A.2 Baseline model output (6 code cells; needs the GPU and the network)

**Does:** validates BF16 and 4-bit support on the GPU, scores candidate models with Hub metadata, loads the chosen model (`Qwen/Qwen2.5-1.5B-Instruct`) in BF16, reports its architecture and generates the baseline answers to the three fixed prompts with no system prompt (greedy, 300 tokens).

**First run only:** the model weights (about 3 GB) are downloaded into the Hugging Face cache; this needs the network and can take several minutes. Later runs reuse the cache.

**Writes:** `outputs/baseline/` (hardware report, model selection, architecture, `baseline_outputs.csv/json`).

**Expect** *(recorded run)*:

- BF16 matrix-multiply error against FP32 is below the 0.02 limit (0.0052); the NF4 test passes.
- Selected target `Qwen/Qwen2.5-1.5B-Instruct` (1,543,714,304 parameters, 28 layers, hidden size 1536) and draft `Qwen/Qwen2.5-0.5B-Instruct`; weights occupy about 2.88 GiB.
- The validation table shows 14 of 14 `PASS` and `Baseline validated: True`.
- **All three baseline answers stop at the 300-token limit** (finish reason `length`). This is expected, not an error.

**If it fails:** `Hub reachable` is `False` (network or proxy, Step 1.4), or a CUDA out-of-memory error (close other GPU programs, restart the kernel).

### B.1 Instruction dataset (6 code cells; CPU only)

**Does:** builds instruction/response pairs from the cleaned corpus using the specifications in `data/datasets/specifications/`, validates them, removes duplicates, splits 80/20 with seed 42 and saves the JSONL files. The model tokenizer is read from the local cache (so A.2 must have run once).

**Writes:** `data/datasets/instruction_dataset.jsonl`, `train.jsonl`, `eval.jsonl`, `dataset_metadata.jsonl`, `dataset_report.json`.

**Expect** *(recorded run)*:

- 142 specifications become 142 pairs; every validation step keeps 142 (nothing is removed).
- The negative self-test reports all 14 injected defects as `detected`.
- Split: **113 train / 29 eval**; no question appears on both sides; the largest answer overlap across the split is 0.0.
- Average response 61.5 words (77.3 tokens); longest training example 299 tokens.
- On-disk check: the three files have exactly the keys `instruction` and `response` (metadata is in a separate file).

**If it fails:** `local_files_only` tokenizer errors mean the model files are not cached yet; run A.2 first.

### B.2 QLoRA fine-tuning (4 code cells; heavy, needs the GPU)

**Does:** loads the base model in 4-bit NF4 (double quantization, bfloat16 compute), attaches **Adapter B** (r=16, alpha=32, `q_proj` and `v_proj`, dropout 0.05, no bias), trains for 3 epochs with `SFTTrainer` on `train.jsonl` and validates on `eval.jsonl`, then saves only the adapter. The adapter settings are fixed by the assignment and must not be changed to make training fit.

**Writes:** `models/adapters/software_design_qlora/` (adapter config and weights), `outputs/fine_tuned/training_report.json`, `training_log.csv`, `loss_curve.png`.

**Expect** *(recorded run)*:

- Target modules found in all 28 layers; **2,179,072 trainable parameters** (0.1412% of the base model) equal to the count predicted from the module shapes.
- All 113 + 29 examples validate (chat template, no system turn, nothing truncated).
- 24 optimizer steps; validation loss about **2.60 before training and about 2.46 after** (2.4614 and 2.4618 in two runs). Training is close to, but not bit-for-bit, reproducible.
- Peak GPU memory about 3 GiB allocated; training time 85 to 160 s in two runs.
- Saved adapter about 4.2 MiB, 112 tensors, `matches Adapter B: True`, `contains base-model weights: False`.

### B.3 Baseline vs fine-tuned evaluation (**incomplete**)

**What exists:** a methodology cell and two code cells that generate answers with the base model and with base + adapter at 300 and 1024 new tokens, in BF16 and in NF4, check fairness conditions (same prompts and formatting, adapter switched off reproduces the base answers, BF16 base reproduces the Part A text) and save the raw answers to `outputs/fine_tuned/eval_baseline_*.json` and `eval_finetuned_*.json`. A second cell prints descriptive counts.

**What is missing:** the comparison table (Prompt | Baseline Output | Fine-tuned Output | Evaluation | Observation), the qualitative review with quoted evidence, and the conclusion about improvements and degradations. The helper functions for them are in `src/evaluation.py`.

**Expect when you run the two cells:** the consistency table shows `True` for each check; this has **not been run to completion before**, so report any error rather than working around it. The generation is slow (two precisions, two token limits, base and adapter).

### C.1 Decoding strategies (5 code cells; reuses or measures)

**Does:** compares greedy, beam search (4 beams), top-k (50), top-p (0.90) and temperatures 0.2, 0.7 and 1.0 on the three prompts with `max_new_tokens = 150`, seeds fixed (42, plus four more seeds for diversity), with a warm-up and interleaved repeated timing.

**Switch:** `RERUN_BENCHMARK` in the first C.1 cell.

- Default: measures if `outputs/decoding/decoding_benchmark.json` does not exist, otherwise **loads the saved results**.
- Set it to `True` to measure again (about 40 minutes in the recorded run; the GPU must be idle).

**Writes:** `outputs/decoding/` (`decoding_benchmark.json/csv`, `benchmark_table.md`, `seed_sweep.json`).

**Expect** *(recorded run)*:

- 21 benchmark records and 60 extra-seed generations; every response ends at the 150-token limit.
- Repeated generations give identical text (seeded sampling is reproducible); all checks `True`.
- Median speed 12 to 14 tokens/s across strategies with large spread: the speed differences between strategies are within timing noise.
- The written recommendation is **greedy decoding**, supported by quoted errors from the high-randomness settings.

### C.2 Speculative decoding (5 code cells; heavy, needs the GPU)

**Does:** loads the target (1.5B) and the draft (0.5B) together, checks compatibility (same vocabulary, end-of-sequence and padding ids), refuses beam search (assisted generation supports only greedy and sampling in the installed Transformers), and benchmarks the library default draft length plus fixed lengths 2, 4, 8 and 20 against the target alone, with acceptance statistics from separate untimed runs.

**Switch:** it measures when `outputs/speculative_decoding/speculative_benchmark.json` does not exist, otherwise loads it (`RERUN_C2` in the first cell). Delete the file to measure again.

**Writes:** `outputs/speculative_decoding/` (`speculative_benchmark.json/csv`, `comparison_by_setting.md`).

**Expect** *(recorded run)*:

- Both models fit together (2.88 GiB for the target alone, 3.80 GiB with the draft); the compatibility table is all `True`; the beam-search request is refused with an error message.
- **Speculative decoding is slower than the target alone in every prompt and setting** (median change from -15.9% to -72.8%); a draft step costs about 1.04 of a target step; acceptance 19% to 62%.
- The assisted text equals the target's text in only 4 of 15 cases.
- Your absolute speeds will differ; the **conclusion** (no speed-up for this pair) is the thing to check.

### C.3 4-bit quantization and production cost (**incomplete**)

**What exists:** a methodology cell and five code cells: a fixed prompt file (`data/benchmarks/quantization_prompts.jsonl`, ten corpus-grounded questions, two per knowledge area, seed 42), an isolated phase (load time, weight memory, peak VRAM for BF16, NF4 and NF4 + speculative decoding, each alone on the GPU), an interleaved timing phase, the comparison table with the assignment's cost formula, and a quality comparison.

**What is missing:** it has **never completed**, so there are no results; the observations and the 2 to 3 sentence deployment recommendation are not written.

**Expect when you run it:** it measures when `outputs/quantization/quantization_benchmark.json` does not exist (`RERUN_C3`). If NF4 + speculative decoding cannot run, the notebook reports that configuration as **unavailable** rather than estimating it.

**Cost, read carefully:** the assignment gives hourly rates only for a **T4 (Rs 3.50)** and an **A100 (Rs 12.00)**. Your GPU is neither, and no rate is invented for it. The cost columns apply the assignment's *assumed* rates to the throughput measured on **your** GPU: they show how the formula ranks the configurations, not what the workload would cost on a T4 or A100.

**Open question:** `data/benchmarks/` also contains `benchmark_prompts.json` (ten prompts with ids `BP01`..., not produced by the notebook's code). The notebook uses `quantization_prompts.jsonl`. Decide which prompt file is the one to submit before the final run and remove the other (or change `QUANTIZATION_PROMPTS_PATH` in `src/config.py`).

### Optional extension

Not implemented (adapter + 4-bit + speculative decoding).

---

## 4. Final validation checklist

Run these in `LLM\AS-1` after the notebook has been executed.

**4.1 Source files compile**

```powershell
python -m compileall -q src
```

Expect no output.

**4.2 Dataset files are well formed**

```powershell
python -c "import json; from pathlib import Path; d=Path('data/datasets'); [print(f, sum(1 for _ in open(d/f,encoding='utf-8')), sorted({k for l in open(d/f,encoding='utf-8') for k in json.loads(l)})) for f in ('instruction_dataset.jsonl','train.jsonl','eval.jsonl')]"
```

Expect `142`, `113`, `29` lines, each with keys `['instruction', 'response']`.

**4.3 Only the adapter is stored, not base-model weights**

```powershell
Get-ChildItem models\adapters\software_design_qlora | Select-Object Name, Length
```

Expect `adapter_config.json`, `adapter_model.safetensors` (about 4.4 MB) and a small `README.md`. Anything of hundreds of MB means base weights were saved by mistake.

**4.4 Outputs exist**

```powershell
Get-ChildItem outputs -Recurse -File | Where-Object Name -ne '.gitkeep' | Select-Object FullName
```

Expect files under `baseline`, `fine_tuned`, `decoding` and `speculative_decoding`; `quantization` only once C.3 has completed.

**4.5 No personal paths or stray warnings are stored in the notebook**

```powershell
(Select-String -Path notebooks\Assignment_1B.ipynb -Pattern $env:USERNAME).Count
```

Expect `0`. Library warnings printed to the error stream (for example the Hugging Face symlink warning, which contains your home folder) can end up in stored outputs; clear those outputs (cell menu, *Clear Outputs*) or re-run the cell with the warning suppressed before exporting.

**4.6 Every section has real results and no placeholder**

Search the notebook for the words `Pending` and `Not implemented`; they should appear nowhere except the Optional extension, if you leave it out.

**4.7 Honesty check.** Every number in a written observation must match the output above it. Re-read each *Observations* cell after a re-run: if timings or losses differ in the second decimal or more, update the text rather than the output.

---

## 5. Export

After a complete, error-free run (including the refreshed C.3 isolated phase, timing phase, comparison and final validation):

```powershell
python -m jupyter nbconvert --to html notebooks\Assignment_1B.ipynb --output-dir outputs\reports
```

Expect `outputs\reports\Assignment_1B.html`.

**Deliverables:**

| Deliverable                               | Location                                                                            |
| ----------------------------------------- | ----------------------------------------------------------------------------------- |
| Executed notebook with written inferences | `notebooks/Assignment_1B.ipynb`                                                   |
| HTML export                               | `outputs/reports/Assignment_1B.html`                                              |
| Instruction dataset                       | `data/datasets/instruction_dataset.jsonl` (plus `train.jsonl`, `eval.jsonl`)  |
| Cleaned domain corpus                     | `data/domain_corpus/*.txt`                                                        |
| Trained LoRA adapter                      | `models/adapters/software_design_qlora/`                                          |
| Benchmark results                         | `outputs/decoding/`, `outputs/speculative_decoding/`, `outputs/quantization/` |

---

## 6. Troubleshooting

| Symptom                                                                    | Likely cause                                                                              | Fix                                                                               |
| -------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------- |
| `ModuleNotFoundError: No module named 'torch'` (or pandas, transformers) | The notebook or terminal is using `Sem-3\.venv` (Python 3.14), which has no ML packages | Step 1.2 and 1.5: use `LLM\.venv`                                               |
| `CERTIFICATE_VERIFY_FAILED ... self-signed certificate`                  | A proxy re-signs HTTPS traffic                                                            | Install `truststore` (in `requirements.txt`); keep verification on            |
| `407 Proxy authentication required`                                      | Proxy needs credentials                                                                   | Fix the proxy settings; downloads resume automatically                            |
| `Hugging Face Hub reachable: False` in A.2                               | No network or proxy problem                                                               | Restore access, re-run the cell                                                   |
| `local_files_only` / tokenizer not found in B.1                          | Model files not in the cache yet                                                          | Run A.2 first                                                                     |
| `torch.cuda.OutOfMemoryError`                                            | Another program holds GPU memory, or a failed cell left models loaded                     | Close other GPU programs, **restart the kernel**, re-run the section        |
| `bitsandbytes` import or CUDA errors                                     | Wrong package build for the driver                                                        | Check `python -m bitsandbytes`; keep the CUDA build of PyTorch                  |
| Timing numbers differ from this guide                                      | Laptop GPU clock changes with temperature and power                                       | Plug in, idle the GPU, compare ratios within one run, update the observation text |
| Stored outputs disappeared                                                 | The notebook was changed on disk while open in VS Code                                    | Run the sections again; edit the notebook only inside VS Code                     |
| `FileNotFoundError: decoding_benchmark.json`                             | Old version of the C.1 setup cell                                                         | The current cell measures when the file is missing; pull the latest notebook      |
| Huge symlink warning from `huggingface_hub` on Windows                   | Developer Mode is off                                                                     | Harmless; it only affects cache disk usage                                        |

---

## 7. Optional: run the whole notebook without the VS Code interface

Used during development for single sections. It runs every cell and stores the outputs in place; it needs the GPU idle for the whole run and the file closed in VS Code.

```powershell
python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 notebooks\Assignment_1B.ipynb
```

Run it from `LLM\AS-1` with the `LLM\.venv` activated so the `python3` kernel is that environment.
