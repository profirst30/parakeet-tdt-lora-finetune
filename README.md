# Parakeet v3 LoRA Fine-Tuning for Local GGUF Dictation (Hex)

End-to-end pipeline to fine-tune NVIDIA's multilingual **`nvidia/parakeet-tdt-0.6b-v3`** (FastConformer-TDT, 638M parameters) on personal **French/English code-switched (Franglais)** speech using **LoRA on Google Colab**, evaluate against catastrophic forgetting on `google/fleurs`, and export a quantized **`Q8_0` GGUF** model for zero-latency local dictation in [Hex](https://github.com/anomalyco/hex) (`transcribe.cpp`).

---

## Highlights

- **Pure-PyTorch Encoder LoRA (`1.73%` trainable params)**: Injects `LoRALinear(r=16, alpha=32)` across all 192 FastConformer attention & FFN projections, folds weights back into vanilla `nn.Linear` layers (`max_diff = 1.32e-07`), and exports a native `.nemo` checkpoint with zero inference latency overhead.
- **Controlled Ablation (`BatchNorm1d` micro-batch bug)**: Demonstrates how unfrozen `BatchNorm1d` running statistics on `batch_size=2` cause catastrophic forgetting on general French (`5.42% → 9.19%` WER on `FLEURS FR`), and how freezing `BatchNorm` in `.eval()` (`drift = 0.00`) + `lr=5e-5` eliminates forgetting (`5.26%`) while improving all personal test/validation metrics.
- **End-to-End GGUF `Q8_0` Deployment & Verification**: Compiles `handy-computer/transcribe.cpp`, converts the merged `.nemo` to `F32` GGUF, quantizes to `Q8_0` (**2.51 GB → 705.3 MB, -72%**), and benchmarks the actual `Q8_0` binary directly on the held-out test set.
- **Automated Cloud Orchestration**: Reproducible single-command training and GGUF export jobs via `google-colab-cli` (plus standalone Jupyter notebooks for interactive Colab use).

---

## Benchmark Results & Ablation Study

*Dataset v1: 100 `train` clips (15.0 min), 26 `val` clips (4.3 min), 19 `test` clips (2.7 min) with strict recording-level splitting (0 data leakage) + 50 public French test clips from `google/fleurs` (`fr_fr`).*

| Metric | Baseline (FP32) | LoRA v1 (`BN unfrozen, lr=2e-4`) | LoRA v1.1 (`BN frozen, lr=5e-5`) | **LoRA v1.1 GGUF `Q8_0` (Hex)** | Final Delta vs Baseline |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Model Size** | 2.51 GB | 2.51 GB | 2.51 GB | **705.3 MB (3.6× smaller)** | **-72%** |
| **TEST — Raw WER (PnC)** | 24.40% | 27.61% | 23.59% | **21.45%** | **-2.95 pts** |
| **TEST — Normalized WER** | 16.94% | 18.28% | 16.67% | **15.32%** | **-1.62 pts** |
| **TEST — Normalized CER** | 8.66% | 9.47% | **8.25%** | **8.30%** | **-0.36 pts** |
| **VAL — Raw WER (PnC)** | 34.86% | 32.90% | **31.59%** | — | **-3.27 pts** |
| **VAL — Normalized WER** | 22.41% | 21.58% | **19.44%** | — | **-2.97 pts** |
| **VAL — Normalized CER** | 13.95% | 12.72% | **12.10%** | — | **-1.85 pts** |
| **FLEURS FR — Norm. WER** | 5.42% | 9.19% *(forgetting)* | **5.26%** | — | **-0.16 pts (0 forgetting)** |

![LoRA v1.1 Learning Curves](results/lora_v1_1_learning_curves.png)

### Key Findings

1. **Micro-batch `BatchNorm1d` drift**: Freezing `requires_grad` does not freeze `BatchNorm1d` running statistics in `.train()` mode. On `batch_size=2`, updating `running_mean`/`running_var` degraded general French WER by `+3.77 pts` and caused an epoch-2 spike (`44.84%` val WER). Enforcing `BatchNorm.eval()` per epoch (`max drift = 0.00`) with `lr=5e-5` completely resolved this.
2. **Near-lossless `Q8_0` quantization**: Quantizing 225 large weight matrices to `q8_0` (558.1 MB) while retaining 48 sensitive tensors in `f16` (144.0 MB) and 424 norm/bias tensors in `f32` reduces size by 72% with only `+0.05 pts` CER delta (`8.25% → 8.30%`).

---

## Pipeline Architecture

```text
[NeetoRecord API v2] ─► 01_fetch_neetorecord.py ─► 02_segment_from_transcript.py ─┐
                                                                                  ├─► 04_review_ui.py ─► 05_build_splits.py
[Hex History / Mic ] ─► 03_import_hex.py ─────────────────────────────────────────┘                           │
                                                                                                              ▼
[Hex Windows (GGUF)] ◄─ 09_export_gguf_remote.py (transcribe.cpp Q8_0) ◄─ 08_train_lora_remote.py (Colab T4) ◄┘
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for detailed design rationale.

---

## Repository Layout

```text
├── configs/
│   ├── lora_parakeet_v3.yaml          # Versioned LoRA & training hyperparameters
│   └── glossary.example.txt           # Template domain glossary (copy to glossary.txt)
├── docs/
│   └── ARCHITECTURE.md                # Technical design decisions & ablation summary
├── notebooks/
│   ├── 01_baseline_eval_colab.ipynb   # Interactive Colab Baseline evaluation
│   └── 02_lora_finetune_colab.ipynb   # Interactive Colab LoRA training & evaluation
├── results/
│   ├── lora_v1_learning_curves.png    # v1 ablation curves
│   └── lora_v1_1_learning_curves.png  # v1.1 curves (BatchNorm frozen)
├── scripts/
│   ├── common.py                      # Canonical schemas, ffmpeg 16kHz mono conversion
│   ├── lora_module.py                 # Pure-PyTorch LoRALinear & weight-folding utilities
│   ├── 01_fetch_neetorecord.py        # NeetoRecord External API v2 ingestion
│   ├── 02_segment_from_transcript.py  # Whisper quality filtering & 3-15s cue merging
│   ├── 03_import_hex.py               # Read-only Hex Windows history inspector & prompt extractor
│   ├── 04_review_ui.py                # Local FastAPI review studio + browser mic recorder
│   ├── 05_build_splits.py             # Leak-free recording-grouped NeMo manifest builder
│   ├── 06_evaluate.py                 # WER/CER (raw & norm), FR->EN drift, glossary recall
│   ├── 07_package_for_colab.py        # Packages approved WAVs + manifests into one ZIP
│   ├── 08_train_lora_remote.py        # Remote Colab T4 LoRA training, merge & eval script
│   ├── 09_export_gguf_remote.py       # Remote Colab CPU merge -> transcribe.cpp GGUF Q8_0 export
│   ├── run_colab_job.py               # End-to-end training orchestrator via google-colab-cli
│   └── run_gguf_export_job.py         # End-to-end GGUF Q8_0 export orchestrator
└── tests/
    ├── test_pipeline.py               # Cue parsing, Whisper filtering, leakage assertions
    └── test_evaluation.py             # WER/CER, language-drift, glossary recall unit tests
```

---

## Quick Start

### Prerequisites
- Python 3.11+, [`uv`](https://docs.astral.sh/uv/), `ffmpeg` on `PATH`
- Optional for CLI cloud runs: [`google-colab-cli`](https://github.com/googlecolab/google-colab-cli) (`uv tool install google-colab-cli`)

### 1. Local Setup & Data Curation

```bash
uv sync --extra dev
cp .env.example .env                     # Add NEETORECORD_SUBDOMAIN and NEETORECORD_API_KEY
cp configs/glossary.example.txt configs/glossary.txt

# Fetch recordings, filter/segment to 3-15s 16kHz mono WAVs, and review locally
uv run python scripts/01_fetch_neetorecord.py --download-all --limit 10
uv run python scripts/02_segment_from_transcript.py
uv run python scripts/04_review_ui.py    # Open http://127.0.0.1:8765

# Build leak-free NeMo manifests and package for Colab
uv run python scripts/05_build_splits.py
uv run python scripts/07_package_for_colab.py
```

### 2. Train LoRA on Colab T4 & Export GGUF `Q8_0`

```bash
# Train LoRA v1.1 on Colab T4, merge weights, evaluate on TEST/VAL/FLEURS FR, and download adapter
uv run python scripts/run_colab_job.py

# Merge adapter -> .nemo -> transcribe.cpp F32 GGUF -> Q8_0 GGUF & evaluate binary
uv run python scripts/run_gguf_export_job.py
```

*(Alternatively, run `notebooks/01_baseline_eval_colab.ipynb` and `notebooks/02_lora_finetune_colab.ipynb` interactively in Google Colab.)*

### 3. Deploy in Hex (Windows)

1. Enable custom models in Hex: **Settings → Labs → Custom models** (or `hex labs on custom-models`).
2. In the speech model picker, choose **Add model file…** and select `models/parakeet-v3-lora-v1_1-Q8_0.gguf`.

### 4. Run Tests & Linter

```bash
uv run pytest -v
uv run ruff check scripts tests
```

---

## License

MIT — see [LICENSE](LICENSE).
