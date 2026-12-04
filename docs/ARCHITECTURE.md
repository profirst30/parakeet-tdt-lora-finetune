# Architecture & Engineering Decisions

This document summarizes the core technical decisions behind fine-tuning `nvidia/parakeet-tdt-0.6b-v3` with LoRA and deploying the resulting model as a quantized `Q8_0` GGUF binary in [Hex](https://github.com/anomalyco/hex) (`transcribe.cpp`).

---

## 1. Target Model & Runtime Format (`Parakeet v3` → `GGUF Q8_0`)

- **Model**: `nvidia/parakeet-tdt-0.6b-v3` (FastConformer-TDT, ~638M parameters, 25 European languages including French and English).
- **Target runtime**: Hex on Windows runs [`handy-computer/transcribe.cpp`](https://github.com/handy-computer/transcribe.cpp) and loads quantized GGUF models (`parakeet-tdt-0.6b-v3-Q8_0.gguf`), validating `general.architecture == "parakeet"` and supported tensor dtypes (`F32`, `F16`, `Q8_0`).
- **Export path**: Merge LoRA adapters back into standard PyTorch `nn.Linear` weights → save native `.nemo` checkpoint → convert via `convert-parakeet.py` (`F32` GGUF, 2.51 GB) → quantize via `transcribe-quantize --quant Q8_0` (705.3 MB).

---

## 2. Data Curation & Leak-Free Splitting

1. **Cross-model teacher labeling + human review**: Initial timestamped transcripts are ingested from the NeetoRecord External API v2 (Whisper-based transcription via Lemonfox) rather than Parakeet itself, avoiding correlated self-bias. Every training/evaluation clip is verified in a local keyboard-driven review UI (`scripts/04_review_ui.py`).
2. **Automated Whisper metadata filtering**: Segments with `no_speech_prob > 0.6` (silence/noise) or `compression_ratio > 2.4` (Whisper repetition hallucinations) are dropped before review. Remaining cues are merged on natural sentence boundaries into 3–15 s utterances (16 kHz mono 16-bit PCM WAV) and sorted by ascending `avg_logprob` so uncertain jargon/code-switched utterances are reviewed first.
3. **Strict PnC preservation**: Labels preserve natural capitalization and punctuation so fine-tuning does not degrade Parakeet v3's native Punctuation & Capitalization (PnC) capability.
4. **Recording-level grouping**: `scripts/05_build_splits.py` assigns whole `recording_id` groups to `train`, `val`, or `test` and enforces a hard assertion verifying zero overlap across splits (preventing acoustic or topic data leakage).

---

## 3. Pure-PyTorch Encoder LoRA & Exact Weight Folding

- `scripts/lora_module.py` implements `LoRALinear` directly in PyTorch rather than wrapping NeMo with an external PEFT adapter framework:
  - Freezes all 638M base parameters (encoder, LSTM prediction network, TDT joint network).
  - Injects `LoRALinear(r=16, alpha=32, dropout=0.05)` into the 192 attention and feed-forward linear projections (`linear_q`, `linear_k`, `linear_v`, `linear_out`, `linear1`, `linear2`) of `asr_model.encoder` (**11.01M trainable params = 1.73%**).
  - Initializes $A$ with Kaiming uniform and $B = 0$ so step 0 matches the pretrained baseline exactly.
  - Folds $W \leftarrow W + \frac{\alpha}{r}(B \cdot A)$ back into plain `nn.Linear` modules prior to `.nemo` export, verified by a forward-pass numerical equivalence check (`max_diff = 1.32e-07` on GPU).

---

## 4. Micro-Batch `BatchNorm1d` Freezing (Ablation v1 → v1.1)

During v1 training (`batch_size=2`, `accumulate_grad_batches=4`, `lr=2e-4`), the held-out public non-regression benchmark (`google/fleurs` `fr_fr`, 50 clips) immediately surfaced catastrophic forgetting (`5.42% → 9.19%` normalized WER) alongside an early validation spike (`44.84%` at epoch 2).

**Root cause**: Setting `requires_grad = False` does not stop PyTorch `nn.BatchNorm1d` modules in FastConformer convolution blocks from updating their `running_mean` and `running_var` buffers while in `.train()` mode. Updating pretrained statistics on micro-batches of 2 utterances destabilized acoustic normalization across general speakers.

**Fix (v1.1)**: `FreezeBatchNormCallback` forces all 24 `BatchNorm` modules into `.eval()` on `on_train_epoch_start` (verified via post-training assertion `running_mean max drift == 0.00`), paired with `lr = 5e-5`. This eliminated forgetting (`FLEURS FR`: `5.26%`) and improved every `TEST`, `VAL`, and `FLEURS FR` metric simultaneously.

---

## 5. Multi-Metric ASR Evaluation

`scripts/06_evaluate.py` evaluates every checkpoint (Baseline FP32, LoRA FP32, and quantized GGUF `Q8_0`) identically on:
- **Raw WER / CER** (exact PnC quality for dictation UX)
- **Normalized WER / CER** (case- and punctuation-insensitive lexical accuracy)
- **FR → EN Language-Drift Rate** (detects French utterances erroneously decoded in English)
- **Domain Glossary Recall** (`configs/glossary.txt`)
- **Public Non-Regression Benchmark** (`google/fleurs`, `fr_fr`, 50 test clips via `refs/convert/parquet`)
