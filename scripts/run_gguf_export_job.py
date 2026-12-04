"""Orchestrate Phase 5 GGUF Q8_0 export & quantization eval on a free Google Colab CPU VM.

Runs cleanly end-to-end with zero idle gaps and guarantees `colab stop` in `finally`:
  1. Provision a free Colab CPU VM (no GPU needed for merge/convert/quantize!).
  2. Upload the ~25 MB LoRA v1.1 adapter + 33 MB dataset ZIP.
  3. Install NeMo + gguf + jiwer, restart kernel.
  4. Merge LoRA -> .nemo -> GGUF F32 -> GGUF Q8_0 -> evaluate Q8_0 on TEST set.
  5. Download `models/parakeet-v3-lora-v1_1-Q8_0.gguf` (~650 MB) + eval report.
  6. Stop the Colab VM.

Usage:
    uv run python scripts/run_gguf_export_job.py
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ADAPTER_FILE = PROJECT_ROOT / "data" / "checkpoints" / "parakeet_v3_lora_v1_1_best_adapter.pt"
DATASET_ZIP = PROJECT_ROOT / "data" / "parakeet_dataset_v1.zip"
EXPORT_SCRIPT = PROJECT_ROOT / "scripts" / "09_export_gguf_remote.py"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"


def run_step(cmd: list[str], label: str) -> None:
    print(f"\n=== [{label}] {' '.join(cmd)} ===", flush=True)
    subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export fine-tuned LoRA adapter to Hex-ready GGUF Q8_0.")
    parser.add_argument("--session", default="parakeet-gguf", help="Colab session name.")
    parser.add_argument("--adapter", type=Path, default=ADAPTER_FILE, help="Path to best LoRA .pt adapter.")
    args = parser.parse_args()

    if not shutil.which("colab"):
        print("ERROR: `colab` CLI not found on PATH.", file=sys.stderr)
        sys.exit(1)
    if not args.adapter.exists():
        print(f"ERROR: Adapter not found: {args.adapter}", file=sys.stderr)
        sys.exit(1)

    s = args.session
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    subprocess.run(["colab", "sessions"], check=False)

    created = False
    try:
        # Free CPU VM is plenty for merging, compiling transcribe.cpp, and Q8_0 quantization
        run_step(["colab", "new", "-s", s], "1/7 Provision Colab CPU VM")
        created = True

        run_step(
            ["colab", "upload", "-s", s, str(args.adapter), f"/content/{args.adapter.name}"],
            "2/7 Upload LoRA adapter (~25 MB)",
        )
        if DATASET_ZIP.exists():
            run_step(
                ["colab", "upload", "-s", s, str(DATASET_ZIP), "/content/parakeet_dataset_v1.zip"],
                "2b/7 Upload dataset ZIP for Q8_0 verification",
            )

        run_step(
            ["colab", "install", "-s", s, "nemo_toolkit[asr]", "gguf", "jiwer"],
            "3/7 Install NeMo, gguf, and jiwer",
        )

        run_step(["colab", "restart-kernel", "-s", s], "4/7 Restart kernel")

        run_step(
            ["colab", "exec", "-s", s, "--timeout", "0", "-f", str(EXPORT_SCRIPT)],
            "5/7 Merge LoRA -> GGUF F32 -> Quantize Q8_0 -> Evaluate",
        )

        local_eval_zip = RESULTS_DIR / "gguf_eval_results.zip"
        run_step(
            [
                "colab",
                "download",
                "-s",
                s,
                "/content/gguf-work/gguf_eval_results.zip",
                str(local_eval_zip),
            ],
            "6/7 Download Q8_0 evaluation report",
        )
        with zipfile.ZipFile(local_eval_zip, "r") as zf:
            zf.extractall(PROJECT_ROOT)

        local_gguf = MODELS_DIR / "parakeet-v3-lora-v1_1-Q8_0.gguf"
        run_step(
            [
                "colab",
                "download",
                "-s",
                s,
                "/content/gguf-work/parakeet-v3-lora-v1_1-Q8_0.gguf",
                str(local_gguf),
            ],
            "7/7 Download Hex-ready GGUF Q8_0 (~650 MB)",
        )
        print(
            f"\n[ok] Ready for Hex! Model saved at: {local_gguf} "
            f"({local_gguf.stat().st_size / (1024**2):.1f} MB)",
            flush=True,
        )
    finally:
        if created:
            print(f"\n=== [cleanup] Stopping Colab session '{s}' ===", flush=True)
            subprocess.run(["colab", "stop", "-s", s], check=False)


if __name__ == "__main__":
    main()
