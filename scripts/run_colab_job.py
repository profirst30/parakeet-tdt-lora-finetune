"""End-to-end automated Colab T4 training orchestrator using google-colab-cli.

Eliminates idle gaps between CLI steps (new -> upload -> install -> restart-kernel ->
exec --timeout 0 -> download -> stop) so the Colab T4 VM never times out mid-workflow,
and guarantees the VM is stopped cleanly in a `finally` block.

Usage:
    uv run python scripts/run_colab_job.py
    uv run python scripts/run_colab_job.py --gpu L4 --session parakeet-v1
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_ZIP = PROJECT_ROOT / "data" / "parakeet_dataset_v1.zip"
TRAIN_SCRIPT = PROJECT_ROOT / "scripts" / "08_train_lora_remote.py"
RESULTS_DIR = PROJECT_ROOT / "results"
CHECKPOINTS_DIR = PROJECT_ROOT / "data" / "checkpoints"


def run_step(cmd: list[str], label: str) -> None:
    print(f"\n=== [{label}] {' '.join(cmd)} ===", flush=True)
    subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full LoRA training & eval on Google Colab CLI.")
    parser.add_argument("--session", default="parakeet-v1", help="Colab session name.")
    parser.add_argument("--run-name", default="lora_v1_1", help="Run prefix matching 08_train_lora_remote.py.")
    parser.add_argument("--gpu", default="T4", help="GPU accelerator (T4, L4, A100).")
    parser.add_argument(
        "--download-nemo",
        action="store_true",
        help="Also download the 2.4 GB merged .nemo checkpoint (by default only the ~25 MB LoRA adapter + results are downloaded).",
    )
    args = parser.parse_args()

    if not shutil.which("colab"):
        print("ERROR: `colab` CLI not found on PATH. Install via `uv tool install google-colab-cli`.", file=sys.stderr)
        sys.exit(1)
    if not DATASET_ZIP.exists():
        print(f"ERROR: Missing {DATASET_ZIP}. Run `uv run python scripts/07_package_for_colab.py` first.", file=sys.stderr)
        sys.exit(1)

    s = args.session
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)

    # Prune any stale session records before starting
    subprocess.run(["colab", "sessions"], check=False)

    created = False
    try:
        run_step(["colab", "new", "-s", s, "--gpu", args.gpu], "1/7 Provision GPU VM")
        created = True

        run_step(
            ["colab", "upload", "-s", s, str(DATASET_ZIP), "/content/parakeet_dataset_v1.zip"],
            "2/7 Upload dataset ZIP",
        )

        run_step(
            [
                "colab",
                "install",
                "-s",
                s,
                "nemo_toolkit[asr]",
                "jiwer",
                "datasets",
                "soundfile",
                "matplotlib",
            ],
            "3/7 Install NeMo & eval deps",
        )

        # Restart kernel so newly upgraded packages (e.g. `packaging`) load cleanly
        run_step(["colab", "restart-kernel", "-s", s], "4/7 Restart kernel")

        run_step(
            ["colab", "exec", "-s", s, "--timeout", "0", "-f", str(TRAIN_SCRIPT)],
            "5/7 Train LoRA v1 + Merge + Evaluate",
        )

        run_name = args.run_name
        local_results_zip = RESULTS_DIR / f"{run_name}_results.zip"
        run_step(
            [
                "colab",
                "download",
                "-s",
                s,
                f"/content/parakeet-work/{run_name}_results.zip",
                str(local_results_zip),
            ],
            "6/7 Download results & best LoRA adapter",
        )

        with zipfile.ZipFile(local_results_zip, "r") as zf:
            zf.extractall(PROJECT_ROOT)
        print(f"[ok] Extracted results into {RESULTS_DIR}", flush=True)

        if args.download_nemo:
            local_nemo = CHECKPOINTS_DIR / f"parakeet_v3_{run_name}_merged.nemo"
            run_step(
                [
                    "colab",
                    "download",
                    "-s",
                    s,
                    f"/content/parakeet-work/parakeet_v3_{run_name}_merged.nemo",
                    str(local_nemo),
                ],
                "7/7 Download merged .nemo checkpoint (~2.4 GB)",
            )
            print(f"[ok] Saved merged checkpoint -> {local_nemo}", flush=True)
    finally:
        if created:
            print(f"\n=== [cleanup] Stopping Colab session '{s}' ===", flush=True)
            subprocess.run(["colab", "stop", "-s", s], check=False)


if __name__ == "__main__":
    main()
