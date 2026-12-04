"""Package approved manifests, WAV segments, glossary, and evaluator into a clean Colab ZIP.

Bundles ONLY the WAV clips actually referenced in train.jsonl / val.jsonl / test.jsonl
(never raw videos, never rejected clips, never .env secrets!) so you can drop a single
compact archive into Google Drive and reuse it across Phase 2 (Baseline) and Phase 3 (LoRA).

Usage:
    uv run python scripts/07_package_for_colab.py
    uv run python scripts/07_package_for_colab.py --out data/parakeet_dataset_v1.zip
"""

from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

from common import MANIFESTS_DIR, PROJECT_ROOT, resolve_audio_path


def package_dataset(output_zip: Path) -> dict[str, int | float]:
    manifest_names = ("train.jsonl", "val.jsonl", "test.jsonl")
    audio_rel_paths: set[str] = set()
    clip_counts: dict[str, int] = {}

    for name in manifest_names:
        mf_path = MANIFESTS_DIR / name
        if not mf_path.exists():
            raise FileNotFoundError(
                f"Missing {mf_path}. Run `uv run python scripts/05_build_splits.py` first."
            )
        count = 0
        for line in mf_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            rel_path = row["audio_filepath"]
            abs_wav = resolve_audio_path(rel_path)
            if not abs_wav.exists():
                raise FileNotFoundError(f"Audio referenced in {name} not found: {abs_wav}")
            audio_rel_paths.add(rel_path)
            count += 1
        clip_counts[name] = count

    output_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        # 1. Manifests
        for name in manifest_names:
            mf_path = MANIFESTS_DIR / name
            zf.write(mf_path, arcname=f"data/manifests/{name}")

        # 2. Referenced WAV clips only
        for rel_path in sorted(audio_rel_paths):
            abs_wav = resolve_audio_path(rel_path)
            zf.write(abs_wav, arcname=rel_path)

        # 3. Config & evaluation script so Colab runs the exact same metrics code
        glossary = PROJECT_ROOT / "configs" / "glossary.txt"
        if glossary.exists():
            zf.write(glossary, arcname="configs/glossary.txt")
        eval_script = PROJECT_ROOT / "scripts" / "06_evaluate.py"
        if eval_script.exists():
            zf.write(eval_script, arcname="scripts/06_evaluate.py")

    size_mb = output_zip.stat().st_size / (1024 * 1024)
    return {
        "train": clip_counts["train.jsonl"],
        "val": clip_counts["val.jsonl"],
        "test": clip_counts["test.jsonl"],
        "unique_wavs": len(audio_rel_paths),
        "size_mb": round(size_mb, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a clean dataset ZIP for Google Colab.")
    parser.add_argument(
        "--out",
        type=Path,
        default=PROJECT_ROOT / "data" / "parakeet_dataset_v1.zip",
        help="Output ZIP path (default: data/parakeet_dataset_v1.zip).",
    )
    args = parser.parse_args()

    stats = package_dataset(args.out)
    print(f"Created {args.out} ({stats['size_mb']} MB)")
    print(
        f"  Included: train={stats['train']}, val={stats['val']}, test={stats['test']} "
        f"({stats['unique_wavs']} unique 16kHz WAV clips + manifests + glossary + 06_evaluate.py)"
    )
    print("\nNext step: upload this single ZIP into your Google Drive folder: MyDrive/parakeet-ft/")


if __name__ == "__main__":
    main()
