"""Build leak-free NeMo train/val/test JSONL manifests from approved segments.

Implements ADR-003:
- Strict grouping by recording_id: no tutorial video ever spans train and val/test.
- Real-world test priority: approved Hex dictations are routed primarily to `test`
  (default 80% test / 20% train) so evaluation mirrors actual daily dictation usage.
- Audio integrity checks: every WAV is verified (16 kHz, mono, 16-bit PCM, valid duration).

Usage:
    uv run python scripts/05_build_splits.py
    uv run python scripts/05_build_splits.py --hex-test-ratio 0.85 --val-ratio 0.15
"""

from __future__ import annotations

import argparse
import random
from collections import defaultdict
from pathlib import Path

from common import (
    CANDIDATES_PATH,
    MANIFESTS_DIR,
    PROJECT_ROOT,
    CandidateSegment,
    load_candidates,
    resolve_audio_path,
    verify_wav_format,
    write_jsonl,
)


def load_glossary(path: Path) -> list[str]:
    if not path.exists():
        return []
    terms: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        clean = line.strip()
        if clean and not clean.startswith("#"):
            terms.append(clean)
    return terms


def split_grouped_recordings(
    records: list[CandidateSegment],
    val_ratio: float,
    tutorial_test_ratio: float,
    seed: int,
) -> tuple[list[CandidateSegment], list[CandidateSegment], list[CandidateSegment]]:
    """Assign entire recording_ids to train / val / test without splitting any recording."""
    by_rec: dict[str, list[CandidateSegment]] = defaultdict(list)
    for rec in records:
        by_rec[rec.recording_id].append(rec)

    rec_ids = list(by_rec.keys())
    rng = random.Random(seed)
    rng.shuffle(rec_ids)

    total_dur = sum(r.duration for r in records)
    target_val = total_dur * val_ratio
    target_test = total_dur * tutorial_test_ratio

    train, val, test = [], [], []
    val_dur = 0.0
    test_dur = 0.0

    # Keep at least 1 recording in train whenever possible
    for idx, rid in enumerate(rec_ids):
        group = by_rec[rid]
        group_dur = sum(r.duration for r in group)
        remaining_groups = len(rec_ids) - idx - 1

        if remaining_groups >= 1 and test_dur < target_test and target_test > 0:
            test.extend(group)
            test_dur += group_dur
        elif remaining_groups >= 1 and val_dur < target_val and target_val > 0:
            val.extend(group)
            val_dur += group_dur
        else:
            train.extend(group)

    return train, val, test


def to_nemo_row(rec: CandidateSegment, audio_prefix: str | None = None) -> dict[str, object]:
    filepath = rec.audio_filepath
    if audio_prefix:
        filepath = f"{audio_prefix.rstrip('/')}/{filepath.lstrip('/')}"
    return {
        "audio_filepath": filepath,
        "duration": round(rec.duration, 3),
        "text": rec.text.strip(),
        "source": rec.source,
        "recording_id": rec.recording_id,
    }


def print_split_summary(
    splits: dict[str, list[CandidateSegment]],
    glossary: list[str],
) -> None:
    print("\n=== Dataset Split Summary ===")
    for name, items in splits.items():
        total_min = sum(r.duration for r in items) / 60.0
        by_src: dict[str, int] = defaultdict(int)
        for r in items:
            by_src[r.source] += 1
        src_str = ", ".join(f"{k}={v}" for k, v in sorted(by_src.items())) or "empty"
        avg_dur = (sum(r.duration for r in items) / len(items)) if items else 0.0
        print(
            f"  {name:5s}: {len(items):4d} clips | {total_min:6.2f} min | "
            f"avg={avg_dur:4.1f}s | sources: {src_str}"
        )

    # Leakage verification (hard assertion!)
    train_recs = {r.recording_id for r in splits["train"]}
    val_recs = {r.recording_id for r in splits["val"]}
    test_recs = {r.recording_id for r in splits["test"]}
    overlap = (train_recs & val_recs) | (train_recs & test_recs) | (val_recs & test_recs)
    if overlap:
        raise AssertionError(f"DATA LEAKAGE DETECTED on recording_ids: {overlap}")
    print("  Leakage check: PASS (0 shared recording_id across train/val/test)")

    if glossary:
        all_text = " ".join(r.text.lower() for items in splits.values() for r in items)
        found = [t for t in glossary if t.lower() in all_text]
        print(f"  Glossary coverage: {len(found)}/{len(glossary)} terms appear in dataset")


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate & build NeMo train/val/test manifests.")
    parser.add_argument("--min-sec", type=float, default=1.0, help="Min valid duration (s).")
    parser.add_argument("--max-sec", type=float, default=18.0, help="Max valid duration (s).")
    parser.add_argument("--val-ratio", type=float, default=0.15, help="Fraction of tutorial audio for val.")
    parser.add_argument(
        "--tutorial-test-ratio",
        type=float,
        default=0.10,
        help="Fraction of tutorial audio for test (0.0 if you want test to be 100%% Hex).",
    )
    parser.add_argument(
        "--dictation-test-ratio",
        type=float,
        default=1.0,
        help="Fraction of mic_dictation/hex clips routed to test (default: 1.0 = 100%% real-world test set).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducible splits.")
    parser.add_argument(
        "--audio-prefix",
        default=None,
        help="Optional prefix prepended to audio_filepath (e.g. '/content/drive/MyDrive/parakeet-ft').",
    )
    args = parser.parse_args()

    candidates = load_candidates(CANDIDATES_PATH)
    approved = [c for c in candidates if c.status == "approved"]
    if not approved:
        print("No approved segments found in data/review/candidates.jsonl.")
        print("Review & approve segments first with: uv run python scripts/04_review_ui.py")
        return

    valid: list[CandidateSegment] = []
    invalid_count = 0
    for rec in approved:
        wav_path = resolve_audio_path(rec.audio_filepath)
        ok, reason = verify_wav_format(wav_path)
        if not ok:
            print(f"[invalid] {rec.segment_id}: {reason}")
            invalid_count += 1
            continue
        if not (args.min_sec <= rec.duration <= args.max_sec):
            print(f"[invalid] {rec.segment_id}: duration {rec.duration:.2f}s out of bounds")
            invalid_count += 1
            continue
        if not rec.text.strip():
            print(f"[invalid] {rec.segment_id}: empty text")
            invalid_count += 1
            continue
        valid.append(rec)

    if invalid_count:
        print(f"Filtered out {invalid_count} invalid clip(s).")

    tutorials = [r for r in valid if r.source not in ("hex", "mic_dictation")]
    dictation_clips = [r for r in valid if r.source in ("hex", "mic_dictation")]

    train, val, test = split_grouped_recordings(
        tutorials,
        val_ratio=args.val_ratio,
        tutorial_test_ratio=args.tutorial_test_ratio,
        seed=args.seed,
    )

    # Route real-world microphone/Hex dictations preferentially into test
    if dictation_clips:
        if args.dictation_test_ratio >= 1.0:
            test.extend(dictation_clips)
        else:
            dic_train, _, dic_test = split_grouped_recordings(
                dictation_clips,
                val_ratio=0.0,
                tutorial_test_ratio=args.dictation_test_ratio,
                seed=args.seed,
            )
            if not dic_test and dic_train:
                dic_test, dic_train = dic_train, []
            test.extend(dic_test)
            train.extend(dic_train)

    splits = {"train": train, "val": val, "test": test}
    for name, items in splits.items():
        rows = [to_nemo_row(r, audio_prefix=args.audio_prefix) for r in items]
        write_jsonl(rows, MANIFESTS_DIR / f"{name}.jsonl")

    glossary = load_glossary(PROJECT_ROOT / "configs" / "glossary.txt")
    print_split_summary(splits, glossary)
    print(f"\nManifests written to {MANIFESTS_DIR}")


if __name__ == "__main__":
    main()
