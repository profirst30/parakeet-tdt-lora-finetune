"""Shared data models and audio/JSONL utilities for the Phase 1 data pipeline."""

from __future__ import annotations

import json
import subprocess
import wave
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_NEETORECORD_DIR = DATA_DIR / "raw" / "neetorecord"
RAW_HEX_DIR = DATA_DIR / "raw" / "hex"
SEGMENTS_DIR = DATA_DIR / "segments"
REVIEW_DIR = DATA_DIR / "review"
MANIFESTS_DIR = DATA_DIR / "manifests"
CANDIDATES_PATH = REVIEW_DIR / "candidates.jsonl"

TARGET_SAMPLE_RATE = 16_000
TARGET_CHANNELS = 1


class CandidateSegment(BaseModel):
    """Canonical schema for one audio segment awaiting or completing human review."""

    segment_id: str
    source: Literal["neetorecord", "hex", "mic_dictation", "manual"]
    recording_id: str
    recording_title: str = ""
    audio_filepath: str  # Relative to PROJECT_ROOT (POSIX style) for portability
    duration: float = Field(ge=0.0)
    start_sec: float | None = None
    end_sec: float | None = None
    avg_logprob: float | None = None  # Lower = lower teacher confidence (review first!)
    raw_text: str = ""  # Teacher / initial transcript before human review
    text: str = ""  # Final corrected text (initialized from raw_text)
    status: Literal["pending", "approved", "rejected"] = "pending"
    notes: str = ""


def to_rel_posix(path: Path) -> str:
    """Convert an absolute path inside PROJECT_ROOT to a portable relative POSIX path."""
    return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()


def resolve_audio_path(audio_filepath: str) -> Path:
    """Resolve either a relative POSIX path (from PROJECT_ROOT) or an absolute path."""
    p = Path(audio_filepath)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def convert_to_wav_16k_mono(
    input_path: Path,
    output_path: Path,
    start_sec: float | None = None,
    end_sec: float | None = None,
) -> float:
    """Convert any audio/video file (or slice) to 16 kHz mono 16-bit PCM WAV via ffmpeg.

    Returns the resulting WAV duration in seconds.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cmd: list[str] = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y"]
    if start_sec is not None:
        cmd += ["-ss", f"{max(0.0, start_sec):.3f}"]
    cmd += ["-i", str(input_path)]
    if end_sec is not None:
        duration = max(0.0, end_sec - max(0.0, start_sec or 0.0))
        cmd += ["-t", f"{duration:.3f}"]
    cmd += [
        "-vn",  # Strip video stream if any
        "-ac",
        str(TARGET_CHANNELS),
        "-ar",
        str(TARGET_SAMPLE_RATE),
        "-c:a",
        "pcm_s16le",
        str(output_path),
    ]
    subprocess.run(cmd, check=True)
    return get_wav_duration(output_path)


def get_wav_duration(wav_path: Path) -> float:
    """Read exact duration of a WAV file from its header (no external libs needed)."""
    with wave.open(str(wav_path), "rb") as wf:
        frames = wf.getnframes()
        rate = wf.getframerate()
        return round(frames / float(rate), 3) if rate > 0 else 0.0


def verify_wav_format(wav_path: Path) -> tuple[bool, str]:
    """Check that a WAV file is 16 kHz, mono, 16-bit PCM."""
    if not wav_path.exists():
        return False, "missing file"
    try:
        with wave.open(str(wav_path), "rb") as wf:
            if wf.getnchannels() != TARGET_CHANNELS:
                return False, f"expected {TARGET_CHANNELS} channel, got {wf.getnchannels()}"
            if wf.getframerate() != TARGET_SAMPLE_RATE:
                return False, f"expected {TARGET_SAMPLE_RATE} Hz, got {wf.getframerate()}"
            if wf.getsampwidth() != 2:
                return False, f"expected 16-bit PCM, got {wf.getsampwidth() * 8}-bit"
        return True, "ok"
    except wave.Error as exc:
        return False, f"invalid wav: {exc}"


def load_candidates(path: Path = CANDIDATES_PATH) -> list[CandidateSegment]:
    """Load CandidateSegment records from a JSONL file."""
    if not path.exists():
        return []
    records: list[CandidateSegment] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(CandidateSegment.model_validate_json(line))
            except Exception as exc:
                raise ValueError(f"Invalid record at {path}:{line_no}: {exc}") from exc
    return records


def save_candidates(records: list[CandidateSegment], path: Path = CANDIDATES_PATH) -> None:
    """Atomically write CandidateSegment records to a JSONL file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".jsonl.tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(rec.model_dump_json() + "\n")
    tmp_path.replace(path)


def upsert_candidates(
    new_records: list[CandidateSegment],
    path: Path = CANDIDATES_PATH,
    preserve_reviewed: bool = True,
) -> tuple[int, int]:
    """Merge new candidate segments by segment_id without overwriting human-reviewed items.

    Returns (added_count, skipped_count).
    """
    existing = load_candidates(path)
    by_id = {rec.segment_id: rec for rec in existing}
    added = 0
    skipped = 0

    for rec in new_records:
        if rec.segment_id in by_id:
            if preserve_reviewed and by_id[rec.segment_id].status != "pending":
                skipped += 1
                continue
            by_id[rec.segment_id] = rec
            skipped += 1
        else:
            by_id[rec.segment_id] = rec
            added += 1

    save_candidates(list(by_id.values()), path)
    return added, skipped


def write_jsonl(rows: list[dict[str, Any]], path: Path) -> None:
    """Write arbitrary dicts as UTF-8 JSONL (used for NeMo manifests)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
