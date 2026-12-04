"""Segment downloaded NeetoRecord WAV files into 3-15s clips using transcript timestamps.

Why merge/split into 3-15s segments + quality-filter via Whisper metadata?
- FastConformer self-attention memory scales with sequence length: clips >15-20s risk
  OOM on a 15 GB Colab T4 GPU.
- Clips <2-3s lack enough Franglais context for the TDT decoder to learn language stability.
- NeetoRecord (Lemonfox/Whisper) returns `no_speech_prob`, `compression_ratio`, and
  `avg_logprob` per segment:
    * `no_speech_prob > 0.6` filters silence / pure background noise.
    * `compression_ratio > 2.4` filters Whisper repetition hallucinations.
    * `avg_logprob` is preserved so the review UI can prioritize low-confidence
      (often Franglais/jargon!) segments first.

Usage:
    uv run python scripts/02_segment_from_transcript.py
    uv run python scripts/02_segment_from_transcript.py --max-no-speech 0.6 --max-compression 2.4
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from common import (
    CANDIDATES_PATH,
    RAW_NEETORECORD_DIR,
    SEGMENTS_DIR,
    CandidateSegment,
    convert_to_wav_16k_mono,
    get_wav_duration,
    to_rel_posix,
    upsert_candidates,
)

VTT_TIME_RE = re.compile(
    r"(?:(\d{1,2}):)?(\d{2}):(\d{2})[.,](\d{3})\s*-->\s*(?:(\d{1,2}):)?(\d{2}):(\d{2})[.,](\d{3})"
)


@dataclass
class Cue:
    start: float
    end: float
    text: str
    avg_logprob: float | None = None
    no_speech_prob: float | None = None
    compression_ratio: float | None = None


def _parse_timestamp_val(val: Any) -> float | None:
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, str):
        s = val.strip()
        try:
            return float(s)
        except ValueError:
            pass
        parts = s.replace(",", ".").split(":")
        try:
            if len(parts) == 3:
                return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
            if len(parts) == 2:
                return int(parts[0]) * 60 + float(parts[1])
        except ValueError:
            return None
    return None


def _opt_float(val: Any) -> float | None:
    if isinstance(val, (int, float)):
        return float(val)
    return None


def parse_vtt_or_srt(raw_text: str) -> list[Cue]:
    """Parse WebVTT or SRT subtitle text into Cue objects."""
    cues: list[Cue] = []
    blocks = re.split(r"\r?\n\r?\n+", raw_text.strip())
    for block in blocks:
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        time_idx = next((i for i, ln in enumerate(lines) if "-->" in ln), None)
        if time_idx is None:
            continue
        m = VTT_TIME_RE.search(lines[time_idx])
        if not m:
            continue
        h1, m1, s1, ms1, h2, m2, s2, ms2 = m.groups()
        start = int(h1 or 0) * 3600 + int(m1) * 60 + int(s1) + int(ms1) / 1000.0
        end = int(h2 or 0) * 3600 + int(m2) * 60 + int(s2) + int(ms2) / 1000.0
        text = " ".join(lines[time_idx + 1 :]).strip()
        text = re.sub(r"<[^>]+>", "", text).strip()
        if text and end > start:
            cues.append(Cue(start=start, end=end, text=text))
    return cues


def extract_cues(payload: Any) -> list[Cue]:
    """Extract timestamped cues from common NeetoRecord / Lemonfox / Whisper JSON shapes."""
    if isinstance(payload, str):
        return parse_vtt_or_srt(payload)

    if isinstance(payload, dict):
        for key in ("vtt", "webvtt", "srt", "transcript_vtt"):
            val = payload.get(key)
            if isinstance(val, str) and "-->" in val:
                return parse_vtt_or_srt(val)

        for key in (
            "segments",
            "utterances",
            "cues",
            "lines",
            "items",
            "sentences",
            "transcript",
            "data",
            "words",
        ):
            val = payload.get(key)
            if isinstance(val, list) and val:
                cues = _parse_cue_list(val)
                if cues:
                    return cues
            elif isinstance(val, dict):
                cues = extract_cues(val)
                if cues:
                    return cues
            elif isinstance(val, str) and "-->" in val:
                return parse_vtt_or_srt(val)

    if isinstance(payload, list):
        return _parse_cue_list(payload)

    return []


def _parse_cue_list(items: list[Any]) -> list[Cue]:
    raw_items: list[tuple[float, float, str, float | None, float | None, float | None]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        text = (
            item.get("text")
            or item.get("word")
            or item.get("transcript")
            or item.get("content")
            or ""
        )
        if not isinstance(text, str) or not text.strip():
            continue

        start = None
        end = None
        if isinstance(item.get("timestamp"), (list, tuple)) and len(item["timestamp"]) == 2:
            start = _parse_timestamp_val(item["timestamp"][0])
            end = _parse_timestamp_val(item["timestamp"][1])
        else:
            for sk in ("start", "start_time", "startTime", "from", "offset", "start_sec", "start_ms"):
                if sk in item and item[sk] is not None:
                    start = _parse_timestamp_val(item[sk])
                    if sk.endswith("_ms") and start is not None:
                        start /= 1000.0
                    break
            for ek in ("end", "end_time", "endTime", "to", "end_sec", "end_ms"):
                if ek in item and item[ek] is not None:
                    end = _parse_timestamp_val(item[ek])
                    if ek.endswith("_ms") and end is not None:
                        end /= 1000.0
                    break
            if start is not None and end is None and item.get("duration") is not None:
                dur = _parse_timestamp_val(item["duration"])
                if dur is not None:
                    end = start + dur

        if start is not None and end is not None and end > start:
            raw_items.append(
                (
                    start,
                    end,
                    " ".join(text.split()),
                    _opt_float(item.get("avg_logprob")),
                    _opt_float(item.get("no_speech_prob")),
                    _opt_float(item.get("compression_ratio")),
                )
            )

    if not raw_items:
        return []

    durations = sorted(e - s for s, e, *_ in raw_items)
    median_dur = durations[len(durations) // 2]
    scale = 0.001 if median_dur > 100.0 else 1.0

    return [
        Cue(
            start=s * scale,
            end=e * scale,
            text=txt,
            avg_logprob=lp,
            no_speech_prob=nsp,
            compression_ratio=cr,
        )
        for s, e, txt, lp, nsp, cr in raw_items
    ]


def filter_cues_by_quality(
    cues: list[Cue],
    max_no_speech: float = 0.6,
    max_compression: float = 2.4,
) -> tuple[list[Cue], int, int]:
    """Drop silence/noise and Whisper repetition-hallucination cues.

    Returns (kept_cues, dropped_no_speech, dropped_compression).
    """
    kept: list[Cue] = []
    dropped_no_speech = 0
    dropped_compression = 0

    for cue in cues:
        if cue.no_speech_prob is not None and cue.no_speech_prob > max_no_speech:
            dropped_no_speech += 1
            continue
        if cue.compression_ratio is not None and cue.compression_ratio > max_compression:
            dropped_compression += 1
            continue
        kept.append(cue)

    return kept, dropped_no_speech, dropped_compression


def _min_logprob(values: list[float | None]) -> float | None:
    present = [v for v in values if v is not None]
    return round(min(present), 4) if present else None


def merge_cues(
    cues: list[Cue],
    min_sec: float = 3.0,
    target_sec: float = 10.0,
    max_sec: float = 15.0,
    max_gap_sec: float = 1.2,
) -> list[Cue]:
    """Group short timestamped cues into clean 3-15s training utterances."""
    if not cues:
        return []

    merged: list[Cue] = []
    cur_start = cues[0].start
    cur_end = cues[0].end
    cur_texts = [cues[0].text]
    cur_logprobs = [cues[0].avg_logprob]

    for cue in cues[1:]:
        gap = cue.start - cur_end
        proposed_dur = cue.end - cur_start
        cur_dur = cur_end - cur_start
        ends_sentence = cur_texts[-1].rstrip().endswith((".", "?", "!"))

        should_split = (
            proposed_dur > max_sec
            or gap > max_gap_sec
            or (cur_dur >= target_sec and ends_sentence)
        )

        if should_split:
            if cur_dur >= min_sec:
                merged.append(
                    Cue(
                        start=cur_start,
                        end=cur_end,
                        text=" ".join(cur_texts),
                        avg_logprob=_min_logprob(cur_logprobs),
                    )
                )
            cur_start = cue.start
            cur_end = cue.end
            cur_texts = [cue.text]
            cur_logprobs = [cue.avg_logprob]
        else:
            cur_end = max(cur_end, cue.end)
            cur_texts.append(cue.text)
            cur_logprobs.append(cue.avg_logprob)

    if (cur_end - cur_start) >= min_sec:
        merged.append(
            Cue(
                start=cur_start,
                end=cur_end,
                text=" ".join(cur_texts),
                avg_logprob=_min_logprob(cur_logprobs),
            )
        )

    return merged


def segment_recording(
    rec_dir: Path,
    min_sec: float,
    target_sec: float,
    max_sec: float,
    pad_sec: float,
    max_no_speech: float,
    max_compression: float,
) -> list[CandidateSegment]:
    wav_path = rec_dir / "audio_16k.wav"
    transcript_path = rec_dir / "transcript.json"
    meta_path = rec_dir / "metadata.json"

    if not wav_path.exists() or not transcript_path.exists():
        print(f"[skip] {rec_dir.name}: missing audio_16k.wav or transcript.json")
        return []

    rec_id = rec_dir.name
    title = rec_id
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(meta, dict):
                inner = meta.get("recording") if isinstance(meta.get("recording"), dict) else meta
                title = str(inner.get("title") or inner.get("name") or rec_id)
        except (json.JSONDecodeError, OSError) as exc:
            print(f"[warn] {rec_id}: could not parse metadata.json ({exc})")

    transcript_payload = json.loads(transcript_path.read_text(encoding="utf-8"))
    raw_cues = extract_cues(transcript_payload)
    if not raw_cues:
        print(
            f"[warn] {rec_id}: could not parse timestamped cues from {transcript_path}. "
            "Run `01_fetch_neetorecord.py --inspect` and we will adapt the parser."
        )
        return []

    clean_cues, dropped_ns, dropped_cr = filter_cues_by_quality(
        raw_cues, max_no_speech=max_no_speech, max_compression=max_compression
    )
    grouped = merge_cues(clean_cues, min_sec=min_sec, target_sec=target_sec, max_sec=max_sec)
    total_dur = get_wav_duration(wav_path)
    out_dir = SEGMENTS_DIR / "neetorecord" / rec_id
    out_dir.mkdir(parents=True, exist_ok=True)

    segments: list[CandidateSegment] = []
    for idx, cue in enumerate(grouped, start=1):
        start = max(0.0, cue.start - pad_sec)
        end = min(total_dur, cue.end + pad_sec)
        if end - start < min_sec or end - start > max_sec + 1.5:
            continue

        seg_id = f"nr_{rec_id}_{idx:04d}"
        seg_wav = out_dir / f"{seg_id}.wav"
        dur = convert_to_wav_16k_mono(wav_path, seg_wav, start_sec=start, end_sec=end)
        segments.append(
            CandidateSegment(
                segment_id=seg_id,
                source="neetorecord",
                recording_id=f"nr_{rec_id}",
                recording_title=title,
                audio_filepath=to_rel_posix(seg_wav),
                duration=dur,
                start_sec=round(start, 3),
                end_sec=round(end, 3),
                avg_logprob=cue.avg_logprob,
                raw_text=cue.text,
                text=cue.text,
                status="pending",
            )
        )

    print(
        f"[ok] {rec_id} ({title}): {len(raw_cues)} cues "
        f"(filtered: no_speech={dropped_ns}, compression={dropped_cr}) -> "
        f"{len(segments)} segments ({sum(s.duration for s in segments) / 60:.1f} min)"
    )
    return segments


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Slice downloaded NeetoRecord WAVs into 3-15s review candidates."
    )
    parser.add_argument("--min-sec", type=float, default=3.0, help="Minimum segment duration (s).")
    parser.add_argument("--target-sec", type=float, default=10.0, help="Preferred split length (s).")
    parser.add_argument("--max-sec", type=float, default=15.0, help="Maximum segment duration (s).")
    parser.add_argument("--pad-sec", type=float, default=0.12, help="Padding around cue edges (s).")
    parser.add_argument(
        "--max-no-speech",
        type=float,
        default=0.6,
        help="Drop cues with Whisper no_speech_prob above this threshold (default: 0.6).",
    )
    parser.add_argument(
        "--max-compression",
        type=float,
        default=2.4,
        help="Drop cues with Whisper compression_ratio above this threshold (default: 2.4).",
    )
    args = parser.parse_args()

    if not RAW_NEETORECORD_DIR.exists():
        print(f"No downloaded recordings found in {RAW_NEETORECORD_DIR}.")
        print("Run `uv run python scripts/01_fetch_neetorecord.py --download ...` first.")
        return

    all_segments: list[CandidateSegment] = []
    for rec_dir in sorted(p for p in RAW_NEETORECORD_DIR.iterdir() if p.is_dir()):
        all_segments.extend(
            segment_recording(
                rec_dir,
                min_sec=args.min_sec,
                target_sec=args.target_sec,
                max_sec=args.max_sec,
                pad_sec=args.pad_sec,
                max_no_speech=args.max_no_speech,
                max_compression=args.max_compression,
            )
        )

    if not all_segments:
        print("No segments produced.")
        return

    added, skipped = upsert_candidates(all_segments, CANDIDATES_PATH)
    print(f"\nUpserted into {CANDIDATES_PATH}: added={added}, existing/skipped={skipped}")


if __name__ == "__main__":
    main()
