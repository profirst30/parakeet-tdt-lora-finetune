"""Unit tests for Phase 1 segmentation and leak-free splitting logic."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

from common import CandidateSegment


def _load_script(filename: str):
    spec = importlib.util.spec_from_file_location(filename[:-3], SCRIPTS_DIR / filename)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[filename[:-3]] = mod
    spec.loader.exec_module(mod)
    return mod


seg_mod = _load_script("02_segment_from_transcript.py")
split_mod = _load_script("05_build_splits.py")


def test_parse_vtt_and_merge_cues():
    vtt = """WEBVTT

00:00:00.000 --> 00:00:02.000
Bonjour tout le monde.

00:00:02.200 --> 00:00:05.500
Aujourd'hui on regarde notre KPI de retention.

00:00:09.000 --> 00:00:13.000
Ensuite on passe au fine-tuning avec LoRA.
"""
    cues = seg_mod.extract_cues({"vtt": vtt})
    assert len(cues) == 3

    merged = seg_mod.merge_cues(cues, min_sec=3.0, target_sec=10.0, max_sec=15.0, max_gap_sec=1.2)
    # First two cues merge (0.2s gap -> 5.5s total); third stays separate (3.5s gap)
    assert len(merged) == 2
    assert "Bonjour tout le monde." in merged[0].text
    assert "KPI" in merged[0].text
    assert "LoRA" in merged[1].text


def test_extract_cues_from_json_segments_ms():
    payload = {
        "segments": [
            {"start": 1000, "end": 4500, "text": "Premier segment en millisecondes."},
            {"start": 5000, "end": 9200, "text": "Deuxième segment."},
        ]
    }
    cues = seg_mod.extract_cues(payload)
    assert len(cues) == 2
    assert abs(cues[0].start - 1.0) < 1e-6
    assert abs(cues[0].end - 4.5) < 1e-6


def test_grouped_split_has_zero_leakage():
    records = []
    for rec_idx in range(6):
        for seg_idx in range(4):
            records.append(
                CandidateSegment(
                    segment_id=f"nr_{rec_idx}_{seg_idx}",
                    source="neetorecord",
                    recording_id=f"nr_{rec_idx}",
                    audio_filepath=f"data/segments/nr_{rec_idx}_{seg_idx}.wav",
                    duration=8.0,
                    raw_text="Test",
                    text="Test",
                    status="approved",
                )
            )

    train, val, test = split_mod.split_grouped_recordings(
        records, val_ratio=0.2, tutorial_test_ratio=0.2, seed=42
    )
    assert len(train) + len(val) + len(test) == len(records)
    assert len(train) > 0 and len(val) > 0 and len(test) > 0

    train_ids = {r.recording_id for r in train}
    val_ids = {r.recording_id for r in val}
    test_ids = {r.recording_id for r in test}
    assert not (train_ids & val_ids)
    assert not (train_ids & test_ids)
    assert not (val_ids & test_ids)


def test_whisper_quality_filtering_and_logprob_propagation():
    payload = {
        "transcript": {
            "segments": [
                {
                    "start": 0.0,
                    "end": 4.0,
                    "text": "Segment propre en franglais avec KPI.",
                    "avg_logprob": -0.25,
                    "no_speech_prob": 0.05,
                    "compression_ratio": 1.3,
                },
                {
                    "start": 4.2,
                    "end": 8.0,
                    "text": "Silence ou bruit de fond.",
                    "avg_logprob": -0.9,
                    "no_speech_prob": 0.85,
                    "compression_ratio": 1.1,
                },
                {
                    "start": 8.2,
                    "end": 12.0,
                    "text": "ok ok ok ok ok ok ok ok ok",
                    "avg_logprob": -0.7,
                    "no_speech_prob": 0.1,
                    "compression_ratio": 3.1,
                },
                {
                    "start": 12.5,
                    "end": 16.5,
                    "text": "Deuxième segment propre sur le fine-tuning.",
                    "avg_logprob": -0.62,
                    "no_speech_prob": 0.08,
                    "compression_ratio": 1.4,
                },
            ]
        }
    }
    raw_cues = seg_mod.extract_cues(payload)
    assert len(raw_cues) == 4

    kept, dropped_ns, dropped_cr = seg_mod.filter_cues_by_quality(
        raw_cues, max_no_speech=0.6, max_compression=2.4
    )
    assert dropped_ns == 1
    assert dropped_cr == 1
    assert len(kept) == 2

    merged = seg_mod.merge_cues(kept, min_sec=3.0, target_sec=10.0, max_sec=15.0)
    assert len(merged) == 2
    assert merged[0].avg_logprob == -0.25
    assert merged[1].avg_logprob == -0.62
