"""Read-only inspector and importer for local Hex dictation history on Windows.

Hex stores settings/history in %APPDATA%\\hex and logs/models in %LOCALAPPDATA%\\hex.
Run --inspect first to see exactly what files, SQLite tables, or audio recordings exist
on your machine before importing anything.

Usage:
    uv run python scripts/03_import_hex.py --inspect
    uv run python scripts/03_import_hex.py --import-history
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
import subprocess
from pathlib import Path
from typing import Any

from common import (
    CANDIDATES_PATH,
    RAW_HEX_DIR,
    SEGMENTS_DIR,
    CandidateSegment,
    convert_to_wav_16k_mono,
    to_rel_posix,
    upsert_candidates,
)

AUDIO_EXTENSIONS = {".wav", ".mp3", ".m4a", ".ogg", ".webm", ".flac", ".aac", ".caf"}
DB_EXTENSIONS = {".db", ".sqlite", ".sqlite3"}


def default_hex_dirs() -> list[Path]:
    dirs: list[Path] = []
    for env_var in ("APPDATA", "LOCALAPPDATA"):
        base = os.getenv(env_var)
        if base:
            for folder_name in ("hex", "Hex", "com.anomalyco.hex"):
                candidate = Path(base) / folder_name
                if candidate.exists() and candidate not in dirs:
                    dirs.append(candidate)
    return dirs


def inspect_sqlite(db_path: Path) -> None:
    print(f"  [SQLite] {db_path}")
    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        cur = conn.cursor()
        tables = [r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
        for tbl in tables:
            cols = [c[1] for c in cur.execute(f'PRAGMA table_info("{tbl}")').fetchall()]
            count = cur.execute(f'SELECT COUNT(*) FROM "{tbl}"').fetchone()[0]
            print(f"    - table '{tbl}' ({count} rows): columns={cols}")
            if count > 0:
                sample = cur.execute(f'SELECT * FROM "{tbl}" LIMIT 1').fetchone()
                preview = [str(v)[:80] if v is not None else None for v in sample]
                print(f"      sample: {preview}")
        conn.close()
    except (sqlite3.Error, OSError) as exc:
        print(f"    ! Could not inspect DB: {exc}")


def inspect_hex_dirs(roots: list[Path]) -> None:
    if not roots:
        print("No Hex directories found in %APPDATA% or %LOCALAPPDATA%.")
        print("Tip: pass --hex-dir <path> if Hex stores data in a custom location.")
        return

    for root in roots:
        print(f"\n=== Inspecting: {root} ===")
        audio_files: list[Path] = []
        db_files: list[Path] = []
        json_files: list[Path] = []

        for p in root.rglob("*"):
            if not p.is_file():
                continue
            ext = p.suffix.lower()
            if ext in AUDIO_EXTENSIONS:
                audio_files.append(p)
            elif ext in DB_EXTENSIONS:
                db_files.append(p)
            elif ext in {".json", ".jsonl"} and p.stat().st_size < 50_000_000:
                json_files.append(p)

        print(f"  Audio files found : {len(audio_files)}")
        for af in audio_files[:10]:
            print(f"    - {af.relative_to(root)} ({af.stat().st_size / 1024:.1f} KB)")
        if len(audio_files) > 10:
            print(f"    ... and {len(audio_files) - 10} more")

        print(f"  SQLite DBs found  : {len(db_files)}")
        for db in db_files:
            inspect_sqlite(db)

        print(f"  JSON files found  : {len(json_files)}")
        for jf in json_files[:15]:
            print(f"    - {jf.relative_to(root)} ({jf.stat().st_size / 1024:.1f} KB)")


def find_audio_text_pairs(roots: list[Path]) -> list[tuple[Path, str, str]]:
    """Best-effort discovery of (audio_path, transcript_text, entry_id) pairs in Hex dirs.

    Supports:
      1. SQLite tables containing both an audio/file path column and a text/transcript column.
      2. JSON/JSONL history files referencing audio paths alongside transcripts.
      3. Standalone audio files (imported with empty raw_text for manual labeling).
    """
    pairs: dict[Path, tuple[str, str]] = {}

    # 1. Scan SQLite databases
    for root in roots:
        for db_path in root.rglob("*"):
            if not db_path.is_file() or db_path.suffix.lower() not in DB_EXTENSIONS:
                continue
            try:
                conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
                conn.row_factory = sqlite3.Row
                cur = conn.cursor()
                tables = [r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
                for tbl in tables:
                    cols = [c[1] for c in cur.execute(f'PRAGMA table_info("{tbl}")').fetchall()]
                    audio_col = next(
                        (c for c in cols if any(k in c.lower() for k in ("audio", "recording", "file_path", "wav"))),
                        None,
                    )
                    text_col = next(
                        (c for c in cols if any(k in c.lower() for k in ("transcript", "text", "result", "content"))),
                        None,
                    )
                    id_col = next((c for c in cols if c.lower() in ("id", "uuid")), None)
                    if not audio_col:
                        continue
                    for row in cur.execute(f'SELECT * FROM "{tbl}"').fetchall():
                        raw_audio = row[audio_col]
                        if not raw_audio or not isinstance(raw_audio, str):
                            continue
                        p = Path(raw_audio)
                        if not p.is_absolute():
                            p = (root / p).resolve()
                        if p.exists() and p.suffix.lower() in AUDIO_EXTENSIONS:
                            text = str(row[text_col] or "").strip() if text_col else ""
                            rid = str(row[id_col]) if id_col and row[id_col] is not None else p.stem
                            pairs[p] = (text, rid)
                conn.close()
            except (sqlite3.Error, OSError) as exc:
                print(f"[warn] Skipping DB {db_path.name}: {exc}")
                continue

    # 2. Scan JSON history files
    for root in roots:
        for jf in root.rglob("*.json"):
            if jf.stat().st_size > 20_000_000:
                continue
            try:
                data: Any = json.loads(jf.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError) as exc:
                print(f"[warn] Skipping JSON {jf.name}: {exc}")
                continue
            entries = data if isinstance(data, list) else data.get("history", []) if isinstance(data, dict) else []
            if not isinstance(entries, list):
                continue
            for item in entries:
                if not isinstance(item, dict):
                    continue
                audio_val = item.get("audioPath") or item.get("audio_path") or item.get("audioFile")
                if not isinstance(audio_val, str):
                    continue
                p = Path(audio_val)
                if not p.is_absolute():
                    p = (root / p).resolve()
                if p.exists() and p.suffix.lower() in AUDIO_EXTENSIONS:
                    text = str(item.get("text") or item.get("transcript") or "").strip()
                    rid = str(item.get("id") or p.stem)
                    pairs[p] = (text, rid)

    # 3. Fallback: include standalone audio files not referenced in DB/JSON
    for root in roots:
        for af in root.rglob("*"):
            if af.is_file() and af.suffix.lower() in AUDIO_EXTENSIONS:
                resolved = af.resolve()
                if resolved not in pairs:
                    pairs[resolved] = ("", af.stem)

    return [(path, text, rid) for path, (text, rid) in sorted(pairs.items())]


def import_hex_history(roots: list[Path], min_dur: float = 0.8, max_dur: float = 25.0) -> None:
    pairs = find_audio_text_pairs(roots)
    if not pairs:
        print("No importable Hex audio files were found.")
        print("Run with --inspect first to check whether Hex keeps audio files on disk.")
        return

    hex_out_dir = SEGMENTS_DIR / "hex"
    hex_out_dir.mkdir(parents=True, exist_ok=True)
    candidates: list[CandidateSegment] = []

    for src_path, raw_text, rid in pairs:
        digest = hashlib.sha1(str(src_path).encode("utf-8")).hexdigest()[:10]
        seg_id = f"hex_{digest}"
        out_wav = hex_out_dir / f"{seg_id}.wav"
        try:
            dur = convert_to_wav_16k_mono(src_path, out_wav)
        except (subprocess.CalledProcessError, OSError, RuntimeError, ValueError) as exc:
            print(f"[warn] Skipping {src_path.name}: ffmpeg failed ({exc})")
            continue

        if dur < min_dur or dur > max_dur:
            print(f"[skip] {src_path.name}: duration {dur:.2f}s outside [{min_dur}, {max_dur}]s")
            out_wav.unlink(missing_ok=True)
            continue

        candidates.append(
            CandidateSegment(
                segment_id=seg_id,
                source="hex",
                recording_id=f"hex_{rid}",
                recording_title=f"Hex dictation ({src_path.name})",
                audio_filepath=to_rel_posix(out_wav),
                duration=dur,
                raw_text=raw_text,
                text=raw_text,
                status="pending",
            )
        )

    added, skipped = upsert_candidates(candidates, CANDIDATES_PATH)
    print(f"Imported {len(candidates)} Hex audio clip(s) -> added={added}, existing/skipped={skipped}")
    print(f"Saved to {CANDIDATES_PATH}")


def extract_hex_prompts(roots: list[Path], max_prompts: int = 100) -> list[str]:
    """Read Hex history.json (read-only) and save real past dictations as recording prompts.

    Since Hex on Windows does not persist audio files on disk, these real dictation
    sentences are ideal inspiration prompts for recording a 30-50 clip microphone test set.
    """
    prompts: list[str] = []
    seen: set[str] = set()

    for root in roots:
        history_file = root / "history.json"
        if not history_file.exists():
            continue
        try:
            payload: Any = json.loads(history_file.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as exc:
            print(f"[warn] Could not read {history_file}: {exc}")
            continue

        entries = (
            payload
            if isinstance(payload, list)
            else payload.get("history")
            or payload.get("entries")
            or payload.get("items")
            or []
            if isinstance(payload, dict)
            else []
        )
        if not isinstance(entries, list):
            continue

        for item in entries:
            if not isinstance(item, dict):
                continue
            text = (
                item.get("text")
                or item.get("transcript")
                or item.get("result")
                or item.get("content")
                or ""
            )
            if not isinstance(text, str):
                continue
            clean = " ".join(text.split()).strip()
            # Keep natural dictation-length sentences (20 to 300 chars)
            if 20 <= len(clean) <= 300 and clean.lower() not in seen:
                seen.add(clean.lower())
                prompts.append(clean)
            if len(prompts) >= max_prompts:
                break

    if not prompts:
        print("No dictation prompts found in Hex history.json.")
        return []

    out_path = RAW_HEX_DIR / "prompts.txt"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(prompts) + "\n", encoding="utf-8")
    print(f"Extracted {len(prompts)} real dictation prompt(s) -> {out_path}")
    print("Preview (first 5):")
    for idx, p in enumerate(prompts[:5], start=1):
        print(f"  {idx}. {p[:110]}")
    return prompts


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect and import local Hex dictation history.")
    parser.add_argument("--inspect", action="store_true", help="Inspect Hex folders in read-only mode.")
    parser.add_argument(
        "--extract-prompts",
        action="store_true",
        help="Extract past dictation texts from Hex history.json into data/raw/hex/prompts.txt.",
    )
    parser.add_argument("--import-history", action="store_true", help="Convert & add Hex clips to candidates.")
    parser.add_argument(
        "--hex-dir",
        type=Path,
        action="append",
        help="Optional custom Hex data directory (can be repeated).",
    )
    args = parser.parse_args()

    roots = args.hex_dir if args.hex_dir else default_hex_dirs()
    if args.inspect or not (args.import_history or args.extract_prompts):
        inspect_hex_dirs(roots)
    if args.extract_prompts:
        extract_hex_prompts(roots)
    if args.import_history:
        import_hex_history(roots)


if __name__ == "__main__":
    main()
