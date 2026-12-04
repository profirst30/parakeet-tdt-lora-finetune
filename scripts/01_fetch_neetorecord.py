"""Fetch tutorial recordings and timestamped transcripts from NeetoRecord External API v2.

Usage examples:
    uv run python scripts/01_fetch_neetorecord.py --list
    uv run python scripts/01_fetch_neetorecord.py --inspect
    uv run python scripts/01_fetch_neetorecord.py --download <id1> <id2>
    uv run python scripts/01_fetch_neetorecord.py --download-all --limit 5
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv

from common import RAW_NEETORECORD_DIR, convert_to_wav_16k_mono


class NeetoRecordClient:
    """Minimal client for NeetoRecord External API v2."""

    def __init__(self, subdomain: str, api_key: str, timeout: float = 60.0) -> None:
        clean_sub = subdomain.strip().removeprefix("https://").removeprefix("http://")
        clean_sub = clean_sub.split(".")[0]
        self.base_url = f"https://{clean_sub}.neetorecord.com/api/external/v2"
        self.client = httpx.Client(
            base_url=self.base_url,
            headers={
                "Accept": "application/json",
                "X-Api-Key": api_key.strip(),
            },
            timeout=timeout,
            follow_redirects=True,
        )

    def close(self) -> None:
        self.client.close()

    def _get_json(self, path: str, params: dict[str, Any] | None = None) -> Any:
        resp = self.client.get(path, params=params)
        if resp.status_code >= 400:
            raise RuntimeError(
                f"GET {resp.url} failed ({resp.status_code}): {resp.text[:500]}"
            )
        return resp.json()

    def list_recordings(self, page: int = 1, page_size: int = 50) -> Any:
        return self._get_json(
            "/recordings",
            params={"page": page, "page_size": page_size},
        )

    def get_recording(self, recording_id: str) -> Any:
        return self._get_json(f"/recordings/{recording_id}")

    def get_transcript(self, recording_id: str) -> Any:
        return self._get_json(f"/recordings/{recording_id}/transcript")

    def get_download_url(self, recording_id: str) -> Any:
        return self._get_json(f"/recordings/{recording_id}/download-url")

    def download_file(self, url: str, dest: Path) -> None:
        dest.parent.mkdir(parents=True, exist_ok=True)
        # Signed download URLs (e.g., S3/CloudFront) must not receive the X-Api-Key header.
        with (
            httpx.Client(timeout=300.0, follow_redirects=True) as dl_client,
            dl_client.stream("GET", url) as resp,
        ):
            resp.raise_for_status()
            with dest.open("wb") as f:
                for chunk in resp.iter_bytes(chunk_size=1024 * 256):
                    f.write(chunk)


def extract_recordings_list(payload: Any) -> list[dict[str, Any]]:
    """Handle common NeetoRecord pagination envelope shapes defensively."""
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        for key in ("recordings", "data", "items", "results"):
            val = payload.get(key)
            if isinstance(val, list):
                return val
    return []


def extract_id(rec: dict[str, Any]) -> str:
    for key in ("id", "sid", "uuid", "slug"):
        val = rec.get(key)
        if val is not None:
            return str(val)
    raise KeyError(f"Could not find recording ID key in: {list(rec.keys())}")


def extract_title(rec: dict[str, Any]) -> str:
    for key in ("title", "name", "file_name"):
        val = rec.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return "untitled"


def extract_download_link(download_payload: Any, recording_payload: Any) -> str | None:
    """Find the downloadable media URL in either the download-url or recording response."""
    candidates: list[Any] = [download_payload, recording_payload]
    url_keys = ("download_url", "url", "video_url", "mp4_url", "signed_url", "media_url")
    for obj in candidates:
        if isinstance(obj, str) and obj.startswith("http"):
            return obj
        if isinstance(obj, dict):
            for key in url_keys:
                val = obj.get(key)
                if isinstance(val, str) and val.startswith("http"):
                    return val
            for nested_key in ("data", "recording", "video"):
                nested = obj.get(nested_key)
                if isinstance(nested, dict):
                    for key in url_keys:
                        val = nested.get(key)
                        if isinstance(val, str) and val.startswith("http"):
                            return val
    return None


def summarize_schema(obj: Any, max_depth: int = 3, depth: int = 0) -> Any:
    """Create a compact preview of an arbitrary JSON payload for --inspect."""
    if depth >= max_depth:
        return f"<{type(obj).__name__}>"
    if isinstance(obj, dict):
        return {k: summarize_schema(v, max_depth, depth + 1) for k, v in obj.items()}
    if isinstance(obj, list):
        if not obj:
            return []
        return [summarize_schema(obj[0], max_depth, depth + 1), f"... ({len(obj)} items total)"]
    if isinstance(obj, str) and len(obj) > 120:
        return obj[:120] + "... [truncated]"
    return obj


def fetch_and_save_recording(
    client: NeetoRecordClient,
    recording_id: str,
    keep_video: bool = False,
    force: bool = False,
) -> Path:
    """Download one NeetoRecord recording's metadata, transcript, and 16 kHz mono WAV."""
    rec_dir = RAW_NEETORECORD_DIR / recording_id
    wav_path = rec_dir / "audio_16k.wav"
    transcript_path = rec_dir / "transcript.json"
    meta_path = rec_dir / "metadata.json"

    if wav_path.exists() and transcript_path.exists() and not force:
        print(f"[skip] {recording_id} already downloaded in {rec_dir}")
        return rec_dir

    rec_dir.mkdir(parents=True, exist_ok=True)
    print(f"[fetch] Recording {recording_id}: metadata + transcript...")
    meta = client.get_recording(recording_id)
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    transcript = client.get_transcript(recording_id)
    transcript_path.write_text(
        json.dumps(transcript, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    dl_payload: Any = None
    try:
        dl_payload = client.get_download_url(recording_id)
    except RuntimeError as exc:
        print(f"  [warn] /download-url failed ({exc}); checking metadata for media URL...")

    media_url = extract_download_link(dl_payload, meta)
    if not media_url:
        raise RuntimeError(
            f"No download URL found for {recording_id}. "
            f"Run with --inspect {recording_id} to inspect exact response fields."
        )

    tmp_video = rec_dir / "source_media.mp4"
    print(f"  [download] Downloading media for {recording_id}...")
    client.download_file(media_url, tmp_video)

    print("  [ffmpeg] Extracting 16 kHz mono WAV...")
    try:
        duration = convert_to_wav_16k_mono(tmp_video, wav_path)
    except subprocess.CalledProcessError as exc:
        wav_path.unlink(missing_ok=True)
        if not keep_video and tmp_video.exists():
            tmp_video.unlink()
        raise RuntimeError(
            f"ffmpeg failed on {recording_id} (likely a video-only recording with no audio stream)"
        ) from exc
    print(f"  [done] {wav_path.name} ({duration:.1f}s)")

    if not keep_video and tmp_video.exists():
        tmp_video.unlink()

    return rec_dir


def build_client_from_env() -> NeetoRecordClient:
    load_dotenv()
    subdomain = os.getenv("NEETORECORD_SUBDOMAIN", "").strip()
    api_key = os.getenv("NEETORECORD_API_KEY", "").strip()
    if not subdomain or not api_key:
        print(
            "ERROR: Set NEETORECORD_SUBDOMAIN and NEETORECORD_API_KEY in .env "
            "(see .env.example).",
            file=sys.stderr,
        )
        sys.exit(1)
    return NeetoRecordClient(subdomain=subdomain, api_key=api_key)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch recordings & transcripts from NeetoRecord.")
    parser.add_argument("--list", action="store_true", help="List available recordings.")
    parser.add_argument(
        "--inspect",
        nargs="?",
        const="__FIRST__",
        help="Inspect JSON schema of one recording (optional ID; defaults to the first recording).",
    )
    parser.add_argument("--download", nargs="+", metavar="ID", help="Download specific recording IDs.")
    parser.add_argument("--download-all", action="store_true", help="Download listed recordings.")
    parser.add_argument("--page", type=int, default=1, help="Pagination page (default: 1).")
    parser.add_argument("--limit", type=int, default=20, help="Max recordings to list/download.")
    parser.add_argument("--keep-video", action="store_true", help="Keep downloaded MP4 alongside WAV.")
    parser.add_argument("--force", action="store_true", help="Re-download even if files exist.")
    args = parser.parse_args()

    if not any([args.list, args.inspect, args.download, args.download_all]):
        parser.print_help()
        return

    client = build_client_from_env()
    try:
        if args.list:
            payload = client.list_recordings(page=args.page, page_size=args.limit)
            items = extract_recordings_list(payload)
            if not items:
                print("No recordings found. Raw payload keys:", list(payload.keys()) if isinstance(payload, dict) else type(payload))
                return
            print(f"Found {len(items)} recording(s) (page {args.page}):\n")
            for idx, rec in enumerate(items, start=1):
                rid = extract_id(rec)
                title = extract_title(rec)
                dur = rec.get("duration") or rec.get("duration_in_seconds") or "?"
                created = rec.get("created_at") or ""
                print(f"  {idx:2d}. id={rid} | duration={dur} | {created} | {title}")

        if args.inspect:
            target_id = args.inspect
            if target_id == "__FIRST__":
                payload = client.list_recordings(page=1, page_size=5)
                print("=== LIST PAYLOAD SCHEMA ===")
                print(json.dumps(summarize_schema(payload), indent=2, ensure_ascii=False))
                items = extract_recordings_list(payload)
                if not items:
                    return
                target_id = extract_id(items[0])
                print(f"\nUsing first recording id={target_id} for detail inspection...\n")

            print("=== GET RECORDING SCHEMA ===")
            print(json.dumps(summarize_schema(client.get_recording(target_id)), indent=2, ensure_ascii=False))

            print("\n=== GET TRANSCRIPT SCHEMA ===")
            try:
                tr = client.get_transcript(target_id)
                print(json.dumps(summarize_schema(tr, max_depth=4), indent=2, ensure_ascii=False))
            except RuntimeError as exc:
                print(f"Transcript request failed: {exc}")

            print("\n=== GET DOWNLOAD URL SCHEMA ===")
            try:
                dl = client.get_download_url(target_id)
                print(json.dumps(summarize_schema(dl), indent=2, ensure_ascii=False))
            except RuntimeError as exc:
                print(f"Download URL request failed: {exc}")

        if args.download:
            for rid in args.download:
                fetch_and_save_recording(
                    client, rid, keep_video=args.keep_video, force=args.force
                )

        if args.download_all:
            payload = client.list_recordings(page=args.page, page_size=args.limit)
            items = extract_recordings_list(payload)[: args.limit]
            for rec in items:
                rid = extract_id(rec)
                if rec.get("has_transcript") is False:
                    print(f"[skip] {rid} ({extract_title(rec)}): has_transcript=False")
                    continue
                try:
                    fetch_and_save_recording(
                        client, rid, keep_video=args.keep_video, force=args.force
                    )
                except (httpx.HTTPError, RuntimeError, OSError, subprocess.CalledProcessError) as exc:
                    print(f"[warn] Skipping {rid}: {exc}", file=sys.stderr)
    finally:
        client.close()


if __name__ == "__main__":
    main()
