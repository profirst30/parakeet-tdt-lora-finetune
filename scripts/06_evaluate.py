"""Reusable ASR evaluation engine for Parakeet v3 (Baseline, Fine-tuned, and GGUF).

Computes 4 portfolio-grade metrics on any predictions JSONL file:
  1. Raw WER & Normalized WER (captures both PnC quality and pure lexical accuracy).
  2. Raw CER & Normalized CER (sensitive to near-misses on scientific/business jargon).
  3. Language Drift Rate (FR -> EN): detects French utterances mistakenly transcribed in English.
  4. Glossary Term Accuracy: recall on personal scientific/business/Franglais terms.

Expected input JSONL rows:
  {"audio_filepath": "...", "text": "<ground truth>", "prediction": "<model output>", ...}

Usage examples:
    uv run python scripts/06_evaluate.py --predictions results/baseline_test_preds.jsonl --out results/baseline_test_report.json
    uv run python scripts/06_evaluate.py --compare results/baseline_test_report.json results/lora_test_report.json
    uv run python scripts/06_evaluate.py --suggest-glossary
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from jiwer import cer, wer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_GLOSSARY = PROJECT_ROOT / "configs" / "glossary.txt"

# High-frequency function words (stopwords) to detect FR -> EN language drift reliably
FR_STOPWORDS = {
    "le", "la", "les", "de", "du", "des", "un", "une", "et", "est", "sont",
    "pour", "dans", "avec", "sur", "que", "qui", "pas", "plus", "mais", "ou",
    "ce", "cette", "ces", "je", "tu", "il", "elle", "on", "nous", "vous", "ils",
    "au", "aux", "par", "en", "ne", "se", "donc", "alors", "comme", "tout",
    "faire", "fait", "être", "avoir", "ça", "va", "vais", "très", "bien",
}
EN_STOPWORDS = {
    "the", "and", "is", "are", "was", "were", "to", "of", "in", "for", "that",
    "with", "on", "at", "by", "from", "this", "these", "those", "it", "you",
    "we", "they", "he", "she", "have", "has", "had", "not", "but", "or", "so",
    "if", "as", "be", "been", "will", "would", "can", "could", "should", "about",
    "into", "your", "our", "their", "what", "which", "when", "where", "there",
}

TOKEN_RE = re.compile(r"[a-zA-ZÀ-ÖØ-öø-ÿ0-9]+(?:[-'][a-zA-ZÀ-ÖØ-öø-ÿ0-9]+)*")
PUNCT_RE = re.compile(r"[^\w\sÀ-ÖØ-öø-ÿ'-]", flags=re.UNICODE)


def normalize_text(text: str) -> str:
    """Lowercase, strip punctuation, normalize apostrophes and collapse whitespace."""
    t = text.replace("\u2019", "'").replace("\u2018", "'").lower()
    t = PUNCT_RE.sub(" ", t)
    return " ".join(t.split()).strip()


def tokenize_words(text: str) -> list[str]:
    return [m.group(0).lower() for m in TOKEN_RE.finditer(text.replace("\u2019", "'"))]


def detect_language_drift(reference: str, prediction: str) -> tuple[bool, dict[str, int]]:
    """Detect whether a primarily French reference drifted into an English prediction.

    Rule:
      - Reference must look clearly French: fr_ref >= 2 and fr_ref > en_ref.
      - Drift is flagged if prediction flips to majority English stopwords
        (en_pred >= 2 and en_pred > fr_pred and en_pred >= en_ref + 2).
    """
    ref_tokens = tokenize_words(reference)
    pred_tokens = tokenize_words(prediction)

    fr_ref = sum(1 for tok in ref_tokens if tok in FR_STOPWORDS)
    en_ref = sum(1 for tok in ref_tokens if tok in EN_STOPWORDS)
    fr_pred = sum(1 for tok in pred_tokens if tok in FR_STOPWORDS)
    en_pred = sum(1 for tok in pred_tokens if tok in EN_STOPWORDS)

    is_french_ref = fr_ref >= 2 and fr_ref > en_ref
    drifted = is_french_ref and en_pred >= 2 and en_pred > fr_pred and en_pred >= (en_ref + 2)
    return drifted, {
        "fr_ref": fr_ref,
        "en_ref": en_ref,
        "fr_pred": fr_pred,
        "en_pred": en_pred,
        "is_french_ref": int(is_french_ref),
    }


def load_glossary(path: Path) -> list[str]:
    if not path.exists():
        return []
    terms: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        clean = line.strip()
        if clean and not clean.startswith("#"):
            terms.append(clean)
    return terms


def compute_glossary_recall(
    pairs: list[tuple[str, str]],
    glossary: list[str],
) -> dict[str, Any]:
    """Check how often glossary terms occurring in references are preserved in predictions."""
    if not glossary:
        return {"occurrences": 0, "hits": 0, "recall": None, "per_term": {}}

    total_occ = 0
    total_hits = 0
    per_term: dict[str, dict[str, int]] = {}

    for term in glossary:
        pattern = re.compile(rf"(?<!\w){re.escape(term.lower())}(?!\w)", flags=re.IGNORECASE)
        occ = 0
        hits = 0
        for ref, pred in pairs:
            ref_count = len(pattern.findall(normalize_text(ref)))
            if ref_count == 0:
                continue
            pred_count = len(pattern.findall(normalize_text(pred)))
            occ += ref_count
            hits += min(ref_count, pred_count)
        if occ > 0:
            per_term[term] = {"occurrences": occ, "hits": hits}
            total_occ += occ
            total_hits += hits

    recall = (total_hits / total_occ) if total_occ > 0 else None
    return {
        "occurrences": total_occ,
        "hits": total_hits,
        "recall": round(recall, 4) if recall is not None else None,
        "per_term": per_term,
    }


def evaluate_predictions(
    rows: list[dict[str, Any]],
    glossary: list[str] | None = None,
    top_k_errors: int = 8,
) -> dict[str, Any]:
    """Compute full ASR evaluation metrics and error breakdown."""
    if not rows:
        raise ValueError("No prediction rows to evaluate.")

    refs_raw: list[str] = []
    preds_raw: list[str] = []
    refs_norm: list[str] = []
    preds_norm: list[str] = []

    french_refs = 0
    drift_examples: list[dict[str, Any]] = []
    per_clip: list[dict[str, Any]] = []

    for row in rows:
        ref = str(row.get("text") or row.get("reference") or "").strip()
        pred = str(row.get("prediction") or row.get("pred_text") or "").strip()
        if not ref:
            continue

        ref_n = normalize_text(ref)
        pred_n = normalize_text(pred)

        refs_raw.append(ref)
        preds_raw.append(pred)
        refs_norm.append(ref_n if ref_n else ref)
        preds_norm.append(pred_n)

        clip_wer_norm = wer(ref_n or ref, pred_n)
        clip_wer_raw = wer(ref, pred)
        drifted, lang_stats = detect_language_drift(ref, pred)
        if lang_stats["is_french_ref"]:
            french_refs += 1
        if drifted:
            drift_examples.append(
                {
                    "audio_filepath": row.get("audio_filepath", ""),
                    "reference": ref,
                    "prediction": pred,
                    "lang_stats": lang_stats,
                }
            )

        per_clip.append(
            {
                "audio_filepath": row.get("audio_filepath", ""),
                "source": row.get("source", "unknown"),
                "duration": row.get("duration"),
                "wer_norm": round(clip_wer_norm, 4),
                "wer_raw": round(clip_wer_raw, 4),
                "drifted": drifted,
                "reference": ref,
                "prediction": pred,
            }
        )

    glossary_stats = compute_glossary_recall(
        list(zip(refs_raw, preds_raw, strict=True)), glossary or []
    )
    drift_rate = (len(drift_examples) / french_refs) if french_refs > 0 else 0.0
    worst_clips = sorted(per_clip, key=lambda x: x["wer_norm"], reverse=True)[:top_k_errors]

    return {
        "num_clips": len(refs_raw),
        "wer_raw": round(wer(refs_raw, preds_raw), 4),
        "wer_norm": round(wer(refs_norm, preds_norm), 4),
        "cer_raw": round(cer(refs_raw, preds_raw), 4),
        "cer_norm": round(cer(refs_norm, preds_norm), 4),
        "french_clips": french_refs,
        "language_drift_count": len(drift_examples),
        "language_drift_rate": round(drift_rate, 4),
        "glossary": glossary_stats,
        "drift_examples": drift_examples,
        "worst_clips": worst_clips,
    }


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def print_report(report: dict[str, Any], label: str = "Evaluation") -> None:
    print(f"\n=== {label} ({report['num_clips']} clips) ===")
    print(f"  Raw WER (PnC)        : {report['wer_raw'] * 100:6.2f}%")
    print(f"  Normalized WER       : {report['wer_norm'] * 100:6.2f}%")
    print(f"  Raw CER (PnC)        : {report['cer_raw'] * 100:6.2f}%")
    print(f"  Normalized CER       : {report['cer_norm'] * 100:6.2f}%")
    print(
        f"  Language Drift FR->EN: {report['language_drift_count']}/{report['french_clips']} "
        f"({report['language_drift_rate'] * 100:.2f}%)"
    )
    gl = report["glossary"]
    if gl["recall"] is not None:
        print(
            f"  Glossary Recall      : {gl['hits']}/{gl['occurrences']} "
            f"({gl['recall'] * 100:.2f}%)"
        )
    else:
        print("  Glossary Recall      : N/A (no glossary terms found in references)")

    if report["drift_examples"]:
        print("\n--- Language Drift Examples (FR -> EN) ---")
        for ex in report["drift_examples"][:5]:
            print(f"  REF : {ex['reference']}")
            print(f"  PRED: {ex['prediction']}\n")

    print("\n--- Top Worst Clips (Error Analysis) ---")
    for idx, clip in enumerate(report["worst_clips"][:5], start=1):
        print(f"  {idx}. WER_norm={clip['wer_norm'] * 100:.1f}% | {clip['audio_filepath']}")
        print(f"     REF : {clip['reference']}")
        print(f"     PRED: {clip['prediction']}")


def print_comparison(base_path: Path, new_path: Path) -> None:
    base = json.loads(base_path.read_text(encoding="utf-8"))
    new = json.loads(new_path.read_text(encoding="utf-8"))

    def fmt_pct(val: float | None) -> str:
        return f"{val * 100:.2f}%" if val is not None else "—"

    def fmt_delta(a: float | None, b: float | None, lower_is_better: bool = True) -> str:
        if a is None or b is None:
            return "—"
        diff = (b - a) * 100
        sign = "+" if diff > 0 else ""
        good = (diff < 0) if lower_is_better else (diff > 0)
        tag = " (better)" if good and abs(diff) > 0.01 else ""
        return f"{sign}{diff:.2f} pts{tag}"

    print("\n| Metric | Baseline | Candidate | Delta |")
    print("| :--- | :---: | :---: | :---: |")
    rows = [
        ("Raw WER (PnC)", base["wer_raw"], new["wer_raw"], True),
        ("Normalized WER", base["wer_norm"], new["wer_norm"], True),
        ("Normalized CER", base["cer_norm"], new["cer_norm"], True),
        ("Language Drift (FR -> EN)", base["language_drift_rate"], new["language_drift_rate"], True),
        ("Glossary Recall", base["glossary"]["recall"], new["glossary"]["recall"], False),
    ]
    for name, a, b, lib in rows:
        print(f"| {name} | {fmt_pct(a)} | {fmt_pct(b)} | {fmt_delta(a, b, lib)} |")


def suggest_glossary_terms(manifests_dir: Path, glossary_path: Path, top_n: int = 40) -> None:
    """Scan manifests for acronyms, hyphenated or capitalized tech/business terms."""
    existing = {t.lower() for t in load_glossary(glossary_path)}
    counts: Counter[str] = Counter()
    for mf in sorted(manifests_dir.glob("*.jsonl")):
        for row in load_jsonl(mf):
            text = str(row.get("text") or "")
            for tok in re.findall(r"\b[A-Za-zÀ-ÖØ-öø-ÿ0-9]+(?:-[A-Za-zÀ-ÖØ-öø-ÿ0-9]+)*\b", text):
                low = tok.lower()
                if len(low) < 2 or low in FR_STOPWORDS or low in existing:
                    continue
                is_acronym = tok.isupper() and len(tok) >= 2
                has_hyphen = "-" in tok
                has_mixed_case = any(c.isupper() for c in tok[1:])
                if is_acronym or has_hyphen or has_mixed_case:
                    counts[tok] += 1

    print(f"Suggested glossary candidates from {manifests_dir} (not yet in {glossary_path.name}):")
    for term, cnt in counts.most_common(top_n):
        print(f"  {term:24s} ({cnt}x)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Parakeet v3 ASR predictions.")
    parser.add_argument("--predictions", type=Path, help="Path to predictions JSONL file.")
    parser.add_argument(
        "--glossary",
        type=Path,
        default=DEFAULT_GLOSSARY,
        help="Path to glossary.txt (default: configs/glossary.txt).",
    )
    parser.add_argument("--out", type=Path, help="Optional path to save JSON evaluation report.")
    parser.add_argument("--label", default="Evaluation", help="Label for printed summary.")
    parser.add_argument(
        "--compare",
        nargs=2,
        type=Path,
        metavar=("BASELINE_JSON", "NEW_JSON"),
        help="Compare two saved evaluation report JSON files.",
    )
    parser.add_argument(
        "--suggest-glossary",
        action="store_true",
        help="Scan data/manifests/*.jsonl to suggest acronyms/jargon for configs/glossary.txt.",
    )
    args = parser.parse_args()

    if args.suggest_glossary:
        suggest_glossary_terms(PROJECT_ROOT / "data" / "manifests", args.glossary)
        return

    if args.compare:
        print_comparison(args.compare[0], args.compare[1])
        return

    if not args.predictions:
        parser.print_help()
        return

    rows = load_jsonl(args.predictions)
    glossary = load_glossary(args.glossary)
    report = evaluate_predictions(rows, glossary=glossary)
    print_report(report, label=args.label)

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nReport saved to {args.out}")


if __name__ == "__main__":
    main()
