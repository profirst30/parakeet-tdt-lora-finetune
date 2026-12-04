"""Unit tests for Phase 2 evaluation metrics (WER, CER, Language Drift, Glossary)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))


def _load_eval():
    spec = importlib.util.spec_from_file_location("eval_mod", SCRIPTS_DIR / "06_evaluate.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules["eval_mod"] = mod
    spec.loader.exec_module(mod)
    return mod


eval_mod = _load_eval()


def test_language_drift_detects_fr_to_en_flip_without_false_positive_on_franglais():
    # True positive: French reference wrongly transcribed in English
    drifted, _ = eval_mod.detect_language_drift(
        "Donc pour le déploiement de la pipeline, on vérifie les logs dans le terminal.",
        "So for the deployment of the pipeline, we check the logs in the terminal.",
    )
    assert drifted is True

    # True negative: Normal Franglais transcription staying in French
    drifted_ok, _ = eval_mod.detect_language_drift(
        "On doit déployer le workflow de fine-tuning pour améliorer le KPI.",
        "On doit déployer le workflow de fine-tuning pour améliorer le KPI.",
    )
    assert drifted_ok is False


def test_evaluate_predictions_metrics_and_glossary():
    rows = [
        {
            "audio_filepath": "clip1.wav",
            "text": "Le KPI de rétention augmente grâce au fine-tuning.",
            "prediction": "Le KPI de rétention augmente grâce au fine-tuning.",
        },
        {
            "audio_filepath": "clip2.wav",
            "text": "Dans le workflow, on vérifie la latency du backend.",
            "prediction": "In the workflow, we verify the latency of the backend.",
        },
    ]
    report = eval_mod.evaluate_predictions(
        rows, glossary=["KPI", "fine-tuning", "workflow", "latency", "backend"]
    )
    assert report["num_clips"] == 2
    assert report["french_clips"] == 2
    assert report["language_drift_count"] == 1
    assert report["language_drift_rate"] == 0.5
    assert report["wer_raw"] > 0.0
    assert report["glossary"]["occurrences"] == 5
    assert report["glossary"]["hits"] == 5
    assert report["glossary"]["recall"] == 1.0
