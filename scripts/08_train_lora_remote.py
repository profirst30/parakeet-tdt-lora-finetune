"""Standalone LoRA fine-tuning, weight merging, and evaluation script for Google Colab CLI.

Executed remotely on a Colab T4 GPU via:
    colab exec -s parakeet-v1 -f scripts/08_train_lora_remote.py

Expects `/content/parakeet_dataset_v1.zip` to have been uploaded beforehand.
Produces:
    - /content/parakeet-work/lora_v1_results.zip   (all JSON reports, preds, history, curves PNG)
    - /content/parakeet-work/parakeet_v3_lora_v1_merged.nemo  (merged NeMo checkpoint for GGUF)
"""

from __future__ import annotations

import io
import json
import math
import subprocess
import sys
import zipfile
from pathlib import Path


def ensure_dependencies() -> None:
    """Install NeMo ASR and eval dependencies inside the Colab runtime if missing."""
    try:
        import datasets  # noqa: F401
        import jiwer  # noqa: F401
        import matplotlib  # noqa: F401
        import nemo.collections.asr  # noqa: F401
        import soundfile  # noqa: F401
    except ImportError:
        import shutil

        pkgs = ["nemo_toolkit[asr]", "jiwer", "datasets", "soundfile", "matplotlib"]
        if shutil.which("uv"):
            print("[setup] Installing packages via uv pip install --system...", flush=True)
            subprocess.run(["uv", "pip", "install", "--system", *pkgs], check=True)
        else:
            print("[setup] Installing packages via pip...", flush=True)
            subprocess.run([sys.executable, "-m", "pip", "install", *pkgs], check=True)


ensure_dependencies()

import lightning.pytorch as pl
import matplotlib
import nemo.collections.asr as nemo_asr
import soundfile as sf
import torch
import torch.nn.functional as F
from datasets import Audio, load_dataset
from omegaconf import DictConfig, open_dict
from torch import nn

matplotlib.use("Agg")
import matplotlib.pyplot as plt

CFG = {
    "run_name": "lora_v1_1",
    "pretrained_name": "nvidia/parakeet-tdt-0.6b-v3",
    "lora_rank": 16,
    "lora_alpha": 32.0,
    "lora_dropout": 0.05,
    "target_modules": ("linear_q", "linear_k", "linear_v", "linear_out", "linear1", "linear2"),
    "seed": 42,
    "max_epochs": 10,
    "batch_size": 2,
    "accumulate_grad_batches": 4,  # Effective batch size = 8
    "precision": "16-mixed",
    "lr": 5e-5,
    "min_lr": 5e-6,
    "weight_decay": 1e-3,
    "warmup_steps": 10,
    "gradient_clip_val": 1.0,
    "freeze_batchnorm": True,
}

RUN_NAME = CFG["run_name"]
ZIP_PATH = Path("/content/parakeet_dataset_v1.zip")
WORK_DIR = Path("/content/parakeet-work")
ABS_MANIFEST_DIR = WORK_DIR / "data" / "manifests_abs"
RESULTS_DIR = WORK_DIR / "results"
BEST_ADAPTER_PATH = WORK_DIR / f"parakeet_v3_{RUN_NAME}_best_adapter.pt"
MERGED_NEMO_PATH = WORK_DIR / f"parakeet_v3_{RUN_NAME}_merged.nemo"
RESULTS_ZIP_PATH = WORK_DIR / f"{RUN_NAME}_results.zip"


class LoRALinear(nn.Module):
    def __init__(
        self, base_linear: nn.Linear, rank: int = 16, alpha: float = 32.0, dropout: float = 0.05
    ) -> None:
        super().__init__()
        self.base = base_linear
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / float(rank)

        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)

        dev, dt = base_linear.weight.device, base_linear.weight.dtype
        self.lora_dropout = nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity()
        self.lora_A = nn.Parameter(torch.empty((rank, base_linear.in_features), device=dev, dtype=dt))
        self.lora_B = nn.Parameter(torch.zeros((base_linear.out_features, rank), device=dev, dtype=dt))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        lora_out = F.linear(F.linear(self.lora_dropout(x), self.lora_A), self.lora_B)
        return base_out + self.scaling * lora_out

    @torch.no_grad()
    def merge_to_linear(self) -> nn.Linear:
        delta_w = (self.lora_B @ self.lora_A) * self.scaling
        self.base.weight.data.add_(delta_w.to(self.base.weight.dtype))
        return self.base


def inject_lora_into_encoder(asr_model: nn.Module) -> int:
    for p in asr_model.parameters():
        p.requires_grad_(False)
    target_set = set(CFG["target_modules"])
    replaced = 0
    for _, module in asr_model.encoder.named_modules():
        for child_name, child in list(module.named_children()):
            if child_name in target_set and isinstance(child, nn.Linear):
                setattr(
                    module,
                    child_name,
                    LoRALinear(
                        child,
                        rank=CFG["lora_rank"],
                        alpha=CFG["lora_alpha"],
                        dropout=CFG["lora_dropout"],
                    ),
                )
                replaced += 1
    return replaced


def extract_lora_state_dict(asr_model: nn.Module) -> dict[str, torch.Tensor]:
    return {
        k: v.detach().cpu().clone() for k, v in asr_model.named_parameters() if v.requires_grad
    }


def load_lora_state_dict(asr_model: nn.Module, state: dict[str, torch.Tensor]) -> None:
    params = dict(asr_model.named_parameters())
    with torch.no_grad():
        for k, tensor in state.items():
            params[k].copy_(tensor.to(params[k].device, dtype=params[k].dtype))


def merge_and_unwrap_lora(asr_model: nn.Module) -> int:
    merged = 0
    for _, module in asr_model.encoder.named_modules():
        for child_name, child in list(module.named_children()):
            if isinstance(child, LoRALinear):
                setattr(module, child_name, child.merge_to_linear())
                merged += 1
    return merged


def freeze_batchnorm_layers(model: nn.Module) -> int:
    """Keep all BatchNorm layers in eval() mode so micro-batches never corrupt running stats."""
    count = 0
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            module.eval()
            count += 1
    return count


class FreezeBatchNormCallback(pl.Callback):
    """Re-apply BatchNorm.eval() on every train epoch start (Lightning calls model.train())."""

    def on_train_epoch_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        freeze_batchnorm_layers(pl_module)


class BestLoRACallback(pl.Callback):
    def __init__(self, save_path: Path) -> None:
        super().__init__()
        self.save_path = save_path
        self.best_metric = float("inf")
        self.best_epoch = -1
        self.history: list[dict[str, float | int | None]] = []
        self._last_train_loss: float | None = None

    def on_train_epoch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        m = trainer.callback_metrics
        loss = m.get("train_loss") or m.get("loss")
        if loss is not None:
            self._last_train_loss = float(loss.detach().cpu())

    def on_validation_epoch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        if trainer.sanity_checking:
            return
        m = trainer.callback_metrics
        val_loss = float(m["val_loss"].detach().cpu()) if "val_loss" in m else None
        val_wer = float(m["val_wer"].detach().cpu()) if "val_wer" in m else None
        epoch = trainer.current_epoch + 1

        self.history.append(
            {
                "epoch": epoch,
                "train_loss": self._last_train_loss,
                "val_loss": val_loss,
                "val_wer": val_wer,
            }
        )

        metric = val_wer if val_wer is not None else (val_loss if val_loss is not None else float("inf"))
        tag = ""
        if metric < self.best_metric:
            self.best_metric = metric
            self.best_epoch = epoch
            torch.save(extract_lora_state_dict(pl_module), self.save_path)
            tag = "  <-- NEW BEST"

        tl_s = f"{self._last_train_loss:.3f}" if self._last_train_loss is not None else "n/a"
        vl_s = f"{val_loss:.3f}" if val_loss is not None else "n/a"
        vw_s = f"{val_wer * 100:.2f}%" if val_wer is not None else "n/a"
        print(
            f"Epoch {epoch:02d}/{CFG['max_epochs']} | train_loss={tl_s} | "
            f"val_loss={vl_s} | val_wer={vw_s}{tag}",
            flush=True,
        )


def prepare_dataset() -> None:
    assert ZIP_PATH.exists(), f"Missing dataset zip: {ZIP_PATH}"
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    ABS_MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        zf.extractall(WORK_DIR)

    for split_name in ("train.jsonl", "val.jsonl", "test.jsonl"):
        src = WORK_DIR / "data" / "manifests" / split_name
        dst = ABS_MANIFEST_DIR / split_name
        rows = []
        for line in src.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            abs_audio = (WORK_DIR / row["audio_filepath"]).resolve()
            assert abs_audio.exists(), f"Missing audio: {abs_audio}"
            row["audio_filepath"] = str(abs_audio)
            rows.append(row)
        with dst.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"[data] {split_name}: {len(rows)} clips ready", flush=True)


def extract_text(item: object) -> str:
    return str(item.text).strip() if hasattr(item, "text") else str(item).strip()


def transcribe_manifest(
    asr_model: nn.Module, manifest_path: Path, out_preds_path: Path, batch_size: int = 8
) -> None:
    rows = [
        json.loads(line)
        for line in manifest_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    audio_paths = [
        r["audio_filepath"]
        if Path(r["audio_filepath"]).is_absolute()
        else str((WORK_DIR / r["audio_filepath"]).resolve())
        for r in rows
    ]
    with torch.no_grad():
        outputs = asr_model.transcribe(audio_paths, batch_size=batch_size)
    if isinstance(outputs, tuple):
        outputs = outputs[0]

    with out_preds_path.open("w", encoding="utf-8") as f:
        for row, out in zip(rows, outputs, strict=True):
            enriched = dict(row)
            enriched["prediction"] = extract_text(out)
            f.write(json.dumps(enriched, ensure_ascii=False) + "\n")


def prepare_fleurs_50() -> Path:
    fleurs_dir = WORK_DIR / "fleurs_fr"
    fleurs_dir.mkdir(parents=True, exist_ok=True)
    fleurs_manifest = WORK_DIR / "data" / "manifests" / "fleurs_fr_50.jsonl"

    ds = load_dataset(
        "google/fleurs",
        data_dir="fr_fr",
        split="test",
        revision="refs/convert/parquet",
        streaming=True,
    ).cast_column("audio", Audio(decode=False))

    rows = []
    for idx, sample in enumerate(ds):
        if idx >= 50:
            break
        audio = sample["audio"]
        if isinstance(audio, dict) and audio.get("bytes"):
            arr, sr = sf.read(io.BytesIO(audio["bytes"]))
        else:
            arr, sr = audio["array"], audio["sampling_rate"]
        wav_path = fleurs_dir / f"fleurs_{idx:03d}.wav"
        sf.write(wav_path, arr, sr, subtype="PCM_16")
        rows.append(
            {
                "audio_filepath": str(wav_path.relative_to(WORK_DIR).as_posix()),
                "duration": round(len(arr) / float(sr), 3),
                "text": str(sample.get("raw_transcription") or sample.get("transcription") or "").strip(),
                "source": "fleurs_fr",
                "recording_id": f"fleurs_{idx:03d}",
            }
        )

    with fleurs_manifest.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return fleurs_manifest


def plot_curves(history: list[dict[str, float | int | None]], best_epoch: int, out_png: Path) -> None:
    epochs = [h["epoch"] for h in history]
    val_losses = [h["val_loss"] for h in history]
    val_wers = [h["val_wer"] * 100 if h["val_wer"] is not None else None for h in history]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(epochs, val_losses, marker="o", label="Val Loss")
    axes[0].axvline(best_epoch, color="green", linestyle="--", label=f"Best epoch ({best_epoch})")
    axes[0].set_title("Validation Loss (TDT)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, val_wers, marker="o", color="tab:orange", label="Val WER (%)")
    axes[1].axvline(best_epoch, color="green", linestyle="--", label=f"Best epoch ({best_epoch})")
    axes[1].set_title("Validation WER (%)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("WER (%)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close(fig)


def main() -> None:
    print(f"CUDA available: {torch.cuda.is_available()}", flush=True)
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)

    pl.seed_everything(CFG["seed"], workers=True)
    prepare_dataset()

    print(f"\n[model] Loading {CFG['pretrained_name']}...", flush=True)
    asr_model = nemo_asr.models.ASRModel.from_pretrained(model_name=CFG["pretrained_name"])
    if hasattr(asr_model.cfg, "decoding") and hasattr(asr_model.cfg.decoding, "greedy"):
        with open_dict(asr_model.cfg.decoding):
            asr_model.cfg.decoding.greedy.use_cuda_graph_decoder = False
        asr_model.change_decoding_strategy(asr_model.cfg.decoding)

    n_replaced = inject_lora_into_encoder(asr_model)
    trainable = sum(p.numel() for p in asr_model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in asr_model.parameters())
    print(
        f"[lora] Injected {n_replaced} layers | trainable={trainable / 1e6:.2f}M / "
        f"{total / 1e6:.2f}M ({100 * trainable / total:.2f}%)",
        flush=True,
    )
    assert n_replaced > 0, "No target linear layers matched in asr_model.encoder!"

    best_cb = BestLoRACallback(BEST_ADAPTER_PATH)
    callbacks: list[pl.Callback] = [best_cb]
    bn_snapshot = None
    if CFG["freeze_batchnorm"]:
        n_bn = freeze_batchnorm_layers(asr_model)
        callbacks.append(FreezeBatchNormCallback())
        first_bn = next(
            (m for m in asr_model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)),
            None,
        )
        if first_bn is not None and first_bn.running_mean is not None:
            bn_snapshot = first_bn.running_mean.detach().cpu().clone()
        print(f"[norm] Frozen {n_bn} BatchNorm layer(s) in eval() mode", flush=True)

    trainer = pl.Trainer(
        devices=1,
        accelerator="gpu",
        max_epochs=CFG["max_epochs"],
        accumulate_grad_batches=CFG["accumulate_grad_batches"],
        precision=CFG["precision"],
        gradient_clip_val=CFG["gradient_clip_val"],
        enable_checkpointing=False,
        logger=False,
        log_every_n_steps=5,
        num_sanity_val_steps=0,
        callbacks=callbacks,
    )
    asr_model.set_trainer(trainer)

    train_ds_cfg = DictConfig(
        {
            "manifest_filepath": str(ABS_MANIFEST_DIR / "train.jsonl"),
            "sample_rate": 16000,
            "batch_size": CFG["batch_size"],
            "shuffle": True,
            "num_workers": 2,
            "pin_memory": True,
            "use_lhotse": False,
            "max_duration": 18.0,
            "min_duration": 0.5,
        }
    )
    val_ds_cfg = DictConfig(
        {
            "manifest_filepath": str(ABS_MANIFEST_DIR / "val.jsonl"),
            "sample_rate": 16000,
            "batch_size": CFG["batch_size"],
            "shuffle": False,
            "num_workers": 2,
            "pin_memory": True,
            "use_lhotse": False,
        }
    )
    num_train_clips = sum(
        1 for ln in (ABS_MANIFEST_DIR / "train.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()
    )
    eff_batch = CFG["batch_size"] * CFG["accumulate_grad_batches"]
    total_steps = max(1, math.ceil(num_train_clips / eff_batch) * CFG["max_epochs"])
    optim_cfg = DictConfig(
        {
            "name": "adamw",
            "lr": CFG["lr"],
            "betas": [0.9, 0.98],
            "weight_decay": CFG["weight_decay"],
            "sched": {
                "name": "CosineAnnealing",
                "warmup_steps": CFG["warmup_steps"],
                "max_steps": total_steps,
                "min_lr": CFG["min_lr"],
            },
        }
    )
    with open_dict(asr_model.cfg):
        asr_model.cfg.train_ds = train_ds_cfg
        asr_model.cfg.validation_ds = val_ds_cfg
        asr_model.cfg.optim = optim_cfg

    asr_model.setup_training_data(train_data_config=train_ds_cfg)
    asr_model.setup_validation_data(val_data_config=val_ds_cfg)
    asr_model.setup_optimization(optim_config=optim_cfg)

    print(f"\n[train] Starting {RUN_NAME} fine-tuning...", flush=True)
    trainer.fit(asr_model)
    print(
        f"\n[train] Done! Best epoch={best_cb.best_epoch} (metric={best_cb.best_metric:.4f})",
        flush=True,
    )

    if bn_snapshot is not None:
        first_bn = next(
            m for m in asr_model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)
        )
        bn_drift = (first_bn.running_mean.detach().cpu() - bn_snapshot).abs().max().item()
        print(f"[norm] BatchNorm running_mean max drift = {bn_drift:.2e}", flush=True)
        assert bn_drift == 0.0, f"BatchNorm running_mean drifted during training: {bn_drift}"

    # Save history & learning curves
    (RESULTS_DIR / f"{RUN_NAME}_history.json").write_text(
        json.dumps(best_cb.history, indent=2), encoding="utf-8"
    )
    plot_curves(best_cb.history, best_cb.best_epoch, RESULTS_DIR / f"{RUN_NAME}_learning_curves.png")

    # Reload best adapter, verify exact merge equivalence, save .nemo
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    asr_model = asr_model.to(device)
    asr_model.eval()
    load_lora_state_dict(asr_model, torch.load(BEST_ADAPTER_PATH, map_location="cpu"))

    sample_audio = torch.randn(1, 16000 * 2, device=device)
    sample_len = torch.tensor([16000 * 2], device=device)
    with torch.no_grad():
        feat, feat_len = asr_model.preprocessor(input_signal=sample_audio, length=sample_len)
        enc_before, _ = asr_model.encoder(audio_signal=feat, length=feat_len)

    n_merged = merge_and_unwrap_lora(asr_model)
    with torch.no_grad():
        enc_after, _ = asr_model.encoder(audio_signal=feat, length=feat_len)

    max_diff = (enc_before - enc_after).abs().max().item()
    print(f"[merge] Merged {n_merged} LoRA layers | max_diff={max_diff:.2e}", flush=True)
    assert max_diff < 1e-3, f"Numerical mismatch after LoRA merge: {max_diff}"

    asr_model.save_to(str(MERGED_NEMO_PATH))
    print(
        f"[export] Saved {MERGED_NEMO_PATH} ({MERGED_NEMO_PATH.stat().st_size / 1e9:.2f} GB)",
        flush=True,
    )

    # Phase 4: Evaluate merged fine-tuned model on TEST, VAL, and FLEURS FR
    print("\n[eval] Running post-training evaluation (TEST, VAL, FLEURS FR)...", flush=True)
    transcribe_manifest(
        asr_model,
        WORK_DIR / "data" / "manifests" / "test.jsonl",
        RESULTS_DIR / f"{RUN_NAME}_test_preds.jsonl",
    )
    transcribe_manifest(
        asr_model,
        WORK_DIR / "data" / "manifests" / "val.jsonl",
        RESULTS_DIR / f"{RUN_NAME}_val_preds.jsonl",
    )
    fleurs_manifest = prepare_fleurs_50()
    transcribe_manifest(
        asr_model, fleurs_manifest, RESULTS_DIR / f"{RUN_NAME}_fleurs_preds.jsonl"
    )

    eval_jobs = [
        (f"{RUN_NAME} — TEST personnel", f"{RUN_NAME}_test_preds.jsonl", f"{RUN_NAME}_test_report.json"),
        (f"{RUN_NAME} — VAL personnel", f"{RUN_NAME}_val_preds.jsonl", f"{RUN_NAME}_val_report.json"),
        (
            f"{RUN_NAME} — Non-régression FLEURS FR",
            f"{RUN_NAME}_fleurs_preds.jsonl",
            f"{RUN_NAME}_fleurs_report.json",
        ),
    ]
    for label, pred_name, report_name in eval_jobs:
        res = subprocess.run(
            [
                "python",
                str(WORK_DIR / "scripts" / "06_evaluate.py"),
                "--predictions",
                str(RESULTS_DIR / pred_name),
                "--glossary",
                str(WORK_DIR / "configs" / "glossary.txt"),
                "--label",
                label,
                "--out",
                str(RESULTS_DIR / report_name),
            ],
            check=True,
            text=True,
            capture_output=True,
        )
        print(res.stdout, flush=True)

    # Package all lightweight results + best adapter into one ZIP for fast download
    with zipfile.ZipFile(RESULTS_ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fpath in sorted(RESULTS_DIR.glob("*")):
            zf.write(fpath, arcname=f"results/{fpath.name}")
        zf.write(BEST_ADAPTER_PATH, arcname=f"data/checkpoints/{BEST_ADAPTER_PATH.name}")

    print(
        f"[done] Results packaged -> {RESULTS_ZIP_PATH} "
        f"({RESULTS_ZIP_PATH.stat().st_size / (1024**2):.2f} MB)",
        flush=True,
    )


if __name__ == "__main__":
    main()
