"""Memory-safe Phase 5 GGUF Q8_0 export & verification script for Colab CPU (12.7 GB RAM).

Each heavy phase runs in its own short-lived subprocess so the Linux OS reclaims
100% of NeMo/PyTorch RAM between steps (zero kernel OOM):
  1. Clone & build handy-computer/transcribe.cpp (`-DTRANSCRIBE_BUILD_TOOLS=ON -j 2`).
  2. Subprocess A: Merge LoRA v1.1 adapter into nvidia/parakeet-tdt-0.6b-v3 -> .nemo.
  3. Subprocess B: Convert merged .nemo -> GGUF F32 via `convert-parakeet.py`.
  4. Quantize F32 GGUF -> Q8_0 GGUF via `transcribe-quantize`.
  5. Evaluate quantized Q8_0 GGUF on the 19 TEST clips via `transcribe-cli`.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path

WORK_DIR = Path("/content/gguf-work")
ADAPTER_PATH = Path("/content/parakeet_v3_lora_v1_1_best_adapter.pt")
DATASET_ZIP = Path("/content/parakeet_dataset_v1.zip")
MERGED_NEMO_PATH = WORK_DIR / "parakeet-v3-lora-v1_1.nemo"
TRANSCRIBE_REPO = WORK_DIR / "transcribe.cpp"
FINAL_GGUF_PATH = WORK_DIR / "parakeet-v3-lora-v1_1-Q8_0.gguf"
EVAL_ZIP_PATH = WORK_DIR / "gguf_eval_results.zip"

MERGE_SUBPROCESS_CODE = r'''
import math
from pathlib import Path
import torch
import torch.nn.functional as F
from torch import nn
import nemo.collections.asr as nemo_asr

ADAPTER_PATH = Path("/content/parakeet_v3_lora_v1_1_best_adapter.pt")
MERGED_NEMO_PATH = Path("/content/gguf-work/parakeet-v3-lora-v1_1.nemo")
LORA_RANK = 16
LORA_ALPHA = 32.0
LORA_DROPOUT = 0.05
TARGET_MODULES = {"linear_q", "linear_k", "linear_v", "linear_out", "linear1", "linear2"}

class LoRALinear(nn.Module):
    def __init__(self, base_linear: nn.Linear):
        super().__init__()
        self.base = base_linear
        self.scaling = LORA_ALPHA / float(LORA_RANK)
        dev, dt = base_linear.weight.device, base_linear.weight.dtype
        self.lora_dropout = nn.Dropout(p=LORA_DROPOUT)
        self.lora_A = nn.Parameter(torch.empty((LORA_RANK, base_linear.in_features), device=dev, dtype=dt))
        self.lora_B = nn.Parameter(torch.zeros((base_linear.out_features, LORA_RANK), device=dev, dtype=dt))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x):
        return self.base(x) + self.scaling * F.linear(F.linear(self.lora_dropout(x), self.lora_A), self.lora_B)

    @torch.no_grad()
    def merge_to_linear(self) -> nn.Linear:
        delta_w = (self.lora_B @ self.lora_A) * self.scaling
        self.base.weight.data.add_(delta_w.to(self.base.weight.dtype))
        return self.base

assert ADAPTER_PATH.exists(), f"Missing adapter: {ADAPTER_PATH}"
print("  Loading nvidia/parakeet-tdt-0.6b-v3 on CPU...", flush=True)
asr_model = nemo_asr.models.ASRModel.from_pretrained("nvidia/parakeet-tdt-0.6b-v3", map_location="cpu")
asr_model.eval()

replaced = 0
for _, module in asr_model.encoder.named_modules():
    for child_name, child in list(module.named_children()):
        if child_name in TARGET_MODULES and isinstance(child, nn.Linear):
            setattr(module, child_name, LoRALinear(child))
            replaced += 1
assert replaced == 192, f"Expected 192 LoRA layers, got {replaced}"

state = torch.load(ADAPTER_PATH, map_location="cpu")
params = dict(asr_model.named_parameters())
with torch.no_grad():
    for k, tensor in state.items():
        params[k].copy_(tensor.to(params[k].device, dtype=params[k].dtype))

sample_audio = torch.randn(1, 16000)
sample_len = torch.tensor([16000])
with torch.no_grad():
    feat, feat_len = asr_model.preprocessor(input_signal=sample_audio, length=sample_len)
    enc_before, _ = asr_model.encoder(audio_signal=feat, length=feat_len)

merged = 0
for _, module in asr_model.encoder.named_modules():
    for child_name, child in list(module.named_children()):
        if isinstance(child, LoRALinear):
            setattr(module, child_name, child.merge_to_linear())
            merged += 1
assert merged == 192

with torch.no_grad():
    enc_after, _ = asr_model.encoder(audio_signal=feat, length=feat_len)
max_diff = (enc_before - enc_after).abs().max().item()
print(f"  Merged {merged} LoRA layers | max_diff={max_diff:.2e}", flush=True)
assert max_diff < 5e-3, f"Unexpected merge diff: {max_diff}"

asr_model.save_to(str(MERGED_NEMO_PATH))
print(f"  Saved merged .nemo ({MERGED_NEMO_PATH.stat().st_size / 1e9:.2f} GB)", flush=True)
'''


def run_checked(cmd: list[str], cwd: Path | None = None, label: str = "") -> None:
    """Run subprocess while emitting periodic Jupyter stdout heartbeats so Colab WS never drops."""
    stop_evt = threading.Event()
    t0 = time.monotonic()

    def _heartbeat() -> None:
        while not stop_evt.wait(20.0):
            elapsed = int(time.monotonic() - t0)
            print(f"  [working {label or cmd[0]}... {elapsed}s]", flush=True)

    hb = threading.Thread(target=_heartbeat, daemon=True)
    hb.start()
    try:
        res = subprocess.run(
            cmd,
            cwd=str(cwd) if cwd else None,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            check=False,
        )
    finally:
        stop_evt.set()
        hb.join(timeout=1.0)

    if res.returncode != 0:
        if res.stdout:
            print(res.stdout[-3000:], flush=True)
        raise subprocess.CalledProcessError(res.returncode, cmd)
    if res.stdout:
        tail = [ln for ln in res.stdout.splitlines() if ln.strip()][-5:]
        for ln in tail:
            print(f"    {ln}", flush=True)


def clone_and_build_transcribe_cpp() -> tuple[Path, Path]:
    print("[1/5] Cloning & building handy-computer/transcribe.cpp (-j 2)...", flush=True)
    if not TRANSCRIBE_REPO.exists():
        run_checked(
            [
                "git",
                "clone",
                "--depth",
                "1",
                "--recurse-submodules",
                "--shallow-submodules",
                "https://github.com/handy-computer/transcribe.cpp.git",
                str(TRANSCRIBE_REPO),
            ]
        )

    build_dir = TRANSCRIBE_REPO / "build"
    run_checked(
        [
            "cmake",
            "-B",
            str(build_dir),
            "-S",
            str(TRANSCRIBE_REPO),
            "-DCMAKE_BUILD_TYPE=Release",
            "-DTRANSCRIBE_BUILD_TOOLS=ON",
        ]
    )
    run_checked(
        [
            "cmake",
            "--build",
            str(build_dir),
            "--target",
            "transcribe-quantize",
            "transcribe-cli",
            "-j",
            "2",
        ]
    )

    quant_bin = next(p for p in build_dir.rglob("transcribe-quantize") if p.is_file())
    cli_bin = next(p for p in build_dir.rglob("transcribe-cli") if p.is_file())
    print(f"  Built: {quant_bin} & {cli_bin}", flush=True)
    return quant_bin, cli_bin


def merge_adapter_in_subprocess() -> None:
    print("\n[2/5] Merging LoRA v1.1 into Parakeet v3 (.nemo) in isolated subprocess...", flush=True)
    helper = WORK_DIR / "do_merge.py"
    helper.write_text(MERGE_SUBPROCESS_CODE, encoding="utf-8")
    run_checked([sys.executable, str(helper)], label="merge-nemo")
    assert MERGED_NEMO_PATH.exists(), f"Merged .nemo missing: {MERGED_NEMO_PATH}"


def convert_nemo_to_f32_gguf() -> Path:
    print("\n[3/5] Converting merged .nemo -> GGUF F32 via convert-parakeet.py...", flush=True)
    conv_script = TRANSCRIBE_REPO / "scripts" / "convert-parakeet.py"
    assert conv_script.exists(), f"Converter not found at {conv_script}"

    # convert-parakeet.py infers the variant slug from out_path's parent directory name!
    variant_dir = WORK_DIR / "parakeet-tdt-0.6b-v3"
    variant_dir.mkdir(parents=True, exist_ok=True)
    f32_target = variant_dir / "parakeet-tdt-0.6b-v3-F32.gguf"
    cmd = [
        sys.executable,
        str(conv_script),
        "--repo-id",
        "nvidia/parakeet-tdt-0.6b-v3",
        str(MERGED_NEMO_PATH),
        str(f32_target),
    ]
    run_checked(cmd, cwd=TRANSCRIBE_REPO, label="convert-parakeet")
    assert f32_target.exists(), f"Expected F32 GGUF not found: {f32_target}"
    print(f"  Generated F32 GGUF: {f32_target} ({f32_target.stat().st_size / 1e9:.2f} GB)", flush=True)
    # Free 2.5 GB disk immediately before quantization
    MERGED_NEMO_PATH.unlink(missing_ok=True)
    return f32_target


def quantize_to_q8_0(quant_bin: Path, f32_gguf: Path) -> Path:
    print("\n[4/5] Quantizing F32 GGUF -> Q8_0 (matching Hex Windows format)...", flush=True)
    help_proc = subprocess.run([str(quant_bin), "--help"], text=True, capture_output=True, check=False)
    help_out = (help_proc.stdout or "") + (help_proc.stderr or "")

    if "--quant" in help_out:
        cmd = [str(quant_bin), str(f32_gguf), str(FINAL_GGUF_PATH), "--quant", "Q8_0"]
    else:
        cmd = [str(quant_bin), str(f32_gguf), str(FINAL_GGUF_PATH), "Q8_0"]

    run_checked(cmd, label="quantize-Q8_0")
    assert FINAL_GGUF_PATH.exists(), f"Quantized GGUF missing: {FINAL_GGUF_PATH}"
    size_mb = FINAL_GGUF_PATH.stat().st_size / (1024 * 1024)
    print(f"  Quantized Q8_0 GGUF: {FINAL_GGUF_PATH} ({size_mb:.1f} MB)", flush=True)

    f32_gguf.unlink(missing_ok=True)
    return FINAL_GGUF_PATH


def evaluate_gguf_on_test_set(cli_bin: Path, gguf_path: Path) -> None:
    print("\n[5/5] Evaluating quantized GGUF Q8_0 on TEST set (19 clips)...", flush=True)
    ds_dir = WORK_DIR / "dataset"
    ds_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(DATASET_ZIP, "r") as zf:
        zf.extractall(ds_dir)

    test_manifest = ds_dir / "data" / "manifests" / "test.jsonl"
    rows = [
        json.loads(ln)
        for ln in test_manifest.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]

    preds_path = WORK_DIR / "lora_v1_1_gguf_q8_test_preds.jsonl"
    report_path = WORK_DIR / "lora_v1_1_gguf_q8_test_report.json"

    preds_rows = []
    for idx, row in enumerate(rows, start=1):
        wav_path = (ds_dir / row["audio_filepath"]).resolve()
        res = subprocess.run(
            [str(cli_bin), "-m", str(gguf_path), str(wav_path)],
            text=True,
            capture_output=True,
            check=True,
        )
        match = re.search(r"run:\s*ok\s+text:\s*(.*?)\s+segments:", res.stdout, flags=re.DOTALL)
        if match:
            pred_text = " ".join(match.group(1).split()).strip()
        else:
            lines = [
                ln.strip()
                for ln in res.stdout.splitlines()
                if ln.strip() and not ln.strip().startswith(("[", "transcribe", "loaded", "model"))
            ]
            pred_text = " ".join(lines).strip()
        if idx <= 3:
            print(f"  sample {idx}: {pred_text[:100]}", flush=True)
        enriched = dict(row)
        enriched["prediction"] = pred_text
        preds_rows.append(enriched)

    with preds_path.open("w", encoding="utf-8") as f:
        for r in preds_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    eval_res = subprocess.run(
        [
            sys.executable,
            str(ds_dir / "scripts" / "06_evaluate.py"),
            "--predictions",
            str(preds_path),
            "--glossary",
            str(ds_dir / "configs" / "glossary.txt"),
            "--label",
            "LoRA v1.1 GGUF Q8_0 — TEST personnel",
            "--out",
            str(report_path),
        ],
        text=True,
        capture_output=True,
        check=True,
    )
    print(eval_res.stdout, flush=True)

    with zipfile.ZipFile(EVAL_ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(preds_path, arcname=f"results/{preds_path.name}")
        zf.write(report_path, arcname=f"results/{report_path.name}")
    print(f"[done] Packaged GGUF eval -> {EVAL_ZIP_PATH}", flush=True)


def main() -> None:
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    quant_bin, cli_bin = clone_and_build_transcribe_cpp()
    merge_adapter_in_subprocess()
    f32_gguf = convert_nemo_to_f32_gguf()
    q8_gguf = quantize_to_q8_0(quant_bin, f32_gguf)
    if DATASET_ZIP.exists():
        try:
            evaluate_gguf_on_test_set(cli_bin, q8_gguf)
        except (subprocess.CalledProcessError, OSError, ValueError, RuntimeError) as exc:
            print(f"[warn] GGUF CLI evaluation skipped: {exc}", flush=True)
            with zipfile.ZipFile(EVAL_ZIP_PATH, "w") as zf:
                zf.writestr("results/gguf_eval_error.txt", str(exc))
    else:
        with zipfile.ZipFile(EVAL_ZIP_PATH, "w") as zf:
            zf.writestr("results/gguf_eval_skipped.txt", "dataset zip not uploaded")
    print(f"\nALL DONE! Final Hex-ready model: {FINAL_GGUF_PATH}", flush=True)


if __name__ == "__main__":
    main()
