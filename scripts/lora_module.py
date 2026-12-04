"""Pure-PyTorch LoRA (Low-Rank Adaptation) module for NVIDIA NeMo FastConformer encoders.

Why a clean, explicit PyTorch implementation instead of a black-box PEFT wrapper?
1. 100% compatible with NeMo's EncDecRNNTBPEModel and `asr_model.save_to("*.nemo")`
   (no PEFT/Lightning serialization conflicts when exporting to GGUF via transcribe.cpp).
2. Transparent math:
      y = W(x) + (alpha / r) * B(A(dropout(x)))
   and exact zero-latency merge:
      W_merged = W + (alpha / r) * (B @ A)
3. Tiny checkpoints: only the A/B adapter matrices (~10-30 MB) need saving per best epoch.
"""

from __future__ import annotations

import math
from collections.abc import Iterable

import torch
import torch.nn.functional as F
from torch import nn


class LoRALinear(nn.Module):
    """Drop-in replacement for nn.Linear that freezes W and trains low-rank A, B."""

    def __init__(
        self,
        base_linear: nn.Linear,
        rank: int = 16,
        alpha: float = 32.0,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.base = base_linear
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / float(rank)

        # Freeze the original pretrained weight and bias
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)

        in_features = base_linear.in_features
        out_features = base_linear.out_features
        device = base_linear.weight.device
        dtype = base_linear.weight.dtype

        self.lora_dropout = nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity()
        # Standard LoRA init: A ~ Kaiming uniform, B = 0 -> delta W = 0 at step 0
        self.lora_A = nn.Parameter(torch.empty((rank, in_features), device=device, dtype=dtype))
        self.lora_B = nn.Parameter(torch.zeros((out_features, rank), device=device, dtype=dtype))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        lora_out = F.linear(F.linear(self.lora_dropout(x), self.lora_A), self.lora_B)
        return base_out + self.scaling * lora_out

    @torch.no_grad()
    def merge_to_linear(self) -> nn.Linear:
        """Fold (alpha / r) * (B @ A) directly into base.weight and return plain nn.Linear."""
        delta_w = (self.lora_B @ self.lora_A) * self.scaling
        self.base.weight.data.add_(delta_w.to(self.base.weight.dtype))
        return self.base


def inject_lora_into_encoder(
    asr_model: nn.Module,
    target_names: Iterable[str] = (
        "linear_q",
        "linear_k",
        "linear_v",
        "linear_out",
        "linear1",
        "linear2",
    ),
    rank: int = 16,
    alpha: float = 32.0,
    dropout: float = 0.05,
) -> int:
    """Freeze all model weights and inject LoRALinear into targeted encoder Linear layers.

    Returns the number of replaced nn.Linear modules.
    """
    target_set = set(target_names)

    # Step 1: Freeze every parameter in the entire ASR model (encoder + decoder + joint)
    for param in asr_model.parameters():
        param.requires_grad_(False)

    # Step 2: Replace matching nn.Linear layers inside asr_model.encoder
    encoder = asr_model.encoder
    replaced = 0
    for _module_name, module in encoder.named_modules():
        for child_name, child in list(module.named_children()):
            if child_name in target_set and isinstance(child, nn.Linear):
                setattr(
                    module,
                    child_name,
                    LoRALinear(child, rank=rank, alpha=alpha, dropout=dropout),
                )
                replaced += 1

    return replaced


def extract_lora_state_dict(asr_model: nn.Module) -> dict[str, torch.Tensor]:
    """Return a compact CPU copy of only the trainable LoRA parameters (lora_A, lora_B)."""
    return {
        name: param.detach().cpu().clone()
        for name, param in asr_model.named_parameters()
        if param.requires_grad
    }


def load_lora_state_dict(asr_model: nn.Module, lora_state: dict[str, torch.Tensor]) -> None:
    """Load saved LoRA adapter weights back into an already-injected model."""
    params = dict(asr_model.named_parameters())
    missing = [k for k in lora_state if k not in params]
    if missing:
        raise KeyError(f"Adapter keys not found in model: {missing[:5]}")
    with torch.no_grad():
        for name, tensor in lora_state.items():
            params[name].copy_(tensor.to(params[name].device, dtype=params[name].dtype))


def merge_and_unwrap_lora(asr_model: nn.Module) -> int:
    """Merge all LoRALinear weights back into plain nn.Linear layers for zero-latency export.

    After this call, `asr_model` has the exact original Parakeet-TDT-0.6b-v3 architecture
    and can be saved directly via `asr_model.save_to("merged.nemo")`.
    """
    merged = 0
    for _module_name, module in asr_model.encoder.named_modules():
        for child_name, child in list(module.named_children()):
            if isinstance(child, LoRALinear):
                setattr(module, child_name, child.merge_to_linear())
                merged += 1
    return merged


def count_parameters(model: nn.Module) -> tuple[int, int, float]:
    """Return (trainable_params, total_params, trainable_pct)."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    pct = (100.0 * trainable / total) if total > 0 else 0.0
    return trainable, total, pct
