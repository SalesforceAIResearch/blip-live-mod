"""LoRA adapter for the LLM linear layers (xtuner v1 ships no PEFT).

`LoRALinear` **subclasses `_Linear`** so it keeps `weight`/`bias` at the SAME parameter names — the
pretrained weight still loads through the existing HF key map, and only `lora_A`/`lora_B` are new keys
(handled like the MoP prober: excluded from the strict `from_hf` check, init'd separately). Update:
`y = base(x) + (dropout(x) A^T) B^T * (alpha/r)`; base frozen, A/B trainable, B init 0 (starts == base).

`inject_lora(module, ...)` swaps target linears (by attribute name) for `LoRALinear`, reusing the base
weight/bias Parameters so param fully-qualified names are unchanged. Call BEFORE `fully_shard`.
`init_lora_params` (DTensor/FSDP-safe) and `merge_lora_into_base` (for a standard HF export) are helpers.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.tensor import DTensor, Replicate

from .linear import _Linear
from xtuner.v1.utils.init_weight import init_params


def _local(t):
    return t.to_local() if isinstance(t, DTensor) else t


class LoRALinear(_Linear):
    def __init__(self, in_features, out_features, bias=True, device=None, dtype=None,
                 r=16, alpha=32, dropout=0.0):
        super().__init__(in_features, out_features, bias=bias, device=device, dtype=dtype)
        self.r = int(r)
        self.lora_scaling = float(alpha) / float(r)
        self.lora_dropout = nn.Dropout(dropout) if dropout and dropout > 0 else nn.Identity()
        self.lora_A = nn.Parameter(torch.zeros(self.r, in_features, device=device, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(out_features, self.r, device=device, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = super().forward(x)
        A = _local(self.lora_A)
        B = _local(self.lora_B)
        lora = F.linear(F.linear(self.lora_dropout(x).to(A.dtype), A), B) * self.lora_scaling
        return base + lora.to(base.dtype)

    @torch.no_grad()
    def init_lora(self):
        # DTensor/FSDP-safe: A ~ Kaiming, B = 0 (initial ΔW = 0).
        init_params(self.lora_A, lambda t: nn.init.kaiming_uniform_(t, a=math.sqrt(5)))
        init_params(self.lora_B, nn.init.zeros_)

    @torch.no_grad()
    def _apply_delta(self, sign: float):
        A = self.lora_A.full_tensor() if isinstance(self.lora_A, DTensor) else self.lora_A
        B = self.lora_B.full_tensor() if isinstance(self.lora_B, DTensor) else self.lora_B
        delta = (B.float() @ A.float()) * (self.lora_scaling * sign)  # (out, in)
        w = self.weight
        if isinstance(w, DTensor):
            full = w.full_tensor().float() + delta
            new = DTensor.from_local(full.to(w.dtype), w.device_mesh, [Replicate()]).redistribute(
                w.device_mesh, w.placements)
            w.copy_(new)
        else:
            w.add_(delta.to(w.dtype))

    @torch.no_grad()
    def merge_lora_into_base(self):
        assert not getattr(self, "_lora_merged", False), "LoRA already merged"
        self._apply_delta(+1.0)
        self._lora_merged = True

    @torch.no_grad()
    def unmerge_lora_from_base(self):
        assert getattr(self, "_lora_merged", False), "LoRA not merged"
        self._apply_delta(-1.0)
        self._lora_merged = False


def inject_lora(root: nn.Module, r: int, alpha: float, dropout: float, target_names) -> int:
    """Swap child linears named in `target_names` for `LoRALinear`, reusing base weight/bias params."""
    targets = set(target_names)
    n = 0
    for module in root.modules():
        for name, child in list(module.named_children()):
            if name in targets and isinstance(child, nn.Linear) and not isinstance(child, LoRALinear):
                new = LoRALinear(child.in_features, child.out_features, bias=child.bias is not None,
                                 device=child.weight.device, dtype=child.weight.dtype,
                                 r=r, alpha=alpha, dropout=dropout)
                new.weight = child.weight            # reuse the SAME pretrained param (name unchanged)
                if child.bias is not None:
                    new.bias = child.bias
                new.weight.requires_grad_(False)
                if new.bias is not None:
                    new.bias.requires_grad_(False)
                setattr(module, name, new)
                n += 1
    return n


def init_lora_params(root: nn.Module):
    for m in root.modules():
        if isinstance(m, LoRALinear):
            m.init_lora()


def merge_lora_into_base(root: nn.Module):
    for m in root.modules():
        if isinstance(m, LoRALinear):
            m.merge_lora_into_base()


def unmerge_lora_from_base(root: nn.Module):
    for m in root.modules():
        if isinstance(m, LoRALinear):
            m.unmerge_lora_from_base()
