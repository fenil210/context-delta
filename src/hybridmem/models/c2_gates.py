"""Zero-init low-rank gates on Gated DeltaNet write (beta) and decay (alpha).

Qwen3.5 computes, in ``Qwen3_5GatedDeltaNet.forward``:

    beta = sigmoid(in_proj_b(h))
    g    = -exp(A_log) * softplus(in_proj_a(h) + dt_bias)

``beta`` is the write strength. ``in_proj_a`` is the input-dependent decay
(alpha) pre-activation. A residual added *before* sigmoid / softplus keeps
both quantities inside their original ranges: beta stays in (0, 1), and g
stays <= 0.

The residual is a low-rank map ``up(down(h))`` with ``up`` initialized at 0,
so the module is exactly the stock projection at init.
"""

from __future__ import annotations

import torch
from torch import nn


class AdditiveLowRank(nn.Module):
    """``proj(x) + up(down(x))`` with ``up`` initialized to zero."""

    def __init__(self, proj: nn.Linear, rank: int):
        super().__init__()
        if rank < 1:
            raise ValueError(f"rank must be >= 1, got {rank}")
        self.proj = proj
        self.down = nn.Linear(proj.in_features, rank, bias=False)
        self.up = nn.Linear(rank, proj.out_features, bias=False)
        nn.init.normal_(self.down.weight, std=0.02)
        nn.init.zeros_(self.up.weight)
        # transformers re-inits parameters that lack this flag. The pretrained
        # projection must keep its loaded weights, and `up` must stay zero.
        for param in self.parameters():
            param._is_hf_initialized = True
        self._is_hf_initialized = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = self.proj(x)
        delta = self.up(self.down(x.to(dtype=self.down.weight.dtype)))
        return base + delta.to(dtype=base.dtype)

    def gate_parameters(self):
        return list(self.down.parameters()) + list(self.up.parameters())


def attach_gdn_gates(model: nn.Module, rank: int = 4) -> int:
    """Wrap every GDN ``in_proj_b`` (beta) and ``in_proj_a`` (alpha).

    Returns the number of GDN layers wrapped.
    """
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5GatedDeltaNet

    # Snapshot first. Replacing children while iterating modules() can skip layers.
    layers = [module for module in model.modules() if isinstance(module, Qwen3_5GatedDeltaNet)]
    for module in layers:
        module.in_proj_b = AdditiveLowRank(module.in_proj_b, rank)
        module.in_proj_a = AdditiveLowRank(module.in_proj_a, rank)
    n = len(layers)
    if n == 0:
        raise RuntimeError("no Qwen3_5GatedDeltaNet layers found")
    return n


def gate_parameters(model: nn.Module) -> list[nn.Parameter]:
    params: list[nn.Parameter] = []
    for module in model.modules():
        if isinstance(module, AdditiveLowRank):
            params.extend(module.gate_parameters())
    return params
