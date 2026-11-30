"""The low-rank residual is a no-op when the up-projection is zero."""

import torch
from torch import nn

from hybridmem.models.c2_gates import AdditiveLowRank


def test_zero_up_matches_base_projection():
    torch.manual_seed(0)
    base = nn.Linear(8, 4, bias=False)
    wrapped = AdditiveLowRank(base, rank=2)
    x = torch.randn(3, 8)
    with torch.no_grad():
        expected = base(x)
        got = wrapped(x)
    assert torch.equal(expected, got)


def test_zero_up_matches_in_bf16():
    torch.manual_seed(1)
    base = nn.Linear(8, 4, bias=False).to(dtype=torch.bfloat16)
    wrapped = AdditiveLowRank(base, rank=2)
    x = torch.randn(2, 5, 8, dtype=torch.bfloat16)
    with torch.no_grad():
        assert torch.equal(base(x), wrapped(x))
