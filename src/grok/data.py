"""Modular-arithmetic datasets: every pair (a, b) as tokens [a, b, =], label (a op b) mod p."""
from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class ModularData:
    p: int
    op: str
    train_x: torch.Tensor  # (n_train, 3) token ids
    train_y: torch.Tensor  # (n_train,)
    test_x: torch.Tensor
    test_y: torch.Tensor

    @property
    def eq_token(self) -> int:
        return self.p  # the "=" token sits after the p number tokens

    @property
    def d_vocab(self) -> int:
        return self.p + 1


def all_pairs(p: int, op: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Full table in row-major (a, b) order, so results can be reshaped to a (p, p) grid."""
    if op == "add":
        values = torch.arange(p)
    elif op == "mul":
        values = torch.arange(1, p)  # 0 has no multiplicative inverse; drop it
    else:
        raise ValueError(f"unknown op {op!r}")
    a = values.repeat_interleave(len(values))
    b = values.repeat(len(values))
    eq = torch.full_like(a, p)
    x = torch.stack([a, b, eq], dim=1)
    y = (a + b) % p if op == "add" else (a * b) % p
    return x, y


def make_data(p: int, op: str = "add", train_frac: float = 0.3, data_seed: int = 0) -> ModularData:
    x, y = all_pairs(p, op)
    g = torch.Generator().manual_seed(data_seed)
    perm = torch.randperm(len(x), generator=g)
    n_train = int(round(train_frac * len(x)))
    tr, te = perm[:n_train], perm[n_train:]
    return ModularData(p=p, op=op, train_x=x[tr], train_y=y[tr], test_x=x[te], test_y=y[te])
