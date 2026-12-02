"""Fourier analysis on Z_p.

The real Fourier basis on Z_p (p odd) has one constant vector and, for each frequency
k = 1..(p-1)/2, a pair cos(2*pi*k*a/p), sin(2*pi*k*a/p). Normalised, the p vectors are an
orthonormal basis of R^p, so projecting onto it just re-expresses a vector, and the squared
norm splits exactly across frequencies.
"""
from __future__ import annotations

import math

import torch


def fourier_basis(p: int) -> tuple[torch.Tensor, list[str]]:
    """(p, p) matrix whose rows are the orthonormal basis vectors, plus a name for each row."""
    a = torch.arange(p, dtype=torch.float64)
    rows, names = [torch.ones(p, dtype=torch.float64)], ["const"]
    for k in range(1, (p - 1) // 2 + 1):
        rows += [torch.cos(2 * math.pi * k * a / p), torch.sin(2 * math.pi * k * a / p)]
        names += [f"cos {k}", f"sin {k}"]
    F = torch.stack(rows)
    return F / F.norm(dim=1, keepdim=True), names


def freq_of_row(i: int) -> int:
    """Frequency of basis row i (0 for the constant)."""
    return (i + 1) // 2


def norm_per_frequency(coeffs: torch.Tensor) -> torch.Tensor:
    """Given Fourier coefficients along dim 0 (p rows, any trailing dims), the squared norm per
    frequency: entry 0 is the constant, entry k sums the cos k and sin k rows."""
    sq = coeffs.pow(2).reshape(coeffs.shape[0], -1).sum(1)
    n_freq = (coeffs.shape[0] - 1) // 2
    out = torch.zeros(n_freq + 1, dtype=sq.dtype)
    out[0] = sq[0]
    out[1:] = sq[1::2] + sq[2::2]
    return out


def neuron_frequency_fractions(grid: torch.Tensor, F: torch.Tensor) -> torch.Tensor:
    """For activations on the full (a, b) table, grid of shape (p, p, n_neurons), return
    (n_neurons, n_freq + 1): for each neuron and frequency k, the fraction of its non-constant
    variance carried by the 2D Fourier terms built only from frequency k (cos/sin k in a, in b,
    and their four products). Column 0 is unused (always 0)."""
    p = F.shape[0]
    coeffs = torch.einsum("ia,jb,abn->ijn", F, F, grid.to(torch.float64))  # 2D transform
    sq = coeffs.pow(2)
    total = sq.sum((0, 1)) - sq[0, 0]  # drop the constant term
    n_freq = (p - 1) // 2
    out = torch.zeros(grid.shape[-1], n_freq + 1, dtype=torch.float64)
    for k in range(1, n_freq + 1):
        rows = [2 * k - 1, 2 * k]
        terms = sq[rows][:, [0] + rows].sum((0, 1)) + sq[0, rows].sum(0)  # (k,const)+(k,k) and (const,k)
        out[:, k] = terms / total.clamp_min(1e-30)
    return out
