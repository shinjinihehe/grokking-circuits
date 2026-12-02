import math

import torch

from grok.fourier import fourier_basis, freq_of_row, neuron_frequency_fractions, norm_per_frequency


def test_basis_is_orthonormal():
    F, names = fourier_basis(11)
    assert F.shape == (11, 11) and names[:3] == ["const", "cos 1", "sin 1"]
    assert torch.allclose(F @ F.T, torch.eye(11, dtype=F.dtype), atol=1e-10)
    assert [freq_of_row(i) for i in range(5)] == [0, 1, 1, 2, 2]


def test_pure_cosine_lands_on_its_frequency():
    p, k = 13, 4
    a = torch.arange(p, dtype=torch.float64)
    v = 3 * torch.cos(2 * math.pi * k * a / p + 0.7)  # any phase: shared by cos k and sin k
    F, _ = fourier_basis(p)
    norms = norm_per_frequency(F @ v)
    assert norms.argmax() == k and norms[k] / norms.sum() > 0.999
    assert torch.isclose(norms.sum(), v.pow(2).sum())  # Parseval


def test_neuron_built_from_one_frequency_is_assigned_to_it():
    p, k = 13, 5
    a = torch.arange(p, dtype=torch.float64)
    ca, cb = torch.cos(2 * math.pi * k * a / p)[:, None], torch.cos(2 * math.pi * k * a / p)[None, :]
    sa = torch.sin(2 * math.pi * k * a / p)[:, None]
    grid = (1 + ca * cb - 0.5 * sa * cb + 2 * ca)[..., None]  # (p, p, 1)
    F, _ = fourier_basis(p)
    frac = neuron_frequency_fractions(grid, F)
    assert frac[0].argmax() == k and frac[0, k] > 0.999
