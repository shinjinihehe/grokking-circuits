import math

import torch

from grok.phase4 import gini, key_directions, split_logits


def test_gini_extremes():
    assert abs(gini(torch.ones(10))) < 1e-9
    assert gini(torch.tensor([0.0] * 9 + [1.0])) > 0.85


def test_split_recovers_a_pure_algorithm_logit():
    p, k = 13, 3
    a = torch.arange(p).repeat_interleave(p).double(); b = torch.arange(p).repeat(p).double()
    c = torch.arange(p).double()
    L = torch.cos(2 * math.pi * k / p * (a[:, None] + b[:, None] - c[None, :])) + 0.5  # the clock algorithm
    D = key_directions(p, [k], a, b)
    restricted, excluded = split_logits(L, D)
    assert torch.allclose(restricted, L, atol=1e-9)
    assert torch.allclose(excluded, L.mean(0, keepdim=True).expand_as(L), atol=1e-9)
