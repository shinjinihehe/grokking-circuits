import torch

from grok.fourier import fourier_basis
from grok.model import build_model
from grok.phase3 import embedding_with


def test_embedding_rebuild_is_exact_when_keeping_everything_and_zero_when_keeping_nothing():
    p = 11
    m = build_model(d_vocab=p + 1, p=p, d_model=16, n_heads=2, d_head=8, d_mlp=32, model_seed=0)
    F, _ = fourier_basis(p)
    assert torch.allclose(embedding_with(m, F, torch.ones(p, dtype=torch.bool)), m.W_E.detach(), atol=1e-5)
    nothing = embedding_with(m, F, torch.zeros(p, dtype=torch.bool))
    assert torch.allclose(nothing[:p], torch.zeros(p, 16), atol=1e-6)
    assert torch.equal(nothing[p], m.W_E.detach()[p])  # the "=" row is never touched
