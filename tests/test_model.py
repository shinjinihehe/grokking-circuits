import torch

from grok.model import build_model
from grok.train import loss_and_acc


def small():
    return build_model(d_vocab=8, p=7, d_model=16, n_heads=2, d_head=8, d_mlp=32, model_seed=0)


def test_shapes_and_no_biases():
    m = small()
    assert m(torch.tensor([[1, 2, 7]])).shape == (1, 3, 7)
    assert all(n.startswith("W_") for n, _ in m.named_parameters())


def test_same_seed_same_weights():
    assert torch.equal(small().W_E, small().W_E)


def test_cache_records_named_activations():
    _, cache = small()(torch.tensor([[1, 2, 7]]), cache=True)
    assert cache["mlp.post"].shape == (1, 3, 32) and (cache["mlp.post"] >= 0).all()
    assert cache["attn.pattern"].shape == (1, 2, 3, 3)
    assert torch.allclose(cache["attn.pattern"].sum(-1), torch.ones(1, 2, 3))
    assert (cache["attn.pattern"][0, :, 0, 1:] == 0).all()  # causal: position 0 sees only itself


def test_hooks_can_ablate():
    m, x = small(), torch.tensor([[1, 2, 7]])
    zeroed = m(x, hooks={"mlp.post": torch.zeros_like})
    _, cache = m(x, cache=True)
    no_mlp = (cache["resid_mid"] @ m.W_U)
    assert torch.allclose(zeroed, no_mlp, atol=1e-6)


def test_untrained_loss_is_near_uniform():
    m = build_model(d_vocab=114, p=113, model_seed=0)
    x = torch.tensor([[1, 2, 113], [5, 9, 113]])
    loss, _ = loss_and_acc(m, x, torch.tensor([3, 14]))
    assert abs(loss.item() - torch.log(torch.tensor(113.0)).item()) < 1.5
