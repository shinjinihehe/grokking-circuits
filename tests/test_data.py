import torch

from grok.data import all_pairs, make_data


def test_addition_table_is_complete_and_correct():
    x, y = all_pairs(7, "add")
    assert x.shape == (49, 3) and (x[:, 2] == 7).all()
    assert torch.equal(y, (x[:, 0] + x[:, 1]) % 7)


def test_multiplication_drops_zero():
    x, y = all_pairs(7, "mul")
    assert x.shape == (36, 3) and x[:, :2].min() == 1
    assert torch.equal(y, (x[:, 0] * x[:, 1]) % 7)


def test_split_is_disjoint_seeded_and_sized():
    a = make_data(113, "add", 0.3, data_seed=598)
    b = make_data(113, "add", 0.3, data_seed=598)
    assert torch.equal(a.train_x, b.train_x)
    assert len(a.train_x) == round(0.3 * 113 * 113) and len(a.train_x) + len(a.test_x) == 113 * 113
    train_rows = {tuple(r) for r in a.train_x.tolist()}
    assert not train_rows & {tuple(r) for r in a.test_x.tolist()}
