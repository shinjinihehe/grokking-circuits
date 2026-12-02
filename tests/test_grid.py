from grok.grid import grid_configs
from grok.utils import load_config


def test_grid_is_the_preregistered_90_runs():
    cfgs = grid_configs(load_config("configs/replicate.toml"))
    assert len(cfgs) == 90 and len({c["name"] for c in cfgs}) == 90
    assert {c["data"]["p"] for c in cfgs} == {59, 97, 113}
    assert {c["train"]["weight_decay"] for c in cfgs} == {0.3, 1.0, 3.0}
    assert all(c["train"]["epochs"] == 40_000 for c in cfgs)
    assert cfgs[0]["train"]["weight_decay"] == 0.3  # longest runs scheduled first
