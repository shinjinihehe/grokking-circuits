import copy
import json

from grok.train import train
from grok.utils import load_config


def test_early_stop_saves_the_final_checkpoint(tmp_path):
    cfg = copy.deepcopy(load_config("configs/replicate.toml"))
    cfg["data"]["p"] = 7
    cfg["train"].update(epochs=400, log_every=10, checkpoint_every=1000, stop_at_test_acc=0.0, stop_patience=3)
    out = train(cfg, tmp_path, device="cpu", verbose=False)
    ckpts = sorted(p.name for p in tmp_path.glob("ckpt_*.pt"))
    assert out["epochs_run"] == 20 and ckpts[-1] == "ckpt_000020.pt"
    assert json.loads((tmp_path / "config.json").read_text())["data"]["p"] == 7
