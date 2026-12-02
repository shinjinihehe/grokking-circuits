"""Loading a trained run: config, data and a checkpoint into a model."""
from __future__ import annotations

import json
from pathlib import Path

import torch

from grok.data import all_pairs, make_data
from grok.model import build_model


def latest_checkpoint(run: Path) -> Path:
    return sorted(run.glob("ckpt_*.pt"))[-1]


def load_run(run: str | Path, ckpt: str | Path | None = None):
    run = Path(run)
    cfg = json.loads((run / "config.json").read_text())
    d, m = cfg["data"], cfg["model"]
    data = make_data(d["p"], d["op"], d["train_frac"], d["data_seed"])
    model = build_model(data.d_vocab, data.p, m["d_model"], m["n_heads"], m["d_head"], m["d_mlp"], m["act_fn"], m["model_seed"])
    model.load_state_dict(torch.load(ckpt or latest_checkpoint(run), map_location="cpu"))
    model.eval()
    x, y = all_pairs(d["p"], d["op"])
    return cfg, data, model, x, y
