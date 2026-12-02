"""Full-batch AdamW training with checkpoints and a metrics log.

Usage:
  python -m grok.train --config configs/replicate.toml                 # full run
  python -m grok.train --config configs/replicate.toml --epochs 200    # smoke test / benchmark
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from grok.data import make_data
from grok.model import build_model
from grok.utils import load_config, pick_device, set_seed


def loss_and_acc(model, x, y):
    logits = model(x)[:, -1, :]                                  # predict at the "=" position
    # float64 because the late-training loss gets tiny; MPS has no float64, so float32 there
    wide = torch.float32 if logits.device.type == "mps" else torch.float64
    loss = F.cross_entropy(logits.to(wide), y)
    acc = (logits.argmax(-1) == y).float().mean()
    return loss, acc


def train(cfg: dict, out_dir: Path, epochs: int | None = None, device: str | None = None, verbose: bool = True) -> dict:
    dev = pick_device(device)
    d, m, t = cfg["data"], cfg["model"], cfg["train"]
    set_seed(m["model_seed"])
    data = make_data(d["p"], d["op"], d["train_frac"], d["data_seed"])
    model = build_model(data.d_vocab, data.p, m["d_model"], m["n_heads"], m["d_head"], m["d_mlp"],
                        m["act_fn"], m["model_seed"], str(dev))
    opt = torch.optim.AdamW([q for q in model.parameters() if q.requires_grad],
                            lr=t["lr"], weight_decay=t["weight_decay"], betas=tuple(t["betas"]))
    tx, ty = data.train_x.to(dev), data.train_y.to(dev)
    vx, vy = data.test_x.to(dev), data.test_y.to(dev)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2))
    n_epochs = epochs or t["epochs"]
    above, start, log = 0, time.time(), open(out_dir / "metrics.jsonl", "w")
    for epoch in range(n_epochs + 1):
        model.train()
        loss, acc = loss_and_acc(model, tx, ty)
        if epoch > 0:  # epoch 0 logs the untrained model
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        if epoch % t["log_every"] == 0 or epoch == n_epochs:
            model.eval()
            with torch.no_grad():
                test_loss, test_acc = loss_and_acc(model, vx, vy)
            row = {"epoch": epoch, "train_loss": loss.item(), "train_acc": acc.item(),
                   "test_loss": test_loss.item(), "test_acc": test_acc.item(), "seconds": round(time.time() - start, 2)}
            log.write(json.dumps(row) + "\n"); log.flush()
            if verbose:
                print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()), flush=True)
            above = above + 1 if row["test_acc"] >= t["stop_at_test_acc"] else 0
        stopping = above >= t["stop_patience"]
        # always save the last epoch, including when stopping early: analyses load the latest checkpoint
        if epoch % t["checkpoint_every"] == 0 or epoch == n_epochs or stopping:
            torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, out_dir / f"ckpt_{epoch:06d}.pt")
        if stopping:
            if verbose:
                print(f"stopping early at epoch {epoch}: test accuracy held above {t['stop_at_test_acc']}")
            break
    log.close()
    return {"device": str(dev), "epochs_run": epoch, "seconds": round(time.time() - start, 2)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--epochs", type=int, default=None, help="override the config (smoke tests, benchmarks)")
    ap.add_argument("--device", default=None, help="cpu | mps | cuda (default: best available)")
    ap.add_argument("--out", default=None, help="output dir (default: results/<config name>)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    out = Path(args.out or f"results/{cfg['name']}")
    print(json.dumps(train(cfg, out, args.epochs, args.device)))


if __name__ == "__main__":
    main()
