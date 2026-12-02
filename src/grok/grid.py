"""Phase 5 grid runner: 90 small runs, in parallel, resumable.

Usage:
  python -m grok.grid --workers 5            # run everything not yet done
  python -m grok.grid --list                 # show the grid and what is finished

Each run writes results/grid/<name>/ with metrics.jsonl, a checkpoint every 5,000 epochs plus the
final one, and done.json (milestones and key frequencies of the final model). Finished runs (those
with done.json) are skipped, so the command can be stopped and restarted at any time.
Grid and rules: PREREG.md.
"""
from __future__ import annotations

import argparse
import copy
import itertools
import json
import time
from multiprocessing import Pool
from pathlib import Path

import pandas as pd
import torch

from grok.utils import load_config

PRIMES = [59, 97, 113]
WEIGHT_DECAYS = [0.3, 1.0, 3.0]
TRAIN_FRACS = [0.3, 0.5]
SEEDS = [0, 1, 2, 3, 4]
MAX_EPOCHS = 40_000
KEY_SHARE = 0.05
ROOT = Path("results/grid")


def grid_configs(base: dict) -> list[dict]:
    cfgs = []
    for p, wd, frac, seed in itertools.product(PRIMES, WEIGHT_DECAYS, TRAIN_FRACS, SEEDS):
        c = copy.deepcopy(base)
        c["name"] = f"p{p}_wd{wd}_f{frac}_s{seed}"
        c["data"].update(p=p, train_frac=frac, data_seed=1000 + seed)
        c["model"]["model_seed"] = 2000 + seed
        c["train"].update(weight_decay=wd, epochs=MAX_EPOCHS, checkpoint_every=5000, stop_patience=10)
        c["grid"] = {"p": p, "weight_decay": wd, "train_frac": frac, "seed": seed}
        cfgs.append(c)
    # longest runs first (small weight decay, large p) so the pool finishes evenly
    return sorted(cfgs, key=lambda c: (c["grid"]["weight_decay"], -c["grid"]["p"], -c["grid"]["train_frac"]))


def key_frequencies(model, p: int) -> tuple[list[int], float]:
    from grok.fourier import fourier_basis, norm_per_frequency
    F, _ = fourier_basis(p)
    norms = norm_per_frequency(F @ model.W_E.detach()[:p].double())
    share = norms / norms.sum()
    key = sorted(int(k) for k in range(1, len(share)) if share[k] >= KEY_SHARE)
    return key, float(share[key].sum()) if key else 0.0


def milestones(metrics: pd.DataFrame) -> dict:
    def first(col, thr):
        hit = metrics[metrics[col] >= thr]
        return int(hit["epoch"].iloc[0]) if len(hit) else None
    mem, grok = first("train_acc", 0.99), first("test_acc", 0.99)
    return {"memorised_epoch": mem, "grokked_epoch": grok, "grokked": grok is not None,
            "delay": (grok - mem) if grok is not None and mem is not None else None,
            "final_test_acc": float(metrics["test_acc"].iloc[-1]), "epochs_run": int(metrics["epoch"].iloc[-1])}


def run_one(cfg: dict) -> dict:
    torch.set_num_threads(1)
    from grok.run_io import load_run
    from grok.train import train
    out = ROOT / cfg["name"]
    t0 = time.time()
    train(cfg, out, device="cpu", verbose=False)
    m = milestones(pd.read_json(out / "metrics.jsonl", lines=True))
    _, data, model, _, _ = load_run(out)
    key, share = key_frequencies(model, data.p)
    done = {**cfg["grid"], **m, "key_frequencies": key, "key_share": share, "minutes": round((time.time() - t0) / 60, 1)}
    (out / "done.json").write_text(json.dumps(done, indent=2))
    return {"name": cfg["name"], **done}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/replicate.toml")
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()
    cfgs = grid_configs(load_config(args.config))
    todo = [c for c in cfgs if not (ROOT / c["name"] / "done.json").exists()]
    print(f"{len(cfgs)} runs in grid, {len(cfgs) - len(todo)} done, {len(todo)} to go", flush=True)
    if args.list or not todo:
        return
    with Pool(args.workers, maxtasksperchild=1) as pool:
        for i, r in enumerate(pool.imap_unordered(run_one, todo), 1):
            print(f"[{i}/{len(todo)}] {r['name']}: grokked={r['grokked']} epoch={r['grokked_epoch']} "
                  f"key={r['key_frequencies']} ({r['minutes']} min)", flush=True)


if __name__ == "__main__":
    main()
