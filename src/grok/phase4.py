"""Phase 4: progress measures over training (Nanda et al. 2023, section 5).

Usage: python -m grok.phase4 results/replicate-add-p113
Needs phase2/fourier.json (the final model's key frequencies). Writes <run>/phase4/.

On every checkpoint, with the key frequencies K fixed from the final model:
  - restricted loss: keep only the parts of the logits that the algorithm uses, i.e. for each answer
    c the components along cos(w_k(a+b)) and sin(w_k(a+b)), k in K (plus the mean). Measured on
    the full table. Low means "the circuit alone already solves the task".
  - excluded loss: remove exactly those components, measured on the training set. High means
    "the model now relies on the circuit even for the examples it memorised".
  - Gini coefficient of the embedding's per-frequency norms (sparsity in Fourier space).
  - total weight norm (what weight decay pushes down).
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch
import torch.nn.functional as F_

from grok.fourier import fourier_basis, norm_per_frequency
from grok.run_io import load_run


def gini(v: torch.Tensor) -> float:
    v = torch.sort(v.double().flatten()).values
    n = len(v)
    return float((2 * torch.arange(1, n + 1, dtype=torch.float64) - n - 1).mul(v).sum() / (n * v.sum()))


def key_directions(p: int, key: list[int], a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """(n_inputs, 2|K|) orthonormal columns cos(w_k(a+b)), sin(w_k(a+b)) over the full table."""
    cols = []
    for k in key:
        w = 2 * math.pi * k / p
        cols += [torch.cos(w * (a + b)), torch.sin(w * (a + b))]
    D = torch.stack(cols, 1).double()
    return D / D.norm(dim=0, keepdim=True)


def split_logits(L: torch.Tensor, D: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """L: (n_inputs, p) logits on the full table. Returns (restricted, excluded) logits."""
    mean = L.mean(0, keepdim=True)
    key_part = D @ (D.T @ (L - mean))
    return mean + key_part, L - key_part


def main() -> None:
    run = Path(sys.argv[1])
    out = run / "phase4"
    out.mkdir(exist_ok=True)
    cfg, data, model, x, y = load_run(run)
    key = json.loads((run / "phase2" / "fourier.json").read_text())["key_frequencies"]
    p = data.p
    F, _ = fourier_basis(p)
    D = key_directions(p, key, x[:, 0].double(), x[:, 1].double())
    # training rows inside the full table (full table is row-major in (a, b))
    train_rows = data.train_x[:, 0] * p + data.train_x[:, 1]
    metrics = pd.read_json(run / "metrics.jsonl", lines=True).set_index("epoch")

    rows = []
    for ck in sorted(run.glob("ckpt_*.pt")):
        epoch = int(ck.stem.split("_")[1])
        model.load_state_dict(torch.load(ck, map_location="cpu"))
        with torch.no_grad():
            L = model(x)[:, -1].double()
        restricted, excluded = split_logits(L, D)
        emb = norm_per_frequency(F @ model.W_E.detach()[:p].double())[1:]
        rows.append({
            "epoch": epoch,
            "train_loss": float(metrics.loc[epoch, "train_loss"]), "test_loss": float(metrics.loc[epoch, "test_loss"]),
            "test_acc": float(metrics.loc[epoch, "test_acc"]),
            "restricted_loss": float(F_.cross_entropy(restricted, y)),
            "excluded_loss": float(F_.cross_entropy(excluded[train_rows], y[train_rows])),
            "gini_embedding": gini(emb),
            "weight_norm": float(sum(q.detach().double().pow(2).sum() for q in model.parameters()).sqrt()),
        })
    df = pd.DataFrame(rows)
    df.to_csv(out / "progress.csv", index=False)

    def first(cond):
        hit = df[cond]
        return int(hit["epoch"].iloc[0]) if len(hit) else None
    memorised = first(df["train_loss"] < 0.01)
    test50 = first(df["test_acc"] >= 0.5)
    # Markers are only meaningful after memorisation: an untrained model has high loss on everything.
    after = df["epoch"] >= (memorised or 0)
    ex_min_epoch = int(df.loc[df[after]["excluded_loss"].idxmin(), "epoch"])
    circuit_relied = first(after & (df["epoch"] > ex_min_epoch) & (df["excluded_loss"] > 1.0))
    circuit_works = first(after & (df["restricted_loss"] < 1.0))
    summary = {
        "key_frequencies": key,
        "memorised_epoch (train loss < 0.01)": memorised,
        "circuit_formation_starts_epoch (excluded loss minimum)": ex_min_epoch,
        "circuit_relied_on_epoch (excluded loss > 1 on train)": circuit_relied,
        "circuit_alone_works_epoch (restricted loss < 1)": circuit_works,
        "test_acc_50_epoch": test50,
        "test_acc_99_epoch": first(df["test_acc"] >= 0.99),
        "restricted_loss_min_epoch": int(df.loc[df["restricted_loss"].idxmin(), "epoch"]),
        "gini_at_memorised": float(df.loc[df["epoch"] == memorised, "gini_embedding"].iloc[0]) if memorised is not None else None,
        "gini_at_test_50": float(df.loc[df["epoch"] == test50, "gini_embedding"].iloc[0]) if test50 is not None else None,
        "gini_final": float(df["gini_embedding"].iloc[-1]),
        "weight_norm_peak": float(df["weight_norm"].max()), "weight_norm_peak_epoch": int(df.loc[df["weight_norm"].idxmax(), "epoch"]),
        "weight_norm_at_test_50": float(df.loc[df["epoch"] == test50, "weight_norm"].iloc[0]) if test50 is not None else None,
        "weight_norm_final": float(df["weight_norm"].iloc[-1]),
        "checkpoints": len(df),
    }
    if test50 is not None:
        if circuit_relied is not None:
            summary["lead_epochs: relied-on before test 50%"] = test50 - circuit_relied
        if circuit_works is not None:
            summary["lead_epochs: circuit-alone-works before test 50%"] = test50 - circuit_works
    (out / "progress.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
    ax = axes[0]
    for col, lab in (("train_loss", "train"), ("test_loss", "test"), ("restricted_loss", "restricted (key freqs only)"),
                     ("excluded_loss", "excluded (key freqs removed, train)")):
        ax.plot(df["epoch"], df[col], label=lab)
    ax.set(yscale="log", xlabel="epoch", ylabel="cross-entropy loss", title="Losses")
    axes[1].plot(df["epoch"], df["gini_embedding"], color="tab:purple")
    axes[1].set(xlabel="epoch", ylabel="Gini of embedding frequency norms", title="Fourier sparsity")
    axes[2].plot(df["epoch"], df["weight_norm"], color="tab:brown")
    axes[2].set(xlabel="epoch", ylabel="total weight norm", title="Weight norm")
    marks = [(memorised, "memorised"), (ex_min_epoch, "circuit starts forming"), (circuit_relied, "circuit relied on"),
             (circuit_works, "circuit alone works"), (test50, "test 50%")]
    for a in axes:
        for e, lab in marks:
            if e is not None:
                a.axvline(e, color="grey", ls="--", lw=0.8)
        a.grid(alpha=0.3, lw=0.4)
    for e, lab in marks:
        if e is not None:
            axes[0].text(e, axes[0].get_ylim()[1], f" {lab}", rotation=90, va="top", fontsize=8, color="grey")
    axes[0].legend(fontsize=8)
    fig.suptitle(f"{run.name}: progress measures across {len(df)} checkpoints (key freqs {key})")
    fig.tight_layout(); fig.savefig(out / "progress_measures.png", dpi=150)


if __name__ == "__main__":
    main()
