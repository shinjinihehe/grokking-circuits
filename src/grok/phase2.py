"""Phase 2: find the Fourier structure in a trained run.

Usage: python -m grok.phase2 results/replicate-add-p113
Writes into <run>/phase2/: fourier.json and figures.

Three views of the same algorithm (Nanda et al. 2023, section 4):
  1. Embedding: W_E's rows (one per number a) are sparse in the Fourier basis over a.
  2. Neurons: each MLP neuron at the "=" position, as a function of (a, b), is mostly built from
     one frequency.
  3. Readout: the neuron-to-logit map W_out @ W_U, as a function of the answer c, uses the same
     frequencies.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from grok.fourier import fourier_basis, neuron_frequency_fractions, norm_per_frequency
from grok.run_io import load_run

KEY_SHARE = 0.05       # a frequency is "key" if it holds at least 5% of the embedding's norm (uniform would be ~1.8%)
CLEAN_NEURON = 0.85    # a neuron is "single-frequency" if one frequency explains at least 85% of its variance


def share(v: torch.Tensor) -> torch.Tensor:
    return v / v.sum()


def main() -> None:
    run = Path(sys.argv[1])
    out = run / "phase2"
    out.mkdir(exist_ok=True)
    cfg, data, model, x, y = load_run(run)
    p = data.p
    F, _ = fourier_basis(p)
    n_freq = (p - 1) // 2
    ks = torch.arange(n_freq + 1)

    # 1. embedding: rows 0..p-1 are the numbers ("=" is row p, left out)
    W_E = model.W_E.detach()[:p].double()
    emb = share(norm_per_frequency(F @ W_E))
    key = [int(k) for k in torch.argsort(emb, descending=True) if emb[k] >= KEY_SHARE and k > 0]
    key.sort()

    # 2. neurons at "=" over the whole (a, b) table
    with torch.no_grad():
        logits, cache = model(x, cache=True)
    acc_all = float((logits[:, -1].argmax(-1) == y).float().mean())
    grid = cache["mlp.post"][:, -1, :].reshape(p, p, -1)
    frac = neuron_frequency_fractions(grid, F)
    best = frac.argmax(1)
    best_frac = frac.max(1).values
    alive = grid.reshape(p * p, -1).abs().sum(0) > 1e-6
    clean = alive & (best_frac >= CLEAN_NEURON)
    clusters = Counter(int(k) for k in best[clean])

    # 3. readout: W_L = W_out @ W_U, (d_mlp, p); transform over the answer c
    W_L = (model.W_out @ model.W_U).detach().double()
    readout = share(norm_per_frequency(F @ W_L.T))

    summary = {
        "run": run.name, "p": p, "accuracy_on_full_table": acc_all,
        "key_frequencies": key,
        "embedding_norm_share_in_key": float(emb[key].sum()),
        "embedding_share_by_key": {k: round(float(emb[k]), 4) for k in key},
        "readout_norm_share_in_key": float(readout[key].sum()),
        "readout_top_frequencies": [int(k) for k in torch.argsort(readout, descending=True)[: len(key) + 2]],
        "neurons_total": int(grid.shape[-1]), "neurons_alive": int(alive.sum()),
        "neurons_single_frequency": int(clean.sum()),
        "neurons_single_frequency_share_of_alive": float(clean.sum() / alive.sum()),
        "neuron_clusters": dict(sorted(clusters.items())),
        "single_frequency_neurons_in_key_clusters": int(sum(v for k, v in clusters.items() if k in key)),
        "thresholds": {"key_share": KEY_SHARE, "clean_neuron": CLEAN_NEURON},
    }
    (out / "fourier.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))

    # figures
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
    for ax, vals, title in ((axes[0], emb, "Embedding W_E: norm share per frequency"),
                            (axes[2], readout, "Readout W_out·W_U: norm share per frequency")):
        colours = ["tab:red" if int(k) in key else "tab:grey" for k in ks]
        ax.bar(ks, vals, color=colours)
        ax.set(xlabel="frequency k", ylabel="share of squared norm", title=title)
    counts = [clusters.get(int(k), 0) for k in ks]
    axes[1].bar(ks, counts, color=["tab:red" if int(k) in key else "tab:grey" for k in ks])
    axes[1].set(xlabel="dominant frequency k", ylabel="neurons",
                title=f"MLP neurons: {int(clean.sum())}/{int(alive.sum())} explained ≥{CLEAN_NEURON:.0%} by one k")
    fig.suptitle(f"{run.name}: key frequencies {key} (red)")
    fig.tight_layout(); fig.savefig(out / "fourier_overview.png", dpi=150)

    # one example neuron per key frequency, as a picture over (a, b)
    fig, axes = plt.subplots(1, len(key), figsize=(3.2 * len(key), 3.2), squeeze=False)
    for ax, k in zip(axes[0], key):
        idx = [i for i in range(grid.shape[-1]) if clean[i] and best[i] == k]
        if not idx:
            ax.axis("off"); continue
        n = max(idx, key=lambda i: float(best_frac[i]))
        ax.imshow(grid[:, :, n].numpy(), cmap="magma", origin="lower")
        ax.set(title=f"neuron {n}: k={k} ({float(best_frac[n]):.0%})", xlabel="b", ylabel="a")
    fig.tight_layout(); fig.savefig(out / "example_neurons.png", dpi=150)

    # neuron frequency purity
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.hist(best_frac[alive].numpy(), bins=40, color="tab:blue")
    ax.axvline(CLEAN_NEURON, color="k", ls="--", lw=1)
    ax.set(xlabel="variance explained by the neuron's best frequency", ylabel="neurons", title="Neuron frequency purity")
    fig.tight_layout(); fig.savefig(out / "neuron_purity.png", dpi=150)


if __name__ == "__main__":
    main()
