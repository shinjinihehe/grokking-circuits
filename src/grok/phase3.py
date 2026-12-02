"""Phase 3: causal evidence that the key frequencies *are* the algorithm.

Usage: python -m grok.phase3 results/replicate-add-p113
Needs phase2/fourier.json. Writes <run>/phase3/causal.json and figures.

  A. Embedding ablations: rewrite W_E with some Fourier frequencies removed, measure test loss.
     Removing the key frequencies should break the model; keeping only them should not.
     Control: removing the same number of random non-key frequencies.
  B. Neuron ablations: mean-ablate each frequency's neuron cluster at "=".
  C. Logit reconstruction: fit logit(a, b, c) ~ sum_k alpha_k cos(w_k (a + b - c)) over the key
     frequencies only; report variance explained and the loss of the fitted logits.
  D. Activation patching: run a corrupted input (a', b) and patch in the clean (a, b) neuron
     activations for one cluster at a time; report the share of the clean-vs-corrupt logit
     difference recovered.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F_

from grok.fourier import fourier_basis, freq_of_row, neuron_frequency_fractions
from grok.run_io import load_run

SEED = 0
N_PATCH_PAIRS = 2000
N_RANDOM_CONTROLS = 20


def ce(logits: torch.Tensor, y: torch.Tensor) -> float:
    return float(F_.cross_entropy(logits.double(), y))


def acc(logits: torch.Tensor, y: torch.Tensor) -> float:
    return float((logits.argmax(-1) == y).float().mean())


def last(model, x, **kw) -> torch.Tensor:
    with torch.no_grad():
        return model(x, **kw)[:, -1]


def embedding_with(model, F: torch.Tensor, keep_rows: torch.Tensor) -> torch.Tensor:
    """W_E with the number rows rebuilt from only the Fourier rows where keep_rows is True."""
    p = F.shape[0]
    W = model.W_E.detach().clone()
    coeff = F @ W[:p].double()
    W[:p] = (F.T @ (coeff * keep_rows[:, None])).to(W.dtype)
    return W


def eval_with_embedding(model, W_new, x, y) -> dict:
    old = model.W_E.data.clone()
    model.W_E.data = W_new
    lg = last(model, x)
    model.W_E.data = old
    return {"loss": ce(lg, y), "acc": acc(lg, y)}


def main() -> None:
    run = Path(sys.argv[1])
    out = run / "phase3"
    out.mkdir(exist_ok=True)
    cfg, data, model, x, y = load_run(run)
    p2 = json.loads((run / "phase2" / "fourier.json").read_text())
    key = p2["key_frequencies"]
    p = data.p
    F, _ = fourier_basis(p)
    n_freq = (p - 1) // 2
    row_freq = torch.tensor([freq_of_row(i) for i in range(p)])
    is_key = torch.isin(row_freq, torch.tensor(key))
    tx, ty = data.test_x, data.test_y
    g = torch.Generator().manual_seed(SEED)

    base_lg = last(model, tx)
    base = {"loss": ce(base_lg, ty), "acc": acc(base_lg, ty)}

    # A. embedding ablations (always keep the constant row)
    const = row_freq == 0
    keep_only_key = eval_with_embedding(model, embedding_with(model, F, is_key | const), tx, ty)
    remove_key = eval_with_embedding(model, embedding_with(model, F, ~is_key), tx, ty)
    non_key = [k for k in range(1, n_freq + 1) if k not in key]
    controls = []
    for _ in range(N_RANDOM_CONTROLS):
        pick = torch.tensor(non_key)[torch.randperm(len(non_key), generator=g)[: len(key)]]
        controls.append(eval_with_embedding(model, embedding_with(model, F, ~torch.isin(row_freq, pick)), tx, ty))
    ctrl_loss = torch.tensor([c["loss"] for c in controls])

    # neuron clusters from the full table
    with torch.no_grad():
        logits_all, cache = model(x, cache=True)
    post = cache["mlp.post"][:, -1, :]
    grid = post.reshape(p, p, -1)
    frac = neuron_frequency_fractions(grid, F)
    best, best_frac = frac.argmax(1), frac.max(1).values
    clean_thr = p2["thresholds"]["clean_neuron"]
    clusters = {k: torch.where((best == k) & (best_frac >= clean_thr))[0] for k in key}
    impure = torch.where(best_frac < clean_thr)[0]
    mean_post = post.mean(0)

    # B. neuron ablations: replace a group's activation at "=" by its mean over all inputs
    def ablate(idx):
        def fn(act):
            act = act.clone(); act[:, -1, idx] = mean_post[idx]; return act
        lg = last(model, tx, hooks={"mlp.post": fn})
        return {"neurons": int(len(idx)), "loss": ce(lg, ty), "acc": acc(lg, ty)}
    neuron_ablations = {f"k={k}": ablate(idx) for k, idx in clusters.items()}
    neuron_ablations["all key clusters"] = ablate(torch.cat(list(clusters.values())))
    neuron_ablations["impure neurons"] = ablate(impure)

    # C. logit reconstruction over the full table, logits centred per input (softmax ignores shifts)
    a, b = x[:, 0].double(), x[:, 1].double()
    c = torch.arange(p, dtype=torch.float64)
    L = logits_all[:, -1].double()
    Lc = L - L.mean(1, keepdim=True)
    feats = torch.stack([torch.cos(2 * math.pi * k / p * (a[:, None] + b[:, None] - c[None, :])) for k in key], -1)
    feats_c = feats - feats.mean(1, keepdim=True)
    A_ = feats_c.reshape(-1, len(key))
    alpha = torch.linalg.lstsq(A_, Lc.reshape(-1, 1)).solution.squeeze(1)
    fit = (A_ @ alpha).reshape(Lc.shape)
    r2 = float(1 - (Lc - fit).pow(2).sum() / Lc.pow(2).sum())
    recon = {"alpha": {k: round(float(v), 3) for k, v in zip(key, alpha)}, "variance_explained": r2,
             "fitted_logits_loss_full_table": ce(fit, y), "fitted_logits_acc_full_table": acc(fit, y),
             "model_loss_full_table": ce(L, y)}

    # D. activation patching on random (clean, corrupt) pairs that share b but differ in a
    idx = torch.randperm(len(x), generator=g)[:N_PATCH_PAIRS]
    clean = x[idx]
    shift = torch.randint(1, p, (N_PATCH_PAIRS,), generator=g)
    corrupt = clean.clone(); corrupt[:, 0] = (clean[:, 0] + shift) % p
    yc, yx = y[idx], (corrupt[:, 0] + corrupt[:, 1]) % p
    with torch.no_grad():
        lg_clean, cache_clean = model(clean, cache=True)
    clean_post = cache_clean["mlp.post"]
    def diff(lg): return lg[:, -1].gather(1, yc[:, None]).squeeze(1) - lg[:, -1].gather(1, yx[:, None]).squeeze(1)
    d_clean = diff(lg_clean)
    d_corrupt = diff(model(corrupt).detach())
    def patch(group):
        def fn(act):
            act = act.clone(); act[:, -1, group] = clean_post[:, -1, group]; return act
        d = diff(model(corrupt, hooks={"mlp.post": fn}).detach())
        return float(((d - d_corrupt) / (d_clean - d_corrupt)).mean())
    patching = {f"k={k}": patch(i) for k, i in clusters.items()}
    patching["all key clusters"] = patch(torch.cat(list(clusters.values())))
    patching["impure neurons"] = patch(impure)
    patching["all neurons"] = patch(torch.arange(post.shape[1]))

    summary = {
        "key_frequencies": key, "baseline_test": base,
        "embedding_ablation": {
            "keep_only_key": keep_only_key, "remove_key": remove_key,
            "remove_random_nonkey_mean_loss": float(ctrl_loss.mean()),
            "remove_random_nonkey_max_loss": float(ctrl_loss.max()),
            "remove_random_nonkey_mean_acc": float(torch.tensor([c["acc"] for c in controls]).mean()),
            "n_controls": N_RANDOM_CONTROLS,
        },
        "neuron_mean_ablation": neuron_ablations,
        "logit_reconstruction": recon,
        "activation_patching_recovered": patching, "n_patch_pairs": N_PATCH_PAIRS,
    }
    (out / "causal.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    names = ["baseline", "keep only key", "remove random\nnon-key (mean)", "remove key"]
    vals = [base["loss"], keep_only_key["loss"], float(ctrl_loss.mean()), remove_key["loss"]]
    axes[0].bar(names, vals, color=["tab:grey", "tab:green", "tab:blue", "tab:red"])
    axes[0].set(yscale="log", ylabel="test loss (log)", title="A. Embedding frequency ablations"); axes[0].tick_params(axis="x", rotation=30)
    nk = list(neuron_ablations)
    axes[1].bar(nk, [neuron_ablations[k]["acc"] for k in nk], color="tab:purple")
    axes[1].set(ylabel="test accuracy", ylim=(0, 1.02), title="B. Mean-ablating neuron groups")
    axes[1].tick_params(axis="x", rotation=30)
    pk = list(patching)
    axes[2].bar(pk, [patching[k] for k in pk], color="tab:orange")
    axes[2].set(ylabel="logit difference recovered", title="D. Patching clean neurons into corrupt runs")
    axes[2].axhline(1, color="k", lw=0.8, ls="--"); axes[2].tick_params(axis="x", rotation=30)
    fig.suptitle(f"{run.name}: causal tests (logit reconstruction R² = {r2:.3f})")
    fig.tight_layout(); fig.savefig(out / "causal_overview.png", dpi=150)


if __name__ == "__main__":
    main()
