"""Phase 5 analysis, exactly as pre-registered in PREREG.md.

Usage: python -m grok.phase5_analysis            (reads results/grid/*/done.json)
Writes results/phase5/analysis.json, runs.csv and figures. Works on a partial grid too
(useful for checking progress), but only the full grid's numbers go in the write-up.
"""
from __future__ import annotations

import itertools
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

GRID = Path("results/grid")
OUT = Path("results/phase5")
N_SIM = 10_000
N_BOOT = 10_000
MAX_EPOCHS = 40_000
rng = np.random.default_rng(0)


def load() -> pd.DataFrame:
    rows = [json.loads(f.read_text()) | {"name": f.parent.name} for f in sorted(GRID.glob("*/done.json"))]
    df = pd.DataFrame(rows)
    df["n_key"] = df["key_frequencies"].apply(len)
    return df


def boot_ci(values, stat=np.mean) -> list[float]:
    v = np.asarray(values, dtype=float)
    if len(v) == 0:
        return [float("nan")] * 3
    sims = [stat(rng.choice(v, len(v))) for _ in range(N_BOOT)]
    return [float(stat(v)), float(np.percentile(sims, 2.5)), float(np.percentile(sims, 97.5))]


def chi2_uniform(counts: np.ndarray) -> float:
    e = counts.sum() / len(counts)
    return float(((counts - e) ** 2 / e).sum())


def mean_jaccard(sets: list[set]) -> float:
    pairs = list(itertools.combinations(sets, 2))
    return float(np.mean([len(a & b) / len(a | b) for a, b in pairs if a | b])) if pairs else float("nan")


def simulate_sets(sizes: list[int], n_freq: int) -> list[set]:
    return [set(rng.choice(np.arange(1, n_freq + 1), s, replace=False).tolist()) for s in sizes]


def q1(df: pd.DataFrame) -> dict:
    res = {}
    for p, g in df[df.grokked].groupby("p"):
        n_freq = (p - 1) // 2
        sets = [set(k) for k in g["key_frequencies"]]
        sizes = [len(s) for s in sets]
        counts = np.bincount([k for s in sets for k in s], minlength=n_freq + 1)[1:]
        obs = chi2_uniform(counts)
        cells = [[set(k) for k in c["key_frequencies"]] for _, c in g.groupby(["weight_decay", "train_frac"])]
        obs_j = float(np.nanmean([mean_jaccard(c) for c in cells]))
        null_chi, null_j = [], []
        for _ in range(N_SIM):
            sim = simulate_sets(sizes, n_freq)
            null_chi.append(chi2_uniform(np.bincount([k for s in sim for k in s], minlength=n_freq + 1)[1:]))
            it = iter(sim)
            null_j.append(np.nanmean([mean_jaccard([next(it) for _ in c]) for c in cells]))
        null_chi, null_j = np.array(null_chi), np.array(null_j)
        res[str(p)] = {
            "grokked_runs": len(g), "chi2": obs, "chi2_p_value": float((1 + (null_chi >= obs).sum()) / (1 + N_SIM)),
            "mean_within_cell_jaccard": obs_j, "null_jaccard_mean": float(null_j.mean()),
            "jaccard_p_value": float((1 + (null_j >= obs_j).sum()) / (1 + N_SIM)),
            "most_common": [[int(k) + 1, int(counts[k])] for k in np.argsort(-counts)[:5]],
        }
    return res


def q2(df: pd.DataFrame) -> dict:
    g = df[df.grokked]
    rp = spearmanr(g["p"], g["n_key"]); rw = spearmanr(g["weight_decay"], g["n_key"])
    return {
        "spearman_nkey_vs_p": {"rho": float(rp.statistic), "p_value": float(rp.pvalue)},
        "spearman_nkey_vs_wd": {"rho": float(rw.statistic), "p_value": float(rw.pvalue)},
        "mean_nkey_by_p": {str(k): boot_ci(v["n_key"]) for k, v in g.groupby("p")},
        "mean_nkey_by_wd": {str(k): boot_ci(v["n_key"]) for k, v in g.groupby("weight_decay")},
    }


def slope(x, y) -> float:
    return float(np.polyfit(x, y, 1)[0])


def q3(df: pd.DataFrame) -> dict:
    g = df[df.grokked & df.delay.notna()]
    rw = spearmanr(g["weight_decay"], g["delay"]); rf = spearmanr(g["train_frac"], g["delay"])
    slopes = {}
    for f, s in g.groupby("train_frac"):
        lx, ly = np.log(s["weight_decay"].to_numpy()), np.log(s["delay"].to_numpy())
        boots = [slope(lx[i], ly[i]) for i in (rng.integers(0, len(s), len(s)) for _ in range(N_BOOT)) if len(set(lx[i])) > 1]
        slopes[str(f)] = [slope(lx, ly), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]
    cells = {f"wd={wd}, frac={f}": boot_ci(s["delay"]) for (wd, f), s in g.groupby(["weight_decay", "train_frac"])}
    return {"spearman_delay_vs_wd": {"rho": float(rw.statistic), "p_value": float(rw.pvalue)},
            "spearman_delay_vs_frac": {"rho": float(rf.statistic), "p_value": float(rf.pvalue)},
            "loglog_slope_delay_vs_wd_by_frac": slopes, "mean_delay_by_cell": cells}


def figures(df: pd.DataFrame) -> None:
    g = df[df.grokked & df.delay.notna()]
    fig, ax = plt.subplots(figsize=(6, 4.2))
    for (f, p), s in g.groupby(["train_frac", "p"]):
        ax.scatter(s["weight_decay"] * (1 + 0.04 * (p - 97) / 27), s["delay"], s=22,
                   marker="o" if f == 0.3 else "^", label=f"frac={f}, p={p}", alpha=0.8)
    ax.set(xscale="log", yscale="log", xlabel="weight decay", ylabel="grokking delay (epochs)", title="Q3: grokking delay")
    ax.legend(fontsize=7, ncol=2); fig.tight_layout(); fig.savefig(OUT / "q3_delay.png", dpi=150)

    primes = sorted(df.p.unique())
    fig, axes = plt.subplots(1, len(primes), figsize=(5 * len(primes), 3.4), squeeze=False)
    for ax, p in zip(axes[0], primes):
        s = df[df.grokked & (df.p == p)]
        ks = [k for ks in s["key_frequencies"] for k in ks]
        ax.hist(ks, bins=np.arange(0.5, (p - 1) // 2 + 1.5), color="tab:red")
        ax.set(xlabel="frequency k", ylabel="runs using k", title=f"Q1: key frequencies, p={p} ({len(s)} runs)")
    fig.tight_layout(); fig.savefig(OUT / "q1_frequencies.png", dpi=150)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df = load()
    df.to_csv(OUT / "runs.csv", index=False)
    res = {
        "runs_finished": len(df), "runs_grokked": int(df.grokked.sum()),
        "did_not_grok": df.loc[~df.grokked, "name"].tolist(),
        "grokked_by_wd": {str(k): f"{int(v.grokked.sum())}/{len(v)}" for k, v in df.groupby("weight_decay")},
        "Q1_frequencies_vs_seeds": q1(df), "Q2_number_of_key_frequencies": q2(df), "Q3_grokking_delay": q3(df),
    }
    (OUT / "analysis.json").write_text(json.dumps(res, indent=2))
    figures(df)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
