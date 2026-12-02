"""Training curves and grokking milestones from a run's metrics.jsonl.

Usage: python -m grok.curves results/replicate-add-p113
Writes training_curves.png and summary.json into the run directory and prints the summary.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def first_epoch(df: pd.DataFrame, col: str, threshold: float) -> int | None:
    hit = df[df[col] >= threshold]
    return int(hit["epoch"].iloc[0]) if len(hit) else None


def summarise(df: pd.DataFrame) -> dict:
    s = {
        "epochs_logged": int(df["epoch"].max()),
        "train_acc_99_epoch": first_epoch(df, "train_acc", 0.99),
        "test_acc_50_epoch": first_epoch(df, "test_acc", 0.50),
        "test_acc_99_epoch": first_epoch(df, "test_acc", 0.99),
        "final_train_loss": float(df["train_loss"].iloc[-1]),
        "final_test_loss": float(df["test_loss"].iloc[-1]),
        "final_test_acc": float(df["test_acc"].iloc[-1]),
        "peak_test_loss": float(df["test_loss"].max()),
        "peak_test_loss_epoch": int(df.loc[df["test_loss"].idxmax(), "epoch"]),
        "wall_seconds": float(df["seconds"].iloc[-1]),
    }
    if s["train_acc_99_epoch"] is not None and s["test_acc_99_epoch"] is not None:
        s["grokking_delay_epochs"] = s["test_acc_99_epoch"] - s["train_acc_99_epoch"]
    return s


def plot(df: pd.DataFrame, s: dict, out: Path, title: str) -> None:
    d = df[df["epoch"] > 0]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    ax1.plot(d["epoch"], d["train_loss"], label="train")
    ax1.plot(d["epoch"], d["test_loss"], label="test")
    ax1.set(xscale="log", yscale="log", xlabel="epoch", ylabel="cross-entropy loss", title="Loss")
    ax2.plot(d["epoch"], d["train_acc"], label="train")
    ax2.plot(d["epoch"], d["test_acc"], label="test")
    ax2.set(xscale="log", xlabel="epoch", ylabel="accuracy", title="Accuracy", ylim=(-0.02, 1.02))
    for ax in (ax1, ax2):
        for key, style in (("train_acc_99_epoch", ":"), ("test_acc_99_epoch", "--")):
            if s.get(key):
                ax.axvline(s[key], color="grey", ls=style, lw=1)
        ax.legend(); ax.grid(alpha=0.3, which="both", lw=0.4)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out, dpi=150)


def main() -> None:
    run = Path(sys.argv[1])
    df = pd.read_json(run / "metrics.jsonl", lines=True)
    s = summarise(df)
    (run / "summary.json").write_text(json.dumps(s, indent=2))
    plot(df, s, run / "training_curves.png", f"{run.name}: dotted = train 99%, dashed = test 99%")
    print(json.dumps(s, indent=2))


if __name__ == "__main__":
    main()
