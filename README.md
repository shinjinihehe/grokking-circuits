# grokking-circuits

Reverse-engineering the algorithm a small transformer learns when it "groks" modular arithmetic.

1. **Replication** of Nanda et al., *Progress measures for grokking via mechanistic interpretability* (ICLR 2023): find the Fourier-frequency circuit in a 1-layer transformer trained on (a + b) mod 113, with causal evidence (ablations, logit reconstruction, activation patching) and progress measures over training.
2. **Extension A:** a pre-registered robustness study across primes, weight decay, training fraction and seeds.
3. **Extension B:** modular multiplication, where group theory predicts Fourier structure over discrete-log indices instead.

All training and analysis code is written from scratch; the paper's notebook is used only to cross-check numbers.

## Status

| Phase | What | State |
|---|---|---|
| 0 | Setup, data, hand-written hooked 1-layer transformer | done |
| 1 | Train and see grokking (p = 113) | done: memorised by epoch 200, test accuracy 99% at epoch 6,900 |
| 2 | Fourier structure | done: 4 key frequencies (19, 24, 41, 54) hold 88% of the embedding and 99.5% of the readout |
| 3 | Causal evidence | done: removing the key frequencies drops test accuracy to 1.3%; a 4-term cosine fit explains 97.6% of logit variance |
| 4 | Progress measures | done: the circuit works alone at epoch 4,100, 2,000 epochs before test accuracy reaches 50% |
| 5 | Pre-registered robustness grid (90 runs), see [PREREG.md](PREREG.md) | in progress |
| 6 | Modular multiplication (Fourier over discrete logs) | planned |
| 7 | Write-up | planned |

## Setup

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

## Train

```bash
python -m grok.train --config configs/replicate.toml               # full replication run
python -m grok.train --config configs/replicate.toml --epochs 200  # quick smoke test / timing
```

Outputs go to `results/<name>/`: `config.json`, `metrics.jsonl` (loss and accuracy every 100 epochs) and a checkpoint every 100 epochs.

## Analyse a run

```bash
python -m grok.curves results/replicate-add-p113   # training curves, grokking epochs
python -m grok.phase2 results/replicate-add-p113   # Fourier structure
python -m grok.phase3 results/replicate-add-p113   # ablations, logit fit, activation patching
python -m grok.phase4 results/replicate-add-p113   # progress measures over checkpoints
```

## Layout

- `src/grok/data.py`: datasets, every (a, b) pair as tokens `[a, b, =]`
- `src/grok/model.py`: the paper's 1-layer transformer, written by hand (no LayerNorm, no biases), with named activations for caching and hooks
- `src/grok/train.py`: full-batch AdamW, checkpoints, early stop
- `src/grok/fourier.py`: Fourier basis on Z_p, per-frequency norms, neuron frequency purity
- `src/grok/curves.py`, `phase2.py`, `phase3.py`, `phase4.py`: one script per phase; each reads a run directory and writes JSON plus figures
- `src/grok/grid.py`, `phase5_analysis.py`: the pre-registered grid runner (parallel, resumable) and its analysis
- `configs/`: one TOML per experiment
- `notebooks/`: analysis (later phases)
