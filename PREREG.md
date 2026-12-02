# Pre-registration: Extension A, robustness of the grokking circuit

Written on 2 Dec 2026, **before any grid run**. Results of the single replication run
(p = 113, weight decay 1.0, train fraction 0.3, one seed) were known at this point; nothing else was.

## Grid (90 runs)

| Factor | Levels |
|---|---|
| prime p | 59, 97, 113 |
| weight decay | 0.3, 1.0, 3.0 |
| train fraction | 0.3, 0.5 |
| seed | 0–4 (sets both the data split and the weight init) |

Everything else is the replication config (1 layer, d_model 128, 4 heads, d_mlp 512, ReLU, no LayerNorm,
no biases, full-batch AdamW, lr 1e-3, betas (0.9, 0.98)).
Each run trains for at most **40,000 epochs** and stops early once test accuracy has stayed at or above
99.9% for 10 consecutive logs (1,000 epochs). Runs on CPU, one thread each.

## Measurements (per run)

- **Memorisation epoch:** first logged epoch with train accuracy ≥ 99%.
- **Grokking epoch:** first logged epoch with test accuracy ≥ 99%. A run that never reaches it is
  **censored at 40,000** and reported as "did not grok", never dropped.
- **Grokking delay:** grokking epoch − memorisation epoch.
- **Key frequencies:** on the final checkpoint, frequencies k ≥ 1 holding at least 5% of the
  embedding's squared norm in the Fourier basis over Z_p (same rule as the replication, Phase 2).

## Questions and planned analyses

**Q1. Are the key frequencies the same across seeds, or does each seed pick its own?**
- For each prime, pool every grokked run's key-frequency set. Test against "each run picks its
  key frequencies uniformly at random" with a Monte Carlo test: simulate 10,000 grids that keep each
  run's number of key frequencies but draw them uniformly without replacement from 1..(p−1)/2; the
  statistic is the chi-square distance of the pooled frequency counts from uniform. Report the p-value.
- Mean pairwise Jaccard overlap between seeds within each (p, wd, fraction) cell, against the same
  Monte Carlo null.
- Prediction (written now): frequencies differ across seeds; no strong preference.

**Q2. Does the number of key frequencies depend on p or on weight decay?**
- Spearman correlation of the number of key frequencies with p, and with weight decay, over grokked runs.
- Mean number of key frequencies per level with bootstrap 95% CIs (10,000 resamples of runs).
- Prediction: weakly more key frequencies at larger p; weight decay effect unknown.

**Q3. How does the grokking delay scale with weight decay and train fraction?**
- Spearman correlation of delay with weight decay, and with train fraction.
- Slope of log(delay) against log(weight decay), with a bootstrap 95% CI, per train fraction
  (pooled over primes).
- Mean delay per (wd, fraction) cell with bootstrap 95% CIs.
- Prediction: delay falls as weight decay rises (roughly inverse) and falls with more training data.

## Rules

- No changes to the grid, thresholds or analyses after runs start. Any later exploratory analysis is
  labelled exploratory in the write-up.
- All numbers in the write-up come from `python -m grok.phase5_analysis`, which reads saved results only.
- Runs that fail to grok, or grok into an algorithm other than the Fourier one, are reported.

## Log of changes after registration

- **2 Dec 2026, bug fix (no design change).** The trainer did not save a checkpoint at the epoch where
  a run stopped early unless it fell on the regular checkpoint interval (every 5,000 epochs in the grid),
  so the key-frequency step read the untrained epoch-0 weights. Found after 2 of 90 runs had finished; both
  were deleted along with all partial runs, and the grid will be re-run from scratch with the fix.
  Grid, stop rule, measurements, thresholds and analyses are unchanged. The only results seen from the
  2 discarded runs were their grokking epochs (p = 113, weight decay 0.3, train fraction 0.5: epochs
  1,100 and 1,200).
