# Cross-validated error and direction analysis

This directory contains the participant-specific results consumed by the replay and research notebook. Models use non-overlapping 0.4-second windows, discard cursor-edge windows, leave out complete tracking epochs, and fit scaling and ridge tuning only on training data. Every configured band is analyzed by the same pipeline.

## Estimands

- `error_delta_r2`: held-out change when all electrodes from one band are added to cursor velocity/direction, target phase, and time controls.
- `velocity_delta_r2`: held-out change when the band is added to distance, radial/tangential error, target phase, and time controls.
- `direction_delta_r2`: held-out change when the band is added to expected circular direction, speed, error geometry, and time controls. Direction is represented by its cosine/sine unit vector.
- `map_overlap_*`: association across aligned electrode-level error and direction ΔR² maps. Electrode-label permutation p-values are exploratory; they do not model spatial autocorrelation or correct across bands/subjects.
- Positive values mean added held-out information; negative values mean the larger model generalized worse. These are associations, not causal or population-level claims.

A negative R² means a model predicted a held-out epoch worse than that epoch's mean. ΔR² is the difference between two held-out scores; it is not a correlation and does not by itself establish statistical significance.

## Result audit

Across 48 participant × band comparisons, 18 had positive error ΔR² and 0 had positive velocity ΔR²; 2 had positive direction ΔR². These counts are descriptive because the bands overlap and the comparisons are not independent.

The broad 30–70 Hz feature spans 60-Hz mains frequency. Large effects in that band require a line-noise-sensitive reanalysis before being described as neural low gamma.

## Positive population direction comparisons

| Participant | Band | Baseline R² | Full R² | ΔR² | Positive epochs |
|---|---|---:|---:|---:|---:|
| RH | High gamma · 70–100 Hz | -0.013 | -0.003 | +0.010 | 1/2 |
| RH | Paper band · 100–140 Hz | -0.013 | -0.011 | +0.002 | 1/2 |

Both a positive ΔR² and a positive full R² are needed before calling a model usefully predictive. Fold agreement and replication across people remain separate requirements.

## Smallest within-band residual-error lag p-values

| Participant | Band | Peak electrode | Lag (s) | r | p |
|---|---|---:|---:|---:|---:|
| FP | Paper band · 8–12 Hz | E30 | +0.4 | +0.217 | 0.010 |
| FP | Alpha · 8–13 Hz | E17 | -0.8 | +0.213 | 0.015 |
| RH | High gamma · 70–100 Hz | E52 | -0.8 | +0.426 | 0.020 |
| RH | Delta · 1–4 Hz | E15 | +0.8 | +0.467 | 0.030 |
| RR | Beta · 13–30 Hz | E27 | +0.0 | +0.259 | 0.035 |
| RR | Theta · 4–8 Hz | E38 | +0.4 | -0.261 | 0.050 |
| GF | High gamma · 70–100 Hz | E21 | -0.4 | +0.258 | 0.060 |
| FP | Paper band · 42–70 Hz | E59 | +0.8 | +0.225 | 0.065 |

A positive lag means band power comes first and residual error later. Zero-phase envelope filtering prevents precise latency claims, and p-values above are corrected over lags/electrodes within a band—not over all participants and bands.

## Smallest error–direction electrode-map permutation p-values

| Participant | Band | Spearman ρ | Label-permutation p |
|---|---|---:|---:|
| RR | Theta · 4–8 Hz | +0.474 | 0.002 |
| FP | Paper band · 42–70 Hz | -0.405 | 0.003 |
| RR | Delta · 1–4 Hz | +0.421 | 0.004 |
| FP | Beta · 13–30 Hz | -0.331 | 0.010 |
| FP | Low gamma · 30–70 Hz | -0.375 | 0.011 |
| RH | High gamma · 70–100 Hz | +0.330 | 0.011 |
| GF | Alpha · 8–13 Hz | +0.329 | 0.012 |
| GF | Beta · 13–30 Hz | -0.312 | 0.017 |

These label-permutation values do not account for spatial autocorrelation and are not corrected across participants and bands.

## Files

- `encoding_summary.json`: model details, fold scores, lag matrices, and electrode maps used by the app.
- `encoding_summary.csv`: one row per participant and band.
- `encoding_electrodes.csv`: one row per participant, band, and electrode for explicit localization auditing.

The executable research record is [`notebooks/03_error_direction_hypothesis.ipynb`](../../notebooks/03_error_direction_hypothesis.ipynb).
