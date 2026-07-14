# Joystick ECoG research findings

> **Current extension.** The executed
> [`03_error_direction_hypothesis.ipynb`](../notebooks/03_error_direction_hypothesis.ipynb)
> tests whether band power adds held-out information about distance and movement
> direction after controlling their shared task geometry. It also exports aligned
> electrode-level error and direction screens. The memo below records the earlier,
> complementary theta/beta correction-event analysis.

## Research question

How are local theta and beta power associated with tracking-error magnitude and the transition from error growth to error reduction, and do these associations change over time-on-task?

The primary artifact is the fully executed notebook [`02_online_correction_research.ipynb`](../notebooks/02_online_correction_research.ipynb). It contains the code, diagnostics, figures, numerical outputs, and interpretation behind this memo.

## Executive result

The broad hypotheses—larger error produces higher global theta and lower global beta, with both effects attenuating later—are not consistently supported across the four recordings.

The stronger discovery is behavioral: Euclidean cursor–target distance is not a pure “mistake” signal. It combines predictable pursuit lag, cutting inside the circular path, target-phase-dependent difficulty, and cursor edge saturation. Neural analyses based only on raw distance can therefore misattribute ordinary tracking geometry to error processing.

## Data audit that changed the analysis

- ECoG is sampled at 1,000 Hz, but behavioral coordinates are sample-and-held and update every 40 samples: behavior is natively 25 Hz.
- Target motion reveals complete ~60-second tracking epochs: FP 6, GF 4, RH 2, and RR 4. RH and RR also contain short aborted fragments, which were excluded.
- Exact cursor-edge/saturation values occupy 11.2% of complete-epoch samples for FP, 25.1% for GF, 28.2% for RH, and 14.4% for RR. Correction events require an edge-free ±1-second neighborhood.
- Channel QC is performed before common-average referencing. GF channel 57 is nearly flat and was excluded; it had appeared spuriously important in the preliminary notebook.

These checks supersede the preliminary notebook’s assumptions that coordinates could be resampled like continuous behavior and that only unlabeled recording quartiles were available.

## Behavioral findings

Errors are usually behind and inside the target path:

| Subject | Behind target | Inside circle | Median tangential error | Median radial error |
|---|---:|---:|---:|---:|
| FP | 70.9% | 78.6% | −0.224 R | −0.243 R |
| GF | 85.6% | 80.0% | −0.520 R | −0.286 R |
| RH | 70.3% | 85.1% | −0.368 R | −0.592 R |
| RR | 95.9% | 94.3% | −0.733 R | −0.599 R |

Here `R` is target radius, approximately 14,000 coordinate units. Negative tangential error means behind; negative radial error means inside.

First-to-last complete-epoch median error changed by:

- FP: −48.5%
- GF: +17.2%
- RH: +33.9%
- RR: −17.3%

This heterogeneity argues against describing time effects as universal learning. “Time-on-task” or “epoch number” is safer.

Descriptive lag alignment reveals another major component. RR remains about 0.92–0.96 seconds behind the predictable target, and lag alignment reduces its median distance by roughly 48–69% across epochs. FP’s fitted lag falls from 0.72–0.92 seconds in the first two epochs to near zero later, alongside improved raw tracking. Lag is therefore a behavioral variable of interest, not merely a nuisance to remove.

## Neural findings

### Error magnitude across epochs

Within each complete epoch, global band power was modeled descriptively against error while adjusting for cursor speed, circular phase, and within-epoch time. Neither theta nor beta produced a stable coefficient across subjects or epochs. Several coefficients changed sign.

This does not support a common “large error → high theta” relationship or a consistent late attenuation effect.

### Correction transitions

Primary events were high-error local peaks with at least 0.10 R prominence, positive preceding error slope, negative subsequent slope, and no edge/saturation within ±1 second. Counts were FP 26, GF 13, RH 9, and RR 18.

Mean epoch-level event effects were:

| Subject | Theta, −0.4–0 s vs baseline | Beta, −0.2–0.2 s vs baseline | Beta, 0.4–0.8 s minus during |
|---|---:|---:|---:|
| FP | −0.084 | −0.003 | +0.045 |
| GF | −0.014 | −0.004 | +0.025 |
| RH | −0.189 | +0.160 | +0.062 |
| RR | +0.257 | +0.012 | −0.057 |

Only RR shows the predicted positive pre-transition global theta change. A consistent global beta suppression or later rebound is absent.

Because zero-phase filtering smears timing, these windows should not be interpreted as millisecond-precise onset estimates.

### Same-error worsening versus recovering

For each prominent local episode, the notebook compares the rising and falling crossings of `peak − 0.10 R`. Error differs by only about 0.004–0.009 R between paired crossings.

Recovering-minus-worsening global theta is:

- FP: +0.104
- GF: −0.050
- RH: +0.378
- RR: +0.022

Beta differences are small and mixed: FP +0.010, GF +0.059, RH +0.086, and RR −0.039.

The RH theta contrast is an interesting lead, but the two crossings are 0.8–1.2 seconds apart and differ in target phase and cursor speed. It remains an association, not evidence that right-frontal theta causes correction.

### Blocked prediction

A ridge classifier predicts whether a currently worsening, above-median error will begin shrinking. Spectral theta/beta features use only the preceding one-second ECoG window. Testing leaves out entire tracking epochs.

| Subject | Behavior-only AUC | Behavior + theta/beta AUC | ΔAUC |
|---|---:|---:|---:|
| FP | 0.564 | 0.537 | −0.027 |
| GF | 0.844 | 0.807 | −0.037 |
| RH | 0.466 | 0.484 | +0.018 |
| RR | 0.769 | 0.739 | −0.030 |

Past global theta/beta does not add useful held-out information in this feature set. This is not evidence that no local neural signal exists; global medians can erase focal or opposing channel effects.

### Spatial reliability

Recovering-versus-worsening channel effects were recomputed independently in odd and even epochs. Split-half Spearman correlations ranged from −0.20 to +0.19 for theta and approximately 0.00 to +0.04 for beta. RH theta reliability was +0.08.

The channel maps are therefore discovery images, not stable localization results. Selecting the largest channel from all data would be circular.

## Interpretation relative to the literature

[Arrighi et al. (2016)](https://doi.org/10.1371/journal.pone.0150265) found frontal-midline theta after visual feedback in discrete prism-perturbed reaches, with a partly threshold-like error relation. The current lateral ECoG task is continuous, predictable, and lacks discrete feedback onset. Their finding motivates the question but does not guarantee the same signal here or predict late-task attenuation.

[Mutha et al. (2011)](https://pmc.ncbi.nlm.nih.gov/articles/PMC3235559/) showed that right-frontal lesions impair online correction to unexpected rotations. RH has lateral right-frontal clinical coverage, not medial frontal/ACC coverage, and cannot by itself localize a theta mechanism.

[Chung et al. (2016)](https://pmc.ncbi.nlm.nih.gov/articles/PMC5183516/) observed stronger beta desynchronization alongside lower error under experimentally increased visual gain. [Tan et al. (2014)](https://pubmed.ncbi.nlm.nih.gov/24741058/) related error to post-movement beta rebound. Those are distinct phenomena and do not imply a simple simultaneous “larger error → lower beta” prediction in continuous tracking.

[Wilken et al. (2023)](https://pmc.ncbi.nlm.nih.gov/articles/PMC10275727/) used “initial tracking” for the first 500 ms of each trial, not early blocks. It does not support expecting globally high beta or alpha in the first recording epoch.

The source [Schalk et al. (2007)](https://www.schalklab.org/sites/default/files/misc/Decoding%20two-dimensional%20movement%20trajectories%20using%20electrocorticographic%20signals%20in%20humans.pdf) analyzed kinematic decoding rather than error processing. The present error/correction questions are a novel reuse of the data.

## Best next research direction

Model expected behavior first, then analyze neural responses to what remains:

1. Predict cursor error from target phase, previous target revolutions, block number, cursor speed, and fitted pursuit lag using training revolutions only.
2. Define **unexpected residual error** on held-out revolutions.
3. Test theta/beta against residual-error magnitude and transitions, using block or revolution as the resampling unit.
4. Add channel information through PCA or regularization fitted entirely inside each training fold.
5. Compare common-average and local/bipolar references and add broadband artifact rejection.
6. Use within-epoch circular shifts as autocorrelation-preserving nulls.

That design asks a cleaner question: whether the brain tracks deviations from the subject’s predictable pursuit strategy, rather than distance that is expected from lag and circular geometry.
