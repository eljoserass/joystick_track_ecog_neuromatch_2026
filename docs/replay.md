# Joystick ECoG replay

This Python app replays the continuous joystick-tracking recordings alongside
the signals needed to reason about online correction: cursor and target
position, cursor–target error, velocity, heading, correction rate, electrode
time series, and band-power activity on a rotatable 3D brain.

It is an inspection tool, not a decoder and not a claim that an electrode
causes a behavior. The default view is the complete recording. “Tracking
epoch” shortcuts are long target-motion periods recovered from the data; they
are not recorded trial labels.

## Quick start

From this repository:

```bash
python -m venv .venv
.venv/bin/python -m pip install -e ".[test]"
.venv/bin/python -m joystick_replay --prepare-cache
.venv/bin/python -m joystick_replay
```

The final command starts a local Dash server and opens the viewer. If a browser
cannot be opened automatically, visit the local address printed in the
terminal. Useful alternatives are:

```bash
# Start with a particular participant and frequency band
.venv/bin/python -m joystick_replay --subject RH --band high_gamma

# Keep the browser closed (useful on a remote machine)
.venv/bin/python -m joystick_replay --no-browser

# The installed console command is equivalent
.venv/bin/joystick-replay --subject FP --segment full
```

The first preprocessing pass can take a few minutes because the recordings
are filtered channel by channel. Later launches reuse
`data/processed/replay_cache/`. Delete that generated cache if you need to
force a rebuild after changing the processing code.

## Expected data layout

The app reads the four original MATLAB files from:

```text
data/raw/joystick_track/
├── fp_joystick.mat
├── gf_joystick.mat
├── rh_joystick.mat
└── rr_joystick.mat
```

Each file contains one participant's continuous recording, not a collection of
pre-labelled trials. The required fields are `data`, `electrodes`,
`TargetPosX`, `TargetPosY`, `CursorPosX`, and `CursorPosY`.

## Reading the display

- **Replay:** green is the target, blue is the cursor, and the connecting
  line is the instantaneous cursor-to-target error. Position is shown in the
  task's original arbitrary screen coordinates.
- **Behavior:** error is Euclidean distance divided by the participant's
  target-circle radius. Radial error is positive when the cursor is outside
  the target circle. Tangential error is positive in the counter-clockwise
  direction. Correction rate is positive when cursor–target distance is
  shrinking. Speed is expressed in target radii per second.
- **Brain:** electrode colors are robust within-participant z-scores of smooth
  log band power. Click an electrode to select its trace. The surface is an
  `fsaverage5` template in MNI space, not the participant's anatomy; electrode
  coordinates were transformed from the supplied Talairach coordinates for
  display.
- **Neural traces:** behavior and power are aligned at 25 Hz. The neural
  acquisition was 1,000 Hz. Common-average-referenced data are resampled to
  500 Hz for spectral processing, which preserves the paper's bands through
  190 Hz; the compact voltage trace is retained at 250 Hz. Exact ADC rail
  samples and non-finite values are interpolated before filtering and reported
  in quality-control text.
- **Paused regions:** derived behavioral values are intentionally missing
  outside recovered target-motion periods. Cursor values at coordinate rails
  are marked as suspect rather than silently treated as normal tracking.

### What the distance variables mean

At each 25-Hz behavior frame, let `t = (xt, yt)` be the target, `c = (xc,
yc)` the cursor, `o` the fitted center of the target circle, and `R` its fitted
radius. The replay's blue-to-green line is the vector `t - c`, pointing from
the cursor toward the target. The displayed total error is

```text
distance = ||t - c|| / R
```

It is unitless: `0.25` means the cursor and target are separated by one quarter
of the target-path radius. This makes the scale easier to compare across
participants, but it is not a physical distance in centimeters.

Total distance discards direction, so the same value can mean different
things. The app also resolves the cursor-minus-target vector along the target's
local radial and counter-clockwise tangential axes:

```text
radial error     = ((c - t) · radial_axis) / R
tangential error = ((c - t) · ccw_tangent_axis) / R
correction rate  = -d(distance) / dt
```

A positive radial error means the cursor is outside the target circle; a
negative value means it is cutting inside. A positive tangential error means
the cursor is ahead along the counter-clockwise path; a negative value means
it is lagging behind. Correction rate is in target radii per second: positive
means the distance is shrinking, negative means it is growing. Its derivative
is smoothed and calculated separately inside each recovered tracking epoch, so
it never differentiates across a pause.

This distinction matters scientifically. A large Euclidean distance is not
automatically an unexpected mistake or an error-related neural event. It can
also reflect ordinary pursuit lag, cutting inside the circular path, movement
speed, target phase, or cursor saturation. A stronger error-processing test
should therefore control those variables or analyze the residual distance left
after predicting expected tracking geometry.

### Frequency bands

The selector is not limited to gamma. It includes the conventional exploratory
bands delta (1–4 Hz), theta (4–8 Hz), alpha (8–13 Hz), beta (13–30 Hz), low
gamma (30–70 Hz), and high gamma (70–100 Hz). It also exposes the narrower
Schalk et al. candidate bands at 8–12, 18–24, 35–42, 42–70, 100–140, and
140–190 Hz; the conventional 70–100 Hz selection is also the paper's
70–100 Hz band.

All selections show smooth Hilbert log-power envelopes using the same
within-participant robust z-score convention. High gamma is a useful default
for movement-related ECoG, but no displayed band automatically encodes error.
The precomputed models apply the same windowing, controls, folds, ridge grid,
and channel inclusion rule to every band; gamma receives no model-selection
advantage. The display envelopes retain band-appropriate smoothing durations,
which is documented in `joystick_replay/config.py` and should be considered
when comparing temporal detail. Band-by-band replay is exploratory; statistical comparisons still need
kinematic controls, temporal validation, and correction for searching across
electrodes and frequency bands.

Bands spanning 60 Hz—especially the broad 30–70 Hz view—can contain mains
line noise from the recording environment. The 140–190 Hz selection also lies
near the acquisition system's 200 Hz roll-off. They are available because the
source paper considered those ranges, but a bright electrode in either view
is not automatically neural gamma.

### Cross-validated encoding analysis

The final panel goes beyond synchronized replay. It asks three deliberately
simple questions with non-overlapping 0.4-second windows:

1. After cursor velocity/direction, target phase, and within-epoch time predict
   distance error, does adding all electrodes from one band improve held-out
   error prediction?
2. After total/radial/tangential error, target phase, and time predict the
   cursor velocity vector, does adding that band improve held-out velocity
   prediction?
3. After the expected counter-clockwise target direction, cursor speed, error
   geometry, and time predict the cursor heading unit vector, does adding that
   band improve held-out direction prediction?

Every score leaves out a complete tracking epoch. Scaling and ridge tuning are
fitted only on the remaining epochs, edge/clipping windows are excluded, and
all electrodes enter together rather than selecting the most impressive one
on the same data. The plotted `ΔR²` is neural-model R² minus behavior-only R²:
positive values mean added held-out information; negative values mean the
larger neural model generalized worse.

The direction outcome is represented as `(cos heading, sin heading)` so that
the discontinuity between +180° and −180° is avoided. Single-electrode error
and direction models use the same held-out epochs and are exported as an
exploratory localization table. Their map-to-map correlation asks whether the
same electrodes tend to add information about both outcomes; selecting its
largest channel or band is not a confirmatory regional test.

The selected-electrode lag curve is a separate exploratory calculation. It
first cross-fits away the same kinematic variables from both band power and
error, then correlates their residuals at several lags. Positive lag means
band power comes first. Its reported circular-shift p-value controls the search
over lags and electrodes **within that participant and band only**. It is not
corrected across 4 participants × 12 bands, and zero-phase filtering prevents
precise latency claims.

Current result: 18 of 48 participant-band combinations had a positive error
`ΔR²`, but signs and held-out epochs were inconsistent. None improved held-out
velocity prediction. Only two direction comparisons were positive—both in RH,
at +0.010 for 70–100 Hz and +0.002 for 100–140 Hz—and both full direction
models still had negative R² with only one of two epochs improving. Across the
16 conventional theta/beta/low-/high-gamma participant combinations, error and
direction `ΔR²` were essentially unrelated (descriptive Spearman ρ = +0.059).

RR theta produced the strongest electrode-map overlap lead (ρ = +0.474,
electrode-label permutation p = 0.002), but the per-electrode direction gains
were tiny, RR covers only right temporal cortex, the permutation ignores
spatial autocorrelation, and the result is not corrected over the complete
participant × band search. It is a hypothesis-generating map, not evidence for
a localized joint code. Overall, these band-power features do not yet show a
robust generalizable joint error/direction signal. See the executed
[`03_error_direction_hypothesis.ipynb`](../notebooks/03_error_direction_hypothesis.ipynb),
the [participant-band table](../results/analysis/encoding_summary.csv), and the
[electrode table](../results/analysis/encoding_electrodes.csv).

Regenerate it after changing preprocessing with:

```bash
.venv/bin/python scripts/precompute_analysis.py --permutations 199
```

## What follows the source paper—and what does not

The interpretation is anchored to
[Schalk et al. (2007)](https://doi.org/10.1088/1741-2560/4/3/012), the paper for
these recordings:

- participants physically moved a joystick while following a target moving
  counter-clockwise around a circle;
- the target completed a revolution in about 6.3 seconds;
- ECoG was acquired at 1,000 Hz with a 0.15–200 Hz acquisition passband;
- the published analysis used common-average referencing and candidate bands
  at 8–12, 18–24, 35–42, 42–70, 70–100, 100–140, and 140–190 Hz; and
- the supplied coordinates were placed on a common template brain rather than
  participant-specific anatomy.

The app deliberately uses a smoother visualization feature than the published
decoder: fourth-order band-pass filtering followed by a Hilbert log-power
envelope and short moving average, sampled at the native 25-Hz behavior rate.
The paper instead used autoregressive spectral amplitudes in overlapping
333-ms windows and a longer temporal integration step. Therefore, app colors
should be described as **band-power visualization**, not as a reproduction of
the paper's model or reported decoding accuracy.

The data-loading convention and template-brain idea also follow the
[Neuromatch ECoG project notebook](https://github.com/NeuromatchAcademy/course-content/blob/main/projects/ECoG/load_ECoG_joystick_track.ipynb).
One important alignment detail is made explicit here: behavior is stored by
sample-and-hold at 25 Hz (one new coordinate for every 40 ECoG samples), so
velocity is computed at 25 Hz rather than by differentiating the repeated
1,000-Hz values.

## Development and checks

Run the numerical unit tests with:

```bash
.venv/bin/python -m pytest
```

The numerical unit tests use synthetic signals; when the public MAT files are
present, additional contract tests validate all four recordings and the Dash
layout. They check epoch boundaries, behavioral sign conventions, rail-sample
repair, all frequency bands, blocked analysis behavior, and aligned output. A full manual check
should additionally switch all four participants, move the time slider, use
play/pause, change bands and epochs, click electrodes, and confirm that all
panels follow the same timestamp.

The bundled `fsaverage5` pial surfaces are from Nilearn's packaged template
data. They are included only as anatomical context for the transformed
electrode coordinates.

For a reproducible interaction check, start the server and run this in a
second terminal (Firefox and Selenium are required):

```bash
.venv/bin/python tests/browser_smoke.py
```

It exercises play/pause, participant and epoch switching, band selection,
electrode selection from the 3-D plot, brain rotation, and the time slider,
then saves an ignored local screenshot at
`results/browser/replay_browser_check.png`.
