"""Build the introductory one-participant frequency-band notebook."""

import json
from pathlib import Path
from textwrap import dedent


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "notebooks" / "04_band_plotting.ipynb"


def md(text):
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": dedent(text).strip().splitlines(True),
    }


def code(text):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": dedent(text).strip().splitlines(True),
    }


cells = [
    md(
        r"""
        # ECoG frequency bands from the beginning

        This notebook uses only **participant FP**, the first public recording:

        - 60 recorded electrodes
        - 372.8 seconds (6.21 minutes)
        - raw ECoG sampled at 1,000 Hz

        The goal is deliberately simple: follow the numbers from the raw MATLAB
        matrix to frequency-band power through time. We first work through one
        electrode, then show every retained electrode in every band.

        ## The pipeline

        ```text
        raw voltage
          -> repair invalid samples
          -> remove grossly bad electrodes
          -> common-average reference (CAR)
          -> resample 1,000 Hz to 500 Hz
          -> band-pass filter
          -> Hilbert transform
          -> amplitude squared = power
          -> smooth, log, and robust-z-score
          -> one power value per 25-Hz time frame, electrode, and band
        ```

        A frequency band is not a new signal recorded by the electrode. It is a
        selected range of oscillation speeds extracted from that electrode's
        broadband voltage trace.
        """
    ),
    code(
        r"""
        from pathlib import Path

        import matplotlib.pyplot as plt
        import numpy as np
        from scipy import ndimage, signal
        from scipy.io import loadmat

        from joystick_replay.behavior import detect_tracking_epochs, tracking_mask
        from joystick_replay.config import BANDS, FS_BEHAVIOR, FS_ECOG, FS_SPECTRAL
        from joystick_replay.data import SubjectRepository
        from joystick_replay.preprocessing import (
            band_power_envelopes,
            good_channel_mask,
            repair_rail_and_nonfinite,
        )

        plt.style.use('seaborn-v0_8-whitegrid')
        plt.rcParams.update({
            'figure.figsize': (12, 4),
            'font.size': 10,
            'axes.spines.top': False,
            'axes.spines.right': False,
        })

        PROJECT_ROOT = next(
            candidate for candidate in (Path.cwd(), *Path.cwd().parents)
            if (candidate / 'pyproject.toml').is_file()
        )
        DATA_FILE = PROJECT_ROOT / 'data/raw/joystick_track/fp_joystick.mat'
        FIGURE_DIR = PROJECT_ROOT / 'results' / 'figures'
        FIGURE_DIR.mkdir(parents=True, exist_ok=True)
        assert DATA_FILE.is_file(), f'Missing {DATA_FILE}'

        print('Participant: FP')
        print('Raw file:', DATA_FILE)
        """
    ),
    md(
        r"""
        ## 1. Load the raw recording

        `data` is a matrix with shape **time samples × electrodes**. The four
        position fields are sampled-and-held in the file: each behavioral value is
        repeated for 40 ECoG samples, so behavior is really sampled at
        $1000 / 40 = 25$ Hz.
        """
    ),
    code(
        r"""
        mat = loadmat(
            DATA_FILE,
            variable_names=[
                'subject', 'data', 'electrodes',
                'TargetPosX', 'TargetPosY',
            ],
            squeeze_me=True,
        )

        raw = np.asarray(mat['data'])
        electrode_xyz = np.asarray(mat['electrodes'], dtype=float)
        subject_id = str(np.asarray(mat['subject']).squeeze()).upper()

        n_raw_samples, n_raw_electrodes = raw.shape
        duration_s = n_raw_samples / FS_ECOG

        print('Embedded participant ID:', subject_id)
        print('raw.shape:', raw.shape, '= time samples x electrodes')
        print('raw dtype:', raw.dtype)
        print(f'duration: {duration_s:.1f} s = {duration_s / 60:.2f} min')
        print('electrode_xyz.shape:', electrode_xyz.shape)
        """
    ),
    code(
        r"""
        # The raw voltage of one electrode over a short interval.
        ELECTRODE_ID = 1            # public electrode IDs start at 1
        RAW_SECONDS_TO_SHOW = 10

        stop = RAW_SECONDS_TO_SHOW * FS_ECOG
        raw_time = np.arange(stop) / FS_ECOG

        fig, ax = plt.subplots(figsize=(13, 3))
        ax.plot(raw_time, raw[:stop, ELECTRODE_ID - 1], lw=0.6)
        ax.set(
            title=f'Raw broadband trace: FP electrode {ELECTRODE_ID}',
            xlabel='Time (s)',
            ylabel='Raw amplifier units',
        )
        # fig.savefig(FIGURE_DIR / '04_fp_raw_electrode_01.png', dpi=200, bbox_inches='tight')
        plt.show()
        """
    ),
    md(
        r"""
        ## 2. Preprocess the electrodes

        Three operations happen before frequency extraction:

        1. **Repair invalid samples.** Exact integer rails and non-finite values are
           linearly interpolated within each electrode.
        2. **Select usable electrodes.** An electrode is rejected only if its robust
           scale is extremely flat or noisy relative to the typical electrode.
        3. **Common-average reference (CAR).** At each instant, subtract the mean
           across retained electrodes:

        $$x_{CAR,e}(t) = x_e(t) - \frac{1}{E}\sum_{j=1}^{E}x_j(t).$$

        CAR removes activity shared nearly equally by the whole grid. We then
        anti-alias and resample from 1,000 to 500 Hz. At 500 Hz, the Nyquist
        frequency is 250 Hz, so the highest 140–190 Hz band remains representable.
        """
    ),
    code(
        r"""
        repaired, repaired_sample_count = repair_rail_and_nonfinite(raw)
        good_mask, scale_ratio = good_channel_mask(repaired)

        channel_ids = np.arange(1, n_raw_electrodes + 1)[good_mask]
        bad_channel_ids = np.arange(1, n_raw_electrodes + 1)[~good_mask]

        # Boolean indexing makes a copy, so subtracting the reference does not
        # overwrite `raw` or `repaired`.
        selected = repaired[:, good_mask]
        common_average = selected.mean(axis=1, keepdims=True)
        car_1000 = selected - common_average
        car_500 = signal.resample_poly(
            car_1000, FS_SPECTRAL, FS_ECOG, axis=0
        ).astype(np.float32)

        print('Invalid/rail samples repaired:', repaired_sample_count)
        print('Retained electrode IDs:', channel_ids.tolist())
        print('Rejected electrode IDs:', bad_channel_ids.tolist() or 'none')
        print('CAR at 1,000 Hz:', car_1000.shape)
        print('CAR at 500 Hz:', car_500.shape)
        print('500-Hz Nyquist frequency:', FS_SPECTRAL / 2, 'Hz')

        # Large intermediates are no longer needed.
        del selected, common_average, car_1000, repaired
        """
    ),
    md(
        r"""
        ## 3. Define the frequency bands

        The first six rows below are familiar exploratory bands. The next six are
        the narrower ranges used as candidate features in Schalk et al. (2007).
        They overlap deliberately: for example, alpha (8–13 Hz) and the paper's
        8–12 Hz band describe almost the same frequencies.

        Band boundaries are conventions, not sharp biological laws.
        """
    ),
    code(
        r"""
        print(f"{'key':<30} {'range':<14} {'family'}")
        print('-' * 64)
        for key, spec in BANDS.items():
            low, high = spec['range']
            print(f"{key:<30} {low:>5.0f}–{high:<5.0f} Hz  {spec['family']}")

        colors = plt.cm.turbo(np.linspace(0.05, 0.95, len(BANDS)))
        fig, ax = plt.subplots(figsize=(12, 6))
        for row, ((key, spec), color) in enumerate(zip(BANDS.items(), colors)):
            low, high = spec['range']
            ax.barh(row, high - low, left=low, height=0.68, color=color)
            ax.text(low + 0.8, row, f'{low:g}–{high:g} Hz', va='center', fontsize=8)
        ax.set(
            yticks=np.arange(len(BANDS)),
            yticklabels=[spec['label'] for spec in BANDS.values()],
            xlabel='Frequency (Hz)',
            title='The band catalogue (overlap is intentional)',
        )
        ax.invert_yaxis()
        ax.set_xlim(0, 200)
        plt.tight_layout()
        # fig.savefig(FIGURE_DIR / '04_frequency_band_catalogue.png', dpi=200, bbox_inches='tight')
        plt.show()
        """
    ),
    md(
        r"""
        ## 4. Compute band power explicitly for one electrode

        For each band $[f_{low}, f_{high}]$:

        1. A fourth-order Butterworth band-pass filter keeps only that frequency range.
           `sosfiltfilt` runs forward and backward, avoiding a time shift.
        2. The Hilbert transform makes an analytic signal
           $z(t)=x_{band}(t)+i\mathcal{H}\{x_{band}(t)\}$.
        3. Instantaneous power is
           $P(t)=|z(t)|^2=x_{band}(t)^2+\mathcal{H}\{x_{band}(t)\}^2$.
        4. Power is smoothed, log-transformed, reduced to 25 Hz, and robustly
           z-scored. A value of +2 therefore means high power relative to this
           participant's usual active-tracking power; it is not "2 volts."
        """
    ),
    code(
        r"""
        # Recover the true 25-Hz behavior clock and active tracking periods.
        behavior_stride = FS_ECOG // FS_BEHAVIOR
        # Cast unsigned MATLAB coordinates before np.diff inside epoch detection;
        # otherwise negative movements wrap around to large positive integers.
        target_x = np.asarray(mat['TargetPosX'], dtype=np.float32).ravel()[::behavior_stride]
        target_y = np.asarray(mat['TargetPosY'], dtype=np.float32).ravel()[::behavior_stride]
        epochs = detect_tracking_epochs(target_x, target_y)
        active_mask = tracking_mask(target_x.size, epochs)
        print('Detected tracking epochs (25-Hz half-open indices):', epochs.tolist())
        print(f'Active tracking: {active_mask.sum() / FS_BEHAVIOR:.1f} s')

        def extract_band_steps(x, low_hz, high_hz, smoothing_s):
            # Return each mathematical step for one 500-Hz electrode trace.
            sos = signal.butter(
                4, (low_hz, high_hz), btype='bandpass',
                fs=FS_SPECTRAL, output='sos',
            )
            filtered = signal.sosfiltfilt(sos, x)
            analytic = signal.hilbert(filtered)
            instantaneous_power = analytic.real**2 + analytic.imag**2
            smooth_samples = max(1, round(smoothing_s * FS_SPECTRAL))
            smooth_power = ndimage.uniform_filter1d(
                instantaneous_power, size=smooth_samples, mode='nearest'
            )
            log_power = np.log(np.maximum(smooth_power, 1e-20))

            # 500 Hz -> the native 25-Hz behavior clock.
            frame_stride = FS_SPECTRAL // FS_BEHAVIOR
            frames = log_power[::frame_stride]

            # Robust z-score using only active tracking as the reference.
            reference = frames[active_mask]
            center = np.median(reference)
            scale = 1.4826 * np.median(np.abs(reference - center))
            if scale <= 1e-8:
                scale = max(np.std(reference), 1e-8)
            z_power = (frames - center) / scale

            return filtered, instantaneous_power, log_power, z_power
        """
    ),
    code(
        r"""
        # Follow low gamma through every step for one electrode.
        electrode_position = int(np.flatnonzero(channel_ids == ELECTRODE_ID)[0])
        x = car_500[:, electrode_position]
        gamma = BANDS['low_gamma']
        gamma_filtered, gamma_instant, gamma_log, gamma_z = extract_band_steps(
            x, *gamma['range'], gamma['smoothing_s']
        )

        example_seconds = 8
        n500 = example_seconds * FS_SPECTRAL
        n25 = example_seconds * FS_BEHAVIOR
        t500 = np.arange(n500) / FS_SPECTRAL
        t25 = np.arange(n25) / FS_BEHAVIOR

        fig, axes = plt.subplots(4, 1, figsize=(13, 8), sharex=True)
        axes[0].plot(t500, x[:n500], lw=0.55)
        axes[0].set_ylabel('CAR signal')
        axes[0].set_title(f'FP electrode {ELECTRODE_ID}: extracting 30–70 Hz low gamma')
        axes[1].plot(t500, gamma_filtered[:n500], lw=0.55, color='tab:orange')
        axes[1].set_ylabel('Band-passed')
        axes[2].plot(t500, gamma_instant[:n500], lw=0.55, color='tab:green')
        axes[2].set_ylabel('Instant. power')
        axes[3].plot(t25, gamma_z[:n25], lw=0.9, color='tab:red')
        axes[3].set_ylabel('Log-power z')
        axes[3].set_xlabel('Time (s)')
        plt.tight_layout()
        # fig.savefig(FIGURE_DIR / '04_fp_low_gamma_extraction_steps.png', dpi=200, bbox_inches='tight')
        plt.show()
        """
    ),
    md(
        r"""
        ## 5. All conventional bands across the full 6.21 minutes

        Each row below comes from the **same electrode**. Only the filter's frequency
        limits and smoothing duration change. The y-axis is normalized log-power, so
        compare temporal patterns rather than absolute height across bands.
        """
    ),
    code(
        r"""
        conventional_keys = [
            key for key, spec in BANDS.items()
            if spec['family'].startswith('conventional')
        ]
        one_electrode_power = {}
        for key in conventional_keys:
            spec = BANDS[key]
            *_intermediate, z_power = extract_band_steps(
                x, *spec['range'], spec['smoothing_s']
            )
            one_electrode_power[key] = z_power

        time_25 = np.arange(target_x.size) / FS_BEHAVIOR
        fig, axes = plt.subplots(
            len(conventional_keys), 1, figsize=(14, 10), sharex=True, sharey=True
        )
        for ax, key in zip(axes, conventional_keys):
            ax.plot(time_25, one_electrode_power[key], lw=0.55)
            ax.axhline(0, color='0.25', lw=0.6)
            ax.set_ylabel(BANDS[key]['label'].replace(' · ', '\n'))
            ax.set_ylim(-4, 6)
        axes[0].set_title(
            f'FP electrode {ELECTRODE_ID}: conventional band power over the full recording'
        )
        axes[-1].set_xlabel('Time (s)')
        plt.tight_layout()
        # fig.savefig(FIGURE_DIR / '04_fp_electrode_01_conventional_bands.png', dpi=200, bbox_inches='tight')
        plt.show()
        """
    ),
    md(
        r"""
        ## 6. Every electrode across time

        Now compute the same operation for every retained electrode. The project cache
        contains this exact result so reopening the notebook is fast. Set
        `RECOMPUTE_ALL = True` to run the full filter/Hilbert calculation again from
        `car_500` instead.

        Array shape is **25-Hz time frames × retained electrodes** for every band.
        Heatmap rows are public electrode IDs; columns are time.
        """
    ),
    code(
        r"""
        RECOMPUTE_ALL = False

        if RECOMPUTE_ALL:
            all_band_power = band_power_envelopes(
                car_500,
                n_behavior_samples=target_x.size,
                active_mask=active_mask,
                sampling_hz=FS_SPECTRAL,
            )
        else:
            processed = SubjectRepository().load('FP')
            all_band_power = processed.band_power
            np.testing.assert_array_equal(processed.channel_ids, channel_ids)

        print('Used:', 'fresh computation' if RECOMPUTE_ALL else 'validated project cache')
        print('Bands:', len(all_band_power))
        print('Example shape:', all_band_power['low_gamma'].shape,
              '= time frames x electrodes')
        """
    ),
    code(
        r"""
        def plot_band_heatmaps(keys, title):
            fig, axes = plt.subplots(
                len(keys), 1, figsize=(15, 2.0 * len(keys)),
                sharex=True, constrained_layout=True,
            )
            axes = np.atleast_1d(axes)
            extent = [0, duration_s, channel_ids[-1] + 0.5, channel_ids[0] - 0.5]
            image = None
            for ax, key in zip(axes, keys):
                # Transpose: electrodes become rows and time becomes columns.
                image = ax.imshow(
                    all_band_power[key].T,
                    aspect='auto', interpolation='nearest', origin='upper',
                    extent=extent, cmap='RdBu_r', vmin=-3, vmax=3,
                )
                ax.set_ylabel(BANDS[key]['label'].replace(' · ', '\n'))
            axes[0].set_title(title)
            axes[-1].set_xlabel('Time (s)')
            cbar = fig.colorbar(image, ax=axes, shrink=0.72, pad=0.01)
            cbar.set_label('Robust z-scored log power')
            plt.show()
            return fig

        fig = plot_band_heatmaps(
            conventional_keys,
            'FP: all electrodes in all conventional bands across 6.21 minutes',
        )
        # fig.savefig(FIGURE_DIR / '04_fp_all_electrodes_conventional_bands.png', dpi=200, bbox_inches='tight')
        """
    ),
    md(
        r"""
        ### The same classic bands as electrode traces

        In the heatmap above, every horizontal row is one electrode. The plot below
        shows the same values as lines instead: each thin blue line is one electrode,
        and the thick black line is the median across all 60 electrodes. The median is
        only a visual guide; the blue electrode signals were computed separately.
        """
    ),
    code(
        r"""
        fig, axes = plt.subplots(
            len(conventional_keys), 1, figsize=(15, 10),
            sharex=True, sharey=True, constrained_layout=True,
        )
        time_minutes = time_25 / 60

        for ax, key in zip(axes, conventional_keys):
            values = all_band_power[key]  # shape: time x electrodes
            ax.plot(time_minutes, values, color='tab:blue', lw=0.35, alpha=0.14)
            ax.plot(
                time_minutes, np.median(values, axis=1),
                color='black', lw=1.2, label='Median across electrodes',
            )
            ax.axhline(0, color='0.4', lw=0.5)
            ax.set_ylabel(BANDS[key]['label'].replace(' · ', '\n'))
            ax.set_ylim(-4, 6)

        axes[0].set_title('FP: all 60 electrode traces in the six classic bands')
        axes[0].legend(frameon=False, loc='upper right')
        axes[-1].set_xlabel('Time (minutes)')
        # fig.savefig(FIGURE_DIR / '04_fp_all_electrode_traces_classic_bands.png', dpi=200, bbox_inches='tight')
        plt.show()
        """
    ),
    code(
        r"""
        paper_keys = [
            key for key, spec in BANDS.items()
            if spec['family'] == 'schalk2007'
        ]
        fig = plot_band_heatmaps(
            paper_keys,
            'FP: all electrodes in the exact Schalk et al. candidate bands',
        )
        # fig.savefig(FIGURE_DIR / '04_fp_all_electrodes_schalk_bands.png', dpi=200, bbox_inches='tight')
        """
    ),
    md(
        r"""
        ## 7. Inspect one band and one electrode

        Edit the two variables below. This is the smallest useful plot for asking,
        “what happened in electrode *e* and band *b* at time *t*?”
        """
    ),
    code(
        r"""
        BAND_TO_INSPECT = 'high_gamma'
        ELECTRODE_TO_INSPECT = 1

        position = int(np.flatnonzero(channel_ids == ELECTRODE_TO_INSPECT)[0])
        values = all_band_power[BAND_TO_INSPECT][:, position]

        fig, ax = plt.subplots(figsize=(14, 3.2))
        ax.plot(time_25, values, lw=0.65)
        ax.axhline(0, color='black', lw=0.7)
        ax.fill_between(time_25, -4, 6, where=active_mask,
                        color='tab:green', alpha=0.08, label='active tracking')
        ax.set(
            title=(f'FP electrode {ELECTRODE_TO_INSPECT} — '
                   f"{BANDS[BAND_TO_INSPECT]['label']}"),
            xlabel='Time (s)',
            ylabel='Robust z-scored log power',
            ylim=(-4, 6),
        )
        ax.legend(frameon=False)
        # fig.savefig(FIGURE_DIR / f'04_fp_electrode_{ELECTRODE_TO_INSPECT:02d}_{BAND_TO_INSPECT}.png', dpi=200, bbox_inches='tight')
        plt.show()
        """
    ),
    md(
        r"""
        ## How to read these figures

        - A warm heatmap pixel means that electrode had more power in that band than
          its typical active-tracking power. A cool pixel means less.
        - A vertical stripe across many electrodes often indicates a widespread event
          or artifact, not a spatially specific cortical effect.
        - Bands overlap, so similar activity in alpha and 8–12 Hz, or in low gamma and
          42–70 Hz, is expected. These are not independent measurements.
        - The 30–70 Hz and 42–70 Hz ranges contain 60-Hz mains noise. The 100–140 Hz
          and 140–190 Hz ranges contain its 120- and 180-Hz harmonics. CAR helps but
          does not prove that gamma activity is neural.
        - Zero-phase filtering uses samples on both sides of each time point. These
          envelopes are good for exploration and plotting, but should not be described
          as a causal real-time decoder.

        The next sensible step is to choose a short time window and compare the band
        heatmap with cursor motion or tracking error. First make sure the extraction
        above is intuitive before adding behavior.
        """
    ),
]


for index, cell in enumerate(cells):
    cell["id"] = f"band-intro-{index:03d}"


notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python", "version": "3"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}


OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(notebook, indent=1, ensure_ascii=False), encoding="utf-8")
print(f"Wrote {OUTPUT.relative_to(ROOT)} with {len(cells)} cells")
print(
    "Execute with: MPLCONFIGDIR=/tmp/matplotlib "
    ".venv/bin/jupyter execute notebooks/04_band_plotting.ipynb "
    "--inplace --timeout 300"
)
