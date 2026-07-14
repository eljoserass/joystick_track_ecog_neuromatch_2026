"""Build and execute the participant-1 band/error correlation notebook."""

from __future__ import annotations

from pathlib import Path
from textwrap import dedent

import nbformat
from nbclient import NotebookClient


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "notebooks" / "06_corrrelate_band_cursor.ipynb"


def md(text: str):
    return nbformat.v4.new_markdown_cell(dedent(text).strip())


def code(text: str):
    return nbformat.v4.new_code_cell(dedent(text).strip())


cells = [
    md(
        r"""
        # 06 — Do frequency bands change with cursor error?

        This notebook combines the two preceding notebooks for **participant 1
        (FP)**. It keeps the order deliberately simple:

        1. load FP's synchronized ECoG and cursor data;
        2. extract (or load the validated cache of) frequency-band power and plot it;
        3. reconstruct the cursor and its tracking error and plot them;
        4. align both measurements in one-second windows;
        5. correlate every conventional band and electrode with all three errors.

        We ask two related but different questions:

        - **Error level:** is band power high when distance, radial, or tangential
          error is high?
        - **Error change:** when one of those errors rises or falls from one window
          to the next, does band power rise or fall with it?

        This is an exploratory screen of one participant. A correlation is a useful
        candidate, not proof that an electrode detects errors or causes corrections.
        """
    ),
    code(
        r"""
        from pathlib import Path
        import sys

        import matplotlib.pyplot as plt
        import numpy as np
        from scipy import stats

        PROJECT_ROOT = next(
            candidate for candidate in (Path.cwd(), *Path.cwd().parents)
            if (candidate / 'pyproject.toml').is_file()
        )
        if str(PROJECT_ROOT) not in sys.path:
            sys.path.insert(0, str(PROJECT_ROOT))

        from joystick_replay.config import BANDS, FS_BEHAVIOR
        from joystick_replay.data import SubjectRepository

        plt.style.use('seaborn-v0_8-whitegrid')
        plt.rcParams.update({
            'figure.figsize': (12, 4),
            'figure.dpi': 110,
            'font.size': 10,
            'axes.spines.top': False,
            'axes.spines.right': False,
        })

        PARTICIPANT = 'FP'  # participant 1 in the public dataset
        ERROR_NAMES = ('distance', 'radial', 'tangential')
        WINDOW_S = 1.0
        WINDOWS_TO_TEST_S = (0.2, 0.5, 1.0, 2.0, 4.0)
        """
    ),
    md(
        r"""
        ## 1. Load participant 1

        `SubjectRepository` reads the original MATLAB recording and keeps ECoG,
        target, and cursor samples aligned. It reuses a validated processed cache
        when available; if the cache is absent or stale, it rebuilds it from the raw
        file with the same pipeline used in notebook 04.

        All behavior and band-power arrays below have one row per native **25-Hz
        behavior frame**. Electrode IDs remain the public 1-based IDs.
        """
    ),
    code(
        r"""
        participant = SubjectRepository().load(PARTICIPANT)

        tx, ty = participant.target_x, participant.target_y
        cx, cy = participant.cursor_x, participant.cursor_y
        epochs = participant.epochs
        active = participant.tracking_mask
        channel_ids = participant.channel_ids
        time_s = np.arange(participant.n_behavior_samples) / FS_BEHAVIOR

        print(f'Participant: {participant.subject} (participant 1)')
        print('Source:', participant.source_path)
        print(f'Full recording: {participant.duration_s:.2f} s')
        print(f'Active tracking: {active.sum() / FS_BEHAVIOR:.2f} s')
        print('Tracking epochs:', epochs.tolist())
        print(f'Retained electrodes: {channel_ids.size} — IDs {channel_ids.tolist()}')
        """
    ),
    md(
        r"""
        ## 2. Extract the frequency bands, then plot them

        This is the notebook-04 pipeline:

        ```text
        raw ECoG (1,000 Hz)
          → repair invalid samples and remove grossly bad electrodes
          → common-average reference
          → resample to 500 Hz
          → Butterworth band-pass filter for each band
          → Hilbert amplitude squared = power
          → smooth → log → robust z-score → sample at 25 Hz
        ```

        A value of +2 means that an electrode's log power is high relative to its
        own typical active-tracking power. It does not mean two volts, and values
        should not be compared as absolute power across different bands.

        We use the six conventional bands here. The narrower overlapping paper
        bands remain available in `participant.band_power` if needed later.
        """
    ),
    code(
        r"""
        conventional_keys = [
            key for key, specification in BANDS.items()
            if specification['family'].startswith('conventional')
        ]
        band_power = {
            key: participant.band_power[key]
            for key in conventional_keys
        }

        print(f"{'band':<14} {'range':<13} {'array shape'}")
        print('-' * 48)
        for key in conventional_keys:
            low, high = BANDS[key]['range']
            print(f'{key:<14} {low:>4g}–{high:<4g} Hz  {band_power[key].shape}')
        print('\nEvery array is: 25-Hz time frames × electrodes.')
        """
    ),
    code(
        r"""
        # Plot every fifth behavior frame (5 Hz) only to keep the figure compact.
        # Correlations later use all frames through one-second window medians.
        plot_stride = 5
        fig, axes = plt.subplots(
            len(conventional_keys), 1, figsize=(15, 10),
            sharex=True, constrained_layout=True,
        )
        image = None
        for ax, key in zip(axes, conventional_keys):
            image = ax.imshow(
                band_power[key][::plot_stride].T,
                aspect='auto', interpolation='nearest', origin='lower',
                extent=(0, participant.duration_s,
                        channel_ids[0] - .5, channel_ids[-1] + .5),
                cmap='RdBu_r', vmin=-3, vmax=3,
            )
            ax.set_ylabel(BANDS[key]['label'].replace(' · ', '\n'))
        axes[0].set_title(
            'FP: conventional band power for every electrode through time'
        )
        axes[-1].set_xlabel('time in the recording (s)')
        colorbar = fig.colorbar(image, ax=axes, shrink=.75, pad=.01)
        colorbar.set_label('robust z-scored log power')
        plt.show()
        """
    ),
    md(
        r"""
        ## 3. Reconstruct the cursor and its error, then plot them

        As in notebook 05, we fit the target circle using active tracking frames.
        Let $R$ be its fitted radius and $\Delta=\mathrm{cursor}-\mathrm{target}$:

        $$e_{distance}=\frac{\lVert\Delta\rVert}{R}.$$

        Distance error is non-negative. We also retain signed radial error (inside
        versus outside the target circle) and signed tangential error (behind versus
        ahead of the target). Frames where the cursor hits the display edge are
        excluded from plots and correlations.
        """
    ),
    code(
        r"""
        # Algebraic least-squares circle fit, reused from notebook 05.
        fit_x, fit_y = tx[active].astype(float), ty[active].astype(float)
        design = np.c_[2 * fit_x, 2 * fit_y, np.ones(fit_x.size)]
        rhs = fit_x**2 + fit_y**2
        center_x, center_y, offset = np.linalg.lstsq(design, rhs, rcond=None)[0]
        radius = np.sqrt(offset + center_x**2 + center_y**2)

        radial_x = tx - center_x
        radial_y = ty - center_y
        radial_norm = np.maximum(np.hypot(radial_x, radial_y), 1e-12)
        radial_x, radial_y = radial_x / radial_norm, radial_y / radial_norm
        tangent_x, tangent_y = -radial_y, radial_x
        cursor_minus_target_x = cx - tx
        cursor_minus_target_y = cy - ty

        errors = {
            'distance': np.hypot(cursor_minus_target_x, cursor_minus_target_y) / radius,
            'radial': (cursor_minus_target_x * radial_x
                       + cursor_minus_target_y * radial_y) / radius,
            'tangential': (cursor_minus_target_x * tangent_x
                           + cursor_minus_target_y * tangent_y) / radius,
        }
        edge = participant.edge_mask
        usable = active & ~edge
        for values in errors.values():
            usable &= np.isfinite(values)

        print(f'Fitted target center: ({center_x:.2f}, {center_y:.2f})')
        print(f'Fitted target radius: {radius:.2f} coordinate units')
        print(f'Usable active frames: {usable.sum():,} '
              f'({100 * usable.sum() / active.sum():.1f}% of active tracking)')
        print(f'Median distance error: {np.median(errors["distance"][usable]):.3f} R')
        """
    ),
    code(
        r"""
        fig, axes = plt.subplots(2, 3, figsize=(12, 8), sharex=True, sharey=True)
        for number, (ax, (start, stop)) in enumerate(zip(axes.ravel(), epochs), 1):
            ax.plot((tx[start:stop] - center_x) / radius,
                    (ty[start:stop] - center_y) / radius,
                    color='tab:green', lw=2, alpha=.8, label='target')
            ax.plot((cx[start:stop] - center_x) / radius,
                    (cy[start:stop] - center_y) / radius,
                    color='tab:blue', lw=.75, alpha=.62, label='cursor')
            ax.set(title=f'epoch {number}', aspect='equal',
                   xlim=(-1.8, 1.8), ylim=(-1.8, 1.8))
            ax.axhline(0, color='.8', lw=.5)
            ax.axvline(0, color='.8', lw=.5)
        axes[0, 0].legend(frameon=False)
        fig.supxlabel('x position (target radii)')
        fig.supylabel('y position (target radii)')
        fig.suptitle('FP cursor (blue) following the circular target (green)')
        plt.tight_layout()
        plt.show()
        """
    ),
    code(
        r"""
        error_styles = [
            ('distance', 'tab:purple'),
            ('radial', 'tab:orange'),
            ('tangential', 'tab:blue'),
        ]
        fig, axes = plt.subplots(3, 1, figsize=(14, 8), sharex=True)
        for ax, (name, color) in zip(axes, error_styles):
            shown = np.where(usable, errors[name], np.nan)
            ax.plot(time_s, shown, color=color, lw=.55, alpha=.7)
            if name != 'distance':
                ax.axhline(0, color='black', lw=.7, ls='--')
            ax.set(ylabel=f'{name}\nerror (R)')
        axes[0].set_title('FP tracking error through time (native 25-Hz frames)')
        axes[-1].set_xlabel('time in the recording (s)')
        plt.tight_layout()
        plt.show()
        """
    ),
    md(
        r"""
        ## 4. Put band power and error on the same clock

        Band power and cursor error are already aligned at 25 Hz. Correlating all
        25-Hz rows directly would nevertheless count strongly autocorrelated nearby
        frames as if they were independent observations. We instead take medians in
        non-overlapping **one-second windows**, separately inside each epoch:

        ```text
        epoch → 1-second window → median error + median power for every electrode/band
        ```

        A window is kept only when at least 80% of its frames are usable. No window
        crosses a pause or joins two tracking epochs.
        """
    ),
    code(
        r"""
        def summarize_window_width(window_s):
            window_frames = int(round(window_s * FS_BEHAVIOR))
            minimum_usable = int(np.ceil(.8 * window_frames))
            summaries = []

            for epoch_number, (start, stop) in enumerate(epochs, 1):
                summary = {
                    'epoch': epoch_number,
                    'time': [],
                    **{name: [] for name in errors},
                    'bands': {key: [] for key in conventional_keys},
                }
                for left in range(
                    int(start), int(stop) - window_frames + 1, window_frames
                ):
                    right = left + window_frames
                    keep = usable[left:right]
                    if keep.sum() < minimum_usable:
                        continue
                    summary['time'].append((left + right - 1) / 2 / FS_BEHAVIOR)
                    for name, values in errors.items():
                        summary[name].append(np.median(values[left:right][keep]))
                    for key in conventional_keys:
                        summary['bands'][key].append(
                            np.median(band_power[key][left:right][keep], axis=0)
                        )

                summary['time'] = np.asarray(summary['time'])
                for name in errors:
                    summary[name] = np.asarray(summary[name])
                for key in conventional_keys:
                    summary['bands'][key] = np.asarray(summary['bands'][key])
                summaries.append(summary)
            return summaries

        epoch_windows_by_width = {
            width: summarize_window_width(width) for width in WINDOWS_TO_TEST_S
        }
        epoch_windows = epoch_windows_by_width[WINDOW_S]
        window_frames = int(round(WINDOW_S * FS_BEHAVIOR))

        print(f'Primary window width: {WINDOW_S:g} s '
              f'({window_frames} native frames)')
        print('Usable windows per epoch:',
              [item['distance'].size for item in epoch_windows])
        print('Total usable windows:',
              sum(item['distance'].size for item in epoch_windows))
        print('Sensitivity-analysis widths:', WINDOWS_TO_TEST_S, 'seconds')
        print('\nUsable windows at every tested resolution:')
        print(f"{'width':>7} {'per epoch':>32} {'total':>7}")
        print('-' * 50)
        for width in WINDOWS_TO_TEST_S:
            counts = [
                item['distance'].size for item in epoch_windows_by_width[width]
            ]
            print(f'{width:6.1f}s {str(counts):>32} {sum(counts):7d}')
        """
    ),
    code(
        r"""
        # A first visual alignment, before calculating any coefficient.
        EXAMPLE_BAND = 'high_gamma'
        EXAMPLE_ELECTRODE = 1
        example_position = int(np.flatnonzero(channel_ids == EXAMPLE_ELECTRODE)[0])

        fig, axes = plt.subplots(2, 1, figsize=(14, 5.5), sharex=True)
        for item in epoch_windows:
            axes[0].plot(item['time'], item['distance'],
                         color='tab:purple', marker='.', lw=1)
            axes[1].plot(item['time'], item['bands'][EXAMPLE_BAND][:, example_position],
                         color='tab:red', marker='.', lw=1)
        axes[0].set(ylabel='distance error (R)',
                    title='Aligned one-second summaries: example before correlation')
        axes[1].set(ylabel='log-power z', xlabel='time in the recording (s)')
        axes[1].text(.01, .93,
                     f'{EXAMPLE_BAND}, electrode {EXAMPLE_ELECTRODE}',
                     transform=axes[1].transAxes, va='top')
        plt.tight_layout()
        plt.show()
        """
    ),
    md(
        r"""
        ## 5. Correlate every band and electrode with all three errors

        We use **Spearman correlation**, which asks whether two quantities change
        monotonically together without requiring a straight-line relationship.

        We repeat the calculation for distance, signed radial, and signed tangential
        error. For every error × band × electrode combination we calculate the
        correlation separately in each of the six epochs, then report the **median
        epoch correlation**. This prevents the large early-versus-late error
        difference from becoming the only source of a result.

        - Level correlation: `correlation(error, band power)` within each epoch.
        - Change correlation: `correlation(Δ error, Δ band power)` between adjacent
          one-second windows within each epoch.

        Positive change correlation means the selected signed error and band power
        tend to rise and fall together. For radial error, rising means moving farther
        outward; for tangential error, rising means moving farther ahead. Negative
        means the error and power tend to change in opposite directions.
        """
    ),
    code(
        r"""
        def rank_unit_columns(values):
            # Rank each column, center it, and give it unit Euclidean norm.
            values = np.asarray(values, dtype=float)
            if values.ndim == 1:
                values = values[:, None]
            ranks = np.apply_along_axis(stats.rankdata, 0, values)
            ranks -= ranks.mean(axis=0, keepdims=True)
            norms = np.sqrt(np.sum(ranks**2, axis=0, keepdims=True))
            return ranks / np.maximum(norms, 1e-12)

        def epoch_correlations(item, error_name, *, changes=False):
            y = item[error_name]
            matrices = [item['bands'][key] for key in conventional_keys]
            x = np.concatenate(matrices, axis=1)  # band-major columns
            if changes:
                y = np.diff(y)
                x = np.diff(x, axis=0)
            return (rank_unit_columns(y).T @ rank_unit_columns(x)).ravel()

        shape = (len(conventional_keys), channel_ids.size)
        level_by_error = {}
        change_by_error = {}
        median_level_r = {}
        median_change_r = {}

        def sign_consistency(epoch_values, median_values):
            median_sign = np.sign(median_values.ravel())
            return np.sum(np.sign(epoch_values) == median_sign, axis=0).reshape(shape)

        level_consistency = {}
        change_consistency = {}
        for error_name in ERROR_NAMES:
            level_epochs = np.stack([
                epoch_correlations(item, error_name, changes=False)
                for item in epoch_windows
            ])
            change_epochs = np.stack([
                epoch_correlations(item, error_name, changes=True)
                for item in epoch_windows
            ])
            level_by_error[error_name] = level_epochs
            change_by_error[error_name] = change_epochs
            median_level_r[error_name] = np.median(
                level_epochs, axis=0
            ).reshape(shape)
            median_change_r[error_name] = np.median(
                change_epochs, axis=0
            ).reshape(shape)
            level_consistency[error_name] = sign_consistency(
                level_epochs, median_level_r[error_name]
            )
            change_consistency[error_name] = sign_consistency(
                change_epochs, median_change_r[error_name]
            )

        print('Each correlation array:', shape, '= bands × electrodes')
        for error_name in ERROR_NAMES:
            level_values = median_level_r[error_name]
            change_values = median_change_r[error_name]
            print(f'{error_name:<10} level {level_values.min():+.3f} to '
                  f'{level_values.max():+.3f}; change {change_values.min():+.3f} '
                  f'to {change_values.max():+.3f}')
        """
    ),
    md(
        r"""
        ### A time-aware check against chance

        We inspected 3 errors × 6 bands × 60 electrodes = **1,080 combinations**, so
        the single largest correlation is expected to look interesting even under no
        relationship. Ordinary correlation p-values are also too optimistic for
        smooth time series.

        The control below circularly shifts the error sequence within every epoch,
        preserving its slow structure while breaking its alignment with band power.
        For each of 2,000 permutations it retains the largest absolute correlation
        across all **1,080 error × band × electrode combinations**. The resulting
        **max-T family-wise p-value** therefore addresses temporal smoothness and the
        complete search over error types, bands, and electrodes. Level and change are
        treated as two distinct questions. This remains an exploratory time-series
        check, not population-level replication.
        """
    ),
    code(
        r"""
        N_PERMUTATIONS = 2000
        rng = np.random.default_rng(20260714)

        def circular_shift_max_t(windows, *, changes=False):
            observed_epochs = []
            permuted_epochs = []

            for item in windows:
                x = np.concatenate(
                    [item['bands'][key] for key in conventional_keys], axis=1
                )
                if changes:
                    x = np.diff(x, axis=0)

                x_rank = rank_unit_columns(x)
                n_rows = x_rank.shape[0]
                margin = max(2, n_rows // 10)
                shifts = rng.integers(
                    margin, n_rows - margin, size=N_PERMUTATIONS
                )

                epoch_observed = []
                epoch_permuted = []
                for error_name in ERROR_NAMES:
                    y = item[error_name]
                    if changes:
                        y = np.diff(y)
                    y_rank = rank_unit_columns(y).ravel()
                    epoch_observed.append(y_rank @ x_rank)

                    # Apply the same shift to all error types in a permutation,
                    # preserving the relationship among the three error series.
                    # All circular-shift correlations at once. This FFT expression
                    # exactly equals np.roll(y_rank, shift) @ x_rank, but makes the
                    # multi-window sensitivity analysis much faster.
                    all_shifts = np.fft.ifft(
                        np.conj(np.fft.fft(y_rank))[:, None]
                        * np.fft.fft(x_rank, axis=0),
                        axis=0,
                    ).real
                    epoch_permuted.append(all_shifts[shifts])

                observed_epochs.append(np.stack(epoch_observed, axis=0))
                permuted_epochs.append(np.stack(epoch_permuted, axis=1))

            observed = np.median(np.stack(observed_epochs), axis=0)
            permuted = np.median(np.stack(permuted_epochs), axis=0)
            null_maximum = np.max(np.abs(permuted), axis=(1, 2))
            p_fwer = (
                1 + np.sum(
                    null_maximum[:, None, None] >= np.abs(observed)[None, :, :],
                    axis=0,
                )
            ) / (N_PERMUTATIONS + 1)
            observed_maps = {
                error_name: observed[index].reshape(shape)
                for index, error_name in enumerate(ERROR_NAMES)
            }
            p_maps = {
                error_name: p_fwer[index].reshape(shape)
                for index, error_name in enumerate(ERROR_NAMES)
            }
            return observed_maps, p_maps, null_maximum

        checked_level_r, level_p_fwer, level_null_max = circular_shift_max_t(
            epoch_windows, changes=False
        )
        checked_change_r, change_p_fwer, change_null_max = circular_shift_max_t(
            epoch_windows, changes=True
        )
        for error_name in ERROR_NAMES:
            np.testing.assert_allclose(
                checked_level_r[error_name], median_level_r[error_name], atol=1e-12
            )
            np.testing.assert_allclose(
                checked_change_r[error_name], median_change_r[error_name], atol=1e-12
            )

        print('Combinations passing p_FWER < .05:')
        for error_name in ERROR_NAMES:
            print(f'  {error_name:<10} level '
                  f'{int(np.sum(level_p_fwer[error_name] < .05)):3d}; change '
                  f'{int(np.sum(change_p_fwer[error_name] < .05)):3d}')
        print(f'Total tested per question: {len(ERROR_NAMES) * 6 * channel_ids.size:,}')
        print('95th percentile of null maximum |rho|:')
        print(f'  error level: {np.percentile(level_null_max, 95):.3f}')
        print(f'  error change: {np.percentile(change_null_max, 95):.3f}')
        """
    ),
    code(
        r"""
        fig, axes = plt.subplots(
            len(ERROR_NAMES), 2, figsize=(16, 14), constrained_layout=True,
            sharex=True,
        )
        # One shared color scale makes all six panels directly comparable.
        limit = max(
            .2,
            max(np.max(np.abs(values)) for values in median_level_r.values()),
            max(np.max(np.abs(values)) for values in median_change_r.values()),
        )
        image = None
        for row, error_name in enumerate(ERROR_NAMES):
            panels = [
                (median_level_r[error_name], level_p_fwer[error_name],
                 f'{error_name.capitalize()} error level'),
                (median_change_r[error_name], change_p_fwer[error_name],
                 f'Change in {error_name} error'),
            ]
            for ax, (values, p_values, title) in zip(axes[row], panels):
                image = ax.imshow(
                    values, aspect='auto', interpolation='nearest',
                    cmap='RdBu_r', vmin=-limit, vmax=limit,
                    extent=(channel_ids[0] - .5, channel_ids[-1] + .5,
                            len(conventional_keys) - .5, -.5),
                )
                significant_band, significant_electrode = np.where(p_values < .05)
                if significant_band.size:
                    ax.scatter(
                        channel_ids[significant_electrode], significant_band,
                        facecolors='none', edgecolors='black', s=45, lw=1.2,
                        label='max-T p_FWER < .05',
                    )
                    ax.legend(frameon=False, loc='upper right')
                ax.set(
                    yticks=np.arange(len(conventional_keys)),
                    yticklabels=[BANDS[key]['label'] for key in conventional_keys],
                    ylabel='frequency band', title=title,
                )
        for ax in axes[-1]:
            ax.set_xlabel('public electrode ID')
        colorbar = fig.colorbar(image, ax=axes, shrink=.82, pad=.01)
        colorbar.set_label('median Spearman rho across six epochs')
        plt.show()
        """
    ),
    md(
        r"""
        ### Which band–electrode pairs are the strongest candidates?

        The tables rank absolute median correlation. `same sign` reports how many
        of the six separate epoch correlations agree with the median direction.
        `p_FWER` comes from the circular-shift maximum control across all three error
        types, bands, and electrodes. Rankings are useful even when no combination
        clears the conservative threshold, but such rows should be called leads
        rather than discoveries.
        """
    ),
    code(
        r"""
        def print_top_candidates(values, consistency, p_values, title, n=8):
            order = np.argsort(np.abs(values).ravel())[::-1][:n]
            print(title)
            print(f"{'rank':>4} {'band':<12} {'electrode':>9} "
                  f"{'median rho':>11} {'same sign':>11} {'p_FWER':>9}")
            print('-' * 66)
            for rank, flat_index in enumerate(order, 1):
                band_position, electrode_position = np.unravel_index(
                    flat_index, values.shape
                )
                print(f'{rank:4d} {conventional_keys[band_position]:<12} '
                      f'{channel_ids[electrode_position]:9d} '
                      f'{values[band_position, electrode_position]:+11.3f} '
                      f'{consistency[band_position, electrode_position]:8d}/6 '
                      f'{p_values[band_position, electrode_position]:9.4f}')
            print()
            return order

        top_level = {}
        top_change = {}
        for error_name in ERROR_NAMES:
            top_level[error_name] = print_top_candidates(
                median_level_r[error_name], level_consistency[error_name],
                level_p_fwer[error_name],
                f'A. {error_name.capitalize()}-error level candidates',
            )
            top_change[error_name] = print_top_candidates(
                median_change_r[error_name], change_consistency[error_name],
                change_p_fwer[error_name],
                f'B. {error_name.capitalize()}-error change candidates',
            )
        """
    ),
    code(
        r"""
        # Inspect the strongest level and change candidates without pooling epochs
        # into one misleading coefficient.
        def candidate_from_flat(flat_index):
            band_position, electrode_position = np.unravel_index(flat_index, shape)
            return (conventional_keys[band_position], electrode_position,
                    int(channel_ids[electrode_position]))

        error_axis_labels = {
            'distance': 'distance error (R)',
            'radial': 'radial error (R): outward is positive',
            'tangential': 'tangential error (R): ahead is positive',
        }
        fig, axes = plt.subplots(3, 2, figsize=(13, 13))
        colors = plt.cm.tab10(np.linspace(0, 1, len(epoch_windows)))
        for row, error_name in enumerate(ERROR_NAMES):
            level_band, level_position, level_electrode = candidate_from_flat(
                top_level[error_name][0]
            )
            change_band, change_position, change_electrode = candidate_from_flat(
                top_change[error_name][0]
            )
            for item, color in zip(epoch_windows, colors):
                axes[row, 0].scatter(
                    item[error_name], item['bands'][level_band][:, level_position],
                    s=20, alpha=.65, color=color,
                    label=f"epoch {item['epoch']}",
                )
                axes[row, 1].scatter(
                    np.diff(item[error_name]),
                    np.diff(item['bands'][change_band][:, change_position]),
                    s=20, alpha=.65, color=color,
                )

            level_band_i = conventional_keys.index(level_band)
            change_band_i = conventional_keys.index(change_band)
            axes[row, 0].set(
                xlabel=f'one-second median {error_axis_labels[error_name]}',
                ylabel='one-second median log-power z',
                title=(f'{error_name.capitalize()} level: {level_band}, '
                       f'electrode {level_electrode}\nmedian epoch rho = '
                       f'{median_level_r[error_name][level_band_i, level_position]:+.3f}'),
            )
            axes[row, 1].axhline(0, color='.5', lw=.7)
            axes[row, 1].axvline(0, color='.5', lw=.7)
            axes[row, 1].set(
                xlabel=f'change in {error_axis_labels[error_name]}',
                ylabel='change in log-power z',
                title=(f'{error_name.capitalize()} change: {change_band}, '
                       f'electrode {change_electrode}\nmedian epoch rho = '
                       f'{median_change_r[error_name][change_band_i, change_position]:+.3f}'),
            )
        axes[0, 0].legend(frameon=False, fontsize=8, ncol=2)
        plt.tight_layout()
        plt.show()
        """
    ),
    md(
        r"""
        ## 6. Does the answer depend on the window size?

        One second was a reasonable starting scale, not a known optimum. We now
        repeat the complete analysis with predefined **0.2, 0.5, 1, 2, and 4-second
        non-overlapping windows**. Short windows retain fast changes but are noisy
        and highly redundant; long windows are smoother but leave fewer observations
        per epoch and can blur brief relationships.

        We do not select the largest result and then test it as though its window had
        been chosen in advance. Instead, each permutation retains the largest
        absolute correlation across **all five windows, three errors, six bands, and
        60 electrodes**: 5,400 combinations for the level question and another 5,400
        for the change question.
        """
    ),
    code(
        r"""
        level_maps_by_width = {WINDOW_S: median_level_r}
        change_maps_by_width = {WINDOW_S: median_change_r}
        level_epochs_by_width = {WINDOW_S: level_by_error}
        change_epochs_by_width = {WINDOW_S: change_by_error}
        level_consistency_by_width = {WINDOW_S: level_consistency}
        change_consistency_by_width = {WINDOW_S: change_consistency}
        level_null_by_width = {WINDOW_S: level_null_max}
        change_null_by_width = {WINDOW_S: change_null_max}

        for width in WINDOWS_TO_TEST_S:
            if width == WINDOW_S:
                continue
            windows = epoch_windows_by_width[width]
            level_epochs_by_width[width] = {}
            change_epochs_by_width[width] = {}
            level_maps_by_width[width] = {}
            change_maps_by_width[width] = {}
            level_consistency_by_width[width] = {}
            change_consistency_by_width[width] = {}

            for error_name in ERROR_NAMES:
                level_epochs = np.stack([
                    epoch_correlations(item, error_name, changes=False)
                    for item in windows
                ])
                change_epochs = np.stack([
                    epoch_correlations(item, error_name, changes=True)
                    for item in windows
                ])
                level_map = np.median(level_epochs, axis=0).reshape(shape)
                change_map = np.median(change_epochs, axis=0).reshape(shape)
                level_epochs_by_width[width][error_name] = level_epochs
                change_epochs_by_width[width][error_name] = change_epochs
                level_maps_by_width[width][error_name] = level_map
                change_maps_by_width[width][error_name] = change_map
                level_consistency_by_width[width][error_name] = sign_consistency(
                    level_epochs, level_map
                )
                change_consistency_by_width[width][error_name] = sign_consistency(
                    change_epochs, change_map
                )

            checked_level, _within_level_p, width_level_null = circular_shift_max_t(
                windows, changes=False
            )
            checked_change, _within_change_p, width_change_null = circular_shift_max_t(
                windows, changes=True
            )
            for error_name in ERROR_NAMES:
                np.testing.assert_allclose(
                    checked_level[error_name],
                    level_maps_by_width[width][error_name], atol=1e-12,
                )
                np.testing.assert_allclose(
                    checked_change[error_name],
                    change_maps_by_width[width][error_name], atol=1e-12,
                )
            level_null_by_width[width] = width_level_null
            change_null_by_width[width] = width_change_null

        # Matching permutation rows are combined with a maximum across windows.
        # Shifts are generated independently at each resolution, which is
        # conservative because it weakens cross-resolution dependence.
        global_level_null = np.max(
            np.stack([level_null_by_width[w] for w in WINDOWS_TO_TEST_S]), axis=0
        )
        global_change_null = np.max(
            np.stack([change_null_by_width[w] for w in WINDOWS_TO_TEST_S]), axis=0
        )

        def p_maps_from_global_null(maps_by_width, null_maximum):
            output = {}
            for width in WINDOWS_TO_TEST_S:
                output[width] = {}
                for error_name in ERROR_NAMES:
                    observed = maps_by_width[width][error_name]
                    output[width][error_name] = (
                        1 + np.sum(
                            null_maximum[:, None, None]
                            >= np.abs(observed)[None, :, :],
                            axis=0,
                        )
                    ) / (N_PERMUTATIONS + 1)
            return output

        global_level_p = p_maps_from_global_null(
            level_maps_by_width, global_level_null
        )
        global_change_p = p_maps_from_global_null(
            change_maps_by_width, global_change_null
        )

        level_passes = sum(
            np.sum(global_level_p[w][name] < .05)
            for w in WINDOWS_TO_TEST_S for name in ERROR_NAMES
        )
        change_passes = sum(
            np.sum(global_change_p[w][name] < .05)
            for w in WINDOWS_TO_TEST_S for name in ERROR_NAMES
        )
        total_window_tests = (
            len(WINDOWS_TO_TEST_S) * len(ERROR_NAMES)
            * len(conventional_keys) * channel_ids.size
        )
        print(f'Tested {total_window_tests:,} combinations per question.')
        print(f'Passing global p_FWER < .05 — level: {level_passes}; '
              f'change: {change_passes}')
        print('Global 95% null thresholds — '
              f'level: {np.percentile(global_level_null, 95):.3f}; '
              f'change: {np.percentile(global_change_null, 95):.3f}')
        """
    ),
    code(
        r"""
        # This curve is the best available effect at each resolution, not the
        # trajectory of one fixed electrode. The corrected null threshold tells us
        # how large that optimized envelope must be before it is persuasive.
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
        question_specs = [
            ('Error level', level_maps_by_width, global_level_null),
            ('Error change', change_maps_by_width, global_change_null),
        ]
        for ax, (title, maps, null_maximum) in zip(axes, question_specs):
            for error_name in ERROR_NAMES:
                maxima = [
                    np.max(np.abs(maps[width][error_name]))
                    for width in WINDOWS_TO_TEST_S
                ]
                ax.plot(WINDOWS_TO_TEST_S, maxima, marker='o', lw=2,
                        label=error_name)
            ax.axhline(
                np.percentile(null_maximum, 95), color='black', ls='--', lw=1.3,
                label='global 95% null threshold',
            )
            ax.set(xscale='log', xticks=WINDOWS_TO_TEST_S,
                   xticklabels=[f'{w:g}' for w in WINDOWS_TO_TEST_S],
                   xlabel='window width (s)', title=title)
        axes[0].set_ylabel('largest absolute median epoch rho')
        axes[1].legend(frameon=False, fontsize=8)
        fig.suptitle('Best-looking correlation at each tested time scale')
        plt.tight_layout()
        plt.show()
        """
    ),
    code(
        r"""
        def print_window_search(maps, consistencies, p_maps, title, n=12):
            records = []
            for width in WINDOWS_TO_TEST_S:
                for error_name in ERROR_NAMES:
                    values = maps[width][error_name]
                    for flat_index in range(values.size):
                        band_position, electrode_position = np.unravel_index(
                            flat_index, shape
                        )
                        records.append((
                            abs(values[band_position, electrode_position]),
                            width,
                            error_name,
                            conventional_keys[band_position],
                            int(channel_ids[electrode_position]),
                            values[band_position, electrode_position],
                            consistencies[width][error_name][
                                band_position, electrode_position
                            ],
                            p_maps[width][error_name][band_position, electrode_position],
                        ))
            records.sort(reverse=True, key=lambda row: row[0])
            print(title)
            print(f"{'rank':>4} {'window':>7} {'error':<11} {'band':<12} "
                  f"{'electrode':>9} {'rho':>8} {'sign':>7} {'p_FWER':>9}")
            print('-' * 83)
            for rank, record in enumerate(records[:n], 1):
                _, width, error_name, band, electrode, rho, consistent, p_value = record
                print(f'{rank:4d} {width:6.1f}s {error_name:<11} {band:<12} '
                      f'{electrode:9d} {rho:+8.3f} {consistent:4d}/6 '
                      f'{p_value:9.4f}')
            print()
            return records

        window_level_records = print_window_search(
            level_maps_by_width, level_consistency_by_width, global_level_p,
            'A. Strongest error-level results after searching all windows',
        )
        window_change_records = print_window_search(
            change_maps_by_width, change_consistency_by_width, global_change_p,
            'B. Strongest error-change results after searching all windows',
        )
        """
    ),
    md(
        r"""
        ## How to read the result

        - In the left column, a warm cell means power tends to be higher when the
          corresponding error is more positive. For distance this means larger
          error; for radial it means farther outward; for tangential it means farther
          ahead. A cool cell means the reverse relationship.
        - In the right column, warm means power and the corresponding error tend to
          change in the same direction between adjacent one-second windows.
        - A black circle marks a combination that passed the circular-shift
          family-wise control at 0.05 across all 1,080 error × band × electrode
          combinations. If there are no circles, the honest conclusion is that this
          screen found ranked candidates but no result that survived the conservative
          time-series/multiple-search check.
        - The six epoch-specific relationships matter more than one pooled cloud.
          A candidate with the same sign in five or six epochs is more repeatable
          within FP than one driven by a single epoch.
        - This is **zero-lag association**. Filtering and smoothing use nearby time
          points, so the result cannot establish whether neural activity precedes an
          error, follows it, or reflects correlated movement, attention, fatigue, or
          artifact.
        - Bands overlap and gamma ranges may contain mains harmonics. A useful next
          step is therefore to test a small set of these candidates with lagged,
          movement-controlled models and then replicate them in other participants.

        - The window-sensitivity curve shows whether shorter or longer summaries
          produce larger candidates. The dashed line is the threshold after allowing
          ourselves to search all five resolutions. A peak below that line is an
          interesting scale to revisit, not an empirically validated optimum.

        Distance, radial, and tangential error are all included in the executed
        results above.
        """
    ),
]


notebook = nbformat.v4.new_notebook(
    cells=cells,
    metadata={
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python", "version": "3"},
    },
)

client = NotebookClient(
    notebook,
    timeout=600,
    kernel_name="python3",
    resources={"metadata": {"path": str(ROOT)}},
)
client.execute()
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
nbformat.write(notebook, OUTPUT)
print(f"Wrote executed notebook to {OUTPUT}")
