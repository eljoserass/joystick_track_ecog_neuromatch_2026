"""Build and execute the focused FP cursor/target timing notebook."""

from __future__ import annotations

from pathlib import Path
from textwrap import dedent

import nbformat
from nbclient import NotebookClient


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "notebooks" / "05_cursor_exploration.ipynb"


def md(text: str):
    return nbformat.v4.new_markdown_cell(dedent(text).strip())


def code(text: str):
    return nbformat.v4.new_code_cell(dedent(text).strip())


cells = [
    md(
        r"""
        # Cursor exploration: one six-minute participant

        This notebook focuses only on **FP**, the participant with six complete
        minutes of tracking. It answers five concrete questions:

        1. How fast does the circular target move?
        2. How fast does FP's cursor move?
        3. How long does a complete revolution take for each?
        4. How many ECoG samples occur during one revolution?
        5. What do the target and cursor trajectories look like?

        The important timing detail is that ECoG is sampled at **1,000 Hz**, while
        target and cursor coordinates are repeated for 40 ECoG samples and therefore
        update at **25 Hz**. All movement calculations below use the native 25-Hz
        coordinate stream.
        """
    ),
    code(
        r"""
        from pathlib import Path
        import warnings

        import numpy as np
        from scipy import signal
        from scipy.io import loadmat
        import matplotlib.pyplot as plt

        warnings.filterwarnings('ignore', category=RuntimeWarning)
        plt.style.use('seaborn-v0_8-whitegrid')
        plt.rcParams.update({
            'figure.figsize': (11, 4),
            'font.size': 11,
            'axes.spines.top': False,
            'axes.spines.right': False,
        })

        FS_ECOG = 1000
        BEHAVIOR_HOLD = 40
        FS_BEHAVIOR = FS_ECOG / BEHAVIOR_HOLD

        PROJECT_ROOT = next(
            (p for p in (Path.cwd(), *Path.cwd().parents)
             if (p / 'pyproject.toml').is_file()),
            Path.cwd(),
        )
        DATA_FILE = PROJECT_ROOT / 'data' / 'raw' / 'joystick_track' / 'fp_joystick.mat'
        assert DATA_FILE.is_file(), DATA_FILE
        """
    ),
    md(
        r"""
        ## 1. Identify the six-minute recording and its active epochs

        FP's file contains a little setup/pause time in addition to the task. Long
        runs of normal target steps recover six complete tracking epochs without
        inventing trial labels.
        """
    ),
    code(
        r"""
        fields = [
            'subject', 'electrodes',
            'TargetPosX', 'TargetPosY', 'CursorPosX', 'CursorPosY',
        ]
        mat = loadmat(DATA_FILE, variable_names=fields, squeeze_me=True)
        subject = str(np.asarray(mat['subject']).squeeze()).upper()
        n_channels = int(np.asarray(mat['electrodes']).shape[0])

        raw = {
            name: np.asarray(mat[name]).ravel().astype(float)
            for name in ('TargetPosX', 'TargetPosY', 'CursorPosX', 'CursorPosY')
        }
        n_ecog_samples = raw['TargetPosX'].size
        behavior = {name: values[::BEHAVIOR_HOLD] for name, values in raw.items()}
        tx, ty = behavior['TargetPosX'], behavior['TargetPosY']
        cx, cy = behavior['CursorPosX'], behavior['CursorPosY']

        def contiguous_runs(mask):
            padded = np.r_[False, np.asarray(mask, bool), False]
            changes = np.diff(padded.astype(np.int8))
            return list(zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)))

        target_step = np.hypot(np.diff(tx), np.diff(ty))
        normal_step = (target_step > 100) & (target_step < 2000)
        candidate = np.r_[normal_step, False] | np.r_[False, normal_step]
        epochs = np.asarray(
            [(a, b) for a, b in contiguous_runs(candidate)
             if b - a >= 50 * FS_BEHAVIOR],
            dtype=int,
        )
        active = np.zeros(tx.size, dtype=bool)
        for start, stop in epochs:
            active[start:stop] = True

        print(f'Participant: {subject} ({n_channels} ECoG electrodes)')
        print(f'Full file: {n_ecog_samples:,} ECoG samples/electrode '
              f'= {n_ecog_samples / FS_ECOG:.2f} s '
              f'= {n_ecog_samples / FS_ECOG / 60:.3f} min')
        print(f'Active tracking: {active.sum():,} behavior frames '
              f'= {active.sum() / FS_BEHAVIOR:.2f} s '
              f'= {active.sum() / FS_BEHAVIOR / 60:.2f} min')
        print(f'Complete tracking epochs: {len(epochs)}')
        print('Epoch durations (s):',
              [float(round((b-a) / FS_BEHAVIOR, 2)) for a, b in epochs])
        """
    ),
    code(
        r"""
        fig, ax = plt.subplots(figsize=(12, 2.2))
        full_duration = n_ecog_samples / FS_ECOG
        ax.hlines(0, 0, full_duration, color='0.75', lw=14, label='setup / pause')
        for number, (start, stop) in enumerate(epochs, 1):
            left, right = start / FS_BEHAVIOR, stop / FS_BEHAVIOR
            ax.hlines(0, left, right, color='tab:green', lw=14)
            ax.text((left + right) / 2, 0.04, str(number), ha='center', va='bottom')
        ax.set(xlim=(0, full_duration), ylim=(-.12, .14), yticks=[],
               xlabel='time in the file (s)',
               title='FP: six approximately 60-second tracking epochs')
        ax.legend(handles=[
            plt.Line2D([], [], color='tab:green', lw=8, label='active tracking'),
            plt.Line2D([], [], color='0.75', lw=8, label='setup / pause'),
        ], ncol=2, frameon=False, loc='lower right')
        plt.show()
        """
    ),
    md(
        r"""
        ## 2. Geometry, speed, and complete revolutions

        A least-squares circle fit gives a less biased center than taking coordinate
        medians: every epoch stops part-way through a revolution, so the sampled
        angles are not perfectly balanced.

        Speeds are reported both in raw display-coordinate units and in **target
        radii per second (R/s)**. R/s is easier to interpret because the raw
        coordinates have no physical centimetre calibration. Cursor speed is a
        smoothed derivative at 25 Hz (11-frame Savitzky-Golay window, about 0.44 s).

        A cursor "lap" is the interval between consecutive counter-clockwise
        crossings of the same ray from the fitted circle center. This is an angular
        revolution, not a claim that the irregular cursor retraces an identical path.
        It is also less stable when the cursor passes close to the center; the median
        and interquartile range are therefore more informative than any single lap.
        """
    ),
    code(
        r"""
        # Algebraic least-squares fit: (x-ox)^2 + (y-oy)^2 = R^2.
        fit_x, fit_y = tx[active], ty[active]
        design = np.c_[2 * fit_x, 2 * fit_y, np.ones(fit_x.size)]
        rhs = fit_x**2 + fit_y**2
        center_x, center_y, offset = np.linalg.lstsq(design, rhs, rcond=None)[0]
        radius = np.sqrt(offset + center_x**2 + center_y**2)

        target_speeds = []
        cursor_speeds = np.full(tx.size, np.nan)
        target_omegas = []

        target_laps_by_epoch = []
        cursor_laps_by_epoch = []

        def smooth_velocity(values):
            return signal.savgol_filter(
                values / radius, window_length=11, polyorder=2,
                deriv=1, delta=1 / FS_BEHAVIOR, mode='interp',
            )

        def ray_crossing_times(unwrapped_phase):
            # Times of positive-going crossings of phase = 2*pi*k.
            first_level = int(np.ceil(unwrapped_phase[0] / (2*np.pi)))
            last_level = int(np.floor(unwrapped_phase[-1] / (2*np.pi)))
            times = []
            for k in range(first_level, last_level + 1):
                level = 2 * np.pi * k
                hits = np.flatnonzero(
                    (unwrapped_phase[:-1] < level) &
                    (unwrapped_phase[1:] >= level)
                )
                if hits.size:
                    i = int(hits[0])
                    fraction = ((level - unwrapped_phase[i]) /
                                (unwrapped_phase[i+1] - unwrapped_phase[i]))
                    times.append((i + fraction) / FS_BEHAVIOR)
            return np.asarray(times)

        for start, stop in epochs:
            # Target step speed and angular speed use intervals, never pause jumps.
            dx, dy = np.diff(tx[start:stop]), np.diff(ty[start:stop])
            target_speeds.extend(np.hypot(dx, dy) * FS_BEHAVIOR / radius)
            target_phase = np.unwrap(np.arctan2(
                ty[start:stop] - center_y, tx[start:stop] - center_x,
            ))
            target_omegas.extend(np.diff(target_phase) * FS_BEHAVIOR)

            vx = smooth_velocity(cx[start:stop])
            vy = smooth_velocity(cy[start:stop])
            cursor_speeds[start:stop] = np.hypot(vx, vy)

            # Smooth only for robust crossing times; the plotted trajectory stays raw.
            cursor_phase = np.unwrap(np.arctan2(
                cy[start:stop] - center_y, cx[start:stop] - center_x,
            ))
            cursor_phase_smooth = signal.savgol_filter(
                cursor_phase, 11, 2, mode='interp'
            )
            target_laps_by_epoch.append(np.diff(ray_crossing_times(target_phase)))
            cursor_laps_by_epoch.append(np.diff(ray_crossing_times(cursor_phase_smooth)))

        target_speeds = np.asarray(target_speeds)
        target_omegas = np.asarray(target_omegas)
        target_laps = np.concatenate(target_laps_by_epoch)
        cursor_laps = np.concatenate(cursor_laps_by_epoch)
        active_cursor_speeds = cursor_speeds[active]

        print(f'Fitted target center: ({center_x:.2f}, {center_y:.2f}) coordinate units')
        print(f'Fitted target radius R: {radius:.2f} coordinate units')
        print(f'Target angular speed (median): {np.median(target_omegas):.4f} rad/s')
        print(f'Target path speed (median): {np.median(target_speeds):.4f} R/s '
              f'= {np.median(target_speeds)*radius:,.0f} coordinate units/s')
        print(f'Cursor path speed (median): {np.median(active_cursor_speeds):.3f} R/s '
              f'= {np.median(active_cursor_speeds)*radius:,.0f} coordinate units/s')
        print(f'Cursor speed IQR: {np.percentile(active_cursor_speeds, 25):.3f}–'
              f'{np.percentile(active_cursor_speeds, 75):.3f} R/s')
        print()
        print(f'Target full-circle time: {np.median(target_laps):.3f} s '
              f'(n={target_laps.size} fully observed ray-to-ray laps)')
        print(f'Cursor full-circle time: median {np.median(cursor_laps):.3f} s; '
              f'IQR {np.percentile(cursor_laps,25):.3f}–'
              f'{np.percentile(cursor_laps,75):.3f} s '
              f'(n={cursor_laps.size})')
        """
    ),
    md(
        r"""
        ### Why cursor path speed and cursor lap time are not exact inverses

        The target moves on one fixed circle, so linear speed, angular speed, and lap
        time are almost interchangeable. The cursor also moves inward/outward,
        pauses, accelerates, and sometimes briefly reverses. Its instantaneous path
        speed therefore measures all 2-D motion, while lap time measures net angular
        progress around the center.
        """
    ),
    code(
        r"""
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))

        start, stop = epochs[0]
        show = slice(start, min(stop, start + int(20 * FS_BEHAVIOR)))
        t = (np.arange(show.start, show.stop) - show.start) / FS_BEHAVIOR
        axes[0].plot(t, cursor_speeds[show], color='tab:blue', lw=1,
                     label='cursor')
        axes[0].axhline(np.median(target_speeds), color='tab:green', lw=2,
                        label='target')
        axes[0].set(xlabel='seconds from epoch 1 start', ylabel='path speed (R/s)',
                    title='Instantaneous path speed: first 20 seconds')
        axes[0].legend(frameon=False)

        for epoch_number, laps in enumerate(cursor_laps_by_epoch, 1):
            if laps.size:
                spread = np.linspace(-.16, .16, laps.size)
                axes[1].scatter(epoch_number + spread, laps, s=28,
                                color='tab:blue', alpha=.8)
        axes[1].axhline(np.median(target_laps), color='tab:green', lw=2,
                        label=f'target = {np.median(target_laps):.3f} s')
        axes[1].axhline(np.median(cursor_laps), color='tab:blue', ls='--', lw=1.5,
                        label=f'cursor median = {np.median(cursor_laps):.3f} s')
        axes[1].set(xticks=np.arange(1, len(epochs)+1), xlabel='tracking epoch',
                    ylabel='complete angular-lap time (s)',
                    title='Cursor revolution times vary from lap to lap')
        axes[1].legend(frameon=False, fontsize=9)
        plt.tight_layout()
        plt.show()
        """
    ),
    md(
        r"""
        ## 3. ECoG samples during a revolution

        "ECoG samples" can mean either synchronized time samples **per electrode** or
        every scalar voltage value across the 60-electrode grid. Both are shown. The
        values use the median lap time, so the cursor count is a representative count,
        not a fixed constant.
        """
    ),
    code(
        r"""
        target_lap_s = float(np.median(target_laps))
        cursor_lap_s = float(np.median(cursor_laps))

        def sampling_row(label, seconds):
            ecog_per_channel = int(round(seconds * FS_ECOG))
            behavior_frames = seconds * FS_BEHAVIOR
            return label, seconds, behavior_frames, ecog_per_channel, ecog_per_channel*n_channels

        rows = [
            sampling_row('Target lap', target_lap_s),
            sampling_row('Cursor lap (median)', cursor_lap_s),
        ]
        print(f"{'interval':<22} {'seconds':>9} {'25-Hz frames':>14} "
              f"{'ECoG/electrode':>16} {'all 60 electrodes':>19}")
        for label, seconds, frames, per_channel, all_channels in rows:
            print(f'{label:<22} {seconds:9.3f} {frames:14.1f} '
                  f'{per_channel:16,d} {all_channels:19,d}')

        active_ecog_per_channel = int(active.sum() * BEHAVIOR_HOLD)
        print('\nAcross all six active minutes:')
        print(f'  {active_ecog_per_channel:,} ECoG time samples per electrode')
        print(f'  {active_ecog_per_channel*n_channels:,} scalar voltage values '
              f'across {n_channels} electrodes')
        """
    ),
    md(
        r"""
        ## 4. What the trajectories look like

        Coordinates below are centered on the fitted target circle and divided by
        its radius. The green path is therefore a unit circle. Blue is FP's cursor.
        Each panel is one complete approximately 60-second tracking epoch.
        """
    ),
    code(
        r"""
        fig, axes = plt.subplots(2, 3, figsize=(12, 8), sharex=True, sharey=True)
        for epoch_number, (ax, (start, stop)) in enumerate(zip(axes.ravel(), epochs), 1):
            target_x_R = (tx[start:stop] - center_x) / radius
            target_y_R = (ty[start:stop] - center_y) / radius
            cursor_x_R = (cx[start:stop] - center_x) / radius
            cursor_y_R = (cy[start:stop] - center_y) / radius
            ax.plot(target_x_R, target_y_R, color='tab:green', lw=2,
                    alpha=.8, label='target')
            ax.plot(cursor_x_R, cursor_y_R, color='tab:blue', lw=.8,
                    alpha=.65, label='cursor')
            ax.scatter(cursor_x_R[0], cursor_y_R[0], color='black', s=18,
                       zorder=3, label='cursor start')
            ax.axhline(0, color='.8', lw=.6)
            ax.axvline(0, color='.8', lw=.6)
            ax.set(title=f'epoch {epoch_number}', aspect='equal',
                   xlim=(-1.8, 1.8), ylim=(-1.8, 1.8))
        axes[0,0].legend(frameon=False, fontsize=9, loc='upper right')
        fig.supxlabel('x position (target radii)')
        fig.supylabel('y position (target radii)')
        fig.suptitle('FP repeatedly follows a fixed circular target', y=.98)
        plt.tight_layout()
        # fig.savefig(PROJECT_ROOT / 'fp_trajectories.png', dpi=300, bbox_inches='tight')  # uncomment to save
        plt.show()
        """
    ),
    code(
        r"""
        # Signed geometry relative to the target at each frame.
        radial_x = tx - center_x
        radial_y = ty - center_y
        norm = np.maximum(np.hypot(radial_x, radial_y), 1e-12)
        radial_x, radial_y = radial_x / norm, radial_y / norm
        tangent_x, tangent_y = -radial_y, radial_x  # counter-clockwise tangent
        cursor_minus_target_x = cx - tx
        cursor_minus_target_y = cy - ty

        radial_error = (cursor_minus_target_x*radial_x +
                        cursor_minus_target_y*radial_y) / radius
        tangential_error = (cursor_minus_target_x*tangent_x +
                            cursor_minus_target_y*tangent_y) / radius
        distance_error = np.hypot(cursor_minus_target_x,
                                  cursor_minus_target_y) / radius
        edge = ((cx == 0) | (cx >= 32766) | (cy == 0) | (cy >= 32766))
        usable = active & ~edge

        print(f'Cursor at display edge/saturation: {100*edge[active].mean():.1f}% '
              f'of active frames')
        print(f'Cursor behind the target: {100*np.mean(tangential_error[usable] < 0):.1f}% '
              f'of edge-free active frames')
        print(f'Cursor radially inside the target: '
              f'{100*np.mean(radial_error[usable] < 0):.1f}%')
        print(f'Median cursor-target distance: {np.median(distance_error[usable]):.3f} R')
        print()
        print(f"{'epoch':>5} {'median error (R)':>18} {'median cursor speed (R/s)':>27}")
        epoch_error_medians = []
        for epoch_number, (start, stop) in enumerate(epochs, 1):
            epoch_use = np.zeros(tx.size, bool)
            epoch_use[start:stop] = True
            epoch_use &= ~edge
            error_median = np.median(distance_error[epoch_use])
            speed_median = np.median(cursor_speeds[epoch_use])
            epoch_error_medians.append(error_median)
            print(f'{epoch_number:5d} {error_median:18.3f} {speed_median:27.3f}')
        """
    ),
    md(
        r"""
        ## 5. Distance, radial, and tangential error

        Let \(\Delta = \mathrm{cursor}-\mathrm{target}\), \(\hat r\) point outward
        from the circle center through the target, and \(\hat t\) point along the
        counter-clockwise target motion. All three errors are divided by target
        radius \(R\):

        \[
        e_{distance}=\frac{\lVert\Delta\rVert}{R},\qquad
        e_{radial}=\frac{\Delta\cdot\hat r}{R},\qquad
        e_{tangential}=\frac{\Delta\cdot\hat t}{R}.
        \]

        - **Distance error** is always non-negative: 0 means cursor and target agree.
        - **Radial error:** negative means inward/inside; positive means outward.
        - **Tangential error:** negative means behind; positive means ahead.

        Because the radial and tangential axes are perpendicular,
        \(e_{distance}=\sqrt{e_{radial}^2+e_{tangential}^2}\). The dashed circles in
        the first plot are therefore constant-distance contours.
        """
    ),
    code(
        r"""
        fig, ax = plt.subplots(figsize=(7, 6))
        hb = ax.hexbin(
            radial_error[usable], tangential_error[usable],
            gridsize=55, bins='log', mincnt=1, cmap='viridis',
        )
        for level in (0.5, 1.0, 1.5):
            ring = plt.Circle((0, 0), level, fill=False, color='white',
                              lw=1, ls='--', alpha=.85)
            ax.add_patch(ring)
            ax.text(level/np.sqrt(2), level/np.sqrt(2), f'{level:g} R',
                    color='white', fontsize=9, ha='left', va='bottom')
        ax.axhline(0, color='white', lw=.7)
        ax.axvline(0, color='white', lw=.7)
        ax.set(
            xlabel='radial error (R): negative = inside, positive = outside',
            ylabel='tangential error (R): negative = behind, positive = ahead',
            title='FP error geometry during edge-free active tracking',
            aspect='equal', xlim=(-1.8, 1.8), ylim=(-1.8, 1.8),
        )
        fig.colorbar(hb, ax=ax, label='log10 sample count per hexagon')
        plt.tight_layout()
        # fig.savefig(PROJECT_ROOT / 'fp_error_geometry.png', dpi=300, bbox_inches='tight')  # uncomment to save
        plt.show()
        """
    ),
    md(
        r"""
        ### How the three errors evolve over time

        This uses the same **error-through-time + error-distribution** layout as the
        initial ECoG exploration, now expanded to one row for each error. The time
        traces are the native 25-Hz measurements. Thicker dots/lines are medians in
        non-overlapping 10-second windows, calculated separately within each tracking
        epoch so that no window crosses a pause. Edge/saturation frames are omitted.

        To export the figure, remove the leading `#` from the `fig.savefig(...)` line
        immediately before `plt.show()` in the code cell.
        """
    ),
    code(
        r"""
        time_s = np.arange(tx.size) / FS_BEHAVIOR
        error_series = [
            ('distance error', distance_error, 'tab:purple', False),
            ('radial error', radial_error, 'tab:orange', True),
            ('tangential error', tangential_error, 'tab:blue', True),
        ]

        fig, axes = plt.subplots(
            3, 2, figsize=(15, 10),
            gridspec_kw={'width_ratios': [3.4, 1]},
        )
        window_frames = int(10 * FS_BEHAVIOR)

        for row, (label, values, color, signed) in enumerate(error_series):
            ax = axes[row, 0]
            shown = np.where(usable, values, np.nan)
            ax.plot(time_s, shown, color=color, lw=.6, alpha=.48,
                    label='native 25-Hz error')

            # Plot each epoch separately so lines do not bridge pauses.
            for epoch_number, (start, stop) in enumerate(epochs, 1):
                centers, medians = [], []
                for left in range(start, stop, window_frames):
                    right = min(left + window_frames, stop)
                    keep = usable[left:right]
                    if keep.sum() < window_frames / 2:
                        continue
                    centers.append((left + right - 1) / 2 / FS_BEHAVIOR)
                    medians.append(np.median(values[left:right][keep]))
                ax.plot(centers, medians, color=color, lw=2.2, marker='o', ms=4,
                        label='10-s median' if epoch_number == 1 else None)

            if signed:
                ax.axhline(0, color='black', lw=.8, ls='--')
            else:
                p75 = np.percentile(values[usable], 75)
                ax.axhline(p75, color='tab:red', lw=1, ls='--',
                           label=f'75th percentile = {p75:.2f} R')
            for start, stop in epochs:
                ax.axvline(start / FS_BEHAVIOR, color='.75', lw=.55, ls=':')
            ax.set(ylabel='error (R)', title=f'{label.capitalize()} through time',
                   xlim=(0, n_ecog_samples / FS_ECOG))
            ax.legend(frameon=False, loc='upper right', ncol=3, fontsize=8)

            hist_ax = axes[row, 1]
            histogram_values = values[usable]
            hist_ax.hist(histogram_values, bins=70, density=True,
                         color=color, alpha=.78)
            median = np.median(histogram_values)
            hist_ax.axvline(median, color='black', lw=1.4,
                            label=f'median = {median:+.2f} R')
            if signed:
                hist_ax.axvline(0, color='black', lw=.8, ls='--')
            hist_ax.set(title=f'{label.capitalize()} distribution',
                        xlabel='error (R)', ylabel='density')
            hist_ax.legend(frameon=False, fontsize=8)

        for ax in axes[:-1, 0]:
            ax.tick_params(labelbottom=False)
        axes[-1, 0].set_xlabel('time in the full FP recording (s)')
        fig.suptitle('FP distance, radial, and tangential errors through time', y=.995)
        plt.tight_layout()
        # fig.savefig(PROJECT_ROOT / 'fp_errors_over_time.png', dpi=300, bbox_inches='tight')  # uncomment to save/download
        plt.show()
        """
    ),
    md(
        r"""
        ## Take-home interpretation

        - **Target:** an almost perfect circle with radius about 14,000 coordinate
          units, moving counter-clockwise at about 1 rad/s and 1 R/s. One revolution
          takes about **6.283 s**.
        - **Participant FP:** median cursor path speed is about **0.95 R/s**, but it
          fluctuates substantially. A complete angular revolution has a median of
          about **6.19 s**, with an interquartile range of roughly **5.63–6.59 s**.
        - **Sampling:** one target revolution contains about **6,283 raw ECoG time
          samples per electrode** (about 377,000 scalar values across 60 electrodes).
          A median cursor revolution contains about **6,186 per electrode**.
        - **Trajectory strategy:** FP does not trace the unit circle exactly. The
          cursor is usually behind the target and displaced inward, with large
          lap-to-lap and epoch-to-epoch variation. Median tracking error becomes much
          smaller in the later epochs, but that alone should be called a time-on-task
          change rather than proven learning.

        Finally, cursor speed here is **on-screen cursor speed**, not physical hand
        speed in cm/s: the dataset contains display coordinates but no calibration
        from coordinate units to centimetres.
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
