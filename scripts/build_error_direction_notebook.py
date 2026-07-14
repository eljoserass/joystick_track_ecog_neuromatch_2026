"""Build the working notebook for error, direction, and overlap hypotheses.

The notebook deliberately consumes the small precomputed JSON/CSV summaries.
It does not rerun signal processing or fit models, so the statistical pipeline
and the reporting layer remain separate and auditable.
"""

from __future__ import annotations

import json
from pathlib import Path
from textwrap import dedent


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "notebooks" / "03_error_direction_hypothesis.ipynb"


def markdown(text: str) -> dict[str, object]:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": dedent(text).strip().splitlines(keepends=True),
    }


def code(text: str) -> dict[str, object]:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": dedent(text).strip().splitlines(keepends=True),
    }


cells = [
    markdown(
        r"""
        # Working record: error distance, movement direction, and shared ECoG information

        **Status:** exploratory, participant-specific analysis record. This is not a
        polished abstract and not a confirmatory population analysis.

        This notebook reads the precomputed results in
        `results/analysis/encoding_summary.json`, `encoding_summary.csv`, and
        `encoding_electrodes.csv`. It does not refit a model and it does not hard-code
        a favorable conclusion. If the result schema is incomplete or stale, the
        relevant section stops with a visible warning instead of substituting an
        estimate.

        ## Questions and directional hypotheses

        1. **Distance/error:** after accounting for cursor velocity and direction,
           target phase, and time within an epoch, does band power improve prediction
           of normalized cursor–target distance?
        2. **Direction:** after accounting for the direction expected from the
           circular target path, cursor speed, error geometry, and time, does band
           power improve prediction of the cursor's movement direction?
        3. **Relationship:** do participant × band comparisons with more incremental
           direction information also have more incremental distance information?
           Within a participant and band, do electrodes with stronger direction
           scores also show larger residual error associations?

        The operational signal for Questions 1–2 is held-out
        `ΔR² = R²(neural model) - R²(baseline model)`. Positive values are compatible
        with incremental information. Negative values mean that the larger neural
        model generalized worse on held-out epochs. Neither sign establishes a causal
        error-monitoring or motor-command mechanism.
        """
    ),
    code(
        r"""
        from pathlib import Path
        from datetime import datetime, timezone
        import csv
        import hashlib
        import json
        import sys

        import numpy as np
        import matplotlib.pyplot as plt
        from scipy import stats
        from IPython.display import Markdown, display

        PROJECT_ROOT = next(
            (candidate for candidate in (Path.cwd(), *Path.cwd().parents)
             if (candidate / 'pyproject.toml').is_file()),
            Path.cwd(),
        )
        if str(PROJECT_ROOT) not in sys.path:
            sys.path.insert(0, str(PROJECT_ROOT))

        from joystick_replay.config import BANDS, SUBJECT_INFO

        RESULT_DIR = PROJECT_ROOT / 'results' / 'analysis'
        JSON_PATH = RESULT_DIR / 'encoding_summary.json'
        CSV_PATH = RESULT_DIR / 'encoding_summary.csv'
        ELECTRODE_CSV_PATH = RESULT_DIR / 'encoding_electrodes.csv'
        assert JSON_PATH.is_file(), f'Missing {JSON_PATH}. Run scripts/precompute_analysis.py.'
        assert CSV_PATH.is_file(), f'Missing {CSV_PATH}. Run scripts/precompute_analysis.py.'
        assert ELECTRODE_CSV_PATH.is_file(), (
            f'Missing {ELECTRODE_CSV_PATH}. Run scripts/precompute_analysis.py.'
        )

        summary = json.loads(JSON_PATH.read_text(encoding='utf-8'))
        with CSV_PATH.open(newline='', encoding='utf-8') as stream:
            csv_rows = list(csv.DictReader(stream))
        with ELECTRODE_CSV_PATH.open(newline='', encoding='utf-8') as stream:
            electrode_csv_rows = list(csv.DictReader(stream))

        assert isinstance(summary, dict) and summary, 'Summary JSON must be a non-empty object.'
        SUBJECTS = tuple(subject for subject in SUBJECT_INFO if subject in summary)
        assert SUBJECTS, 'No known participants were found in the summary.'
        FOCUS_BANDS = tuple(
            band for band in ('theta', 'beta', 'low_gamma', 'high_gamma')
            if all(band in summary[s].get('error_models', {}) for s in SUBJECTS)
        )
        ALL_BANDS = tuple(
            band for band in BANDS
            if all(band in summary[s].get('error_models', {}) for s in SUBJECTS)
        )

        def sha256(path):
            digest = hashlib.sha256()
            with path.open('rb') as stream:
                for block in iter(lambda: stream.read(1 << 20), b''):
                    digest.update(block)
            return digest.hexdigest()

        def modified_utc(path):
            return datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat()

        plt.rcParams.update({
            'figure.dpi': 120,
            'savefig.dpi': 200,
            'font.size': 10,
            'axes.titlesize': 11,
            'axes.labelsize': 10,
            'axes.spines.top': False,
            'axes.spines.right': False,
            'axes.grid': True,
            'grid.alpha': 0.20,
            'legend.frameon': False,
        })

        print('Project root:', PROJECT_ROOT)
        print('JSON:', JSON_PATH.relative_to(PROJECT_ROOT), modified_utc(JSON_PATH))
        print('       sha256', sha256(JSON_PATH))
        print('CSV: ', CSV_PATH.relative_to(PROJECT_ROOT), modified_utc(CSV_PATH))
        print('       sha256', sha256(CSV_PATH))
        print('Electrode CSV:', ELECTRODE_CSV_PATH.relative_to(PROJECT_ROOT),
              modified_utc(ELECTRODE_CSV_PATH))
        print('       sha256', sha256(ELECTRODE_CSV_PATH))
        print('Participants:', SUBJECTS)
        print('JSON sections:', {s: sorted(summary[s]) for s in SUBJECTS})
        print('Focus bands:', FOCUS_BANDS)
        """
    ),
    markdown(
        r"""
        ## Measurements and model contrasts

        For target position $t=(x_t,y_t)$, cursor position $c=(x_c,y_c)$, and
        fitted target-path radius $R$, the distance outcome is

        $$d = \frac{\lVert t-c\rVert}{R}. $$

        The radial and tangential controls retain information discarded by this
        non-negative scalar. With $\hat r$ pointing outward from the circle center
        through the target and $\hat q=(-\hat r_y,\hat r_x)$ pointing along the
        counter-clockwise tangent,

        $$e_r = \frac{(c-t)\cdot\hat r}{R}, \qquad
          e_q = \frac{(c-t)\cdot\hat q}{R}. $$

        Thus positive radial error means outside, while negative means inside;
        positive tangential error means ahead, while negative means behind. Distance
        can therefore be large because of ordinary pursuit lag or cutting inside,
        not only because of an unexpected mistake.

        Direction is represented without an angle discontinuity. For mean windowed
        cursor velocity $v=(v_x,v_y)$,

        $$u = \frac{v}{\lVert v\rVert}=(\cos\theta,\sin\theta).$$

        Windows with zero velocity have undefined direction and are excluded. The
        expected counter-clockwise tangent from target phase is already in the
        direction baseline. Incremental neural performance therefore asks about
        deviations beyond the highly predictable circular trajectory, not whether
        cortex contains any movement information at all.

        | Outcome | Baseline controls | Neural comparison |
        |---|---|---|
        | Distance $d$ | cursor $v_x$, $v_y$, speed, heading sine/cosine, target-phase sine/cosine, epoch progress | baseline + every retained electrode from one band |
        | Direction $(\cos\theta,\sin\theta)$ | expected tangent sine/cosine, speed, distance, radial error, tangential error, epoch progress | baseline + every retained electrode from one band |
        | Velocity $(v_x,v_y)$ | distance, radial/tangential error, target phase, epoch progress | secondary diagnostic retained for comparison |

        For a held-out epoch $g$, $R^2_g=1-\mathrm{SSE}_g/\mathrm{SST}_g$.
        The pooled score sums SSE and within-epoch-centered SST across held-out
        epochs before taking their ratio. Multi-output direction and velocity scores
        sum squared error over both vector components.
        """
    ),
    code(
        r"""
        def as_float(value):
            if value in (None, ''):
                return np.nan
            try:
                return float(value)
            except (TypeError, ValueError):
                return np.nan

        def model(subject, section, band):
            value = summary.get(subject, {}).get(section, {}).get(band)
            return value if isinstance(value, dict) else None

        def metric(subject, section, band, name):
            item = model(subject, section, band)
            return as_float(item.get(name)) if item else np.nan

        def band_label(band):
            return str(BANDS.get(band, {}).get('label', band)).replace(' · ', '\n')

        def markdown_table(headers, rows, align=None):
            align = align or ['---'] * len(headers)
            lines = [
                '| ' + ' | '.join(headers) + ' |',
                '| ' + ' | '.join(align) + ' |',
            ]
            lines.extend('| ' + ' | '.join(map(str, row)) + ' |' for row in rows)
            display(Markdown('\n'.join(lines)))

        # CSV is the compact audit table; JSON is authoritative for folds, lags,
        # and per-electrode records. Check shared values rather than assuming both
        # files came from the same run.
        csv_index = {(row['subject'], row['band']): row for row in csv_rows}
        mismatches = []
        for subject in SUBJECTS:
            for band, item in summary[subject].get('error_models', {}).items():
                row = csv_index.get((subject, band))
                if row is None:
                    mismatches.append((subject, band, 'missing CSV row'))
                    continue
                if not np.isclose(as_float(row.get('error_delta_r2')),
                                  as_float(item.get('delta_r2')), equal_nan=True):
                    mismatches.append((subject, band, 'error ΔR² differs'))
                direction = model(subject, 'direction_models', band)
                if direction and 'direction_delta_r2' in row:
                    if not np.isclose(as_float(row.get('direction_delta_r2')),
                                      as_float(direction.get('delta_r2')), equal_nan=True):
                        mismatches.append((subject, band, 'direction ΔR² differs'))

        electrode_csv_index = {
            (row['subject'], row['band'], int(row['channel_id'])): row
            for row in electrode_csv_rows
        }
        for subject in SUBJECTS:
            for band, error_map in summary[subject].get('error_localization', {}).items():
                direction_map = summary[subject].get('direction_localization', {}).get(band, {})
                direction_by_id = {
                    int(row['channel_id']): row for row in direction_map.get('channels', [])
                }
                for error_channel in error_map.get('channels', []):
                    channel_id = int(error_channel['channel_id'])
                    row = electrode_csv_index.get((subject, band, channel_id))
                    direction_channel = direction_by_id.get(channel_id)
                    if row is None or direction_channel is None:
                        mismatches.append((subject, band, f'E{channel_id} missing electrode row'))
                        continue
                    if not np.isclose(as_float(row.get('error_delta_r2')),
                                      as_float(error_channel.get('delta_r2')), equal_nan=True):
                        mismatches.append((subject, band, f'E{channel_id} error score differs'))
                    if not np.isclose(as_float(row.get('direction_delta_r2')),
                                      as_float(direction_channel.get('delta_r2')), equal_nan=True):
                        mismatches.append((subject, band, f'E{channel_id} direction score differs'))
        assert not mismatches, f'JSON/CSV provenance mismatch: {mismatches[:5]}'
        print(f'Cross-file audit passed: {len(csv_rows)} band rows and '
              f'{len(electrode_csv_rows)} electrode rows match the JSON.')

        overview = []
        for subject in SUBJECTS:
            first_band = next(iter(summary[subject]['error_models']))
            item = summary[subject]['error_models'][first_band]
            config = summary[subject].get('config', {})
            info = SUBJECT_INFO.get(subject, {})
            overview.append([
                subject,
                info.get('grid', 'not recorded'),
                item.get('n_windows', 'NA'),
                item.get('n_epochs', 'NA'),
                f"{as_float(config.get('window_s')):.2f}",
                f"{as_float(config.get('trim_s')):.1f}",
            ])
        markdown_table(
            ['Participant', 'Clinical grid coverage', 'Windows', 'Held-out epochs',
             'Window (s)', 'Edge trim (s)'],
            overview,
            ['---', '---', '---:', '---:', '---:', '---:'],
        )

        direction_ready = all(
            summary[s].get('direction_models') for s in SUBJECTS
        )
        localization_ready = all(
            summary[s].get('direction_localization') for s in SUBJECTS
        )
        error_localization_ready = all(
            summary[s].get('error_localization') for s in SUBJECTS
        )
        overlap_ready = all(
            summary[s].get('error_direction_overlap') for s in SUBJECTS
        )
        print('Direction model results available:', direction_ready)
        print('Per-electrode direction results available:', localization_ready)
        print('Per-electrode error results available:', error_localization_ready)
        print('Error/direction overlap results available:', overlap_ready)
        if direction_ready:
            tasks = {
                summary[s]['direction_models'][band].get('task')
                for s in SUBJECTS
                for band in summary[s]['direction_models']
            }
            assert tasks == {'direction_from_task_error_geometry'}, (
                'Direction task definition changed; review methods before interpreting: '
                f'{tasks}'
            )
        if not direction_ready:
            display(Markdown(
                '> **Schema check stopped the direction analysis.** The loaded JSON '
                'has no complete `direction_models` section. Re-run '
                '`python scripts/precompute_analysis.py` with the current analysis code, '
                'then execute this notebook again. Distance results below remain real; '
                'no direction values are imputed.'
            ))
        """
    ),
    markdown(
        r"""
        ## Validation design and controls actually used

        - Behavior is handled at its native 25 Hz update rate. Features are averaged
          in non-overlapping 0.4-second windows.
        - Windows never cross recovered tracking-epoch boundaries. The first and
          last second of each epoch, cursor-edge windows, and non-finite windows are
          removed.
        - Grossly flat/noisy channels are excluded before common-average referencing.
          Band features are smooth Hilbert log-power envelopes, robust-z-scored within
          participant using active tracking. Spectral processing is at 500 Hz so the
          acquisition's bands through 190 Hz remain below Nyquist; the envelopes are
          aligned to the 25-Hz behavior clock before window averaging. This is not the
          source paper's autoregressive spectral-amplitude implementation.
        - Each outer split leaves out one complete tracking epoch. Scaling and model
          fitting use only the other epochs.
        - Ridge strength is chosen inside the training data. Inner folds are complete
          remaining epochs when possible; with only one training epoch, contiguous
          approximately revolution-sized chunks are used as a tuning fallback.
        - The all-electrode model enters every retained channel from one band under
          ridge regularization. It does not choose the best electrode on the full
          dataset before testing.
        - The one-electrode direction scores separately fit baseline + one electrode
          with the same outer epoch split. Their maximum is an exploratory map label,
          not an independently tested localization.

        This design reduces temporal leakage, but does not turn four heterogeneous
        clinical recordings into a population sample. Fold scores within one person
        are repeated measurements, not independent participants.
        """
    ),
    code(
        r"""
        # Main comparison: theta and beta are given the same status and visual weight
        # as low/high gamma. Velocity is shown as a secondary diagnostic.
        sections = [
            ('error_models', 'Distance beyond movement controls'),
            ('direction_models', 'Direction beyond geometry controls'),
            ('kinematic_models', 'Velocity beyond error controls\n(secondary)'),
        ]
        available_sections = [
            (section, title) for section, title in sections
            if any(summary[s].get(section) for s in SUBJECTS)
        ]
        colors = dict(zip(SUBJECTS, ('#1b9e77', '#d95f02', '#7570b3', '#e7298a')))
        markers = dict(zip(SUBJECTS, ('o', 's', '^', 'D')))

        fig, axes = plt.subplots(
            1, len(available_sections),
            figsize=(4.5 * len(available_sections), 4.0),
            squeeze=False,
        )
        x = np.arange(len(FOCUS_BANDS))
        for ax, (section, title) in zip(axes[0], available_sections):
            plotted = []
            for subject_index, subject in enumerate(SUBJECTS):
                values = [metric(subject, section, band, 'delta_r2')
                          for band in FOCUS_BANDS]
                plotted.extend(value for value in values if np.isfinite(value))
                offset = (subject_index - (len(SUBJECTS) - 1) / 2) * 0.055
                ax.scatter(x + offset, values, marker=markers[subject], s=42,
                           color=colors[subject], label=subject, zorder=3)
            ax.axhline(0, color='black', lw=0.9)
            ax.set_xticks(x, [band_label(band) for band in FOCUS_BANDS])
            ax.set_ylabel('held-out ΔR²')
            ax.set_title(title)
            if plotted and max(abs(value) for value in plotted) > 0.5:
                ax.set_yscale('symlog', linthresh=0.05, linscale=0.8)
                ax.text(0.98, 0.03, 'symlog y-axis', transform=ax.transAxes,
                        ha='right', va='bottom', fontsize=8, color='0.35')
        axes[0, 0].legend(title='Participant', ncol=2, loc='best')
        fig.suptitle('Incremental band-power information by participant', y=1.02,
                     fontsize=12, fontweight='bold')
        fig.tight_layout()
        plt.show()
        """
    ),
    code(
        r"""
        # Numeric companion to the main figure. Values are read directly from JSON.
        table_rows = []
        for subject in SUBJECTS:
            for band in FOCUS_BANDS:
                error = model(subject, 'error_models', band)
                direction = model(subject, 'direction_models', band)
                table_rows.append([
                    subject,
                    BANDS[band]['label'],
                    f"{as_float(error.get('baseline_r2')):+.3f}" if error else 'NA',
                    f"{as_float(error.get('neural_r2')):+.3f}" if error else 'NA',
                    f"{as_float(error.get('delta_r2')):+.3f}" if error else 'NA',
                    f"{as_float(direction.get('baseline_r2')):+.3f}" if direction else 'NA',
                    f"{as_float(direction.get('neural_r2')):+.3f}" if direction else 'NA',
                    f"{as_float(direction.get('delta_r2')):+.3f}" if direction else 'NA',
                ])
        markdown_table(
            ['Participant', 'Band', 'Error baseline R²', 'Error + neural R²',
             'Error ΔR²', 'Direction baseline R²', 'Direction + neural R²',
             'Direction ΔR²'],
            table_rows,
            ['---', '---', '---:', '---:', '---:', '---:', '---:', '---:'],
        )
        """
    ),
    markdown(
        r"""
        ### Reading negative and unstable scores

        Cross-validated $R^2$ can be negative: the prediction can be worse than using
        the held-out epoch mean. A positive `ΔR²` on top of a negative baseline says
        that the larger model was less bad; it does not by itself demonstrate useful
        decoding. Conversely, a negative neural `ΔR²` does not prove absence of a
        neural representation—it can reflect low signal-to-noise ratio, mismatched
        coverage, regularization, nonstationarity, or an inappropriate feature model.

        Pooled scores can also hide disagreement across epochs. The next display
        reports the fraction of completely held-out epochs with positive `ΔR²`.
        """
    ),
    code(
        r"""
        stability_sections = [
            (section, title) for section, title in (
                ('error_models', 'Distance'), ('direction_models', 'Direction')
            ) if any(summary[s].get(section) for s in SUBJECTS)
        ]
        fig, axes = plt.subplots(
            1, len(stability_sections),
            figsize=(6.4 * len(stability_sections), 4.0),
            squeeze=False,
        )
        for ax, (section, title) in zip(axes[0], stability_sections):
            matrix = np.full((len(SUBJECTS), len(FOCUS_BANDS)), np.nan)
            labels = [['' for _ in FOCUS_BANDS] for _ in SUBJECTS]
            for i, subject in enumerate(SUBJECTS):
                for j, band in enumerate(FOCUS_BANDS):
                    item = model(subject, section, band)
                    folds = np.asarray(item.get('fold_delta_r2', []), float) if item else np.array([])
                    finite = folds[np.isfinite(folds)]
                    if finite.size:
                        matrix[i, j] = np.mean(finite > 0)
                        labels[i][j] = f'{np.sum(finite > 0)}/{finite.size}'
            image = ax.imshow(matrix, vmin=0, vmax=1, cmap='RdYlBu', aspect='auto')
            ax.set_xticks(
                range(len(FOCUS_BANDS)),
                [band_label(b) for b in FOCUS_BANDS],
                rotation=22,
                ha='right',
                fontsize=9,
            )
            ax.set_yticks(range(len(SUBJECTS)), SUBJECTS)
            ax.set_title(f'{title}: held-out epochs with ΔR² > 0')
            for i in range(matrix.shape[0]):
                for j in range(matrix.shape[1]):
                    ax.text(j, i, labels[i][j], ha='center', va='center', fontsize=9)
            ax.grid(False)
        if stability_sections:
            fig.colorbar(image, ax=axes.ravel().tolist(), shrink=0.78,
                         label='fraction of held-out epochs')
        plt.show()
        """
    ),
    markdown(
        r"""
        ## Relationship between distance and direction results

        Two levels are kept separate:

        1. **Band/model level:** compare error `ΔR²` with direction `ΔR²` for the
           same participant and band. This addresses whether the same spectral band
           improves both outcomes, but there are only four people and repeated bands
           within each person.
        2. **Electrode screening level:** compare the held-out one-electrode error and
           direction `ΔR²` maps. Both use the same epoch-held-out scheme and channels,
           but each channel is still an exploratory comparison rather than an
           independently confirmed localization.

        The stored electrode-overlap p-values permute electrode labels within one
        participant and band. They assess spatial alignment of the two score maps
        under exchangeability of channel labels; they do not correct across bands or
        participants, do not model spatial autocorrelation across neighboring
        electrodes, and do not make electrodes independent biological samples.
        """
    ),
    code(
        r"""
        paired = []
        if direction_ready:
            for subject in SUBJECTS:
                for band in FOCUS_BANDS:
                    x_error = metric(subject, 'error_models', band, 'delta_r2')
                    y_direction = metric(subject, 'direction_models', band, 'delta_r2')
                    if np.isfinite(x_error) and np.isfinite(y_direction):
                        paired.append((subject, band, x_error, y_direction))

        if paired:
            band_colors = dict(zip(
                FOCUS_BANDS, ('#4c78a8', '#f58518', '#54a24b', '#e45756')
            ))
            fig, ax = plt.subplots(figsize=(6.2, 5.0))
            for subject, band, error_delta, direction_delta in paired:
                ax.scatter(error_delta, direction_delta, s=65,
                           marker=markers[subject], color=band_colors[band],
                           edgecolor='white', linewidth=0.5)
            ax.axhline(0, color='black', lw=0.8)
            ax.axvline(0, color='black', lw=0.8)
            ax.set_xlabel('distance/error ΔR²')
            ax.set_ylabel('direction ΔR² (symlog axis)')
            ax.set_yscale('symlog', linthresh=0.05, linscale=0.8)
            ax.set_title('Same participant × band comparison')
            band_handles = [plt.Line2D([], [], marker='o', linestyle='',
                                      color=band_colors[b], label=BANDS[b]['label'])
                            for b in FOCUS_BANDS]
            band_legend = ax.legend(handles=band_handles, title='Band', fontsize=8,
                                    loc='lower left')
            ax.add_artist(band_legend)
            subject_handles = [
                plt.Line2D([], [], marker=markers[s], linestyle='', color='0.25', label=s)
                for s in SUBJECTS
            ]
            ax.legend(handles=subject_handles, title='Participant', ncol=2,
                      fontsize=8, loc='upper right')
            rho = stats.spearmanr(
                [row[2] for row in paired], [row[3] for row in paired]
            ).statistic
            ax.text(0.98, 0.03,
                    f'descriptive Spearman ρ = {rho:+.3f}\n'
                    f'n = {len(paired)} participant × band points',
                    transform=ax.transAxes, ha='right', va='bottom', fontsize=9)
            fig.tight_layout()
            plt.show()
        else:
            display(Markdown('> Band-level relationship plot skipped: no complete direction results.'))
        """
    ),
    code(
        r"""
        def localization_channels(subject, section_name, band):
            section = summary.get(subject, {}).get(section_name, {})
            item = section.get(band, {}) if isinstance(section, dict) else {}
            channels = item.get('channels', []) if isinstance(item, dict) else []
            return item, [row for row in channels if isinstance(row, dict)]

        overlap_rows = []
        electrode_points = []
        if overlap_ready:
            for subject in SUBJECTS:
                for band in FOCUS_BANDS:
                    item = summary[subject].get('error_direction_overlap', {}).get(band)
                    if not isinstance(item, dict):
                        continue
                    ids = np.asarray(item.get('channel_ids', []), int)
                    error_score = np.asarray(item.get('error_delta_r2', []), float)
                    direction_score = np.asarray(item.get('direction_delta_r2', []), float)
                    valid = (np.isfinite(error_score) & np.isfinite(direction_score)
                             if error_score.shape == direction_score.shape else np.array([], bool))
                    if ids.shape != error_score.shape or valid.sum() < 4:
                        continue
                    overlap_rows.append([
                        subject, BANDS[band]['label'], int(valid.sum()),
                        f"{as_float(item.get('pearson_r')):+.3f}",
                        f"{as_float(item.get('pearson_permutation_p')):.3f}",
                        f"{as_float(item.get('spearman_r')):+.3f}",
                        f"{as_float(item.get('spearman_permutation_p')):.3f}",
                        item.get('n_permutations', 0),
                    ])
                    electrode_points.extend(
                        (subject, band, int(i), float(d), float(e))
                        for i, d, e in zip(ids[valid], direction_score[valid], error_score[valid])
                    )

        if electrode_points:
            fig, ax = plt.subplots(figsize=(6.5, 5.0))
            for band in FOCUS_BANDS:
                use = [row for row in electrode_points if row[1] == band]
                ax.scatter([row[4] for row in use], [row[3] for row in use],
                           s=18, alpha=0.42, color=band_colors[band],
                           label=BANDS[band]['label'])
            ax.axhline(0, color='black', lw=0.8)
            ax.axvline(0, color='black', lw=0.8)
            ax.set_xlabel('one-electrode distance/error ΔR²')
            ax.set_ylabel('one-electrode direction ΔR²')
            ax.set_title('Held-out single-electrode score maps')
            ax.legend(fontsize=8)
            fig.tight_layout()
            plt.show()
            markdown_table(
                ['Participant', 'Band', 'Electrodes', 'Pearson r', 'Permutation p',
                 'Spearman ρ', 'Permutation p', 'Permutations'],
                overlap_rows,
                ['---', '---', '---:', '---:', '---:', '---:', '---:', '---:'],
            )
        else:
            display(Markdown(
                '> Electrode overlap screen skipped: `error_direction_overlap` '
                'records were not available in the loaded summary.'
            ))
        """
    ),
    markdown(
        r"""
        ## Exploratory direction localization

        For each channel, the one-electrode model estimates a coefficient vector onto
        $(\cos\theta,\sin\theta)$ in every training split. Its mean angle is shown as
        a preferred direction. `Consistency` is the length of the circular mean of
        the fold-wise coefficient angles: 0 means inconsistent and 1 means identical
        across splits.

        A stable angle does not establish a cortical direction map. The grid is
        clinically placed, the peak channel is selected from the same score table,
        neighboring electrodes are correlated, and no correction across channels,
        bands, or participants is attached to this peak table.
        """
    ),
    code(
        r"""
        peak_rows = []
        if localization_ready:
            for subject in SUBJECTS:
                for band in FOCUS_BANDS:
                    item, channels = localization_channels(
                        subject, 'direction_localization', band
                    )
                    peak_id = item.get('peak_channel_id')
                    peak = next((row for row in channels
                                 if int(row.get('channel_id', -1)) == int(peak_id)), None) \
                           if peak_id is not None else None
                    if peak:
                        xyz = peak.get('mni_xyz', [np.nan, np.nan, np.nan])
                        peak_rows.append([
                            subject,
                            BANDS[band]['label'],
                            f'E{int(peak_id)}',
                            f"{as_float(peak.get('delta_r2')):+.4f}",
                            f"{as_float(peak.get('preferred_direction_deg')):+.1f}°",
                            f"{as_float(peak.get('preferred_direction_consistency')):.2f}",
                            ', '.join(f'{as_float(value):.1f}' for value in xyz),
                        ])
        if peak_rows:
            markdown_table(
                ['Participant', 'Band', 'Selected peak', 'Direction ΔR²',
                 'Preferred angle', 'Consistency', 'MNI x, y, z'],
                peak_rows,
                ['---', '---', '---:', '---:', '---:', '---:', '---'],
            )
        else:
            display(Markdown('> Direction peak table skipped: localization records unavailable.'))
        """
    ),
    markdown(
        r"""
        ## Lagged residual-error screen

        Band power and distance are separately residualized against the kinematic
        controls using models fitted on other epochs, then correlated within epoch at
        the requested lags. A positive lag means neural power is earlier and error is
        later. The reported max-statistic p-value uses within-epoch circular shifts
        and corrects the search across lags and electrodes **within one band**. It is
        not corrected across bands or participants.

        These are smooth zero-phase Hilbert envelopes. Their lags are descriptive and
        cannot support millisecond-precise claims that activity precedes correction.
        """
    ),
    code(
        r"""
        lag_rows = []
        for subject in SUBJECTS:
            for band in FOCUS_BANDS:
                item = model(subject, 'lagged_error', band)
                if not item:
                    continue
                lag_rows.append([
                    subject,
                    BANDS[band]['label'],
                    f"E{item.get('peak_channel_id')}" if item.get('peak_channel_id') else 'NA',
                    f"{as_float(item.get('peak_lag_s')):+.1f}",
                    f"{as_float(item.get('peak_r')):+.3f}",
                    f"{as_float(item.get('max_stat_p')):.3f}",
                    item.get('n_permutations', 0),
                ])
        markdown_table(
            ['Participant', 'Band', 'Peak electrode', 'Lag (s)', 'Partial r',
             'Within-band max-stat p', 'Shifts'],
            lag_rows,
            ['---', '---', '---:', '---:', '---:', '---:', '---:'],
        )
        """
    ),
    markdown(
        r"""
        ## Frequency-specific cautions

        Theta and beta are not treated as decorative comparisons to gamma here. They
        appear in the same model, split, table, and figures as low and high gamma.
        Their biological interpretations nevertheless differ: theta can reflect
        error monitoring or broader control demands, while beta can reflect movement,
        maintenance of the current motor state, suppression, or post-event rebound.
        A smooth continuous beta envelope should not automatically be called ERD
        without an event baseline.

        **60-Hz warning:** the 30–70 Hz low-gamma band and the paper's 42–70 Hz band
        contain mains frequency. The replay preprocessing does not apply an explicit
        60-Hz notch. Harmonics near 120 and 180 Hz can also affect the paper's
        100–140 and 140–190 Hz bands. Common-average referencing may reduce shared
        contamination but does not guarantee its removal. Broad muscle/electrode
        artifacts can raise several gamma bands together. Any gamma result therefore
        needs a line-noise/broadband-artifact sensitivity analysis before anatomical
        interpretation.
        """
    ),
    code(
        r"""
        # Complete-band audit. This includes overlapping conventional and paper bands;
        # it is a sensitivity display, not twelve independent confirmatory tests.
        heat_sections = [
            (section, title) for section, title in (
                ('error_models', 'Distance ΔR²'),
                ('direction_models', 'Direction ΔR²'),
            ) if any(summary[s].get(section) for s in SUBJECTS)
        ]
        fig, axes = plt.subplots(
            len(heat_sections), 1,
            figsize=(max(10, 0.85 * len(ALL_BANDS)), 2.7 * len(heat_sections)),
            squeeze=False,
        )
        matrices = []
        for section, _ in heat_sections:
            matrices.append(np.asarray([
                [metric(subject, section, band, 'delta_r2') for band in ALL_BANDS]
                for subject in SUBJECTS
            ]))
        finite_abs = np.concatenate([
            np.abs(matrix[np.isfinite(matrix)]) for matrix in matrices
            if np.isfinite(matrix).any()
        ])
        limit = max(float(np.nanpercentile(finite_abs, 95)), 1e-6)
        for row, ((section, title), matrix) in enumerate(zip(heat_sections, matrices)):
            ax = axes[row, 0]
            image = ax.imshow(matrix, cmap='RdBu_r', vmin=-limit, vmax=limit,
                              aspect='auto')
            ax.set_yticks(range(len(SUBJECTS)), SUBJECTS)
            ax.set_xticks(range(len(ALL_BANDS)), [band_label(b) for b in ALL_BANDS],
                          rotation=35, ha='right')
            ax.set_title(title)
            ax.grid(False)
            for i in range(matrix.shape[0]):
                for j in range(matrix.shape[1]):
                    if np.isfinite(matrix[i, j]):
                        ax.text(j, i, f'{matrix[i, j]:+.2f}', ha='center', va='center',
                                fontsize=6.5,
                                color='white' if abs(matrix[i, j]) > 0.55 * limit else 'black')
            fig.colorbar(image, ax=ax, shrink=0.78, label='held-out ΔR²')
        fig.suptitle('All cached bands: overlapping exploratory definitions',
                     y=1.01, fontsize=12, fontweight='bold')
        fig.text(0.5, -0.02,
                 'Color limits use the 95th percentile of |ΔR²|; cell labels are exact.',
                 ha='center', fontsize=8, color='0.35')
        fig.tight_layout()
        plt.show()
        """
    ),
    markdown(
        r"""
        ## Participant and inference limits

        - There are four people with epilepsy and clinically determined electrode
          coverage. FP is left frontotemporal, GF right frontotemporal, RH right
          frontal, and RR right temporal. Absence of a result outside a covered area
          says nothing about that area.
        - A participant is the unit for claims about people. Electrodes, windows,
          epochs, and frequency bands are not additional independent participants.
        - The target trajectory is repetitive and predictable. Direction encoding in
          this task may be specific to circular pursuit and joystick dynamics.
        - Error, direction, speed, target phase, and time are correlated. The controls
          reduce straightforward confounding but cannot prove a unique psychological
          variable such as frustration, surprise, or conscious error awareness.
        - Many participant × band × electrode comparisons are visible. Only the
          lagged within-band max statistic has its stated permutation correction;
          nothing here corrects the complete notebook-wide search.
        - Electrode coordinates are mapped to a common template rather than
          participant-specific anatomy. Localization remains approximate.
        """
    ),
    code(
        r"""
        # Data-derived checkpoint table rather than a prose conclusion.
        checkpoint_rows = []
        for band in FOCUS_BANDS:
            error_values = np.asarray([
                metric(subject, 'error_models', band, 'delta_r2') for subject in SUBJECTS
            ])
            direction_values = np.asarray([
                metric(subject, 'direction_models', band, 'delta_r2') for subject in SUBJECTS
            ])
            checkpoint_rows.append([
                BANDS[band]['label'],
                f'{np.sum(error_values > 0)}/{np.sum(np.isfinite(error_values))}',
                f'{np.nanmedian(error_values):+.3f}',
                (f'{np.sum(direction_values > 0)}/{np.sum(np.isfinite(direction_values))}'
                 if np.isfinite(direction_values).any() else 'NA'),
                (f'{np.nanmedian(direction_values):+.3f}'
                 if np.isfinite(direction_values).any() else 'NA'),
            ])
        markdown_table(
            ['Band', 'Participants with error ΔR² > 0', 'Median error ΔR²',
             'Participants with direction ΔR² > 0', 'Median direction ΔR²'],
            checkpoint_rows,
            ['---', '---:', '---:', '---:', '---:'],
        )
        """
    ),
    markdown(
        r"""
        ## Working decisions before the next analysis

        Use the generated tables rather than a single impressive trace to answer:

        - Does a positive pooled effect repeat across held-out epochs and people?
        - Is the effect still present outside bands containing 60 Hz or its harmonics?
        - Does direction add information beyond the expected circular tangent, rather
          than merely reproducing target phase?
        - For distance, does the same result survive after modeling expected error as
          a nonlinear function of target phase and pursuit lag?
        - If an electrode appears in both screens, does a predeclared held-out model
          confirm joint information without selecting it on the same folds?
        - Are radial and tangential errors separable? Euclidean distance alone cannot
          distinguish online radial correction from catching up along the path.

        A useful next confirmatory unit would be a small set of hypotheses fixed
        before looking at new held-out epochs or a separate dataset—not another scan
        over all visible channels and bands.

        ## Reproduce this record

        From the project root:

        ```bash
        .venv/bin/python scripts/precompute_analysis.py --permutations 199
        .venv/bin/python scripts/build_error_direction_notebook.py
        .venv/bin/jupyter execute notebooks/03_error_direction_hypothesis.ipynb \
          --inplace --timeout 180
        ```

        The first command is the expensive model step. The notebook itself only reads
        the resulting JSON/CSV, verifies their shared values, and renders this record.
        """
    ),
]


for index, cell in enumerate(cells):
    cell["id"] = f"error-direction-{index:03d}"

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
    "Execute with: .venv/bin/jupyter execute "
    "notebooks/03_error_direction_hypothesis.ipynb --inplace --timeout 180"
)
