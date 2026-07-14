# Joystick tracking ECoG exploration

For an interactive, synchronized replay of the cursor, target, brain activity,
and derived movement/error variables, see
[`docs/replay.md`](docs/replay.md). The viewer is the fastest way to audit
the continuous recordings before running a statistical analysis.

Start with [`notebooks/02_online_correction_research.ipynb`](notebooks/02_online_correction_research.ipynb). It is fully executed and written as a guided research narrative.

For the current distance-versus-direction hypothesis, use
[`notebooks/03_error_direction_hypothesis.ipynb`](notebooks/03_error_direction_hypothesis.ipynb).
It is an executed working record: the model definitions, held-out scores,
fold stability, electrode-level screens, and negative results are kept next
to the code that produces each table and figure.

Supporting artifacts:

- [`docs/research_findings.md`](docs/research_findings.md): concise findings, interpretation, and literature context.
- [`docs/literature_guide.md`](docs/literature_guide.md): the project reading list, ordered by relevance.
- [`notebooks/01_ecog_exploration.ipynb`](notebooks/01_ecog_exploration.ipynb): preliminary broad exploration. Its continuous-behavior and recording-quartile assumptions are superseded by the second notebook’s 25-Hz behavioral clock and recovered tracking epochs.
- [`scripts/build_correction_research_notebook.py`](scripts/build_correction_research_notebook.py): regenerates the primary notebook.
- [`scripts/build_exploration_notebook.py`](scripts/build_exploration_notebook.py): regenerates the preliminary notebook.
- [`scripts/precompute_analysis.py`](scripts/precompute_analysis.py): recomputes
  the leave-one-epoch-out distance, velocity, direction, lag, and electrode-map
  comparisons.
- [`scripts/build_error_direction_notebook.py`](scripts/build_error_direction_notebook.py): regenerates the current research record from the precomputed outputs.
- [`results/analysis/README.md`](results/analysis/README.md): the precomputed,
  leave-one-tracking-epoch-out error/direction checks shown in the replay.

The raw `.mat` files live under `data/raw/joystick_track/`; generated replay
caches live under the ignored `data/processed/` directory.

Install the notebook dependencies with:

```bash
.venv/bin/python -m pip install -e ".[test,research]"
```
