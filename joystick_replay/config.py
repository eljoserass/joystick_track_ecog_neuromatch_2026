"""Small, explicit configuration shared by the replay modules."""

from __future__ import annotations

from pathlib import Path

FS_ECOG = 1000
FS_NEURAL = 250
# Keep the compact trace shown by the replay at 250 Hz, but compute spectra at
# 500 Hz.  The latter is required for the paper's 140-190 Hz feature band:
# 250-Hz data have a 125-Hz Nyquist frequency and cannot represent it.
FS_SPECTRAL = 500
FS_BEHAVIOR = 25
BEHAVIOR_HOLD_SAMPLES = FS_ECOG // FS_BEHAVIOR

PROCESSING_VERSION = "replay-v2-car-500hz-multiband-hilbert"

# The first six entries are familiar exploratory bands.  The remaining entries
# reproduce the narrower spectral ranges used as candidate features by Schalk
# et al. (2007).  Overlap is deliberate: e.g. ``alpha`` is convenient for
# exploration, while ``paper_mu_8_12`` is the exact 8-12 Hz paper definition.
# These are smooth Hilbert log-power envelopes for replay/EDA, not the paper's
# autoregressive spectral-amplitude implementation.
BANDS = {
    "delta": {
        "label": "Delta · 1–4 Hz",
        "range": (1.0, 4.0),
        "smoothing_s": 0.75,
        "family": "conventional",
    },
    "theta": {
        "label": "Theta · 4–8 Hz",
        "range": (4.0, 8.0),
        "smoothing_s": 0.50,
        "family": "conventional",
    },
    "alpha": {
        "label": "Alpha · 8–13 Hz",
        "range": (8.0, 13.0),
        "smoothing_s": 0.35,
        "family": "conventional",
    },
    "beta": {
        "label": "Beta · 13–30 Hz",
        "range": (13.0, 30.0),
        "smoothing_s": 0.25,
        "family": "conventional",
    },
    "low_gamma": {
        "label": "Low gamma · 30–70 Hz",
        "range": (30.0, 70.0),
        "smoothing_s": 0.20,
        "family": "conventional",
    },
    "high_gamma": {
        "label": "High gamma · 70–100 Hz",
        "range": (70.0, 100.0),
        "smoothing_s": 0.20,
        "family": "conventional+paper",
    },
    "paper_mu_8_12": {
        "label": "Paper band · 8–12 Hz",
        "range": (8.0, 12.0),
        "smoothing_s": 0.35,
        "family": "schalk2007",
    },
    "paper_beta_18_24": {
        "label": "Paper band · 18–24 Hz",
        "range": (18.0, 24.0),
        "smoothing_s": 0.25,
        "family": "schalk2007",
    },
    "paper_gamma_35_42": {
        "label": "Paper band · 35–42 Hz",
        "range": (35.0, 42.0),
        "smoothing_s": 0.20,
        "family": "schalk2007",
    },
    "paper_gamma_42_70": {
        "label": "Paper band · 42–70 Hz",
        "range": (42.0, 70.0),
        "smoothing_s": 0.20,
        "family": "schalk2007",
    },
    "paper_high_gamma_100_140": {
        "label": "Paper band · 100–140 Hz",
        "range": (100.0, 140.0),
        "smoothing_s": 0.20,
        "family": "schalk2007",
    },
    "paper_high_gamma_140_190": {
        "label": "Paper band · 140–190 Hz",
        "range": (140.0, 190.0),
        "smoothing_s": 0.20,
        "family": "schalk2007",
    },
}

# Public dataset IDs map to subjects A-D in Schalk et al. (2007).
SUBJECT_INFO = {
    "FP": {
        "paper_id": "A",
        "grid": "left frontotemporal",
        "seizure_focus": "left temporal",
    },
    "GF": {
        "paper_id": "B",
        "grid": "right frontotemporal",
        "seizure_focus": "right orbitofrontal and temporal",
    },
    "RH": {
        "paper_id": "C",
        "grid": "right frontal",
        "seizure_focus": "right frontal",
    },
    "RR": {
        "paper_id": "D",
        "grid": "right temporal",
        "seizure_focus": "right temporal-occipital",
    },
}

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = PACKAGE_DIR.parent
DEFAULT_DATA_DIR = PROJECT_DIR / "data" / "raw" / "joystick_track"
DEFAULT_CACHE_DIR = PROJECT_DIR / "data" / "processed" / "replay_cache"
ANALYSIS_RESULTS_DIR = PROJECT_DIR / "results" / "analysis"
RESOURCE_DIR = PACKAGE_DIR / "resources"
