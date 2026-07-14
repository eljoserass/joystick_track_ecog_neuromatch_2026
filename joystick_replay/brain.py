"""Standard-brain geometry and coordinate conversion helpers.

The public joystick files contain Talairach electrode coordinates.  As in the
Neuromatch loader notebook, those coordinates are converted to MNI space before
being drawn on a template brain.  The surface is therefore anatomical context,
not a reconstruction of an individual participant's brain.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import nibabel as nib
import numpy as np

from .config import RESOURCE_DIR


# Affine used by ``nimare.utils.tal2mni``.  NiMARE expresses the transform in
# the MNI-to-Talairach direction, hence the inverse below for this dataset.
_MNI_TO_TALAIRACH = np.array(
    [
        [0.9357, 0.0029, -0.0072, -1.0423],
        [-0.0065, 0.9396, -0.0726, -1.3940],
        [0.0103, 0.0752, 0.8967, 3.6475],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)
_TALAIRACH_TO_MNI = np.linalg.inv(_MNI_TO_TALAIRACH)


FSAVERAGE_SOURCE_URL = (
    "https://github.com/nilearn/nilearn/tree/main/nilearn/datasets/data/fsaverage5"
)
FSAVERAGE_ATTRIBUTION = (
    "fsaverage5 pial surfaces distributed with Nilearn (FreeSurfer template); "
    "standard anatomy, not participant-specific anatomy."
)


@dataclass(frozen=True)
class BrainSurface:
    """A triangular cortical surface in standard MNI coordinates."""

    hemisphere: str
    vertices: np.ndarray
    faces: np.ndarray


def talairach_to_mni(coordinates: np.ndarray) -> np.ndarray:
    """Convert one or more ``(..., 3)`` Talairach coordinates to MNI space.

    This implements the same affine calculation as ``nimare.utils.tal2mni``
    without making NiMARE a runtime dependency of the replay app.
    """
    coordinates = np.asarray(coordinates, dtype=np.float64)
    if coordinates.ndim == 0 or coordinates.shape[-1] != 3:
        raise ValueError(
            "Talairach coordinates must have shape (3,) or (..., 3); "
            f"received {coordinates.shape}."
        )

    original_shape = coordinates.shape
    flat = coordinates.reshape(-1, 3)
    homogeneous = np.column_stack([flat, np.ones(flat.shape[0], dtype=np.float64)])
    converted = homogeneous @ _TALAIRACH_TO_MNI.T
    return converted[:, :3].reshape(original_shape)


@lru_cache(maxsize=4)
def load_fsaverage_surfaces(
    resource_dir: str | Path = RESOURCE_DIR,
) -> dict[str, BrainSurface]:
    """Load the bundled left/right fsaverage5 pial meshes.

    Arrays are marked read-only so a plotting callback cannot accidentally
    alter the process-wide cached geometry.
    """
    root = Path(resource_dir)
    surfaces: dict[str, BrainSurface] = {}
    for hemisphere in ("left", "right"):
        path = root / f"pial_{hemisphere}.gii.gz"
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing fsaverage surface resource: {path}. "
                "Reinstall the project resources before launching the replay."
            )

        image = nib.load(str(path))
        vertices, faces = image.agg_data(
            ("NIFTI_INTENT_POINTSET", "NIFTI_INTENT_TRIANGLE")
        )
        vertices = np.asarray(vertices, dtype=np.float32)
        faces = np.asarray(faces, dtype=np.int32)
        if vertices.ndim != 2 or vertices.shape[1] != 3:
            raise ValueError(f"Invalid vertices in {path}: {vertices.shape}")
        if faces.ndim != 2 or faces.shape[1] != 3:
            raise ValueError(f"Invalid faces in {path}: {faces.shape}")
        if faces.size and (faces.min() < 0 or faces.max() >= vertices.shape[0]):
            raise ValueError(f"Surface faces in {path} reference invalid vertices")

        vertices.setflags(write=False)
        faces.setflags(write=False)
        surfaces[hemisphere] = BrainSurface(
            hemisphere=hemisphere,
            vertices=vertices,
            faces=faces,
        )
    return surfaces
