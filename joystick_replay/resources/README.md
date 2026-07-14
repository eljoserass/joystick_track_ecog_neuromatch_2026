# Brain surface resources

`pial_left.gii.gz` and `pial_right.gii.gz` are the `fsaverage5` pial surfaces
distributed with Nilearn. They were retrieved from Nilearn's packaged dataset:

https://github.com/nilearn/nilearn/tree/main/nilearn/datasets/data/fsaverage5

The surface is standard anatomical context only. The JoystickTrack files
provide Talairach electrode coordinates; the app applies the same affine
Talairach-to-MNI conversion used by the Neuromatch loader before plotting them
on this template. It does not show participant-specific anatomy.
