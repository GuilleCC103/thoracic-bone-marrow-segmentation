"""
Refinement of the scapulae (Supplementary Figure S2), applied instead of step 7.

The scapulae are not cropped with the bone mask. Instead, for the marrow mask
of each scapula, only the 3D connected components that reach the lower 5 % or
the upper 15 % of its craniocaudal extent are kept.

Input/output: marrow_otsu/scapula/masks/<patient_id>_otsu_m/<structure>_mask_otsu_mask.nii.gz
              (each file is overwritten with the filtered mask, saved as float32)

Paths are relative to the working directory (the project root).

Implementation notes:
- Components are computed with scipy.ndimage.label (default structure:
  6-connectivity in 3D).
- n is the number of axial slices spanned by the marrow mask (z_max - z_min + 1).
  A component is kept if it has at least one voxel with
  z <= z_min + int(0.05 n) or z >= z_max - int(0.15 n).
- The CTs are stored with z increasing towards cranial (LAS), so the low-z end
  is the inferior end of the scapula ("lower 5 % / upper 15 %").
"""
import nibabel as nib
import numpy as np
from scipy.ndimage import label
from pathlib import Path
import time

def filter_components_by_z_ends(nii_input_path, low_z_fraction=0.05, high_z_fraction=0.15):
    nii_img = nib.load(nii_input_path)
    data = nii_img.get_fdata()

    # Nothing segmented: leave the file as it is
    if not np.any(data):
        print(f"No segmented voxels in: {nii_input_path}")
        return

    data = data.astype(np.uint8)
    labeled_data, num_labels = label(data)

    # Coordinates of the segmented voxels and craniocaudal extent of the mask
    nonzero_coords = np.argwhere(data)
    slices_z = nonzero_coords[:, 2]
    z_min, z_max = slices_z.min(), slices_z.max()
    region_depth = z_max - z_min + 1

    low_z_limit = z_min + int(region_depth * low_z_fraction)
    high_z_limit = z_max - int(region_depth * high_z_fraction)

    keep_labels = np.zeros(num_labels + 1, dtype=bool)  # Index 0 (background) is never kept

    # Keep the components with at least one voxel in the low-z or high-z band
    for label_id in range(1, num_labels + 1):
        if np.any((nonzero_coords[:, 2][labeled_data[nonzero_coords[:, 0], nonzero_coords[:, 1], nonzero_coords[:, 2]] == label_id] <= low_z_limit) |
                  (nonzero_coords[:, 2][labeled_data[nonzero_coords[:, 0], nonzero_coords[:, 1], nonzero_coords[:, 2]] == label_id] >= high_z_limit)):
            keep_labels[label_id] = True

    # Final mask from the kept components
    mask_final = keep_labels[labeled_data]
    filtered_data = mask_final.astype(np.uint8)

    nib.save(nib.Nifti1Image(filtered_data.astype(np.float32), nii_img.affine), nii_input_path)

# ---------------------------
# Scapulae of every patient
# ---------------------------
start_time = time.time()

input_folder = Path("marrow_otsu/scapula/masks")

for patient_folder in input_folder.iterdir():
    if patient_folder.is_dir():
        for nii_file in patient_folder.glob("*.nii*"):
            filter_components_by_z_ends(nii_file)

print(f"Total execution time: {time.time() - start_time:.2f} seconds")
