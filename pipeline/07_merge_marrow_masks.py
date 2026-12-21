"""
Step 8 of Supplementary Figure S2: union of all the structures.

For every patient, the marrow masks of all the bone groups are merged into:
  - the final binary marrow mask of the patient (the mask evaluated in the
    article);
  - a region map, where each voxel takes the index of its mask within its bone
    group (files sorted by name, starting at 1). The indices restart in every
    group, so they are not unique across groups; this map is not used in the
    article.

Input  : marrow_otsu/<group>/masks/<patient_id>_otsu_m/*.nii.gz
Outputs: marrow_otsu/result/<patient_id>/<patient_id>_otsu_marrow_binary.nii.gz
         marrow_otsu/result/<patient_id>/<patient_id>_otsu_marrow_regions.nii.gz

Paths are relative to the working directory (the project root). Shape, affine
and header are taken from the first mask read for each patient.
"""
import nibabel as nib
import numpy as np
import time
from pathlib import Path

start_time = time.time()

# Folders
input_root = Path("marrow_otsu")
output_root = input_root / "result"
output_root.mkdir(parents=True, exist_ok=True)

# Dictionaries indexed by patient
patient_data = {}
patient_regions = {}
patient_affine = {}
patient_header = {}

# Loop over the bone groups (clavicula, rib, ...)
for class_folder in input_root.iterdir():
    if not class_folder.is_dir() or class_folder.name == "result":
        continue

    masks_path = class_folder / "masks"
    if not masks_path.exists():
        continue

    for patient_folder in masks_path.iterdir():
        if not patient_folder.is_dir():
            continue

        patient_name = patient_folder.name.replace("_otsu_m", "")
        nii_files = sorted(patient_folder.glob("*.nii.gz"))

        if not nii_files:
            print(f"No .nii.gz files found in {patient_folder}")
            continue

        # Reference image of the patient
        if patient_name not in patient_data:
            ref_img = nib.load(str(nii_files[0]))
            shape = ref_img.shape
            patient_data[patient_name] = np.zeros(shape, dtype=np.uint8)
            patient_regions[patient_name] = np.zeros(shape, dtype=np.uint8)
            patient_affine[patient_name] = ref_img.affine
            patient_header[patient_name] = ref_img.header.copy()

        for i, nii_file in enumerate(nii_files, start=1):
            img_data = nib.load(str(nii_file)).get_fdata()
            binary_mask = img_data > 0
            patient_data[patient_name][binary_mask] = 1
            patient_regions[patient_name][binary_mask] = i

# Save the results of every patient
for patient_name, data in patient_data.items():
    output_folder = output_root / patient_name
    output_folder.mkdir(parents=True, exist_ok=True)

    affine = patient_affine[patient_name]
    header = patient_header[patient_name]

    # Binary marrow mask
    output_bin_path = output_folder / f"{patient_name}_otsu_marrow_binary.nii.gz"
    nib.save(nib.Nifti1Image(data.astype(np.float32), affine, header), str(output_bin_path))

    # Region map
    regions = patient_regions[patient_name]
    output_regions_path = output_folder / f"{patient_name}_otsu_marrow_regions.nii.gz"
    nib.save(nib.Nifti1Image(regions.astype(np.float32), affine, header), str(output_regions_path))

# Total time
elapsed_time = time.time() - start_time
print(f"Total execution time: {elapsed_time:.2f} seconds")
