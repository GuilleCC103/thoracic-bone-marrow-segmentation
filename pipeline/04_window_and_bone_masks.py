"""
Step 2 of Supplementary Figure S2: intensity window and one image per bone structure.

For every patient:
  1. The planning CT is clipped to the window [-160, 240] HU (window level 40,
     window width 400) and rescaled to [0, 1]. The result is saved in
     nifti_normalized/.
  2. For each of the selected bone structures, the rescaled CT is multiplied by
     the binary mask of that structure, so that every structure is processed
     separately in the following steps. The masked images are grouped by bone
     group (first word of the TotalSegmentator file name: clavicula, hip, rib,
     scapula, sternum or vertebrae).

Inputs : totalseg_bones/<patient_id>_u/<structure>.nii.gz
         nifti/<patient_id>/<patient_id>.nii.gz
Outputs: nifti_normalized/<patient_id>_normalized.nii.gz
         masked_ct/<patient_id>_mi/<group>/<structure>.nii_mask.nii.gz   (suffix "_mi": masked images)

Paths are relative to the working directory (the project root).

Notes:
- Path(...).stem only removes the last extension, so "<structure>.nii.gz"
  becomes "<structure>.nii" and the output file is "<structure>.nii_mask.nii.gz".
- After the window, bone voxels at or below -160 HU are 0, the same value as
  the background, and are treated as background in the next steps.
"""
import os
import numpy as np
import nibabel as nib
from pathlib import Path
import re
import time

start_time = time.time()
# Input and output folders
mask_root = Path(r"totalseg_bones")  # Masks of the selected bone structures
nifti_root = Path(r"nifti")  # CT images in NIfTI format, one folder per patient
result_root = Path(r"masked_ct")  # Output folder
normalized_root = Path(r"nifti_normalized")  # Output folder for the windowed and rescaled CT

# Create the output folders if needed
result_root.mkdir(parents=True, exist_ok=True)
normalized_root.mkdir(parents=True, exist_ok=True)

# Loop over the patient folders of mask_root
for mask_folder in mask_root.iterdir():
    if not mask_folder.is_dir():
        continue  # Skip anything that is not a folder

    # Patient identifier: folder name without the suffix "_u"
    patient_name = mask_folder.name.replace("_u", "")

    # NIfTI folder of the patient
    nifti_folder = nifti_root / patient_name
    if not nifti_folder.exists():
        print(f"NIfTI folder not found for {patient_name}, skipping...")
        continue

    # NIfTI file inside the patient folder
    nifti_files = list(nifti_folder.glob("*.nii.gz"))
    if not nifti_files:
        print(f"No NIfTI image found in {nifti_folder}, skipping...")
        continue

    # Use the first NIfTI file found
    nifti_file = nifti_files[0]

    # Load the CT image
    nifti_nii = nib.load(str(nifti_file))
    nifti_data = nifti_nii.get_fdata().astype(np.float32)

    # Clip to the window (level 40 HU, width 400 HU) and rescale to [0, 1]
    window_center = 40
    window_width = 400
    min_pixel = window_center - (window_width / 2)
    max_pixel = window_center + (window_width / 2)
    nifti_data = np.clip(nifti_data, min_pixel, max_pixel)
    nifti_data = (nifti_data - min_pixel) / (max_pixel - min_pixel)

    # Save the windowed and rescaled CT
    normalized_nii = nib.Nifti1Image(nifti_data, affine=nifti_nii.affine)
    normalized_output_path = normalized_root / f"{patient_name}_normalized.nii.gz"
    nib.save(normalized_nii, str(normalized_output_path))

    # Output folder of the patient, with the suffix "_mi"
    result_path = result_root / f"{patient_name}_mi"
    result_path.mkdir(parents=True, exist_ok=True)

    for mask_file in os.listdir(mask_folder):
        mask_path = mask_folder / mask_file
        if not mask_file.endswith(".nii") and not mask_file.endswith(".nii.gz"):
            continue

        mask_nii = nib.load(str(mask_path))
        mask_data = mask_nii.get_fdata()
        mask_binary = (mask_data != 0).astype(np.int32)

        if nifti_data.shape != mask_binary.shape:
            print(f"Dimensions do not match for {mask_file}, skipping...")
            continue

        nifti_masked = nifti_data * (mask_binary > 0)

        # Bone group: first word of the file name (before '_' or '.')
        base_name = Path(mask_file).stem
        first_word = re.split(r'[_\.]', base_name)[0]
        subfolder_path = result_path / first_word
        subfolder_path.mkdir(parents=True, exist_ok=True)

        output_filename = subfolder_path / f"{base_name}_mask.nii.gz"
        masked_nii = nib.Nifti1Image(nifti_masked, affine=nifti_nii.affine)
        nib.save(masked_nii, str(output_filename))

# Compute and print the total time
end_time = time.time()
total_time = end_time - start_time
minutes, seconds = divmod(total_time, 60)
print(f"\nCompleted in {int(minutes)} minutes and {int(seconds)} seconds.")
