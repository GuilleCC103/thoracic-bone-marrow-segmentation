"""
Bone mask used in step 7 of Supplementary Figure S2: union of the selected bone structures.

For every patient, the masks of the selected bone structures are combined into:
  - a binary mask (1 inside any of the structures), used in step 7 to remove
    the marrow found outside the bone;
  - a label map (each structure gets the index of its file in the listing
    order, starting at 1; where structures overlap, the last one wins).

Input  : totalseg_bones/<patient_id>_u/<structure>.nii.gz
Outputs: bone_union_mask/binary/<patient_id>_u_mask.nii.gz
         bone_union_mask/labels/<patient_id>_u_combined.nii.gz

Paths are relative to the working directory (the project root).
"""
import nibabel as nib
import numpy as np
from pathlib import Path
import time

start_time = time.time()

input_folder = Path("totalseg_bones")
output_path = Path("bone_union_mask/labels")
mask_output_path = Path("bone_union_mask/binary")

output_path.mkdir(parents=True, exist_ok=True)
mask_output_path.mkdir(parents=True, exist_ok=True)

for patient_folder in input_folder.glob("**/"):
    nii_files = list(patient_folder.glob("*.nii.gz"))
    if not nii_files:
        continue

    # The first image is the reference (shape, affine and header)
    first_img = nib.load(str(nii_files[0]))
    shape = first_img.shape
    affine = first_img.affine
    header = first_img.header

    combined_data = np.zeros(shape, dtype=np.uint8)
    mask_data = np.zeros(shape, dtype=np.uint8)

    for i, gz_file in enumerate(nii_files, start=1):
        img = nib.load(str(gz_file))
        img_data = img.get_fdata()
        combined_data[img_data > 0] = i
        mask_data[img_data > 0] = 1

    patient_name = patient_folder.name
    combined_output_file = output_path / f"{patient_name}_combined.nii.gz"
    mask_output_file = mask_output_path / f"{patient_name}_mask.nii.gz"

    nib.save(nib.Nifti1Image(combined_data, affine, header), str(combined_output_file))
    nib.save(nib.Nifti1Image(mask_data, affine, header), str(mask_output_file))

    print(f"{patient_name} processed.")

end_time = time.time()
minutes, seconds = divmod(end_time - start_time, 60)
print(f"\nFinished in {int(minutes)} minutes and {int(seconds)} seconds.")
