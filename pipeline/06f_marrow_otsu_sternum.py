"""
Steps 3 to 7 of Supplementary Figure S2 for the sternum, with its refinement.

Each masked bone image (one per structure, from step 2) is processed axial
slice by axial slice:
  3. Erosion of the bone region with a 3 x 3 cross (1 iteration).
  4. Otsu threshold computed on the pixels of the eroded region; the marrow is
     the class at or below the threshold (the class with the lower mean).
     Refinement of the sternum: of the connected components of that class, only
     the one whose centroid is closest to the centroid of the bone region of
     the slice is kept.
  5. Closing of the marrow mask with a 3 x 3 square (5 iterations, equivalent
     to an 11 x 11 square).
Then, on the whole volume:
  6. Removal of the pixels with a rescaled intensity >= 0.99 (about 236 HU).
  7. Removal of the marrow outside the bone mask (union of the selected bone
     structures, from 05_union_bone_mask.py).

Inputs : masked_ct/<patient_id>_mi/sternum/<structure>.nii_mask.nii.gz
         bone_union_mask/binary/<patient_id>_u_mask.nii.gz
Outputs: marrow_otsu/sternum/masks/<patient_id>_otsu_m/<structure>_mask_otsu_mask.nii.gz
         marrow_otsu/sternum/segmentations/<patient_id>_otsu_s/<structure>_mask_otsu_grayscale.nii.gz

Paths are relative to the working directory (the project root).

Implementation notes:
- The bone region of a slice is the set of non-zero pixels of the masked image
  (voxels at or below -160 HU are 0 after the window and count as background).
- The closing (step 5) is applied to the whole slice, not only inside the bone;
  the pixels that it adds outside the bone are removed in step 7.
- Refinement: the reference centroid is that of the first connected component
  of the (non-eroded) bone region of the slice, as returned by
  skimage.measure.regionprops; it is the centroid of the whole sternum region
  only when the slice has a single component. Components are computed with
  8-connectivity (skimage default).
- Step 6 is applied to the 3D mask after the loop over the slices, and only to
  the mask: the grayscale output keeps those pixels. Step 7 is applied to both.
"""
import os
import nibabel as nib
import numpy as np
import time
from skimage.filters import threshold_otsu
from scipy.ndimage import binary_erosion, binary_closing, generate_binary_structure
from skimage.measure import label, regionprops
from pathlib import Path


# Marrow extraction for one masked bone image
def segment_marrow_otsu(nii_path, bone_union_path, mask_output_folder, grayscale_output_folder):
    # Load the NIfTI image as float32
    nii_img = nib.load(nii_path)
    img_data = nii_img.get_fdata(dtype=np.float32)

    # Load the bone mask (union of the selected structures) used in step 7
    bone_union_img = nib.load(bone_union_path)
    bone_union_data = bone_union_img.get_fdata().astype(bool)

    # Initialise the outputs
    marrow_mask = np.zeros_like(img_data, dtype=np.uint8)
    marrow_grayscale = np.zeros_like(img_data, dtype=np.float32)

    # Structuring elements: 3 x 3 cross (erosion) and 3 x 3 square (closing)
    structure_erosion = generate_binary_structure(2, 1)
    structure_closing = generate_binary_structure(2, 2)

    for slice_idx in range(img_data.shape[2]):
        slice_img = img_data[:, :, slice_idx]
        mask_roi = slice_img != 0

        if not np.any(mask_roi):
            continue

        # Centroid of the bone region of the slice (first connected component)
        labeled_roi = label(mask_roi)
        props_roi = regionprops(labeled_roi)
        if not props_roi:
            continue
        roi_centroid = props_roi[0].centroid

        # Step 3: erosion of the bone region
        mask_roi_eroded = binary_erosion(mask_roi, iterations=1, structure=structure_erosion)
        roi_pixels = slice_img[mask_roi_eroded]
        if roi_pixels.size == 0:
            continue

        # Step 4: Otsu threshold; the marrow is the class at or below the threshold
        otsu_thresh = threshold_otsu(roi_pixels)
        binary_mask = (slice_img <= otsu_thresh) & mask_roi_eroded

        # Refinement: keep the component closest to the centroid of the bone region
        labeled_regions = label(binary_mask)
        regions = regionprops(labeled_regions)
        if not regions:
            continue

        closest_region = min(
            regions,
            key=lambda r: (r.centroid[0] - roi_centroid[0]) ** 2 + (r.centroid[1] - roi_centroid[1]) ** 2
        )
        # Step 5: closing
        selected_cluster_mask = labeled_regions == closest_region.label
        selected_cluster_mask = binary_closing(selected_cluster_mask, iterations=5, structure=structure_closing)

        marrow_mask[:, :, slice_idx][selected_cluster_mask] = 1
        marrow_grayscale[:, :, slice_idx][selected_cluster_mask] = slice_img[selected_cluster_mask]

    marrow_grayscale[np.isinf(marrow_grayscale)] = 0
    marrow_grayscale[np.isnan(marrow_grayscale)] = 0

    # Step 6: removal of the brightest pixels (>= 0.99, about 236 HU)
    white_pixels = (img_data >= 0.99) & (marrow_mask == 1)
    marrow_mask[white_pixels] = 0

    # Step 7: removal of the marrow outside the bone mask
    marrow_mask[~bone_union_data] = 0
    marrow_grayscale[~bone_union_data] = 0

    # Save
    base_name = os.path.basename(nii_path).replace('.nii', '').replace('.gz', '')
    mask_path = mask_output_folder / f"{base_name}_otsu_mask.nii.gz"
    grayscale_path = grayscale_output_folder / f"{base_name}_otsu_grayscale.nii.gz"

    nib.save(nib.Nifti1Image(marrow_mask.astype(np.uint8), nii_img.affine), mask_path)
    nib.save(nib.Nifti1Image(marrow_grayscale.astype(np.float32), nii_img.affine), grayscale_path)


# ---------------------------
# Sternum of every patient
# ---------------------------
start_time1 = time.time()
input_root = Path("masked_ct")
output_root = Path("marrow_otsu") / "sternum"
output_mask_root = output_root / "masks"
output_segment_root = output_root / "segmentations"
bone_union_root = Path("bone_union_mask/binary")

output_mask_root.mkdir(parents=True, exist_ok=True)
output_segment_root.mkdir(parents=True, exist_ok=True)

for input_folder in input_root.iterdir():
    if input_folder.is_dir() and input_folder.name.endswith("_mi"):
        bone_folder = input_folder / "sternum"
        if not bone_folder.exists():
            continue

        patient_id = input_folder.name.replace("_mi", "")
        mask_folder_name = patient_id + "_otsu_m"
        grayscale_folder_name = patient_id + "_otsu_s"
        mask_output_folder = output_mask_root / mask_folder_name
        grayscale_output_folder = output_segment_root / grayscale_folder_name

        mask_output_folder.mkdir(parents=True, exist_ok=True)
        grayscale_output_folder.mkdir(parents=True, exist_ok=True)

        # Bone mask of the patient (union of the selected structures)
        bone_union_path = bone_union_root / f"{patient_id}_u_mask.nii.gz"
        nii_files = [f for f in bone_folder.iterdir() if f.suffix in ['.nii', '.gz']]

        for nii_file in nii_files:
            segment_marrow_otsu(nii_file, bone_union_path, mask_output_folder, grayscale_output_folder)

# Total time
total_elapsed_time = time.time() - start_time1
minutes, seconds = divmod(total_elapsed_time, 60)
print(f"\nTotal execution time: {int(minutes)} minutes and {int(seconds)} seconds")
