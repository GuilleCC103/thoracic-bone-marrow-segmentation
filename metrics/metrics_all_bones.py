"""
Metrics for all bones: comparison of the automatic bone marrow masks with the
expert masks.

For every patient, the expert mask (ground truth, GT) is compared with the
automatic segmentation. The two masks may be stored with different axis
orientations (for example LAS and LPS): the segmentation is taken to the voxel
grid of the GT with the axis permutation and flips given by the affine matrices
of the two NIfTI files. A case whose two grids do not match is skipped.

After this alignment, the script computes, in 3D and for every patient,
Dice, Jaccard, sensitivity, specificity, precision, PPV, NPV, accuracy and the
TP, FP, TN and FN counts, and the same metrics globally (pooling the counts of
all patients). The article reports Dice, Jaccard, sensitivity, PPV and H95
(HD95).

Surface metrics, for every patient and in millimetres:
- H95: 95th percentile of the symmetric surface distances (HD95).
- ASD: average surface distance.
- MSD: mean surface distance; in this script MSD is defined as equal to ASD.
The surface of a mask is the set of voxels removed by one binary erosion. The
distances from the GT surface to the segmentation surface and from the
segmentation surface to the GT surface are pooled, using the voxel spacing of
the GT.

The script also writes the results as TXT files and saves PNG slices with the
GT and the segmentation overlaid on the normalised CT, for visual review. The
slices are chosen at random with a fixed seed; they do not affect the metrics.

Expected data layout (in the parent folder of the folder that contains this
script):
    Ground_truth/{OLD,NEW_1,NEW_2}/<patient>_gt/      one NIfTI: expert mask
    segmentation/<patient>/                           one NIfTI: final marrow mask of the pipeline
    nifti_normalized/<patient>_normalized.nii.gz      windowed CT (step 2), used only for the PNG slices
Outputs:
    results_all_bones/metrics_results.txt
    results_all_bones/transformations_per_patient.txt
    results_all_bones/slices/<patient>/slice_XX_zZZZZ.png and slices_report.txt
"""
from pathlib import Path

import nibabel as nib
from nibabel.orientations import aff2axcodes, inv_ornt_aff, io_orientation, ornt_transform
import numpy as np
import matplotlib

try:
    from scipy.ndimage import binary_erosion, distance_transform_edt
except ImportError as exc:
    raise ImportError(
        "This script requires scipy to compute ASD/MSD/H95. "
        "Install it with: pip install scipy"
    ) from exc

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch


GT_SUBFOLDERS = ["OLD", "NEW_1", "NEW_2"]

# Maximum difference (mm) allowed between the affine matrices of two masks, after
# reorientation, for them to be considered on the same voxel grid.
AFFINE_TOLERANCE_MM = 0.01
# Seed of the random choice of the slices saved as PNG files
RANDOM_SEED = 0


def load_nifti_binary(file_path):
    """
    Loads a NIfTI mask and binarises it: values > 0 become True, the rest False.

    Returns:
    - mask: binary 3D mask.
    - spacing: physical voxel spacing of the NIfTI in mm, from header.get_zooms()[:3].
    """
    img = nib.load(str(file_path))
    data = img.get_fdata()
    mask = data > 0
    spacing = tuple(float(x) for x in img.header.get_zooms()[:3])

    if len(spacing) != 3:
        raise ValueError(
            f"The spacing of {file_path} does not have 3 dimensions: {spacing}"
        )

    return mask, spacing


def load_nifti_image(file_path):
    """
    Loads a NIfTI image keeping its original values.
    Used to display the normalised image of nifti_normalized.
    """
    img = nib.load(str(file_path))
    data = img.get_fdata()
    return np.asarray(data, dtype=np.float32)


def find_normalized_image(nifti_norm_root, patient_name):
    """
    Finds the normalised CT image of a patient.

    Expected name:
        nifti_normalized/<patient>_normalized.nii.gz
    """
    image_path = nifti_norm_root / f"{patient_name}_normalized.nii.gz"

    if not image_path.exists():
        raise FileNotFoundError(
            f"Expected normalised image not found: {image_path}"
        )

    return image_path


def prepare_visualization_data_for_overlay(
    original_image,
    ground_truth,
    segmentation,
    transformed_segmentation,
    transformation,
):
    """
    Prepares the volumes to be displayed over the normalised NIfTI image.

    IMPORTANT:
    The metrics are computed in the space of the ground truth:
        ground_truth  vs  transformation(segmentation)

    The display, however, is done over the original image of nifti_normalized,
    which is normally in the same space as the original segmentation, not in the
    space of the transformed ground truth.

    For the PNG files this space is therefore used first:
        original NIfTI image  +  original segmentation  +  inversely transformed ground truth

    This avoids masks that only match visually when the selected transformation
    is the identity.
    """
    if original_image.ndim != 3:
        raise ValueError(
            f"The original image must be 3D, but its shape is {original_image.shape}"
        )

    # Main case: nifti_normalized is in the same space as the original segmentation.
    # The image is left untouched and the ground truth is taken to the native space with
    # the inverse of the transformation that aligns segmentation -> ground truth.
    if original_image.shape == segmentation.shape:
        ground_truth_in_nifti_space = apply_inverse_transformation(
            ground_truth,
            transformation,
        )

        if ground_truth_in_nifti_space.shape != original_image.shape:
            raise ValueError(
                "The inversely transformed ground truth does not match the NIfTI image: "
                f"inverse GT={ground_truth_in_nifti_space.shape}, "
                f"image={original_image.shape}"
            )

        return {
            "image": original_image,
            "ground_truth": ground_truth_in_nifti_space,
            "segmentation": segmentation,
            "space_note": "Display in the space of the NIfTI image / original segmentation. Inversely transformed GT.",
            "segmentation_label": "Original segmentation",
            "ground_truth_label": "Reoriented ground truth",
        }

    # Fallback: if the image were actually in the space of the ground truth,
    # it is displayed in the space used to compute the metrics.
    if original_image.shape == ground_truth.shape == transformed_segmentation.shape:
        return {
            "image": original_image,
            "ground_truth": ground_truth,
            "segmentation": transformed_segmentation,
            "space_note": "Display in ground-truth space. Transformed segmentation.",
            "segmentation_label": "Transformed segmentation",
            "ground_truth_label": "Ground truth",
        }

    raise ValueError(
        "The original image does not have a geometry compatible with the display: "
        f"image={original_image.shape}, ground truth={ground_truth.shape}, "
        f"original segmentation={segmentation.shape}, "
        f"transformed segmentation={transformed_segmentation.shape}"
    )


def get_display_limits(image_slice):
    """
    Computes robust display limits, so that extreme values do not hide the
    contrast of the image.
    """
    finite_values = image_slice[np.isfinite(image_slice)]

    if finite_values.size == 0:
        return 0.0, 1.0

    vmin, vmax = np.percentile(finite_values, [1, 99])

    if np.isclose(vmin, vmax):
        vmin = float(np.min(finite_values))
        vmax = float(np.max(finite_values))

    if np.isclose(vmin, vmax):
        vmax = vmin + 1.0

    return float(vmin), float(vmax)


def build_rgba_overlay(gt_slice, seg_slice, alpha_gt=0.60, alpha_seg=0.60, alpha_overlap=0.80):
    """
    Builds an explicit RGBA layer, so that the masks are always visible.

    Colours:
    - Red: ground truth
    - Blue/cyan: transformed segmentation
    - Yellow: overlap of both
    """
    overlay = np.zeros((*gt_slice.shape, 4), dtype=np.float32)

    only_gt = gt_slice & ~seg_slice
    only_seg = seg_slice & ~gt_slice
    overlap = gt_slice & seg_slice

    overlay[only_gt] = [1.0, 0.0, 0.0, alpha_gt]
    overlay[only_seg] = [0.0, 0.75, 1.0, alpha_seg]
    overlay[overlap] = [1.0, 1.0, 0.0, alpha_overlap]

    return overlay


def select_slices_with_mask(ground_truth, transformed_segmentation, num_slices, rng):
    """
    Selects slices that actually contain mask voxels.

    To avoid PNG files that look empty, the slices with positive voxels of the
    ground truth or of the segmentation are found first. If there are many, some
    of them are chosen at random. If there are few, some are repeated to reach
    the requested number.
    """
    mask_union = ground_truth | transformed_segmentation
    mask_area_by_slice = np.count_nonzero(mask_union, axis=(0, 1))
    candidate_slices = np.where(mask_area_by_slice > 0)[0]

    if candidate_slices.size == 0:
        candidate_slices = np.arange(ground_truth.shape[2])

    replace = candidate_slices.size < num_slices
    selected_slices = rng.choice(candidate_slices, size=num_slices, replace=replace)

    # Display order by anatomical position, not by random order.
    return np.sort(selected_slices)


def save_random_overlay_slices(
    original_image,
    ground_truth,
    transformed_segmentation,
    output_patient_dir,
    patient_name,
    case_name,
    num_slices=5,
    rng=None,
    ground_truth_label="Ground truth",
    segmentation_label="Segmentation",
    space_note="",
):
    """
    Saves slices with the ground truth and the segmentation overlaid on the
    original normalised image.

    Output:
        slices/<patient>/slice_XX_zZZZZ.png

    Display:
    - Normalised NIfTI image in grey levels.
    - Ground truth in red.
    - Transformed segmentation in blue/cyan.
    - Overlap in yellow.
    - Additional contours, so that the masks are visible even when they are small.
    """
    if not (original_image.shape == ground_truth.shape == transformed_segmentation.shape):
        raise ValueError(
            "The shapes do not match for the display: "
            f"image={original_image.shape}, "
            f"ground truth={ground_truth.shape}, "
            f"transformed segmentation={transformed_segmentation.shape}"
        )

    if original_image.ndim != 3:
        raise ValueError(
            f"A 3D image was expected for the display, but its shape is {original_image.shape}"
        )

    if rng is None:
        rng = np.random.default_rng(RANDOM_SEED)

    output_patient_dir.mkdir(parents=True, exist_ok=True)

    selected_slices = select_slices_with_mask(
        ground_truth=ground_truth,
        transformed_segmentation=transformed_segmentation,
        num_slices=num_slices,
        rng=rng,
    )

    saved_files = []
    slice_report_lines = []

    for index, z_slice in enumerate(selected_slices, start=1):
        image_slice = np.nan_to_num(original_image[:, :, z_slice])
        gt_slice = ground_truth[:, :, z_slice]
        seg_slice = transformed_segmentation[:, :, z_slice]

        gt_voxels = int(np.count_nonzero(gt_slice))
        seg_voxels = int(np.count_nonzero(seg_slice))
        overlap_voxels = int(np.count_nonzero(gt_slice & seg_slice))

        vmin, vmax = get_display_limits(image_slice)

        image_display = np.rot90(image_slice)
        gt_display = np.rot90(gt_slice)
        seg_display = np.rot90(seg_slice)
        rgba_overlay = np.rot90(build_rgba_overlay(gt_slice, seg_slice))

        fig, ax = plt.subplots(figsize=(8, 8))
        ax.imshow(image_display, cmap="gray", vmin=vmin, vmax=vmax, interpolation="none")
        ax.imshow(rgba_overlay, interpolation="none")

        # The contours make the mask visible even when it covers few pixels.
        if np.any(gt_display):
            ax.contour(gt_display.astype(float), levels=[0.5], colors="red", linewidths=1.8)
        if np.any(seg_display):
            ax.contour(seg_display.astype(float), levels=[0.5], colors="deepskyblue", linewidths=1.8)

        ax.set_title(
            f"{case_name} | slice z={int(z_slice)}\n"
            f"{ground_truth_label}: {gt_voxels} vox | "
            f"{segmentation_label}: {seg_voxels} vox | overlap={overlap_voxels} vox"
        )
        ax.axis("off")

        legend_handles = [
            Patch(facecolor="red", edgecolor="red", alpha=0.65, label=ground_truth_label),
            Patch(facecolor="deepskyblue", edgecolor="deepskyblue", alpha=0.65, label=segmentation_label),
            Patch(facecolor="yellow", edgecolor="yellow", alpha=0.80, label="Overlap"),
        ]
        ax.legend(
            handles=legend_handles,
            loc="lower center",
            bbox_to_anchor=(0.5, -0.08),
            ncol=3,
            frameon=True,
        )

        output_file = output_patient_dir / f"slice_{index:02d}_z{int(z_slice):04d}.png"
        fig.savefig(output_file, dpi=180, bbox_inches="tight")
        plt.close(fig)

        saved_files.append(output_file)
        slice_report_lines.append(
            f"{output_file.name}: z={int(z_slice)}, "
            f"GT={gt_voxels}, SEG={seg_voxels}, OVERLAP={overlap_voxels}"
        )

    report_path = output_patient_dir / "slices_report.txt"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(f"Patient: {patient_name}\n")
        f.write(f"Case: {case_name}\n")
        if space_note:
            f.write(f"Display space: {space_note}\n")
        f.write(f"Red: {ground_truth_label}\n")
        f.write(f"Blue/cyan: {segmentation_label}\n")
        f.write("Yellow: overlap\n\n")
        for line in slice_report_lines:
            f.write(line + "\n")

    return saved_files


def find_single_nifti(folder, valid_extensions=(".nii", ".nii.gz")):
    """
    Finds the single NIfTI file of a folder.
    """
    files = [
        f for f in folder.iterdir()
        if f.is_file() and any(f.name.endswith(ext) for ext in valid_extensions)
    ]

    if len(files) == 0:
        raise FileNotFoundError(f"No NIfTI file found in: {folder}")

    if len(files) > 1:
        raise RuntimeError(f"There is more than one NIfTI file in: {folder}")

    return files[0]


def remove_gt_suffix(folder_name):
    """
    Converts '<patient>_gt' into '<patient>'.
    """
    if folder_name.endswith("_gt"):
        return folder_name[:-3]
    return folder_name.replace("_gt", "")


def safe_div(num, den):
    return num / den if den != 0 else 0.0


def confusion_counts(gt, seg):
    """
    Computes TP, FP, TN and FN.
    """
    tp = np.count_nonzero(gt & seg)
    fp = np.count_nonzero(~gt & seg)
    tn = np.count_nonzero(~gt & ~seg)
    fn = np.count_nonzero(gt & ~seg)

    return int(tp), int(fp), int(tn), int(fn)


def metrics_from_counts(tp, fp, tn, fn):
    """
    Computes the metrics from TP, FP, TN and FN.

    If there are no positives in the ground truth nor in the prediction
    (tp + fp + fn == 0), Dice and Jaccard are set to 1.0, because both masks are
    empty and agree perfectly in the positive class.
    """
    positive_union = tp + fp + fn

    if positive_union == 0:
        dice = 1.0
        jaccard = 1.0
    else:
        dice = safe_div(2 * tp, 2 * tp + fp + fn)
        jaccard = safe_div(tp, positive_union)

    sensitivity = safe_div(tp, tp + fn)
    specificity = safe_div(tn, tn + fp)
    precision = safe_div(tp, tp + fp)
    ppv = precision
    npv = safe_div(tn, tn + fn)
    accuracy = safe_div(tp + tn, tp + fp + tn + fn)

    total_gt_positive = tp + fn
    total_gt_negative = tn + fp
    total_pred_positive = tp + fp
    total_pred_negative = tn + fn

    tp_percent = safe_div(tp, total_gt_positive) * 100
    fp_percent = safe_div(fp, total_pred_positive) * 100
    tn_percent = safe_div(tn, total_gt_negative) * 100
    fn_percent = safe_div(fn, total_gt_positive) * 100

    return {
        "dice": dice,
        "jaccard": jaccard,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "precision": precision,
        "ppv": ppv,
        "npv": npv,
        "accuracy": accuracy,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "tp_percent": tp_percent,
        "fp_percent": fp_percent,
        "tn_percent": tn_percent,
        "fn_percent": fn_percent,
        "total_gt_positive": total_gt_positive,
        "total_gt_negative": total_gt_negative,
        "total_pred_positive": total_pred_positive,
        "total_pred_negative": total_pred_negative,
    }


def extract_surface(mask):
    """
    Extracts the surface of a binary 3D mask.

    The surface is defined as:
        surface = mask & ~binary_erosion(mask)

    If the mask is empty, an empty mask of the same shape is returned.
    """
    mask = np.asarray(mask, dtype=bool)

    if mask.ndim != 3:
        raise ValueError(f"The mask must be 3D, but its shape is {mask.shape}")

    if not np.any(mask):
        return np.zeros_like(mask, dtype=bool)

    eroded = binary_erosion(mask)
    surface = mask & ~eroded

    return surface


def symmetric_surface_distances(ground_truth, segmentation, spacing):
    """
    Computes the symmetric surface distances between two binary masks.

    The distances are computed in mm with the spacing of the NIfTI:
    - GT surface  -> SEG surface
    - SEG surface -> GT surface

    Returns a 1D vector with all the distances concatenated.
    """
    ground_truth = np.asarray(ground_truth, dtype=bool)
    segmentation = np.asarray(segmentation, dtype=bool)
    spacing = tuple(float(x) for x in spacing)

    if ground_truth.shape != segmentation.shape:
        raise ValueError(
            "The masks must have the same shape to compute distances: "
            f"GT={ground_truth.shape}, SEG={segmentation.shape}"
        )

    if ground_truth.ndim != 3:
        raise ValueError(
            f"The masks must be 3D, but the GT shape is {ground_truth.shape}"
        )

    if len(spacing) != 3:
        raise ValueError(f"The spacing must have 3 values, but it is: {spacing}")

    surface_gt = extract_surface(ground_truth)
    surface_seg = extract_surface(segmentation)

    if not np.any(surface_gt) or not np.any(surface_seg):
        raise ValueError(
            "Non-empty surfaces could not be extracted for both masks."
        )

    distance_to_seg = distance_transform_edt(~surface_seg, sampling=spacing)
    distance_to_gt = distance_transform_edt(~surface_gt, sampling=spacing)

    distances_gt_to_seg = distance_to_seg[surface_gt]
    distances_seg_to_gt = distance_to_gt[surface_seg]

    distances = np.concatenate([distances_gt_to_seg, distances_seg_to_gt])

    if distances.size == 0:
        raise ValueError("The vector of surface distances is empty.")

    return distances


def calculate_surface_metrics(ground_truth, segmentation, spacing):
    """
    Computes ASD, MSD and H95 in mm.

    In this script:
    - ASD = mean of the symmetric surface distances.
    - MSD = ASD.
    - H95 = 95th percentile of the symmetric surface distances.

    Empty masks:
    - Empty GT and empty SEG: ASD/MSD/H95 = 0.0 mm and valid=True.
    - Only one of them empty: ASD/MSD/H95 = np.nan and valid=False.
    """
    gt_empty = not np.any(ground_truth)
    seg_empty = not np.any(segmentation)

    if gt_empty and seg_empty:
        return {
            "asd": 0.0,
            "msd": 0.0,
            "h95": 0.0,
            "surface_distances_valid": True,
            "surface_distances_note": (
                "GT and segmentation are empty; "
                "ASD/MSD/H95 are set to 0.0 mm."
            ),
        }

    if gt_empty or seg_empty:
        if gt_empty:
            note = (
                "The ground truth is empty and the segmentation is not; "
                "the surface distances are not valid."
            )
        else:
            note = (
                "The segmentation is empty and the ground truth is not; "
                "the surface distances are not valid."
            )

        return {
            "asd": np.nan,
            "msd": np.nan,
            "h95": np.nan,
            "surface_distances_valid": False,
            "surface_distances_note": note,
        }

    try:
        distances = symmetric_surface_distances(
            ground_truth=ground_truth,
            segmentation=segmentation,
            spacing=spacing,
        )

        asd = float(np.mean(distances))
        h95 = float(np.percentile(distances, 95))

        return {
            "asd": asd,
            "msd": asd,
            "h95": h95,
            "surface_distances_valid": True,
            "surface_distances_note": "",
        }

    except Exception as exc:
        return {
            "asd": np.nan,
            "msd": np.nan,
            "h95": np.nan,
            "surface_distances_valid": False,
            "surface_distances_note": (
                "Error while computing the surface distances: "
                f"{exc}"
            ),
        }


def format_metric_value(value, decimals=4, suffix=""):
    """
    Formats numeric metrics, allowing np.nan values.
    """
    try:
        if value is None or not np.isfinite(value):
            return "nan"
    except TypeError:
        return "nan"

    return f"{float(value):.{decimals}f}{suffix}"


def apply_transformation(segmentation, transformation):
    """
    Applies a transformation to a volume.

    A transformation is defined as:
    1. permutation of the axes
    2. flips of the already permuted axes
    """
    transformed = np.transpose(segmentation, transformation["perm"])

    for axis in transformation["flip_axes"]:
        transformed = np.flip(transformed, axis=axis)

    return transformed


def apply_inverse_transformation(transformed_volume, transformation):
    """
    Applies the inverse transformation.

    If the direct transformation takes:
        original segmentation -> ground-truth space

    this function takes:
        ground truth -> space of the original segmentation / nifti_normalized

    Inverse order:
    1. undo the flips
    2. undo the permutation of the axes
    """
    restored = transformed_volume

    # A flip is its own inverse. It is applied to the same axes because
    # the flips of the direct transformation happen after the permutation.
    for axis in transformation["flip_axes"]:
        restored = np.flip(restored, axis=axis)

    inverse_perm = tuple(np.argsort(transformation["perm"]))
    restored = np.transpose(restored, inverse_perm)

    return restored


def alignment_from_affines(segmentation_img, ground_truth_img):
    """
    Finds the transformation that takes the segmentation onto the voxel grid of
    the ground truth, from the affine matrices of the two NIfTI files.

    The transformation is an axis permutation followed by flips of the permuted
    axes (the form used by apply_transformation()). It is derived from the
    orientation of the voxel axes in the two affine matrices
    (nibabel.orientations). After it is applied, the shape of the segmentation
    must equal that of the ground truth and the two affine matrices must agree
    within AFFINE_TOLERANCE_MM; otherwise the two masks are not on the same voxel
    grid and a ValueError is raised, so that the case is not evaluated.
    """
    seg_affine = segmentation_img.affine
    gt_affine = ground_truth_img.affine
    seg_shape = tuple(int(n) for n in segmentation_img.shape[:3])
    gt_shape = tuple(int(n) for n in ground_truth_img.shape[:3])

    ornt = ornt_transform(io_orientation(seg_affine), io_orientation(gt_affine))
    perm = tuple(int(axis) for axis in np.argsort(ornt[:, 0]))
    flip_axes = tuple(axis for axis in range(3) if ornt[perm[axis], 1] < 0)

    transformed_shape = tuple(seg_shape[axis] for axis in perm)
    if transformed_shape != gt_shape:
        raise ValueError(
            f"After reorientation the segmentation has shape {transformed_shape}, "
            f"but the ground truth has shape {gt_shape}"
        )

    transformed_affine = seg_affine @ inv_ornt_aff(ornt, seg_shape)
    affine_max_diff = float(np.abs(transformed_affine - gt_affine).max())
    if affine_max_diff > AFFINE_TOLERANCE_MM:
        raise ValueError(
            "The segmentation and the ground truth are not on the same voxel grid "
            "(maximum difference of the affine matrices after reorientation = "
            f"{affine_max_diff:.4g} mm; axes {''.join(aff2axcodes(seg_affine))} "
            f"versus {''.join(aff2axcodes(gt_affine))})"
        )

    return {
        "name": f"perm={perm}_flip_axes={flip_axes if flip_axes else 'none'}",
        "perm": perm,
        "flip_axes": flip_axes,
        "segmentation_axcodes": "".join(aff2axcodes(seg_affine)),
        "ground_truth_axcodes": "".join(aff2axcodes(gt_affine)),
        "affine_max_diff_mm": affine_max_diff,
    }


def summarize_surface_metrics(patient_results):
    """
    Summarises ASD/MSD and H95 over the cohort using only the valid cases.

    Global surface metrics are not computed from TP/FP/TN/FN, because that would
    not be geometrically correct.
    """
    valid_asd = []
    valid_h95 = []

    for result in patient_results:
        metrics = result.get("metrics", {})
        if not metrics.get("surface_distances_valid", False):
            continue

        asd = metrics.get("asd", np.nan)
        h95 = metrics.get("h95", np.nan)

        if np.isfinite(asd) and np.isfinite(h95):
            valid_asd.append(float(asd))
            valid_h95.append(float(h95))

    valid_asd = np.asarray(valid_asd, dtype=float)
    valid_h95 = np.asarray(valid_h95, dtype=float)

    if valid_asd.size == 0:
        return {
            "num_valid_surface_cases": 0,
            "asd_mean": np.nan,
            "asd_std": np.nan,
            "asd_median": np.nan,
            "h95_mean": np.nan,
            "h95_std": np.nan,
            "h95_median": np.nan,
        }

    return {
        "num_valid_surface_cases": int(valid_asd.size),
        "asd_mean": float(np.mean(valid_asd)),
        "asd_std": float(np.std(valid_asd)),
        "asd_median": float(np.median(valid_asd)),
        "h95_mean": float(np.mean(valid_h95)),
        "h95_std": float(np.std(valid_h95)),
        "h95_median": float(np.median(valid_h95)),
    }


def save_transformations_txt(output_path, patient_results, skipped_cases):
    """
    Saves a separate TXT file with the transformation used for each patient.
    """
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("============================================\n")
        f.write("TRANSFORMATIONS USED FOR EACH PATIENT\n")
        f.write("============================================\n\n")

        f.write("Transformation of each patient:\n")
        f.write("- The segmentation is taken to the voxel grid of the ground truth with the axis\n")
        f.write("  permutation and flips given by the affine matrices of the two NIfTI files.\n")
        f.write(f"- A case is skipped if the two grids differ by more than {AFFINE_TOLERANCE_MM} mm.\n\n")

        f.write(f"Patients processed successfully: {len(patient_results)}\n")
        f.write(f"Patients skipped because of errors: {len(skipped_cases)}\n\n")

        f.write("============================================\n")
        f.write("DETAILS FOR EACH PATIENT\n")
        f.write("============================================\n\n")

        for result in patient_results:
            f.write("--------------------------------------------\n")
            f.write(f"Group:          {result['group']}\n")
            f.write(f"Patient:        {result['patient']}\n")
            f.write(f"Case:           {result['case_name']}\n")
            f.write(f"Transformation: {result['transformation_name']}\n")
            f.write(f"Permutation:    {result['transformation_perm']}\n")
            f.write(f"Flipped axes:   {result['transformation_flip_axes']}\n\n")

        if skipped_cases:
            f.write("============================================\n")
            f.write("SKIPPED CASES\n")
            f.write("============================================\n\n")

            for case_name, reason in skipped_cases:
                f.write(f"{case_name}: {reason}\n")


def save_results_txt(output_path, patient_results, global_metrics, skipped_cases, slice_warnings=None):
    """
    Saves a separate TXT file with:
    - global metrics based on TP/FP/TN/FN;
    - summary of the surface metrics over the cohort, from the valid patients;
    - metrics of every patient;
    - skipped cases.

    The transformations are not included: they are saved in their own TXT file.
    """
    if slice_warnings is None:
        slice_warnings = []

    surface_summary = summarize_surface_metrics(patient_results)

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("============================================\n")
        f.write("COMPARISON OF NIFTI MASKS: RESULTS\n")
        f.write("============================================\n\n")

        f.write("============================================\n")
        f.write("GLOBAL METRICS\n")
        f.write("============================================\n\n")

        f.write(f"Patients processed successfully: {len(patient_results)}\n")
        f.write(f"Patients skipped because of errors: {len(skipped_cases)}\n\n")

        f.write(f"Global Dice:                 {global_metrics['dice']:.4f}\n")
        f.write(f"Global Jaccard:              {global_metrics['jaccard']:.4f}\n")
        f.write(f"Global sensitivity / recall: {global_metrics['sensitivity']:.4f}\n")
        f.write(f"Global specificity:          {global_metrics['specificity']:.4f}\n")
        f.write(f"Global precision:            {global_metrics['precision']:.4f}\n")
        f.write(f"Global PPV:                  {global_metrics['ppv']:.4f}\n")
        f.write(f"Global NPV:                  {global_metrics['npv']:.4f}\n")
        f.write(f"Global accuracy:             {global_metrics['accuracy']:.4f}\n\n")

        f.write("Global counts:\n")
        f.write(f"TP: {global_metrics['tp']}\n")
        f.write(f"FP: {global_metrics['fp']}\n")
        f.write(f"TN: {global_metrics['tn']}\n")
        f.write(f"FN: {global_metrics['fn']}\n\n")

        f.write("NOTE ON THE SURFACE METRICS:\n")
        f.write("H95, ASD and MSD are not computed globally from TP/FP/TN/FN.\n")
        f.write("The following cohort summary uses only valid per-patient values.\n\n")

        f.write("============================================\n")
        f.write("SUMMARY OF THE SURFACE METRICS OVER THE COHORT\n")
        f.write("============================================\n\n")

        f.write(
            "Valid cases for the surface metrics: "
            f"{surface_summary['num_valid_surface_cases']}\n"
        )
        f.write(
            "ASD mean ± standard deviation: "
            f"{format_metric_value(surface_summary['asd_mean'], suffix=' mm')} ± "
            f"{format_metric_value(surface_summary['asd_std'], suffix=' mm')}\n"
        )
        f.write(
            "ASD median: "
            f"{format_metric_value(surface_summary['asd_median'], suffix=' mm')}\n"
        )
        f.write(
            "H95 mean ± standard deviation: "
            f"{format_metric_value(surface_summary['h95_mean'], suffix=' mm')} ± "
            f"{format_metric_value(surface_summary['h95_std'], suffix=' mm')}\n"
        )
        f.write(
            "H95 median: "
            f"{format_metric_value(surface_summary['h95_median'], suffix=' mm')}\n\n"
        )

        f.write("============================================\n")
        f.write("METRICS OF EVERY PATIENT\n")
        f.write("============================================\n\n")

        for result in patient_results:
            m = result["metrics"]

            f.write("--------------------------------------------\n")
            f.write(f"Group:    {result['group']}\n")
            f.write(f"Patient:  {result['patient']}\n")
            f.write(f"Case:     {result['case_name']}\n")
            f.write(f"Slices:   {result.get('slices_dir', 'not generated')}\n\n")

            f.write(f"Dice:                  {m['dice']:.4f}\n")
            f.write(f"Jaccard:               {m['jaccard']:.4f}\n")
            f.write(f"Sensitivity / recall:  {m['sensitivity']:.4f}\n")
            f.write(f"Specificity:           {m['specificity']:.4f}\n")
            f.write(f"Precision:             {m['precision']:.4f}\n")
            f.write(f"PPV:                   {m['ppv']:.4f}\n")
            f.write(f"NPV:                   {m['npv']:.4f}\n")
            f.write(f"Accuracy:              {m['accuracy']:.4f}\n")
            f.write(
                "ASD / MSD:             "
                f"{format_metric_value(m.get('asd', np.nan), suffix=' mm')}\n"
            )
            f.write(
                "H95:                   "
                f"{format_metric_value(m.get('h95', np.nan), suffix=' mm')}\n"
            )
            f.write(
                "Valid surface distances: "
                f"{m.get('surface_distances_valid', False)}\n"
            )

            surface_note = m.get("surface_distances_note", "")
            if surface_note:
                f.write(f"Note on the surface distances: {surface_note}\n")

            f.write("\n")
            f.write(f"TP: {m['tp']} ({m['tp_percent']:.2f} % of the real positives)\n")
            f.write(f"FP: {m['fp']} ({m['fp_percent']:.2f} % of the predicted positives)\n")
            f.write(f"TN: {m['tn']} ({m['tn_percent']:.2f} % of the real negatives)\n")
            f.write(f"FN: {m['fn']} ({m['fn_percent']:.2f} % of the real positives)\n\n")

        if slice_warnings:
            f.write("============================================\n")
            f.write("WARNINGS WHILE SAVING THE SLICES\n")
            f.write("============================================\n\n")

            for case_name, reason in slice_warnings:
                f.write(f"{case_name}: {reason}\n")

        if skipped_cases:
            f.write("============================================\n")
            f.write("SKIPPED CASES\n")
            f.write("============================================\n\n")

            for case_name, reason in skipped_cases:
                f.write(f"{case_name}: {reason}\n")


def main():
    root_dir = Path(__file__).resolve().parent.parent

    gt_root = root_dir / "Ground_truth"
    seg_root = root_dir / "segmentation"
    nifti_norm_root = root_dir / "nifti_normalized"
    output_dir = root_dir / "results_all_bones"
    slices_dir = output_dir / "slices"
    output_dir.mkdir(parents=True, exist_ok=True)
    slices_dir.mkdir(parents=True, exist_ok=True)

    output_results_txt = output_dir / "metrics_results.txt"
    output_transformations_txt = output_dir / "transformations_per_patient.txt"

    if not gt_root.exists():
        raise FileNotFoundError(f"Folder not found: {gt_root}")

    if not seg_root.exists():
        raise FileNotFoundError(f"Folder not found: {seg_root}")

    if not nifti_norm_root.exists():
        raise FileNotFoundError(f"Folder not found: {nifti_norm_root}")

    global_tp = 0
    global_fp = 0
    global_tn = 0
    global_fn = 0

    patient_results = []
    skipped_cases = []
    slice_warnings = []
    rng = np.random.default_rng(RANDOM_SEED)

    for gt_group in GT_SUBFOLDERS:
        gt_group_path = gt_root / gt_group

        if not gt_group_path.exists():
            skipped_cases.append((gt_group, "This subfolder does not exist in Ground_truth"))
            continue

        for patient_gt_dir in sorted(gt_group_path.iterdir()):
            if not patient_gt_dir.is_dir():
                continue

            patient_name = remove_gt_suffix(patient_gt_dir.name)
            case_name = f"{gt_group}/{patient_name}"

            try:
                gt_path = find_single_nifti(
                    patient_gt_dir,
                    valid_extensions=(".nii", ".nii.gz")
                )

                seg_patient_dir = seg_root / patient_name

                if not seg_patient_dir.exists():
                    raise FileNotFoundError(
                        f"Segmentation folder not found for {patient_name}"
                    )

                seg_path = find_single_nifti(
                    seg_patient_dir,
                    valid_extensions=(".nii.gz", ".nii")
                )

                ground_truth, gt_spacing = load_nifti_binary(gt_path)
                segmentation, seg_spacing = load_nifti_binary(seg_path)

                # The surface distances use the spacing of the ground truth, because
                # the comparison is done on its voxel grid.
                if len(gt_spacing) != 3:
                    raise ValueError(
                        f"Invalid ground-truth spacing for {case_name}: {gt_spacing}"
                    )

                # Segmentation -> voxel grid of the ground truth (affine matrices)
                transformation = alignment_from_affines(
                    segmentation_img=nib.load(str(seg_path)),
                    ground_truth_img=nib.load(str(gt_path)),
                )
                transformed_segmentation = apply_transformation(
                    segmentation,
                    transformation
                )
                metrics = metrics_from_counts(*confusion_counts(ground_truth, transformed_segmentation))

                surface_metrics = calculate_surface_metrics(
                    ground_truth=ground_truth,
                    segmentation=transformed_segmentation,
                    spacing=gt_spacing,
                )
                metrics.update(surface_metrics)
                metrics["gt_spacing_mm"] = gt_spacing
                metrics["seg_spacing_mm"] = seg_spacing

                slices_patient_dir = slices_dir / patient_name
                saved_slices = []

                try:
                    original_image_path = find_normalized_image(
                        nifti_norm_root,
                        patient_name
                    )
                    original_image = load_nifti_image(original_image_path)
                    visualization_data = prepare_visualization_data_for_overlay(
                        original_image=original_image,
                        ground_truth=ground_truth,
                        segmentation=segmentation,
                        transformed_segmentation=transformed_segmentation,
                        transformation=transformation,
                    )

                    saved_slices = save_random_overlay_slices(
                        original_image=visualization_data["image"],
                        ground_truth=visualization_data["ground_truth"],
                        transformed_segmentation=visualization_data["segmentation"],
                        output_patient_dir=slices_patient_dir,
                        patient_name=patient_name,
                        case_name=case_name,
                        num_slices=5,
                        rng=rng,
                        ground_truth_label=visualization_data["ground_truth_label"],
                        segmentation_label=visualization_data["segmentation_label"],
                        space_note=visualization_data["space_note"],
                    )
                except Exception as e_slices:
                    slice_warnings.append((case_name, str(e_slices)))
                    print(f"[WARNING] The slices of {case_name} could not be saved: {e_slices}")

                global_tp += metrics["tp"]
                global_fp += metrics["fp"]
                global_tn += metrics["tn"]
                global_fn += metrics["fn"]

                patient_results.append({
                    "group": gt_group,
                    "patient": patient_name,
                    "case_name": case_name,
                    "transformation_name": transformation["name"],
                    "transformation_perm": transformation["perm"],
                    "transformation_flip_axes": (
                        transformation["flip_axes"]
                        if transformation["flip_axes"]
                        else "none"
                    ),
                    "slices_dir": str(slices_patient_dir),
                    "num_saved_slices": len(saved_slices),
                    "metrics": metrics,
                })

                print(f"[OK] {case_name}")
                print(f"     Transformation: {transformation['name']}")
                print(
                    f"     Dice={metrics['dice']:.4f}, "
                    f"Jaccard={metrics['jaccard']:.4f}, "
                    f"ASD/MSD={format_metric_value(metrics.get('asd', np.nan), suffix=' mm')}, "
                    f"H95={format_metric_value(metrics.get('h95', np.nan), suffix=' mm')}"
                )
                print(
                    "     Valid surface distances: "
                    f"{metrics.get('surface_distances_valid', False)}"
                )
                if metrics.get("surface_distances_note", ""):
                    print(f"     Note: {metrics['surface_distances_note']}")
                print(f"     Slices saved: {len(saved_slices)} in {slices_patient_dir}")
                print()

            except Exception as e:
                skipped_cases.append((case_name, str(e)))
                print(f"[ERROR] {case_name}: {e}")
                print()

    global_metrics = metrics_from_counts(
        global_tp,
        global_fp,
        global_tn,
        global_fn
    )

    save_results_txt(
        output_path=output_results_txt,
        patient_results=patient_results,
        global_metrics=global_metrics,
        skipped_cases=skipped_cases,
        slice_warnings=slice_warnings
    )

    save_transformations_txt(
        output_path=output_transformations_txt,
        patient_results=patient_results,
        skipped_cases=skipped_cases
    )

    surface_summary = summarize_surface_metrics(patient_results)

    print("============================================")
    print("GLOBAL METRICS")
    print("============================================")
    print(f"Global Dice:          {global_metrics['dice']:.4f}")
    print(f"Global Jaccard:       {global_metrics['jaccard']:.4f}")
    print(f"Global sensitivity:   {global_metrics['sensitivity']:.4f}")
    print(f"Global specificity:   {global_metrics['specificity']:.4f}")
    print(f"Global precision:     {global_metrics['precision']:.4f}")
    print(f"Global PPV:           {global_metrics['ppv']:.4f}")
    print(f"Global NPV:           {global_metrics['npv']:.4f}")
    print()

    print("============================================")
    print("SUMMARY OF THE SURFACE METRICS OVER THE COHORT")
    print("============================================")
    print(
        "Valid cases for the surface metrics: "
        f"{surface_summary['num_valid_surface_cases']}"
    )
    print(
        "ASD mean ± standard deviation: "
        f"{format_metric_value(surface_summary['asd_mean'], suffix=' mm')} ± "
        f"{format_metric_value(surface_summary['asd_std'], suffix=' mm')}"
    )
    print(
        "ASD median: "
        f"{format_metric_value(surface_summary['asd_median'], suffix=' mm')}"
    )
    print(
        "H95 mean ± standard deviation: "
        f"{format_metric_value(surface_summary['h95_mean'], suffix=' mm')} ± "
        f"{format_metric_value(surface_summary['h95_std'], suffix=' mm')}"
    )
    print(
        "H95 median: "
        f"{format_metric_value(surface_summary['h95_median'], suffix=' mm')}"
    )
    print()

    print("TXT files written:")
    print(f"Results:         {output_results_txt}")
    print(f"Transformations: {output_transformations_txt}")
    print()
    print(f"Folder with the slices: {slices_dir}")
    if slice_warnings:
        print(f"Warnings while saving the slices: {len(slice_warnings)}")


if __name__ == "__main__":
    main()
