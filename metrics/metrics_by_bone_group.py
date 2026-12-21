"""
Metrics by bone group: comparison of the automatic bone marrow masks with the
expert masks, restricted to the voxels of each group of bones.

The bone groups are built from the file names of the TotalSegmentator masks of
each patient (totalseg_bones/<patient>_u/): the group is the first word before
the first "_".

Examples:
    clavicula_left.nii.gz     -> group clavicula
    clavicula_right.nii.gz    -> group clavicula
    rib_left_1.nii.gz         -> group rib
    rib_right_1.nii.gz        -> group rib
    vertebrae_T1.nii.gz       -> group vertebrae
    sternum.nii.gz            -> group sternum

For every patient, the automatic segmentation and the ground truth (GT) are
first put on the same voxel grid with the axis permutation and flips given by
the affine matrices of the two NIfTI files. Then, for every bone group, all the
individual masks of the group are merged (logical OR) and the metrics are
computed only inside that grouped region of interest (ROI). Surface metrics (ASD and H95, in mm) are
computed in the same space and inside the same ROI as Dice and Jaccard.

The script writes results for every patient and bone group, global summaries,
summaries by bone group and a comparison between the OLD and NEW sets of
expert masks (NEW pools NEW_1 and NEW_2).

Implementation notes:
- The TotalSegmentator masks are reoriented to the voxel grid of the
  segmentation with their affine matrices. A group whose masks are not on the
  grid of the segmentation is not evaluated and is reported.
- When the GT and the segmentation are both empty inside a ROI, Dice and
  Jaccard are 1.0 by convention, sensitivity and PPV are 0, and ASD and H95
  are NaN (not 0.0 mm), so that these cases do not enter the averages of the
  surface metrics. An empty ROI is listed among the warnings.

Expected data layout (in the parent folder of the folder that contains this
script):
    Ground_truth/{OLD,NEW_1,NEW_2}/<patient>_gt/      one NIfTI: expert mask
    segmentation/<patient>/                           one NIfTI: final marrow mask of the pipeline
    totalseg_bones/<patient>_u/                       TotalSegmentator masks of the selected bones
    nifti_normalized/<patient>_normalized.nii.gz      windowed CT (step 2), used to check the geometry
Outputs: results_by_bone_group/ (CSV and TXT files, listed at the end of main()).
"""

from pathlib import Path
from collections import defaultdict
import csv

import nibabel as nib
from nibabel.orientations import aff2axcodes, apply_orientation, inv_ornt_aff, io_orientation, ornt_transform
import numpy as np

try:
    from scipy.ndimage import binary_erosion, distance_transform_edt
except ImportError as exc:
    raise ImportError(
        "This script needs scipy to compute ASD and H95. "
        "Install it with: pip install scipy"
    ) from exc


GT_SUBFOLDERS = ["OLD", "NEW_1", "NEW_2"]

# Maximum difference (mm) allowed between the affine matrices of two masks, after
# reorientation, for them to be considered on the same voxel grid.
AFFINE_TOLERANCE_MM = 0.01
NEW_GROUPS = {"NEW_1", "NEW_2"}

METRIC_KEYS = [
    "dice",
    "jaccard",
    "sensitivity",
    "specificity",
    "precision",
    "ppv",
    "npv",
    "accuracy",
    "tp_percent",
    "fp_percent",
    "tn_percent",
    "fn_percent",
]

SURFACE_METRIC_KEYS = [
    "asd_mm",
    "h95_mm",
    "surface_distances_valid",
    "surface_distance_note",
]

SURFACE_SUMMARY_KEYS = [
    "n_surface_valid",
    "asd_mean_mm",
    "asd_std_mm",
    "asd_median_mm",
    "h95_mean_mm",
    "h95_std_mm",
    "h95_median_mm",
]

COUNT_KEYS = [
    "roi_voxels",
    "total_gt_positive",
    "total_gt_negative",
    "total_pred_positive",
    "total_pred_negative",
    "tp",
    "fp",
    "tn",
    "fn",
]


# -------------------------------------------------------------------------
# Loading and finding files
# -------------------------------------------------------------------------

def load_nifti_binary(file_path):
    """
    Loads a NIfTI mask, binarises it and returns its physical spacing.

    - Mask: values > 0 become True, the rest False.
    - Spacing: img.header.get_zooms()[:3], in mm.

    Returns
    -------
    mask : np.ndarray bool
        Binary 3D mask.
    spacing : tuple[float, float, float]
        Physical size of the voxel along each spatial axis, in mm.
    """
    img = nib.load(str(file_path))
    data = img.get_fdata()

    if data.ndim != 3:
        raise ValueError(
            f"A 3D mask was expected, but the shape of {file_path} is {data.shape}"
        )

    spacing = tuple(float(v) for v in img.header.get_zooms()[:3])

    if len(spacing) != 3:
        raise ValueError(
            f"A valid 3D spacing could not be obtained for {file_path}: {spacing}"
        )

    return data > 0, spacing


def get_nifti_shape(file_path):
    """
    Returns the spatial shape of a NIfTI file.
    """
    img = nib.load(str(file_path))
    shape = img.shape

    if len(shape) < 3:
        raise ValueError(f"The file {file_path} does not have a valid 3D spatial shape")

    return tuple(shape[:3])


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


def find_bone_folder(bones_root, patient_name):
    """
    Finds the folder with the bone masks of a patient.

    Expected folder:
        totalseg_bones/<patient>_u/

    As a fallback, totalseg_bones/<patient>/ is also accepted, in case a patient
    was saved without the suffix _u.
    """
    candidates = [
        bones_root / f"{patient_name}_u",
        bones_root / patient_name,
    ]

    for candidate in candidates:
        if candidate.exists() and candidate.is_dir():
            return candidate

    raise FileNotFoundError(
        "Bone mask folder not found for "
        f"{patient_name}. Paths tried: {', '.join(str(c) for c in candidates)}"
    )


def list_bone_masks(bone_folder):
    """
    Lists the individual bone masks of the patient folder.
    """
    bone_files = [
        f for f in bone_folder.iterdir()
        if f.is_file() and (f.name.endswith(".nii") or f.name.endswith(".nii.gz"))
    ]

    return sorted(bone_files, key=lambda p: p.name)


def strip_nifti_extension(filename):
    """
    Removes the extension .nii or .nii.gz.
    """
    if filename.endswith(".nii.gz"):
        return filename[:-7]
    if filename.endswith(".nii"):
        return filename[:-4]
    return filename


def bone_group_from_filename(filename):
    """
    Gets the anatomical group from the name of the mask.

    Rule:
        first word before the first "_".

    If there is no "_", the whole name without extension is used.
    """
    stem = strip_nifti_extension(filename)
    return stem.split("_", 1)[0]


def group_bone_files_by_prefix(bone_files):
    """
    Groups the bone masks by anatomical prefix.
    """
    grouped = defaultdict(list)

    for bone_file in bone_files:
        bone_group = bone_group_from_filename(bone_file.name)
        grouped[bone_group].append(bone_file)

    return dict(sorted(grouped.items()))


def remove_gt_suffix(folder_name):
    """
    Converts '<patient>_gt' into '<patient>'.
    """
    if folder_name.endswith("_gt"):
        return folder_name[:-3]
    return folder_name.replace("_gt", "")


def cohort_from_gt_group(gt_group):
    """
    Pools NEW_1 and NEW_2 into a single cohort, NEW.
    """
    if gt_group in NEW_GROUPS:
        return "NEW"
    return gt_group


# -------------------------------------------------------------------------
# Metrics
# -------------------------------------------------------------------------

def safe_div(num, den):
    return num / den if den != 0 else 0.0


def empty_aggregate():
    return {
        "roi_voxels": 0,
        "tp": 0,
        "fp": 0,
        "tn": 0,
        "fn": 0,
        "n_comparisons": 0,
    }


def add_to_aggregate(aggregate, metrics):
    """
    Adds the counts of one patient-bone group comparison to an accumulator.
    """
    for key in ["roi_voxels", "tp", "fp", "tn", "fn"]:
        aggregate[key] += int(metrics[key])
    aggregate["n_comparisons"] += 1


def confusion_counts(gt, seg):
    """
    Computes TP, FP, TN and FN over the whole volume.
    """
    tp = np.count_nonzero(gt & seg)
    fp = np.count_nonzero(~gt & seg)
    tn = np.count_nonzero(~gt & ~seg)
    fn = np.count_nonzero(gt & ~seg)

    return int(tp), int(fp), int(tn), int(fn)


def confusion_counts_in_roi(gt, seg, roi_mask):
    """
    Computes TP, FP, TN and FN only inside a ROI.

    In this script, the ROI is the union of all the individual masks of one
    anatomical group.
    """
    if not (gt.shape == seg.shape == roi_mask.shape):
        raise ValueError(
            "The shapes do not match for the comparison inside the ROI: "
            f"GT={gt.shape}, SEG={seg.shape}, ROI={roi_mask.shape}"
        )

    roi_voxels = int(np.count_nonzero(roi_mask))

    if roi_voxels == 0:
        return {
            "roi_voxels": 0,
            "tp": 0,
            "fp": 0,
            "tn": 0,
            "fn": 0,
        }

    gt_roi = gt[roi_mask]
    seg_roi = seg[roi_mask]

    tp = np.count_nonzero(gt_roi & seg_roi)
    fp = np.count_nonzero(~gt_roi & seg_roi)
    tn = np.count_nonzero(~gt_roi & ~seg_roi)
    fn = np.count_nonzero(gt_roi & ~seg_roi)

    return {
        "roi_voxels": roi_voxels,
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
    }


def metrics_from_counts(tp, fp, tn, fn, roi_voxels=None):
    """
    Computes the metrics from TP, FP, TN and FN.

    If the GT and the segmentation are empty in the evaluated region
    (TP=FP=FN=0), Dice and Jaccard are set to 1.0, because both masks agree
    perfectly when there are no positives.
    """
    overlap_denominator = 2 * tp + fp + fn
    union_denominator = tp + fp + fn

    dice = 1.0 if overlap_denominator == 0 else (2 * tp) / overlap_denominator
    jaccard = 1.0 if union_denominator == 0 else tp / union_denominator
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

    if roi_voxels is None:
        roi_voxels = tp + fp + tn + fn

    return {
        "roi_voxels": int(roi_voxels),
        "dice": dice,
        "jaccard": jaccard,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "precision": precision,
        "ppv": ppv,
        "npv": npv,
        "accuracy": accuracy,
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
        "tp_percent": tp_percent,
        "fp_percent": fp_percent,
        "tn_percent": tn_percent,
        "fn_percent": fn_percent,
        "total_gt_positive": int(total_gt_positive),
        "total_gt_negative": int(total_gt_negative),
        "total_pred_positive": int(total_pred_positive),
        "total_pred_negative": int(total_pred_negative),
    }


def metrics_from_roi_counts(counts):
    return metrics_from_counts(
        counts["tp"],
        counts["fp"],
        counts["tn"],
        counts["fn"],
        roi_voxels=counts["roi_voxels"],
    )


def metrics_from_aggregate(aggregate):
    return metrics_from_counts(
        aggregate["tp"],
        aggregate["fp"],
        aggregate["tn"],
        aggregate["fn"],
        roi_voxels=aggregate["roi_voxels"],
    )


def extract_mask_surface(mask):
    """
    Extracts the surface of a binary 3D mask.

    The surface is defined as:
        surface = mask AND NOT erosion(mask)

    For empty masks, an empty surface mask is returned.
    """
    mask = np.asarray(mask, dtype=bool)

    if mask.ndim != 3:
        raise ValueError(f"A 3D mask was expected, but its shape is {mask.shape}")

    if not np.any(mask):
        return np.zeros_like(mask, dtype=bool)

    eroded = binary_erosion(mask)
    return mask & ~eroded


def symmetric_surface_distances(ground_truth, segmentation, spacing):
    """
    Computes the symmetric surface distances between the GT and the segmentation.

    Two directions are computed:
    - GT surface  -> SEG surface
    - SEG surface -> GT surface

    The distances are returned concatenated, in mm, using
    distance_transform_edt(..., sampling=spacing).
    """
    ground_truth = np.asarray(ground_truth, dtype=bool)
    segmentation = np.asarray(segmentation, dtype=bool)
    spacing = tuple(float(v) for v in spacing)

    if ground_truth.shape != segmentation.shape:
        raise ValueError(
            "The shapes do not match for the surface metrics: "
            f"GT={ground_truth.shape}, SEG={segmentation.shape}"
        )

    if len(spacing) != 3:
        raise ValueError(f"The spacing must have 3 components, received: {spacing}")

    gt_surface = extract_mask_surface(ground_truth)
    seg_surface = extract_mask_surface(segmentation)

    if not np.any(gt_surface) or not np.any(seg_surface):
        return np.array([], dtype=float)

    distance_to_seg = distance_transform_edt(~seg_surface, sampling=spacing)
    distance_to_gt = distance_transform_edt(~gt_surface, sampling=spacing)

    distances_gt_to_seg = distance_to_seg[gt_surface]
    distances_seg_to_gt = distance_to_gt[seg_surface]

    return np.concatenate([distances_gt_to_seg, distances_seg_to_gt]).astype(float)


def calculate_surface_metrics(ground_truth, segmentation, spacing):
    """
    Computes ASD and H95 in mm, with a robust handling of empty masks.

    Important:
    - ASD and H95 are only valid if both masks have a surface.
    - If the GT and the SEG are both empty inside the ROI, 0.0 mm is not forced:
      NaN is returned, so that these cases do not enter the global averages.
    - If only one mask is empty, NaN is returned as well.
    """
    ground_truth = np.asarray(ground_truth, dtype=bool)
    segmentation = np.asarray(segmentation, dtype=bool)

    gt_empty = not np.any(ground_truth)
    seg_empty = not np.any(segmentation)

    if gt_empty and seg_empty:
        return {
            "asd_mm": np.nan,
            "h95_mm": np.nan,
            "surface_distances_valid": False,
            "surface_distance_note": (
                "Invalid surface distances: GT and segmentation are empty "
                "inside the ROI; there are no surfaces to compare."
            ),
        }

    if gt_empty or seg_empty:
        return {
            "asd_mm": np.nan,
            "h95_mm": np.nan,
            "surface_distances_valid": False,
            "surface_distance_note": (
                "Invalid surface distances: only one of the two "
                "masks is empty inside the ROI."
            ),
        }

    distances = symmetric_surface_distances(ground_truth, segmentation, spacing)

    if distances.size == 0:
        return {
            "asd_mm": np.nan,
            "h95_mm": np.nan,
            "surface_distances_valid": False,
            "surface_distance_note": (
                "Invalid surface distances: non-empty surfaces could not "
                "be extracted."
            ),
        }

    return {
        "asd_mm": float(np.mean(distances)),
        "h95_mm": float(np.percentile(distances, 95)),
        "surface_distances_valid": True,
        "surface_distance_note": "",
    }


def invalid_surface_metrics(note):
    """
    Builds an invalid surface-metric result without stopping the run.
    """
    return {
        "asd_mm": np.nan,
        "h95_mm": np.nan,
        "surface_distances_valid": False,
        "surface_distance_note": note,
    }


def prepare_surface_comparison_masks(
    comparison_ground_truth,
    comparison_segmentation,
    roi_mask,
    comparison_space,
):
    """
    Prepares the masks for ASD/H95 in the same space as Dice/Jaccard.

    This function uses exactly the same masks and the same ROI as those used to
    compute TP, FP, TN and FN:

        GT_surface  = comparison_ground_truth & roi_mask
        SEG_surface = comparison_segmentation & roi_mask

    This avoids inconsistencies such as positive TP/FP/FN with ASD/H95 = N/A
    because the distances were computed in another geometric space.
    """
    comparison_ground_truth = np.asarray(comparison_ground_truth, dtype=bool)
    comparison_segmentation = np.asarray(comparison_segmentation, dtype=bool)
    roi_mask = np.asarray(roi_mask, dtype=bool)

    if not (comparison_ground_truth.shape == comparison_segmentation.shape == roi_mask.shape):
        raise ValueError(
            "The shapes do not match for the surface metrics inside the ROI: "
            f"GT={comparison_ground_truth.shape}, "
            f"SEG={comparison_segmentation.shape}, "
            f"ROI={roi_mask.shape}"
        )

    return {
        "ground_truth": comparison_ground_truth & roi_mask,
        "segmentation": comparison_segmentation & roi_mask,
        "surface_comparison_space": comparison_space,
    }


# -------------------------------------------------------------------------
# Geometric transformations
# -------------------------------------------------------------------------

def apply_transformation(volume, transformation):
    """
    Applies a transformation to a volume.

    A transformation is defined as:
    1. permutation of the axes
    2. flips of the already permuted axes
    """
    transformed = np.transpose(volume, transformation["perm"])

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
    """
    restored = transformed_volume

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


def prepare_patient_comparison_space(
    ground_truth,
    segmentation,
    transformed_segmentation,
    roi_shape,
    transformation,
):
    """
    Prepares the GT and the segmentation in the space of the grouped bone ROI.

    Expected main case:
        bone ROI == original segmentation == nifti_normalized
        The ground truth is taken to the space of the original segmentation with
        the inverse transformation.

    Fallback:
        bone ROI == ground truth == transformed segmentation
        The comparison is done directly in ground-truth space.
    """
    if roi_shape == segmentation.shape:
        ground_truth_in_roi_space = apply_inverse_transformation(
            ground_truth,
            transformation,
        )

        if ground_truth_in_roi_space.shape != segmentation.shape:
            raise ValueError(
                "The inversely transformed ground truth does not match the "
                f"original segmentation: inverse GT={ground_truth_in_roi_space.shape}, "
                f"segmentation={segmentation.shape}"
            )

        return {
            "ground_truth": ground_truth_in_roi_space,
            "segmentation": segmentation,
            "comparison_space": "nifti_normalized / original segmentation",
        }

    if roi_shape == ground_truth.shape == transformed_segmentation.shape:
        return {
            "ground_truth": ground_truth,
            "segmentation": transformed_segmentation,
            "comparison_space": "ground truth / transformed segmentation",
        }

    raise ValueError(
        "The grouped bone ROI does not have a geometry compatible with the comparison: "
        f"ROI={roi_shape}, ground truth={ground_truth.shape}, "
        f"original segmentation={segmentation.shape}, "
        f"transformed segmentation={transformed_segmentation.shape}"
    )


def load_nifti_binary_in_reference_grid(path, reference_img):
    """
    Loads a binary mask and takes it to the voxel grid of reference_img (axis
    permutation and flips derived from the two affine matrices; no resampling).
    The resulting affine matrix must match the reference one within
    AFFINE_TOLERANCE_MM; otherwise a ValueError is raised.
    """
    img = nib.load(str(path))
    data = np.asanyarray(img.dataobj)
    if data.ndim != 3:
        raise ValueError(f"A 3D mask was expected, but the shape of {path} is {data.shape}")
    transform = ornt_transform(io_orientation(img.affine), io_orientation(reference_img.affine))
    reoriented = apply_orientation(data, transform)
    new_affine = img.affine @ inv_ornt_aff(transform, img.shape)
    if reoriented.shape != tuple(reference_img.shape[:3]):
        raise ValueError(
            f"The reoriented mask {path.name} does not have the shape of the segmentation: "
            f"{reoriented.shape} versus {tuple(reference_img.shape[:3])}"
        )
    affine_diff = float(np.abs(new_affine - reference_img.affine).max())
    if affine_diff > AFFINE_TOLERANCE_MM:
        raise ValueError(
            f"The mask {path.name} is not on the voxel grid of the segmentation "
            f"(maximum difference of the affine matrices after reorientation = {affine_diff:.4g} mm; "
            f"axes {''.join(aff2axcodes(img.affine))} versus {''.join(aff2axcodes(reference_img.affine))})"
        )
    return reoriented > 0


def load_bone_group_mask(bone_group, bone_paths, reference_img, expected_shape=None):
    """
    Loads and merges all the masks of an anatomical group, on the voxel grid of
    reference_img (the segmentation).

    The union is a logical OR:
        group_ROI = mask_1 OR mask_2 OR ... OR mask_n
    """
    group_mask = None
    mask_names = []

    for bone_path in bone_paths:
        bone_mask = load_nifti_binary_in_reference_grid(bone_path, reference_img)
        mask_names.append(strip_nifti_extension(bone_path.name))

        if expected_shape is not None and bone_mask.shape != expected_shape:
            raise ValueError(
                f"The mask {bone_path.name} of the group {bone_group} does not match "
                f"the expected geometry: mask={bone_mask.shape}, "
                f"expected={expected_shape}"
            )

        if group_mask is None:
            group_mask = bone_mask.copy()
        else:
            if bone_mask.shape != group_mask.shape:
                raise ValueError(
                    f"The masks of the group {bone_group} do not have the same shape: "
                    f"current={bone_mask.shape}, group={group_mask.shape}"
                )
            group_mask |= bone_mask

    if group_mask is None:
        raise ValueError(f"The group {bone_group} does not contain valid masks")

    return group_mask, mask_names


# -------------------------------------------------------------------------
# Writing the results
# -------------------------------------------------------------------------

def write_csv(output_path, rows, fieldnames):
    """
    Saves a list of dictionaries as a CSV file that Excel can open.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def summary_row_from_aggregate(label_fields, aggregate):
    """
    Builds a summary row from an accumulator of counts.
    """
    metrics = metrics_from_aggregate(aggregate)

    row = dict(label_fields)
    row["n_comparisons"] = aggregate["n_comparisons"]

    for key in COUNT_KEYS + METRIC_KEYS:
        row[key] = metrics[key]

    return row


def is_valid_number(value):
    """
    Checks whether a numeric value is finite and not NaN.
    """
    try:
        return np.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def format_mm(value):
    """
    Formats a distance in mm for the console or the TXT files.
    """
    if is_valid_number(value):
        return f"{float(value):.4f} mm"
    return "N/A"


def build_surface_summary_rows(rows, group_key="cohort"):
    """
    Summarises ASD and H95 by cohort from the valid rows.

    The surface metrics are not computed from TP/FP/TN/FN: only the ASD/H95
    values already computed for each valid comparison are used.
    """
    grouped_rows = defaultdict(list)

    for row in rows:
        grouped_rows[row[group_key]].append(row)

    summary_rows = []

    for group_value, rows in sorted(grouped_rows.items()):
        valid_rows = [
            row for row in rows
            if row.get("surface_distances_valid") is True
            and is_valid_number(row.get("asd_mm"))
            and is_valid_number(row.get("h95_mm"))
        ]

        asd_values = np.array([row["asd_mm"] for row in valid_rows], dtype=float)
        h95_values = np.array([row["h95_mm"] for row in valid_rows], dtype=float)

        if len(valid_rows) == 0:
            row = {
                group_key: group_value,
                "n_surface_valid": 0,
                "asd_mean_mm": np.nan,
                "asd_std_mm": np.nan,
                "asd_median_mm": np.nan,
                "h95_mean_mm": np.nan,
                "h95_std_mm": np.nan,
                "h95_median_mm": np.nan,
            }
        else:
            row = {
                group_key: group_value,
                "n_surface_valid": int(len(valid_rows)),
                "asd_mean_mm": float(np.mean(asd_values)),
                "asd_std_mm": float(np.std(asd_values)),
                "asd_median_mm": float(np.median(asd_values)),
                "h95_mean_mm": float(np.mean(h95_values)),
                "h95_std_mm": float(np.std(h95_values)),
                "h95_median_mm": float(np.median(h95_values)),
            }

        summary_rows.append(row)

    return summary_rows


def build_comparison_rows(old_by_bone_group, new_by_bone_group):
    """
    Builds the comparison between OLD and NEW for every bone group.
    """
    comparison_rows = []
    all_bone_groups = sorted(set(old_by_bone_group.keys()) | set(new_by_bone_group.keys()))

    for bone_group in all_bone_groups:
        old_agg = old_by_bone_group.get(bone_group)
        new_agg = new_by_bone_group.get(bone_group)

        old_metrics = metrics_from_aggregate(old_agg) if old_agg else None
        new_metrics = metrics_from_aggregate(new_agg) if new_agg else None

        row = {
            "bone_group": bone_group,
            "old_n_comparisons": old_agg["n_comparisons"] if old_agg else 0,
            "new_n_comparisons": new_agg["n_comparisons"] if new_agg else 0,
            "old_roi_voxels": old_metrics["roi_voxels"] if old_metrics else 0,
            "new_roi_voxels": new_metrics["roi_voxels"] if new_metrics else 0,
        }

        for metric in [
            "dice",
            "jaccard",
            "sensitivity",
            "specificity",
            "precision",
            "npv",
            "accuracy",
        ]:
            old_value = old_metrics[metric] if old_metrics else ""
            new_value = new_metrics[metric] if new_metrics else ""

            row[f"old_{metric}"] = old_value
            row[f"new_{metric}"] = new_value
            row[f"delta_new_minus_old_{metric}"] = (
                new_value - old_value
                if old_metrics is not None and new_metrics is not None
                else ""
            )

        comparison_rows.append(row)

    return comparison_rows


def save_transformations_txt(output_path, patient_transformations, skipped_cases):
    """
    Saves a TXT file with the transformation used for each patient.
    """
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("============================================\n")
        f.write("TRANSFORMATIONS USED FOR EACH PATIENT\n")
        f.write("============================================\n\n")

        f.write("Transformation of each patient:\n")
        f.write("- The segmentation is taken to the voxel grid of the ground truth with the axis\n")
        f.write("  permutation and flips given by the affine matrices of the two NIfTI files.\n")
        f.write(f"- A case is skipped if the two grids differ by more than {AFFINE_TOLERANCE_MM} mm.\n\n")

        f.write(f"Patients with a computed transformation: {len(patient_transformations)}\n")
        f.write(f"Patients skipped because of errors:      {len(skipped_cases)}\n\n")

        for row in patient_transformations:
            f.write("--------------------------------------------\n")
            f.write(f"GT group:       {row['gt_group']}\n")
            f.write(f"Cohort:         {row['cohort']}\n")
            f.write(f"Patient:        {row['patient']}\n")
            f.write(f"Case:           {row['case_name']}\n")
            f.write(f"Transformation: {row['transformation_name']}\n")
            f.write(f"Permutation:    {row['transformation_perm']}\n")
            f.write(f"Flipped axes:   {row['transformation_flip_axes']}\n")
            f.write(f"Alignment Dice (whole patient):    {row['alignment_dice']:.6f}\n")
            f.write(f"Alignment Jaccard (whole patient): {row['alignment_jaccard']:.6f}\n")
            f.write(f"ASD (whole patient):               {format_mm(row['asd_mm'])}\n")
            f.write(f"H95 (whole patient):               {format_mm(row['h95_mm'])}\n")
            f.write(
                "Valid surface distances: "
                f"{row['surface_distances_valid']}\n"
            )
            if row.get("surface_distance_note"):
                f.write(f"Note:                              {row['surface_distance_note']}\n")
            f.write("\n")

        if skipped_cases:
            f.write("============================================\n")
            f.write("SKIPPED CASES\n")
            f.write("============================================\n\n")

            for case_name, reason in skipped_cases:
                f.write(f"{case_name}: {reason}\n")


def save_warnings_txt(output_path, skipped_cases, group_warnings):
    """
    Saves the errors and warnings found during the run.
    """
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("============================================\n")
        f.write("SKIPPED CASES AND WARNINGS\n")
        f.write("============================================\n\n")

        f.write(f"Skipped cases: {len(skipped_cases)}\n")
        f.write(f"Warnings by bone group or geometry: {len(group_warnings)}\n\n")

        if skipped_cases:
            f.write("============================================\n")
            f.write("SKIPPED CASES\n")
            f.write("============================================\n\n")
            for case_name, reason in skipped_cases:
                f.write(f"{case_name}: {reason}\n")
            f.write("\n")

        if group_warnings:
            f.write("============================================\n")
            f.write("WARNINGS BY BONE GROUP\n")
            f.write("============================================\n\n")
            for case_name, bone_group, reason in group_warnings:
                f.write(f"{case_name} | {bone_group}: {reason}\n")


def save_analysis_txt(
    output_path,
    global_aggregate,
    cohort_aggregates,
    bone_group_aggregates,
    comparison_rows,
    surface_summary_rows,
    patient_group_rows,
    num_patient_group_rows,
    skipped_cases,
    group_warnings,
):
    """
    Saves a TXT report with the global analysis and the OLD vs NEW comparison.
    """
    global_metrics = metrics_from_aggregate(global_aggregate)

    old_metrics = (
        metrics_from_aggregate(cohort_aggregates["OLD"])
        if "OLD" in cohort_aggregates
        else None
    )
    new_metrics = (
        metrics_from_aggregate(cohort_aggregates["NEW"])
        if "NEW" in cohort_aggregates
        else None
    )

    valid_delta_rows = [
        row for row in comparison_rows
        if row.get("delta_new_minus_old_dice") not in ("", None)
    ]
    valid_delta_rows.sort(key=lambda r: r["delta_new_minus_old_dice"])

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("============================================\n")
        f.write("COMPARISON BY BONE GROUP: ANALYSIS\n")
        f.write("============================================\n\n")

        f.write("Definition of the analysis:\n")
        f.write("- The masks of totalseg_bones/<patient>_u/ are grouped automatically.\n")
        f.write("- The anatomical group is the first word before the first '_'.\n")
        f.write("- The masks of the same group are merged with a logical OR.\n")
        f.write("- The metrics are computed only in the voxels where the grouped ROI is 1.\n")
        f.write("- NEW pools NEW_1 and NEW_2.\n")
        f.write("- TN, FP, TP and FN are restricted to the ROI of the bone group.\n\n")

        f.write("Run summary:\n")
        f.write(f"Patient-bone group comparisons computed: {num_patient_group_rows}\n")
        f.write(f"Skipped patients/cases: {len(skipped_cases)}\n")
        f.write(f"Warnings by bone group or geometry: {len(group_warnings)}\n")
        f.write(f"Number of different anatomical groups analysed: {len(bone_group_aggregates)}\n\n")

        f.write("============================================\n")
        f.write("GLOBAL METRICS IN THE GROUPED BONE ROIS\n")
        f.write("============================================\n\n")
        f.write(f"Global ROI voxels:           {global_metrics['roi_voxels']}\n")
        f.write(f"Global Dice:                 {global_metrics['dice']:.6f}\n")
        f.write(f"Global Jaccard:              {global_metrics['jaccard']:.6f}\n")
        f.write(f"Global sensitivity / recall: {global_metrics['sensitivity']:.6f}\n")
        f.write(f"Global specificity:          {global_metrics['specificity']:.6f}\n")
        f.write(f"Global precision:            {global_metrics['precision']:.6f}\n")
        f.write(f"Global PPV:                  {global_metrics['ppv']:.6f}\n")
        f.write(f"Global NPV:                  {global_metrics['npv']:.6f}\n")
        f.write(f"Global accuracy:             {global_metrics['accuracy']:.6f}\n\n")
        f.write("Global counts restricted to the bone groups:\n")
        f.write(f"TP: {global_metrics['tp']}\n")
        f.write(f"FP: {global_metrics['fp']}\n")
        f.write(f"TN: {global_metrics['tn']}\n")
        f.write(f"FN: {global_metrics['fn']}\n\n")

        f.write("Note on the surface metrics:\n")
        f.write("- ASD and H95 are not aggregated from TP/FP/TN/FN.\n")
        f.write("- The surface summary by cohort uses only valid values.\n")
        f.write("- In the metrics by group, ASD/H95 are computed in the same space as Dice/Jaccard.\n\n")

        f.write("============================================\n")
        f.write("SUMMARY OF THE SURFACE METRICS BY COHORT\n")
        f.write("============================================\n\n")

        if surface_summary_rows:
            for row in surface_summary_rows:
                f.write(f"{row['cohort']}:\n")
                f.write(f"  Patients with valid surfaces: {row['n_surface_valid']}\n")
                f.write(f"  ASD mean ± std:           {format_mm(row['asd_mean_mm'])} ± {format_mm(row['asd_std_mm'])}\n")
                f.write(f"  ASD median:               {format_mm(row['asd_median_mm'])}\n")
                f.write(f"  H95 mean ± std:           {format_mm(row['h95_mean_mm'])} ± {format_mm(row['h95_std_mm'])}\n")
                f.write(f"  H95 median:               {format_mm(row['h95_median_mm'])}\n\n")
        else:
            f.write("No valid surface metrics.\n\n")

        f.write("============================================\n")
        f.write("SURFACE METRICS BY PATIENT AND GROUP\n")
        f.write("============================================\n\n")

        if patient_group_rows:
            for row in patient_group_rows:
                f.write("--------------------------------------------\n")
                f.write(f"GT group:       {row['gt_group']}\n")
                f.write(f"Cohort:         {row['cohort']}\n")
                f.write(f"Patient:        {row['patient']}\n")
                f.write(f"Case:           {row['case_name']}\n")
                f.write(f"Bone group:     {row['bone_group']}\n")
                f.write(f"Dice:           {row['dice']:.6f}\n")
                f.write(f"Jaccard:        {row['jaccard']:.6f}\n")
                f.write(f"ASD :           {format_mm(row['asd_mm'])}\n")
                f.write(f"H95:            {format_mm(row['h95_mm'])}\n")
                f.write(
                    "Valid surface distances: "
                    f"{row['surface_distances_valid']}\n"
                )
                if row.get("surface_distance_note"):
                    f.write(f"Note:           {row['surface_distance_note']}\n")
                f.write("\n")
        else:
            f.write("No patient-group metrics processed.\n\n")

        f.write("============================================\n")
        f.write("GLOBAL COMPARISON OLD vs NEW\n")
        f.write("============================================\n\n")

        if old_metrics is not None:
            f.write("OLD:\n")
            f.write(f"  Comparisons:   {cohort_aggregates['OLD']['n_comparisons']}\n")
            f.write(f"  ROI voxels:    {old_metrics['roi_voxels']}\n")
            f.write(f"  Dice:          {old_metrics['dice']:.6f}\n")
            f.write(f"  Jaccard:       {old_metrics['jaccard']:.6f}\n")
            f.write(f"  Sensitivity:   {old_metrics['sensitivity']:.6f}\n")
            f.write(f"  Specificity:   {old_metrics['specificity']:.6f}\n")
            f.write(f"  Precision:     {old_metrics['precision']:.6f}\n")
            f.write(f"  NPV:           {old_metrics['npv']:.6f}\n")
            f.write(f"  Accuracy:      {old_metrics['accuracy']:.6f}\n\n")
        else:
            f.write("OLD: no data processed.\n\n")

        if new_metrics is not None:
            f.write("NEW = NEW_1 + NEW_2:\n")
            f.write(f"  Comparisons:   {cohort_aggregates['NEW']['n_comparisons']}\n")
            f.write(f"  ROI voxels:    {new_metrics['roi_voxels']}\n")
            f.write(f"  Dice:          {new_metrics['dice']:.6f}\n")
            f.write(f"  Jaccard:       {new_metrics['jaccard']:.6f}\n")
            f.write(f"  Sensitivity:   {new_metrics['sensitivity']:.6f}\n")
            f.write(f"  Specificity:   {new_metrics['specificity']:.6f}\n")
            f.write(f"  Precision:     {new_metrics['precision']:.6f}\n")
            f.write(f"  NPV:           {new_metrics['npv']:.6f}\n")
            f.write(f"  Accuracy:      {new_metrics['accuracy']:.6f}\n\n")
        else:
            f.write("NEW: no data processed.\n\n")

        if old_metrics is not None and new_metrics is not None:
            f.write("Difference NEW - OLD:\n")
            for metric in [
                "dice",
                "jaccard",
                "sensitivity",
                "specificity",
                "precision",
                "npv",
                "accuracy",
            ]:
                f.write(
                    f"  Delta {metric}: "
                    f"{new_metrics[metric] - old_metrics[metric]:.6f}\n"
                )
            f.write("\n")

        if valid_delta_rows:
            f.write("============================================\n")
            f.write("BONE GROUPS WITH THE LARGEST DIFFERENCE IN DICE NEW - OLD\n")
            f.write("============================================\n\n")

            f.write("Smallest deltas NEW - OLD:\n")
            for row in valid_delta_rows[:10]:
                f.write(
                    f"  {row['bone_group']}: "
                    f"OLD={row['old_dice']:.6f}, "
                    f"NEW={row['new_dice']:.6f}, "
                    f"delta={row['delta_new_minus_old_dice']:.6f}\n"
                )
            f.write("\n")

            f.write("Largest deltas NEW - OLD:\n")
            for row in valid_delta_rows[-10:][::-1]:
                f.write(
                    f"  {row['bone_group']}: "
                    f"OLD={row['old_dice']:.6f}, "
                    f"NEW={row['new_dice']:.6f}, "
                    f"delta={row['delta_new_minus_old_dice']:.6f}\n"
                )
            f.write("\n")

        f.write("Related CSV files:\n")
        f.write("- metrics_per_patient_and_bone_group.csv\n")
        f.write("- summary_global.csv\n")
        f.write("- summary_by_gt_group.csv\n")
        f.write("- summary_cohorts_old_vs_new.csv\n")
        f.write("- summary_by_bone_group_global.csv\n")
        f.write("- summary_by_bone_group_and_gt_group.csv\n")
        f.write("- summary_by_bone_group_and_cohort.csv\n")
        f.write("- comparison_old_vs_new_by_bone_group.csv\n")
        f.write("- surface_summary_by_cohort.csv\n")
        f.write("- transformations_per_patient.csv\n")


# -------------------------------------------------------------------------
# Main program
# -------------------------------------------------------------------------

def main():
    root_dir = Path(__file__).resolve().parent.parent

    gt_root = root_dir / "Ground_truth"
    seg_root = root_dir / "segmentation"
    bones_root = root_dir / "totalseg_bones"
    nifti_norm_root = root_dir / "nifti_normalized"

    output_dir = root_dir / "results_by_bone_group"
    output_dir.mkdir(parents=True, exist_ok=True)

    if not gt_root.exists():
        raise FileNotFoundError(f"Folder not found: {gt_root}")

    if not seg_root.exists():
        raise FileNotFoundError(f"Folder not found: {seg_root}")

    if not bones_root.exists():
        raise FileNotFoundError(f"Folder not found: {bones_root}")

    if not nifti_norm_root.exists():
        raise FileNotFoundError(f"Folder not found: {nifti_norm_root}")


    patient_group_rows = []
    patient_transformations = []
    skipped_cases = []
    group_warnings = []

    global_aggregate = empty_aggregate()
    gt_group_aggregates = defaultdict(empty_aggregate)
    cohort_aggregates = defaultdict(empty_aggregate)
    bone_group_aggregates = defaultdict(empty_aggregate)
    gt_group_bone_group_aggregates = defaultdict(empty_aggregate)
    cohort_bone_group_aggregates = defaultdict(empty_aggregate)

    print(f"Results folder: {output_dir}")
    print()

    for gt_group in GT_SUBFOLDERS:
        gt_group_path = gt_root / gt_group

        if not gt_group_path.exists():
            skipped_cases.append((gt_group, "This subfolder does not exist in Ground_truth"))
            continue

        for patient_gt_dir in sorted(gt_group_path.iterdir()):
            if not patient_gt_dir.is_dir():
                continue

            patient_name = remove_gt_suffix(patient_gt_dir.name)
            cohort = cohort_from_gt_group(gt_group)
            case_name = f"{gt_group}/{patient_name}"

            try:
                gt_path = find_single_nifti(
                    patient_gt_dir,
                    valid_extensions=(".nii", ".nii.gz"),
                )

                seg_patient_dir = seg_root / patient_name

                if not seg_patient_dir.exists():
                    raise FileNotFoundError(
                        f"Segmentation folder not found for {patient_name}"
                    )

                seg_path = find_single_nifti(
                    seg_patient_dir,
                    valid_extensions=(".nii.gz", ".nii"),
                )

                bone_folder = find_bone_folder(bones_root, patient_name)
                bone_files = list_bone_masks(bone_folder)

                if len(bone_files) == 0:
                    raise FileNotFoundError(
                        f"No bone masks found in: {bone_folder}"
                    )

                grouped_bone_files = group_bone_files_by_prefix(bone_files)

                normalized_shape = None
                try:
                    normalized_image_path = find_normalized_image(
                        nifti_norm_root,
                        patient_name,
                    )
                    normalized_shape = get_nifti_shape(normalized_image_path)
                except Exception as e_norm:
                    group_warnings.append((
                        case_name,
                        "nifti_normalized",
                        f"The geometry could not be validated: {e_norm}",
                    ))

                ground_truth, gt_spacing = load_nifti_binary(gt_path)
                segmentation, _ = load_nifti_binary(seg_path)
                seg_img = nib.load(str(seg_path))

                # Segmentation -> voxel grid of the ground truth (affine matrices)
                transformation = alignment_from_affines(
                    segmentation_img=seg_img,
                    ground_truth_img=nib.load(str(gt_path)),
                )
                transformed_segmentation = apply_transformation(
                    segmentation,
                    transformation,
                )
                alignment_metrics = metrics_from_counts(*confusion_counts(ground_truth, transformed_segmentation))

                try:
                    patient_surface_metrics = calculate_surface_metrics(
                        ground_truth=ground_truth,
                        segmentation=transformed_segmentation,
                        spacing=gt_spacing,
                    )
                except Exception as e_surface_patient:
                    patient_surface_metrics = invalid_surface_metrics(
                        f"Error while computing ASD/H95 over the whole patient: "
                        f"{e_surface_patient}"
                    )

                patient_transformation_row = {
                    "gt_group": gt_group,
                    "cohort": cohort,
                    "patient": patient_name,
                    "case_name": case_name,
                    "transformation_name": transformation["name"],
                    "transformation_perm": transformation["perm"],
                    "transformation_flip_axes": (
                        transformation["flip_axes"]
                        if transformation["flip_axes"]
                        else "none"
                    ),
                    "alignment_dice": alignment_metrics["dice"],
                    "alignment_jaccard": alignment_metrics["jaccard"],
                    "surface_comparison_space": "ground truth / transformed segmentation",
                    "gt_spacing_mm": gt_spacing,
                }
                patient_transformation_row.update(patient_surface_metrics)
                patient_transformations.append(patient_transformation_row)

                print(f"[OK] {case_name}")
                print(f"     Transformation: {transformation['name']}")
                print(
                    f"     Whole patient: "
                    f"Dice={alignment_metrics['dice']:.6f}, "
                    f"Jaccard={alignment_metrics['jaccard']:.6f}, "
                    f"ASD={format_mm(patient_surface_metrics['asd_mm'])}, "
                    f"H95={format_mm(patient_surface_metrics['h95_mm'])}"
                )
                print(f"     Individual masks found: {len(bone_files)}")
                print(f"     Bone groups found: {len(grouped_bone_files)}")

                processed_groups = 0

                for bone_group, paths_in_group in grouped_bone_files.items():
                    try:
                        group_mask, mask_names = load_bone_group_mask(
                            bone_group=bone_group,
                            bone_paths=paths_in_group,
                            reference_img=seg_img,
                            expected_shape=normalized_shape,
                        )

                        if np.count_nonzero(group_mask) == 0:
                            group_warnings.append((
                                case_name,
                                bone_group,
                                "The grouped ROI is empty: Dice and Jaccard are 1.0 by convention, "
                                "the other overlap metrics 0 and the surface distances NaN.",
                            ))

                        comparison_data = prepare_patient_comparison_space(
                            ground_truth=ground_truth,
                            segmentation=segmentation,
                            transformed_segmentation=transformed_segmentation,
                            roi_shape=group_mask.shape,
                            transformation=transformation,
                        )

                        counts = confusion_counts_in_roi(
                            gt=comparison_data["ground_truth"],
                            seg=comparison_data["segmentation"],
                            roi_mask=group_mask,
                        )
                        metrics = metrics_from_roi_counts(counts)

                        try:
                            surface_data = prepare_surface_comparison_masks(
                                comparison_ground_truth=comparison_data["ground_truth"],
                                comparison_segmentation=comparison_data["segmentation"],
                                roi_mask=group_mask,
                                comparison_space=comparison_data["comparison_space"],
                            )
                            surface_metrics = calculate_surface_metrics(
                                ground_truth=surface_data["ground_truth"],
                                segmentation=surface_data["segmentation"],
                                spacing=gt_spacing,
                            )
                            surface_comparison_space = surface_data[
                                "surface_comparison_space"
                            ]
                        except Exception as e_surface:
                            surface_metrics = invalid_surface_metrics(
                                f"Error while computing ASD/H95: {e_surface}"
                            )
                            surface_comparison_space = comparison_data.get(
                                "comparison_space",
                                "same space as Dice/Jaccard",
                            )

                        metrics.update(surface_metrics)

                        row = {
                            "gt_group": gt_group,
                            "cohort": cohort,
                            "patient": patient_name,
                            "case_name": case_name,
                            "bone_group": bone_group,
                            "n_masks_in_group": len(paths_in_group),
                            "mask_names": ";".join(mask_names),
                            "mask_files": ";".join(str(p) for p in paths_in_group),
                            "comparison_space": comparison_data["comparison_space"],
                            "surface_comparison_space": surface_comparison_space,
                            "gt_spacing_mm": gt_spacing,
                            "transformation_name": transformation["name"],
                            "transformation_perm": transformation["perm"],
                            "transformation_flip_axes": (
                                transformation["flip_axes"]
                                if transformation["flip_axes"]
                                else "none"
                            ),
                            "alignment_dice": alignment_metrics["dice"],
                            "alignment_jaccard": alignment_metrics["jaccard"],
                        }

                        for key in COUNT_KEYS + METRIC_KEYS + SURFACE_METRIC_KEYS:
                            row[key] = metrics[key]

                        patient_group_rows.append(row)

                        add_to_aggregate(global_aggregate, metrics)
                        add_to_aggregate(gt_group_aggregates[gt_group], metrics)
                        add_to_aggregate(cohort_aggregates[cohort], metrics)
                        add_to_aggregate(bone_group_aggregates[bone_group], metrics)
                        add_to_aggregate(
                            gt_group_bone_group_aggregates[(gt_group, bone_group)],
                            metrics,
                        )
                        add_to_aggregate(
                            cohort_bone_group_aggregates[(cohort, bone_group)],
                            metrics,
                        )

                        print(
                            f"       - {bone_group}: "
                            f"Dice={metrics['dice']:.6f}, "
                            f"Jaccard={metrics['jaccard']:.6f}, "
                            f"ASD={format_mm(metrics['asd_mm'])}, "
                            f"H95={format_mm(metrics['h95_mm'])}"
                        )

                        processed_groups += 1

                    except Exception as e_group:
                        group_warnings.append((case_name, bone_group, str(e_group)))

                print(f"     Bone groups processed: {processed_groups}")
                print()

            except Exception as e:
                skipped_cases.append((case_name, str(e)))
                print(f"[ERROR] {case_name}: {e}")
                print()

    # ------------------------------------------------------------------
    # Output tables
    # ------------------------------------------------------------------
    global_rows = [
        summary_row_from_aggregate({"scope": "GLOBAL"}, global_aggregate)
    ]

    gt_group_rows = [
        summary_row_from_aggregate({"gt_group": gt_group}, aggregate)
        for gt_group, aggregate in sorted(gt_group_aggregates.items())
    ]

    cohort_rows = [
        summary_row_from_aggregate({"cohort": cohort}, aggregate)
        for cohort, aggregate in sorted(cohort_aggregates.items())
    ]

    bone_group_rows = [
        summary_row_from_aggregate({"bone_group": bone_group}, aggregate)
        for bone_group, aggregate in sorted(bone_group_aggregates.items())
    ]

    gt_group_bone_group_rows = [
        summary_row_from_aggregate(
            {"gt_group": gt_group, "bone_group": bone_group},
            aggregate,
        )
        for (gt_group, bone_group), aggregate
        in sorted(gt_group_bone_group_aggregates.items())
    ]

    cohort_bone_group_rows = [
        summary_row_from_aggregate(
            {"cohort": cohort, "bone_group": bone_group},
            aggregate,
        )
        for (cohort, bone_group), aggregate
        in sorted(cohort_bone_group_aggregates.items())
    ]

    old_by_bone_group = {
        bone_group: aggregate
        for (cohort, bone_group), aggregate in cohort_bone_group_aggregates.items()
        if cohort == "OLD"
    }
    new_by_bone_group = {
        bone_group: aggregate
        for (cohort, bone_group), aggregate in cohort_bone_group_aggregates.items()
        if cohort == "NEW"
    }
    comparison_rows = build_comparison_rows(old_by_bone_group, new_by_bone_group)
    surface_summary_rows = build_surface_summary_rows(
        patient_transformations,
        group_key="cohort",
    )

    patient_group_fieldnames = [
        "gt_group",
        "cohort",
        "patient",
        "case_name",
        "bone_group",
        "n_masks_in_group",
        "mask_names",
        "mask_files",
        "comparison_space",
        "surface_comparison_space",
        "gt_spacing_mm",
        "transformation_name",
        "transformation_perm",
        "transformation_flip_axes",
        "alignment_dice",
        "alignment_jaccard",
    ] + COUNT_KEYS + METRIC_KEYS + SURFACE_METRIC_KEYS

    summary_fieldnames = [
        "scope",
        "gt_group",
        "cohort",
        "bone_group",
        "n_comparisons",
    ] + COUNT_KEYS + METRIC_KEYS

    transformation_fieldnames = [
        "gt_group",
        "cohort",
        "patient",
        "case_name",
        "transformation_name",
        "transformation_perm",
        "transformation_flip_axes",
        "alignment_dice",
        "alignment_jaccard",
        "surface_comparison_space",
        "gt_spacing_mm",
    ] + SURFACE_METRIC_KEYS

    comparison_fieldnames = [
        "bone_group",
        "old_n_comparisons",
        "new_n_comparisons",
        "old_roi_voxels",
        "new_roi_voxels",
    ]
    for metric in [
        "dice",
        "jaccard",
        "sensitivity",
        "specificity",
        "precision",
        "npv",
        "accuracy",
    ]:
        comparison_fieldnames.extend([
            f"old_{metric}",
            f"new_{metric}",
            f"delta_new_minus_old_{metric}",
        ])

    surface_summary_fieldnames = [
        "cohort",
    ] + SURFACE_SUMMARY_KEYS

    write_csv(
        output_dir / "metrics_per_patient_and_bone_group.csv",
        patient_group_rows,
        patient_group_fieldnames,
    )
    write_csv(
        output_dir / "summary_global.csv",
        global_rows,
        summary_fieldnames,
    )
    write_csv(
        output_dir / "summary_by_gt_group.csv",
        gt_group_rows,
        summary_fieldnames,
    )
    write_csv(
        output_dir / "summary_cohorts_old_vs_new.csv",
        cohort_rows,
        summary_fieldnames,
    )
    write_csv(
        output_dir / "summary_by_bone_group_global.csv",
        bone_group_rows,
        summary_fieldnames,
    )
    write_csv(
        output_dir / "summary_by_bone_group_and_gt_group.csv",
        gt_group_bone_group_rows,
        summary_fieldnames,
    )
    write_csv(
        output_dir / "summary_by_bone_group_and_cohort.csv",
        cohort_bone_group_rows,
        summary_fieldnames,
    )
    write_csv(
        output_dir / "comparison_old_vs_new_by_bone_group.csv",
        comparison_rows,
        comparison_fieldnames,
    )
    write_csv(
        output_dir / "surface_summary_by_cohort.csv",
        surface_summary_rows,
        surface_summary_fieldnames,
    )
    write_csv(
        output_dir / "transformations_per_patient.csv",
        patient_transformations,
        transformation_fieldnames,
    )

    save_analysis_txt(
        output_path=output_dir / "analysis_global_and_old_vs_new.txt",
        global_aggregate=global_aggregate,
        cohort_aggregates=cohort_aggregates,
        bone_group_aggregates=bone_group_aggregates,
        comparison_rows=comparison_rows,
        surface_summary_rows=surface_summary_rows,
        patient_group_rows=patient_group_rows,
        num_patient_group_rows=len(patient_group_rows),
        skipped_cases=skipped_cases,
        group_warnings=group_warnings,
    )

    save_transformations_txt(
        output_path=output_dir / "transformations_per_patient.txt",
        patient_transformations=patient_transformations,
        skipped_cases=skipped_cases,
    )

    save_warnings_txt(
        output_path=output_dir / "skipped_cases_and_warnings.txt",
        skipped_cases=skipped_cases,
        group_warnings=group_warnings,
    )

    global_metrics = metrics_from_aggregate(global_aggregate)

    print("============================================")
    print("FINAL ANALYSIS BY BONE GROUP")
    print("============================================")
    print(f"Patient-bone group comparisons:     {len(patient_group_rows)}")
    print(f"Skipped cases:                      {len(skipped_cases)}")
    print(f"Warnings by bone group or geometry: {len(group_warnings)}")
    print()
    print("Global metrics restricted to the grouped bone ROIs:")
    print(f"Global Dice:          {global_metrics['dice']:.6f}")
    print(f"Global Jaccard:       {global_metrics['jaccard']:.6f}")
    print(f"Global sensitivity:   {global_metrics['sensitivity']:.6f}")
    print(f"Global specificity:   {global_metrics['specificity']:.6f}")
    print(f"Global precision:     {global_metrics['precision']:.6f}")
    print(f"Global NPV:           {global_metrics['npv']:.6f}")
    print(f"Global accuracy:      {global_metrics['accuracy']:.6f}")
    print()
    print("Summary of the surface metrics by cohort:")
    if surface_summary_rows:
        for row in surface_summary_rows:
            print(
                f"  {row['cohort']}: "
                f"n={row['n_surface_valid']}, "
                f"ASD mean={format_mm(row['asd_mean_mm'])}, "
                f"ASD median={format_mm(row['asd_median_mm'])}, "
                f"H95 mean={format_mm(row['h95_mean_mm'])}, "
                f"H95 median={format_mm(row['h95_median_mm'])}"
            )
    else:
        print("  No valid surface metrics.")
    print()
    print("Files written in:")
    print(output_dir)


if __name__ == "__main__":
    main()
