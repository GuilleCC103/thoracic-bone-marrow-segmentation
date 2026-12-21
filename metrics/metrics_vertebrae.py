"""
Metrics for the vertebrae: automatic bone marrow masks against expert masks, inside the vertebrae.

Expected data layout, relative to the folder of this script or to its parent
folder (a folder named "vertebrae_dataset", or the folder itself):

    vertebrae_dataset/
        GT/                  expert masks: GT/<patient>_gt/<file>.nii.gz, GT/<patient>_gt.nii.gz or GT/<patient>.nii.gz
        segmentation/        final marrow masks of the pipeline (file name containing "binary")
        totalseg_bones/      TotalSegmentator masks: <patient>_u/ or <patient>/
        nifti_normalized/    <patient>_normalized.nii.gz

Outputs:

    vertebrae_dataset/results_vertebrae/
        vertebrae_metrics_per_patient.csv and .txt   metrics inside the vertebrae ROI
        vertebrae_metrics_minimal.csv                compact table (Jaccard, DICE, HD, PPV, NPV, Sens, Spec);
                                                     HD is the maximum Hausdorff distance, not reported in the
                                                     article (the article reports H95, column h95_mm)
        vertebrae_summary.csv
        metrics_per_bone.csv and .txt, summary_per_bone.csv   same content, also kept under these names
        global_alignment_metrics_per_patient.csv and .txt     whole-volume metrics, only to check the alignment
        transformations_per_patient.csv and .txt
        skipped_cases_and_warnings.txt
        _checkpoints/                                one .pkl per patient, to resume an interrupted run

Requirements:
    pip install nibabel numpy scipy

Method:
- For every patient, the segmentation is taken to the voxel grid of the GT with
  the axis permutation and flips given by the affine matrices of the two NIfTI
  files; a case whose two grids do not match is skipped. The whole-volume
  (alignment) metrics are computed in the space of the GT.
- The vertebrae ROI is the union (logical OR) of all the vertebrae* masks of
  TotalSegmentator; the Dice is not computed vertebra by vertebra. TP, FP, TN,
  FN, Dice, Jaccard, HD, H95, ASD, PPV, NPV, sensitivity and specificity are
  computed inside that ROI, as for the group "vertebrae" of
  metrics_by_bone_group.py. The surfaces are extracted after both masks are
  restricted to the ROI.
- Orientation: before the ROI is built, the vertebrae* masks of
  TotalSegmentator are reoriented to the voxel grid of the segmentation using
  the affine matrices. If a reoriented affine matrix does not match that of the
  segmentation, the patient is left out of the vertebrae metrics and recorded
  in skipped_cases_and_warnings.txt.
- Checkpoints: the result of every patient is saved in
  results_vertebrae/_checkpoints/. With the option --max-seconds the run stops
  after that time; running the script again resumes where it stopped.
"""

from __future__ import annotations

from pathlib import Path
from collections import defaultdict
import argparse
import csv
import math
import os
import pickle
import sys
import time
from typing import Dict, Iterable, List, Optional, Tuple

import nibabel as nib
import numpy as np
from nibabel.orientations import aff2axcodes, apply_orientation, inv_ornt_aff, io_orientation, ornt_transform

try:
    from scipy.ndimage import binary_erosion, distance_transform_edt
except ImportError as exc:
    raise ImportError(
        "This script needs scipy to compute ASD/HD/H95. Install the dependencies with: "
        "pip install nibabel numpy scipy"
    ) from exc


# -----------------------------------------------------------------------------
# Main settings
# -----------------------------------------------------------------------------

DATASET_FOLDER_NAME = "vertebrae_dataset"
GT_DIRNAME = "GT"
SEG_DIRNAME = "segmentation"
BONES_DIRNAME = "totalseg_bones"
NIFTI_NORM_DIRNAME = "nifti_normalized"
OUTPUT_DIRNAME = "results_vertebrae"
CHECKPOINT_DIRNAME = "_checkpoints"         # one .pkl per patient (resumption)
SCRIPT_VERSION = "1.0"                      # part of the checkpoint fingerprint
# Maximum difference (mm) allowed between the affine matrices of two masks, after
# reorientation, for them to be considered on the same voxel grid.
AFFINE_TOLERANCE_MM = 0.01

# In TotalSegmentator, the spine appears as vertebrae_*.
# To use all the bones available in totalseg_bones instead, set this value to False.
ONLY_SPINE_BONES = True
SPINE_BONE_PREFIXES = ("vertebrae")

NIFTI_EXTENSIONS = (".nii", ".nii.gz")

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

SURFACE_KEYS = [
    "asd_mm",
    "msd_mm",
    "hd_mm",
    "h95_mm",
    "surface_distances_valid",
    "surface_distances_note",
]

# Orientation of the vertebrae masks of TotalSegmentator (reoriented to the segmentation).
ORIENTATION_KEYS = [
    "bone_axcodes",
    "reference_axcodes",
    "bone_reoriented",
    "bone_affine_max_diff_mm",
    "seg_vs_nifti_norm_affine_diff_mm",
]

# Compact CSV with the minimal columns.
# HD is in millimetres and is the classical symmetric Hausdorff distance:
# max(GT_surface -> SEG_surface, SEG_surface -> GT_surface).
MINIMAL_COLUMN_FIELDNAMES = [
    "patient",
    "Jaccard",
    "DICE",
    "HD",
    "PPV",
    "NPV",
    "Sens",
    "Spec",
]


# -----------------------------------------------------------------------------
# Paths and loading
# -----------------------------------------------------------------------------

def resolve_dataset_root() -> Path:
    """
    Finds the folder vertebrae_dataset in a robust way.

    The script can be run:
    - from the folder that contains vertebrae_dataset;
    - directly inside vertebrae_dataset;
    - from a nearby subfolder.
    """
    script_dir = Path(__file__).resolve().parent
    candidates = [
        script_dir / DATASET_FOLDER_NAME,
        script_dir,
        script_dir.parent / DATASET_FOLDER_NAME,
        Path.cwd() / DATASET_FOLDER_NAME,
        Path.cwd(),
    ]

    required = {GT_DIRNAME, SEG_DIRNAME, BONES_DIRNAME, NIFTI_NORM_DIRNAME}

    for candidate in candidates:
        if not candidate.exists() or not candidate.is_dir():
            continue
        names = {p.name for p in candidate.iterdir() if p.is_dir()}
        if required.issubset(names):
            return candidate

    checked = "\n".join(f"- {c}" for c in candidates)
    raise FileNotFoundError(
        "No valid data folder found. A layout with "
        f"{sorted(required)} was expected. Paths checked:\n{checked}"
    )


def strip_nifti_extension(name: str) -> str:
    if name.endswith(".nii.gz"):
        return name[:-7]
    if name.endswith(".nii"):
        return name[:-4]
    return name


def remove_gt_suffix(name: str) -> str:
    if name.endswith("_gt"):
        return name[:-3]
    return name.replace("_gt", "")


def is_nifti_file(path: Path) -> bool:
    return path.is_file() and any(path.name.endswith(ext) for ext in NIFTI_EXTENSIONS)


def find_single_nifti(folder: Path) -> Path:
    files = sorted([p for p in folder.iterdir() if is_nifti_file(p)], key=lambda p: p.name)
    if len(files) == 0:
        raise FileNotFoundError(f"No NIfTI found in: {folder}")
    if len(files) > 1:
        raise RuntimeError(
            f"There is more than one NIfTI in {folder}. Keep only one or adapt find_single_nifti()."
        )
    return files[0]


def iter_gt_cases(gt_root: Path) -> Iterable[Tuple[str, Path]]:
    """
    Iterates over the GT cases.

    Two layouts are accepted:
    1) GT/<patient>_gt/<file>.nii.gz
    2) GT/<patient>_gt.nii.gz or GT/<patient>.nii.gz
    """
    for item in sorted(gt_root.iterdir(), key=lambda p: p.name):
        if item.is_dir():
            patient = remove_gt_suffix(item.name)
            yield patient, find_single_nifti(item)
        elif is_nifti_file(item):
            patient = remove_gt_suffix(strip_nifti_extension(item.name))
            yield patient, item


def find_patient_nifti(root: Path, patient: str, description: str) -> Path:
    """
    Finds the NIfTI of a patient in the usual layouts.
    Only files whose name contains the word 'binary' are considered.
    - root/<patient>/<file>.nii.gz
    - root/<patient>.nii.gz
    - root/<patient>_*.nii.gz
    """
    patient_dir = root / patient
    if patient_dir.exists() and patient_dir.is_dir():
        # Only files with "binary" in their name, in the folder of the patient
        binary_files = sorted(
            [p for p in patient_dir.iterdir() if is_nifti_file(p) and "binary" in p.name],
            key=lambda p: p.name
        )
        if len(binary_files) == 1:
            return binary_files[0]
        if len(binary_files) > 1:
            raise RuntimeError(
                f"There are several NIfTI files with 'binary' in {patient_dir}. Keep only one or adapt find_patient_nifti()."
            )
        if len(binary_files) == 0:
            raise FileNotFoundError(f"No NIfTI with 'binary' found in: {patient_dir}")

    direct_candidates = [
        root / f"{patient}_otsu_marrow_binary.nii.gz",
        root / f"{patient}_otsu_marrow_binary.nii",
    ]
    for candidate in direct_candidates:
        if candidate.exists() and candidate.is_file():
            return candidate

    fuzzy = sorted(
        [p for p in root.iterdir() if is_nifti_file(p) and patient in p.name and "binary" in p.name],
        key=lambda p: p.name,
    )
    if len(fuzzy) == 1:
        return fuzzy[0]
    if len(fuzzy) > 1:
        raise RuntimeError(
            f"There are several possible NIfTI files with 'binary' for the {description} of patient {patient}: "
            + ", ".join(p.name for p in fuzzy)
        )

    raise FileNotFoundError(
        f"No NIfTI with 'binary' found for the {description} of patient {patient} in {root}"
    )


def find_bone_folder(bones_root: Path, patient: str) -> Path:
    candidates = [bones_root / f"{patient}_u", bones_root / patient]
    for candidate in candidates:
        if candidate.exists() and candidate.is_dir():
            return candidate
    raise FileNotFoundError(
        f"Bone folder not found for {patient}. Paths tried: "
        + ", ".join(str(c) for c in candidates)
    )


def list_bone_masks(bone_folder: Path) -> List[Path]:
    files = sorted([p for p in bone_folder.iterdir() if is_nifti_file(p)], key=lambda p: p.name)
    if not ONLY_SPINE_BONES:
        return files

    selected = []
    for path in files:
        stem = strip_nifti_extension(path.name)
        if stem.startswith(SPINE_BONE_PREFIXES):
            selected.append(path)
    return selected


def load_nifti_binary_in_reference_grid(path: Path, reference_img) -> Tuple[np.ndarray, Dict[str, object]]:
    """
    Loads a binary mask and takes it to the voxel grid of reference_img
    (axis permutation and flips derived from the two affine matrices; no
    resampling). The resulting affine matrix must match the reference one
    (tolerance AFFINE_TOLERANCE_MM): otherwise the masks are not in the same
    physical space as the segmentation and the ROI is not valid.
    """
    img = nib.load(str(path))
    data = np.asanyarray(img.dataobj)
    if data.ndim != 3:
        raise ValueError(f"A 3D volume was expected in {path}, but its shape is {data.shape}")
    transform = ornt_transform(io_orientation(img.affine), io_orientation(reference_img.affine))
    reoriented = apply_orientation(data, transform)
    new_affine = img.affine @ inv_ornt_aff(transform, img.shape)
    if reoriented.shape != tuple(reference_img.shape[:3]):
        raise ValueError(
            f"The reoriented mask {path.name} does not have the shape of the reference: "
            f"{reoriented.shape} versus {tuple(reference_img.shape[:3])}"
        )
    affine_diff = float(np.abs(new_affine - reference_img.affine).max())
    if affine_diff > AFFINE_TOLERANCE_MM:
        raise ValueError(
            f"The mask {path.name} does not share the physical space of the segmentation "
            f"(maximum difference of the affine matrix after reorientation = {affine_diff:.4g} mm; "
            f"axes {''.join(aff2axcodes(img.affine))} versus {''.join(aff2axcodes(reference_img.affine))}). "
            "It probably comes from another reconstruction of the CT; the vertebrae ROI is not computed."
        )
    info = {
        "bone_axcodes": "".join(aff2axcodes(img.affine)),
        "reference_axcodes": "".join(aff2axcodes(reference_img.affine)),
        "bone_reoriented": bool(not np.array_equal(transform, ornt_transform(io_orientation(reference_img.affine),
                                                                            io_orientation(reference_img.affine)))),
        "bone_affine_max_diff_mm": affine_diff,
    }
    return reoriented > 0, info


def load_combined_bone_mask(
    bone_paths: List[Path],
    expected_shape: Optional[Tuple[int, int, int]] = None,
    reference_img=None,
) -> Tuple[np.ndarray, List[str], Dict[str, object]]:
    """
    Loads a list of bone masks and merges them with a logical OR.

    Same strategy as metrics_by_bone_group.py:
        vertebrae_ROI = vertebrae_1 OR vertebrae_2 OR ...

    If expected_shape is given, the masks are checked against that geometry.
    Otherwise, the shape of the first mask is used and the others must match it.

    If reference_img (the segmentation) is given, every mask
    is reoriented to its voxel grid with the affine matrices before the union.
    """
    combined_mask = None
    mask_names: List[str] = []
    infos: List[Dict[str, object]] = []

    for bone_path in bone_paths:
        if reference_img is not None:
            bone_mask, info = load_nifti_binary_in_reference_grid(bone_path, reference_img)
            infos.append(info)
        else:
            bone_mask, _ = load_nifti_binary(bone_path)
        mask_names.append(strip_nifti_extension(bone_path.name))

        if expected_shape is not None and bone_mask.shape != expected_shape:
            raise ValueError(
                f"The mask {bone_path.name} does not match the expected geometry: "
                f"mask={bone_mask.shape}, expected={expected_shape}"
            )

        if combined_mask is None:
            combined_mask = bone_mask.copy()
        else:
            if bone_mask.shape != combined_mask.shape:
                raise ValueError(
                    f"The vertebrae masks do not have the same shape: "
                    f"actual={bone_mask.shape}, ROI_columna={combined_mask.shape}"
                )
            combined_mask |= bone_mask

    if combined_mask is None:
        raise ValueError("There are no valid vertebrae masks to build the grouped ROI.")

    orientation_info: Dict[str, object] = {key: "" for key in ORIENTATION_KEYS}
    if infos:
        orientation_info = {
            "bone_axcodes": ";".join(sorted({str(i["bone_axcodes"]) for i in infos})),
            "reference_axcodes": ";".join(sorted({str(i["reference_axcodes"]) for i in infos})),
            "bone_reoriented": any(bool(i["bone_reoriented"]) for i in infos),
            "bone_affine_max_diff_mm": max(float(i["bone_affine_max_diff_mm"]) for i in infos),
            "seg_vs_nifti_norm_affine_diff_mm": "",
        }
    return combined_mask, mask_names, orientation_info


def load_nifti_binary(path: Path) -> Tuple[np.ndarray, Tuple[float, float, float]]:
    img = nib.load(str(path))
    data = img.get_fdata()
    if data.ndim != 3:
        raise ValueError(f"A 3D volume was expected in {path}, but its shape is {data.shape}")
    spacing = tuple(float(v) for v in img.header.get_zooms()[:3])
    if len(spacing) != 3 or any(v <= 0 for v in spacing):
        raise ValueError(f"Invalid physical spacing in {path}: {spacing}")
    return data > 0, spacing


def get_nifti_shape(path: Path) -> Tuple[int, int, int]:
    shape = nib.load(str(path)).shape
    if len(shape) < 3:
        raise ValueError(f"The file {path} does not have a valid 3D shape")
    return tuple(int(v) for v in shape[:3])


def get_nifti_spacing(path: Path) -> Tuple[float, float, float]:
    """
    Returns the physical 3D spacing of the NIfTI file, in mm.

    Used to compute HD/H95/ASD in physical units. For the vertebrae ROI, the
    spacing of nifti_normalized or of the vertebrae mask itself is preferred,
    because the surfaces are computed in that space.
    """
    img = nib.load(str(path))
    spacing = tuple(float(v) for v in img.header.get_zooms()[:3])
    if len(spacing) != 3 or any(v <= 0 for v in spacing):
        raise ValueError(f"Invalid physical spacing in {path}: {spacing}")
    return spacing


def find_normalized_image(nifti_norm_root: Path, patient: str) -> Optional[Path]:
    """
    Finds the normalised image of the patient, as in metrics_by_bone_group.py.

    Expected name:
        nifti_normalized/<patient>_normalized.nii.gz

    Alternatives are only returned if there is a single compatible NIfTI.
    """
    direct = nifti_norm_root / f"{patient}_normalized.nii.gz"
    if direct.exists() and direct.is_file():
        return direct

    patient_dir = nifti_norm_root / patient
    if patient_dir.exists() and patient_dir.is_dir():
        files = sorted([p for p in patient_dir.iterdir() if is_nifti_file(p)], key=lambda p: p.name)
        if len(files) == 1:
            return files[0]

    fuzzy = sorted(
        [p for p in nifti_norm_root.iterdir() if is_nifti_file(p) and patient in p.name],
        key=lambda p: p.name,
    )
    if len(fuzzy) == 1:
        return fuzzy[0]

    return None


# -----------------------------------------------------------------------------
# Metrics
# -----------------------------------------------------------------------------

def safe_div(num: float, den: float) -> float:
    return float(num / den) if den != 0 else 0.0


def confusion_counts(gt: np.ndarray, seg: np.ndarray) -> Tuple[int, int, int, int]:
    if gt.shape != seg.shape:
        raise ValueError(f"GT and segmentation do not match: GT={gt.shape}, SEG={seg.shape}")
    tp = int(np.count_nonzero(gt & seg))
    fp = int(np.count_nonzero(~gt & seg))
    tn = int(np.count_nonzero(~gt & ~seg))
    fn = int(np.count_nonzero(gt & ~seg))
    return tp, fp, tn, fn


def confusion_counts_in_roi(gt: np.ndarray, seg: np.ndarray, roi: np.ndarray) -> Dict[str, int]:
    if not (gt.shape == seg.shape == roi.shape):
        raise ValueError(f"Incompatible shapes in the ROI: GT={gt.shape}, SEG={seg.shape}, ROI={roi.shape}")

    roi_voxels = int(np.count_nonzero(roi))
    if roi_voxels == 0:
        return {"roi_voxels": 0, "tp": 0, "fp": 0, "tn": 0, "fn": 0}

    gt_roi = gt[roi]
    seg_roi = seg[roi]
    tp = int(np.count_nonzero(gt_roi & seg_roi))
    fp = int(np.count_nonzero(~gt_roi & seg_roi))
    tn = int(np.count_nonzero(~gt_roi & ~seg_roi))
    fn = int(np.count_nonzero(gt_roi & ~seg_roi))
    return {"roi_voxels": roi_voxels, "tp": tp, "fp": fp, "tn": tn, "fn": fn}


def metrics_from_counts(tp: int, fp: int, tn: int, fn: int, roi_voxels: Optional[int] = None) -> Dict[str, float]:
    dice_den = 2 * tp + fp + fn
    jaccard_den = tp + fp + fn

    dice = 1.0 if dice_den == 0 else safe_div(2 * tp, dice_den)
    jaccard = 1.0 if jaccard_den == 0 else safe_div(tp, jaccard_den)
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
        "tp_percent": safe_div(tp, total_gt_positive) * 100.0,
        "fp_percent": safe_div(fp, total_pred_positive) * 100.0,
        "tn_percent": safe_div(tn, total_gt_negative) * 100.0,
        "fn_percent": safe_div(fn, total_gt_positive) * 100.0,
        "total_gt_positive": int(total_gt_positive),
        "total_gt_negative": int(total_gt_negative),
        "total_pred_positive": int(total_pred_positive),
        "total_pred_negative": int(total_pred_negative),
    }


def metrics_from_roi_counts(counts: Dict[str, int]) -> Dict[str, float]:
    return metrics_from_counts(
        counts["tp"], counts["fp"], counts["tn"], counts["fn"], roi_voxels=counts["roi_voxels"]
    )


def extract_surface(mask: np.ndarray) -> np.ndarray:
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 3:
        raise ValueError(f"The mask must be 3D, but its shape is {mask.shape}")
    if not np.any(mask):
        return np.zeros_like(mask, dtype=bool)
    return mask & ~binary_erosion(mask)


def calculate_surface_metrics(gt: np.ndarray, seg: np.ndarray, spacing: Tuple[float, float, float]) -> Dict[str, object]:
    """
    Computes symmetric surface metrics in mm.

    - ASD/MSD: mean of all the surface-to-surface distances in both directions.
    - HD: classical Hausdorff distance, maximum of those symmetric distances.
    - H95: 95th percentile of those distances, more robust to outliers.

    If one of the masks is empty, the distances are returned as NaN and
    surface_distances_valid=False.
    """
    gt = np.asarray(gt, dtype=bool)
    seg = np.asarray(seg, dtype=bool)

    gt_empty = not np.any(gt)
    seg_empty = not np.any(seg)

    if gt_empty and seg_empty:
        return {
            "asd_mm": math.nan,
            "msd_mm": math.nan,
            "hd_mm": math.nan,
            "h95_mm": math.nan,
            "surface_distances_valid": False,
            "surface_distances_note": "GT and segmentation are empty; there are no surfaces to compare.",
        }
    if gt_empty or seg_empty:
        return {
            "asd_mm": math.nan,
            "msd_mm": math.nan,
            "hd_mm": math.nan,
            "h95_mm": math.nan,
            "surface_distances_valid": False,
            "surface_distances_note": "Only one of the two masks is empty; ASD/MSD/H95 are not valid.",
        }

    try:
        surface_gt = extract_surface(gt)
        surface_seg = extract_surface(seg)
        if not np.any(surface_gt) or not np.any(surface_seg):
            raise ValueError("Non-empty surfaces could not be extracted.")

        dist_to_seg = distance_transform_edt(~surface_seg, sampling=spacing)
        dist_to_gt = distance_transform_edt(~surface_gt, sampling=spacing)
        distances = np.concatenate([dist_to_seg[surface_gt], dist_to_gt[surface_seg]]).astype(float)

        if distances.size == 0 or not np.all(np.isfinite(distances)):
            raise ValueError("Surface distances not finite or empty.")

        asd = float(np.mean(distances))
        hd = float(np.max(distances))
        h95 = float(np.percentile(distances, 95))
        return {
            "asd_mm": asd,
            # msd_mm: mean surface distance, equal to asd_mm.
            "msd_mm": asd,
            "hd_mm": hd,
            "h95_mm": h95,
            "surface_distances_valid": True,
            "surface_distances_note": "",
        }
    except Exception as exc:
        return {
            "asd_mm": math.nan,
            "msd_mm": math.nan,
            "hd_mm": math.nan,
            "h95_mm": math.nan,
            "surface_distances_valid": False,
            "surface_distances_note": f"Error while computing the surfaces: {exc}",
        }


# -----------------------------------------------------------------------------
# Geometric transformations
# -----------------------------------------------------------------------------

def apply_transformation(volume: np.ndarray, transformation: Dict[str, object]) -> np.ndarray:
    transformed = np.transpose(volume, transformation["perm"])
    for axis in transformation["flip_axes"]:
        transformed = np.flip(transformed, axis=axis)
    return transformed


def apply_inverse_transformation(transformed_volume: np.ndarray, transformation: Dict[str, object]) -> np.ndarray:
    restored = transformed_volume
    for axis in transformation["flip_axes"]:
        restored = np.flip(restored, axis=axis)
    inverse_perm = tuple(np.argsort(transformation["perm"]))
    return np.transpose(restored, inverse_perm)


def alignment_from_affines(segmentation_img, ground_truth_img) -> Dict[str, object]:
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


def prepare_comparison_space_for_roi(
    gt: np.ndarray,
    seg: np.ndarray,
    transformed_seg: np.ndarray,
    roi_shape: Tuple[int, int, int],
    transformation: Dict[str, object],
) -> Dict[str, object]:
    """
    Prepares the GT and the segmentation for their comparison inside a bone ROI.

    Main case:
        bone ROI == original segmentation == nifti_normalized.
        The GT is taken to the space of the segmentation with the inverse transformation.

    Fallback:
        bone ROI == GT == transformed segmentation.
    """
    if roi_shape == seg.shape:
        gt_in_seg_space = apply_inverse_transformation(gt, transformation)
        if gt_in_seg_space.shape != seg.shape:
            raise ValueError(
                f"The inverse GT does not match the segmentation: GT_inv={gt_in_seg_space.shape}, SEG={seg.shape}"
            )
        return {
            "ground_truth": gt_in_seg_space,
            "segmentation": seg,
            "spacing_source": "segmentation",
            "comparison_space": "nifti_normalized / original segmentation",
        }

    if roi_shape == gt.shape == transformed_seg.shape:
        return {
            "ground_truth": gt,
            "segmentation": transformed_seg,
            "spacing_source": "ground_truth",
            "comparison_space": "ground truth / transformed segmentation",
        }

    raise ValueError(
        f"Incompatible ROI: ROI={roi_shape}, GT={gt.shape}, SEG={seg.shape}, transformed_SEG={transformed_seg.shape}"
    )


# -----------------------------------------------------------------------------
# Checkpoints (resumption after an interruption)
# -----------------------------------------------------------------------------

def _file_signature(path: Path) -> Tuple[str, int, int]:
    stat = path.stat()
    return (path.name, int(stat.st_size), int(stat.st_mtime_ns))


def patient_fingerprint(patient: str, gt_path: Path, seg_root: Path, bones_root: Path, nifti_norm_root: Path) -> str:
    """Fingerprint of the inputs of a patient and of the script version (name, size and date)."""
    import hashlib

    parts: List[object] = [SCRIPT_VERSION, patient, _file_signature(gt_path)]
    try:
        parts.append(_file_signature(find_patient_nifti(seg_root, patient, "segmentation")))
        parts.extend(_file_signature(p) for p in list_bone_masks(find_bone_folder(bones_root, patient)))
        norm = find_normalized_image(nifti_norm_root, patient)
        parts.append(_file_signature(norm) if norm is not None else None)
    except Exception as exc:  # the same error will be reported by process_patient
        parts.append(f"error:{exc}")
    return hashlib.sha256(repr(parts).encode("utf-8")).hexdigest()


def load_checkpoint(path: Path, fingerprint: str) -> Optional[Dict[str, object]]:
    if not path.exists():
        return None
    try:
        with path.open("rb") as f:
            stored = pickle.load(f)
    except Exception:
        return None
    if stored.get("fingerprint") != fingerprint:
        return None
    return stored["result"]


def save_checkpoint(path: Path, fingerprint: str, result: Dict[str, object]) -> None:
    """Atomic write: a temporary file is written and then renamed."""
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        pickle.dump({"fingerprint": fingerprint, "result": result}, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)


def merge_aggregate(target: Dict[str, int], source: Dict[str, int]) -> None:
    for key in ["roi_voxels", "tp", "fp", "tn", "fn", "n_comparisons"]:
        target[key] += int(source[key])


# -----------------------------------------------------------------------------
# Writing the results
# -----------------------------------------------------------------------------

def empty_aggregate() -> Dict[str, int]:
    return {"roi_voxels": 0, "tp": 0, "fp": 0, "tn": 0, "fn": 0, "n_comparisons": 0}


def add_to_aggregate(aggregate: Dict[str, int], metrics: Dict[str, object]) -> None:
    for key in ["roi_voxels", "tp", "fp", "tn", "fn"]:
        aggregate[key] += int(metrics[key])
    aggregate["n_comparisons"] += 1


def metrics_from_aggregate(aggregate: Dict[str, int]) -> Dict[str, float]:
    metrics = metrics_from_counts(
        aggregate["tp"], aggregate["fp"], aggregate["tn"], aggregate["fn"], roi_voxels=aggregate["roi_voxels"]
    )
    metrics["n_comparisons"] = aggregate["n_comparisons"]
    return metrics


def fmt_num(value: object, decimals: int = 6) -> str:
    if value is None or value == "":
        return "N/A"
    try:
        value_f = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not np.isfinite(value_f):
        return "N/A"
    return f"{value_f:.{decimals}f}"


def fmt_mm(value: object) -> str:
    if value is None or value == "":
        return "N/A"
    try:
        value_f = float(value)
    except (TypeError, ValueError):
        return "N/A"
    if not np.isfinite(value_f):
        return "N/A"
    return f"{value_f:.4f} mm"


def write_csv(path: Path, rows: List[Dict[str, object]], fieldnames: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_transformations_txt(path: Path, rows: List[Dict[str, object]], skipped: List[Tuple[str, str]]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write("============================================\n")
        f.write("TRANSFORMATIONS FOR EACH PATIENT - VERTEBRAE\n")
        f.write("============================================\n\n")
        f.write("Criterion:\n")
        f.write("- The segmentation is taken to the voxel grid of the ground truth with the axis\n")
        f.write("  permutation and flips given by the affine matrices of the two NIfTI files.\n")
        f.write(f"- A case is skipped if the two grids differ by more than {AFFINE_TOLERANCE_MM} mm.\n\n")
        f.write(f"Patients processed: {len(rows)}\n")
        f.write(f"Patients skipped:   {len(skipped)}\n\n")

        for row in rows:
            f.write("--------------------------------------------\n")
            f.write(f"Patient:        {row['patient']}\n")
            f.write(f"GT:             {row['gt_path']}\n")
            f.write(f"Segmentation:   {row['seg_path']}\n")
            f.write(f"Transformation: {row['transformation_name']}\n")
            f.write(f"Permutation:    {row['transformation_perm']}\n")
            f.write(f"Flipped axes:   {row['transformation_flip_axes']}\n")
            f.write(f"Alignment Dice:     {fmt_num(row['alignment_dice'])}\n")
            f.write(f"Alignment Jaccard:  {fmt_num(row['alignment_jaccard'])}\n")
            f.write(f"Alignment ASD:      {fmt_mm(row['alignment_asd_mm'])}\n")
            f.write(f"Alignment MSD:      {fmt_mm(row['alignment_msd_mm'])}\n")
            f.write(f"Alignment HD:       {fmt_mm(row['alignment_hd_mm'])}\n")
            f.write(f"Alignment H95:      {fmt_mm(row['alignment_h95_mm'])}\n")
            f.write(f"Valid surface:      {row['alignment_surface_distances_valid']}\n")
            note = row.get("alignment_surface_distances_note", "")
            if note:
                f.write(f"Surface note:       {note}\n")
            f.write("\n")

        if skipped:
            f.write("\n============================================\n")
            f.write("SKIPPED CASES\n")
            f.write("============================================\n")
            for case, reason in skipped:
                f.write(f"- {case}: {reason}\n")


def write_global_metrics_txt(path: Path, rows: List[Dict[str, object]], global_summary: Dict[str, object]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write("============================================\n")
        f.write("WHOLE-VOLUME METRICS FOR EACH PATIENT - VERTEBRAE\n")
        f.write("============================================\n\n")
        f.write("Whole-volume comparison: GT vs transformed segmentation, in the space of the GT.\n\n")

        for row in rows:
            f.write("--------------------------------------------\n")
            f.write(f"Patient: {row['patient']}\n")
            f.write(f"Transformation: {row['transformation_name']}\n")
            for key in ["dice", "jaccard", "sensitivity", "specificity", "ppv", "npv", "accuracy"]:
                f.write(f"{key}: {fmt_num(row[key])}\n")
            f.write(f"TP={row['tp']} | FP={row['fp']} | TN={row['tn']} | FN={row['fn']}\n")
            f.write(f"GT positives={row['total_gt_positive']} | Predicted positives={row['total_pred_positive']}\n")
            f.write(f"ASD={fmt_mm(row['asd_mm'])} | MSD={fmt_mm(row['msd_mm'])} | HD={fmt_mm(row['hd_mm'])} | H95={fmt_mm(row['h95_mm'])}\n")
            if row.get("surface_distances_note"):
                f.write(f"Surface note: {row['surface_distances_note']}\n")
            f.write("\n")

        f.write("\n============================================\n")
        f.write("ACCUMULATED GLOBAL SUMMARY\n")
        f.write("============================================\n")
        f.write(f"n_patients: {global_summary['n_comparisons']}\n")
        for key in ["dice", "jaccard", "sensitivity", "specificity", "ppv", "npv", "accuracy"]:
            f.write(f"{key}: {fmt_num(global_summary[key])}\n")
        f.write(
            f"TP={global_summary['tp']} | FP={global_summary['fp']} | "
            f"TN={global_summary['tn']} | FN={global_summary['fn']}\n"
        )


def write_bone_metrics_txt(
    path: Path,
    rows: List[Dict[str, object]],
    bone_summaries: List[Dict[str, object]],
) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write("============================================\n")
        f.write("METRICS OF THE VERTEBRAE GROUPED BY LOGICAL OR\n")
        f.write("============================================\n\n")
        if ONLY_SPINE_BONES:
            f.write(f"Bone filter applied: {SPINE_BONE_PREFIXES}\n\n")
        else:
            f.write("Bone filter applied: none; all the available masks are grouped.\n\n")

        current_patient = None
        for row in rows:
            if row["patient"] != current_patient:
                current_patient = row["patient"]
                f.write("\n--------------------------------------------\n")
                f.write(f"Patient: {current_patient}\n")
                f.write("--------------------------------------------\n")
            f.write(
                f"Grouped ROI: {row['bone']} | "
                f"Jaccard={fmt_num(row['jaccard'])} | DICE={fmt_num(row['dice'])} | "
                f"HD={fmt_mm(row['hd_mm'])} | PPV={fmt_num(row['ppv'])} | "
                f"NPV={fmt_num(row['npv'])} | Sens={fmt_num(row['sensitivity'])} | "
                f"Spec={fmt_num(row['specificity'])} | "
                f"TP={row['tp']} FP={row['fp']} TN={row['tn']} FN={row['fn']} | "
                f"ASD={fmt_mm(row['asd_mm'])} H95={fmt_mm(row['h95_mm'])}\n"
            )

        f.write("\n============================================\n")
        f.write("ACCUMULATED SUMMARY BY BONE\n")
        f.write("============================================\n")
        for row in bone_summaries:
            f.write(
                f"{row['bone']} | n={row['n_comparisons']} | "
                f"Grouped Jaccard={fmt_num(row['jaccard'])} | Grouped DICE={fmt_num(row['dice'])} | "
                f"PPV={fmt_num(row['ppv'])} | NPV={fmt_num(row['npv'])} | "
                f"Sens={fmt_num(row['sensitivity'])} | Spec={fmt_num(row['specificity'])} | "
                f"TP={row['tp']} FP={row['fp']} TN={row['tn']} FN={row['fn']}\n"
            )


def build_minimal_column_rows(rows: List[Dict[str, object]]) -> List[Dict[str, object]]:
    """
    Builds the compact CSV with the vertebrae metrics.

    Columns:
        Jaccard, DICE, HD, PPV, NPV, Sens, Spec

    HD is in mm and is the maximum symmetric Hausdorff distance, computed on
    the surfaces of the GT and of the segmentation restricted to the vertebrae ROI.
    """
    minimal_rows: List[Dict[str, object]] = []
    for row in rows:
        minimal_rows.append({
            "patient": row["patient"],
            "Jaccard": row["jaccard"],
            "DICE": row["dice"],
            "HD": row["hd_mm"],
            "PPV": row["ppv"],
            "NPV": row["npv"],
            "Sens": row["sensitivity"],
            "Spec": row["specificity"],
        })
    return minimal_rows


def add_surface_summary_by_bone(
    summary_rows: List[Dict[str, object]],
    patient_rows: List[Dict[str, object]],
) -> List[Dict[str, object]]:
    """
    Adds a summary of HD/H95/ASD for the vertebrae without aggregating them from TP/FP/TN/FN.

    The surface distances are summarised from the valid per-patient values. The
    main summary uses the mean of HD; the median and the maximum are also kept
    for inspection.
    """
    rows_by_bone: Dict[str, List[Dict[str, object]]] = defaultdict(list)
    for row in patient_rows:
        rows_by_bone[str(row["bone"])].append(row)

    enriched: List[Dict[str, object]] = []
    for summary in summary_rows:
        bone = str(summary["bone"])
        valid = [
            row for row in rows_by_bone.get(bone, [])
            if row.get("surface_distances_valid") is True
            and np.isfinite(float(row.get("hd_mm", math.nan)))
        ]
        hd_values = np.array([float(row["hd_mm"]) for row in valid], dtype=float)
        h95_values = np.array([float(row["h95_mm"]) for row in valid], dtype=float)
        asd_values = np.array([float(row["asd_mm"]) for row in valid], dtype=float)

        row = dict(summary)
        row["n_surface_valid"] = int(len(valid))
        if len(valid) == 0:
            row.update({
                "hd_mean_mm": math.nan,
                "hd_median_mm": math.nan,
                "hd_max_mm": math.nan,
                "h95_mean_mm": math.nan,
                "asd_mean_mm": math.nan,
            })
        else:
            row.update({
                "hd_mean_mm": float(np.mean(hd_values)),
                "hd_median_mm": float(np.median(hd_values)),
                "hd_max_mm": float(np.max(hd_values)),
                "h95_mean_mm": float(np.mean(h95_values)),
                "asd_mean_mm": float(np.mean(asd_values)),
            })
        enriched.append(row)
    return enriched


def write_warnings_txt(path: Path, skipped: List[Tuple[str, str]], warnings: List[Tuple[str, str, str]]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write("============================================\n")
        f.write("SKIPPED CASES AND WARNINGS\n")
        f.write("============================================\n\n")
        f.write("SKIPPED CASES\n")
        if skipped:
            for case, reason in skipped:
                f.write(f"- {case}: {reason}\n")
        else:
            f.write("- None.\n")

        f.write("\nWARNINGS BY BONE / GEOMETRY\n")
        if warnings:
            for patient, item, reason in warnings:
                f.write(f"- {patient} | {item}: {reason}\n")
        else:
            f.write("- None.\n")


def process_patient(
    patient: str,
    gt_path: Path,
    seg_root: Path,
    bones_root: Path,
    nifti_norm_root: Path,
) -> Dict[str, object]:
    """
    Computes all the metrics of one patient (a checkpoint is saved for every
    patient).
    """
    transformation_rows: List[Dict[str, object]] = []
    global_rows: List[Dict[str, object]] = []
    bone_rows: List[Dict[str, object]] = []
    skipped: List[Tuple[str, str]] = []
    warnings: List[Tuple[str, str, str]] = []
    global_aggregate = empty_aggregate()
    bone_aggregates: Dict[str, Dict[str, int]] = defaultdict(empty_aggregate)


    try:
        seg_path = find_patient_nifti(seg_root, patient, "segmentation")
        bone_folder = find_bone_folder(bones_root, patient)
        bone_files = list_bone_masks(bone_folder)

        if not bone_files:
            raise FileNotFoundError(
                f"No vertebrae masks found in {bone_folder}. "
                f"Active filter: {SPINE_BONE_PREFIXES if ONLY_SPINE_BONES else 'no filter'}"
            )

        norm_path = find_normalized_image(nifti_norm_root, patient)
        norm_shape = get_nifti_shape(norm_path) if norm_path is not None else None
        norm_spacing = get_nifti_spacing(norm_path) if norm_path is not None else None

        gt, gt_spacing = load_nifti_binary(gt_path)
        seg, seg_spacing = load_nifti_binary(seg_path)

        # Segmentation -> voxel grid of the GT (affine matrices)
        transformation = alignment_from_affines(nib.load(str(seg_path)), nib.load(str(gt_path)))
        transformed_seg = apply_transformation(seg, transformation)
        alignment = metrics_from_counts(*confusion_counts(gt, transformed_seg))

        tp, fp, tn, fn = confusion_counts(gt, transformed_seg)
        global_metrics = metrics_from_counts(tp, fp, tn, fn, roi_voxels=gt.size)
        surface_global = calculate_surface_metrics(gt, transformed_seg, gt_spacing)
        global_metrics.update(surface_global)

        global_row = {
            "patient": patient,
            "gt_path": str(gt_path),
            "seg_path": str(seg_path),
            "comparison_space": "ground truth / transformed segmentation",
            "transformation_name": transformation["name"],
            "transformation_perm": transformation["perm"],
            "transformation_flip_axes": transformation["flip_axes"] if transformation["flip_axes"] else "none",
        }
        for key in COUNT_KEYS + METRIC_KEYS + SURFACE_KEYS:
            global_row[key] = global_metrics[key]
        global_rows.append(global_row)

        transformation_rows.append({
            "patient": patient,
            "gt_path": str(gt_path),
            "seg_path": str(seg_path),
            "transformation_name": transformation["name"],
            "transformation_perm": transformation["perm"],
            "transformation_flip_axes": transformation["flip_axes"] if transformation["flip_axes"] else "none",
            "alignment_dice": alignment["dice"],
            "alignment_jaccard": alignment["jaccard"],
            "alignment_asd_mm": surface_global["asd_mm"],
            "alignment_msd_mm": surface_global["msd_mm"],
            "alignment_hd_mm": surface_global["hd_mm"],
            "alignment_h95_mm": surface_global["h95_mm"],
            "alignment_surface_distances_valid": surface_global["surface_distances_valid"],
            "alignment_surface_distances_note": surface_global["surface_distances_note"],
        })

        add_to_aggregate(global_aggregate, global_metrics)

        try:
            # A single vertebrae ROI is built first with a logical OR:
            # vertebrae_ROI = vertebrae_T1 OR vertebrae_T2 OR ...
            # The Dice is not computed vertebra by vertebra: it is computed once on
            # this grouped ROI, as for the group vertebrae of metrics_by_bone_group.py.
            # The vertebrae_* masks are reoriented to the voxel grid of the
            # segmentation (same space as nifti_normalized) using their affine matrices.
            seg_img = nib.load(str(seg_path))
            spine_mask, spine_mask_names, orientation_info = load_combined_bone_mask(
                bone_files, expected_shape=norm_shape, reference_img=seg_img
            )
            if norm_path is not None:
                norm_vs_seg = float(np.abs(nib.load(str(norm_path)).affine - seg_img.affine).max())
                orientation_info["seg_vs_nifti_norm_affine_diff_mm"] = norm_vs_seg
                if norm_vs_seg > AFFINE_TOLERANCE_MM:
                    warnings.append((patient, "vertebrae", "The segmentation and nifti_normalized do not share the "
                                     f"affine matrix (maximum difference {norm_vs_seg:.4g} mm)."))
            roi_spacing = norm_spacing if norm_spacing is not None else get_nifti_spacing(bone_files[0])
            bone_name = "vertebrae"

            if not np.any(spine_mask):
                warnings.append((patient, bone_name, "The grouped vertebrae ROI is empty."))

            comparison = prepare_comparison_space_for_roi(
                gt=gt,
                seg=seg,
                transformed_seg=transformed_seg,
                roi_shape=spine_mask.shape,
                transformation=transformation,
            )

            counts = confusion_counts_in_roi(
                comparison["ground_truth"],
                comparison["segmentation"],
                spine_mask,
            )
            metrics = metrics_from_roi_counts(counts)

            surface_gt = comparison["ground_truth"] & spine_mask
            surface_seg = comparison["segmentation"] & spine_mask
            # The surfaces are restricted to the ROI. If the comparison is done in the
            # space of nifti_normalized / original segmentation, the right spacing for
            # HD/H95/ASD is that of the ROI / nifti_normalized, not necessarily that of the GT.
            spacing = roi_spacing if comparison["spacing_source"] == "segmentation" else gt_spacing
            metrics.update(calculate_surface_metrics(surface_gt, surface_seg, spacing))

            row = {
                "patient": patient,
                "bone": bone_name,
                "bone_file": ";".join(str(path) for path in bone_files),
                "included_masks": ";".join(spine_mask_names),
                "n_included_masks": len(spine_mask_names),
                "comparison_space": comparison["comparison_space"],
                "roi_spacing_mm": roi_spacing,
                "transformation_name": transformation["name"],
            }
            for key in COUNT_KEYS + METRIC_KEYS + SURFACE_KEYS:
                row[key] = metrics[key]
            row.update(orientation_info)
            bone_rows.append(row)
            add_to_aggregate(bone_aggregates[bone_name], metrics)

            print(f"[ok] {patient}")
            print(f"Transformation: {transformation['name']}")
            print(f"Vertebrae masks found for the OR: {len(bone_files)}")
            print(f"Grouped vertebrae ROI processed: {len(spine_mask_names)} masks merged with OR")
            print(f"Vertebrae Dice: {metrics['dice']:.6f}")
            print(f"Vertebrae HD: {fmt_mm(metrics['hd_mm'])}")

        except Exception as exc_bone:
            warnings.append((patient, "vertebrae", str(exc_bone)))

    except Exception as exc:
        skipped.append((patient, str(exc)))

    return {
        "transformation_rows": transformation_rows,
        "global_rows": global_rows,
        "bone_rows": bone_rows,
        "skipped": skipped,
        "warnings": warnings,
        "global_aggregate": global_aggregate,
        "bone_aggregates": dict(bone_aggregates),
    }

# -----------------------------------------------------------------------------
# Main program
# -----------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--max-seconds", type=float, default=None,
                        help="Maximum computing time of this run; the patients already "
                             "computed are saved as checkpoints and reused.")
    max_seconds = parser.parse_args().max_seconds
    dataset_root = resolve_dataset_root()
    gt_root = dataset_root / GT_DIRNAME
    seg_root = dataset_root / SEG_DIRNAME
    bones_root = dataset_root / BONES_DIRNAME
    nifti_norm_root = dataset_root / NIFTI_NORM_DIRNAME
    output_dir = dataset_root / OUTPUT_DIRNAME
    output_dir.mkdir(parents=True, exist_ok=True)

    transformation_rows: List[Dict[str, object]] = []
    global_rows: List[Dict[str, object]] = []
    bone_rows: List[Dict[str, object]] = []
    skipped: List[Tuple[str, str]] = []
    warnings: List[Tuple[str, str, str]] = []

    global_aggregate = empty_aggregate()
    bone_aggregates: Dict[str, Dict[str, int]] = defaultdict(empty_aggregate)

    checkpoint_dir = output_dir / CHECKPOINT_DIRNAME
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    pending: List[str] = []

    for patient, gt_path in iter_gt_cases(gt_root):
        fingerprint = patient_fingerprint(patient, gt_path, seg_root, bones_root, nifti_norm_root)
        checkpoint = checkpoint_dir / f"{patient}.pkl"
        result = load_checkpoint(checkpoint, fingerprint)
        if result is None:
            if max_seconds is not None and time.time() - t0 > max_seconds:
                pending.append(patient)
                continue
            result = process_patient(patient, gt_path, seg_root, bones_root, nifti_norm_root)
            save_checkpoint(checkpoint, fingerprint, result)
        else:
            print(f"[checkpoint] {patient}")

        transformation_rows.extend(result["transformation_rows"])
        global_rows.extend(result["global_rows"])
        bone_rows.extend(result["bone_rows"])
        skipped.extend(result["skipped"])
        warnings.extend(result["warnings"])
        merge_aggregate(global_aggregate, result["global_aggregate"])
        for bone_name, aggregate in result["bone_aggregates"].items():
            merge_aggregate(bone_aggregates[bone_name], aggregate)

    if pending:
        print(f"{len(pending)} patients are still pending (limit of {max_seconds} s). "
              "Run the script again to continue from the last checkpoint.")
        sys.exit(3)

    global_summary = metrics_from_aggregate(global_aggregate)
    bone_summary_rows = []
    for bone_name, aggregate in sorted(bone_aggregates.items()):
        row = {"bone": bone_name}
        row.update(metrics_from_aggregate(aggregate))
        bone_summary_rows.append(row)
    bone_summary_rows = add_surface_summary_by_bone(bone_summary_rows, bone_rows)

    minimal_column_rows = build_minimal_column_rows(bone_rows)

    transformation_fieldnames = [
        "patient", "gt_path", "seg_path", "transformation_name", "transformation_perm",
        "transformation_flip_axes", "alignment_dice", "alignment_jaccard",
        "alignment_asd_mm", "alignment_msd_mm", "alignment_hd_mm", "alignment_h95_mm",
        "alignment_surface_distances_valid", "alignment_surface_distances_note",
    ]
    global_fieldnames = [
        "patient", "gt_path", "seg_path", "comparison_space", "transformation_name",
        "transformation_perm", "transformation_flip_axes",
    ] + COUNT_KEYS + METRIC_KEYS + SURFACE_KEYS
    bone_fieldnames = [
        "patient", "bone", "bone_file", "included_masks", "n_included_masks",
        "comparison_space", "roi_spacing_mm", "transformation_name",
    ] + COUNT_KEYS + METRIC_KEYS + SURFACE_KEYS + ORIENTATION_KEYS
    surface_summary_fieldnames = [
        "n_surface_valid", "hd_mean_mm", "hd_median_mm", "hd_max_mm",
        "h95_mean_mm", "asd_mean_mm",
    ]
    bone_summary_fieldnames = ["bone", "n_comparisons"] + COUNT_KEYS + METRIC_KEYS + surface_summary_fieldnames

    write_csv(output_dir / "transformations_per_patient.csv", transformation_rows, transformation_fieldnames)

    # Main outputs: metrics computed inside the vertebrae ROI.
    write_csv(output_dir / "vertebrae_metrics_per_patient.csv", bone_rows, bone_fieldnames)
    write_csv(output_dir / "vertebrae_metrics_minimal.csv", minimal_column_rows, MINIMAL_COLUMN_FIELDNAMES)
    write_csv(output_dir / "vertebrae_summary.csv", bone_summary_rows, bone_summary_fieldnames)

    # The same tables are also saved as metrics_per_bone.csv and summary_per_bone.csv.
    write_csv(output_dir / "metrics_per_bone.csv", bone_rows, bone_fieldnames)
    write_csv(output_dir / "summary_per_bone.csv", bone_summary_rows, bone_summary_fieldnames)

    # The whole-volume metrics are saved separately, only to check the alignment.
    write_csv(output_dir / "global_alignment_metrics_per_patient.csv", global_rows, global_fieldnames)

    write_transformations_txt(output_dir / "transformations_per_patient.txt", transformation_rows, skipped)
    write_global_metrics_txt(output_dir / "global_alignment_metrics_per_patient.txt", global_rows, global_summary)
    write_bone_metrics_txt(output_dir / "vertebrae_metrics_per_patient.txt", bone_rows, bone_summary_rows)
    write_bone_metrics_txt(output_dir / "metrics_per_bone.txt", bone_rows, bone_summary_rows)
    write_warnings_txt(output_dir / "skipped_cases_and_warnings.txt", skipped, warnings)



if __name__ == "__main__":
    main()
