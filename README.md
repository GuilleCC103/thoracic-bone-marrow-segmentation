# Automatic thoracic bone marrow segmentation on CT

Code accompanying the article *Automatic thoracic bone marrow segmentation on computed tomography using a modular two-step pipeline for lung cancer radiotherapy*.

- `pipeline/`: the segmentation pipeline of Supplementary Figure S2. TotalSegmentator segments the bones, and the bone marrow is then extracted from each bone structure with an intensity-based method.
- `metrics/`: the comparison of the automatic bone marrow masks with the expert masks.

No imaging or patient data are included.

## Requirements

`environment.yml` creates the conda environment `totalsegmentator` that the scripts use:

```
conda env create -f environment.yml
```

- Python 3.12 with NumPy 1.26.4, SciPy 1.15.2, scikit-image 0.25.0, nibabel 5.3.2, matplotlib 3.10.3 and dicom2nifti 2.3.4.
- TotalSegmentator 2.8.0, with nnU-Net v2 2.6.0 and PyTorch 2.7.0. For inference on a GPU, install the PyTorch 2.7.0 build that matches your CUDA version.
- `02_run_totalsegmentator.py` calls TotalSegmentator with `conda run -n totalsegmentator`, and `run_pipeline.py` runs every step in that environment.

With these versions, steps 03 to 07 reproduce the bone marrow masks of the article voxel for voxel. With NumPy 2, the Otsu threshold of a few axial slices can change slightly, so a few voxels of the masks can differ. The metric scripts give the same results with NumPy 1.26 and NumPy 2.0.

## Pipeline

All paths are relative to the working directory. Run the scripts from a project folder that contains `pipeline/` and the input folder `dicom/<patient_id>/` (the DICOM files of the planning CT of each patient):

```
python pipeline/run_pipeline.py
```

Each step can also be run on its own, in this order (for example `python pipeline/04_window_and_bone_masks.py`):

| Script | Step in Supplementary Figure S2 | Output folder |
|---|---|---|
| `01_dicom_to_nifti.py` | DICOM to NIfTI conversion | `nifti/` |
| `02_run_totalsegmentator.py` | 1. TotalSegmentator, default task | `totalseg_all/` |
| `03_select_bone_structures.py` | 1. Selection of the 56 bone structures | `totalseg_bones/<patient_id>_u/` |
| `04_window_and_bone_masks.py` | 2. Window [−160, 240] HU, rescaling to [0, 1], one image per structure | `nifti_normalized/`, `masked_ct/` |
| `05_union_bone_mask.py` | Bone mask (union of the structures), used in step 7 | `bone_union_mask/` |
| `06a_marrow_otsu_clavicle.py` | 3–7 for the clavicles | `marrow_otsu/clavicula/` |
| `06b_marrow_otsu_hip.py` | 3–7 for the hips | `marrow_otsu/hip/` |
| `06c_marrow_otsu_rib.py` | 3–7 for the ribs | `marrow_otsu/rib/` |
| `06d_marrow_otsu_scapula.py` | 3–6 for the scapulae | `marrow_otsu/scapula/` |
| `06e_scapula_postprocessing.py` | Scapula refinement (instead of step 7) | `marrow_otsu/scapula/masks/` (rewritten in place) |
| `06f_marrow_otsu_sternum.py` | 3–7 for the sternum, with its refinement | `marrow_otsu/sternum/` |
| `06g_marrow_otsu_vertebrae.py` | 3–7 for the vertebrae, with their refinement | `marrow_otsu/vertebrae/` |
| `07_merge_marrow_masks.py` | 8. Union of all the structures | `marrow_otsu/result/<patient_id>/` |

The final bone marrow mask of each patient is `marrow_otsu/result/<patient_id>/<patient_id>_otsu_marrow_binary.nii.gz`.

Steps 3 to 7 are applied to each bone structure. On each axial slice: erosion with a 3 × 3 cross (1 iteration), Otsu threshold keeping the class with the lower mean intensity, and closing with a 3 × 3 square (5 iterations). Then, in 3D: removal of the voxels with a rescaled intensity ≥ 0.99 and removal of the marrow outside the bone mask. The docstring of each script describes its inputs, outputs and implementation details.

`06e_scapula_postprocessing.py` rewrites the scapula masks written by `06d_marrow_otsu_scapula.py`, so it must be run once after each run of `06d`.

## Metrics

| Script | Patients | Region where the metrics are computed |
|---|---|---|
| `metrics_all_bones.py` | Expert masks of all the bones | Whole volume |
| `metrics_by_bone_group.py` | Expert masks of all the bones | Inside each bone group (union of the TotalSegmentator masks of the group) |
| `metrics_vertebrae.py` | Expert masks of the vertebrae only | Inside the vertebrae (union of the TotalSegmentator vertebrae masks) |

In the article, the vertebrae results pool the group `vertebrae` of `metrics_by_bone_group.py` and the results of `metrics_vertebrae.py`; both scripts compute the metrics in the same way.

Data layout for `metrics_all_bones.py` and `metrics_by_bone_group.py`, in the folder that contains `metrics/`:

```
Ground_truth/{OLD,NEW_1,NEW_2}/<patient>_gt/      expert mask (one NIfTI file)
segmentation/<patient>/                           final mask of the pipeline (one NIfTI file)
totalseg_bones/<patient>_u/                       TotalSegmentator masks of the selected bones
nifti_normalized/<patient>_normalized.nii.gz      rescaled CT from step 2
```

`OLD`, `NEW_1` and `NEW_2` are the subfolders of the expert masks. `OLD` holds the 10 development patients of the article, who were used to select the extraction method and to design the refinements. `metrics_by_bone_group.py` also reports summaries for `OLD` and for `NEW` (`NEW_1` and `NEW_2` pooled).

`metrics_vertebrae.py` reads a folder `vertebrae_dataset/` with the subfolders `GT/`, `segmentation/` (file names containing `binary`), `totalseg_bones/` and `nifti_normalized/`; the docstring of the script gives the accepted locations. It saves a checkpoint after each patient, so an interrupted run resumes where it stopped when the script is run again; `--max-seconds` stops a run after a given time.

Each script writes its results in `results_all_bones/`, `results_by_bone_group/` or `vertebrae_dataset/results_vertebrae/`.

`table2_summary.py`, run after the three metric scripts, computes the cohort summary of Table 2 from those per-patient results: mean, sample standard deviation and 95 % bootstrap confidence interval of the mean (10,000 resamples of patients, percentile method, fixed seed). As in the article, the 10 development patients (`OLD`) are excluded, which leaves 15 patients with all the bones and 60 with the vertebrae; with `--include-development` they are kept (25 and 70 patients). It writes `results_table2/table2_summary.csv` and `table2_summary.txt`.

### Definitions

- The expert mask and the automatic mask of a patient can be stored with different voxel orders. Before the comparison, the automatic mask is taken to the voxel grid of the expert mask with the axis permutation and flips derived from the affine matrices of the two NIfTI files (no resampling). A case whose two grids differ by more than 0.01 mm is skipped and listed in the reports. The TotalSegmentator masks are taken to the grid of the automatic mask in the same way.
- Dice, Jaccard, sensitivity and positive predictive value (PPV) are computed per patient in 3D from the voxel counts.
- HD95 (`h95` in the outputs) is the 95th percentile of the pooled symmetric surface distances, in millimetres, computed with the voxel spacing of the images (after the alignment, all the masks of a patient share the same voxel grid). The surface of a mask is the set of voxels removed by one binary erosion. In the vertebrae and bone-group metrics, both masks are restricted to the region before the surfaces are extracted.
- The scripts also write specificity, negative predictive value, accuracy and the average surface distance, which are not reported in the article.
- When the expert and automatic masks are both empty inside a bone group (`metrics_by_bone_group.py`) or inside the vertebrae (`metrics_vertebrae.py`), Dice and Jaccard are 1 by convention, and the surface distances are not defined (NaN). In `metrics_all_bones.py` (whole volume), two empty masks would give surface distances of 0 mm; this case does not occur in the study data.

## License

The code of this repository is released under the Apache License 2.0 (see `LICENSE`). TotalSegmentator and its pretrained weights are not included: they are downloaded separately and are distributed by their authors under their own license (Apache License 2.0 for the default `total` task).
