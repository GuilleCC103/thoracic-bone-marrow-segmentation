"""
Runs the whole pipeline of Supplementary Figure S2, step by step.

Each step is a separate script in the folder "pipeline". Every script is run
with the Python interpreter of the conda environment "totalsegmentator":

    conda run -n totalsegmentator python pipeline/<script>

Run it from the project root (the folder that contains "pipeline/" and the
input folder "dicom/"):

    python pipeline/run_pipeline.py

Steps:
  01  DICOM to NIfTI conversion
  02  TotalSegmentator, default task                         (step 1)
  03  Selection of the 56 bone structures                    (step 1)
  04  Window [-160, 240] HU, rescaling and per-bone images   (step 2)
  05  Bone mask: union of the selected structures            (used in step 7)
  06a-06g  Marrow extraction with Otsu for each bone group   (steps 3-7 and refinements)
  07  Union of all the structures: final marrow mask         (step 8)
"""
import os
import subprocess
import time
start_time1 = time.time()
# Folder that contains the scripts
script_dir = r"pipeline"

# Scripts to run, in order
scripts = [
    "01_dicom_to_nifti.py",
    "02_run_totalsegmentator.py",
    "03_select_bone_structures.py",
    "04_window_and_bone_masks.py",
    "05_union_bone_mask.py",
    "06a_marrow_otsu_clavicle.py",
    "06b_marrow_otsu_hip.py",
    "06c_marrow_otsu_rib.py",
    "06d_marrow_otsu_scapula.py",
    "06e_scapula_postprocessing.py",
    "06f_marrow_otsu_sternum.py",
    "06g_marrow_otsu_vertebrae.py",
    "07_merge_marrow_masks.py",
]

# Run every script in sequence inside the conda environment
for script in scripts:
    script_path = os.path.join(script_dir, script)
    if os.path.exists(script_path):
        print(f"Running: {script} in the conda environment 'totalsegmentator'")
        # On Windows, conda is a batch file and needs the shell
        subprocess.run(["conda", "run", "-n", "totalsegmentator", "python", script_path], shell=(os.name == "nt"))
        print(f"Finished: {script}")
    else:
        print(f"Not found: {script}")

print("All the scripts have been run.")
total_elapsed_time = time.time() - start_time1
minutes, seconds = divmod(total_elapsed_time, 60)
print(f"\nTotal execution time: {int(minutes)} minutes and {int(seconds)} seconds")
