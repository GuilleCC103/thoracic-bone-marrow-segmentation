"""
Step 1 of Supplementary Figure S2: skeleton segmentation with TotalSegmentator.

TotalSegmentator is run with its default task ("total") on the planning CT of
every patient, inside the conda environment "totalsegmentator":

    TotalSegmentator -i <nifti file> -o <output folder>

Input : nifti/<patient_id>/<patient_id>.nii.gz
Output: totalseg_all/<patient_id>/<structure>.nii.gz   (one binary mask per structure)

Paths are relative to the working directory (the project root).
"""
import os
import subprocess
import time

# Start the timer
start_time = time.time()

# Input directory
patients_dir = r"nifti"
# Output directory
output_dir = r"totalseg_all"

# Loop over the patient folders
for folder in os.listdir(patients_dir):
    patient_path = os.path.join(patients_dir, folder)
    patient_output_path = os.path.join(output_dir, folder)

    # Only folders are processed
    if os.path.isdir(patient_path):
        # Loop over the files of the patient folder
        for file in os.listdir(patient_path):
            if file.endswith(".nii.gz"):  # NIfTI files only
                input_path = os.path.join(patient_path, file)

                # Create the output folder if needed
                os.makedirs(patient_output_path, exist_ok=True)

                # Command run inside the conda environment
                command = ["conda", "run", "-n", "totalsegmentator", "TotalSegmentator", "-i", input_path, "-o", patient_output_path]

                # Run TotalSegmentator (on Windows, conda is a batch file and needs the shell)
                subprocess.run(command, shell=(os.name == "nt"))

                print(f"Processed: {input_path} -> {patient_output_path}")

# Compute and print the total time (mm:ss)
end_time = time.time()
total_time = end_time - start_time
minutes, seconds = divmod(total_time, 60)
print(f"Finished. Total time: {int(minutes)} minutes and {int(seconds)} seconds.")
