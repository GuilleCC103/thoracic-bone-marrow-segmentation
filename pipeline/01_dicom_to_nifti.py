"""
DICOM to NIfTI conversion (pre-processing, before step 1 of Supplementary Figure S2).

For every patient folder in ``dicom/`` (one planning CT per folder), the DICOM
files are converted to NIfTI with dicom2nifti and saved as
``nifti/<patient_id>/<patient_id>.nii.gz``.

Input : dicom/<patient_id>/                      DICOM files of the planning CT
Output: nifti/<patient_id>/<patient_id>.nii.gz

Paths are relative to the working directory (the project root).

Each patient folder must contain only the planning CT series: the output is a
single file named <patient_id>.nii.gz, and if a folder contained several series
only one of them would be kept.
"""
import os
import dicom2nifti
import time

# Start the timer
start_time = time.time()

# Input and output directories
input_base_dir = r"dicom"
output_base_dir = r"nifti"

# Make sure that the output directory exists
os.makedirs(output_base_dir, exist_ok=True)

# Loop over the patient folders
for patient_folder in os.listdir(input_base_dir):
    input_dicom_dir = os.path.join(input_base_dir, patient_folder)
    output_patient_dir = os.path.join(output_base_dir, patient_folder)

    if os.path.isdir(input_dicom_dir):  # Only folders are processed
        os.makedirs(output_patient_dir, exist_ok=True)  # Output folder of this patient

        print(f"Converting {patient_folder}...")

        # Convert DICOM to NIfTI
        dicom2nifti.convert_directory(input_dicom_dir, output_patient_dir)

        # Rename the generated NIfTI file to <patient_id>.nii.gz
        for file in os.listdir(output_patient_dir):
            if file.endswith(".nii") or file.endswith(".nii.gz"):
                new_filename = f"{patient_folder}.nii.gz"
                new_filepath = os.path.join(output_patient_dir, new_filename)
                old_filepath = os.path.join(output_patient_dir, file)

                if old_filepath != new_filepath:
                    if os.path.exists(new_filepath):
                        os.remove(new_filepath)  # Remove the file if it already exists
                    os.rename(old_filepath, new_filepath)
                    print(f"File renamed to: {new_filename}")

        print(f"Conversion completed for {patient_folder}. Files saved in {output_patient_dir}")

# Compute and print the total time
end_time = time.time()
total_time = end_time - start_time
print(f"Conversion finished. Total time: {total_time:.2f} seconds.")
