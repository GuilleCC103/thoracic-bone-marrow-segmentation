"""
Step 1 of Supplementary Figure S2: selection of the 56 bone structures.

From the TotalSegmentator output of every patient, the masks whose file name
contains one of the keywords below are copied to a new folder named
<patient_id>_u (suffix "_u": used structures). With the "total" task of
TotalSegmentator v2 these are 56 structures: 2 clavicles, 2 hips, 24 ribs,
2 scapulae, the sternum and 25 vertebrae (C1 to S1).

Input : totalseg_all/<patient_id>/<structure>.nii.gz
Output: totalseg_bones/<patient_id>_u/<structure>.nii.gz

Paths are relative to the working directory (the project root).
"""
import os
import shutil
import time

# Start the timer
start_time = time.time()

# Keywords of the selected bone structures (TotalSegmentator names)
keywords = ['clavicula', 'hip', 'rib', 'scapula', 'sternum', 'vertebrae']

# Source and destination directories
source = r"totalseg_all"
destination = r"totalseg_bones"

# Make sure that the destination folder exists
if not os.path.exists(destination):
    os.makedirs(destination)

# Loop over the patient folders of the source directory
for folder in os.listdir(source):
    folder_path = os.path.join(source, folder)

    # Only folders are processed
    if os.path.isdir(folder_path):
        # New folder with the suffix "_u" in the destination directory
        new_folder = folder + "_u"
        new_folder_path = os.path.join(destination, new_folder)

        # Create the destination folder if needed
        if not os.path.exists(new_folder_path):
            os.makedirs(new_folder_path)

        # Loop over the files of the original folder
        for file in os.listdir(folder_path):
            file_path = os.path.join(folder_path, file)

            # Copy the file if it is a file whose name contains one of the keywords
            if os.path.isfile(file_path) and any(word in file.lower() for word in keywords):
                shutil.copy2(file_path, os.path.join(new_folder_path, file))

# Compute and print the total time
end_time = time.time()
total_time = end_time - start_time
minutes, seconds = divmod(total_time, 60)
print(f"\nCompleted in {int(minutes)} minutes and {int(seconds)} seconds.")
