# Copyright (c) 2026 Ivan Liu.
# Licensed under the GNU Affero General Public License v3.0 (AGPL-3.0).
"""Loader that discovers and reads per-experiment data files matching a naming pattern."""

import os

import pandas as pd

from psychai.data.data_loader import DataLoader
from psychai.data.exp_df_helper import ExpDataFrameHelper


class ExpDataLoader(DataLoader):
    """Load experimental data files from a multi-user directory structure, filter by user ID range and filename attributes, optionally append group information from a CSV file, and store matching results."""

    def __init__(self):
        self.df_helper = ExpDataFrameHelper()
        pass

    def load(
        self, user_id_range, base_directory, attribute_filters, modality_value, path_group_csv="", keep_largest=False
    ):
        """
        Initialize an ExperimentFileFilter object for filtering files that meet criteria in a multi-user file structure.

        Typical directory structure example:
            base_directory/
                ├── 001/
                │     ├── Segment_Audio/
                │     └── PPG/
                ├── 002/
                └── ...

        Parameters:
        - base_directory (str):
              Root directory containing all user folders (e.g., "./data/experiment").

        - attribute_filters (list of tuples):
              List of filter conditions, for example:
              [(2, "1"), (3, "10")]
              Indicates: the 2nd field of the filename must be "1", or the 3rd field must be "10".
              Fields are obtained by splitting the filename on "_".

        - modality_value (str):
              Name of the modality subfolder, for example:
              "PPG", "Segment_Audio", "RecordedVideo", etc.

        Attributes:
        - matching_files: Dictionary used to store information about all files meeting the criteria, which can be converted to a DataFrame.
        """
        self.user_id_range = user_id_range
        self.base_directory = base_directory
        self.attribute_filters = attribute_filters
        self.modality_value = modality_value
        self.matching_files = []  # Store final filtered results

        df_file = self.get_matching_files(self.user_id_range)

        if path_group_csv != "":
            df_file = self.df_helper.append_group_info(df_file, path_group_csv)

        if keep_largest:
            df_file = self.df_helper.keep_largest(df_file)

        return df_file

    def __filter_files_by_attributes(self, file_name):
        """
        Filter based on multiple fields in the filename.

        The filename format should be similar to the following:
            SUBJ_001_1_10_21_14_30_45.wav
                     ↑
              parts[2] = "1"
                     ↑
              parts[3] = "10" etc.

        Filter logic:
        - First split the filename with "_"
        - Check if any (index, value) pair in attribute_filters matches
          Note: the current version uses OR logic — return True if any match

        Parameters:
        - file_name (str): filename (without path)

        Returns:
        - bool: whether the filter passes
        """
        # Split filename
        parts = file_name.split("_")

        # Iterate through each filter condition
        for attribute_index, attribute_value in self.attribute_filters:
            # Is the index reasonable? And does the value of this field match the filter value?
            if attribute_index < len(parts) and parts[attribute_index] == attribute_value:
                return True

        # If no filter conditions are met → does not pass
        return False

    def __process_user_folder(self, user_id):
        """
        Process a single user folder (e.g., 001, 002) and check files in the specified modality directory.

        Steps:
        1. Construct the complete path, for example:
               "./data/experiment/001/PPG/"
        2. Check if the modality subfolder exists
        3. Iterate through all filenames and apply filter judgment
        4. Record all information for matching files, including:
               - user_id
               - modality
               - attribute_value (from filename)
               - file_path
               - file_size
               - each part of the file name (part_0, part_1...)
        """

        # Convert user_id to 3-digit format, e.g. 1 → "001"
        user_folder = f"{user_id:03d}"

        # Construct the full modality path
        modality_folder = os.path.join(self.base_directory, user_folder, self.modality_value)

        # If directory exists → traverse all files in that directory
        if os.path.exists(modality_folder):
            for file_name in os.listdir(modality_folder):

                # Determine whether the filename passes through attribute_filters
                if self.__filter_files_by_attributes(file_name):

                    # split file name
                    parts = file_name.split("_")

                    # Full path
                    file_path = os.path.join(modality_folder, file_name)

                    # Add various fields to the result
                    file_info = {
                        "user_id": user_id,
                        "modality": self.modality_value,
                        "attribute_index": 2,
                        # Corresponding to parts[2] (your logic)
                        "attribute_value": parts[2],
                        "files": file_path,
                        "file_size": os.path.getsize(file_path),
                    }

                    # Add parts[0], parts[1], ..., parts[n] to the dictionary respectively
                    for i, part in enumerate(parts):
                        file_info[f"part_{i}"] = part

                    # Record results
                    self.matching_files.append(file_info)

        else:
            # If the modality subfolder does not exist → print a prompt
            print(f"{self.modality_value} folder not found for user {user_folder}")

        pass

    def __find_matching_files(self, user_range):
        """
        Execute batch filtering across multiple user_id ranges.

        Parameters:
        - user_range (range): For example, range(1, 14), processes users 001~013.

        Process:
        1. Iterate through each user_id in the range
        2. Call process_user_folder(user_id)
        3. Finally print the number of matches found
        """
        for user_id in user_range:
            self.__process_user_folder(user_id)

        print(f"Total matching files found: {len(self.matching_files)}")

    def get_matching_files(self, user_range):
        """
        Execute filtering and return all matched file information as a DataFrame.

        Parameters:
        - user_range (range): For example, range(1,14)

        Returns:
        - DataFrame containing:
             user_id
             attribute_index
             attribute_value
             files
             file_size
             part_0
             part_1
             part_2
             ...
        """
        # Clear previous results (avoid accumulation)
        self.matching_files = []

        # Perform the search
        self.__find_matching_files(user_range)

        # Convert to DataFrame
        df = pd.DataFrame(self.matching_files)
        return df
