# Copyright (c) 2026 Ivan Liu.
# Licensed under the GNU Affero General Public License v3.0 (AGPL-3.0).
"""Experiment-level dataframe operations: merging, group annotation, per-subject aggregation,
baseline subtraction, outlier handling, and summary columns.
"""

import pandas as pd

import psychai
from psychai.data.df_helper import DataFrameHelper


class ExpDataFrameHelper(DataFrameHelper):
    """Provide helper methods for manipulating experiment DataFrames: append group assignments from a participant file, retain the largest file per user and part, and merge multiple DataFrames on user_id while preserving unique group information."""

    def __init__(self):
        # Constructor, currently not initializing any properties
        # Can add logging, path configuration, caching and other extensions in the future
        pass

    def append_group_info(self, df_input, path_participant_info):
        """Merge the input DataFrame with participant group information by user_id using a left join, returning the combined result."""
        df_participant = pd.read_csv(path_participant_info)
        df_updated = pd.merge(df_input, df_participant[["user_id", "Group"]], on="user_id", how="left")
        return df_updated

    def keep_largest(self, df_input):
        """Return a copy of the input DataFrame filtered to keep only the row with the largest file_size value for each unique combination of user_id and part_2, with the index reset."""
        df_largest = df_input.loc[df_input.groupby(["user_id", "part_2"])["file_size"].idxmax()]
        df_largest.reset_index(drop=True, inplace=True)
        return df_largest

    def merge_dataframe(self, dataframes):
        """
        Merge multiple DataFrames (each DataFrame must contain 'user_id' and 'Group')
        Main functionality:
        1. Check whether each DataFrame contains necessary fields
        2. Merge multiple DataFrames based on user_id (column-wise concatenation)
        3. Extract unique Group information from multiple DataFrames
        4. Final output structure:
            user_id | Group | feature_1 | feature_2 | ...
        """

        for i, df in enumerate(dataframes):
            if "user_id" not in df.columns or "Group" not in df.columns:
                # If required fields are missing, throw a clear error message
                raise KeyError(f"DataFrame at index {i} is missing 'user_id' or 'Group' column.")

        merged_data = pd.concat(
            [df.set_index("user_id").drop(columns="Group") for df in dataframes], axis=1, join="outer"
        ).reset_index()  # Restore to normal column

        #   - Extract user_id + Group from each df
        #   - drop_duplicates gets the first Group record for each user_id
        group_data = pd.concat([df[["user_id", "Group"]].drop_duplicates(subset="user_id") for df in dataframes])
        group_data = group_data.drop_duplicates(subset="user_id", keep="first")

        df_merged = pd.merge(group_data, merged_data, on="user_id", how="outer")

        return df_merged

    def calculate_mean_by_user_id(self, df):
        """
        Group data by user_id:
        1. Check that non-numeric columns are consistent within each user_id (avoid mixing multiple different Groups or text descriptions)
        2. Take the mean of numeric columns for each user
        3. Fill back consistent non-numeric columns into the final DataFrame (e.g., Group)

        Return structure:
            user_id | (mean numeric features...) | Group | other non-numeric fields...
        """

        df_consistent = df.groupby("user_id").apply(self.check_non_numerical_consistency).reset_index(drop=True)

        df_mean = df.groupby("user_id").mean(numeric_only=True).reset_index()

        non_numerical_columns = df_consistent[
            ["user_id"] + df_consistent.select_dtypes(include=["object"]).columns.tolist()
        ].drop_duplicates(subset=["user_id"])

        # Merge non-numeric fields back into the average value DataFrame
        df_mean = pd.merge(df_mean, non_numerical_columns, on="user_id", how="left")

        return df_mean

    def check_non_numerical_consistency(self, group):
        """
        Check if all non-numeric fields within a user_id group are consistent.
        If any object field (such as Group, Gender, Tags) has multiple different values,
        raise an error.

        Parameters:
            group: A sub-DataFrame for a single user_id

        Returns:
            The first row of the group (as a representative value of consistency)
        """

        # Traverse all object (non-numeric) fields
        for col in group.select_dtypes(include=["object"]).columns:
            if group[col].nunique() > 1:
                raise ValueError(f"Inconsistent values found in column '{col}' for user_id '{group.name}'")

        # If all non-numeric fields match, return the first record of that user (as representative)
        return group.iloc[0]

    def add_summary_columns(self, df: pd.DataFrame, strategies=None):
        """
        Aggregate multi-frame sequence features (e.g., median, variance, max, etc.) into summary features for each user_id,
        and return two DataFrames:
        1. df_merged: original data (frame-by-frame) + summary features (merged by user_id)
        2. df_summarized_extended: pure summary features (by user_id) with Group information attached

        Parameters:
        - df: must contain user_id and Group, with other columns as features.
        - strategies: summary strategies to apply (e.g., ["median", "variance", "max"]).

        Returns:
        - (df_merged, df_summarized_extended)
        """

        # Generate time series index (frame number) for each user
        if strategies is None:
            strategies = []
        df["seq"] = df.groupby("user_id").cumcount()

        # Extract user_id → Group mapping for adding Group column to summary later
        user_group_mapping = df[["user_id", "Group"]].drop_duplicates().set_index("user_id")["Group"]

        # Call the FeatureProcessor from psychai.feature.feature_extraction to aggregate features
        # df.iloc[:, 1:] means starting from column 1 (skipping the Group column or skipping certain non-feature columns)
        processor = psychai.feature.feature_extraction.feature_processor.FeatureProcessor()
        df_summarized = processor.summarize_features_by_column(df.iloc[:, 1:], strategies, group_by_column="user_id")

        # Copy summary DataFrame and add Group information
        df_summarized_extended = df_summarized.copy()
        df_summarized_extended["Group"] = df_summarized_extended["user_id"].map(user_group_mapping)

        # Rearrange columns of summary DataFrame: Group, user_id to the front, remaining features afterward
        last_two_columns = ["Group", "user_id"]
        other_columns = [col for col in df_summarized_extended.columns if col not in last_two_columns]
        df_summarized_extended = df_summarized_extended[last_two_columns + other_columns]

        # Merge summary features (by user_id) back into the original DataFrame (frame-by-frame data)
        # df[:-1] → Remove the last row (possibly to match original behavior? Keep your logic unchanged)
        df_merged = pd.merge(df[:-1], df_summarized, on="user_id", how="left")

        return df_merged, df_summarized_extended

    def remove_outliers_and_calculate_median(
        self, df_baseline, columns_to_process=None, remove_outlier=False, outlier_multiplier=1.5
    ):
        """
        Function:
        - (Optional) Perform IQR outlier filtering on baseline data grouped by user_id
        - Calculate the median for each user_id on the filtered baseline data

        Parameters:
        - df_baseline: baseline DataFrame, must contain user_id
        - columns_to_process: specify columns to calculate; empty to process all non-user_id columns
        - remove_outlier: whether to perform outlier filtering
        - outlier_multiplier: IQR filter multiplier (default 1.5)

        Returns:
        - DataFrame with user_id and median of each column
        """

        # To remove outliers, first group by user_id
        if columns_to_process is None:
            columns_to_process = []
        if remove_outlier:
            user_groups = df_baseline.groupby("user_id")

            # IQR Method: Q1=25th percentile, Q3=75th percentile
            def remove_outliers(series):
                Q1 = series.quantile(0.25)
                Q3 = series.quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - outlier_multiplier * IQR
                upper_bound = Q3 + outlier_multiplier * IQR
                return series[(series >= lower_bound) & (series <= upper_bound)]

            filtered_data = []
            for user_id, group in user_groups:
                filtered_group = group.copy()
                for column in group.columns:
                    if column != "user_id":
                        # Filter outliers for each column
                        filtered_group[column] = remove_outliers(group[column])
                filtered_data.append(filtered_group)

            filtered_df = pd.concat(filtered_data)

        else:
            filtered_df = df_baseline

        # Calculate median by user_id
        df_baseline_median = filtered_df.groupby("user_id").median().reset_index()

        # If columns_to_process is specified, output only partial columns
        if columns_to_process != []:
            df_results = df_baseline_median["user_id" + columns_to_process]
        else:
            df_results = df_baseline_median

        return df_results

    def remove_baseline_from_target_df(
        self, df_target, df_baseline_median, column_to_process=None, outlier_multiplier=3
    ):
        """
        Function:
        - Perform baseline correction on numeric features in the target DataFrame
        - That is: target_feature -= baseline_feature (matched by user_id)

        Parameters:
        - df_target: target data
        - df_baseline_median: baseline median (contains user_id)
        - column_to_process: feature to process; if empty, all common features
        """

        # If the user does not specify, automatically select all columns shared between baseline_median and target (excluding user_id)
        if column_to_process is None:
            column_to_process = []
        if len(column_to_process) == 0:
            column_to_process = [
                col for col in df_baseline_median.columns if col in df_target.columns and col != "user_id"
            ]

        # Merge, keeping only baseline's specified columns + user_id
        df_merged = pd.merge(
            df_target,
            df_baseline_median[column_to_process.append(pd.Index(["user_id"]))],
            on="user_id",
            suffixes=("", "_baseline"),
            how="left",
        )

        # For each specified feature: target -= baseline
        for col in column_to_process:
            df_merged[col] = df_merged[col] - df_merged[f"{col}_baseline"]

        # Keep all original columns from target
        df_merged = df_merged[df_target.columns]

        return df_merged

    def remove_outliers_by_iqr(self, df_target, column_to_process=None, outlier_multiplier=3):
        """
        Group target DataFrame by user_id and apply IQR outlier filtering on each specified column.

        Parameters:
        - df_target: Table containing user_id and features
        - column_to_process: Features to process; if empty, automatically select all numeric columns
        - outlier_multiplier: IQR multiplier (default 3)

        Returns:
        - DataFrame after removing outliers (structure remains unchanged)
        """

        # If not specified, automatically select all numeric columns
        if column_to_process is None:
            column_to_process = []
        if len(column_to_process) == 0:
            column_to_process = [
                col for col in df_target.columns if col != "user_id" and pd.api.types.is_numeric_dtype(df_target[col])
            ]

        # Define the processing function for each user_id
        def remove_column_outliers(group):
            for col in column_to_process:
                q1 = group[col].quantile(0.25)
                q3 = group[col].quantile(0.75)
                iqr = q3 - q1
                lower_bound = q1 - outlier_multiplier * iqr
                upper_bound = q3 + outlier_multiplier * iqr
                group = group[(group[col] >= lower_bound) & (group[col] <= upper_bound)]
            return group

        # By user_id execute groups sequentially
        df_filtered = df_target.groupby("user_id", group_keys=False).apply(remove_column_outliers)

        return df_filtered.reset_index(drop=True)

    def cap_outliers_by_iqr(self, df_target, column_to_process=None, outlier_multiplier=3):
        """
        Use the IQR (Interquartile Range) method to perform "capping" (Winsorizing) on specified columns,
        clipping values that exceed the upper and lower bounds to within the boundaries instead of removing entire rows.

        Functionality:
        - Group by user_id
        - Calculate Q1, Q3, IQR for each individual user
        - Clip outliers to [lower_bound, upper_bound]
        - Preserve original row count, do not remove any records

        Parameters:
            df_target (pd.DataFrame):
                Must contain 'user_id' and multiple numeric features

            column_to_process (list):
                Names of columns to process; if empty, automatically select all numeric columns (excluding user_id)

            outlier_multiplier (float):
                Multiplier of IQR used to calculate outlier bounds
                lower = Q1 - multiplier * IQR
                upper = Q3 + multiplier * IQR

        Returns:
            pd.DataFrame:
                Same structure as input, but outliers have been clipped
        """

        # If column_to_process is not specified → automatically select all numeric columns (excluding user_id)
        if column_to_process is None:
            column_to_process = []
        if len(column_to_process) == 0:
            column_to_process = [
                col for col in df_target.columns if col != "user_id" and pd.api.types.is_numeric_dtype(df_target[col])
            ]

        # Group by each user_id, then apply capping
        def cap_column_outliers(group):
            for col in column_to_process:
                # Calculate IQR
                q1 = group[col].quantile(0.25)
                q3 = group[col].quantile(0.75)
                iqr = q3 - q1

                # IQR Upper and Lower Bounds
                lower_bound = q1 - outlier_multiplier * iqr
                upper_bound = q3 + outlier_multiplier * iqr

                # Use clip for "capping"
                group[col] = group[col].clip(lower=lower_bound, upper=upper_bound)

            return group

        # Apply capping group by group per user_id
        df_capped = df_target.groupby("user_id").apply(cap_column_outliers)

        # Reset index, keep structure clean
        df_capped = df_capped.reset_index(drop=True)

        return df_capped

    def trim_data_frame(self, df: pd.DataFrame, feature_columns=None, prefix=""):
        """
        Trim the DataFrame based on specified feature columns (feature_columns),
        and automatically add two required fields: Group and user_id,
        while optionally adding a prefix to all features (prefix-).

        Parameters:
            df: Input DataFrame

            feature_columns:
                - If empty list → use all columns
                - If list → treat as Python list, must manually insert Group, user_id
                - If df.columns type (Pandas Index) → similarly insert Group, user_id

            prefix:
                - If not "", rename all feature columns to prefix-xxx
                - user_id / Group are not prefixed

        Returns:
            df_trimmed: Trimmed and prefixed DataFrame
        """

        # Situation 1: feature_columns not specified → use all columns from original DataFrame
        if feature_columns is None:
            feature_columns = []
        if len(feature_columns) == 0:
            trimmed_columns = df.columns

        else:
            # If feature_columns is a Python list
            if isinstance(feature_columns, list):
                trimmed_columns = feature_columns
                # Manually insert Group and user_id at the head
                trimmed_columns.insert(0, "user_id")
                trimmed_columns.insert(0, "Group")

            # If feature_columns is a Pandas Index (for example df.columns[3:])
            elif isinstance(feature_columns, type(df.columns)):
                trimmed_columns = feature_columns
                trimmed_columns = trimmed_columns.insert(0, "user_id")
                trimmed_columns = trimmed_columns.insert(0, "Group")

        # Trim the raw DataFrame
        df_trimmed = df.copy()[trimmed_columns]

        # If prefix is non-empty → add prefix to all feature columns
        if prefix != "":
            df_trimmed.columns = [col if i < 2 else f"{prefix}-{col}" for i, col in enumerate(trimmed_columns)]
        else:
            df_trimmed.columns = [col if i < 2 else f"{col}" for i, col in enumerate(trimmed_columns)]

        return df_trimmed
