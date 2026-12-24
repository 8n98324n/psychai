# Copyright (c) 2026 Ivan Liu.
# Licensed under the GNU Affero General Public License v3.0 (AGPL-3.0).
"""Preprocessing utilities: outlier removal and replacement (median, bounds, cosine-similarity based)
and assembly of training matrices from feature tables.
"""
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import pandas as pd
import numpy as np
from sklearn.decomposition import PCA
from sklearn.feature_selection import VarianceThreshold
from sklearn.metrics.pairwise import cosine_similarity


class DataPreprocessor:
    """Initialize a data preprocessor for outlier removal and filtering operations."""

    def __init__(self):
        """ """

    def remove_outliers(self, input_data, column_name, taylor_multiplier):
        """Remove outliers from input_data in the specified column using the interquartile range method, where outliers are values outside the range defined by Q1 and Q3 adjusted by taylor_multiplier times the IQR; return the filtered data, or the original data if an error occurs."""
        try:
            # Calculate Q1 and Q3
            Q1 = input_data[column_name].quantile(0.25)
            Q3 = input_data[column_name].quantile(0.75)

            # Calculate IQR and thresholds
            IQR = Q3 - Q1
            lower_threshold = Q1 - taylor_multiplier * IQR
            higher_threshold = Q3 + taylor_multiplier * IQR

            # Filter out outliers
            return_data = input_data[
                (input_data[column_name] > lower_threshold) & (input_data[column_name] < higher_threshold)
            ]
            return return_data
        except Exception as e:
            print(f"ERROR: {column_name}: {e}")
            return input_data

    #             df.loc[(df[group_column] == group) & is_outlier, column] = group_median

    #             X.loc[(X['Group'] == group) & is_outlier, column] = group_median

    def prepare_training_data_given_X_y(
        self,
        df,
        X,
        y,
        X_columns,
        y_column,
        column_to_split="",
        correlation_threshold=0.05,
        explained_variance_threshold=0.9,
        remove_redundant_features=True,
        remove_low_variance=True,
        variance_threshold=0.01,
        use_pca=False,
        outlier_strategies=["Replace with Median"],
        random_state=1,
        model_name="Random Forest",
    ):
        """
        Prepares data for machine learning by extracting features and labels, handling missing values,
        scaling the features, and optionally removing redundant and/or low variance features and/or applying PCA.

        Parameters:
        - X_columns: List of columns to be used as features.
        - y_column: Column name of the target variable.
        - explained_variance_threshold: Proportion of variance to retain for PCA (default is 0.95).
        - remove_redundant_features: Whether to remove redundant features based on correlation (default is True).
        - correlation_threshold: remove_redundant_features threshold (default is 0.9)
        - remove_low_variance: Whether to remove features with low variance (default is True).
        - variance_threshold: The threshold for variance to determine low variance features (default is 0.01).
        - use_pca: Whether to apply PCA for dimensionality reduction (default is False).

        Returns:
        - X_train, y_train: Training features and labels.
        - X_test, y_test: Testing features and labels.
        """
        print("Missing values in features (X):", X.isnull().sum().sum())
        print("Missing values in target (y):", pd.Series(y).isnull().sum())
        X = X.fillna(X.mean())  # Fill missing values with column means

        if remove_low_variance:
            selector = VarianceThreshold(threshold=variance_threshold)
            X_selected = selector.fit_transform(X)
            # Get column names of retained features after variance threshold
            retained_features = [
                X_columns[i] for i in range(len(X_columns)) if selector.variances_[i] > variance_threshold
            ]
            X = pd.DataFrame(X_selected, columns=retained_features)  # Convert back to DataFrame
            print(f"Retained features after low variance filtering: {retained_features}")
            print(
                f"Removed {len(X_columns) - len(retained_features)} low variance features out of {len(X_columns)} total features."
            )

        if remove_redundant_features:
            correlation_matrix = X.corr().abs()
            upper_tri = correlation_matrix.where(np.triu(np.ones(correlation_matrix.shape), k=1).astype(bool))
            to_drop = [column for column in upper_tri.columns if any(upper_tri[column] > correlation_threshold)]
            X = X.drop(columns=to_drop)
            print(
                f"Removed {len(to_drop)} redundant features out of {len(X_columns)} total features based on correlation: {to_drop}"
            )

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)  # Standardize features
        X = pd.DataFrame(X_scaled, columns=X.columns)  # Convert back to DataFrame to retain column names

        if use_pca:
            pca = PCA()
            _ = pca.fit_transform(X)
            cumulative_variance = np.cumsum(pca.explained_variance_ratio_)
            optimal_num_components = np.argmax(cumulative_variance >= explained_variance_threshold) + 1
            pca = PCA(n_components=optimal_num_components)
            X = pd.DataFrame(pca.fit_transform(X), columns=[f"PCA_{i+1}" for i in range(optimal_num_components)])
            print(f"Optimal number of PCA components: {optimal_num_components}")
            print(f"Shape of Features after PCA (X): {X.shape}")

        if column_to_split and column_to_split in df.columns:
            # Split by unique values in column_to_split from `self.df`
            unique_values = df[column_to_split].unique()
            train_values, test_values = train_test_split(unique_values, test_size=0.2, random_state=random_state)

            # Get train and test indices based on column_to_split in self.df
            train_indices = df[df[column_to_split].isin(train_values)].index
            test_indices = df[df[column_to_split].isin(test_values)].index

            # Use the train and test indices to subset X and y
            X_train = X.loc[X.index.intersection(train_indices)]
            X_test = X.loc[X.index.intersection(test_indices)]
            y_train = y[X_train.index]
            y_test = y[X_test.index]
        else:
            # Default row-wise split
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, stratify=y, random_state=random_state
            )

        unique_train, counts_train = np.unique(y_train, return_counts=True)
        print("Class distribution in training set:", dict(zip(unique_train, counts_train)))

        unique_test, counts_test = np.unique(y_test, return_counts=True)
        print("Class distribution in testing set:", dict(zip(unique_test, counts_test)))

        from sklearn.utils import shuffle

        # Shuffle training data
        X_train_shuffled, y_train_shuffled = shuffle(X_train, y_train, random_state=random_state)

        # Shuffle testing data
        X_test_shuffled, y_test_shuffled = shuffle(X_test, y_test, random_state=random_state)
        # Return the prepared data for use in model training and testing
        return X_train_shuffled, y_train_shuffled, X_test_shuffled, y_test_shuffled

    def replace_outliers_with_median(self, df, k=1.5, skip_columns=["Group", "user_id"]):
        """
        This function replaces outliers in each feature column of a DataFrame with the overall median
        of that column. Outliers are identified using the IQR method where:
            mins = df[column] < Q1 - k * IQR
            maxs = df[column] > Q3 + k * IQR
        Additionally, NaN values are treated as outliers and replaced by the column's median.

        Arguments:
        df : pandas DataFrame with 'Group', 'user_id', and feature columns
        k : multiplier for IQR to define outliers (default is 1.5)

        Returns:
        df : DataFrame with outliers and NaN values replaced by the column's median
        """
        # List of feature columns (excluding Group and user_id)
        feature_columns = [col for col in df.columns if col not in skip_columns]

        # Iterate over each feature column
        for column in feature_columns:
            # Calculate Q1, Q3, and IQR for the entire DataFrame column
            Q1 = df[column].quantile(0.25)
            Q3 = df[column].quantile(0.75)
            IQR = Q3 - Q1

            # Calculate the lower and upper bounds for outliers
            lower_bound = Q1 - k * IQR
            upper_bound = Q3 + k * IQR

            # Identify the outliers: below lower bound, above upper bound, or NaN
            is_outlier = (df[column] < lower_bound) | (df[column] > upper_bound) | pd.isna(df[column])

            # Get the overall median of the column
            column_median = df[column].median()

            # Replace outliers with the column's median
            df.loc[is_outlier, column] = column_median

        return df

    def calculate_cosine_similarity(self, df):
        """
        This function calculates the cosine similarity between each row of the DataFrame.
        It returns a DataFrame where each cell contains the cosine similarity score
        between the rows in the original DataFrame.

        Arguments:
        df : pandas DataFrame with numerical features

        Returns:
        similarity_df : pandas DataFrame with cosine similarity scores
        """
        # Ensure the DataFrame has no non-numeric columns (e.g., 'Group', 'user_id')
        numeric_df = df.select_dtypes(include=[np.number])

        # Calculate the cosine similarity matrix
        similarity_matrix = cosine_similarity(numeric_df)

        # Convert to DataFrame for better readability
        similarity_df = pd.DataFrame(similarity_matrix, index=df.index, columns=df.index)

        return similarity_df

    def replace_outliers_with_most_similar_median(self, df, similarity_df, k=1.5, skip_columns=["Group", "user_id"]):
        """
        This function replaces outliers in each feature column of a DataFrame with the median
        of the 5 most similar rows (based on cosine similarity). Outliers are identified using the IQR method:
            mins = df[column] < Q1 - k * IQR
            maxs = df[column] > Q3 + k * IQR
        Additionally, NaN values are treated as outliers and replaced by the median of the 5 most similar rows.

        Arguments:
        df : pandas DataFrame with 'Group', 'user_id', and feature columns
        k : multiplier for IQR to define outliers (default is 1.5)

        Returns:
        df : DataFrame with outliers and NaN values replaced by the median of the 5 most similar rows
        """
        # List of feature columns (excluding Group and user_id)
        feature_columns = [col for col in df.columns if col not in skip_columns]

        # Iterate over each feature column
        for column in feature_columns:
            # Calculate Q1, Q3, and IQR for the entire DataFrame column
            Q1 = df[column].quantile(0.25)
            Q3 = df[column].quantile(0.75)
            IQR = Q3 - Q1

            # Calculate the lower and upper bounds for outliers
            lower_bound = Q1 - k * IQR
            upper_bound = Q3 + k * IQR

            # Identify the outliers: below lower bound, above upper bound, or NaN
            is_outlier = (df[column] < lower_bound) | (df[column] > upper_bound) | pd.isna(df[column])

            # Replace outliers with the median of the 5 most similar rows
            for i, is_out in enumerate(is_outlier):
                if is_out:  # If the value is an outlier
                    try:
                        number_to_compare = int(0.1 * len(feature_columns))
                        # Get the row index of the 5 most similar rows based on cosine similarity
                        similar_rows = (
                            similarity_df.iloc[i].nlargest(number_to_compare + 1).index[1:]
                        )  # Exclude the row itself
                        # Get the median of these 5 rows for the current column
                        similar_medians = df.loc[similar_rows, column]
                        median_of_similar = similar_medians.median()

                        # Replace the outlier with the median of the 5 most similar rows
                        df.at[i, column] = median_of_similar
                    except Exception as e:
                        print(f"Errorat row {i}:{e} ")
        return df

    def remove_rows_with_m_outliers(self, df, k=1.5, m=10, skip_columns=["Group", "user_id"]):
        """
        This function removes rows from the DataFrame where k or more of the feature columns are outliers.

        Outliers are identified using the IQR method:
            mins = df[column] < Q1 - k * IQR
            maxs = df[column] > Q3 + k * IQR
        Arguments:
        df : pandas DataFrame with 'Group', 'user_id', and feature columns
        k : minimum number of outliers required in a row to remove that row
        skip_columns : columns to be excluded from feature analysis (e.g., 'Group', 'user_id')

        Returns:
        df : DataFrame with rows removed where k or more columns are outliers
        """
        # List of feature columns (excluding Group and user_id)
        feature_columns = [col for col in df.columns if col not in skip_columns]

        # Create a boolean DataFrame for identifying outliers
        outlier_mask = pd.DataFrame(False, index=df.index, columns=feature_columns)

        # Calculate the IQR for each feature column
        for column in feature_columns:
            Q1 = df[column].quantile(0.25)
            Q3 = df[column].quantile(0.75)
            IQR = Q3 - Q1

            # Calculate the lower and upper bounds for outliers
            lower_bound = Q1 - k * IQR
            upper_bound = Q3 + k * IQR

            # Identify outliers (True if outlier, False otherwise)
            outlier_mask[column] = (df[column] < lower_bound) | (df[column] > upper_bound) | pd.isna(df[column])

        # Count the number of outliers in each row
        outlier_counts = outlier_mask.sum(axis=1)

        # Remove rows where outliers count >= m
        df_cleaned = df[outlier_counts < m]

        return df_cleaned

    # Define a function to handle outliers with a parameter k, ensuring columns are numerical
    def replace_outliers_with_bounds(self, df, k=1.5):
        # Iterate through each column
        """Replace values in numeric columns that fall outside the interquartile range bounds with the respective bound value, using k times the IQR to define the bounds."""
        for col in df.columns:
            # Check if the column is numerical
            if pd.api.types.is_numeric_dtype(df[col]):
                # Skip columns with all NaN values
                if df[col].isna().all():
                    continue

                # Calculate Q1 (25th percentile) and Q3 (75th percentile)
                Q1 = df[col].quantile(0.25)
                Q3 = df[col].quantile(0.75)
                # Calculate the IQR
                IQR = Q3 - Q1
                # Calculate lower and upper bounds using k
                lower_bound = Q1 - k * IQR
                upper_bound = Q3 + k * IQR

                # Replace outliers with bounds, preserving NaN values
                df[col] = df[col].apply(
                    lambda x: upper_bound if x > upper_bound else (lower_bound if x < lower_bound else x)
                )
        return df

    def prepare_training_data(
        self,
        df,
        X_columns,
        y_column,
        column_to_split="",
        explained_variance_threshold=0.95,
        correlation_threshold=0.9,
        remove_redundant_features=True,
        remove_low_variance=False,
        variance_threshold=0.01,
        use_pca=False,
        outlier_strategies=["Replace with Median"],
        k=1.5,
        random_state=1,
    ):
        """
        Prepares data for machine learning by extracting features and labels, handling missing values,
        scaling the features, and optionally removing redundant and/or low variance features and/or applying PCA.

        Parameters:
        - X_columns: List of columns to be used as features.
        - y_column: Column name of the target variable.
        - explained_variance_threshold: Proportion of variance to retain for PCA (default is 0.95).
        - remove_redundant_features: Whether to remove redundant features based on correlation (default is True).
        - remove_low_variance: Whether to remove features with low variance (default is True).
        - variance_threshold: The threshold for variance to determine low variance features (default is 0.01).
        - use_pca: Whether to apply PCA for dimensionality reduction (default is False).

        Returns:
        - X_train, y_train: Training features and labels.
        - X_test, y_test: Testing features and labels.
        """

        X = df[X_columns].copy()  # Extract features as DataFrame
        y = df[y_column].values  # Extract target variable as numpy array

        return self.prepare_training_data_given_X_y(
            df,
            X,
            y,
            X_columns,
            y_column,
            column_to_split=column_to_split,
            correlation_threshold=correlation_threshold,
            explained_variance_threshold=explained_variance_threshold,
            remove_redundant_features=remove_redundant_features,
            remove_low_variance=remove_low_variance,
            variance_threshold=variance_threshold,
            use_pca=use_pca,
            outlier_strategies=outlier_strategies,
            random_state=random_state,
        )

        #     X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
