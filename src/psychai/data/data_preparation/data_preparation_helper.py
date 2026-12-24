# Copyright (c) 2026 Ivan Liu.
# Licensed under the GNU Affero General Public License v3.0 (AGPL-3.0).
"""Data-preparation pipeline: train/test splitting, standard scaling, PCA, and dataframe access."""
import numpy as np
import pandas as pd
from scipy import stats

from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


class DataPreparationHelper:
    """
    Machine Learning Data Preparation Pipeline

    Provides structured preprocessing utilities including:

    - Missing value handling
    - Outlier removal / capping
    - Feature transformations
    - Train-test splitting
    - Feature scaling
    - PCA dimensionality reduction
    - End-to-end pipeline execution

    Design principle
    ----------------
    Internal dataframe (`self.df`) is used by all processing steps.

    Typical workflow:

        helper = DataPreparationHelper()

        X_train, X_test, y_train, y_test = helper.run_pipeline(
            df,
            parameters,
            X_columns,
            y_column,
            scale=True,
            pca=True
        )
    """

    # INITIALIZATION

    def __init__(self):

        # main dataframe
        self.df = None

        # split data
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None

        # pipeline state flags
        self._data_prepared = False
        self._data_split = False
        self._scaled = False

    # MAIN PREPARATION FUNCTION

    def prepare_data(self, df: pd.DataFrame, parameters: dict = None):
        """
        Prepare dataframe for machine learning.

        Parameters
        ----------
        df : pandas.DataFrame
            Raw dataset

        parameters : dict
            Controls preprocessing steps

        Returns
        -------
        pd.DataFrame
            Cleaned dataframe
        """

        if parameters is None:
            parameters = {}

        self.df = df.copy()

        # remove rows where every column is NaN
        if parameters.get("remove_all_nan_rows", False):
            self._remove_all_nan_rows()

        # drop rows with many missing values
        if parameters.get("drop_missing_data", False):
            self._drop_missing_data(threshold=0.1)

        # imputation
        if parameters.get("replace_missing_data_with_mean", False):
            self._handle_missing_values(strategy="mean", columns=self.df.columns[2:])

        if parameters.get("replace_missing_data_with_median", False):
            self._handle_missing_values(strategy="median", columns=self.df.columns[2:])

        # skew correction
        if parameters.get("log_transform", False):

            self._data_transform(
                columns=self.df.columns[2:],
                transformation_method="log",
                only_skewed_columns=True,
                skewness_threshold=1,
                create_new_column=False,
            )

        # outlier capping
        if parameters.get("cap_data", False):

            multiplier = parameters.get("outlier_multiplier", 3)

            self._process_outliers(strategy="cap", columns=self.df.columns[2:], outlier_multiplier=multiplier)

        self._data_prepared = True

        return self.df

    # DATA CLEANING FUNCTIONS

    def _remove_all_nan_rows(self):
        """Remove rows where all values are NaN."""

        self.df = self.df.dropna(how="all").reset_index(drop=True)

    def _drop_missing_data(self, threshold=0.5):
        """
        Drop rows with excessive missing values.
        """

        min_valid = int((1 - threshold) * self.df.shape[1])

        self.df = self.df.dropna(axis=0, thresh=min_valid)

    def _handle_missing_values(self, strategy="median", columns=None):
        """
        Replace missing numeric values using SimpleImputer.
        """

        numeric_df = self.df.select_dtypes(include=["number"])

        if columns is None:
            columns = numeric_df.columns
        else:
            columns = [c for c in columns if c in numeric_df.columns]

        imputer = SimpleImputer(strategy=strategy)

        self.df[columns] = imputer.fit_transform(self.df[columns])

    # OUTLIER PROCESSING

    def _remove_outliers_iqr(self, columns, threshold=0.5):

        outlier_flags = pd.DataFrame(index=self.df.index)

        for col in columns:

            Q1 = self.df[col].quantile(0.25)
            Q3 = self.df[col].quantile(0.75)
            IQR = Q3 - Q1

            lower = Q1 - 1.5 * IQR
            upper = Q3 + 1.5 * IQR

            outlier_flags[col] = ~self.df[col].between(lower, upper)

        outlier_count = outlier_flags.sum(axis=1)

        max_allowed = len(columns) * threshold

        self.df = self.df[outlier_count <= max_allowed]

    def _remove_outliers_zscore(self, columns, threshold=3):

        for col in columns:
            z = np.abs(stats.zscore(self.df[col]))
            self.df = self.df[z < threshold]

    def _process_outliers(self, strategy="remove", method="iqr", columns=None, threshold=0.5, outlier_multiplier=3):

        if strategy == "remove":

            if method == "iqr":
                self._remove_outliers_iqr(columns, threshold)

            elif method == "zscore":
                self._remove_outliers_zscore(columns, threshold)

        elif strategy == "cap":

            for col in columns:

                Q1 = self.df[col].quantile(0.25)
                Q3 = self.df[col].quantile(0.75)
                IQR = Q3 - Q1

                lower = Q1 - outlier_multiplier * IQR
                upper = Q3 + outlier_multiplier * IQR

                self.df[col] = np.clip(self.df[col], lower, upper)

    # DATA TRANSFORMATION

    def _data_transform(
        self,
        columns,
        transformation_method="log",
        only_skewed_columns=True,
        skewness_threshold=1,
        create_new_column=True,
    ):

        if only_skewed_columns:
            columns = self._find_highly_skewed_columns(skewness_threshold)

        for col in columns:

            min_value = self.df[col].min()
            constant = abs(min_value) + 1 if min_value <= 0 else 0

            if transformation_method == "log":

                if create_new_column:
                    self.df[f"log_{col}"] = np.log(self.df[col] + constant)
                else:
                    self.df[col] = np.log(self.df[col] + constant)

    def _find_highly_skewed_columns(self, threshold):

        skewed = []

        for col in self.df.select_dtypes(include=["float64", "int64"]):

            if abs(self.df[col].skew()) > threshold:
                skewed.append(col)

        return skewed

    # DATA SPLITTING

    def data_splitting(self, X_columns, y_column, test_size=0.2, random_state=42):
        """Split the prepared data into training and test sets using the specified columns and parameters, then store and return the splits."""
        if not self._data_prepared:
            raise RuntimeError("Run prepare_data() before splitting.")

        X = self.df[X_columns]
        y = self.df[y_column]

        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )

        self._data_split = True

        return self.X_train, self.X_test, self.y_train, self.y_test

    # FEATURE SCALING

    def standard_scaler(self, columns_to_scale):
        """Fit a StandardScaler on training data and apply it to both training and test sets for the specified columns. Require data to be split first. Return the scaled training and test feature matrices."""
        if not self._data_split:
            raise RuntimeError("Run data_splitting() before scaling.")

        scaler = StandardScaler()

        self.X_train[columns_to_scale] = scaler.fit_transform(self.X_train[columns_to_scale])

        self.X_test[columns_to_scale] = scaler.transform(self.X_test[columns_to_scale])

        self._scaled = True

        return self.X_train, self.X_test

    # PCA DIMENSIONALITY REDUCTION

    def run_pca(self, explained_variance_threshold=0.8):
        """Fit PCA to training data, determine the minimum number of components needed to explain the specified variance threshold, then transform both training and test sets to the reduced dimensionality and return all splits. Raises RuntimeError if data_splitting() has not been called first."""
        if not self._data_split:
            raise RuntimeError("Run data_splitting() before PCA.")

        pca = PCA()
        pca.fit(self.X_train)

        cumulative_variance = np.cumsum(pca.explained_variance_ratio_)

        n_components = np.argmax(cumulative_variance >= explained_variance_threshold) + 1

        pca = PCA(n_components=n_components)

        self.X_train = pd.DataFrame(
            pca.fit_transform(self.X_train), columns=[f"PCA_{i+1}" for i in range(n_components)]
        )

        self.X_test = pd.DataFrame(pca.transform(self.X_test), columns=[f"PCA_{i+1}" for i in range(n_components)])

        return self.X_train, self.X_test, self.y_train, self.y_test

    # FULL PIPELINE

    def run_pipeline(
        self,
        df,
        parameters,
        X_columns,
        y_column,
        test_size=0.2,
        scale=False,
        pca=False,
        explained_variance_threshold=0.8,
    ):
        """
        Run full ML preprocessing pipeline.

        Steps
        -----
        1. Data preparation
        2. Train/test split
        3. Optional scaling
        4. Optional PCA
        """

        self.prepare_data(df, parameters)

        self.data_splitting(X_columns, y_column, test_size=test_size)

        if scale:
            self.standard_scaler(X_columns)

        if pca:
            self.run_pca(explained_variance_threshold)

        return self.X_train, self.X_test, self.y_train, self.y_test

    # ACCESSORS

    def get_data_frame(self):
        """Return the internal DataFrame object."""
        return self.df

    def get_splitted_data(self):
        """Return the training and test feature sets and their corresponding labels."""
        return self.X_train, self.X_test, self.y_train, self.y_test
