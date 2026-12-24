# Copyright (c) 2026 Ivan Liu.
# Licensed under the GNU Affero General Public License v3.0 (AGPL-3.0).
"""Feature-selection helpers: correlation pruning, ANOVA filtering, recursive feature elimination, PCA."""
import numpy as np
import pandas as pd
from sklearn.svm import SVC
from sklearn.feature_selection import RFE
from sklearn.feature_selection import f_classif
from sklearn.decomposition import PCA


class FeatureEngineeringHelper:
    """Filter highly correlated features from training and validation datasets, returning the filtered datasets, the indices to drop based on a correlation threshold, and the remaining feature names."""

    def __init__(self):
        pass

    def remove_high_correlation(self, X_train_input, X_val_input, feature_columns, corr_threshold=0.95, verbose=False):
        """Remove features with pairwise correlations exceeding the threshold from training and validation sets, returning the filtered arrays and list of retained feature names."""
        X_train = X_train_input.copy()
        X_val = X_val_input.copy()

        corr_matrix = pd.DataFrame(X_train).corr().abs()  # Calculate correlation matrix
        upper_tri = corr_matrix.where(
            np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
        )  # Upper triangle of the matrix
        to_drop = [column for column in upper_tri.columns if any(upper_tri[column] > corr_threshold)]  # Columns to drop
        # Drop the highly correlated columns
        X_train_removed = (pd.DataFrame(X_train).drop(columns=to_drop)).to_numpy()
        X_val_emoved = (pd.DataFrame(X_val).drop(columns=to_drop)).to_numpy()
        # Remove elements based on indices
        kept_columns = [col for idx, col in enumerate(feature_columns) if idx not in to_drop]
        filtered_out_columns = [col for idx, col in enumerate(feature_columns) if idx in to_drop]
        if verbose:
            print(f"{len(filtered_out_columns)} out of {len(feature_columns)} Columns removed: {filtered_out_columns}")
        return X_train_removed, X_val_emoved, kept_columns

    def keep_high_anova(
        self, X_train_input, X_val_input, y_train, kept_columns, n_features_kept_by_anova, verbose=False
    ):
        """Perform ANOVA F-test on training features, select the top n_features_kept_by_anova by F-value, and return the filtered training and validation datasets along with the selected feature names."""
        X_train = X_train_input.copy()
        X_val = X_val_input.copy()

        kept_columns_list = list(kept_columns)
        # Calculate F-values and p-values for ANOVA
        f_values, p_values = f_classif(X_train, y_train)

        # Create a DataFrame to store feature names and their F-values
        f_values_df = pd.DataFrame({"Feature": kept_columns_list, "F_value": f_values})

        # Sort features by F-value in descending order
        f_values_df = f_values_df.sort_values(by="F_value", ascending=False)

        # Select the top 10 features
        top_features = f_values_df["Feature"].head(n_features_kept_by_anova).tolist()

        # Filter the train and validation datasets for the top 10 features
        top_feature_indices = [kept_columns_list.index(feature) for feature in top_features]
        X_train_selected = X_train[:, top_feature_indices]
        X_val_selected = X_val[:, top_feature_indices]
        kept_columns = top_features

        if verbose:
            print(f"ANOVA Selected Features: {top_features}")

        return X_train_selected, X_val_selected, kept_columns

    def RFE(
        self, X_train_input, X_val_input, y_train, random_state, kept_columns, n_kept, verbose=False, rfe_model=None
    ):
        """Perform Recursive Feature Elimination on training and validation data, returning the transformed datasets and list of selected feature names. Fits an RFE model (defaulting to linear SVC) to select the top n_kept features based on training data, then applies the selection to both sets."""
        X_train_selected = X_train_input.copy()
        X_val_selected = X_val_input.copy()
        # Perform Recursive Feature Elimination (RFE)

        if rfe_model is None:
            rfe_model = SVC(kernel="linear", random_state=random_state)

        rfe = RFE(estimator=rfe_model, n_features_to_select=n_kept)
        rfe.fit(X_train_selected, y_train)

        # Update train and validation sets with selected features
        X_train_selected = X_train_selected[:, rfe.support_]
        X_val_selected = X_val_selected[:, rfe.support_]

        # Extract the selected feature names
        selected_features = [kept_columns[i] for i in range(len(kept_columns)) if rfe.support_[i]]

        if verbose:
            print(f"RFE:{selected_features}")

        return X_train_selected, X_val_selected, selected_features

    def pca(self, X_train_input, X_val_input, explained_variance_threshold=0.85, verbose=False):
        """Apply PCA to training and validation data, selecting the minimum number of components needed to explain at least the specified variance threshold, and return both datasets transformed with those components."""
        X_train_selected = X_train_input.copy()
        X_val_selected = X_val_input.copy()

        pca = PCA()
        pca.fit_transform(X_train_selected)
        cumulative_variance = np.cumsum(pca.explained_variance_ratio_)
        optimal_num_components = np.argmax(cumulative_variance >= explained_variance_threshold) + 1
        pca = PCA(n_components=optimal_num_components)
        selected_columns = [f"PCA_{i+1}" for i in range(optimal_num_components)]
        X_train_selected = pd.DataFrame(pca.fit_transform(X_train_selected), columns=selected_columns)
        X_val_selected = pd.DataFrame(pca.transform(X_val_selected), columns=selected_columns)
        if verbose:
            print(f"Optimal number of PCA components: {optimal_num_components}")
            print(f"Shape of Features after PCA (X): {X_train_selected.shape}")

        return X_train_selected, X_val_selected
