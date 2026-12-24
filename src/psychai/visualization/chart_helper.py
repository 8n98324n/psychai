# Copyright (c) 2026 Ivan Liu.
# Licensed under the GNU Affero General Public License v3.0 (AGPL-3.0).
# Import plotting and data analysis libraries
"""Plotting helpers: scatter (2D/3D), KDE, count bars, decision regions, heatmaps,
and confusion matrices.
"""
from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import seaborn as sns
from matplotlib import font_manager
from matplotlib.colors import ListedColormap
from scipy.stats import f_oneway, ttest_1samp, ttest_ind


class ChartHelper:
    """
    ChartHelper: a utility class for common visualizations and simple statistical annotations on a DataFrame; the methods plot and display directly from the passed-in DataFrame.
    """

    def __init__(self, font_path="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", df=None):
        self.font_prop = font_manager.FontProperties(fname=font_path)
        # Optional DataFrame held by the instance; methods fall back to their own
        # `df` argument when this is None.
        self.df = df

    def plot_3d_scatter(
        self,
        df,
        xyz_cols,
        color_col=None,
        symbol_col=None,
        width=1000,
        height=800,
        title="3D Scatter Plot",
        categorical_threshold=10,
    ):
        """
        3D scatter plot that automatically handles continuous and categorical
        variables for color and symbol.

        Rules:
        - non-numeric → categorical
        - numeric with unique values <= categorical_threshold → categorical
        - otherwise → continuous
        """

        if len(xyz_cols) != 3:
            raise ValueError("xyz_cols must be a list of length 3")

        x_col, y_col, z_col = xyz_cols

        df_plot = df.copy()

        def is_categorical(col):
            if col is None:
                return False
            if not pd.api.types.is_numeric_dtype(df_plot[col]):
                return True
            return df_plot[col].nunique() <= categorical_threshold

        # determine variable types
        color_is_cat = is_categorical(color_col)
        symbol_is_cat = is_categorical(symbol_col)

        # cast categorical variables
        if color_col and color_is_cat:
            df_plot[color_col] = df_plot[color_col].astype(str)

        if symbol_col and symbol_is_cat:
            df_plot[symbol_col] = df_plot[symbol_col].astype(str)

        fig = px.scatter_3d(df_plot, x=x_col, y=y_col, z=z_col, color=color_col, symbol=symbol_col, title=title)

        # remove overlapping legend (keep color legend if both are categorical)
        if color_col and symbol_col and color_is_cat and symbol_is_cat:
            fig.for_each_trace(lambda t: t.update(showlegend=False) if t.legendgroup == symbol_col else None)

        # axis ranges + cube aspect
        fig.update_layout(
            scene=dict(
                xaxis=dict(range=[df[x_col].min(), df[x_col].max()], title=x_col),
                yaxis=dict(range=[df[y_col].min(), df[y_col].max()], title=y_col),
                zaxis=dict(range=[df[z_col].min(), df[z_col].max()], title=z_col),
                aspectmode="cube",
            ),
            width=width,
            height=height,
        )

        return fig

    def plot_decision_regions(
        self,
        X,
        y,
        classifier,
        feature_columns=None,
        test_idx=None,
        split_ratio=None,
        random_state=None,
        resolution_multiplier=100,
        x_label=None,
        y_label=None,
    ):  # <-- New parameter added
        """
        Plot a 2D decision boundary chart, automatically showing the correct class labels and feature column names.

        Parameters:
        - X: feature array (supports Pandas DataFrame or NumPy ndarray)
        - y: label array (supports NumPy array or Series)
        - classifier: the classifier object, must implement fit and predict
        - feature_columns: optional; if a DataFrame, you can specify column names (e.g. ["sepal length", "sepal width"])
        - test_idx: optional, test set indices
        - split_ratio: optional, random split ratio
        - random_state: random seed
        - resolution_multiplier: the resolution used for computation
        - x_label: x-axis label, generated automatically from the feature column by default
        - y_label: y-axis label, generated automatically from the feature column by default
        """

        # If X is a DataFrame, support specifying plot features through column names
        if hasattr(X, "loc"):  # is DataFrame
            if feature_columns is None:
                feature_columns = X.columns[:2]
            X_plot = X[feature_columns].values
            default_x_label = feature_columns[0]
            default_y_label = feature_columns[1]
        else:
            if feature_columns is None:
                feature_columns = [0, 1]
            X_plot = X[:, feature_columns]
            default_x_label = f"Feature {feature_columns[0]}"
            default_y_label = f"Feature {feature_columns[1]}"

        # If the user did not specify a label, use the default
        x_label = x_label if x_label is not None else default_x_label
        y_label = y_label if y_label is not None else default_y_label

        # Create color and marker styles
        markers = ("s", "x", "^", "v", "i")
        colors = ("dodgerblue", "limegreen", "darkviolet", "orangered", "gold")
        class_labels = np.unique(y)
        cmap = ListedColormap(colors[: len(class_labels)])

        # Divide dataset
        if test_idx is not None:
            X_train = np.delete(X_plot, test_idx, axis=0)
            y_train = np.delete(y, test_idx, axis=0)
            X_test = X_plot[test_idx]
        elif split_ratio is not None:
            np.random.seed(random_state)
            indices = np.arange(X_plot.shape[0])
            np.random.shuffle(indices)
            split_point = int((1 - split_ratio) * X_plot.shape[0])
            train_idx, test_idx = indices[:split_point], indices[split_point:]
            X_train, y_train = X_plot[train_idx], y[train_idx]
            X_test = X_plot[test_idx]
        else:
            X_train, y_train = X_plot, y
            X_test = np.array([]).reshape(0, 2)

        # Train classifier
        classifier.fit(X_train, y_train)

        # Automatically calculate resolution and generate grid
        x1_min, x1_max = X_plot[:, 0].min() - 1, X_plot[:, 0].max() + 1
        x2_min, x2_max = X_plot[:, 1].min() - 1, X_plot[:, 1].max() + 1

        resolution_x = (x1_max - x1_min) / resolution_multiplier
        resolution_y = (x2_max - x2_min) / resolution_multiplier

        xx1, xx2 = np.meshgrid(np.arange(x1_min, x1_max, resolution_x), np.arange(x2_min, x2_max, resolution_y))

        # Classify the grid for prediction
        Z = classifier.predict(np.c_[xx1.ravel(), xx2.ravel()]).reshape(xx1.shape)

        # Plot decision boundary
        plt.contourf(xx1, xx2, Z, alpha=0.3, cmap=cmap)
        plt.xlim(xx1.min(), xx1.max())
        plt.ylim(xx2.min(), xx2.max())

        # Plot training data points and correctly label the classes
        for idx, cl in enumerate(class_labels):
            plt.scatter(
                x=X_plot[y == cl, 0],
                y=X_plot[y == cl, 1],
                c=[cmap(idx)],
                marker=markers[idx % len(markers)],
                edgecolor="black",
                alpha=0.95,
                label=str(cl),
            )

        # Plot test set sample points (hollow)
        if X_test.shape[0] > 0:
            plt.scatter(
                X_test[:, 0],
                X_test[:, 1],
                facecolors="none",
                edgecolor="red",
                linewidth=1.5,
                marker="o",
                s=80,
                label="Test set",
            )

        # Set coordinate axis labels
        plt.xlabel(x_label, fontproperties=self.font_prop)
        plt.ylabel(y_label, fontproperties=self.font_prop)

        # Display legend (including category names)
        plt.legend(prop=self.font_prop)
        plt.tight_layout()
        plt.show()

    #     return

    def draw_count_bar_chart(
        self,
        df: pd.DataFrame,
        group_label: str,
        order: list | None = None,
        normalize: bool = False,
        title: str | None = None,
        palette: str = "Set2",
    ):
        """
        Plot a count bar chart for a categorical variable (used to inspect category distribution / class imbalance).

        Parameters:
        - df: pandas.DataFrame
        - group_label: the categorical variable column name (used as the x axis)
        - order: the display order of categories (optional)
        - normalize: whether to display proportions (True = percentage, False = count)
        - title: chart title (optional)
        - palette: seaborn color palette
        """

        # ---------- Parameter legality check ----------
        if group_label not in df.columns:
            raise ValueError(f"Column '{group_label}' not found in DataFrame.")

        if df[group_label].isna().all():
            raise ValueError(f"Column '{group_label}' contains only NaN values.")

        # ---------- Data Preparation ----------
        plot_df = df[[group_label]].dropna()

        if normalize:
            counts = plot_df[group_label].value_counts(normalize=True).reset_index()
            counts.columns = [group_label, "proportion"]
            y = "proportion"
        else:
            counts = plot_df[group_label].value_counts().reset_index()
            counts.columns = [group_label, "count"]
            y = "count"

        # ---------- Plotting ----------
        plt.figure(figsize=(6, 4))
        sns.barplot(data=counts, x=group_label, y=y, order=order, palette=palette)

        ylabel = "Proportion" if normalize else "Count"
        plt.ylabel(ylabel)
        plt.xlabel(group_label)

        if title is None:
            title = f"Distribution of {group_label}"
        plt.title(title)

        plt.tight_layout()
        plt.show()

    def draw_kde_plot(
        self,
        df,
        features_to_plot=None,
        number_of_top_features=0,
        hue="Group",
        palette_selection="coolwarm",
        group_labels=None,
    ):
        """
        Plot a kernel density estimate (KDE) chart, used to compare distributions across categories.
        Parameters:
        - hue: the column name used for grouping; colors are distinguished by this column when plotting
        - palette_selection: a seaborn palette name or list
        - group_labels: an optional dictionary used to map numeric labels to more readable names
        """

        # If a mapping dictionary is passed in, map the hue column to more readable labels
        if features_to_plot is None:
            features_to_plot = []
        if group_labels is None:
            group_labels = {}
        if len(group_labels) > 0:
            df[hue] = df[hue].map(group_labels)

        # If top N features are specified, take them from the instance DataFrame when
        # one was supplied, otherwise from the DataFrame passed to this method.
        if number_of_top_features > 0:
            source_df = self.df if self.df is not None else df
            features_to_plot = source_df.select_dtypes(include=["number"]).columns[:number_of_top_features]

        # If there are no features, exit
        if len(features_to_plot) == 0:
            return

        # Set image size and loop drawing KDE for each feature
        plt.figure(figsize=(16, 12))
        for i, feature in enumerate(features_to_plot):
            plt.subplot(3, 2, i + 1)
            # palette_selection supports common seaborn palette names
            sns.kdeplot(
                data=df,
                x=feature,
                hue=hue,
                fill=True,
                common_norm=True,  # Ensure each category curve area normalization
                palette=palette_selection,
            )
            plt.title(f"{feature} Distribution by {hue}")
        plt.tight_layout()
        plt.show()

    def draw_scatter_plot(
        self,
        df,
        features_to_plot=None,
        number_of_top_features=0,
        hue=None,
        palette_selection="coolwarm",
        figsize=(14, 14),
        point_alpha=0.6,
        point_size=30,
    ):
        """
        Plot a pairwise scatter chart, using subplots rather than pairplot,
        with KDE on the diagonal and scatter elsewhere; the colors are consistent with KDE / histogram.

        Parameters:
        - df: pandas.DataFrame
        - features_to_plot: list of numeric features
        - number_of_top_features: if >0, automatically select the top N numeric columns
        - hue: grouping variable (optional)
        - palette_selection: seaborn palette (coolwarm / rocket / viridis recommended)
        """

        # ---------- Feature Selection ----------
        if features_to_plot is None:
            features_to_plot = []
        if number_of_top_features > 0:
            features_to_plot = df.select_dtypes(include=["number"]).columns[:number_of_top_features]

        if len(features_to_plot) < 2:
            return

        n_features = len(features_to_plot)

        # ---------- subplot layout ----------
        fig, axes = plt.subplots(n_features, n_features, figsize=figsize, sharex="col", sharey="row")

        for i, y_feature in enumerate(features_to_plot):
            for j, x_feature in enumerate(features_to_plot):
                ax = axes[i, j]

                # ---------- Diagonal: KDE ----------
                if i == j:
                    sns.kdeplot(
                        data=df,
                        x=x_feature,
                        hue=hue,
                        ax=ax,
                        fill=True,
                        common_norm=False,
                        palette=palette_selection,
                        alpha=0.7,
                        legend=False,
                    )

                # ---------- Lower triangle: scatter ----------
                elif i > j:
                    sns.scatterplot(
                        data=df,
                        x=x_feature,
                        y=y_feature,
                        hue=hue,
                        ax=ax,
                        palette=palette_selection,
                        alpha=point_alpha,
                        s=point_size,
                        legend=False,
                    )

                # ---------- Upper triangle: leave blank (avoid information redundancy) ----------
                else:
                    ax.axis("off")

                # ---------- Axis label control ----------
                if i == n_features - 1:
                    ax.set_xlabel(x_feature)
                else:
                    ax.set_xlabel("")

                if j == 0:
                    ax.set_ylabel(y_feature)
                else:
                    ax.set_ylabel("")

        # ---------- Unified title ----------
        plt.suptitle("Pairwise Scatter Plot with KDE Diagonal", fontsize=18)
        plt.tight_layout()
        plt.show()

    def draw_heatmap_with_matrix(
        self,
        matrix,
        title="",
        annot=True,
        fmt="d",
        xticklabels="",
        yticklabels="",
        x_label="",
        y_label="",
        font_size=12,
        cmap_color="Blues",
        ticklabels=None,
    ):
        """
        Plot a heatmap from a given matrix (e.g. a confusion matrix), and show the annotation values on the chart.
        Parameters:
        - matrix: the matrix to display (numpy array or pandas DataFrame)
        - ticklabels: the list of category labels for the x/y axes
        """

        if ticklabels is None:
            ticklabels = []
        ax = sns.heatmap(
            matrix,
            annot=True,
            fmt="d",
            cmap=cmap_color,
            xticklabels=ticklabels,
            yticklabels=ticklabels,
            annot_kws={"size": font_size},
        )  # Set comment size

        plt.title(title, fontsize=font_size)
        plt.xlabel(x_label, fontsize=font_size)
        plt.ylabel(y_label, fontsize=font_size)
        plt.xticks(fontsize=font_size)
        plt.yticks(fontsize=font_size)
        # Adjust colorbar font size
        cbar = ax.collections[0].colorbar
        cbar.ax.tick_params(labelsize=font_size)
        plt.show()

    def plot_confusion_matrix(
        self,
        cm,
        ticklabels,
        xticklabels="",
        yticklabels="",
        show_percentage=False,
        font_size=14,
        cmap_color="Blues",
        task_name="",
        title="",
    ):
        """
        Wrapper function for plotting a confusion matrix, with optional percentage display.
        Parameters:
        - cm: confusion matrix (numpy array)
        - ticklabels: list of class labels for x/y axis display
        - show_percentage: if True, normalize by row and display as percentage
        """
        sns.set(font_scale=1.4)  # Scale fonts in the plot

        if show_percentage:
            cm_percentage = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis] * 100
            _ = cm_percentage

        if len(title) == 0:
            if len(task_name) > 0:
                title = f"{task_name} Confusion Matrix"
            else:
                title = "Confusion Matrix"
        self.draw_heatmap_with_matrix(
            cm,
            title=title,
            ticklabels=ticklabels,
            annot=True,
            fmt="d",
            xticklabels=xticklabels,
            yticklabels=yticklabels,
            font_size=font_size,
            cmap_color=cmap_color,
        )

    def draw_heatmap(self, df, features_to_plot=None, number_of_top_features=0):
        """
        Plot a heatmap of correlation coefficients between features (correlation matrix).
        """

        if features_to_plot is None:
            features_to_plot = []
        if number_of_top_features > 0:
            features_to_plot = df.select_dtypes(include=["number"]).columns[0:number_of_top_features]

        if len(features_to_plot) == 0:
            return
        plt.figure(figsize=(12, 10))
        correlation_matrix = df[features_to_plot].corr()  # Calculate correlation matrix
        sns.heatmap(correlation_matrix, annot=True, cmap="coolwarm", fmt=".2f", square=True)
        plt.title("Correlation Matrix of Features")
        plt.show()

    def draw_violin(
        self,
        df,
        features_to_plot,
        to_remove_outlier=False,
        outlier_multiplier=3,
        do_within_group_t_test=True,
        do_between_group_t_test=False,
        group_column="Group",
        dict_group: dict = None,
        verbose=False,
        data_preprocessor=None,
    ):
        """
        Plot violin plots and optionally perform within-group / between-group t-tests and one-way ANOVA (F-test), while also removing outliers.
        Parameters:
        - features_to_plot: the list of features to plot as violin plots
        - to_remove_outlier: whether to remove outliers (must be used together with the data_preprocessor method)
           data_preprocessor = psychai.data_preparation.preprocessing.DataPreprocessor()  # depends on an external preprocessing module
        - outlier_multiplier: the multiplier threshold for determining outliers
        - group_column: the grouping label column name
        - dict_group: an optional group mapping dictionary (maps numeric labels to friendlier names)
        - verbose: whether to print the test statistics
        """

        if dict_group is None:
            dict_group = {}
        font_size = 12  # Font size of coordinate axes and annotations
        fig, axes = plt.subplots(len(features_to_plot), 1, figsize=(6, 6 * len(features_to_plot)))
        if len(features_to_plot) == 1:
            axes = [axes]
        f_test_results = []  # Store F-test result string for each variable

        for i, var in enumerate(features_to_plot):
            plot_data_list = []
            # Remove rows with missing values from the current variable
            df_step1_cleaned = df.dropna(subset=[var])
            if to_remove_outlier:
                if data_preprocessor is None:
                    raise ValueError("data_preprocessor must be provided when to_remove_outlier is True.")

                df_group_wt_outlier = data_preprocessor.remove_outliers(df_step1_cleaned, var, outlier_multiplier)
                plot_data_list.append(df_group_wt_outlier)
            else:
                plot_data_list.append(df_step1_cleaned)
            plot_data = pd.concat(
                plot_data_list, ignore_index=True
            )  # Merge data from each group for plotting/validation

            # If a grouping mapping dictionary is provided, first map the group names and specify the plot order
            if dict_group != {}:
                group_names = dict_group
                plot_data[group_column] = plot_data[group_column].map(group_names)
                group_order = list(group_names.values())
                sns.violinplot(ax=axes[i], data=plot_data, x=group_column, y=var, palette="Set2", order=group_order)
                sns.stripplot(
                    ax=axes[i],
                    data=plot_data,
                    x=group_column,
                    y=var,
                    color="white",
                    alpha=0.6,
                    jitter=False,
                    order=group_order,
                )
            else:
                group_names = {item: idx for idx, item in enumerate(df[group_column].unique())}
                sns.violinplot(ax=axes[i], data=plot_data, x=group_column, y=var, palette="Set2")
                sns.stripplot(ax=axes[i], data=plot_data, x=group_column, y=var, color="white", alpha=0.6, jitter=False)

            # Within-group single-sample t-test (for each group, test whether the mean differs from 0)
            if do_within_group_t_test:
                for group_num, group_name in group_names.items():
                    data = plot_data[plot_data[group_column] == group_name][var]
                    t_stat, p_value = ttest_1samp(data, 0)
                    if verbose:
                        print(f"Within-group t-test for {group_name} on {var}: t={t_stat:.3f}, p={p_value:.3f}")
                    p_value_text = f"p={p_value:.3f}" if p_value >= 0.001 else "p < 0.001"
                    y_min = data.min()
                    x_pos = list(group_names.values()).index(group_name)
                    y_pos = y_min * 1.1
                    if np.isfinite(x_pos) and np.isfinite(y_pos):
                        axes[i].text(
                            x_pos,
                            y_pos,
                            p_value_text,
                            horizontalalignment="center",
                            verticalalignment="top",
                            fontsize=font_size,
                            color="black",
                        )

            # Independent samples t-test between groups (Welch's t-test) and annotate on the plot with lines and p-values
            if do_between_group_t_test:
                group_combinations = list(combinations(group_names.values(), 2))
                y_max = plot_data[var].max()
                y_min = plot_data[var].min()
                for j, (group1, group2) in enumerate(group_combinations):
                    data1 = plot_data[plot_data[group_column] == group1][var]
                    data2 = plot_data[plot_data[group_column] == group2][var]
                    t_stat, p_value = ttest_ind(data1, data2, equal_var=False)
                    if verbose:
                        print(
                            f"Between-group t-test for {group1} vs {group2} on {var}: t={t_stat:.3f}, p={p_value:.3f}"
                        )
                    p_value_text = f"p={p_value:.3f}" if p_value >= 0.001 else "p < 0.001"
                    x1, x2 = list(group_names.values()).index(group1), list(group_names.values()).index(group2)
                    y = y_max + 0.15 * (j + 1) * (y_max - y_min)
                    axes[i].plot([x1, x2], [y, y], color="black", lw=1.5)
                    x_mid = (x1 + x2) * 0.5
                    if np.isfinite(x_mid) and np.isfinite(y):
                        axes[i].text(
                            x_mid,
                            y,
                            p_value_text,
                            horizontalalignment="center",
                            verticalalignment="bottom",
                            fontsize=font_size,
                            color="black",
                        )

            # Calculate and save F-test results for console output
            data_groups = [plot_data[plot_data[group_column] == group][var] for group in group_names.values()]
            f_stat, f_p_value = f_oneway(*data_groups)
            f_p_value_text = f"p={f_p_value:.3f}" if f_p_value >= 0.001 else "p < 0.001"
            f_test_text = (
                f"F({len(group_names) - 1}, {len(plot_data) - len(group_names)}) = {f_stat:.3f}, {f_p_value_text}"
            )
            f_test_results.append(f"{var}: {f_test_text}")

            axes[i].set_xlabel("Group", fontsize=font_size)
            axes[i].set_ylabel(var, fontsize=font_size)
            axes[i].tick_params(axis="both", which="major", labelsize=font_size)

        plt.tight_layout()
        plt.show()
        # Print F-test results after the figure
        for result in f_test_results:
            print(result)

    def draw_histogram(
        self,
        df,
        features_to_plot=None,
        bins=15,
        number_of_top_features=0,
        density_mode="none",  # "none" | "overlay" | "separate"
        figsize=(8, 4),
    ):
        """
        Plot histograms of numeric features.
        When there are multiple features, use subplots to show them in the same figure,
        and optionally overlay a density curve in the same subplot.

        Parameters:
        - df: pandas.DataFrame
        - features_to_plot: list of numeric features
        - bins: the number of histogram bins
        - number_of_top_features: if >0, automatically select the top N numeric columns
        - density_mode:
            - "none"     : plot histogram only (count)
            - "overlay"  : overlay density in the same subplot
            - "separate" : show density as a dashed line (still in the same subplot)
        """

        # ---------- Feature Selection ----------
        if features_to_plot is None:
            features_to_plot = []
        if number_of_top_features > 0:
            features_to_plot = df.select_dtypes(include=["number"]).columns[:number_of_top_features]

        if len(features_to_plot) == 0:
            return

        # ---------- subplot layout (mimics draw_kde_plot) ----------
        n_features = len(features_to_plot)
        n_cols = 2
        n_rows = int(np.ceil(n_features / n_cols))

        plt.figure(figsize=figsize)

        for i, feature in enumerate(features_to_plot):
            if feature not in df.columns:
                continue

            plt.subplot(n_rows, n_cols, i + 1)

            # Whether density is needed → determine the statistical scale of histogram
            stat = "density" if density_mode in ["overlay", "separate"] else "count"

            # Histogram
            sns.histplot(data=df, x=feature, bins=bins, stat=stat, palette="coolwarm", alpha=0.6, edgecolor=None)

            # density processing
            if density_mode == "overlay":
                sns.kdeplot(data=df, x=feature, palette="coolwarm", lw=2)

            elif density_mode == "separate":
                sns.kdeplot(data=df, x=feature, palette="coolwarm", lw=2, linestyle="--")

            plt.title(f"{feature} Distribution")
            plt.xlabel(feature)
            plt.ylabel("Density" if stat == "density" else "Count")

        plt.tight_layout()
        plt.show()

    def draw_box_plot(
        self,
        df,
        features_to_plot=None,
        number_of_top_features=0,
        palette_selection="muted",
        figsize=(12, 6),
        showfliers=True,
        orient="v",
    ):
        """
        Plot box plots of multiple numeric features (all features in the same figure).

        Parameters:
        - df: pandas.DataFrame
        - features_to_plot: list of numeric features
        - number_of_top_features: if >0, automatically select the top N numeric columns
        - palette_selection: low-saturation colors (muted / colorblind recommended)
        - showfliers: whether to show outliers
        - orient: "v" vertical box plot, "h" horizontal box plot
        """

        # ---------- Feature Selection ----------
        if features_to_plot is None:
            features_to_plot = []
        if number_of_top_features > 0:
            features_to_plot = df.select_dtypes(include=["number"]).columns[:number_of_top_features]

        if len(features_to_plot) == 0:
            return

        # ---------- Data Reshaping (wide → long) ----------
        plot_data = df[features_to_plot].melt(var_name="Feature", value_name="Value")

        plt.figure(figsize=figsize)

        sns.boxplot(
            data=plot_data,
            x="Feature" if orient == "v" else "Value",
            y="Value" if orient == "v" else "Feature",
            palette=palette_selection,
            showfliers=showfliers,
            width=0.6,
            linewidth=1.2,
        )

        plt.title("Box Plot of Numerical Features")
        plt.xlabel("")
        plt.ylabel("")

        if orient == "v":
            plt.xticks(rotation=45, ha="right")

        plt.tight_layout()
        plt.show()

    def draw_3d_scatter_plot(
        self,
        df,
        xyz_cols,
        color_col=None,
        symbol_col=None,
        width=1000,
        height=800,
        title="3D Scatter Plot",
        categorical_threshold=10,
    ):
        """
        3D scatter plot that automatically handles continuous and categorical
        variables for color and symbol.

        Rules:
        - non-numeric → categorical
        - numeric with unique values <= categorical_threshold → categorical
        - otherwise → continuous
        """

        if len(xyz_cols) != 3:
            raise ValueError("xyz_cols must be a list of length 3")

        x_col, y_col, z_col = xyz_cols

        df_plot = df.copy()

        def is_categorical(col):
            if col is None:
                return False
            if not pd.api.types.is_numeric_dtype(df_plot[col]):
                return True
            return df_plot[col].nunique() <= categorical_threshold

        # determine variable types
        color_is_cat = is_categorical(color_col)
        symbol_is_cat = is_categorical(symbol_col)

        # cast categorical variables
        if color_col and color_is_cat:
            df_plot[color_col] = df_plot[color_col].astype(str)

        if symbol_col and symbol_is_cat:
            df_plot[symbol_col] = df_plot[symbol_col].astype(str)

        fig = px.scatter_3d(df_plot, x=x_col, y=y_col, z=z_col, color=color_col, symbol=symbol_col, title=title)

        # remove overlapping legend (keep color legend if both are categorical)
        if color_col and symbol_col and color_is_cat and symbol_is_cat:
            fig.for_each_trace(lambda t: t.update(showlegend=False) if t.legendgroup == symbol_col else None)

        # axis ranges + cube aspect
        fig.update_layout(
            scene=dict(
                xaxis=dict(range=[df[x_col].min(), df[x_col].max()], title=x_col),
                yaxis=dict(range=[df[y_col].min(), df[y_col].max()], title=y_col),
                zaxis=dict(range=[df[z_col].min(), df[z_col].max()], title=z_col),
                aspectmode="cube",
            ),
            width=width,
            height=height,
        )

        return fig


#             return


#             return

#         df[features_to_plot].hist(figsize=(6, 4), bins=5, edgecolor='black')


#             return


#             return


#             return


#             return


#                     axes[i].plot([x1, x2], [y, y], color='black', lw=1.5)


#             axes[i].set_xlabel('Group', fontsize=font_size)
#             axes[i].set_ylabel(var, fontsize=font_size)

#             axes[i].tick_params(axis='both', which='major', labelsize=font_size)
