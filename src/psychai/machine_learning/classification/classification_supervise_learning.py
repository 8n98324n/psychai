# Copyright (c) 2026 Ivan Liu.
# Licensed under the GNU Affero General Public License v3.0 (AGPL-3.0).
"""Supervised classification wrapper around scikit-learn estimators.

Builds an estimator selected by name, optionally tunes it with cross-validated
grid search, and provides train / evaluation and feature-importance helpers.
Supports Random Forest, Decision Tree, Logistic Regression, XGBoost, SVM, and MLP.
"""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, roc_auc_score, roc_curve
from sklearn.preprocessing import LabelBinarizer
try:
    import xgboost as xgb
except ImportError:
    xgb = None
import psychai.visualization.chart_helper


class Classification:
    """Train and evaluate a named scikit-learn classifier."""

    random_forest = "Random Forest"

    def __init__(
        self,
        X_train,
        y_train,
        X_test,
        y_test,
        column_name=None,
        model_name="Model",
        model_label="Model",
        random_state=1,
        model_parameters=None,
    ):
        """Store train/test data and the estimator configuration."""
        if column_name is None:
            column_name = []
        if model_parameters is None:
            model_parameters = {}
        self.X_train = X_train
        self.y_train = y_train
        self.X_test = X_test
        self.y_test = y_test
        self.model_name = model_name
        self.model_label = model_label
        self.untrained_model = None
        self.trained_model = None
        self.column_name = column_name
        self.chart_helper = psychai.visualization.chart_helper.ChartHelper()
        self.random_state = random_state
        self.model_parameters = model_parameters

    def get_trained_model(self):
        """Return the fitted estimator, or None if not yet trained."""
        if self.trained_model is not None:
            return self.trained_model
        return None

    def get_model_by_name(self):
        """Instantiate `self.untrained_model` according to `self.model_name`."""
        if self.model_name == "Random Forest":
            self.untrained_model = RandomForestClassifier(random_state=self.random_state)

        elif self.model_name == "Decision Tree":
            max_depth = self.model_parameters.get("max_depth", 5)
            self.untrained_model = DecisionTreeClassifier(
                criterion="gini", max_depth=max_depth, random_state=self.random_state
            )

        elif self.model_name == "Logistic Regression":
            self.untrained_model = LogisticRegression(random_state=self.random_state, max_iter=1000)

        elif self.model_name == "XGBoost":
            self.untrained_model = xgb.XGBClassifier(
                use_label_encoder=False, eval_metric="mlogloss", random_state=self.random_state
            )

        elif self.model_name == "SVM":
            self.untrained_model = SVC(kernel="linear", C=1.0, probability=True, random_state=self.random_state)

        elif self.model_name == "MLP":
            hidden_layer_sizes = self.model_parameters.get("hidden_layer_sizes", (100,))
            max_iter = self.model_parameters.get("max_iter", 500)
            alpha = self.model_parameters.get("alpha", 0.001)
            self.untrained_model = MLPClassifier(
                hidden_layer_sizes=hidden_layer_sizes,
                activation="relu",
                solver="adam",
                random_state=self.random_state,
                alpha=alpha,
                max_iter=max_iter,
            )

    def train_model(self):
        """Build the estimator and fit it on the training set."""
        self.get_model_by_name()

        if self.untrained_model is not None:
            self.untrained_model.fit(X=self.X_train, y=self.y_train)
            self.trained_model = self.untrained_model
            self.untrained_model = None

    def grid_search(self, grid_search_parameters=None, cv=10):
        """Build the estimator and tune it with grid search. Returns the search object."""
        self.get_model_by_name()

        if self.untrained_model is not None:
            return self.grid_search_by_model(self.untrained_model, grid_search_parameters, cv)
        return None

    def grid_search_by_model(self, model, grid_search_parameters, cv=10):
        """Run GridSearchCV for `model` and keep the best estimator as trained.

        Returns the fitted GridSearchCV object.
        """
        grid_search = GridSearchCV(estimator=model, param_grid=grid_search_parameters, cv=cv, n_jobs=-1, verbose=1)
        grid_search.fit(self.X_train, self.y_train)

        self.trained_model = grid_search.best_estimator_
        self.untrained_model = None

        print("Best Hyperparameters:", grid_search.best_params_)
        print("Best CV Score:", grid_search.best_score_)

        return grid_search

    def evaluate_model(self, labels_order=None, font_size=14, cmap_color="Blues"):
        """Print classification report, accuracy, per-class F1, and confusion matrix.

        For binary problems, also computes ROC-AUC and plots the ROC curve.
        Returns (accuracy, {label: f1_score}).
        """
        if labels_order is None:
            labels_order = []
        if not self.trained_model:
            return

        y_pred = self.trained_model.predict(self.X_test)

        print(f"\nClassification Report for {self.model_label}:\n")
        report = classification_report(self.y_test, y_pred, output_dict=True)
        print(classification_report(self.y_test, y_pred))

        accuracy = accuracy_score(self.y_test, y_pred)
        print(f"{self.model_label} Accuracy: {accuracy:.4f}")

        # Per-class F1 (skip the aggregate rows).
        f1_scores_dict = {}
        for label in report.keys():
            if label not in ["accuracy", "macro avg", "weighted avg"]:
                f1_scores_dict[label] = report[label]["f1-score"]
                print(f"F1 Score for {label}: {report[label]['f1-score']:.4f}")

        print(f"\nConfusion Matrix for {self.model_label}:\n")
        if len(labels_order) > 0:
            cm = confusion_matrix(self.y_test, y_pred, labels=labels_order)
            self.chart_helper.draw_heatmap_with_matrix(
                cm,
                title=f"Confusion Matrix for {self.model_label}",
                x_label="Predicted Label",
                y_label="True Label",
                ticklabels=labels_order,
                title_font_size=font_size,
                annotation_font_size=font_size,
                label_font_size=font_size,
                ticker_font_size=font_size,
                cmap_color=cmap_color,
            )
        else:
            cm = confusion_matrix(self.y_test, y_pred)
            self.chart_helper.draw_heatmap_with_matrix(
                cm,
                title=f"Confusion Matrix for {self.model_label}",
                x_label="Predicted Label",
                y_label="True Label",
                ticklabels=np.unique(self.y_test),
                title_font_size=font_size,
                annotation_font_size=font_size,
                label_font_size=font_size,
                ticker_font_size=font_size,
                cmap_color=cmap_color,
            )

        # ROC-AUC is only defined for binary classification.
        if len(np.unique(self.y_test)) == 2:
            lb = LabelBinarizer()
            y_test_binary = lb.fit_transform(self.y_test).ravel()
            y_prob = self.trained_model.predict_proba(self.X_test)[:, 1]
            auc = roc_auc_score(y_test_binary, y_prob)
            print(f"ROC-AUC for {self.model_label}: {auc:.4f}")

            fpr, tpr, thresholds = roc_curve(y_test_binary, y_prob)
            plt.figure(figsize=(8, 6))
            plt.plot(fpr, tpr, color="darkorange", lw=2, label=f"ROC curve (AUC = {auc:.2f})")
            plt.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--")
            plt.xlim([0.0, 1.0])
            plt.ylim([0.0, 1.05])
            plt.xlabel("False Positive Rate")
            plt.ylabel("True Positive Rate")
            plt.title(f"ROC Curve for {self.model_label}")
            plt.legend(loc="lower right")
            plt.show()

        return accuracy, f1_scores_dict

    def feature_importance(self, top_number=10):
        """Plot the estimator's feature importances (top `top_number`, or all if <= 0).

        Requires a fitted tree-based model exposing `feature_importances_`.
        Returns the ordered feature labels.
        """
        if not self.trained_model:
            return

        feature_importances = self.trained_model.feature_importances_
        sorted_idx = np.argsort(feature_importances)

        if top_number > 0:
            top_number = min(top_number, len(sorted_idx))
            sorted_idx = sorted_idx[-top_number:]

        # SimHei supports CJK feature names in the plot.
        plt.rcParams["font.sans-serif"] = ["SimHei"]
        plt.rcParams["axes.unicode_minus"] = False
        label_font_size = 16
        title_font_size = 16
        tick_font_size = 16

        plt.figure(figsize=(8, 6))

        if len(self.column_name) > 0:
            sorted_idx = sorted_idx.astype(int) if not isinstance(sorted_idx, list) else sorted_idx
            feature_labels = [self.column_name[i] for i in sorted_idx]
        else:
            feature_labels = [f"column_name_{i+1}" for i in sorted_idx]

        plt.barh(feature_labels, feature_importances[sorted_idx])
        plt.xlabel("Feature Importance", fontsize=label_font_size)
        plt.ylabel("Features", fontsize=label_font_size)
        plt.title("Top Feature Importances" if top_number > 0 else "Feature Importance", fontsize=title_font_size)
        plt.xticks(fontsize=tick_font_size)
        plt.yticks(fontsize=tick_font_size)
        plt.show()

        return feature_labels
