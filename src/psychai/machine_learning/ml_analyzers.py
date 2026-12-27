# Copyright (c) 2026 Ivan Liu.
# Licensed under the GNU Affero General Public License v3.0 (AGPL-3.0).
"""Reusable Strict-OOP Machine Learning Analyzers for psychai.

Organized into 3 ML paradigms:
  1. Supervised Learning (9 models, target-type gated Classification vs Regression,
     custom hyperparameters, optional GridSearchCV, and model-specific Part 1 visuals
     including Train-vs-Val overfitting curves, SVM decision boundaries, Decision Tree diagrams)
  2. Unsupervised Learning (K-Means, Hierarchical Clustering, DBSCAN, PCA)
  3. Reinforcement Learning (Tabular Q-Learning, Multi-Armed Bandit epsilon-Greedy vs UCB1)
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import quote

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
    silhouette_score,
)
from sklearn.model_selection import GridSearchCV, GroupKFold, KFold, StratifiedKFold, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor, NearestNeighbors
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, plot_tree

from psychai.statistics.stats_analyzers import StatsVariableResolver


def infer_target_task_type(series: pd.Series) -> Dict[str, Any]:
    """Infer whether a target column is strictly Classification, strictly Regression, or switchable ordinal."""
    s = series.dropna()
    nunique = int(s.nunique())
    if nunique < 2:
        return {
            "taskType": "invalid",
            "locked": True,
            "nunique": nunique,
            "reason": "目標變項唯一值少於 2 個，無法建模",
        }
    if not pd.api.types.is_numeric_dtype(s):
        return {
            "taskType": "classification",
            "locked": True,
            "nunique": nunique,
            "reason": f"類別／文字變項（{nunique} 類）→ 僅適用分類模型",
        }
    arr = s.astype(float).values
    is_int_like = bool(np.all(np.isclose(arr, np.round(arr), atol=1e-6)))
    if nunique == 2:
        return {
            "taskType": "classification",
            "locked": True,
            "nunique": 2,
            "reason": "二元目標變項（2 類）→ 僅適用分類模型",
        }
    if is_int_like and 3 <= nunique <= 8:
        return {
            "taskType": "classification",
            "locked": False,
            "nunique": nunique,
            "reason": f"離散整數變項（{nunique} 等級）→ 預設分類，亦可切換為連續迴歸",
        }
    return {
        "taskType": "regression",
        "locked": True,
        "nunique": nunique,
        "reason": f"連續數值變項（{nunique} 個相異值）→ 僅適用迴歸模型",
    }


class BaseMlAnalyzer(ABC):
    """Abstract base class for all ML analyzers in psychai (Supervised, Unsupervised, RL)."""

    METHOD_KEY: str = "generic_ml"
    METHOD_TITLE: str = "機器學習模型"
    PARADIGM: str = "supervised"  # supervised | unsupervised | rl
    SUPPORTED_TASKS: Tuple[str, ...] = ("classification", "regression")

    def __init__(self, project_id: str, data_roots: List[Path], output_dir: Path) -> None:
        self.project_id = project_id
        self.data_roots = [Path(p) for p in data_roots if p and Path(p).exists()]
        self.output_dir = Path(output_dir)
        self.fig_dir = self.output_dir / "figures" / "ml"
        self.data_dir = self.output_dir / "data" / "ml"
        self.fig_dir.mkdir(parents=True, exist_ok=True)
        self.data_dir.mkdir(parents=True, exist_ok=True)

    def _img_url(self, p: Path) -> str:
        return f"/api/fs/image?path={quote(str(p.resolve()), safe='')}"

    @staticmethod
    def _save_fig(fig: plt.Figure, path: Path) -> None:
        fig.savefig(str(path), dpi=240, bbox_inches="tight", facecolor="white")
        plt.close(fig)

    @staticmethod
    def _parse_hidden(val: Any) -> Tuple[int, ...]:
        if isinstance(val, (list, tuple)):
            out = tuple(max(4, int(x)) for x in val if str(x).strip())
            return out or (64, 32)
        s = str(val or "64,32").strip().replace("(", "").replace(")", "")
        parts = [p.strip() for p in s.split(",") if p.strip().isdigit()]
        return tuple(max(4, int(p)) for p in parts) if parts else (64, 32)

    def _resolve_table_and_features(self, ml_spec: Optional[Dict[str, Any]]) -> Tuple[pd.DataFrame, str, List[str]]:
        spec = dict(ml_spec or {})
        tp = str(spec.get("tablePath") or "").strip()
        if not tp or not Path(tp).exists():
            rec = StatsVariableResolver(self.project_id, self.data_roots, self.output_dir).recommend({})
            tp = str((rec.get("recommendedSpec") or {}).get("tablePath") or "")
        if not tp or not Path(tp).exists():
            raise RuntimeError("找不到可用的資料表，請先完成階段 3 資料連結或階段 4.1 單模態特徵提取。")
        df = pd.read_csv(tp)
        src_name = Path(tp).name
        skip = {
            "pid",
            "participant_id",
            "subject_id",
            "id",
            "export_row",
            "n_items_answered",
            "unnamed: 0",
            "fold",
            "split",
        }
        raw_feats = spec.get("featureCols") or []
        if isinstance(raw_feats, str):
            raw_feats = [x.strip() for x in raw_feats.split(",") if x.strip()]
        target_col = str(spec.get("targetCol") or "").strip()
        feat_cols = [
            c for c in raw_feats if c in df.columns and c != target_col and pd.api.types.is_numeric_dtype(df[c])
        ]
        if not feat_cols:
            feat_cols = [
                str(c)
                for c in df.columns
                if str(c) != target_col
                and str(c).strip().lower() not in skip
                and not str(c).lower().startswith("unnamed")
                and pd.api.types.is_numeric_dtype(df[c])
                and df[c].dropna().nunique() >= 2
            ][:15]
        if not feat_cols:
            raise RuntimeError("找不到有效的數值輸入特徵 (X)，請在上方勾選至少 1 個數值特徵。")
        return df, src_name, feat_cols

    @abstractmethod
    def run(
        self,
        run_mode: str = "full",
        ml_spec: Optional[Dict[str, Any]] = None,
        ml_options: Optional[Dict[str, Any]] = None,
        params: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Run ML analysis and return uniform 3-part visual card payload."""


class BaseSupervisedMlAnalyzer(BaseMlAnalyzer):
    """Base class for all 9 supervised ML analyzers with GridSearchCV and model-specific Part 1 diagnostics."""

    PARADIGM = "supervised"
    PART1_DIAG_IS_GRID_SWEEP: bool = False

    @abstractmethod
    def _build_estimator(self, task_type: str, params: Dict[str, Any], random_state: int = 42):
        """Return an unfitted scikit-learn estimator."""

    def _param_grid(self, task_type: str) -> Dict[str, List[Any]]:
        """Default GridSearchCV parameter grid (prefixed with est__)."""
        return {}

    @staticmethod
    def _parse_bool_param(val: Any, default: bool = True) -> bool:
        if val is None:
            return default
        if isinstance(val, bool):
            return val
        s = str(val).strip().lower()
        if s in ("false", "0", "no", "off", ""):
            return False
        return True

    def _compute_shap_and_importance(
        self,
        full_pipe: Pipeline,
        X_np: np.ndarray,
        y_arr: np.ndarray,
        feat_cols: List[str],
        task_type: str,
        enable_fi: bool = True,
        enable_shap: bool = True,
    ) -> Dict[str, Any]:
        """Compute Native/Permutation Feature Importance + real SHAP values for any supervised ML model."""
        scoring = "accuracy" if task_type == "classification" else "r2"
        est = full_pipe.named_steps["est"]
        X_imp = full_pipe.named_steps["imp"].transform(X_np)
        X_proc = full_pipe.named_steps["scaler"].transform(X_imp)

        perm_imp = np.zeros(len(feat_cols), dtype=float)
        native_imp: Optional[np.ndarray] = None
        native_label = f"Permutation Importance ({'ΔAcc' if task_type == 'classification' else 'ΔR²'})"
        if enable_fi or enable_shap:
            perm = permutation_importance(full_pipe, X_np, y_arr, n_repeats=5, random_state=42, scoring=scoring)
            perm_imp = np.asarray(perm.importances_mean, dtype=float)
            if hasattr(est, "feature_importances_"):
                fi = np.asarray(est.feature_importances_, dtype=float).ravel()
                if len(fi) == len(feat_cols) and np.any(np.isfinite(fi)):
                    native_imp = np.nan_to_num(fi, nan=0.0)
                    native_label = "Native Feature Importance (Gini / Gain)"
            elif hasattr(est, "coef_"):
                co = np.asarray(est.coef_, dtype=float)
                co_abs = np.mean(np.abs(co), axis=0) if co.ndim > 1 else np.abs(co).ravel()
                if len(co_abs) == len(feat_cols) and np.any(np.isfinite(co_abs)):
                    native_imp = np.nan_to_num(co_abs, nan=0.0)
                    native_label = "Native Feature Importance (|Std. β|)"

        primary_imp = native_imp if native_imp is not None else perm_imp

        # 2. Real SHAP Analysis (only computed when enable_shap=True)
        n_samples, _ = X_proc.shape
        n_eval = min(n_samples, 80)
        rng = np.random.default_rng(42)
        eval_idx = rng.choice(n_samples, size=n_eval, replace=False) if n_samples > n_eval else np.arange(n_samples)
        X_eval = X_proc[eval_idx]

        shap_signed: Optional[np.ndarray] = None
        mean_abs_shap: Optional[np.ndarray] = None
        shap_engine = "Disabled"

        if enable_shap:
            shap_engine = "SHAP"
            try:
                import shap

                is_tree = isinstance(
                    est,
                    (
                        RandomForestClassifier,
                        RandomForestRegressor,
                        GradientBoostingClassifier,
                        GradientBoostingRegressor,
                        DecisionTreeClassifier,
                        DecisionTreeRegressor,
                    ),
                )
                is_linear = isinstance(est, (LogisticRegression, Ridge))

                if is_tree:
                    try:
                        explainer = shap.TreeExplainer(est)
                        sv = explainer.shap_values(X_eval, check_additivity=False)
                        shap_engine = "TreeSHAP"
                    except Exception:
                        sv = None
                elif is_linear:
                    explainer = shap.LinearExplainer(est, X_proc)
                    sv = explainer.shap_values(X_eval)
                    shap_engine = "LinearSHAP"
                else:
                    sv = None

                if sv is None:
                    n_bg = min(12, n_samples)
                    bg = shap.kmeans(X_proc, n_bg) if n_samples > n_bg else X_proc
                    n_k_eval = min(32, len(X_eval))
                    X_eval = X_eval[:n_k_eval]
                    if task_type == "classification" and hasattr(est, "predict_proba"):
                        fn = lambda z: est.predict_proba(z)[:, -1] if est.predict_proba(z).shape[1] == 2 else np.max(est.predict_proba(z), axis=1)
                    else:
                        fn = est.predict
                    explainer = shap.KernelExplainer(fn, bg)
                    sv = explainer.shap_values(X_eval, nsamples=60, silent=True)
                    shap_engine = "KernelSHAP"

                if isinstance(sv, list):
                    sv_arrs = [np.asarray(a, dtype=float) for a in sv]
                    mean_abs_shap = np.mean([np.mean(np.abs(a), axis=0) for a in sv_arrs], axis=0)
                    shap_signed = sv_arrs[-1] if len(sv_arrs) >= 2 else sv_arrs[0]
                else:
                    sv_arr = np.asarray(sv, dtype=float)
                    if sv_arr.ndim == 3:
                        mean_abs_shap = np.mean(np.abs(sv_arr), axis=(0, 2))
                        shap_signed = sv_arr[:, :, -1]
                    else:
                        mean_abs_shap = np.mean(np.abs(sv_arr), axis=0)
                        shap_signed = sv_arr
                mean_abs_shap = np.nan_to_num(np.asarray(mean_abs_shap, dtype=float).ravel(), nan=0.0)
                shap_signed = np.nan_to_num(np.asarray(shap_signed, dtype=float), nan=0.0)
            except Exception:
                shap_engine = "SHAP-Approx"
                mean_abs_shap = np.abs(primary_imp)
                shap_signed = X_eval * (primary_imp[None, :] / max(float(np.max(np.abs(primary_imp))), 1e-6))

        csv_path_str = ""
        if enable_fi or enable_shap:
            imp_df = pd.DataFrame(
                {
                    "feature": feat_cols,
                    "mean_abs_shap": np.round(mean_abs_shap, 5) if mean_abs_shap is not None else 0.0,
                    "primary_feature_importance": np.round(primary_imp, 5),
                    "permutation_importance": np.round(perm_imp, 5),
                    "importance_source": native_label,
                    "shap_engine": shap_engine,
                }
            ).sort_values("mean_abs_shap" if enable_shap else "primary_feature_importance", ascending=False)
            csv_path = self.data_dir / f"{self.METHOD_KEY}_shap_importance.csv"
            imp_df.to_csv(csv_path, index=False, encoding="utf-8-sig")
            csv_path_str = str(csv_path)

        return {
            "enable_fi": enable_fi,
            "enable_shap": enable_shap,
            "primary_imp": primary_imp,
            "native_label": native_label,
            "has_native": native_imp is not None,
            "perm_imp": perm_imp,
            "mean_abs_shap": mean_abs_shap,
            "shap_signed": shap_signed,
            "X_eval": X_eval,
            "shap_engine": shap_engine,
            "csv_path": csv_path_str,
        }

    def _draw_shap_panels(
        self,
        ax_bar: plt.Axes,
        ax_bee: plt.Axes,
        fig: plt.Figure,
        feat_cols: List[str],
        shap_info: Dict[str, Any],
    ) -> None:
        """Draw Panel C (Mean |SHAP| Global Importance) and Panel D (SHAP Beeswarm Summary)."""
        mean_abs = shap_info["mean_abs_shap"]
        shap_mat = shap_info["shap_signed"]
        X_eval = shap_info["X_eval"]
        engine_lbl = shap_info["shap_engine"]

        top_k = min(10, len(feat_cols))
        top_idx = np.argsort(mean_abs)[::-1][:top_k]
        top_names = [feat_cols[i][:20] for i in top_idx][::-1]
        y_pos = np.arange(top_k)

        # Panel C: Mean |SHAP| horizontal bar chart
        pal = ["#2563eb", "#0891b2", "#059669", "#7c3aed", "#d97706", "#dc2626", "#4f46e5", "#0d9488", "#db2777", "#64748b"]
        bar_vals = [float(mean_abs[i]) for i in top_idx][::-1]
        ax_bar.barh(y_pos, bar_vals, color=[pal[k % len(pal)] for k in range(top_k)], height=0.62, alpha=0.90)
        ax_bar.set_yticks(y_pos)
        ax_bar.set_yticklabels(top_names, fontsize=8.4, fontweight="bold")
        ax_bar.set_xlabel("Mean |SHAP value|", fontsize=9.2, fontweight="bold")
        ax_bar.set_title(f"C. {engine_lbl} Global Feature Impact", fontsize=9.8, fontweight="bold", loc="left")
        ax_bar.spines["top"].set_visible(False)
        ax_bar.spines["right"].set_visible(False)

        # Panel D: SHAP Beeswarm Summary Plot (Color = Feature Value Low->High)
        rng = np.random.default_rng(7)
        ax_bee.axvline(0.0, color="#64748b", linestyle="--", linewidth=1.1, zorder=1)
        sc_last = None
        for row_y, f_i in enumerate(top_idx[::-1]):
            sv_col = shap_mat[:, f_i]
            xv_col = X_eval[:, f_i]
            x_min, x_max = float(np.min(xv_col)), float(np.max(xv_col))
            c_norm = (xv_col - x_min) / max(x_max - x_min, 1e-9)
            jitter = rng.uniform(-0.22, 0.22, size=len(sv_col))
            sc_last = ax_bee.scatter(
                sv_col,
                np.full(len(sv_col), row_y, dtype=float) + jitter,
                c=c_norm,
                cmap="coolwarm",
                vmin=0.0,
                vmax=1.0,
                s=22,
                alpha=0.82,
                edgecolors="none",
                zorder=3,
            )
        ax_bee.set_yticks(y_pos)
        ax_bee.set_yticklabels(top_names, fontsize=8.4, fontweight="bold")
        ax_bee.set_xlabel("SHAP value (impact on model output)", fontsize=9.2, fontweight="bold")
        ax_bee.set_title(f"D. {engine_lbl} Beeswarm Summary (Blue=Low, Red=High)", fontsize=9.8, fontweight="bold", loc="left")
        ax_bee.spines["top"].set_visible(False)
        ax_bee.spines["right"].set_visible(False)
        if sc_last is not None:
            cb = fig.colorbar(sc_last, ax=ax_bee, fraction=0.045, pad=0.03)
            cb.set_ticks([0.0, 1.0])
            cb.set_ticklabels(["Low", "High"])
            cb.ax.tick_params(labelsize=7.8)
            cb.set_label("Feature Value", fontsize=8.0)

    def _draw_2d_pca_decision_boundary(
        self,
        X_scaled: np.ndarray,
        y: np.ndarray,
        params: Dict[str, Any],
        class_names: Optional[List[str]] = None,
    ) -> Path:
        """Project features to 2D via PCA, fit this model on the 2D plane, and plot class regions + decision boundary lines."""
        n_comp = min(2, X_scaled.shape[1])
        pca = PCA(n_components=n_comp, random_state=42)
        X2 = pca.fit_transform(X_scaled)
        evr = pca.explained_variance_ratio_ * 100.0
        if X2.shape[1] == 1:
            X2 = np.column_stack([X2, np.zeros(len(X2))])
            evr = np.array([evr[0], 0.0])

        clf2 = self._build_estimator("classification", params, random_state=42)
        clf2.fit(X2, y)

        x_min, x_max = float(X2[:, 0].min()) - 0.85, float(X2[:, 0].max()) + 0.85
        y_min, y_max = float(X2[:, 1].min()) - 0.85, float(X2[:, 1].max()) + 0.85
        xx, yy = np.meshgrid(np.linspace(x_min, x_max, 180), np.linspace(y_min, y_max, 180))
        Z = clf2.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)

        n_cls = len(np.unique(y))
        cmap = plt.cm.get_cmap("tab10" if n_cls > 2 else "coolwarm", max(n_cls, 2))

        fig, ax = plt.subplots(figsize=(6.8, 4.4), dpi=230)
        ax.contourf(xx, yy, Z, levels=np.arange(n_cls + 1) - 0.5, cmap=cmap, alpha=0.26)
        ax.contour(xx, yy, Z, levels=np.arange(n_cls + 1) - 0.5, colors="#0f172a", linewidths=1.35, alpha=0.85)

        labels_list = class_names or [f"Class {i}" for i in range(n_cls)]
        for ci in range(n_cls):
            m = y == ci
            if np.any(m):
                ax.scatter(
                    X2[m, 0],
                    X2[m, 1],
                    color=cmap(ci),
                    s=44,
                    edgecolor="#0f172a",
                    linewidth=0.55,
                    label=f"{labels_list[ci][:15]} (n={int(np.sum(m))})",
                    zorder=3,
                )
        if hasattr(clf2, "support_vectors_"):
            sv = clf2.support_vectors_
            ax.scatter(
                sv[:, 0],
                sv[:, 1],
                s=115,
                facecolors="none",
                edgecolors="#f59e0b",
                linewidths=1.8,
                label=f"Support Vectors ({len(sv)})",
                zorder=4,
            )

        ax.set_xlabel(f"PCA Dim 1 ({evr[0]:.1f}% var)", fontsize=9.5, fontweight="bold")
        ax.set_ylabel(f"PCA Dim 2 ({evr[1]:.1f}% var)", fontsize=9.5, fontweight="bold")
        eng_name = (
            self.METHOD_TITLE.split(" ")[0] if any(ord(ch) > 127 for ch in self.METHOD_TITLE) else self.METHOD_TITLE
        )
        ax.set_title(f"2D PCA Decision Regions & Boundaries ({eng_name})", fontsize=9.8, fontweight="bold", loc="left")
        ax.legend(frameon=True, facecolor="white", framealpha=0.88, fontsize=8.0, loc="best")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        plt.tight_layout()
        p = self.fig_dir / f"{self.METHOD_KEY}_part1_2d_boundary.png"
        self._save_fig(fig, p)
        return p

    @staticmethod
    def _combine_images_side_by_side(left_path: Path, right_path: Path, out_path: Path) -> Path:
        from PIL import Image

        im1 = Image.open(left_path).convert("RGB")
        im2 = Image.open(right_path).convert("RGB")
        target_h = max(im1.height, im2.height)
        if im1.height != target_h:
            im1 = im1.resize((int(im1.width * target_h / im1.height), target_h), Image.Resampling.LANCZOS)
        if im2.height != target_h:
            im2 = im2.resize((int(im2.width * target_h / im2.height), target_h), Image.Resampling.LANCZOS)
        gap = 20
        canvas = Image.new("RGB", (im1.width + im2.width + gap, target_h), (255, 255, 255))
        canvas.paste(im1, (0, 0))
        canvas.paste(im2, (im1.width + gap, 0))
        canvas.save(str(out_path))
        return out_path

    def _render_part1_model_visual(
        self,
        X_scaled: np.ndarray,
        y: np.ndarray,
        feat_cols: List[str],
        task_type: str,
        params: Dict[str, Any],
        class_names: Optional[List[str]] = None,
    ) -> Tuple[Path, str, str]:
        """Override in subclasses to render model-specific Part 1 visual (overfitting curve, SVM boundary, tree, etc.)."""
        fig, ax = plt.subplots(figsize=(7.0, 3.6), dpi=220)
        if task_type == "classification" and class_names:
            counts = np.bincount(y)
            ax.bar(class_names, counts, color="#3C5488", width=0.52)
            ax.set_ylabel("Count", fontsize=9.5, fontweight="bold")
            ax.set_title("Class Distribution", fontsize=10, fontweight="bold", loc="left")
        else:
            ax.hist(y, bins=16, color="#00A087", alpha=0.85, edgecolor="#0f172a")
            ax.set_title("Target Distribution", fontsize=10, fontweight="bold", loc="left")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        plt.tight_layout()
        p = self.fig_dir / f"{self.METHOD_KEY}_part1_model.png"
        self._save_fig(fig, p)
        return p, "模型資料分佈檢核", "顯示目標變項分佈與特徵切分。"

    @staticmethod
    def _compute_ece(y_true_idx: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
        conf = np.max(probs, axis=1)
        pred = np.argmax(probs, axis=1)
        acc = (pred == y_true_idx).astype(float)
        bins = np.linspace(0.0, 1.0, n_bins + 1)
        ece = 0.0
        for i in range(n_bins):
            mask = (conf >= bins[i]) & (conf < bins[i + 1] if i < n_bins - 1 else conf <= bins[i + 1])
            if np.any(mask):
                ece += (np.sum(mask) / len(y_true_idx)) * abs(float(np.mean(acc[mask])) - float(np.mean(conf[mask])))
        return float(ece)

    def _run_dual_continuous_quadrant_eval(
        self,
        df: pd.DataFrame,
        src_name: str,
        feat_cols: List[str],
        q_cfg: Dict[str, Any],
        run_mode: str,
        user_params: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Predict 2 continuous dims (dimA, dimB) via OOF regression, median-split predicted values into 4 quadrants, and evaluate against external Ground Truth (gtCol)."""
        if "regression" not in self.SUPPORTED_TASKS:
            raise RuntimeError(
                f"模型「{self.METHOD_TITLE}」僅支援分類，無法先預測兩個連續變項再切分；請改選支援迴歸的模型（RF / GBDT / SVR / MLP / KNN / Ridge / 決策樹）。"
            )
        dim_a = str(q_cfg.get("dimA") or "").strip()
        dim_b = str(q_cfg.get("dimB") or "").strip()
        gt_col = str(q_cfg.get("gtCol") or "").strip()
        split_method = str(q_cfg.get("splitMethod") or "median_gt")
        lbl = {
            "high_high": "ELVT",
            "high_low": "SYMP",
            "low_high": "INSP",
            "low_low": "CTRL",
        }
        if isinstance(q_cfg.get("labels"), dict):
            for k in lbl:
                if str(q_cfg["labels"].get(k) or "").strip():
                    lbl[k] = str(q_cfg["labels"][k]).strip()

        for req_c in (dim_a, dim_b, gt_col):
            if req_c not in df.columns:
                raise RuntimeError(f"資料表 {src_name} 缺少欄位「{req_c}」，請重新掃描資料表。")

        # Anti-leakage: exclude dimA, dimB, gtCol from X
        x_cols = [c for c in feat_cols if c not in (dim_a, dim_b, gt_col)]
        if not x_cols:
            raise RuntimeError("排除來源與目標欄位後無可用的輸入特徵 X。")

        sub = df.dropna(subset=[dim_a, dim_b, gt_col]).copy()
        ya = pd.to_numeric(sub[dim_a], errors="coerce").values.astype(float)
        yb = pd.to_numeric(sub[dim_b], errors="coerce").values.astype(float)
        y_gt = sub[gt_col].astype(str).values
        X_np = sub[x_cols].apply(pd.to_numeric, errors="coerce").values.astype(float)
        n_splits = 3 if run_mode == "pilot" else 5
        eff_splits = max(2, min(n_splits, len(sub) // 4))

        group_arr = None
        for cand in ("participant_id", "pid", "subject_id", "sub_id"):
            if cand in sub.columns:
                g_sub = sub[cand].astype(str)
                if g_sub.nunique() >= eff_splits and g_sub.nunique() < len(sub):
                    group_arr = g_sub.values
                    break
        if group_arr is not None:
            split_iter = list(GroupKFold(n_splits=eff_splits).split(X_np, ya, groups=group_arr))
            cv_desc = f"Group-Disjoint {eff_splits}-Fold CV"
        else:
            split_iter = list(KFold(n_splits=eff_splits, shuffle=True, random_state=42).split(X_np))
            cv_desc = f"{eff_splits}-Fold CV"

        oof_a = np.zeros_like(ya)
        oof_b = np.zeros_like(yb)
        for fi, (tr, te) in enumerate(split_iter, start=1):
            pipe_a = Pipeline(
                [
                    ("imp", SimpleImputer(strategy="median")),
                    ("scl", StandardScaler()),
                    ("est", self._build_estimator("regression", user_params, random_state=42 + fi)),
                ]
            )
            pipe_b = Pipeline(
                [
                    ("imp", SimpleImputer(strategy="median")),
                    ("scl", StandardScaler()),
                    ("est", self._build_estimator("regression", user_params, random_state=142 + fi)),
                ]
            )
            pipe_a.fit(X_np[tr], ya[tr])
            oof_a[te] = pipe_a.predict(X_np[te])
            pipe_b.fit(X_np[tr], yb[tr])
            oof_b[te] = pipe_b.predict(X_np[te])

        if split_method == "mean_gt":
            cut_a, cut_b = float(np.mean(oof_a)), float(np.mean(oof_b))
            ha, hb = oof_a > cut_a, oof_b > cut_b
            rule_txt = f"Mean > ({cut_a:.2f}, {cut_b:.2f})"
        elif split_method == "median_ge":
            cut_a, cut_b = float(np.median(oof_a)), float(np.median(oof_b))
            ha, hb = oof_a >= cut_a, oof_b >= cut_b
            rule_txt = f"Median >= ({cut_a:.2f}, {cut_b:.2f})"
        else:
            cut_a, cut_b = float(np.median(oof_a)), float(np.median(oof_b))
            ha, hb = oof_a > cut_a, oof_b > cut_b
            rule_txt = f"Median > ({cut_a:.2f}, {cut_b:.2f})"

        pred_4 = np.array(
            [
                (
                    lbl["high_high"]
                    if (a_hi and b_hi)
                    else (lbl["high_low"] if a_hi else (lbl["low_high"] if b_hi else lbl["low_low"]))
                )
                for a_hi, b_hi in zip(ha, hb)
            ],
            dtype=object,
        )

        all_labels = sorted(list(set(y_gt.tolist()) | set(pred_4.tolist())))
        oof_acc = float(accuracy_score(y_gt, pred_4))
        oof_f1 = float(f1_score(y_gt, pred_4, average="macro", zero_division=0))
        oof_kap = float(cohen_kappa_score(y_gt, pred_4))
        r2_a, r2_b = float(r2_score(ya, oof_a)), float(r2_score(yb, oof_b))

        # Part 1: 2-panel (Left: 2D PCA colored by True GT; Right: Predicted DimA vs DimB 2x2 Quadrant Crosshair)
        X_scaled = StandardScaler().fit_transform(SimpleImputer(strategy="median").fit_transform(X_np))
        pca = PCA(n_components=min(2, X_scaled.shape[1]), random_state=42)
        X2 = pca.fit_transform(X_scaled)
        evr = pca.explained_variance_ratio_ * 100.0
        if X2.shape[1] == 1:
            X2 = np.column_stack([X2, np.zeros(len(X2))])
            evr = np.array([evr[0], 0.0])

        cmap = plt.cm.get_cmap("tab10", max(len(all_labels), 4))
        lbl_to_idx = {c: i for i, c in enumerate(all_labels)}
        fig1, (ax1a, ax1b) = plt.subplots(1, 2, figsize=(11.2, 4.3), dpi=230)

        # Draw 2D PCA decision regions & cutting boundaries of this exact model (X2 -> regA, regB -> 2x2 quadrant)
        reg_a_2d = self._build_estimator("regression", user_params, random_state=42).fit(X2, ya)
        reg_b_2d = self._build_estimator("regression", user_params, random_state=142).fit(X2, yb)
        x_min, x_max = float(X2[:, 0].min()) - 0.85, float(X2[:, 0].max()) + 0.85
        y_min, y_max = float(X2[:, 1].min()) - 0.85, float(X2[:, 1].max()) + 0.85
        xx, yy = np.meshgrid(np.linspace(x_min, x_max, 160), np.linspace(y_min, y_max, 160))
        grid_pts = np.c_[xx.ravel(), yy.ravel()]
        ga, gb = reg_a_2d.predict(grid_pts), reg_b_2d.predict(grid_pts)
        gha = (ga >= cut_a) if split_method == "median_ge" else (ga > cut_a)
        ghb = (gb >= cut_b) if split_method == "median_ge" else (gb > cut_b)
        z_lbls = [
            (
                lbl["high_high"]
                if (a_hi and b_hi)
                else (lbl["high_low"] if a_hi else (lbl["low_high"] if b_hi else lbl["low_low"]))
            )
            for a_hi, b_hi in zip(gha, ghb)
        ]
        Z = np.array([lbl_to_idx.get(zl, 0) for zl in z_lbls], dtype=int).reshape(xx.shape)
        ax1a.contourf(xx, yy, Z, levels=np.arange(len(all_labels) + 1) - 0.5, cmap=cmap, alpha=0.25)
        ax1a.contour(
            xx, yy, Z, levels=np.arange(len(all_labels) + 1) - 0.5, colors="#0f172a", linewidths=1.3, alpha=0.85
        )

        for ci, cname in enumerate(all_labels):
            m = y_gt == cname
            if np.any(m):
                ax1a.scatter(
                    X2[m, 0],
                    X2[m, 1],
                    color=cmap(ci),
                    s=44,
                    edgecolor="#0f172a",
                    linewidth=0.55,
                    label=f"{cname} (n={int(np.sum(m))})",
                    zorder=3,
                )
                ax1b.scatter(
                    oof_a[m], oof_b[m], color=cmap(ci), s=44, edgecolor="#0f172a", linewidth=0.55, label=cname, zorder=3
                )
        eng_name = (
            self.METHOD_TITLE.split(" ")[0] if any(ord(ch) > 127 for ch in self.METHOD_TITLE) else self.METHOD_TITLE
        )
        ax1a.set_xlabel(f"PCA Dim 1 ({evr[0]:.1f}%)", fontsize=9.2, fontweight="bold")
        ax1a.set_ylabel(f"PCA Dim 2 ({evr[1]:.1f}%)", fontsize=9.2, fontweight="bold")
        ax1a.set_title(
            f"A. 2D PCA Cutting Boundaries ({eng_name}) vs. True {gt_col}", fontsize=9.6, fontweight="bold", loc="left"
        )
        ax1a.legend(frameon=True, fontsize=8.0)
        ax1a.spines["top"].set_visible(False)
        ax1a.spines["right"].set_visible(False)

        ax1b.axvline(cut_a, color="#dc2626", linestyle="--", linewidth=1.6)
        ax1b.axhline(cut_b, color="#dc2626", linestyle="--", linewidth=1.6)
        ax1b.text(
            0.97,
            0.96,
            lbl["high_high"],
            transform=ax1b.transAxes,
            ha="right",
            va="top",
            fontsize=8.5,
            fontweight="bold",
            color="#b91c1c",
        )
        ax1b.text(
            0.97,
            0.04,
            lbl["high_low"],
            transform=ax1b.transAxes,
            ha="right",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color="#b91c1c",
        )
        ax1b.text(
            0.03,
            0.96,
            lbl["low_high"],
            transform=ax1b.transAxes,
            ha="left",
            va="top",
            fontsize=8.5,
            fontweight="bold",
            color="#b91c1c",
        )
        ax1b.text(
            0.03,
            0.04,
            lbl["low_low"],
            transform=ax1b.transAxes,
            ha="left",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color="#b91c1c",
        )
        ax1b.set_xlabel(f"Predicted {dim_a} (cut={cut_a:.2f})", fontsize=9.2, fontweight="bold")
        ax1b.set_ylabel(f"Predicted {dim_b} (cut={cut_b:.2f})", fontsize=9.2, fontweight="bold")
        ax1b.set_title(
            f"B. Predicted 2x2 Quadrant Split vs. True {gt_col}", fontsize=9.8, fontweight="bold", loc="left"
        )
        ax1b.spines["top"].set_visible(False)
        ax1b.spines["right"].set_visible(False)
        plt.tight_layout()
        p1_path = self.fig_dir / f"{self.METHOD_KEY}_part1_dual_quad.png"
        self._save_fig(fig1, p1_path)

        # Part 2 rows
        fold_rows = [
            {
                "評估項目": f"四分類總體對照（預測切分 vs. 真實 {gt_col}）",
                "Accuracy / R²": f"Acc = {oof_acc:.4f}",
                "Macro-F1": f"{oof_f1:.4f}",
                "Cohen's κ / 說明": f"κ = {oof_kap:.4f} ({cv_desc})",
            },
            {
                "評估項目": f"連續維度 A 回歸預測 ({dim_a})",
                "Accuracy / R²": f"R² = {r2_a:.4f}",
                "Macro-F1": f"RMSE = {math.sqrt(mean_squared_error(ya, oof_a)):.3f}",
                "Cohen's κ / 說明": f"切點 = {cut_a:.3f}",
            },
            {
                "評估項目": f"連續維度 B 回歸預測 ({dim_b})",
                "Accuracy / R²": f"R² = {r2_b:.4f}",
                "Macro-F1": f"RMSE = {math.sqrt(mean_squared_error(yb, oof_b)):.3f}",
                "Cohen's κ / 說明": f"切點 = {cut_b:.3f}",
            },
        ]

        # Part 3: 4x4 Confusion Matrix + Feature Importance (average of Dim A & Dim B regressors)
        pa_full = Pipeline(
            [
                ("imp", SimpleImputer(strategy="median")),
                ("scl", StandardScaler()),
                ("est", self._build_estimator("regression", user_params, random_state=42)),
            ]
        ).fit(X_np, ya)
        pb_full = Pipeline(
            [
                ("imp", SimpleImputer(strategy="median")),
                ("scl", StandardScaler()),
                ("est", self._build_estimator("regression", user_params, random_state=142)),
            ]
        ).fit(X_np, yb)
        imp_a = permutation_importance(pa_full, X_np, ya, n_repeats=4, random_state=42, scoring="r2").importances_mean
        imp_b = permutation_importance(pb_full, X_np, yb, n_repeats=4, random_state=42, scoring="r2").importances_mean
        imp_avg = 0.5 * (imp_a + imp_b)
        top_idx = np.argsort(imp_avg)[::-1][: min(12, len(x_cols))]

        fig3, (ax3a, ax3b) = plt.subplots(1, 2, figsize=(10.8, 4.2), dpi=240)
        cm = confusion_matrix(y_gt, pred_4, labels=all_labels, normalize="true")
        ax3a.imshow(cm, cmap="Blues", vmin=0, vmax=1)
        ax3a.set_xticks(range(len(all_labels)))
        ax3a.set_yticks(range(len(all_labels)))
        ax3a.set_xticklabels([c[:12] for c in all_labels], rotation=28, ha="right", fontsize=8.5)
        ax3a.set_yticklabels([c[:12] for c in all_labels], fontsize=8.5)
        for ri in range(len(all_labels)):
            for ci in range(len(all_labels)):
                v = cm[ri, ci]
                ax3a.text(
                    ci,
                    ri,
                    f"{v:.2f}",
                    ha="center",
                    va="center",
                    fontsize=8.8,
                    color="white" if v > 0.55 else "#0f172a",
                    fontweight="bold",
                )
        ax3a.set_xlabel("Predicted 2x2 Quadrant", fontsize=9.5, fontweight="bold")
        ax3a.set_ylabel(f"True {gt_col}", fontsize=9.5, fontweight="bold")
        ax3a.set_title(
            f"A. 4x4 Confusion Matrix vs. True {gt_col} (Acc={oof_acc:.3f})",
            fontsize=9.8,
            fontweight="bold",
            loc="left",
        )

        y_pos = np.arange(len(top_idx))
        ax3b.barh(y_pos, [imp_avg[i] for i in top_idx][::-1], color="#4f46e5", height=0.6)
        ax3b.set_yticks(y_pos)
        ax3b.set_yticklabels([x_cols[i][:20] for i in top_idx][::-1], fontsize=8.5, fontweight="bold")
        ax3b.set_xlabel("Mean Permutation Importance (ΔR²)", fontsize=9.5, fontweight="bold")
        ax3b.set_title("B. Top Predictive Features (Dim A + Dim B)", fontsize=9.8, fontweight="bold", loc="left")
        ax3b.spines["top"].set_visible(False)
        ax3b.spines["right"].set_visible(False)
        plt.tight_layout()
        p3_path = self.fig_dir / f"{self.METHOD_KEY}_part3_dual_quad.png"
        self._save_fig(fig3, p3_path)

        apa = f"Using {self.METHOD_TITLE} ({cv_desc}, N = {len(sub)}), out-of-fold continuous predictions of {dim_a} (R² = {r2_a:.3f}) and {dim_b} (R² = {r2_b:.3f}) were quadrant-split ({rule_txt}) and evaluated against true experimental group ({gt_col}), achieving 4-class accuracy = {oof_acc:.3f} (Macro-F1 = {oof_f1:.3f}, Cohen's κ = {oof_kap:.3f})."
        return {
            "ok": True,
            "methodKey": self.METHOD_KEY,
            "paradigm": "supervised",
            "runMode": run_mode,
            "taskType": "classification",
            "title": f"🤖 {self.METHOD_TITLE}（雙連續預測→2×2切分 vs. 真實 {gt_col}）",
            "part1": {
                "title": f"2D PCA 特徵分佈 ＋ 雙維度預測四象限切割圖（對照真實 {gt_col}）",
                "summary": f"先以 {cv_desc} 迴歸預測 {dim_a} 與 {dim_b}，依 {rule_txt} 切為四組，再對照原始真實實驗分組「{gt_col}」。",
                "imageUrl": self._img_url(p1_path),
            },
            "part2": {
                "title": "預測四象限對照真實分組之分類與迴歸效能表",
                "columns": ["評估項目", "Accuracy / R²", "Macro-F1", "Cohen's κ / 說明"],
                "rows": fold_rows,
            },
            "part3": {
                "title": f"4×4 混淆矩陣（預測四象限 vs. 真實 {gt_col}）與特徵重要度圖",
                "imageUrl": self._img_url(p3_path),
                "apaSentence": apa,
            },
            "usedVariables": {"tableName": src_name, "dv": f"({dim_a}, {dim_b}) → {gt_col}", "ivs": x_cols[:6]},
            "librarySource": f"psychai.machine_learning.ml_analyzers.{self.__class__.__name__}",
        }

    def run(
        self,
        run_mode: str = "full",
        ml_spec: Optional[Dict[str, Any]] = None,
        ml_options: Optional[Dict[str, Any]] = None,
        params: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        spec = dict(ml_spec or {})
        opts = dict(ml_options or {})
        user_params = dict(params or {})

        df, src_name, feat_cols = self._resolve_table_and_features(spec)
        q_cfg = spec.get("quadrantEval")
        if isinstance(q_cfg, dict) and q_cfg.get("enabled") and q_cfg.get("gtCol"):
            return self._run_dual_continuous_quadrant_eval(df, src_name, feat_cols, q_cfg, run_mode, user_params)
        target_col = str(spec.get("targetCol") or "").strip()
        if not target_col or target_col not in df.columns:
            rec = StatsVariableResolver(self.project_id, self.data_roots, self.output_dir).recommend({})
            target_col = str((rec.get("recommendedSpec") or {}).get("dv") or "")

        # If target_col is missing, constant (< 2 unique values), or too sparse (< 6 valid rows), auto-fallback to a valid target in df
        if (
            (not target_col)
            or (target_col not in df.columns)
            or (infer_target_task_type(df[target_col])["taskType"] == "invalid")
            or (int(df[target_col].notna().sum()) < min(10, max(6, len(df) // 2)))
        ):
            skip_tgt = {"pid", "participant_id", "subject_id", "sub_id", "id", "filename", "file", "path", "exp", "study", "unnamed: 0", "fold", "split"}
            pref_tgt = ("dv", "emotion", "label", "target", "group", "cond", "class", "score", "intensity", "valence", "arousal", "bdi", "phq", "elev")
            valid_cands = []
            for c in df.columns:
                c_low = str(c).strip().lower()
                if c_low in skip_tgt or c_low.startswith("unnamed"):
                    continue
                n_nonnull = int(df[c].notna().sum())
                if n_nonnull < 4:
                    continue
                c_info = infer_target_task_type(df[c])
                if c_info["taskType"] == "invalid":
                    continue
                enough_n = 1 if n_nonnull >= max(10, int(len(df) * 0.6)) else 0
                compat = 1 if (c_info["taskType"] in self.SUPPORTED_TASKS or not c_info["locked"]) else 0
                pref = 2 if any(pk in c_low for pk in pref_tgt) else 0
                not_in_x = 1 if str(c) not in feat_cols else 0
                valid_cands.append((enough_n, compat, pref, n_nonnull, not_in_x, str(c)))
            if valid_cands:
                valid_cands.sort(key=lambda t: (t[0], t[1], t[2], t[3], t[4]), reverse=True)
                target_col = valid_cands[0][5]
                feat_cols = [c for c in feat_cols if c != target_col]
                if not feat_cols:
                    feat_cols = [
                        str(c) for c in df.columns
                        if str(c) != target_col and pd.api.types.is_numeric_dtype(df[c]) and df[c].dropna().nunique() >= 2
                    ][:15]

        if not target_col or target_col not in df.columns:
            raise RuntimeError("請先在上方指定有效的「輸出目標變項 (Target / Y)」。")

        info = infer_target_task_type(df[target_col])
        if info["taskType"] == "invalid":
            raise RuntimeError(info["reason"])
        req_task = str(spec.get("taskType") or info["taskType"]).strip().lower()
        task_type = (
            info["taskType"]
            if info["locked"]
            else (req_task if req_task in ("classification", "regression") else info["taskType"])
        )
        if task_type not in self.SUPPORTED_TASKS:
            raise RuntimeError(
                f"模型「{self.METHOD_TITLE}」僅支援 {', '.join(self.SUPPORTED_TASKS)}，不適用目前的 {task_type} 目標（{target_col}）。"
            )

        valid_mask = df[target_col].notna().values
        sub = df.loc[valid_mask].copy()
        X_np = sub[feat_cols].apply(pd.to_numeric, errors="coerce").values.astype(float)
        n_splits = 3 if run_mode == "pilot" else 5
        if len(sub) < 4:
            raise RuntimeError(f"有效樣本數不足（N={len(sub)}），至少需要 4 筆有效樣本才能進行交叉驗證。")
        n_splits = min(n_splits, max(2, len(sub) // 2))

        group_arr = None
        for cand in ("participant_id", "pid", "subject_id", "sub_id"):
            if cand in sub.columns and cand != target_col:
                g_sub = sub[cand].astype(str)
                if g_sub.nunique() >= 5 and g_sub.nunique() < len(sub):
                    group_arr = g_sub.values
                    break

        imp = SimpleImputer(strategy="median")
        scl = StandardScaler()
        X_scaled = scl.fit_transform(imp.fit_transform(X_np))

        class_names: Optional[List[str]] = None
        if task_type == "classification":
            le = LabelEncoder()
            y_arr = le.fit_transform(sub[target_col].astype(str).values)
            class_names = [str(c) for c in le.classes_]
            min_cls = int(np.min(np.bincount(y_arr)))
            eff_splits = max(2, min(n_splits, min_cls))
            if group_arr is not None and len(np.unique(group_arr)) >= eff_splits:
                split_iter = list(GroupKFold(n_splits=eff_splits).split(X_np, y_arr, groups=group_arr))
                cv_desc = f"Group-Disjoint {eff_splits}-Fold CV"
            else:
                split_iter = list(
                    StratifiedKFold(n_splits=eff_splits, shuffle=True, random_state=42).split(X_np, y_arr)
                )
                cv_desc = f"Stratified {eff_splits}-Fold CV"
        else:
            y_arr = pd.to_numeric(sub[target_col], errors="coerce").values.astype(float)
            eff_splits = max(2, min(n_splits, len(sub) // 3))
            if group_arr is not None and len(np.unique(group_arr)) >= eff_splits:
                split_iter = list(GroupKFold(n_splits=eff_splits).split(X_np, y_arr, groups=group_arr))
                cv_desc = f"Group-Disjoint {eff_splits}-Fold CV"
            else:
                split_iter = list(KFold(n_splits=eff_splits, shuffle=True, random_state=42).split(X_np, y_arr))
                cv_desc = f"{eff_splits}-Fold CV"

        # Optional GridSearchCV hyperparameter tuning
        best_params_info = ""
        if opts.get("gridSearch"):
            grid = self._param_grid(task_type)
            if grid:
                base_pipe = Pipeline(
                    [
                        ("imp", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                        ("est", self._build_estimator(task_type, user_params, random_state=42)),
                    ]
                )
                scoring = "f1_macro" if task_type == "classification" else "r2"
                gs = GridSearchCV(base_pipe, grid, cv=eff_splits, scoring=scoring, n_jobs=1, error_score=np.nan)
                gs.fit(X_np, y_arr)
                clean_best = {k.replace("est__", ""): v for k, v in gs.best_params_.items()}
                user_params.update(clean_best)
                best_params_info = f"GridSearchCV 最佳參數：{clean_best}（CV {scoring} = {gs.best_score_:.4f}）"

        # Part 1: 2D PCA Decision Boundary for ALL Classification tasks;
        # only include hyperparameter-sweep curves (KNN K-curve, LogReg C-curve) when GridSearchCV is enabled!
        if task_type == "classification":
            p1_2d = self._draw_2d_pca_decision_boundary(X_scaled, y_arr, user_params, class_names)
            show_right_diag = (self.METHOD_KEY != "svm_model") and (
                not self.PART1_DIAG_IS_GRID_SWEEP or bool(opts.get("gridSearch"))
            )
            if show_right_diag:
                p1_diag_path, p1_diag_title, p1_diag_desc = self._render_part1_model_visual(
                    X_scaled, y_arr, feat_cols, task_type, user_params, class_names
                )
                p1_path = self.fig_dir / f"{self.METHOD_KEY}_part1_combined.png"
                self._combine_images_side_by_side(p1_2d, p1_diag_path, p1_path)
                p1_title = f"2D PCA 降維分組切割平面 ＋ {p1_diag_title}"
                p1_desc = f"左圖：特徵 PCA 降維至二維平面之各組分佈與本模型決策切割線；右圖：{p1_diag_desc}"
            else:
                p1_path = p1_2d
                p1_title = f"2D PCA 降維分組平面與 {self.METHOD_TITLE} 決策切割邊界"
                p1_desc = "以 PCA 將多維輸入特徵降維至二維平面，繪製各真實分組樣本與本模型之決策切割線（若開啟 GridSearchCV 則會同步顯示超參數尋優曲線）。"
        else:
            p1_path, p1_title, p1_desc = self._render_part1_model_visual(
                X_scaled, y_arr, feat_cols, task_type, user_params, class_names
            )

        # Out-of-Fold CV evaluation
        if task_type == "classification":
            oof_pred = np.zeros_like(y_arr)
            oof_prob = np.zeros((len(y_arr), len(class_names)), dtype=float)
            fold_rows = []
            for fi, (tr, te) in enumerate(split_iter, start=1):
                pipe = Pipeline(
                    [
                        ("imp", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                        ("est", self._build_estimator("classification", user_params, random_state=42 + fi)),
                    ]
                )
                pipe.fit(X_np[tr], y_arr[tr])
                preds = pipe.predict(X_np[te])
                oof_pred[te] = preds
                if hasattr(pipe.named_steps["est"], "predict_proba"):
                    pr = pipe.predict_proba(X_np[te])
                    if pr.shape[1] == len(class_names):
                        oof_prob[te] = pr
                acc_f = accuracy_score(y_arr[te], preds)
                f1_f = f1_score(y_arr[te], preds, average="macro", zero_division=0)
                kap_f = cohen_kappa_score(y_arr[te], preds) if len(np.unique(y_arr[te])) > 1 else 0.0
                fold_rows.append(
                    {
                        "折次 / 彙總": f"Fold {fi} (n={len(te)})",
                        "Accuracy": f"{acc_f:.4f}",
                        "Macro-F1": f"{f1_f:.4f}",
                        "Cohen's κ / 校準": f"κ = {kap_f:.4f}",
                    }
                )

            oof_acc = float(accuracy_score(y_arr, oof_pred))
            oof_f1 = float(f1_score(y_arr, oof_pred, average="macro", zero_division=0))
            oof_kap = float(cohen_kappa_score(y_arr, oof_pred))
            extra = f"κ = {oof_kap:.4f}"
            if opts.get("calibration", True) and np.allclose(oof_prob.sum(axis=1), 1.0, atol=1e-2):
                ece = self._compute_ece(y_arr, oof_prob)
                extra += f" ｜ ECE = {ece:.4f}"
                try:
                    auc_v = (
                        roc_auc_score(y_arr, oof_prob[:, 1])
                        if len(class_names) == 2
                        else roc_auc_score(y_arr, oof_prob, multi_class="ovr", average="macro")
                    )
                    extra += f" ｜ AUROC = {auc_v:.4f}"
                except Exception:
                    pass
            fold_rows.insert(
                0,
                {
                    "折次 / 彙總": f"Out-of-Fold 總體 ({cv_desc})",
                    "Accuracy": f"{oof_acc:.4f}",
                    "Macro-F1": f"{oof_f1:.4f}",
                    "Cohen's κ / 校準": extra,
                },
            )
            if best_params_info:
                fold_rows.append(
                    {
                        "折次 / 彙總": "🔍 GridSearchCV 尋優結果",
                        "Accuracy": "-",
                        "Macro-F1": "-",
                        "Cohen's κ / 校準": best_params_info,
                    }
                )

            enable_fi = self._parse_bool_param(user_params.get("enable_feature_importance"), True)
            enable_shap = self._parse_bool_param(user_params.get("enable_shap"), True)
            full_pipe = Pipeline(
                [
                    ("imp", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                    ("est", self._build_estimator("classification", user_params, random_state=42)),
                ]
            )
            full_pipe.fit(X_np, y_arr)
            shap_info = self._compute_shap_and_importance(
                full_pipe, X_np, y_arr, feat_cols, "classification",
                enable_fi=enable_fi, enable_shap=enable_shap,
            )
            imp_vals = shap_info["primary_imp"]
            top_idx = np.argsort(imp_vals)[::-1][: min(10, len(feat_cols))]

            def _draw_cls_eval(ax_ev: plt.Axes) -> None:
                cm = confusion_matrix(y_arr, oof_pred, normalize="true")
                ax_ev.imshow(cm, cmap="Blues", vmin=0, vmax=1)
                ax_ev.set_xticks(range(len(class_names)))
                ax_ev.set_yticks(range(len(class_names)))
                ax_ev.set_xticklabels([c[:12] for c in class_names], rotation=28, ha="right", fontsize=8.5)
                ax_ev.set_yticklabels([c[:12] for c in class_names], fontsize=8.5)
                for r_i in range(len(class_names)):
                    for c_i in range(len(class_names)):
                        v = cm[r_i, c_i]
                        ax_ev.text(
                            c_i, r_i, f"{v:.2f}", ha="center", va="center", fontsize=8.8,
                            color="white" if v > 0.55 else "#0f172a", fontweight="bold",
                        )
                ax_ev.set_xlabel("Predicted", fontsize=9.2, fontweight="bold")
                ax_ev.set_ylabel("Observed", fontsize=9.2, fontweight="bold")
                ax_ev.set_title(f"A. OOF Confusion Matrix (Acc={oof_acc:.3f})", fontsize=9.8, fontweight="bold", loc="left")

            def _draw_cls_fi(ax_fi: plt.Axes) -> None:
                pal_fi = ["#3C5488", "#0891b2", "#059669", "#7c3aed", "#d97706", "#dc2626", "#4f46e5", "#0d9488", "#db2777", "#64748b"]
                y_pos = np.arange(len(top_idx))
                ax_fi.barh(y_pos, [imp_vals[i] for i in top_idx][::-1], color=[pal_fi[k % len(pal_fi)] for k in range(len(top_idx))], height=0.62)
                ax_fi.set_yticks(y_pos)
                ax_fi.set_yticklabels([feat_cols[i][:20] for i in top_idx][::-1], fontsize=8.4, fontweight="bold")
                ax_fi.set_xlabel(shap_info["native_label"], fontsize=9.0, fontweight="bold")
                ax_fi.set_title("B. Feature Importance Ranking", fontsize=9.8, fontweight="bold", loc="left")
                ax_fi.spines["top"].set_visible(False)
                ax_fi.spines["right"].set_visible(False)

            if enable_fi and enable_shap:
                fig3, axes3 = plt.subplots(2, 2, figsize=(11.8, 8.2), dpi=240)
                _draw_cls_eval(axes3[0, 0])
                _draw_cls_fi(axes3[0, 1])
                self._draw_shap_panels(axes3[1, 0], axes3[1, 1], fig3, feat_cols, shap_info)
            elif enable_fi:
                fig3, (ax3a, ax3b) = plt.subplots(1, 2, figsize=(10.8, 4.3), dpi=240)
                _draw_cls_eval(ax3a)
                _draw_cls_fi(ax3b)
            elif enable_shap:
                fig3, (ax3a, ax3c, ax3d) = plt.subplots(1, 3, figsize=(13.6, 4.4), dpi=240)
                _draw_cls_eval(ax3a)
                self._draw_shap_panels(ax3c, ax3d, fig3, feat_cols, shap_info)
            else:
                fig3, ax3a = plt.subplots(1, 1, figsize=(5.6, 4.4), dpi=240)
                _draw_cls_eval(ax3a)

            plt.tight_layout()
            p3_path = self.fig_dir / f"{self.METHOD_KEY}_part3_cls.png"
            from psychai.visualization.figure_engine import PsychAIFigureEngine
            PsychAIFigureEngine.save_figure(fig3, p3_path, dpi=240, interactive=False)

            apa_extra = ""
            if enable_shap and shap_info["mean_abs_shap"] is not None:
                top_shap_idx = np.argsort(shap_info["mean_abs_shap"])[::-1][:3]
                top_shap_str = ", ".join(f"{feat_cols[i]} (|SHAP|={shap_info['mean_abs_shap'][i]:.3f})" for i in top_shap_idx)
                fold_rows.append(
                    {
                        "折次 / 彙總": f"🔎 {shap_info['shap_engine']} Top-3 特徵",
                        "Accuracy": feat_cols[top_shap_idx[0]][:18] if len(top_shap_idx) else "-",
                        "Macro-F1": f"|SHAP|={shap_info['mean_abs_shap'][top_shap_idx[0]]:.3f}" if len(top_shap_idx) else "-",
                        "Cohen's κ / 校準": top_shap_str,
                    }
                )
                apa_extra = f"; {shap_info['shap_engine']} identified top predictors as {top_shap_str}"
            apa = f"{self.METHOD_TITLE} evaluated via {cv_desc} on {src_name} (N = {len(sub)}, {len(feat_cols)} features predicting {target_col}) achieved OOF accuracy = {oof_acc:.3f} (Macro-F1 = {oof_f1:.3f}, Cohen's κ = {oof_kap:.3f}){apa_extra}."
            cols_p2 = ["折次 / 彙總", "Accuracy", "Macro-F1", "Cohen's κ / 校準"]
        else:
            oof_pred = np.zeros_like(y_arr)
            fold_rows = []
            for fi, (tr, te) in enumerate(split_iter, start=1):
                pipe = Pipeline(
                    [
                        ("imp", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                        ("est", self._build_estimator("regression", user_params, random_state=42 + fi)),
                    ]
                )
                pipe.fit(X_np[tr], y_arr[tr])
                preds = pipe.predict(X_np[te])
                oof_pred[te] = preds
                fold_rows.append(
                    {
                        "折次 / 彙總": f"Fold {fi} (n={len(te)})",
                        "R²": f"{r2_score(y_arr[te], preds):.4f}",
                        "RMSE": f"{math.sqrt(mean_squared_error(y_arr[te], preds)):.4f}",
                        "MAE": f"{mean_absolute_error(y_arr[te], preds):.4f}",
                    }
                )
            oof_r2 = float(r2_score(y_arr, oof_pred))
            oof_rmse = float(math.sqrt(mean_squared_error(y_arr, oof_pred)))
            oof_mae = float(mean_absolute_error(y_arr, oof_pred))
            oof_r, oof_p = stats.pearsonr(y_arr, oof_pred) if np.std(oof_pred) > 0 else (0.0, 1.0)
            fold_rows.insert(
                0,
                {
                    "折次 / 彙總": f"Out-of-Fold 總體 ({cv_desc})",
                    "R²": f"{oof_r2:.4f} (r={oof_r:.3f})",
                    "RMSE": f"{oof_rmse:.4f}",
                    "MAE": f"{oof_mae:.4f}",
                },
            )
            if best_params_info:
                fold_rows.append(
                    {"折次 / 彙總": "🔍 GridSearchCV 尋優結果", "R²": best_params_info, "RMSE": "-", "MAE": "-"}
                )

            enable_fi = self._parse_bool_param(user_params.get("enable_feature_importance"), True)
            enable_shap = self._parse_bool_param(user_params.get("enable_shap"), True)
            full_pipe = Pipeline(
                [
                    ("imp", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                    ("est", self._build_estimator("regression", user_params, random_state=42)),
                ]
            )
            full_pipe.fit(X_np, y_arr)
            shap_info = self._compute_shap_and_importance(
                full_pipe, X_np, y_arr, feat_cols, "regression",
                enable_fi=enable_fi, enable_shap=enable_shap,
            )
            imp_vals = shap_info["primary_imp"]
            top_idx = np.argsort(imp_vals)[::-1][: min(10, len(feat_cols))]

            def _draw_reg_eval(ax_ev: plt.Axes) -> None:
                ax_ev.scatter(y_arr, oof_pred, color="#00A087", alpha=0.72, s=36, edgecolor="#0f172a", linewidth=0.4)
                lo_v, hi_v = min(float(np.min(y_arr)), float(np.min(oof_pred))), max(
                    float(np.max(y_arr)), float(np.max(oof_pred))
                )
                ax_ev.plot([lo_v, hi_v], [lo_v, hi_v], color="#dc2626", linestyle="--", linewidth=1.6, label="Ideal (y = y_hat)")
                ax_ev.set_xlabel(f"Observed {target_col}", fontsize=9.2, fontweight="bold")
                ax_ev.set_ylabel(f"OOF Predicted {target_col}", fontsize=9.2, fontweight="bold")
                ax_ev.set_title(
                    f"A. Observed vs. Predicted (R2={oof_r2:.3f}, r={oof_r:.3f})",
                    fontsize=9.8, fontweight="bold", loc="left",
                )
                ax_ev.legend(frameon=False, fontsize=8.5)
                ax_ev.spines["top"].set_visible(False)
                ax_ev.spines["right"].set_visible(False)

            def _draw_reg_fi(ax_fi: plt.Axes) -> None:
                pal_fi = ["#00A087", "#2563eb", "#0891b2", "#7c3aed", "#d97706", "#dc2626", "#4f46e5", "#0d9488", "#db2777", "#64748b"]
                y_pos = np.arange(len(top_idx))
                ax_fi.barh(y_pos, [imp_vals[i] for i in top_idx][::-1], color=[pal_fi[k % len(pal_fi)] for k in range(len(top_idx))], height=0.62)
                ax_fi.set_yticks(y_pos)
                ax_fi.set_yticklabels([feat_cols[i][:20] for i in top_idx][::-1], fontsize=8.4, fontweight="bold")
                ax_fi.set_xlabel(shap_info["native_label"], fontsize=9.0, fontweight="bold")
                ax_fi.set_title("B. Feature Importance Ranking", fontsize=9.8, fontweight="bold", loc="left")
                ax_fi.spines["top"].set_visible(False)
                ax_fi.spines["right"].set_visible(False)

            if enable_fi and enable_shap:
                fig3, axes3 = plt.subplots(2, 2, figsize=(11.8, 8.2), dpi=240)
                _draw_reg_eval(axes3[0, 0])
                _draw_reg_fi(axes3[0, 1])
                self._draw_shap_panels(axes3[1, 0], axes3[1, 1], fig3, feat_cols, shap_info)
            elif enable_fi:
                fig3, (ax3a, ax3b) = plt.subplots(1, 2, figsize=(10.8, 4.3), dpi=240)
                _draw_reg_eval(ax3a)
                _draw_reg_fi(ax3b)
            elif enable_shap:
                fig3, (ax3a, ax3c, ax3d) = plt.subplots(1, 3, figsize=(13.6, 4.4), dpi=240)
                _draw_reg_eval(ax3a)
                self._draw_shap_panels(ax3c, ax3d, fig3, feat_cols, shap_info)
            else:
                fig3, ax3a = plt.subplots(1, 1, figsize=(5.8, 4.4), dpi=240)
                _draw_reg_eval(ax3a)

            plt.tight_layout()
            p3_path = self.fig_dir / f"{self.METHOD_KEY}_part3_reg.png"
            from psychai.visualization.figure_engine import PsychAIFigureEngine
            PsychAIFigureEngine.save_figure(fig3, p3_path, dpi=240, interactive=False)

            apa_extra = ""
            if enable_shap and shap_info["mean_abs_shap"] is not None:
                top_shap_idx = np.argsort(shap_info["mean_abs_shap"])[::-1][:3]
                top_shap_str = ", ".join(f"{feat_cols[i]} (|SHAP|={shap_info['mean_abs_shap'][i]:.3f})" for i in top_shap_idx)
                fold_rows.append(
                    {
                        "折次 / 彙總": f"🔎 {shap_info['shap_engine']} Top-3 特徵",
                        "R²": feat_cols[top_shap_idx[0]][:18] if len(top_shap_idx) else "-",
                        "RMSE": f"|SHAP|={shap_info['mean_abs_shap'][top_shap_idx[0]]:.3f}" if len(top_shap_idx) else "-",
                        "MAE": top_shap_str,
                    }
                )
                apa_extra = f"; {shap_info['shap_engine']} identified top predictors as {top_shap_str}"
            apa = f"{self.METHOD_TITLE} evaluated via {cv_desc} on {src_name} (N = {len(sub)}, {len(feat_cols)} features predicting continuous {target_col}) achieved OOF R² = {oof_r2:.3f} (r = {oof_r:.3f}, p = {oof_p:.4f}, RMSE = {oof_rmse:.3f}){apa_extra}."
            cols_p2 = ["折次 / 彙總", "R²", "RMSE", "MAE"]

        return {
            "ok": True,
            "methodKey": self.METHOD_KEY,
            "paradigm": self.PARADIGM,
            "runMode": run_mode,
            "taskType": task_type,
            "title": f"🤖 {self.METHOD_TITLE}（{'分類' if task_type == 'classification' else '迴歸'} · {src_name}）",
            "part1": {
                "title": p1_title,
                "summary": f"{p1_desc} ｜ 參數：{user_params or '預設'} ｜ {best_params_info or cv_desc}",
                "imageUrl": self._img_url(p1_path),
            },
            "part2": {"title": "Out-of-Fold 交叉驗證效能指標表", "columns": cols_p2, "rows": fold_rows},
            "part3": {
                "title": (
                    "混淆矩陣、特徵重要度 (Feature Importance) 與 SHAP 可解釋性分析"
                    if task_type == "classification"
                    else "預測散佈圖、特徵重要度 (Feature Importance) 與 SHAP 可解釋性分析"
                ),
                "imageUrl": self._img_url(p3_path),
                "apaSentence": apa,
                "shapCsvPath": shap_info["csv_path"],
            },
            "usedVariables": {"tableName": src_name, "dv": target_col, "ivs": feat_cols[:6]},
            "librarySource": f"psychai.machine_learning.ml_analyzers.{self.__class__.__name__}",
        }


# ========================== 1. SUPERVISED MODELS (9) ==========================


class RandomForestMlAnalyzer(BaseSupervisedMlAnalyzer):
    METHOD_KEY = "rf_model"
    METHOD_TITLE = "Random Forest 隨機森林"
    SUPPORTED_TASKS = ("classification", "regression")

    def _build_estimator(self, task_type: str, params: Dict[str, Any], random_state: int = 42):
        n_est = int(params.get("n_estimators", 120))
        md = params.get("max_depth", 6)
        max_depth = None if (md in (None, "", "None", 0, "0")) else int(md)
        if task_type == "classification":
            return RandomForestClassifier(
                n_estimators=n_est, max_depth=max_depth, random_state=random_state, class_weight="balanced"
            )
        return RandomForestRegressor(n_estimators=n_est, max_depth=max_depth, random_state=random_state)

    def _param_grid(self, task_type: str) -> Dict[str, List[Any]]:
        return {"est__n_estimators": [60, 120, 200], "est__max_depth": [3, 6, None]}

    @staticmethod
    def _safe_split(X_scaled, y, task_type: str, test_size: float = 0.25, random_state: int = 42):
        n = len(y)
        n_test = max(1, int(math.ceil(n * test_size)))
        n_train = n - n_test
        strat = None
        if task_type == "classification":
            uniq = np.unique(y)
            n_cls = len(uniq)
            if n_cls >= 2 and np.min(np.bincount(y)) >= 2 and n_test >= n_cls and n_train >= n_cls:
                strat = y
        return train_test_split(X_scaled, y, test_size=test_size, random_state=random_state, stratify=strat)

    def _render_part1_model_visual(self, X_scaled, y, feat_cols, task_type, params, class_names=None):
        X_tr, X_va, y_tr, y_va = self._safe_split(X_scaled, y, task_type, test_size=0.25, random_state=42)
        trees_list = [10, 25, 50, 80, 120, 160, 200]
        tr_scores, va_scores = [], []
        for nt in trees_list:
            m = self._build_estimator(task_type, {**params, "n_estimators": nt}, random_state=42)
            m.fit(X_tr, y_tr)
            tr_scores.append(m.score(X_tr, y_tr))
            va_scores.append(m.score(X_va, y_va))
        fig, ax = plt.subplots(figsize=(7.2, 3.6), dpi=220)
        ax.plot(trees_list, tr_scores, marker="o", color="#2563eb", linewidth=2.0, label="Training Score")
        ax.plot(trees_list, va_scores, marker="s", color="#dc2626", linewidth=2.0, label="Validation Score")
        ax.set_xlabel("Number of Trees (n_estimators)", fontsize=9.5, fontweight="bold")
        ax.set_ylabel("Accuracy" if task_type == "classification" else "R²", fontsize=9.5, fontweight="bold")
        ax.set_title(
            "Random Forest Overfitting Check: Train vs. Validation Curve", fontsize=10, fontweight="bold", loc="left"
        )
        ax.legend(frameon=False, fontsize=8.8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        plt.tight_layout()
        p = self.fig_dir / "rf_part1_curve.png"
        self._save_fig(fig, p)
        return p, "隨機森林樹數量學習曲線（過擬合檢核）", "觀察隨樹數量增加時 Training 與 Validation 曲線收斂情形。"


class GbdtMlAnalyzer(BaseSupervisedMlAnalyzer):
    METHOD_KEY = "gbdt_model"
    METHOD_TITLE = "Gradient Boosting (GBDT)"
    SUPPORTED_TASKS = ("classification", "regression")

    def _build_estimator(self, task_type: str, params: Dict[str, Any], random_state: int = 42):
        n_est = int(params.get("n_estimators", 100))
        lr = float(params.get("learning_rate", 0.06))
        md = int(params.get("max_depth", 3))
        if task_type == "classification":
            return GradientBoostingClassifier(
                n_estimators=n_est, learning_rate=lr, max_depth=md, random_state=random_state
            )
        return GradientBoostingRegressor(n_estimators=n_est, learning_rate=lr, max_depth=md, random_state=random_state)

    def _param_grid(self, task_type: str) -> Dict[str, List[Any]]:
        return {"est__n_estimators": [60, 120], "est__learning_rate": [0.03, 0.08], "est__max_depth": [2, 3]}

    @staticmethod
    def _safe_split(X_scaled, y, task_type: str, test_size: float = 0.25, random_state: int = 42):
        n = len(y)
        n_test = max(1, int(math.ceil(n * test_size)))
        n_train = n - n_test
        strat = None
        if task_type == "classification":
            uniq = np.unique(y)
            n_cls = len(uniq)
            if n_cls >= 2 and np.min(np.bincount(y)) >= 2 and n_test >= n_cls and n_train >= n_cls:
                strat = y
        return train_test_split(X_scaled, y, test_size=test_size, random_state=random_state, stratify=strat)

    def _render_part1_model_visual(self, X_scaled, y, feat_cols, task_type, params, class_names=None):
        X_tr, X_va, y_tr, y_va = self._safe_split(X_scaled, y, task_type, test_size=0.25, random_state=42)
        est = self._build_estimator(task_type, params, random_state=42)
        est.fit(X_tr, y_tr)
        tr_errs, va_errs = [], []
        if task_type == "classification":
            for p_tr, p_va in zip(est.staged_predict(X_tr), est.staged_predict(X_va)):
                tr_errs.append(1.0 - accuracy_score(y_tr, p_tr))
                va_errs.append(1.0 - accuracy_score(y_va, p_va))
            ylbl = "Classification Error (1 - Acc)"
        else:
            for p_tr, p_va in zip(est.staged_predict(X_tr), est.staged_predict(X_va)):
                tr_errs.append(math.sqrt(mean_squared_error(y_tr, p_tr)))
                va_errs.append(math.sqrt(mean_squared_error(y_va, p_va)))
            ylbl = "RMSE"
        iters = np.arange(1, len(tr_errs) + 1)
        fig, ax = plt.subplots(figsize=(7.2, 3.6), dpi=220)
        ax.plot(iters, tr_errs, color="#2563eb", linewidth=2.0, label="Training Error")
        ax.plot(iters, va_errs, color="#dc2626", linewidth=2.0, label="Validation Error")
        best_it = int(np.argmin(va_errs)) + 1
        ax.axvline(best_it, color="#059669", linestyle="--", linewidth=1.3, label=f"Best Val Iter = {best_it}")
        ax.set_xlabel("Boosting Iteration", fontsize=9.5, fontweight="bold")
        ax.set_ylabel(ylbl, fontsize=9.5, fontweight="bold")
        ax.set_title(
            "GBDT Training vs. Validation Error Curve (Overfitting Diagnostic)",
            fontsize=10,
            fontweight="bold",
            loc="left",
        )
        ax.legend(frameon=False, fontsize=8.8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        plt.tight_layout()
        p = self.fig_dir / "gbdt_part1_curve.png"
        self._save_fig(fig, p)
        return (
            p,
            "GBDT 迭代訓練與驗證誤差曲線（過擬合檢核）",
            f"追蹤每輪 Boosting 的 Training vs. Validation 誤差（最佳驗證迭代 = {best_it}）。",
        )


class MlpMlAnalyzer(BaseSupervisedMlAnalyzer):
    METHOD_KEY = "mlp_model"
    METHOD_TITLE = "MLP 多層感知器神經網路"
    SUPPORTED_TASKS = ("classification", "regression")

    def _build_estimator(self, task_type: str, params: Dict[str, Any], random_state: int = 42):
        hl = self._parse_hidden(params.get("hidden_layer_sizes", "64,32"))
        lr = float(params.get("learning_rate_init", 0.005))
        mi = int(params.get("max_iter", 200))
        if task_type == "classification":
            return MLPClassifier(hidden_layer_sizes=hl, learning_rate_init=lr, max_iter=mi, random_state=random_state)
        return MLPRegressor(hidden_layer_sizes=hl, learning_rate_init=lr, max_iter=mi, random_state=random_state)

    def _param_grid(self, task_type: str) -> Dict[str, List[Any]]:
        return {"est__hidden_layer_sizes": [(32,), (64, 32)], "est__learning_rate_init": [0.001, 0.01]}

    def _render_part1_model_visual(self, X_scaled, y, feat_cols, task_type, params, class_names=None):
        """Epoch-by-epoch Training vs. Validation error/score curve to diagnose neural net overfitting."""
        X_tr, X_va, y_tr, y_va = RandomForestMlAnalyzer._safe_split(X_scaled, y, task_type, test_size=0.25, random_state=42)
        hl = self._parse_hidden(params.get("hidden_layer_sizes", "64,32"))
        lr = float(params.get("learning_rate_init", 0.005))
        n_epochs = min(150, max(25, int(params.get("max_iter", 100))))
        if task_type == "classification":
            net = MLPClassifier(
                hidden_layer_sizes=hl, learning_rate_init=lr, max_iter=1, warm_start=True, random_state=42
            )
            classes = np.unique(y)
        else:
            net = MLPRegressor(
                hidden_layer_sizes=hl, learning_rate_init=lr, max_iter=1, warm_start=True, random_state=42
            )
        tr_loss, tr_err, va_err = [], [], []
        for ep in range(n_epochs):
            if task_type == "classification" and ep == 0:
                net.partial_fit(X_tr, y_tr, classes=classes)
            else:
                net.partial_fit(X_tr, y_tr)
            tr_loss.append(float(net.loss_))
            if task_type == "classification":
                tr_err.append(1.0 - accuracy_score(y_tr, net.predict(X_tr)))
                va_err.append(1.0 - accuracy_score(y_va, net.predict(X_va)))
            else:
                tr_err.append(math.sqrt(mean_squared_error(y_tr, net.predict(X_tr))))
                va_err.append(math.sqrt(mean_squared_error(y_va, net.predict(X_va))))

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.6), dpi=220)
        eps = np.arange(1, len(tr_loss) + 1)
        ax1.plot(eps, tr_loss, color="#7c3aed", linewidth=2.0)
        ax1.set_xlabel("Epoch", fontsize=9.5, fontweight="bold")
        ax1.set_ylabel("Training Loss", fontsize=9.5, fontweight="bold")
        ax1.set_title(f"A. MLP Training Loss (Hidden={hl})", fontsize=10, fontweight="bold", loc="left")
        ax1.spines["top"].set_visible(False)
        ax1.spines["right"].set_visible(False)

        ax2.plot(eps, tr_err, color="#2563eb", linewidth=2.0, label="Training Error")
        ax2.plot(eps, va_err, color="#dc2626", linewidth=2.0, label="Validation Error")
        best_ep = int(np.argmin(va_err)) + 1
        ax2.axvline(best_ep, color="#059669", linestyle="--", linewidth=1.3, label=f"Min Val Err (Ep {best_ep})")
        ax2.set_xlabel("Epoch", fontsize=9.5, fontweight="bold")
        ax2.set_ylabel("Error (1 - Acc)" if task_type == "classification" else "RMSE", fontsize=9.5, fontweight="bold")
        ax2.set_title("B. Overfitting Diagnostic (Train vs. Validation)", fontsize=10, fontweight="bold", loc="left")
        ax2.legend(frameon=False, fontsize=8.5)
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(False)
        plt.tight_layout()
        p = self.fig_dir / "mlp_part1_training_curve.png"
        self._save_fig(fig, p)
        return (
            p,
            "MLP 訓練過程誤差與過擬合檢核曲線 (Training vs. Validation)",
            f"共追蹤 {n_epochs} Epochs（隱藏層 {hl}）；最低驗證誤差落於第 {best_ep} Epoch，可直接判讀是否發生 Overfitting。",
        )


class SvmMlAnalyzer(BaseSupervisedMlAnalyzer):
    METHOD_KEY = "svm_model"
    METHOD_TITLE = "SVM / SVR 支援向量機"
    SUPPORTED_TASKS = ("classification", "regression")

    def _build_estimator(self, task_type: str, params: Dict[str, Any], random_state: int = 42):
        c_val = float(params.get("C", 1.0))
        kernel = str(params.get("kernel", "rbf"))
        if task_type == "classification":
            return SVC(C=c_val, kernel=kernel, probability=True, class_weight="balanced", random_state=random_state)
        return SVR(C=c_val, kernel=kernel)

    def _param_grid(self, task_type: str) -> Dict[str, List[Any]]:
        return {"est__C": [0.3, 1.0, 3.0], "est__kernel": ["rbf", "linear"]}

    def _render_part1_model_visual(self, X_scaled, y, feat_cols, task_type, params, class_names=None):
        """2D PCA projection showing SVM decision boundary + Support Vectors (or SVR tube)."""
        pca = PCA(n_components=min(2, X_scaled.shape[1]), random_state=42)
        X2 = pca.fit_transform(X_scaled)
        if X2.shape[1] == 1:
            X2 = np.column_stack([X2, np.zeros(len(X2))])
        fig, ax = plt.subplots(figsize=(7.2, 4.0), dpi=220)
        c_val = float(params.get("C", 1.0))
        kernel = str(params.get("kernel", "rbf"))
        if task_type == "classification":
            clf2 = SVC(C=c_val, kernel=kernel, class_weight="balanced", random_state=42).fit(X2, y)
            x_min, x_max = X2[:, 0].min() - 0.8, X2[:, 0].max() + 0.8
            y_min, y_max = X2[:, 1].min() - 0.8, X2[:, 1].max() + 0.8
            xx, yy = np.meshgrid(np.linspace(x_min, x_max, 120), np.linspace(y_min, y_max, 120))
            Z = clf2.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
            ax.contourf(xx, yy, Z, alpha=0.24, cmap="coolwarm")
            ax.scatter(X2[:, 0], X2[:, 1], c=y, cmap="coolwarm", s=42, edgecolor="#0f172a", linewidth=0.5)
            sv = clf2.support_vectors_
            ax.scatter(
                sv[:, 0],
                sv[:, 1],
                s=110,
                facecolors="none",
                edgecolors="#f59e0b",
                linewidths=1.8,
                label=f"Support Vectors (n={len(sv)})",
            )
            ax.set_xlabel("PCA Component 1", fontsize=9.5, fontweight="bold")
            ax.set_ylabel("PCA Component 2", fontsize=9.5, fontweight="bold")
            ax.set_title(
                f"SVM Decision Boundary & Support Vectors (kernel={kernel}, C={c_val})",
                fontsize=10,
                fontweight="bold",
                loc="left",
            )
            ax.legend(frameon=True, fontsize=8.5)
        else:
            x1 = X2[:, 0:1]
            reg2 = SVR(C=c_val, kernel=kernel).fit(x1, y)
            order = np.argsort(x1[:, 0])
            xs = x1[order, 0]
            yp = reg2.predict(x1[order])
            ax.scatter(x1[:, 0], y, color="#3C5488", alpha=0.7, s=36, label="Samples")
            ax.plot(xs, yp, color="#dc2626", linewidth=2.2, label="SVR Fit")
            ax.fill_between(
                xs,
                yp - reg2.epsilon,
                yp + reg2.epsilon,
                color="#fca5a5",
                alpha=0.25,
                label=f"ε-Tube (±{reg2.epsilon:.2f})",
            )
            ax.set_xlabel("PCA Component 1", fontsize=9.5, fontweight="bold")
            ax.set_ylabel("Target Y", fontsize=9.5, fontweight="bold")
            ax.set_title(
                f"SVR Margin Tube Visualization (kernel={kernel}, C={c_val})",
                fontsize=10,
                fontweight="bold",
                loc="left",
            )
            ax.legend(frameon=False, fontsize=8.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        plt.tight_layout()
        p = self.fig_dir / "svm_part1_boundary.png"
        self._save_fig(fig, p)
        return (
            p,
            "SVM 決策邊界與支援向量視覺化 (2D PCA 投影)",
            f"以 2D PCA 投影繪製 kernel={kernel}, C={c_val} 之決策超平面與支援向量（黃圈標示）。",
        )


class KnnMlAnalyzer(BaseSupervisedMlAnalyzer):
    METHOD_KEY = "knn_model"
    METHOD_TITLE = "K-Nearest Neighbors (KNN 最近鄰)"
    SUPPORTED_TASKS = ("classification", "regression")
    PART1_DIAG_IS_GRID_SWEEP = True

    def _build_estimator(self, task_type: str, params: Dict[str, Any], random_state: int = 42):
        k = max(1, int(params.get("n_neighbors", 5)))
        w = str(params.get("weights", "uniform"))
        if task_type == "classification":
            return KNeighborsClassifier(n_neighbors=k, weights=w)
        return KNeighborsRegressor(n_neighbors=k, weights=w)

    def _param_grid(self, task_type: str) -> Dict[str, List[Any]]:
        return {"est__n_neighbors": [3, 5, 7, 11], "est__weights": ["uniform", "distance"]}

    @staticmethod
    def _safe_split(X_scaled, y, task_type: str, test_size: float = 0.25, random_state: int = 42):
        n = len(y)
        n_test = max(1, int(math.ceil(n * test_size)))
        n_train = n - n_test
        strat = None
        if task_type == "classification":
            uniq = np.unique(y)
            n_cls = len(uniq)
            if n_cls >= 2 and np.min(np.bincount(y)) >= 2 and n_test >= n_cls and n_train >= n_cls:
                strat = y
        return train_test_split(X_scaled, y, test_size=test_size, random_state=random_state, stratify=strat)

    def _render_part1_model_visual(self, X_scaled, y, feat_cols, task_type, params, class_names=None):
        X_tr, X_va, y_tr, y_va = self._safe_split(X_scaled, y, task_type, test_size=0.25, random_state=42)
        max_k = min(15, max(3, len(X_tr) - 2))
        ks = [k for k in [1, 3, 5, 7, 9, 11, 13, 15] if k <= max_k]
        tr_s, va_s = [], []
        for k in ks:
            m = self._build_estimator(task_type, {**params, "n_neighbors": k})
            m.fit(X_tr, y_tr)
            tr_s.append(m.score(X_tr, y_tr))
            va_s.append(m.score(X_va, y_va))
        fig, ax = plt.subplots(figsize=(7.2, 3.6), dpi=220)
        ax.plot(ks, tr_s, marker="o", color="#2563eb", linewidth=2.0, label="Training Score")
        ax.plot(ks, va_s, marker="s", color="#dc2626", linewidth=2.0, label="Validation Score")
        ax.axvline(
            int(params.get("n_neighbors", 5)),
            color="#059669",
            linestyle="--",
            label=f"Selected K={params.get('n_neighbors', 5)}",
        )
        ax.set_xlabel("Number of Neighbors (K)", fontsize=9.5, fontweight="bold")
        ax.set_ylabel("Accuracy" if task_type == "classification" else "R²", fontsize=9.5, fontweight="bold")
        ax.set_title(
            "KNN K-Value Sensitivity Curve (Bias–Variance Tradeoff)", fontsize=10, fontweight="bold", loc="left"
        )
        ax.legend(frameon=False, fontsize=8.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        plt.tight_layout()
        p = self.fig_dir / "knn_part1_kcurve.png"
        self._save_fig(fig, p)
        return (
            p,
            "KNN 鄰居數 K 值敏感度曲線（偏差—變異權衡）",
            "比較 K=1..15 之 Training vs. Validation 分數，檢視 K 過小是否過擬合。",
        )


class NaiveBayesMlAnalyzer(BaseSupervisedMlAnalyzer):
    METHOD_KEY = "naive_bayes"
    METHOD_TITLE = "Naive Bayes 樸素貝氏分類器"
    SUPPORTED_TASKS = ("classification",)

    def _build_estimator(self, task_type: str, params: Dict[str, Any], random_state: int = 42):
        vs = float(params.get("var_smoothing", 1e-9))
        return GaussianNB(var_smoothing=vs)

    def _param_grid(self, task_type: str) -> Dict[str, List[Any]]:
        return {"est__var_smoothing": [1e-9, 1e-7, 1e-5, 1e-3]}

    def _render_part1_model_visual(self, X_scaled, y, feat_cols, task_type, params, class_names=None):
        nb = GaussianNB(var_smoothing=float(params.get("var_smoothing", 1e-9))).fit(X_scaled, y)
        # Pick top 2 features with highest between-class mean spread
        spread = np.std(nb.theta_, axis=0)
        top2 = np.argsort(spread)[::-1][: min(2, X_scaled.shape[1])]
        fig, axes = plt.subplots(1, len(top2), figsize=(10.2 if len(top2) == 2 else 6.0, 3.6), dpi=220)
        if len(top2) == 1:
            axes = [axes]
        palette = ["#2563eb", "#dc2626", "#059669", "#7c3aed", "#d97706"]
        xs = np.linspace(-3.2, 3.2, 200)
        for ax, fidx in zip(axes, top2):
            for ci, cname in enumerate(class_names or [str(i) for i in range(len(nb.classes_))]):
                mu = nb.theta_[ci, fidx]
                sd = math.sqrt(max(nb.var_[ci, fidx], 1e-6))
                ax.plot(
                    xs,
                    stats.norm.pdf(xs, mu, sd),
                    linewidth=2.0,
                    color=palette[ci % len(palette)],
                    label=f"{cname[:12]} (μ={mu:+.2f})",
                )
            ax.set_xlabel(f"{feat_cols[fidx][:22]} (z-score)", fontsize=9.2, fontweight="bold")
            ax.set_ylabel("Gaussian Likelihood", fontsize=9.2, fontweight="bold")
            ax.set_title(
                f"Class-Conditional Density: {feat_cols[fidx][:18]}", fontsize=9.8, fontweight="bold", loc="left"
            )
            ax.legend(frameon=False, fontsize=8)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
        plt.tight_layout()
        p = self.fig_dir / "nb_part1_gaussians.png"
        self._save_fig(fig, p)
        return p, "樸素貝氏各類別常態條件機率分佈圖", "呈現最具區辨力特徵在不同類別下的 Gaussian 似然分佈重疊程度。"


class DecisionTreeMlAnalyzer(BaseSupervisedMlAnalyzer):
    METHOD_KEY = "decision_tree"
    METHOD_TITLE = "Decision Tree 決策樹"
    SUPPORTED_TASKS = ("classification", "regression")

    def _build_estimator(self, task_type: str, params: Dict[str, Any], random_state: int = 42):
        md = int(params.get("max_depth", 4))
        if task_type == "classification":
            crit = str(params.get("criterion", "gini"))
            return DecisionTreeClassifier(
                max_depth=md,
                criterion=crit if crit in ("gini", "entropy") else "gini",
                class_weight="balanced",
                random_state=random_state,
            )
        return DecisionTreeRegressor(max_depth=md, random_state=random_state)

    def _param_grid(self, task_type: str) -> Dict[str, List[Any]]:
        return {"est__max_depth": [2, 3, 4, 6]}

    def _render_part1_model_visual(self, X_scaled, y, feat_cols, task_type, params, class_names=None):
        dt = self._build_estimator(
            task_type, {**params, "max_depth": min(3, int(params.get("max_depth", 3)))}, random_state=42
        )
        dt.fit(X_scaled, y)
        fig, ax = plt.subplots(figsize=(10.5, 4.4), dpi=220)
        plot_tree(
            dt,
            feature_names=[c[:14] for c in feat_cols],
            class_names=class_names,
            filled=True,
            rounded=True,
            fontsize=8,
            ax=ax,
        )
        ax.set_title("Decision Tree Split Rules Diagram (Depth ≤ 3 Preview)", fontsize=10.5, fontweight="bold")
        plt.tight_layout()
        p = self.fig_dir / "dt_part1_tree.png"
        self._save_fig(fig, p)
        return p, "決策樹分裂規則結構圖 (Decision Tree Diagram)", "直接視覺化特徵切分門檻、節點樣本數與預測葉節點。"


class LogisticRegressionMlAnalyzer(BaseSupervisedMlAnalyzer):
    METHOD_KEY = "logreg_l2"
    METHOD_TITLE = "L2 Logistic Regression 羅吉斯迴歸"
    SUPPORTED_TASKS = ("classification",)
    PART1_DIAG_IS_GRID_SWEEP = True

    def _build_estimator(self, task_type: str, params: Dict[str, Any], random_state: int = 42):
        c_val = float(params.get("C", 1.0))
        return LogisticRegression(C=c_val, max_iter=1000, class_weight="balanced", random_state=random_state)

    def _param_grid(self, task_type: str) -> Dict[str, List[Any]]:
        return {"est__C": [0.05, 0.2, 1.0, 5.0]}

    def _render_part1_model_visual(self, X_scaled, y, feat_cols, task_type, params, class_names=None):
        X_tr, X_va, y_tr, y_va = RandomForestMlAnalyzer._safe_split(X_scaled, y, "classification", test_size=0.25, random_state=42)
        cs = [0.01, 0.05, 0.2, 0.5, 1.0, 3.0, 10.0]
        tr_s, va_s = [], []
        for c in cs:
            m = LogisticRegression(C=c, max_iter=1000, class_weight="balanced", random_state=42).fit(X_tr, y_tr)
            tr_s.append(m.score(X_tr, y_tr))
            va_s.append(m.score(X_va, y_va))
        fig, ax = plt.subplots(figsize=(7.2, 3.6), dpi=220)
        ax.semilogx(cs, tr_s, marker="o", color="#2563eb", linewidth=2.0, label="Training Acc")
        ax.semilogx(cs, va_s, marker="s", color="#dc2626", linewidth=2.0, label="Validation Acc")
        ax.axvline(
            float(params.get("C", 1.0)), color="#059669", linestyle="--", label=f"Selected C={params.get('C', 1.0)}"
        )
        ax.set_xlabel("Regularization Strength C (log scale)", fontsize=9.5, fontweight="bold")
        ax.set_ylabel("Accuracy", fontsize=9.5, fontweight="bold")
        ax.set_title("L2 Logistic Regression Regularization Curve", fontsize=10, fontweight="bold", loc="left")
        ax.legend(frameon=False, fontsize=8.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        plt.tight_layout()
        p = self.fig_dir / "logreg_part1_regpath.png"
        self._save_fig(fig, p)
        return p, "L2 正則化強度 C 敏感度曲線", "觀察不同正則化參數 C 下的 Training vs. Validation 準確率。"


class RidgeLassoMlAnalyzer(BaseSupervisedMlAnalyzer):
    METHOD_KEY = "ridge_lasso"
    METHOD_TITLE = "Ridge L2 線性正則化迴歸"
    SUPPORTED_TASKS = ("regression",)

    def _build_estimator(self, task_type: str, params: Dict[str, Any], random_state: int = 42):
        alpha = float(params.get("alpha", 1.0))
        return Ridge(alpha=alpha)

    def _param_grid(self, task_type: str) -> Dict[str, List[Any]]:
        return {"est__alpha": [0.1, 1.0, 10.0, 50.0]}

    def _render_part1_model_visual(self, X_scaled, y, feat_cols, task_type, params, class_names=None):
        X_tr, X_va, y_tr, y_va = train_test_split(X_scaled, y, test_size=0.25, random_state=42)
        alphas = [0.05, 0.2, 1.0, 5.0, 20.0, 100.0]
        tr_s, va_s = [], []
        for a in alphas:
            m = Ridge(alpha=a).fit(X_tr, y_tr)
            tr_s.append(m.score(X_tr, y_tr))
            va_s.append(m.score(X_va, y_va))
        fig, ax = plt.subplots(figsize=(7.2, 3.6), dpi=220)
        ax.semilogx(alphas, tr_s, marker="o", color="#2563eb", linewidth=2.0, label="Training R²")
        ax.semilogx(alphas, va_s, marker="s", color="#dc2626", linewidth=2.0, label="Validation R²")
        ax.axvline(
            float(params.get("alpha", 1.0)),
            color="#059669",
            linestyle="--",
            label=f"Selected α={params.get('alpha', 1.0)}",
        )
        ax.set_xlabel("L2 Penalty α (log scale)", fontsize=9.5, fontweight="bold")
        ax.set_ylabel("R²", fontsize=9.5, fontweight="bold")
        ax.set_title("Ridge Regression Regularization Curve", fontsize=10, fontweight="bold", loc="left")
        ax.legend(frameon=False, fontsize=8.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        plt.tight_layout()
        p = self.fig_dir / "ridge_part1_regpath.png"
        self._save_fig(fig, p)
        return p, "Ridge L2 懲罰係數 α 學習曲線", "觀察不同懲罰強度 α 下的 Training vs. Validation R² 變化。"


# ========================== 2. UNSUPERVISED MODELS (4) ==========================


class KMeansClusterAnalyzer(BaseMlAnalyzer):
    METHOD_KEY = "kmeans_cluster"
    METHOD_TITLE = "K-Means 分群分析"
    PARADIGM = "unsupervised"
    SUPPORTED_TASKS = ("unsupervised",)

    def run(self, run_mode="full", ml_spec=None, ml_options=None, params=None) -> Dict[str, Any]:
        p = dict(params or {})
        k_sel = max(2, min(8, int(p.get("n_clusters", 3))))
        df, src_name, feat_cols = self._resolve_table_and_features(ml_spec)
        X = StandardScaler().fit_transform(
            SimpleImputer(strategy="median").fit_transform(df[feat_cols].apply(pd.to_numeric, errors="coerce").values)
        )
        if len(X) < k_sel + 2:
            raise RuntimeError("樣本數不足以進行分群。")

        # Part 1: Elbow Inertia + Silhouette Score
        ks = list(range(2, min(8, len(X) - 1) + 1))
        inertias, sils = [], []
        for k in ks:
            km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
            inertias.append(float(km.inertia_))
            sils.append(float(silhouette_score(X, km.labels_)))
        fig1, (ax1a, ax1b) = plt.subplots(1, 2, figsize=(10.2, 3.6), dpi=220)
        ax1a.plot(ks, inertias, marker="o", color="#2563eb", linewidth=2.0)
        ax1a.axvline(k_sel, color="#dc2626", linestyle="--", label=f"Selected K={k_sel}")
        ax1a.set_xlabel("K (Clusters)", fontsize=9.5, fontweight="bold")
        ax1a.set_ylabel("Inertia (SSE)", fontsize=9.5, fontweight="bold")
        ax1a.set_title("A. Elbow Method", fontsize=10, fontweight="bold", loc="left")
        ax1a.legend(frameon=False)
        ax1a.spines["top"].set_visible(False)
        ax1a.spines["right"].set_visible(False)
        ax1b.plot(ks, sils, marker="s", color="#059669", linewidth=2.0)
        ax1b.axvline(k_sel, color="#dc2626", linestyle="--")
        ax1b.set_xlabel("K (Clusters)", fontsize=9.5, fontweight="bold")
        ax1b.set_ylabel("Silhouette Score", fontsize=9.5, fontweight="bold")
        ax1b.set_title("B. Silhouette Score Profile", fontsize=10, fontweight="bold", loc="left")
        ax1b.spines["top"].set_visible(False)
        ax1b.spines["right"].set_visible(False)
        plt.tight_layout()
        p1_path = self.fig_dir / "kmeans_part1_elbow.png"
        self._save_fig(fig1, p1_path)

        km_final = KMeans(n_clusters=k_sel, n_init=10, random_state=42).fit(X)
        labels = km_final.labels_
        sil_v = float(silhouette_score(X, labels))
        rows = [
            {
                "群組 (Cluster)": f"Cluster {c}",
                "樣本數 n": str(int(np.sum(labels == c))),
                "佔比": f"{np.mean(labels == c) * 100:.1f}%",
                "輪廓係數 / 備註": f"Silhouette = {sil_v:.3f}",
            }
            for c in range(k_sel)
        ]

        # Part 3: 2D PCA Cluster Scatter + Centroids
        pca = PCA(n_components=min(2, X.shape[1]), random_state=42)
        X2 = pca.fit_transform(X)
        C2 = pca.transform(km_final.cluster_centers_)
        fig3, ax3 = plt.subplots(figsize=(7.2, 4.2), dpi=240)
        ax3.scatter(
            X2[:, 0],
            X2[:, 1] if X2.shape[1] > 1 else np.zeros(len(X2)),
            c=labels,
            cmap="tab10",
            s=48,
            alpha=0.82,
            edgecolor="#0f172a",
            linewidth=0.4,
        )
        ax3.scatter(
            C2[:, 0],
            C2[:, 1] if C2.shape[1] > 1 else np.zeros(len(C2)),
            marker="X",
            s=180,
            color="#dc2626",
            edgecolor="white",
            linewidth=1.2,
            label="Centroids",
        )
        ax3.set_xlabel("PC1", fontsize=9.5, fontweight="bold")
        ax3.set_ylabel("PC2", fontsize=9.5, fontweight="bold")
        ax3.set_title(
            f"K-Means Clusters in 2D PCA Space (K={k_sel}, Silhouette={sil_v:.3f})",
            fontsize=10.2,
            fontweight="bold",
            loc="left",
        )
        ax3.legend(frameon=False)
        ax3.spines["top"].set_visible(False)
        ax3.spines["right"].set_visible(False)
        plt.tight_layout()
        p3_path = self.fig_dir / "kmeans_part3_pca.png"
        self._save_fig(fig3, p3_path)

        apa = f"K-Means clustering (K = {k_sel}, {len(feat_cols)} standardized features from {src_name}, N = {len(X)}) yielded a Silhouette coefficient of {sil_v:.3f}."
        return {
            "ok": True,
            "methodKey": self.METHOD_KEY,
            "paradigm": "unsupervised",
            "runMode": run_mode,
            "title": f"🧩 {self.METHOD_TITLE}（K={k_sel} · {src_name}）",
            "part1": {
                "title": "手肘法 (Elbow) 與輪廓係數 (Silhouette) 最佳 K 診斷圖",
                "summary": f"無監督分群（無需標籤 Y），共納入 {len(feat_cols)} 項標準化特徵（N={len(X)}）。",
                "imageUrl": self._img_url(p1_path),
            },
            "part2": {
                "title": "各分群規模與聚類品質表",
                "columns": ["群組 (Cluster)", "樣本數 n", "佔比", "輪廓係數 / 備註"],
                "rows": rows,
            },
            "part3": {"title": "2D PCA 分群散佈圖與質心標記", "imageUrl": self._img_url(p3_path), "apaSentence": apa},
            "usedVariables": {"tableName": src_name, "ivs": feat_cols[:6]},
            "librarySource": "psychai.machine_learning.ml_analyzers.KMeansClusterAnalyzer",
        }


class HierarchicalClusterAnalyzer(BaseMlAnalyzer):
    METHOD_KEY = "hierarchical_cluster"
    METHOD_TITLE = "階層式分群 (Hierarchical Clustering)"
    PARADIGM = "unsupervised"
    SUPPORTED_TASKS = ("unsupervised",)

    def run(self, run_mode="full", ml_spec=None, ml_options=None, params=None) -> Dict[str, Any]:
        p = dict(params or {})
        k_sel = max(2, min(8, int(p.get("n_clusters", 3))))
        link_m = str(p.get("linkage", "ward"))
        df, src_name, feat_cols = self._resolve_table_and_features(ml_spec)
        X = StandardScaler().fit_transform(
            SimpleImputer(strategy="median").fit_transform(df[feat_cols].apply(pd.to_numeric, errors="coerce").values)
        )

        # Part 1: Dendrogram
        Z = linkage(X[: min(60, len(X))], method=link_m if link_m in ("ward", "complete", "average") else "ward")
        fig1, ax1 = plt.subplots(figsize=(8.4, 3.8), dpi=220)
        dendrogram(Z, truncate_mode="lastp", p=20, ax=ax1, color_threshold=None)
        ax1.set_xlabel("Clustered Samples (Truncated)", fontsize=9.5, fontweight="bold")
        ax1.set_ylabel("Linkage Distance", fontsize=9.5, fontweight="bold")
        ax1.set_title(
            f"Hierarchical Clustering Dendrogram (linkage={link_m})", fontsize=10, fontweight="bold", loc="left"
        )
        ax1.spines["top"].set_visible(False)
        ax1.spines["right"].set_visible(False)
        plt.tight_layout()
        p1_path = self.fig_dir / "hier_part1_dendro.png"
        self._save_fig(fig1, p1_path)

        agg = AgglomerativeClustering(
            n_clusters=k_sel, linkage=link_m if link_m in ("ward", "complete", "average") else "ward"
        )
        labels = agg.fit_predict(X)
        sil_v = float(silhouette_score(X, labels))
        rows = [
            {
                "階層群組": f"Cluster {c}",
                "樣本數 n": str(int(np.sum(labels == c))),
                "佔比": f"{np.mean(labels == c) * 100:.1f}%",
                "Silhouette": f"{sil_v:.3f}",
            }
            for c in range(k_sel)
        ]

        X2 = PCA(n_components=min(2, X.shape[1]), random_state=42).fit_transform(X)
        fig3, ax3 = plt.subplots(figsize=(7.2, 4.0), dpi=240)
        ax3.scatter(
            X2[:, 0],
            X2[:, 1] if X2.shape[1] > 1 else np.zeros(len(X2)),
            c=labels,
            cmap="Set2",
            s=50,
            edgecolor="#0f172a",
            linewidth=0.5,
        )
        ax3.set_xlabel("PC1", fontsize=9.5, fontweight="bold")
        ax3.set_ylabel("PC2", fontsize=9.5, fontweight="bold")
        ax3.set_title(
            f"Hierarchical Clusters (K={k_sel}, linkage={link_m}, Silhouette={sil_v:.3f})",
            fontsize=10,
            fontweight="bold",
            loc="left",
        )
        ax3.spines["top"].set_visible(False)
        ax3.spines["right"].set_visible(False)
        plt.tight_layout()
        p3_path = self.fig_dir / "hier_part3_pca.png"
        self._save_fig(fig3, p3_path)

        apa = f"Agglomerative hierarchical clustering ({link_m} linkage, K = {k_sel}, N = {len(X)}) achieved a Silhouette score of {sil_v:.3f}."
        return {
            "ok": True,
            "methodKey": self.METHOD_KEY,
            "paradigm": "unsupervised",
            "runMode": run_mode,
            "title": f"🌳 {self.METHOD_TITLE}（K={k_sel} · {src_name}）",
            "part1": {
                "title": "階層樹狀圖 (Dendrogram)",
                "summary": f"連結法：{link_m} ｜ 特徵數：{len(feat_cols)}（N={len(X)}）。",
                "imageUrl": self._img_url(p1_path),
            },
            "part2": {
                "title": "階層分群結果表",
                "columns": ["階層群組", "樣本數 n", "佔比", "Silhouette"],
                "rows": rows,
            },
            "part3": {"title": "2D PCA 階層分群視覺化", "imageUrl": self._img_url(p3_path), "apaSentence": apa},
            "usedVariables": {"tableName": src_name, "ivs": feat_cols[:6]},
            "librarySource": "psychai.machine_learning.ml_analyzers.HierarchicalClusterAnalyzer",
        }


class DbscanClusterAnalyzer(BaseMlAnalyzer):
    METHOD_KEY = "dbscan_cluster"
    METHOD_TITLE = "DBSCAN 密度分群與異常值偵測"
    PARADIGM = "unsupervised"
    SUPPORTED_TASKS = ("unsupervised",)

    def run(self, run_mode="full", ml_spec=None, ml_options=None, params=None) -> Dict[str, Any]:
        p = dict(params or {})
        eps = float(p.get("eps", 1.8))
        min_s = max(2, int(p.get("min_samples", 4)))
        df, src_name, feat_cols = self._resolve_table_and_features(ml_spec)
        X = StandardScaler().fit_transform(
            SimpleImputer(strategy="median").fit_transform(df[feat_cols].apply(pd.to_numeric, errors="coerce").values)
        )

        # Part 1: k-Distance Plot for choosing eps
        nbrs = NearestNeighbors(n_neighbors=min(min_s, len(X))).fit(X)
        dists, _ = nbrs.kneighbors(X)
        k_dist = np.sort(dists[:, -1])
        fig1, ax1 = plt.subplots(figsize=(7.2, 3.6), dpi=220)
        ax1.plot(np.arange(len(k_dist)), k_dist, color="#2563eb", linewidth=2.0)
        ax1.axhline(eps, color="#dc2626", linestyle="--", linewidth=1.6, label=f"Selected eps = {eps}")
        ax1.set_xlabel("Sorted Sample Index", fontsize=9.5, fontweight="bold")
        ax1.set_ylabel(f"{min_s}-NN Distance", fontsize=9.5, fontweight="bold")
        ax1.set_title("DBSCAN k-Distance Graph (ε Selection Diagnostic)", fontsize=10, fontweight="bold", loc="left")
        ax1.legend(frameon=False)
        ax1.spines["top"].set_visible(False)
        ax1.spines["right"].set_visible(False)
        plt.tight_layout()
        p1_path = self.fig_dir / "dbscan_part1_kdist.png"
        self._save_fig(fig1, p1_path)

        labels = DBSCAN(eps=eps, min_samples=min_s).fit_predict(X)
        uniq = sorted(set(labels.tolist()))
        rows = [
            {
                "群組": ("⚠️ 離群點 / Noise (-1)" if c == -1 else f"Density Cluster {c}"),
                "樣本數 n": str(int(np.sum(labels == c))),
                "佔比": f"{np.mean(labels == c) * 100:.1f}%",
            }
            for c in uniq
        ]

        X2 = PCA(n_components=min(2, X.shape[1]), random_state=42).fit_transform(X)
        fig3, ax3 = plt.subplots(figsize=(7.2, 4.0), dpi=240)
        for c in uniq:
            m = labels == c
            if c == -1:
                ax3.scatter(
                    X2[m, 0],
                    X2[m, 1] if X2.shape[1] > 1 else np.zeros(np.sum(m)),
                    marker="x",
                    color="#94a3b8",
                    s=45,
                    label="Noise / Outliers",
                )
            else:
                ax3.scatter(
                    X2[m, 0],
                    X2[m, 1] if X2.shape[1] > 1 else np.zeros(np.sum(m)),
                    s=52,
                    edgecolor="#0f172a",
                    linewidth=0.5,
                    label=f"Cluster {c}",
                )
        ax3.set_xlabel("PC1", fontsize=9.5, fontweight="bold")
        ax3.set_ylabel("PC2", fontsize=9.5, fontweight="bold")
        ax3.set_title(
            f"DBSCAN Density Clusters & Outliers (eps={eps}, min_samples={min_s})",
            fontsize=10,
            fontweight="bold",
            loc="left",
        )
        ax3.legend(frameon=False, fontsize=8.5)
        ax3.spines["top"].set_visible(False)
        ax3.spines["right"].set_visible(False)
        plt.tight_layout()
        p3_path = self.fig_dir / "dbscan_part3_pca.png"
        self._save_fig(fig3, p3_path)

        n_clusters = len([c for c in uniq if c != -1])
        n_noise = int(np.sum(labels == -1))
        apa = f"DBSCAN density clustering (eps = {eps}, min_samples = {min_s}, N = {len(X)}) identified {n_clusters} core cluster(s) and flagged {n_noise} outlier sample(s)."
        return {
            "ok": True,
            "methodKey": self.METHOD_KEY,
            "paradigm": "unsupervised",
            "runMode": run_mode,
            "title": f"🫧 {self.METHOD_TITLE}（eps={eps} · {src_name}）",
            "part1": {
                "title": "k-Distance 距離曲線（半徑 ε 診斷）",
                "summary": f"eps={eps}, min_samples={min_s} ｜ 偵測出 {n_clusters} 個密度群與 {n_noise} 個離群點。",
                "imageUrl": self._img_url(p1_path),
            },
            "part2": {"title": "密度群組與離群點統計表", "columns": ["群組", "樣本數 n", "佔比"], "rows": rows},
            "part3": {"title": "2D PCA 密度分群與異常值圖", "imageUrl": self._img_url(p3_path), "apaSentence": apa},
            "usedVariables": {"tableName": src_name, "ivs": feat_cols[:6]},
            "librarySource": "psychai.machine_learning.ml_analyzers.DbscanClusterAnalyzer",
        }


class PcaReduceAnalyzer(BaseMlAnalyzer):
    METHOD_KEY = "pca_reduce"
    METHOD_TITLE = "PCA 主成分降維與特徵投影"
    PARADIGM = "unsupervised"
    SUPPORTED_TASKS = ("unsupervised",)

    def run(self, run_mode="full", ml_spec=None, ml_options=None, params=None) -> Dict[str, Any]:
        p = dict(params or {})
        df, src_name, feat_cols = self._resolve_table_and_features(ml_spec)
        X = StandardScaler().fit_transform(
            SimpleImputer(strategy="median").fit_transform(df[feat_cols].apply(pd.to_numeric, errors="coerce").values)
        )
        n_comp = max(2, min(int(p.get("n_components", 3)), X.shape[1], len(X) - 1))
        pca_full = PCA(n_components=min(len(feat_cols), len(X) - 1), random_state=42).fit(X)
        evr = pca_full.explained_variance_ratio_ * 100.0
        cum = np.cumsum(evr)

        fig1, ax1 = plt.subplots(figsize=(7.2, 3.6), dpi=220)
        xs = np.arange(1, len(evr) + 1)
        ax1.bar(xs, evr, color="#93c5fd", edgecolor="#1d4ed8", label="Individual %")
        ax1.plot(xs, cum, marker="o", color="#dc2626", linewidth=2.0, label="Cumulative %")
        ax1.axhline(80, color="#059669", linestyle="--", linewidth=1.2, label="80% Threshold")
        ax1.set_xlabel("Principal Component", fontsize=9.5, fontweight="bold")
        ax1.set_ylabel("Variance Explained (%)", fontsize=9.5, fontweight="bold")
        ax1.set_title("PCA Scree & Cumulative Variance Explained", fontsize=10, fontweight="bold", loc="left")
        ax1.legend(frameon=False, fontsize=8.5)
        ax1.spines["top"].set_visible(False)
        ax1.spines["right"].set_visible(False)
        plt.tight_layout()
        p1_path = self.fig_dir / "pca_part1_scree.png"
        self._save_fig(fig1, p1_path)

        rows = [
            {
                "主成分": f"PC{i+1}",
                "解釋變異 (%)": f"{evr[i]:.2f}%",
                "累計變異 (%)": f"{cum[i]:.2f}%",
                "主要貢獻特徵": feat_cols[int(np.argmax(np.abs(pca_full.components_[i])))],
            }
            for i in range(n_comp)
        ]

        X2 = pca_full.transform(X)[:, :2]
        fig3, ax3 = plt.subplots(figsize=(7.4, 4.4), dpi=240)
        from psychai.data.data_preparation.preprocess_analyzers import BasePreprocessAnalyzer
        tgt_c = (ml_spec or {}).get("targetCol") if isinstance(ml_spec, dict) else None
        grp_labels, grp_title = BasePreprocessAnalyzer._resolve_plot_groups(df, X2, tgt_c, feat_cols)
        palette = ["#2563eb", "#dc2626", "#059669", "#7c3aed", "#d97706", "#0891b2", "#be185d", "#334155"]
        for gi, g in enumerate(list(dict.fromkeys(grp_labels))[:8]):
            mask = grp_labels == g
            ax3.scatter(X2[mask, 0], X2[mask, 1], color=palette[gi % len(palette)], alpha=0.78, s=44, label=str(g)[:18])
        ax3.legend(frameon=False, fontsize=8.2, title=grp_title)
        scale = max(np.max(np.abs(X2)), 1.0) * 0.75
        for i, cname in enumerate(feat_cols[:8]):
            vx, vy = pca_full.components_[0, i] * scale, pca_full.components_[1, i] * scale
            ax3.arrow(0, 0, vx, vy, color="#dc2626", alpha=0.75, head_width=0.12)
            ax3.text(vx * 1.12, vy * 1.12, cname[:14], fontsize=8.2, color="#991b1b", fontweight="bold")
        ax3.axhline(0, color="#cbd5e1", linewidth=0.8)
        ax3.axvline(0, color="#cbd5e1", linewidth=0.8)
        ax3.set_xlabel(f"PC1 ({evr[0]:.1f}%)", fontsize=9.5, fontweight="bold")
        ax3.set_ylabel(f"PC2 ({evr[1]:.1f}%)", fontsize=9.5, fontweight="bold")
        ax3.set_title("PCA Biplot (Samples & Feature Loading Vectors)", fontsize=10, fontweight="bold", loc="left")
        ax3.spines["top"].set_visible(False)
        ax3.spines["right"].set_visible(False)
        plt.tight_layout()
        p3_path = self.fig_dir / "pca_part3_biplot.png"
        self._save_fig(fig3, p3_path)

        apa = f"Principal Component Analysis ({len(feat_cols)} features from {src_name}, N = {len(X)}) showed that the first {n_comp} components accounted for {cum[n_comp - 1]:.1f}% of total variance (PC1 = {evr[0]:.1f}%, PC2 = {evr[1]:.1f}%)."
        return {
            "ok": True,
            "methodKey": self.METHOD_KEY,
            "paradigm": "unsupervised",
            "runMode": run_mode,
            "title": f"🧭 {self.METHOD_TITLE}（{src_name}）",
            "part1": {
                "title": "主成分解釋變異陡坡圖 (Scree Plot)",
                "summary": f"前 {n_comp} 主成分累計解釋 {cum[n_comp - 1]:.1f}% 變異。",
                "imageUrl": self._img_url(p1_path),
            },
            "part2": {
                "title": "各主成分變異貢獻與代表特徵表",
                "columns": ["主成分", "解釋變異 (%)", "累計變異 (%)", "主要貢獻特徵"],
                "rows": rows,
            },
            "part3": {"title": "2D PCA 雙標圖 (Biplot)", "imageUrl": self._img_url(p3_path), "apaSentence": apa},
            "usedVariables": {"tableName": src_name, "ivs": feat_cols[:6]},
            "librarySource": "psychai.machine_learning.ml_analyzers.PcaReduceAnalyzer",
        }


# ========================== 3. REINFORCEMENT LEARNING (2) ==========================


class QLearningRlAnalyzer(BaseMlAnalyzer):
    """Tabular Q-Learning cognitive decision-making simulation with Reward & TD-Error learning curves."""

    METHOD_KEY = "q_learning"
    METHOD_TITLE = "Q-Learning 強化學習決策模擬"
    PARADIGM = "rl"
    SUPPORTED_TASKS = ("rl",)

    def run(self, run_mode="full", ml_spec=None, ml_options=None, params=None) -> Dict[str, Any]:
        p = dict(params or {})
        alpha = float(p.get("alpha", 0.15))
        gamma = float(p.get("gamma", 0.90))
        eps = float(p.get("epsilon", 0.15))
        episodes = 120 if run_mode == "pilot" else max(150, min(2000, int(p.get("episodes", 400))))

        rng = np.random.default_rng(42)
        n_states, n_actions = 4, 4  # 4 affective states x 4 response policies
        # Reward structure (stochastic psychological feedback environment)
        true_reward = np.array(
            [
                [1.0, 0.2, 0.0, -0.2],
                [0.1, 1.0, 0.3, -0.1],
                [-0.1, 0.2, 1.0, 0.1],
                [-0.2, 0.0, 0.2, 1.0],
            ],
            dtype=float,
        )
        Q = np.zeros((n_states, n_actions), dtype=float)
        ep_rewards, ep_td = [], []
        for ep in range(episodes):
            s = int(rng.integers(0, n_states))
            tot_r, td_sum = 0.0, 0.0
            for _ in range(8):
                a = int(rng.integers(0, n_actions)) if rng.random() < eps else int(np.argmax(Q[s]))
                r = float(true_reward[s, a] + rng.normal(0, 0.25))
                s_next = int(rng.integers(0, n_states))
                td_err = r + gamma * float(np.max(Q[s_next])) - Q[s, a]
                Q[s, a] += alpha * td_err
                tot_r += r
                td_sum += abs(td_err)
                s = s_next
            ep_rewards.append(tot_r)
            ep_td.append(td_sum / 8.0)

        win = max(5, episodes // 20)
        smooth_r = pd.Series(ep_rewards).rolling(win, min_periods=1).mean().values
        smooth_td = pd.Series(ep_td).rolling(win, min_periods=1).mean().values

        fig1, (ax1a, ax1b) = plt.subplots(1, 2, figsize=(10.4, 3.6), dpi=220)
        ax1a.plot(smooth_r, color="#2563eb", linewidth=2.0)
        ax1a.set_xlabel("Episode", fontsize=9.5, fontweight="bold")
        ax1a.set_ylabel("Smoothed Episode Reward", fontsize=9.5, fontweight="bold")
        ax1a.set_title(
            f"A. Q-Learning Reward Curve (α={alpha}, γ={gamma}, ε={eps})", fontsize=9.8, fontweight="bold", loc="left"
        )
        ax1a.spines["top"].set_visible(False)
        ax1a.spines["right"].set_visible(False)
        ax1b.plot(smooth_td, color="#dc2626", linewidth=2.0)
        ax1b.set_xlabel("Episode", fontsize=9.5, fontweight="bold")
        ax1b.set_ylabel("Mean |TD Error|", fontsize=9.5, fontweight="bold")
        ax1b.set_title("B. TD-Error Convergence Curve", fontsize=9.8, fontweight="bold", loc="left")
        ax1b.spines["top"].set_visible(False)
        ax1b.spines["right"].set_visible(False)
        plt.tight_layout()
        p1_path = self.fig_dir / "rl_q_part1_curve.png"
        self._save_fig(fig1, p1_path)

        rows = [
            {
                "狀態 (State)": f"State {s+1}",
                "最佳策略動作": f"Action {int(np.argmax(Q[s])) + 1}",
                "最高 Q 值": f"{float(np.max(Q[s])):.3f}",
                "次佳 Q 差距": f"{float(np.sort(Q[s])[-1] - np.sort(Q[s])[-2]):.3f}",
            }
            for s in range(n_states)
        ]

        fig3, ax3 = plt.subplots(figsize=(6.4, 4.0), dpi=240)
        im = ax3.imshow(Q, cmap="YlGnBu")
        ax3.set_xticks(range(n_actions))
        ax3.set_yticks(range(n_states))
        ax3.set_xticklabels([f"Act {a+1}" for a in range(n_actions)], fontsize=9, fontweight="bold")
        ax3.set_yticklabels([f"State {s+1}" for s in range(n_states)], fontsize=9, fontweight="bold")
        for i in range(n_states):
            for j in range(n_actions):
                ax3.text(
                    j,
                    i,
                    f"{Q[i, j]:.2f}",
                    ha="center",
                    va="center",
                    fontsize=9.5,
                    fontweight="bold",
                    color="white" if Q[i, j] > np.mean(Q) else "#0f172a",
                )
        fig3.colorbar(im, ax=ax3, fraction=0.046, pad=0.04, label="Learned Q(s, a)")
        ax3.set_title("Learned Q-Table Policy Heatmap", fontsize=10.5, fontweight="bold", loc="left")
        plt.tight_layout()
        p3_path = self.fig_dir / "rl_q_part3_qtable.png"
        self._save_fig(fig3, p3_path)

        apa = f"Tabular Q-Learning (α = {alpha}, γ = {gamma}, ε = {eps}, {episodes} episodes) converged from mean episode reward {float(np.mean(ep_rewards[:20])):.2f} to {float(np.mean(ep_rewards[-20:])):.2f}."
        return {
            "ok": True,
            "methodKey": self.METHOD_KEY,
            "paradigm": "rl",
            "runMode": run_mode,
            "title": f"🕹️ {self.METHOD_TITLE}（{episodes} 回合）",
            "part1": {
                "title": "強化學習回合獎勵與 TD-Error 收斂曲線",
                "summary": f"學習率 α={alpha}、折扣因子 γ={gamma}、探索率 ε={eps}、回合數={episodes}。",
                "imageUrl": self._img_url(p1_path),
            },
            "part2": {
                "title": "收斂後各狀態最佳策略與 Q 值表",
                "columns": ["狀態 (State)", "最佳策略動作", "最高 Q 值", "次佳 Q 差距"],
                "rows": rows,
            },
            "part3": {"title": "Q-Table 狀態—動作價值熱圖", "imageUrl": self._img_url(p3_path), "apaSentence": apa},
            "librarySource": "psychai.machine_learning.ml_analyzers.QLearningRlAnalyzer",
        }


class BanditRlAnalyzer(BaseMlAnalyzer):
    """Multi-Armed Bandit (epsilon-Greedy vs UCB1) Exploration-Exploitation Modeling."""

    METHOD_KEY = "multi_armed_bandit"
    METHOD_TITLE = "Multi-Armed Bandit 探索—利用決策模型"
    PARADIGM = "rl"
    SUPPORTED_TASKS = ("rl",)

    def run(self, run_mode="full", ml_spec=None, ml_options=None, params=None) -> Dict[str, Any]:
        p = dict(params or {})
        eps = float(p.get("epsilon", 0.10))
        n_arms = max(2, min(8, int(p.get("n_arms", 4))))
        steps = 150 if run_mode == "pilot" else max(200, min(3000, int(p.get("episodes", 500))))
        rng = np.random.default_rng(42)
        true_means = np.linspace(0.25, 0.85, n_arms)

        def _sim(strategy: str):
            q = np.zeros(n_arms)
            n_c = np.zeros(n_arms)
            rewards, regrets = [], []
            opt = float(np.max(true_means))
            for t in range(1, steps + 1):
                if strategy == "ucb1":
                    a = int(np.argmin(n_c)) if np.any(n_c == 0) else int(np.argmax(q + np.sqrt(2.0 * np.log(t) / n_c)))
                else:
                    a = int(rng.integers(0, n_arms)) if rng.random() < eps else int(np.argmax(q))
                r = 1.0 if rng.random() < true_means[a] else 0.0
                n_c[a] += 1
                q[a] += (r - q[a]) / n_c[a]
                rewards.append(r)
                regrets.append(opt - true_means[a])
            return np.cumsum(rewards), np.cumsum(regrets), q, n_c

        r_eg, reg_eg, q_eg, c_eg = _sim("eg")
        r_ucb, reg_ucb, q_ucb, c_ucb = _sim("ucb1")

        fig1, (ax1a, ax1b) = plt.subplots(1, 2, figsize=(10.4, 3.6), dpi=220)
        ax1a.plot(r_eg, color="#2563eb", linewidth=2.0, label=f"ε-Greedy (ε={eps})")
        ax1a.plot(r_ucb, color="#059669", linewidth=2.0, label="UCB1")
        ax1a.set_xlabel("Trial", fontsize=9.5, fontweight="bold")
        ax1a.set_ylabel("Cumulative Reward", fontsize=9.5, fontweight="bold")
        ax1a.set_title("A. Cumulative Reward Curve", fontsize=10, fontweight="bold", loc="left")
        ax1a.legend(frameon=False)
        ax1a.spines["top"].set_visible(False)
        ax1a.spines["right"].set_visible(False)
        ax1b.plot(reg_eg, color="#2563eb", linewidth=2.0, label="ε-Greedy")
        ax1b.plot(reg_ucb, color="#059669", linewidth=2.0, label="UCB1")
        ax1b.set_xlabel("Trial", fontsize=9.5, fontweight="bold")
        ax1b.set_ylabel("Cumulative Regret", fontsize=9.5, fontweight="bold")
        ax1b.set_title("B. Cumulative Regret (Lower is Better)", fontsize=10, fontweight="bold", loc="left")
        ax1b.legend(frameon=False)
        ax1b.spines["top"].set_visible(False)
        ax1b.spines["right"].set_visible(False)
        plt.tight_layout()
        p1_path = self.fig_dir / "rl_bandit_part1_curve.png"
        self._save_fig(fig1, p1_path)

        rows = [
            {
                "選項臂 (Arm)": f"Arm {i+1} (True p={true_means[i]:.2f})",
                "ε-Greedy 估計 / 次數": f"{q_eg[i]:.3f} ({int(c_eg[i])} 次)",
                "UCB1 估計 / 次數": f"{q_ucb[i]:.3f} ({int(c_ucb[i])} 次)",
            }
            for i in range(n_arms)
        ]

        fig3, ax3 = plt.subplots(figsize=(7.2, 3.8), dpi=240)
        xs = np.arange(n_arms)
        ax3.bar(xs - 0.18, c_eg, width=0.35, color="#3b82f6", label=f"ε-Greedy (ε={eps})")
        ax3.bar(xs + 0.18, c_ucb, width=0.35, color="#10b981", label="UCB1")
        ax3.set_xticks(xs)
        ax3.set_xticklabels(
            [f"Arm {i+1}\n(p={true_means[i]:.2f})" for i in range(n_arms)], fontsize=9, fontweight="bold"
        )
        ax3.set_ylabel("Selection Count", fontsize=9.5, fontweight="bold")
        ax3.set_title("Exploration–Exploitation Arm Allocation", fontsize=10.2, fontweight="bold", loc="left")
        ax3.legend(frameon=False)
        ax3.spines["top"].set_visible(False)
        ax3.spines["right"].set_visible(False)
        plt.tight_layout()
        p3_path = self.fig_dir / "rl_bandit_part3_arms.png"
        self._save_fig(fig3, p3_path)

        apa = f"In a {n_arms}-armed bandit task ({steps} trials), UCB1 achieved cumulative reward {r_ucb[-1]:.1f} (regret = {reg_ucb[-1]:.2f}) compared to ε-Greedy (ε = {eps}) reward {r_eg[-1]:.1f} (regret = {reg_eg[-1]:.2f})."
        return {
            "ok": True,
            "methodKey": self.METHOD_KEY,
            "paradigm": "rl",
            "runMode": run_mode,
            "title": f"🎰 {self.METHOD_TITLE}（{n_arms} 臂 · {steps} 試次）",
            "part1": {
                "title": "累計獎勵與累計遺憾 (Regret) 學習曲線",
                "summary": f"比較 ε-Greedy (ε={eps}) 與 UCB1 在 {steps} 次決策試次之探索—利用效能。",
                "imageUrl": self._img_url(p1_path),
            },
            "part2": {
                "title": "各選項臂價值估計與選擇次數表",
                "columns": ["選項臂 (Arm)", "ε-Greedy 估計 / 次數", "UCB1 估計 / 次數"],
                "rows": rows,
            },
            "part3": {"title": "各選項臂探索—利用分配對照圖", "imageUrl": self._img_url(p3_path), "apaSentence": apa},
            "librarySource": "psychai.machine_learning.ml_analyzers.BanditRlAnalyzer",
        }


PSYCHAI_ML_REGISTRY = {
    # Supervised (9)
    "rf_model": RandomForestMlAnalyzer,
    "gbdt_model": GbdtMlAnalyzer,
    "logreg_l2": LogisticRegressionMlAnalyzer,
    "ridge_lasso": RidgeLassoMlAnalyzer,
    "svm_model": SvmMlAnalyzer,
    "mlp_model": MlpMlAnalyzer,
    "knn_model": KnnMlAnalyzer,
    "naive_bayes": NaiveBayesMlAnalyzer,
    "decision_tree": DecisionTreeMlAnalyzer,
    # Unsupervised (4)
    "kmeans_cluster": KMeansClusterAnalyzer,
    "hierarchical_cluster": HierarchicalClusterAnalyzer,
    "dbscan_cluster": DbscanClusterAnalyzer,
    "pca_reduce": PcaReduceAnalyzer,
    # Reinforcement Learning (2)
    "q_learning": QLearningRlAnalyzer,
    "multi_armed_bandit": BanditRlAnalyzer,
}


def get_psychai_ml_analyzer(
    method_key: str,
    project_id: str,
    data_roots: List[Path],
    output_dir: Path,
) -> BaseMlAnalyzer:
    cls = PSYCHAI_ML_REGISTRY.get(method_key)
    if cls is None:
        raise ValueError(f"不支援的機器學習模型：{method_key}")
    return cls(project_id=project_id, data_roots=data_roots, output_dir=output_dir)


def create_quadrant_target_column(
    table_path: Path,
    dim_a: str,
    dim_b: str,
    new_col_name: str = "quadrant_4class",
    split_method: str = "median_gt",  # median_gt | median_ge | mean_gt
    labels: Optional[Dict[str, str]] = None,
    output_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Create a 2x2 median/mean-split 4-class target column from two continuous dimensions.

    Quadrants:
      - high_high (A high, B high): e.g. Moral_Elevation
      - high_low  (A high, B low):  e.g. Sympathy
      - low_high  (A low,  B high): e.g. Inspired
      - low_low   (A low,  B low):  e.g. Control
    """
    p = Path(table_path)
    if not p.exists():
        raise FileNotFoundError(f"找不到資料表：{table_path}")
    df = pd.read_csv(p)
    if dim_a not in df.columns or dim_b not in df.columns:
        raise ValueError(f"資料表缺少指定欄位：{dim_a} 或 {dim_b}")
    if dim_a == dim_b:
        raise ValueError("維度 A 與維度 B 不可為同一個欄位。")

    sa = pd.to_numeric(df[dim_a], errors="coerce")
    sb = pd.to_numeric(df[dim_b], errors="coerce")
    if sa.dropna().empty or sb.dropna().empty:
        raise ValueError("指定欄位無有效數值。")

    if split_method == "mean_gt":
        cut_a, cut_b = float(sa.mean()), float(sb.mean())
        ha, hb = sa > cut_a, sb > cut_b
        rule_desc = f"Mean > ({cut_a:.3f}, {cut_b:.3f})"
    elif split_method == "median_ge":
        cut_a, cut_b = float(sa.median()), float(sb.median())
        ha, hb = sa >= cut_a, sb >= cut_b
        rule_desc = f"Median >= ({cut_a:.3f}, {cut_b:.3f})"
    else:
        cut_a, cut_b = float(sa.median()), float(sb.median())
        ha, hb = sa > cut_a, sb > cut_b
        rule_desc = f"Median > ({cut_a:.3f}, {cut_b:.3f})"

    lbl = {
        "high_high": "Moral_Elevation",
        "high_low": "Sympathy",
        "low_high": "Inspired",
        "low_low": "Control",
    }
    if isinstance(labels, dict):
        for k in lbl:
            if str(labels.get(k) or "").strip():
                lbl[k] = str(labels[k]).strip()

    out_vals = []
    for va, vb, a_hi, b_hi in zip(sa.isna(), sb.isna(), ha, hb):
        if va or vb:
            out_vals.append(np.nan)
        elif a_hi and b_hi:
            out_vals.append(lbl["high_high"])
        elif a_hi and not b_hi:
            out_vals.append(lbl["high_low"])
        elif (not a_hi) and b_hi:
            out_vals.append(lbl["low_high"])
        else:
            out_vals.append(lbl["low_low"])

    col_clean = str(new_col_name or "quadrant_4class").strip().replace(" ", "_")
    df[col_clean] = out_vals

    # Always save to a dedicated derived CSV under output_dir/data/stats/ so auto-merging never overwrites it!
    save_dir = (Path(output_dir) / "data" / "stats") if output_dir else p.parent
    save_dir.mkdir(parents=True, exist_ok=True)
    base_stem = p.stem.split("_with_")[0]
    out_path = save_dir / f"{base_stem}_with_{col_clean}.csv"
    df.to_csv(out_path, index=False, encoding="utf-8-sig")

    counts = pd.Series(out_vals).dropna().value_counts().to_dict()
    return {
        "ok": True,
        "tablePath": str(out_path.resolve()),
        "tableName": out_path.name,
        "newCol": col_clean,
        "dimA": dim_a,
        "dimB": dim_b,
        "cutA": cut_a,
        "cutB": cut_b,
        "ruleDesc": rule_desc,
        "counts": {str(k): int(v) for k, v in counts.items()},
        "excludedSourceCols": [dim_a, dim_b],
    }
