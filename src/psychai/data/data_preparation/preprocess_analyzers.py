# Copyright (c) 2026 Ivan Liu.
# Licensed under the GNU Affero General Public License v3.0 (AGPL-3.0).
"""Reusable Strict-OOP Data Preprocessing, Dimensionality Reduction & Feature Engineering Analyzers.

Organized into 3 data-science stages:
  (1) Standard Data Cleaning & Scaling:
      - missing_impute:    Missing-value audit & Mean/Median/KNN imputation
      - outlier_winsorize: IQR / Z-score outlier detection & winsorization
      - scaling_transform: Z-score / Min-Max / Robust scaling & Yeo-Johnson skewness correction
      - encode_balance:    Categorical encoding & target class-imbalance diagnostics
  (2) Dimensionality Reduction:
      - pca_dr:            PCA scree plot, cumulative variance & 2D projection
      - tsne_dr:           t-SNE nonlinear manifold 2D embedding
      - lda_dr:            Supervised Linear Discriminant Analysis (LDA) projection
  (3) Feature Engineering:
      - poly_interaction:  Degree-2 polynomial & pairwise interaction features
      - feature_selection: VIF collinearity audit + Mutual Info / RF importance Top-K selection
      - aggregate_ratio:   Standardized composite, dispersion & ratio features
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression
from sklearn.impute import KNNImputer
from sklearn.manifold import TSNE
from sklearn.preprocessing import MinMaxScaler, PolynomialFeatures, PowerTransformer, RobustScaler, StandardScaler

from psychai.statistics.stats_analyzers import BaseStatsAnalyzer


class BasePreprocessAnalyzer(BaseStatsAnalyzer):
    """Base class for Stage 4 Data Preprocessing, Dimensionality Reduction & Feature Engineering."""

    CATEGORY = "cleaning"

    def __init__(self, project_id: str, data_roots: List[Path], output_dir: Path) -> None:
        super().__init__(project_id=project_id, data_roots=data_roots, output_dir=output_dir)
        self.fig_dir = self.output_dir / "figures" / "preprocess"
        self.data_dir = self.output_dir / "data" / "preprocess"
        self.fig_dir.mkdir(parents=True, exist_ok=True)
        self.data_dir.mkdir(parents=True, exist_ok=True)

    def _load_target_table(
        self, variable_spec: Optional[Dict[str, Any]] = None
    ) -> Tuple[pd.DataFrame, str, List[str], Optional[str]]:
        """Load user-selected table/features/target or auto-discover the primary tabular dataset."""
        spec = variable_spec if isinstance(variable_spec, dict) else {}
        explicit_path = str(spec.get("tablePath") or "").strip()
        explicit_cols = [str(c) for c in (spec.get("featureCols") or []) if str(c).strip()]
        target_col = str(spec.get("targetCol") or "").strip() or None
        skip = {"pid", "participant_id", "subject_id", "id", "export_row", "unnamed: 0", "fold", "split"}

        df: Optional[pd.DataFrame] = None
        src_name = ""

        if explicit_path:
            fp = Path(explicit_path)
            if fp.exists() and fp.is_file():
                try:
                    df = pd.read_excel(fp) if fp.suffix.lower() in (".xlsx", ".xls") else pd.read_csv(fp)
                    src_name = fp.name
                except Exception:
                    df = None

        if df is None:
            csvs = self._discover_csvs()
            for fp in csvs:
                try:
                    cand = pd.read_csv(fp)
                except Exception:
                    continue
                if len(cand) >= 8 and len(cand.columns) >= 2:
                    df = cand
                    src_name = fp.name
                    break

        if df is None:
            df, src_name, _ = self._load_primary_numeric_table()

        all_num = [
            str(c)
            for c in df.columns
            if str(c).strip().lower() not in skip
            and not str(c).lower().startswith("unnamed")
            and pd.api.types.is_numeric_dtype(df[c])
            and df[c].dropna().nunique() >= 2
        ]
        if explicit_cols:
            feat_cols = [c for c in explicit_cols if c in df.columns and pd.api.types.is_numeric_dtype(df[c])]
            if not feat_cols:
                feat_cols = all_num[:12]
        else:
            feat_cols = all_num[:12]

        if target_col and target_col not in df.columns:
            target_col = None
        if target_col and target_col in feat_cols and len(feat_cols) > 2:
            feat_cols = [c for c in feat_cols if c != target_col]

        return df, src_name, feat_cols, target_col

    def _save_processed_csv(self, df: pd.DataFrame, filename: str) -> str:
        out_p = self.data_dir / filename
        df.to_csv(out_p, index=False, encoding="utf-8-sig")
        return str(out_p)

    @staticmethod
    def _resolve_plot_groups(
        df: pd.DataFrame,
        Z: np.ndarray,
        target_col: Optional[str],
        feat_cols: List[str],
    ) -> Tuple[np.ndarray, str]:
        """Resolve multi-color group labels for 2D projections (explicit target -> auto cat -> KMeans)."""
        from sklearn.cluster import KMeans

        col_to_use = target_col if (target_col and target_col in df.columns) else None
        if not col_to_use:
            skip = {"pid", "participant_id", "subject_id", "id", "export_row", "unnamed: 0", "fold", "split"}
            for c in df.columns:
                if c in feat_cols or str(c).strip().lower() in skip or str(c).lower().startswith("unnamed"):
                    continue
                nu = df[c].dropna().nunique()
                if 2 <= nu <= 8:
                    col_to_use = str(c)
                    break

        if col_to_use:
            ser = df[col_to_use]
            if pd.api.types.is_numeric_dtype(ser) and ser.dropna().nunique() > 8:
                try:
                    binned = pd.qcut(ser.fillna(ser.median()), q=3, labels=["Low", "Medium", "High"], duplicates="drop")
                    return binned.astype(str).values, f"{col_to_use} (Tertiles)"
                except Exception:
                    pass
            return ser.fillna("Missing").astype(str).values, col_to_use

        # Fallback: automatic K-Means(K=3) clustering so 2D projections always reveal structure
        k = min(3, max(2, len(Z) // 5))
        km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(Z[:, :min(2, Z.shape[1])])
        labels = np.array([f"Cluster {c + 1}" for c in km.labels_], dtype=object)
        return labels, f"Auto K-Means (K={k})"


# ─────────────────────────────────────────────────────────────────────────────
# (1) Standard Data Science Cleaning & Scaling
# ─────────────────────────────────────────────────────────────────────────────


class MissingImputeAnalyzer(BasePreprocessAnalyzer):
    METHOD_KEY = "missing_impute"
    METHOD_TITLE = "缺失值診斷與填補 (Missing Value Imputation)"
    CATEGORY = "cleaning"

    def run(
        self,
        run_mode: str = "full",
        variable_spec: Optional[Dict[str, Any]] = None,
        params: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        p = params or {}
        strategy = str(p.get("strategy") or "knn").lower()  # knn | median | mean | drop
        df, src_name, feat_cols, _ = self._load_target_table(variable_spec)
        if not feat_cols:
            raise RuntimeError("找不到可供缺失值檢核的數值欄位。")

        sub = df[feat_cols].apply(pd.to_numeric, errors="coerce")
        miss_before = sub.isna().sum()
        miss_pct = (miss_before / max(len(sub), 1) * 100.0).round(2)

        # Part 1: Missingness bar chart
        fig1, ax1 = plt.subplots(figsize=(7.6, 3.6), dpi=220)
        y_pos = np.arange(len(feat_cols))
        colors = ["#dc2626" if v > 10 else ("#f59e0b" if v > 0 else "#059669") for v in miss_pct.values]
        ax1.barh(y_pos, miss_pct.values, color=colors, height=0.6)
        ax1.set_yticks(y_pos)
        ax1.set_yticklabels([c[:22] for c in feat_cols], fontsize=8.5)
        ax1.set_xlabel("Missing Rate (%)", fontsize=9.5, fontweight="bold")
        ax1.set_title(f"Missing Value Audit ({src_name}, N={len(sub)})", fontsize=10, fontweight="bold", loc="left")
        ax1.spines["top"].set_visible(False)
        ax1.spines["right"].set_visible(False)
        plt.tight_layout()
        p1_path = self.fig_dir / "missing_part1_audit.png"
        self._save_fig(fig1, p1_path)

        # Apply imputation
        out_df = df.copy()
        if strategy == "drop":
            valid_mask = sub.notna().all(axis=1)
            out_df = out_df.loc[valid_mask].reset_index(drop=True)
            imp_sub = out_df[feat_cols].apply(pd.to_numeric, errors="coerce")
        elif strategy == "mean":
            imp_sub = sub.fillna(sub.mean())
            out_df[feat_cols] = imp_sub
        elif strategy == "median":
            imp_sub = sub.fillna(sub.median())
            out_df[feat_cols] = imp_sub
        else:
            k_nn = max(2, min(5, len(sub) - 1))
            imputer = KNNImputer(n_neighbors=k_nn)
            imp_vals = imputer.fit_transform(sub.values)
            imp_sub = pd.DataFrame(imp_vals, columns=feat_cols, index=sub.index)
            out_df[feat_cols] = imp_sub

        saved_csv = self._save_processed_csv(out_df, f"{self.METHOD_KEY}_{strategy}.csv")
        miss_after = imp_sub.isna().sum()

        rows = []
        for c in feat_cols:
            rows.append(
                {
                    "欄位名稱": c,
                    "填補前缺失數": f"{int(miss_before[c])} ({miss_pct[c]:.1f}%)",
                    "填補後缺失數": str(int(miss_after[c])),
                    "原始均值±SD": f"{sub[c].mean():.3f} ± {sub[c].std():.3f}" if sub[c].notna().any() else "-",
                    "填補後均值±SD": (
                        f"{imp_sub[c].mean():.3f} ± {imp_sub[c].std():.3f}" if imp_sub[c].notna().any() else "-"
                    ),
                }
            )

        # Part 3: Before vs After Mean/SD stability plot
        fig3, ax3 = plt.subplots(figsize=(7.6, 3.8), dpi=220)
        x = np.arange(len(feat_cols))
        w = 0.36
        b_means = [float(sub[c].mean()) if sub[c].notna().any() else 0.0 for c in feat_cols]
        a_means = [float(imp_sub[c].mean()) if imp_sub[c].notna().any() else 0.0 for c in feat_cols]
        ax3.bar(x - w / 2, b_means, width=w, label="Before", color="#94a3b8")
        ax3.bar(x + w / 2, a_means, width=w, label=f"After ({strategy.upper()})", color="#2563eb")
        ax3.set_xticks(x)
        ax3.set_xticklabels([c[:12] for c in feat_cols], rotation=28, ha="right", fontsize=8.2)
        ax3.set_ylabel("Feature Mean", fontsize=9.5, fontweight="bold")
        ax3.set_title("Distribution Stability: Before vs. After Imputation", fontsize=10, fontweight="bold", loc="left")
        ax3.legend(frameon=False, fontsize=8.5)
        ax3.spines["top"].set_visible(False)
        ax3.spines["right"].set_visible(False)
        plt.tight_layout()
        p3_path = self.fig_dir / "missing_part3_after.png"
        self._save_fig(fig3, p3_path)

        total_before = int(miss_before.sum())
        total_after = int(miss_after.sum())
        apa = (
            f"Missing-value diagnostics on {src_name} (N = {len(df)}, {len(feat_cols)} variables) "
            f"detected {total_before} missing cells; after applying {strategy.upper()} handling, "
            f"{total_after} missing cells remained (N_final = {len(out_df)}). Output saved to {Path(saved_csv).name}."
        )
        return {
            "ok": True,
            "methodKey": self.METHOD_KEY,
            "category": self.CATEGORY,
            "title": f"🩹 {self.METHOD_TITLE}（{src_name}）",
            "savedCsvPath": saved_csv,
            "part1": {
                "title": "各欄位缺失比例診斷圖",
                "summary": f"掃描 {len(feat_cols)} 欄，共偵測 {total_before} 處缺失值；策略：{strategy.upper()}。",
                "imageUrl": self._img_url(p1_path),
            },
            "part2": {
                "title": "缺失值填補前後統計對照表",
                "columns": ["欄位名稱", "填補前缺失數", "填補後缺失數", "原始均值±SD", "填補後均值±SD"],
                "rows": rows,
            },
            "part3": {"title": "填補前後特徵均值穩定性檢核", "imageUrl": self._img_url(p3_path), "apaSentence": apa},
            "librarySource": "psychai.data.data_preparation.preprocess_analyzers.MissingImputeAnalyzer",
        }


class OutlierWinsorizeAnalyzer(BasePreprocessAnalyzer):
    METHOD_KEY = "outlier_winsorize"
    METHOD_TITLE = "離群值偵測與縮尾處理 (Outlier Detection & Winsorizing)"
    CATEGORY = "cleaning"

    def run(
        self,
        run_mode: str = "full",
        variable_spec: Optional[Dict[str, Any]] = None,
        params: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        p = params or {}
        method = str(p.get("method") or "iqr").lower()  # iqr | zscore
        df, src_name, feat_cols, _ = self._load_target_table(variable_spec)
        if not feat_cols:
            raise RuntimeError("找不到可供離群值檢核的數值欄位。")

        sub = df[feat_cols].apply(pd.to_numeric, errors="coerce")
        out_df = df.copy()
        cleaned = sub.copy()

        rows = []
        outlier_counts = []
        for c in feat_cols:
            s = sub[c].dropna()
            if len(s) < 5:
                outlier_counts.append(0)
                continue
            if method == "zscore":
                mu, sd = float(s.mean()), float(s.std(ddof=0)) or 1e-8
                lo, hi = mu - 3.0 * sd, mu + 3.0 * sd
            else:
                q1, q3 = float(s.quantile(0.25)), float(s.quantile(0.75))
                iqr = max(q3 - q1, 1e-8)
                lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
            n_out = int(((sub[c] < lo) | (sub[c] > hi)).sum())
            outlier_counts.append(n_out)
            cleaned[c] = sub[c].clip(lower=lo, upper=hi)
            out_df[c] = cleaned[c]
            rows.append(
                {
                    "欄位名稱": c,
                    "離群點數": f"{n_out} ({n_out / max(len(s), 1) * 100:.1f}%)",
                    "合理下界": f"{lo:.3f}",
                    "合理上界": f"{hi:.3f}",
                    "處理前極值範圍": f"[{s.min():.2f}, {s.max():.2f}]",
                    "縮尾後範圍": f"[{cleaned[c].min():.2f}, {cleaned[c].max():.2f}]",
                }
            )

        saved_csv = self._save_processed_csv(out_df, f"{self.METHOD_KEY}_{method}.csv")

        # Part 1: Raw-Point Strip/Jitter Scatter Plot with Highlighted Outliers & Fence Lines
        plot_cols = feat_cols[: min(10, len(feat_cols))]
        rng = np.random.default_rng(42)
        fig1, ax1 = plt.subplots(figsize=(9.2, max(3.8, 0.52 * len(plot_cols) + 1.2)), dpi=220)
        y_pos = np.arange(len(plot_cols))
        for idx, c in enumerate(plot_cols):
            s = sub[c].dropna()
            if len(s) < 5:
                continue
            vals = s.values.astype(float)
            if method == "zscore":
                mu, sd = float(np.mean(vals)), float(np.std(vals, ddof=0)) or 1e-8
                lo, hi = mu - 3.0 * sd, mu + 3.0 * sd
                z_vals = (vals - mu) / sd
                z_lo, z_hi = -3.0, 3.0
            else:
                q1, med, q3 = np.percentile(vals, [25, 50, 75])
                iqr = max(float(q3 - q1), 1e-8)
                lo, hi = float(q1) - 1.5 * iqr, float(q3) + 1.5 * iqr
                # Scale relative to median & IQR so all features share a common robust axis
                z_vals = (vals - float(med)) / iqr
                z_lo, z_hi = (lo - float(med)) / iqr, (hi - float(med)) / iqr
            is_out = (vals < lo) | (vals > hi)
            jitter = rng.uniform(-0.22, 0.22, size=len(vals))
            if (~is_out).any():
                ax1.scatter(
                    z_vals[~is_out],
                    idx + jitter[~is_out],
                    color="#3b82f6",
                    alpha=0.52,
                    s=18,
                    edgecolors="none",
                    label="Normal Points" if idx == 0 else None,
                    zorder=2,
                )
            if is_out.any():
                ax1.scatter(
                    z_vals[is_out],
                    idx + jitter[is_out],
                    color="#dc2626",
                    marker="D",
                    s=38,
                    edgecolors="#7f1d1d",
                    linewidths=0.7,
                    alpha=0.92,
                    label="Detected Outliers" if idx == 0 else None,
                    zorder=4,
                )
            ax1.plot([z_lo, z_lo], [idx - 0.34, idx + 0.34], color="#dc2626", linestyle="--", linewidth=1.1, alpha=0.7)
            ax1.plot([z_hi, z_hi], [idx - 0.34, idx + 0.34], color="#dc2626", linestyle="--", linewidth=1.1, alpha=0.7)

        ax1.axvline(0.0, color="#94a3b8", linestyle=":", linewidth=0.9, zorder=1)
        ax1.set_yticks(y_pos)
        ax1.set_yticklabels(
            [f"{c[:18]} (n={outlier_counts[i]})" for i, c in enumerate(plot_cols)],
            fontsize=8.6,
            fontweight="bold",
        )
        ax1.invert_yaxis()
        ax1.set_xlabel(
            "Standardized Score (Z)" if method == "zscore" else "Robust Distance from Median (× IQR)",
            fontsize=9.5,
            fontweight="bold",
        )
        ax1.set_title(
            f"Raw Data Scatter & Outlier Highlights ({method.upper()}, {src_name}, N={len(df)})",
            fontsize=10,
            fontweight="bold",
            loc="left",
        )
        handles, labels = ax1.get_legend_handles_labels()
        if handles:
            ax1.legend(frameon=False, fontsize=8.4, loc="upper right")
        ax1.spines["top"].set_visible(False)
        ax1.spines["right"].set_visible(False)
        plt.tight_layout()
        p1_path = self.fig_dir / "outlier_part1_counts.png"
        self._save_fig(fig1, p1_path)

        # Part 3: Standardized Boxplot Before vs After (top 6 features)
        top6 = feat_cols[:6]
        fig3, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(10.2, 3.8), dpi=220)
        z_before = [(sub[c].dropna() - sub[c].mean()) / (sub[c].std() or 1.0) for c in top6]
        z_after = [(cleaned[c].dropna() - cleaned[c].mean()) / (cleaned[c].std() or 1.0) for c in top6]
        ax_l.boxplot(z_before, labels=[c[:10] for c in top6], patch_artist=True, boxprops=dict(facecolor="#fee2e2"))
        ax_l.set_title("Before Winsorizing (Z-Scale)", fontsize=9.5, fontweight="bold")
        ax_l.tick_params(axis="x", rotation=25, labelsize=8)
        ax_r.boxplot(z_after, labels=[c[:10] for c in top6], patch_artist=True, boxprops=dict(facecolor="#dcfce7"))
        ax_r.set_title("After Winsorizing (Z-Scale)", fontsize=9.5, fontweight="bold")
        ax_r.tick_params(axis="x", rotation=25, labelsize=8)
        for ax in (ax_l, ax_r):
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
        plt.tight_layout()
        p3_path = self.fig_dir / "outlier_part3_box.png"
        self._save_fig(fig3, p3_path)

        tot_out = sum(outlier_counts)
        apa = (
            f"Outlier screening using the {method.upper()} criterion across {len(feat_cols)} variables in {src_name} "
            f"(N = {len(df)}) identified {tot_out} extreme values, which were winsorized to boundary thresholds "
            f"while preserving all participants (saved to {Path(saved_csv).name})."
        )
        return {
            "ok": True,
            "methodKey": self.METHOD_KEY,
            "category": self.CATEGORY,
            "title": f"✂️ {self.METHOD_TITLE}（{src_name}）",
            "savedCsvPath": saved_csv,
            "part1": {
                "title": "各欄位原始資料點散佈與離群值標記圖",
                "summary": f"依 {method.upper()} 準則於原始散佈點上標出並縮尾 {tot_out} 個離群值（保留全部 N = {len(df)} 樣本）。",
                "imageUrl": self._img_url(p1_path),
            },
            "part2": {
                "title": "離群值邊界與縮尾對照表",
                "columns": ["欄位名稱", "離群點數", "合理下界", "合理上界", "處理前極值範圍", "縮尾後範圍"],
                "rows": rows,
            },
            "part3": {"title": "縮尾前後標準化箱型圖對照", "imageUrl": self._img_url(p3_path), "apaSentence": apa},
            "librarySource": "psychai.data.data_preparation.preprocess_analyzers.OutlierWinsorizeAnalyzer",
        }


class ScalingTransformAnalyzer(BasePreprocessAnalyzer):
    METHOD_KEY = "scaling_transform"
    METHOD_TITLE = "標準化、歸一化與偏態轉換 (Scaling & Power Transform)"
    CATEGORY = "cleaning"

    def run(
        self,
        run_mode: str = "full",
        variable_spec: Optional[Dict[str, Any]] = None,
        params: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        p = params or {}
        scaler_name = str(p.get("scaler") or "zscore").lower()  # zscore | minmax | robust | yeo_johnson
        df, src_name, feat_cols, _ = self._load_target_table(variable_spec)
        if not feat_cols:
            raise RuntimeError("找不到可供標準化與偏態轉換的數值欄位。")

        sub = df[feat_cols].apply(pd.to_numeric, errors="coerce")
        filled = sub.fillna(sub.median())
        if scaler_name == "minmax":
            sc = MinMaxScaler()
        elif scaler_name == "robust":
            sc = RobustScaler()
        elif scaler_name == "yeo_johnson":
            sc = PowerTransformer(method="yeo-johnson", standardize=True)
        else:
            sc = StandardScaler()

        trans_vals = sc.fit_transform(filled.values)
        trans_df = pd.DataFrame(trans_vals, columns=feat_cols, index=filled.index)
        out_df = df.copy()
        out_df[feat_cols] = trans_df
        saved_csv = self._save_processed_csv(out_df, f"{self.METHOD_KEY}_{scaler_name}.csv")

        sk_before = [float(stats.skew(filled[c].values)) for c in feat_cols]
        sk_after = [float(stats.skew(trans_df[c].values)) for c in feat_cols]

        rows = []
        for i, c in enumerate(feat_cols):
            rows.append(
                {
                    "欄位名稱": c,
                    "轉換前偏態 (Skew)": f"{sk_before[i]:+.3f}",
                    "轉換後偏態 (Skew)": f"{sk_after[i]:+.3f}",
                    "轉換後均值": f"{trans_df[c].mean():+.3f}",
                    "轉換後標準差": f"{trans_df[c].std():.3f}",
                }
            )

        # Part 1: Distribution Density Function (KDE) Before vs. After Transform (top skewed features)
        order_kde = np.argsort(np.abs(sk_before))[::-1][: min(6, len(feat_cols))]
        n_k = len(order_kde)
        ncols_k = min(3, n_k)
        nrows_k = math.ceil(n_k / ncols_k)
        fig1, axes_k = plt.subplots(nrows_k, ncols_k, figsize=(3.9 * ncols_k, 3.1 * nrows_k), dpi=220)
        axes_k = np.atleast_1d(axes_k).ravel()
        for ax, idx in zip(axes_k, order_kde):
            col = feat_cols[idx]
            raw_v = filled[col].values.astype(float)
            trn_v = trans_df[col].values.astype(float)
            # Z-standardize raw_v purely for visual shape overlay against transformed distribution
            raw_z = (raw_v - np.mean(raw_v)) / (np.std(raw_v) or 1.0)
            trn_z = (trn_v - np.mean(trn_v)) / (np.std(trn_v) or 1.0)
            lo_x = float(min(np.percentile(raw_z, 1), np.percentile(trn_z, 1), -3.2))
            hi_x = float(max(np.percentile(raw_z, 99), np.percentile(trn_z, 99), 3.2))
            grid = np.linspace(lo_x, hi_x, 220)
            try:
                kde_b = stats.gaussian_kde(raw_z)(grid)
                ax.plot(grid, kde_b, color="#f59e0b", linewidth=2.0, label="Before")
                ax.fill_between(grid, kde_b, color="#f59e0b", alpha=0.18)
            except Exception:
                ax.hist(raw_z, bins=16, density=True, color="#f59e0b", alpha=0.28, label="Before")
            try:
                kde_a = stats.gaussian_kde(trn_z)(grid)
                ax.plot(grid, kde_a, color="#0f766e", linewidth=2.2, label=f"After ({scaler_name})")
                ax.fill_between(grid, kde_a, color="#0f766e", alpha=0.22)
            except Exception:
                ax.hist(trn_z, bins=16, density=True, color="#0f766e", alpha=0.35, label=f"After ({scaler_name})")
            ax.plot(grid, stats.norm.pdf(grid, 0, 1), color="#64748b", linestyle="--", linewidth=1.1, label="Normal N(0,1)")
            ax.set_title(
                f"{col[:18]}\nSkew: {sk_before[idx]:+.2f} → {sk_after[idx]:+.2f}",
                fontsize=8.8,
                fontweight="bold",
            )
            ax.set_ylabel("Density", fontsize=8.2)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
        for ax in axes_k[n_k:]:
            ax.axis("off")
        handles, labels = axes_k[0].get_legend_handles_labels()
        if handles:
            fig1.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=8.6, bbox_to_anchor=(0.5, 1.02))
        plt.tight_layout(rect=(0, 0, 1, 0.94))
        p1_path = self.fig_dir / "scaling_part1_skew.png"
        self._save_fig(fig1, p1_path)

        # Part 3: Distribution overlay for top 3 most skewed features
        order = np.argsort(np.abs(sk_before))[::-1][: min(3, len(feat_cols))]
        fig3, axes = plt.subplots(1, len(order), figsize=(3.6 * len(order), 3.4), dpi=220)
        if len(order) == 1:
            axes = [axes]
        for ax, idx in zip(axes, order):
            col = feat_cols[idx]
            ax.hist(trans_df[col].values, bins=18, color="#2563eb", alpha=0.78, edgecolor="#fff")
            ax.set_title(f"{col[:16]}\n(skew={sk_after[idx]:+.2f})", fontsize=9, fontweight="bold")
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
        plt.tight_layout()
        p3_path = self.fig_dir / "scaling_part3_dist.png"
        self._save_fig(fig3, p3_path)

        apa = (
            f"All {len(feat_cols)} continuous variables in {src_name} (N = {len(df)}) were transformed via "
            f"{scaler_name.upper()}; mean absolute skewness changed from {np.mean(np.abs(sk_before)):.2f} "
            f"to {np.mean(np.abs(sk_after)):.2f} (saved to {Path(saved_csv).name})."
        )
        return {
            "ok": True,
            "methodKey": self.METHOD_KEY,
            "category": self.CATEGORY,
            "title": f"⚖️ {self.METHOD_TITLE}（{src_name}）",
            "savedCsvPath": saved_csv,
            "part1": {
                "title": "轉換前後機率密度函數 (KDE) 與偏態對照圖",
                "summary": f"已對 {len(feat_cols)} 欄執行 {scaler_name.upper()} 轉換並以 KDE 密度曲線呈現偏態改善。",
                "imageUrl": self._img_url(p1_path),
            },
            "part2": {
                "title": "尺度轉換與偏態檢核表",
                "columns": ["欄位名稱", "轉換前偏態 (Skew)", "轉換後偏態 (Skew)", "轉換後均值", "轉換後標準差"],
                "rows": rows,
            },
            "part3": {"title": "高偏態欄位轉換後分佈直方圖", "imageUrl": self._img_url(p3_path), "apaSentence": apa},
            "librarySource": "psychai.data.data_preparation.preprocess_analyzers.ScalingTransformAnalyzer",
        }


class EncodeBalanceAnalyzer(BasePreprocessAnalyzer):
    METHOD_KEY = "encode_balance"
    METHOD_TITLE = "類別編碼與樣本平衡檢核 (Encoding & Class Balance)"
    CATEGORY = "cleaning"

    def run(
        self,
        run_mode: str = "full",
        variable_spec: Optional[Dict[str, Any]] = None,
        params: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        df, src_name, _, target_col = self._load_target_table(variable_spec)
        cat_cols = [
            str(c)
            for c in df.columns
            if (not pd.api.types.is_numeric_dtype(df[c]) or df[c].dropna().nunique() <= 8)
            and not str(c).lower().startswith("unnamed")
            and str(c).lower() not in {"pid", "participant_id", "subject_id", "id"}
            and 2 <= df[c].dropna().nunique() <= 20
        ]
        if target_col and target_col not in cat_cols and df[target_col].dropna().nunique() <= 20:
            cat_cols.insert(0, target_col)
        if not cat_cols:
            raise RuntimeError("資料表中未偵測到可供編碼或平衡檢核的類別欄位（2–20 類別）。")

        focus_col = target_col if (target_col and target_col in cat_cols) else cat_cols[0]
        vc = df[focus_col].astype(str).value_counts()
        probs = vc.values / max(vc.sum(), 1)
        entropy = float(-np.sum(probs * np.log2(np.clip(probs, 1e-12, 1.0))))
        max_ent = math.log2(max(len(vc), 2))
        imb_ratio = float(vc.max() / max(vc.min(), 1))

        # One-hot encode non-target categoricals
        encode_cols = [c for c in cat_cols[:6] if c != focus_col]
        out_df = pd.get_dummies(df, columns=encode_cols, drop_first=False, dtype=int) if encode_cols else df.copy()
        saved_csv = self._save_processed_csv(out_df, f"{self.METHOD_KEY}_encoded.csv")

        # Multi-variable balance grid (display up to 6 categorical / grouping variables simultaneously)
        plot_cols = [focus_col] + [c for c in cat_cols if c != focus_col][:5]
        n_v = len(plot_cols)
        ncols_v = min(3, n_v)
        nrows_v = math.ceil(n_v / ncols_v)
        palette = ["#4f46e5", "#0f766e", "#d97706", "#2563eb", "#7c3aed", "#be185d"]
        fig1, axes_v = plt.subplots(nrows_v, ncols_v, figsize=(4.1 * ncols_v, 3.4 * nrows_v), dpi=220)
        axes_v = np.atleast_1d(axes_v).ravel()
        rows = []
        for idx, col_c in enumerate(plot_cols):
            ax = axes_v[idx]
            vc_c = df[col_c].dropna().astype(str).value_counts()
            ir_c = float(vc_c.max() / max(vc_c.min(), 1)) if len(vc_c) else 1.0
            bar_col = palette[idx % len(palette)]
            ax.bar(vc_c.index.astype(str), vc_c.values, color=bar_col, alpha=0.86, edgecolor="#0f172a", linewidth=0.6)
            for bi, bv in enumerate(vc_c.values):
                ax.text(
                    bi,
                    bv + max(vc_c.values) * 0.025,
                    f"{bv}\n({bv / max(vc_c.sum(), 1) * 100:.0f}%)",
                    ha="center",
                    va="bottom",
                    fontsize=7.6,
                    fontweight="bold",
                )
            tag = " ★" if col_c == focus_col else ""
            ax.set_title(f"{col_c[:20]}{tag} (IR={ir_c:.2f}:1)", fontsize=9.2, fontweight="bold", loc="left")
            ax.set_ylabel("Count", fontsize=8.4, fontweight="bold")
            ax.set_ylim(0, max(vc_c.values) * 1.24 if len(vc_c) else 1)
            ax.tick_params(axis="x", rotation=22, labelsize=7.8)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            for k, v in vc_c.items():
                rows.append(
                    {
                        "變項名稱": f"{col_c}{' ★' if col_c == focus_col else ''}",
                        "類別名稱": str(k),
                        "樣本數": str(int(v)),
                        "佔比": f"{v / max(vc_c.sum(), 1) * 100:.1f}%",
                        "狀態": "⚠️ 偏少" if v < vc_c.max() / 2.5 else "✅ 均衡",
                    }
                )
        for ax in axes_v[n_v:]:
            ax.axis("off")
        plt.tight_layout()
        p1_path = self.fig_dir / "encode_part1_balance.png"
        self._save_fig(fig1, p1_path)

        apa = (
            f"Categorical encoding & balance diagnostics across {len(plot_cols)} grouping variables in {src_name} "
            f"(primary target: {focus_col}, K = {len(vc)} classes, N = {int(vc.sum())}) "
            f"yielded an imbalance ratio of {imb_ratio:.2f}:1 (normalized Shannon entropy = {entropy / max_ent:.2f}); "
            f"{len(encode_cols)} categorical covariates were one-hot encoded (final columns = {out_df.shape[1]})."
        )
        return {
            "ok": True,
            "methodKey": self.METHOD_KEY,
            "category": self.CATEGORY,
            "title": f"🏷️ {self.METHOD_TITLE}（{src_name}）",
            "savedCsvPath": saved_csv,
            "part1": {
                "title": f"多變項樣本平衡分佈圖（共 {len(plot_cols)} 個類別變項，主目標：{focus_col}）",
                "summary": f"主目標 {focus_col} 不平衡比 {imb_ratio:.2f}:1；同步檢核 {', '.join(plot_cols)}，已對 {len(encode_cols)} 個類別變項完成 One-Hot 編碼。",
                "imageUrl": self._img_url(p1_path),
            },
            "part2": {
                "title": "各類別變項樣本分佈與平衡診斷表",
                "columns": ["變項名稱", "類別名稱", "樣本數", "佔比", "狀態"],
                "rows": rows,
            },
            "part3": {"title": "編碼與多變項樣本平衡診斷報告", "imageUrl": self._img_url(p1_path), "apaSentence": apa},
            "librarySource": "psychai.data.data_preparation.preprocess_analyzers.EncodeBalanceAnalyzer",
        }


# ─────────────────────────────────────────────────────────────────────────────
# (2) Dimensionality Reduction (PCA / t-SNE / LDA) — 2D + Interactive 3D
# ─────────────────────────────────────────────────────────────────────────────


def _draw_2d_and_3d_projection(
    save_fn,
    out_path: Path,
    coords_2d: np.ndarray,
    coords_3d: np.ndarray,
    group_labels: np.ndarray,
    group_title: str,
    title_2d: str,
    title_3d: str,
    axis_2d: Tuple[str, str],
    axis_3d: Tuple[str, str, str],
) -> None:
    """Render a side-by-side 2D scatter + rotatable 3D scatter (converted to Plotly Scatter3d)."""
    uniq = list(dict.fromkeys(group_labels))[:8]
    palette = ["#2563eb", "#dc2626", "#059669", "#7c3aed", "#d97706", "#0891b2", "#be185d", "#334155"]

    fig = plt.figure(figsize=(11.2, 4.6), dpi=220)
    ax2d = fig.add_subplot(1, 2, 1)
    ax3d = fig.add_subplot(1, 2, 2, projection="3d")

    n_total = len(coords_2d)
    s2 = 20 if n_total > 250 else 42
    ew2 = 0.0 if n_total > 250 else 0.4
    s3 = 18 if n_total > 250 else 34

    for i, g in enumerate(uniq):
        m = group_labels == g
        col = palette[i % len(palette)]
        lbl = str(g)[:20]
        ax2d.scatter(coords_2d[m, 0], coords_2d[m, 1], s=s2, alpha=0.84, color=col, edgecolors="white" if ew2 > 0 else "none", linewidth=ew2, label=lbl)
        ax3d.scatter(coords_3d[m, 0], coords_3d[m, 1], coords_3d[m, 2], s=s3, alpha=0.85, color=col, edgecolors="none", linewidth=0, label=lbl)

    ax2d.set_xlabel(axis_2d[0], fontsize=9.2, fontweight="bold")
    ax2d.set_ylabel(axis_2d[1], fontsize=9.2, fontweight="bold")
    ax2d.set_title(title_2d, fontsize=9.8, fontweight="bold", loc="left")
    ax2d.legend(frameon=False, fontsize=8.0, title=group_title)
    ax2d.spines["top"].set_visible(False)
    ax2d.spines["right"].set_visible(False)

    ax3d.set_xlabel(axis_3d[0], fontsize=8.5, fontweight="bold")
    ax3d.set_ylabel(axis_3d[1], fontsize=8.5, fontweight="bold")
    ax3d.set_zlabel(axis_3d[2], fontsize=8.5, fontweight="bold")
    ax3d.set_title(title_3d, fontsize=9.8, fontweight="bold", loc="left")
    plt.tight_layout()
    save_fn(fig, out_path)


class PcaReductionAnalyzer(BasePreprocessAnalyzer):
    METHOD_KEY = "pca_dr"
    METHOD_TITLE = "PCA 主成分降維 (Principal Component Analysis)"
    CATEGORY = "dim_reduction"

    def run(
        self,
        run_mode: str = "full",
        variable_spec: Optional[Dict[str, Any]] = None,
        params: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        p = params or {}
        n_comp_req = max(3, int(p.get("n_components") or 3))
        df, src_name, feat_cols, target_col = self._load_target_table(variable_spec)
        if len(feat_cols) < 2:
            raise RuntimeError("PCA 降維至少需要 2 個數值特徵欄位。")

        sub = df[feat_cols].apply(pd.to_numeric, errors="coerce")
        sub = sub.fillna(sub.median())
        X = StandardScaler().fit_transform(sub.values)
        n_comp = max(2, min(n_comp_req, X.shape[1], X.shape[0] - 1))
        pca = PCA(n_components=n_comp, random_state=42)
        Z = pca.fit_transform(X)
        evr = pca.explained_variance_ratio_
        cum = np.cumsum(evr)

        out_df = df.copy()
        for i in range(n_comp):
            out_df[f"PC{i + 1}"] = Z[:, i]
        saved_csv = self._save_processed_csv(out_df, f"{self.METHOD_KEY}_pc{n_comp}.csv")

        # Resolve multi-color grouping: explicit target_col -> auto categorical -> auto KMeans(3) clusters
        group_labels, group_title = self._resolve_plot_groups(df, Z, target_col, feat_cols)

        # Build 3D coordinates (PC1, PC2, PC3; if only 2 features exist, pad 3rd axis with zeros)
        if Z.shape[1] >= 3:
            Z3 = Z[:, :3]
            z3_lbl = f"PC3 ({evr[2]*100:.1f}%)"
        else:
            Z3 = np.column_stack([Z[:, 0], Z[:, 1], np.zeros(len(Z))])
            z3_lbl = "PC3 (0.0%)"

        # Part 1: 2D + Interactive 360° 3D PCA Projection Space
        p1_path = self.fig_dir / "pca_dr_part1_2d_3d.png"
        _draw_2d_and_3d_projection(
            self._save_fig,
            p1_path,
            Z[:, :2],
            Z3,
            group_labels,
            group_title,
            "A. 2D PCA Projection",
            "B. 3D PCA (Interactive)",
            (f"PC1 ({evr[0]*100:.1f}%)", f"PC2 ({evr[1]*100:.1f}%)"),
            (f"PC1 ({evr[0]*100:.1f}%)", f"PC2 ({evr[1]*100:.1f}%)", z3_lbl),
        )

        # Part 3: Scree Plot & Cumulative Explained Variance
        fig3, ax3 = plt.subplots(figsize=(7.2, 3.6), dpi=220)
        xs = np.arange(1, n_comp + 1)
        ax3.bar(xs, evr * 100.0, color="#4f46e5", alpha=0.82, label="Individual Variance (%)")
        ax3.plot(xs, cum * 100.0, color="#dc2626", marker="o", linewidth=2.0, label="Cumulative Variance (%)")
        ax3.axhline(80.0, color="#64748b", linestyle="--", linewidth=1.0)
        ax3.set_xticks(xs)
        ax3.set_xticklabels([f"PC{i}" for i in xs])
        ax3.set_ylabel("Explained Variance (%)", fontsize=9.5, fontweight="bold")
        ax3.set_title(
            f"PCA Scree Plot ({src_name}, p={len(feat_cols)} → {n_comp})", fontsize=10, fontweight="bold", loc="left"
        )
        ax3.legend(frameon=False, fontsize=8.5)
        ax3.spines["top"].set_visible(False)
        ax3.spines["right"].set_visible(False)
        plt.tight_layout()
        p3_path = self.fig_dir / "pca_dr_part3_scree.png"
        self._save_fig(fig3, p3_path)

        rows = []
        for i in range(n_comp):
            top_idx = int(np.argmax(np.abs(pca.components_[i])))
            rows.append(
                {
                    "主成分": f"PC{i + 1}",
                    "個別解釋變異": f"{evr[i] * 100:.2f}%",
                    "累積解釋變異": f"{cum[i] * 100:.2f}%",
                    "最高負荷特徵": f"{feat_cols[top_idx]} ({pca.components_[i, top_idx]:+.3f})",
                }
            )

        apa = (
            f"PCA dimensionality reduction on {len(feat_cols)} standardized features ({src_name}, N = {len(df)}) "
            f"retained {n_comp} principal components accounting for {cum[-1]*100:.1f}% of total variance "
            f"(PC1 = {evr[0]*100:.1f}%, PC2 = {evr[1]*100:.1f}%; scores exported to {Path(saved_csv).name})."
        )
        return {
            "ok": True,
            "methodKey": self.METHOD_KEY,
            "category": self.CATEGORY,
            "title": f"🧭 {self.METHOD_TITLE}（{src_name}）",
            "savedCsvPath": saved_csv,
            "part1": {
                "title": "PCA 2D 與互動 3D 主成分空間投影（可滑鼠拖曳旋轉 360°）",
                "summary": f"前 {n_comp} 主成分累積解釋 {cum[-1]*100:.1f}% 變異（右側 3D 空間支援拖曳旋轉、滾輪縮放與圖例篩選分類）。",
                "imageUrl": self._img_url(p1_path),
            },
            "part2": {
                "title": "主成分解釋變異與主導特徵表",
                "columns": ["主成分", "個別解釋變異", "累積解釋變異", "最高負荷特徵"],
                "rows": rows,
            },
            "part3": {"title": "PCA 陡坡圖與累積解釋變異", "imageUrl": self._img_url(p3_path), "apaSentence": apa},
            "librarySource": "psychai.data.data_preparation.preprocess_analyzers.PcaReductionAnalyzer",
        }


class TsneReductionAnalyzer(BasePreprocessAnalyzer):
    METHOD_KEY = "tsne_dr"
    METHOD_TITLE = "t-SNE 非線性流形降維 (t-SNE Manifold Embedding)"
    CATEGORY = "dim_reduction"

    def run(
        self,
        run_mode: str = "full",
        variable_spec: Optional[Dict[str, Any]] = None,
        params: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        p = params or {}
        df, src_name, feat_cols, target_col = self._load_target_table(variable_spec)
        if len(feat_cols) < 2 or len(df) < 8:
            raise RuntimeError("t-SNE 降維至少需要 2 個數值特徵與 8 筆樣本。")

        sub = df[feat_cols].apply(pd.to_numeric, errors="coerce")
        sub = sub.fillna(sub.median())
        X = StandardScaler().fit_transform(sub.values)
        perp = float(p.get("perplexity") or min(30.0, max(5.0, (len(X) - 1) / 3.0)))
        perp = max(2.0, min(perp, len(X) - 2.0))
        tsne_2d = TSNE(n_components=2, perplexity=perp, random_state=42, init="pca", learning_rate="auto")
        Z2 = tsne_2d.fit_transform(X)
        # Genuine 3D t-SNE manifold (init='random' when <3 features, else 'pca')
        init_3d = "pca" if (X.shape[1] >= 3 and X.shape[0] > 3) else "random"
        tsne_3d = TSNE(n_components=3, perplexity=perp, random_state=42, init=init_3d, learning_rate="auto")
        Z3 = tsne_3d.fit_transform(X)

        out_df = df.copy()
        out_df["tSNE_1"] = Z2[:, 0]
        out_df["tSNE_2"] = Z2[:, 1]
        out_df["tSNE_3D_1"] = Z3[:, 0]
        out_df["tSNE_3D_2"] = Z3[:, 1]
        out_df["tSNE_3D_3"] = Z3[:, 2]
        saved_csv = self._save_processed_csv(out_df, f"{self.METHOD_KEY}_2d_3d.csv")

        group_labels, group_title = self._resolve_plot_groups(df, Z2, target_col, feat_cols)
        p1_path = self.fig_dir / "tsne_dr_part1_2d_3d.png"
        _draw_2d_and_3d_projection(
            self._save_fig,
            p1_path,
            Z2,
            Z3,
            group_labels,
            group_title,
            f"A. 2D t-SNE (perp={perp:.1f})",
            "B. 3D t-SNE (Interactive)",
            ("t-SNE 1", "t-SNE 2"),
            ("t-SNE 1", "t-SNE 2", "t-SNE 3"),
        )

        rows = [
            {"指標": "輸入特徵維度", "數值": f"{len(feat_cols)} 維 → 2D & 3D"},
            {"指標": "樣本數 N", "數值": str(len(X))},
            {"指標": "Perplexity", "數值": f"{perp:.1f}"},
            {"指標": "KL Divergence (2D / 3D)", "數值": f"{getattr(tsne_2d, 'kl_divergence_', 0.0):.4f} / {getattr(tsne_3d, 'kl_divergence_', 0.0):.4f}"},
            {"指標": "輸出嵌入檔案", "數值": Path(saved_csv).name},
        ]
        apa = (
            f"Nonlinear t-SNE embedding (perplexity = {perp:.1f}, KL_2D = {getattr(tsne_2d, 'kl_divergence_', 0.0):.3f}, KL_3D = {getattr(tsne_3d, 'kl_divergence_', 0.0):.3f}) "
            f"projected {len(feat_cols)} standardized features from {src_name} (N = {len(X)}) into both 2D and 3D manifolds "
            f"(coordinates saved to {Path(saved_csv).name})."
        )
        return {
            "ok": True,
            "methodKey": self.METHOD_KEY,
            "category": self.CATEGORY,
            "title": f"🌌 {self.METHOD_TITLE}（{src_name}）",
            "savedCsvPath": saved_csv,
            "part1": {
                "title": "t-SNE 2D 與互動 3D 流形嵌入圖（可滑鼠拖曳旋轉 360°）",
                "summary": f"非線性降維（perplexity={perp:.1f}，2D/3D 皆已同步計算並支援 3D 互動檢視分類分佈）。",
                "imageUrl": self._img_url(p1_path),
            },
            "part2": {"title": "t-SNE 嵌入診斷參數表", "columns": ["指標", "數值"], "rows": rows},
            "part3": {"title": "t-SNE 2D / 3D 群聚結構視覺化與報告", "imageUrl": self._img_url(p1_path), "apaSentence": apa},
            "librarySource": "psychai.data.data_preparation.preprocess_analyzers.TsneReductionAnalyzer",
        }


class LdaReductionAnalyzer(BasePreprocessAnalyzer):
    METHOD_KEY = "lda_dr"
    METHOD_TITLE = "LDA 監督式線性判別降維 (Linear Discriminant Analysis)"
    CATEGORY = "dim_reduction"

    def run(
        self,
        run_mode: str = "full",
        variable_spec: Optional[Dict[str, Any]] = None,
        params: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        df, src_name, feat_cols, target_col = self._load_target_table(variable_spec)
        if not target_col:
            for c in df.columns:
                if c not in feat_cols and 2 <= df[c].dropna().nunique() <= 10:
                    target_col = str(c)
                    break
        if not target_col or target_col not in df.columns:
            raise RuntimeError("LDA 監督式降維需要指定一個目標類別欄位 (Target Y，2–10 類)。")

        # Never include target_col inside X feature columns (prevents duplicate column -> 2D y crash!)
        x_cols = [c for c in feat_cols if c != target_col]
        if len(x_cols) < 2:
            raise RuntimeError("LDA 降維至少需要 2 個與目標欄位不同的數值特徵欄位。")

        valid = df[x_cols + [target_col]].dropna(subset=[target_col]).copy()
        y_series = valid[target_col]
        # Auto-discretize continuous targets (>10 unique numeric levels) into balanced Low/Mid/High terciles
        if pd.api.types.is_numeric_dtype(y_series) and y_series.nunique() > 10:
            try:
                y_disc = pd.qcut(y_series.astype(float), q=3, labels=["Low", "Mid", "High"], duplicates="drop")
            except Exception:
                med_v = float(y_series.astype(float).median())
                y_disc = np.where(y_series.astype(float) > med_v, "High", "Low")
            valid["_lda_target_bin"] = pd.Series(y_disc, index=valid.index).astype(str)
            y_col_eff = "_lda_target_bin"
        else:
            valid["_lda_target_bin"] = y_series.astype(str)
            y_col_eff = "_lda_target_bin"

        # Drop singleton classes (< 2 samples) that cause LDA covariance/DOF failures
        cls_counts = valid[y_col_eff].value_counts()
        keep_classes = cls_counts[cls_counts >= 2].index
        valid = valid[valid[y_col_eff].isin(keep_classes)].copy()

        X_df = valid[x_cols].apply(pd.to_numeric, errors="coerce")
        X_df = X_df.fillna(X_df.median()).fillna(0.0)
        # Drop zero-variance features
        non_const = [c for c in x_cols if float(X_df[c].std(ddof=0)) > 1e-12]
        if len(non_const) < 2:
            raise RuntimeError("移除常數欄位後，可用數值特徵不足 2 欄，無法執行 LDA。")
        X_df = X_df[non_const]
        y = valid[y_col_eff].values
        n_classes = len(np.unique(y))
        if n_classes < 2 or len(valid) <= n_classes:
            raise RuntimeError(
                f"目標分組欄位「{target_col}」有效類別不足或樣本數過少（類別數={n_classes}，有效樣本={len(valid)}），無法執行 LDA。"
            )

        n_comp = max(1, min(n_classes - 1, len(non_const), 3))
        X_std = StandardScaler().fit_transform(X_df.values)
        try:
            lda = LinearDiscriminantAnalysis(n_components=n_comp, solver="svd")
            Z = lda.fit_transform(X_std, y)
        except Exception:
            lda = LinearDiscriminantAnalysis(n_components=n_comp, solver="eigen", shrinkage="auto")
            Z = lda.fit_transform(X_std, y)
        Z = np.asarray(Z)
        if Z.ndim == 1:
            Z = Z.reshape(-1, 1)
        n_comp = Z.shape[1]
        evr = getattr(lda, "explained_variance_ratio_", None)
        if evr is None or len(evr) < n_comp:
            evr = np.ones(n_comp) / max(n_comp, 1)

        out_df = valid.drop(columns=["_lda_target_bin"], errors="ignore").copy()
        for i in range(n_comp):
            out_df[f"LD{i + 1}"] = Z[:, i]
        saved_csv = self._save_processed_csv(out_df, f"{self.METHOD_KEY}_ld{n_comp}.csv")

        # Construct full 2D and 3D coordinates (augmenting with orthogonal PCA axes when n_classes < 4)
        pca_n = max(1, min(3, X_std.shape[1], X_std.shape[0] - 1))
        pca_aux = PCA(n_components=pca_n, random_state=42).fit_transform(X_std)
        if n_comp >= 3:
            Z2, Z3 = Z[:, :2], Z[:, :3]
            a2 = (f"LD1 ({evr[0]*100:.1f}%)", f"LD2 ({evr[1]*100:.1f}%)")
            a3 = (f"LD1 ({evr[0]*100:.1f}%)", f"LD2 ({evr[1]*100:.1f}%)", f"LD3 ({evr[2]*100:.1f}%)")
        elif n_comp == 2:
            Z2 = Z[:, :2]
            Z3 = np.column_stack([Z[:, 0], Z[:, 1], pca_aux[:, 0]])
            a2 = (f"LD1 ({evr[0]*100:.1f}%)", f"LD2 ({evr[1]*100:.1f}%)")
            a3 = (f"LD1 ({evr[0]*100:.1f}%)", f"LD2 ({evr[1]*100:.1f}%)", "PC1 (Aux)")
        else:
            p1 = pca_aux[:, 0]
            p2 = pca_aux[:, 1] if pca_aux.shape[1] >= 2 else np.zeros(len(Z))
            Z2 = np.column_stack([Z[:, 0], p1])
            Z3 = np.column_stack([Z[:, 0], p1, p2])
            a2 = ("LD1 (100.0%)", "PC1 (Aux)")
            a3 = ("LD1 (100.0%)", "PC1 (Aux)", "PC2 (Aux)")

        p1_path = self.fig_dir / "lda_dr_part1_2d_3d.png"
        _draw_2d_and_3d_projection(
            self._save_fig,
            p1_path,
            Z2,
            Z3,
            y,
            target_col,
            f"A. 2D LDA ({target_col})",
            "B. 3D LDA (Interactive)",
            a2,
            a3,
        )

        rows = [{"判別軸": f"LD{i + 1}", "類別分離解釋比例": f"{evr[i] * 100:.2f}%"} for i in range(n_comp)]
        apa = (
            f"Supervised Linear Discriminant Analysis on {len(feat_cols)} features predicting {target_col} "
            f"({n_classes} classes, N = {len(valid)}) extracted {n_comp} discriminant axis/axes "
            f"(LD1 explained {evr[0]*100:.1f}% of between-class variance; saved to {Path(saved_csv).name})."
        )
        return {
            "ok": True,
            "methodKey": self.METHOD_KEY,
            "category": self.CATEGORY,
            "title": f"🎯 {self.METHOD_TITLE}（{src_name}）",
            "savedCsvPath": saved_csv,
            "part1": {
                "title": f"LDA 2D 與互動 3D 類別分離投影（目標：{target_col} · 可拖曳旋轉）",
                "summary": f"萃取 {n_comp} 個判別軸最大化 {n_classes} 類別分離度（右側 3D 空間支援 360° 旋轉檢視各類別分佈）。",
                "imageUrl": self._img_url(p1_path),
            },
            "part2": {"title": "判別軸解釋比例表", "columns": ["判別軸", "類別分離解釋比例"], "rows": rows},
            "part3": {"title": "LDA 2D / 3D 判別空間與報告", "imageUrl": self._img_url(p1_path), "apaSentence": apa},
            "librarySource": "psychai.data.data_preparation.preprocess_analyzers.LdaReductionAnalyzer",
        }


# ─────────────────────────────────────────────────────────────────────────────
# (3) Feature Engineering (Polynomial/Interactions, Selection/VIF, Aggregates)
# ─────────────────────────────────────────────────────────────────────────────


class PolyInteractionAnalyzer(BasePreprocessAnalyzer):
    METHOD_KEY = "poly_interaction"
    METHOD_TITLE = "多項式與交互作用特徵構造 (Polynomial & Interactions)"
    CATEGORY = "feature_eng"

    def run(
        self,
        run_mode: str = "full",
        variable_spec: Optional[Dict[str, Any]] = None,
        params: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        df, src_name, feat_cols, target_col = self._load_target_table(variable_spec)
        use_cols = feat_cols[:6]
        if len(use_cols) < 2:
            raise RuntimeError("交互作用特徵構造至少需要 2 個數值欄位。")

        sub = df[use_cols].apply(pd.to_numeric, errors="coerce")
        sub = sub.fillna(sub.median())
        X_std = StandardScaler().fit_transform(sub.values)
        poly = PolynomialFeatures(degree=2, include_bias=False)
        X_poly = poly.fit_transform(X_std)
        names = list(poly.get_feature_names_out(use_cols))
        new_mask = [i for i, n in enumerate(names) if n not in use_cols]
        new_names = [names[i] for i in new_mask]
        new_df = pd.DataFrame(X_poly[:, new_mask], columns=new_names, index=df.index)

        out_df = pd.concat([df.reset_index(drop=True), new_df.reset_index(drop=True)], axis=1)
        saved_csv = self._save_processed_csv(out_df, f"{self.METHOD_KEY}_features.csv")

        # Rank engineered features by variance or correlation with target
        scores = []
        if target_col and target_col in df.columns:
            y_num = pd.to_numeric(df[target_col], errors="coerce")
            if y_num.isna().all():
                y_num = pd.Series(pd.factorize(df[target_col].astype(str))[0], index=df.index, dtype=float)
            for n in new_names:
                valid = pd.concat([new_df[n], y_num], axis=1).dropna()
                r = abs(float(stats.pearsonr(valid.iloc[:, 0], valid.iloc[:, 1])[0])) if len(valid) >= 5 else 0.0
                scores.append((n, r, "Target |r|"))
        else:
            for n in new_names:
                scores.append((n, float(new_df[n].std()), "Feature SD"))
        scores.sort(key=lambda x: -x[1])
        top = scores[:10]

        fig3, ax3 = plt.subplots(figsize=(7.6, 3.8), dpi=220)
        ax3.barh(np.arange(len(top))[::-1], [x[1] for x in top], color="#0891b2", height=0.62)
        ax3.set_yticks(np.arange(len(top))[::-1])
        ax3.set_yticklabels([x[0][:26] for x in top], fontsize=8.4)
        ax3.set_xlabel(top[0][2] if top else "Score", fontsize=9.5, fontweight="bold")
        ax3.set_title(
            f"Top Engineered Interaction / Polynomial Features ({len(new_names)} created)",
            fontsize=10,
            fontweight="bold",
            loc="left",
        )
        ax3.spines["top"].set_visible(False)
        ax3.spines["right"].set_visible(False)
        plt.tight_layout()
        p3_path = self.fig_dir / "poly_part3_top.png"
        self._save_fig(fig3, p3_path)

        rows = [
            {"新構造特徵": n, "評估指標": metric, "數值": f"{val:.3f}", "標準差": f"{new_df[n].std():.3f}"}
            for n, val, metric in top
        ]
        apa = (
            f"Degree-2 polynomial and pairwise interaction feature engineering on {len(use_cols)} predictors ({src_name}) "
            f"generated {len(new_names)} new features; top candidate was '{top[0][0]}' ({top[0][2]} = {top[0][1]:.3f}). "
            f"Expanded dataset saved to {Path(saved_csv).name}."
        )
        return {
            "ok": True,
            "methodKey": self.METHOD_KEY,
            "category": self.CATEGORY,
            "title": f"✖️ {self.METHOD_TITLE}（{src_name}）",
            "savedCsvPath": saved_csv,
            "part1": {
                "title": "高價值交互作用／多項式特徵排行圖",
                "summary": f"由 {len(use_cols)} 個原始欄位自動構造 {len(new_names)} 個二次與交互特徵。",
                "imageUrl": self._img_url(p3_path),
            },
            "part2": {
                "title": "Top-10 新構造特徵摘要表",
                "columns": ["新構造特徵", "評估指標", "數值", "標準差"],
                "rows": rows,
            },
            "part3": {"title": "特徵構造診斷與輸出報告", "imageUrl": self._img_url(p3_path), "apaSentence": apa},
            "librarySource": "psychai.data.data_preparation.preprocess_analyzers.PolyInteractionAnalyzer",
        }


class FeatureSelectionAnalyzer(BasePreprocessAnalyzer):
    METHOD_KEY = "feature_selection"
    METHOD_TITLE = "特徵選擇與共線性篩除 (VIF & Mutual Info / RF Top-K)"
    CATEGORY = "feature_eng"

    def run(
        self,
        run_mode: str = "full",
        variable_spec: Optional[Dict[str, Any]] = None,
        params: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        p = params or {}
        top_k = int(p.get("top_k") or 6)
        df, src_name, feat_cols, target_col = self._load_target_table(variable_spec)
        if len(feat_cols) < 3:
            raise RuntimeError("特徵選擇與 VIF 篩除至少需要 3 個數值欄位。")

        sub = df[feat_cols].apply(pd.to_numeric, errors="coerce")
        sub = sub.fillna(sub.median()).fillna(0.0)
        X = StandardScaler().fit_transform(sub.values)

        # Step 1: Variance Screening
        raw_vars = np.var(sub.values, axis=0)
        low_var_cols = [feat_cols[i] for i in range(len(feat_cols)) if raw_vars[i] <= 1e-8]
        pass_var_cols = [c for c in feat_cols if c not in low_var_cols]

        # Step 2: Collinearity & VIF Pruning (VIF < 10 and pairwise |r| < 0.85)
        corr = np.corrcoef(X, rowvar=False)
        corr = np.nan_to_num(corr, nan=0.0)
        inv_c = np.linalg.pinv(corr + 1e-4 * np.eye(len(feat_cols)))
        vifs = np.maximum(1.0, np.diag(inv_c))
        high_vif_cols = [feat_cols[i] for i in range(len(feat_cols)) if vifs[i] >= 10.0]
        high_corr_pairs = []
        for i in range(len(feat_cols)):
            for j in range(i + 1, len(feat_cols)):
                if abs(corr[i, j]) >= 0.85:
                    high_corr_pairs.append(f"{feat_cols[i]}↔{feat_cols[j]} (r={corr[i, j]:+.2f})")

        # Step 3 (Univariate F / |r|), Step 4 (Mutual Information), Step 5 (L1 + Random Forest)
        uni_scores = np.zeros(len(feat_cols))
        mi_scores = np.zeros(len(feat_cols))
        l1_scores = np.zeros(len(feat_cols))
        rf_scores = np.zeros(len(feat_cols))
        uni_metric_lbl = "Variance"
        mode_lbl = "Unsupervised Variance / Low-VIF"
        if target_col and target_col in df.columns:
            y_raw = df[target_col]
            valid_mask = y_raw.notna().values
            Xv = X[valid_mask]
            yv = y_raw.loc[valid_mask]
            is_cls = (not pd.api.types.is_numeric_dtype(yv)) or (yv.nunique() <= 8)
            if is_cls and yv.nunique() >= 2:
                from sklearn.linear_model import LogisticRegression

                y_enc = pd.factorize(yv.astype(str))[0]
                uni_metric_lbl = "ANOVA F"
                for idx_c in range(len(feat_cols)):
                    grps = [Xv[y_enc == g, idx_c] for g in np.unique(y_enc) if np.sum(y_enc == g) >= 2]
                    if len(grps) >= 2:
                        f_v, _ = stats.f_oneway(*grps)
                        uni_scores[idx_c] = float(f_v) if np.isfinite(f_v) else 0.0
                mi_scores = mutual_info_classif(Xv, y_enc, random_state=42)
                try:
                    l1_m = LogisticRegression(penalty="l1", solver="saga", C=0.5, max_iter=500, random_state=42).fit(Xv, y_enc)
                    l1_scores = np.mean(np.abs(l1_m.coef_), axis=0)
                except Exception:
                    l1_scores = np.zeros(len(feat_cols))
                rf = RandomForestClassifier(n_estimators=80, max_depth=5, random_state=42).fit(Xv, y_enc)
                rf_scores = rf.feature_importances_
                mode_lbl = f"Supervised Classification ({target_col})"
            else:
                from sklearn.linear_model import LassoCV

                y_num = pd.to_numeric(yv, errors="coerce").fillna(0.0).values
                uni_metric_lbl = "Pearson |r|"
                for idx_c in range(len(feat_cols)):
                    if np.std(Xv[:, idx_c]) > 1e-12 and np.std(y_num) > 1e-12:
                        rv, _ = stats.pearsonr(Xv[:, idx_c], y_num)
                        uni_scores[idx_c] = abs(float(rv)) if np.isfinite(rv) else 0.0
                mi_scores = mutual_info_regression(Xv, y_num, random_state=42)
                try:
                    l1_m = LassoCV(cv=min(5, max(2, len(Xv) // 5)), random_state=42).fit(Xv, y_num)
                    l1_scores = np.abs(l1_m.coef_)
                except Exception:
                    l1_scores = np.zeros(len(feat_cols))
                rf = RandomForestRegressor(n_estimators=80, max_depth=5, random_state=42).fit(Xv, y_num)
                rf_scores = rf.feature_importances_
                mode_lbl = f"Supervised Regression ({target_col})"
        else:
            uni_scores = raw_vars / max(float(np.max(raw_vars)), 1e-8)
            rf_scores = raw_vars / max(float(np.sum(raw_vars)), 1e-8)

        def _norm01(arr: np.ndarray) -> np.ndarray:
            mx = float(np.max(arr)) if len(arr) else 0.0
            return arr / mx if mx > 1e-12 else np.zeros_like(arr)

        combined = 0.25 * _norm01(uni_scores) + 0.25 * _norm01(mi_scores) + 0.20 * _norm01(l1_scores) + 0.30 * _norm01(rf_scores)
        order = np.argsort(combined)[::-1]
        k_lim = max(2, min(top_k, len(feat_cols)))
        selected = [feat_cols[i] for i in order if vifs[i] < 10.0 and feat_cols[i] in pass_var_cols][:k_lim]
        if len(selected) < 2:
            selected = [feat_cols[i] for i in order][:k_lim]
        keep_cols = list(dict.fromkeys(([target_col] if target_col else []) + selected))
        saved_csv = self._save_processed_csv(df[keep_cols], f"{self.METHOD_KEY}_top{len(selected)}.csv")

        top_uni = [feat_cols[i] for i in np.argsort(uni_scores)[::-1][:k_lim]]
        top_mi = [feat_cols[i] for i in np.argsort(mi_scores)[::-1][:k_lim]]
        top_l1 = [feat_cols[i] for i in np.argsort(l1_scores)[::-1][:k_lim]]
        top_rf = [feat_cols[i] for i in np.argsort(rf_scores)[::-1][:k_lim]]

        selection_steps = [
            {
                "stepNo": 1,
                "methodName": "步驟 1 · 零變異／低資訊量篩查 (Variance Filter)",
                "criterion": "Var > 0",
                "summary": f"檢核 {len(feat_cols)} 欄，剔除 {len(low_var_cols)} 欄常數特徵，保留 {len(pass_var_cols)} 欄。",
                "topFeatures": pass_var_cols[:k_lim],
                "droppedCols": low_var_cols,
            },
            {
                "stepNo": 2,
                "methodName": "步驟 2 · 多重共線性與 VIF 篩除 (VIF < 10 & |r| < 0.85)",
                "criterion": "VIF < 10.0",
                "summary": (
                    f"檢出 {len(high_vif_cols)} 欄高共線特徵 (VIF≥10)"
                    + (f"；高相關配對：{', '.join(high_corr_pairs[:3])}" if high_corr_pairs else "；無 |r|≥0.85 極端共線配對。")
                ),
                "topFeatures": [c for c in feat_cols if c not in high_vif_cols][:k_lim],
                "droppedCols": high_vif_cols,
            },
            {
                "stepNo": 3,
                "methodName": f"步驟 3 · 單變量統計過濾 ({uni_metric_lbl})",
                "criterion": f"Top-{k_lim} {uni_metric_lbl}",
                "summary": "前段排序：" + "、".join(f"{c} ({uni_scores[feat_cols.index(c)]:.2f})" for c in top_uni[:5]),
                "topFeatures": top_uni,
                "droppedCols": [],
            },
            {
                "stepNo": 4,
                "methodName": "步驟 4 · 非線性互資訊篩選 (Mutual Information)",
                "criterion": f"Top-{k_lim} MI",
                "summary": "前段排序：" + "、".join(f"{c} ({mi_scores[feat_cols.index(c)]:.3f})" for c in top_mi[:5]),
                "topFeatures": top_mi,
                "droppedCols": [],
            },
            {
                "stepNo": 5,
                "methodName": "步驟 5 · 嵌入模型重要度 (L1 稀疏正則 + Random Forest)",
                "criterion": "L1 |coef| & RF Gini",
                "summary": (
                    "RF 前段：" + "、".join(f"{c} ({rf_scores[feat_cols.index(c)]:.3f})" for c in top_rf[:4])
                    + " ｜ L1 前段：" + "、".join(f"{c} ({l1_scores[feat_cols.index(c)]:.3f})" for c in top_l1[:3])
                ),
                "topFeatures": top_rf,
                "droppedCols": [],
            },
            {
                "stepNo": 6,
                "methodName": "步驟 6 · 多方法共識最終入選 (Multi-Method Consensus)",
                "criterion": f"VIF < 10 + 綜合加權 Top-{len(selected)}",
                "summary": f"綜合 5 種檢核最終保留 {len(selected)} 個高解釋力且低共線特徵：{', '.join(selected)}。",
                "topFeatures": selected,
                "droppedCols": [c for c in feat_cols if c not in selected],
            },
        ]

        # 4-panel multi-method comparison figure
        fig3, axes = plt.subplots(2, 2, figsize=(11.0, max(6.4, 0.38 * len(order) + 3.2)), dpi=220)
        y_pos = np.arange(len(order))
        y_lbls = [feat_cols[i][:18] for i in order]
        bar_cols = ["#059669" if feat_cols[i] in selected else "#94a3b8" for i in order]

        panels = [
            (axes[0, 0], [uni_scores[i] for i in order], uni_metric_lbl, f"A. Step 3: Univariate ({uni_metric_lbl})", bar_cols),
            (axes[0, 1], [mi_scores[i] for i in order], "Mutual Information", "B. Step 4: Mutual Information (Non-linear)", bar_cols),
            (axes[1, 0], [rf_scores[i] for i in order], "RF Importance", "C. Step 5: Embedded RF Importance", bar_cols),
            (
                axes[1, 1],
                [min(vifs[i], 20.0) for i in order],
                "VIF (capped at 20)",
                "D. Step 2: Collinearity Audit (VIF)",
                ["#dc2626" if vifs[i] >= 10 else ("#f59e0b" if vifs[i] >= 5 else "#2563eb") for i in order],
            ),
        ]
        for ax, vals_p, xl, ttl, cols_p in panels:
            ax.barh(y_pos[::-1], vals_p, color=cols_p, height=0.62)
            ax.set_yticks(y_pos[::-1])
            ax.set_yticklabels(y_lbls, fontsize=8.0)
            ax.set_xlabel(xl, fontsize=8.8, fontweight="bold")
            ax.set_title(ttl, fontsize=9.4, fontweight="bold", loc="left")
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
        axes[1, 1].axvline(5.0, color="#f59e0b", linestyle="--", linewidth=1.0)
        axes[1, 1].axvline(10.0, color="#dc2626", linestyle="--", linewidth=1.0)
        plt.tight_layout()
        p3_path = self.fig_dir / "featsel_part3_rank.png"
        self._save_fig(fig3, p3_path)

        rows = [
            {
                "特徵名稱": feat_cols[i],
                uni_metric_lbl: f"{uni_scores[i]:.3f}",
                "Mutual Info": f"{mi_scores[i]:.3f}",
                "L1 |β|": f"{l1_scores[i]:.3f}",
                "RF 重要度": f"{rf_scores[i]:.3f}",
                "VIF": f"{vifs[i]:.2f}",
                "綜合評分": f"{combined[i]:.3f}",
                "保留建議": "✅ 入選" if feat_cols[i] in selected else ("🚫 高共線" if vifs[i] >= 10 else "⚪ 備選"),
            }
            for i in order
        ]
        apa = (
            f"Multi-stage feature selection ({mode_lbl}) sequentially applied variance filtering, VIF collinearity screening "
            f"(VIF < 10), univariate {uni_metric_lbl}, Mutual Information, L1 sparsity, and Random Forest importance across "
            f"{len(feat_cols)} candidates, retaining {len(selected)} consensus predictors "
            f"({', '.join(selected[:5])}{'...' if len(selected) > 5 else ''}; saved to {Path(saved_csv).name})."
        )
        return {
            "ok": True,
            "methodKey": self.METHOD_KEY,
            "category": self.CATEGORY,
            "title": f"🎯 {self.METHOD_TITLE}（{src_name}）",
            "savedCsvPath": saved_csv,
            "selectionSteps": selection_steps,
            "part1": {
                "title": "多方法特徵選擇與 VIF 共線性四聯診斷圖",
                "summary": f"依序完成 6 步驟篩選（變異量 → VIF → {uni_metric_lbl} → MI → L1/RF → 共識），保留 {len(selected)}/{len(feat_cols)} 個特徵。",
                "imageUrl": self._img_url(p3_path),
            },
            "part2": {
                "title": "多方法特徵評分與共線性對照表",
                "columns": ["特徵名稱", uni_metric_lbl, "Mutual Info", "L1 |β|", "RF 重要度", "VIF", "綜合評分", "保留建議"],
                "rows": rows,
            },
            "part3": {"title": "多步驟特徵選擇總結與精簡資料表", "imageUrl": self._img_url(p3_path), "apaSentence": apa},
            "librarySource": "psychai.data.data_preparation.preprocess_analyzers.FeatureSelectionAnalyzer",
        }


class AggregateRatioAnalyzer(BasePreprocessAnalyzer):
    METHOD_KEY = "aggregate_ratio"
    METHOD_TITLE = "心理構念聚合與比率特徵 (Composite & Ratio Features)"
    CATEGORY = "feature_eng"

    def run(
        self,
        run_mode: str = "full",
        variable_spec: Optional[Dict[str, Any]] = None,
        params: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        df, src_name, feat_cols, _ = self._load_target_table(variable_spec)
        if len(feat_cols) < 2:
            raise RuntimeError("聚合與比率特徵至少需要 2 個數值欄位。")

        sub = df[feat_cols].apply(pd.to_numeric, errors="coerce")
        sub = sub.fillna(sub.median())
        z_df = (sub - sub.mean()) / sub.std(ddof=0).replace(0, 1.0)

        out_df = df.copy()
        out_df["fe_composite_z_mean"] = z_df.mean(axis=1)
        out_df["fe_composite_z_sum"] = z_df.sum(axis=1)
        out_df["fe_within_person_sd"] = z_df.std(axis=1, ddof=0)
        out_df["fe_max_minus_min"] = z_df.max(axis=1) - z_df.min(axis=1)
        # First-to-second feature safe ratio
        c0, c1 = feat_cols[0], feat_cols[1]
        denom = np.where(np.abs(sub[c1].values) < 1e-6, np.nan, sub[c1].values)
        ratio_col = f"fe_ratio_{c0[:10]}_to_{c1[:10]}"
        out_df[ratio_col] = pd.Series(sub[c0].values / denom).fillna(0.0).clip(-10, 10).values

        new_cols = ["fe_composite_z_mean", "fe_composite_z_sum", "fe_within_person_sd", "fe_max_minus_min", ratio_col]
        saved_csv = self._save_processed_csv(out_df, f"{self.METHOD_KEY}_composite.csv")

        fig3, axes = plt.subplots(1, 3, figsize=(10.2, 3.3), dpi=220)
        for ax, col, color in zip(axes, new_cols[:3], ["#2563eb", "#0f766e", "#7c3aed"]):
            ax.hist(out_df[col].dropna().values, bins=18, color=color, alpha=0.82, edgecolor="#fff")
            ax.set_title(col, fontsize=8.8, fontweight="bold")
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
        plt.tight_layout()
        p3_path = self.fig_dir / "aggregate_part3_dist.png"
        self._save_fig(fig3, p3_path)

        rows = [
            {
                "新構造聚合特徵": c,
                "均值": f"{out_df[c].mean():+.3f}",
                "標準差": f"{out_df[c].std():.3f}",
                "最小值": f"{out_df[c].min():+.3f}",
                "最大值": f"{out_df[c].max():+.3f}",
            }
            for c in new_cols
        ]
        apa = (
            f"Construct-level feature engineering on {len(feat_cols)} standardized variables ({src_name}, N = {len(df)}) "
            f"synthesized 5 aggregate/ratio indicators (composite Z-mean, Z-sum, within-person SD, range, and {ratio_col}; "
            f"saved to {Path(saved_csv).name})."
        )
        return {
            "ok": True,
            "methodKey": self.METHOD_KEY,
            "category": self.CATEGORY,
            "title": f"🧬 {self.METHOD_TITLE}（{src_name}）",
            "savedCsvPath": saved_csv,
            "part1": {
                "title": "聚合構念與個體內變異特徵分佈圖",
                "summary": f"已基於 {len(feat_cols)} 欄建立 5 個構念聚合與比率特徵。",
                "imageUrl": self._img_url(p3_path),
            },
            "part2": {
                "title": "新構造聚合／比率特徵描述統計表",
                "columns": ["新構造聚合特徵", "均值", "標準差", "最小值", "最大值"],
                "rows": rows,
            },
            "part3": {"title": "聚合特徵分佈與輸出報告", "imageUrl": self._img_url(p3_path), "apaSentence": apa},
            "librarySource": "psychai.data.data_preparation.preprocess_analyzers.AggregateRatioAnalyzer",
        }


PSYCHAI_PREPROCESS_REGISTRY = {
    "missing_impute": MissingImputeAnalyzer,
    "outlier_winsorize": OutlierWinsorizeAnalyzer,
    "scaling_transform": ScalingTransformAnalyzer,
    "encode_balance": EncodeBalanceAnalyzer,
    "pca_dr": PcaReductionAnalyzer,
    "tsne_dr": TsneReductionAnalyzer,
    "lda_dr": LdaReductionAnalyzer,
    "poly_interaction": PolyInteractionAnalyzer,
    "feature_selection": FeatureSelectionAnalyzer,
    "aggregate_ratio": AggregateRatioAnalyzer,
}


def get_psychai_preprocess_analyzer(
    method_key: str,
    project_id: str,
    data_roots: List[Path],
    output_dir: Path,
) -> BasePreprocessAnalyzer:
    cls = PSYCHAI_PREPROCESS_REGISTRY.get(method_key)
    if cls is None:
        raise ValueError(f"Unsupported preprocessing method: {method_key}")
    return cls(project_id=project_id, data_roots=data_roots, output_dir=output_dir)
