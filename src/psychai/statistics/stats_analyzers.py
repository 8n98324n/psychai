# Copyright (c) 2026 Ivan Liu.
# Licensed under the GNU Affero General Public License v3.0 (AGPL-3.0).
"""Reusable Strict-OOP Traditional Statistics Analyzers for psychai.

Each statistical method produces a transparent 3-part result for progressive card rendering:
  Part 1: Assumption / Distribution / Correlation visualization & diagnostics
  Part 2: Core statistical test table (estimates, SE, stat, p, effect size, 95% CI)
  Part 3: Publication-grade 300-DPI visual diagram (Path Diagram, Hierarchical ΔR² Plot,
          Bootstrap/Permutation Null Histogram, ICC Bar Chart, FDR Threshold Plot) + APA 7 sentence.
"""

from __future__ import annotations

import math
import re
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import quote

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


class BaseStatsAnalyzer(ABC):
    """Abstract base class for all traditional statistical analyzers in psychai."""

    METHOD_KEY: str = "generic"
    METHOD_TITLE: str = "統計分析"
    IS_HEAVY: bool = False
    EXCLUDE_DIRS = {"03_reference_baseline", "__pycache__", ".git", "node_modules"}

    def __init__(self, project_id: str, data_roots: List[Path], output_dir: Path) -> None:
        self.project_id = project_id
        self.data_roots = [Path(p) for p in data_roots if p and Path(p).exists()]
        self.output_dir = Path(output_dir)
        self.fig_dir = self.output_dir / "figures" / "stats"
        self.data_dir = self.output_dir / "data" / "stats"
        self.fig_dir.mkdir(parents=True, exist_ok=True)
        self.data_dir.mkdir(parents=True, exist_ok=True)

    def _img_url(self, p: Path) -> str:
        return f"/api/fs/image?path={quote(str(p.resolve()), safe='')}"

    def _is_excluded(self, p: Path) -> bool:
        parts = {part.lower() for part in p.parts}
        return any(ex in parts for ex in self.EXCLUDE_DIRS)

    def _discover_csvs(self) -> List[Path]:
        found, seen = [], set()
        search_roots = list(self.data_roots) + [self.output_dir / "data"]
        for root in search_roots:
            if not root.exists():
                continue
            files = [root] if root.is_file() else sorted(root.rglob("*.csv"))
            for fp in files:
                if not fp.is_file() or self._is_excluded(fp):
                    continue
                if "stats" in [x.lower() for x in fp.parts]:
                    continue
                rp = str(fp.resolve())
                if rp not in seen:
                    seen.add(rp)
                    found.append(fp)
        return found

    def _load_primary_numeric_table(self) -> Tuple[pd.DataFrame, str, List[str]]:
        """Find the richest participant-level numeric CSV (e.g. self-report, observer ratings, or extracted features)."""
        csvs = self._discover_csvs()
        best_df, best_name, best_cols, best_score = None, "", [], -1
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
        for fp in csvs:
            try:
                df = pd.read_csv(fp)
            except Exception:
                continue
            if len(df) < 8:
                continue
            num_cols = [
                c
                for c in df.columns
                if str(c).strip().lower() not in skip
                and not str(c).lower().startswith("unnamed")
                and pd.api.types.is_numeric_dtype(df[c])
                and df[c].dropna().nunique() >= 3
            ]
            if len(num_cols) < 2:
                continue
            nl = fp.name.lower()
            bonus = 20 if any(k in nl for k in ("selfreport", "questionnaire", "scale", "observer", "rating")) else 0
            if "features" in nl:
                bonus += 10
            score = bonus + min(len(num_cols), 12) + min(len(df) / 20.0, 10)
            if score > best_score:
                best_df, best_name, best_cols, best_score = df, fp.name, num_cols, score
        if best_df is None:
            raise RuntimeError("在階段 3 資料夾中找不到含多個連續數值變項的 CSV 表格，請先確認資料連結。")
        return best_df, best_name, best_cols

    def _load_grouped_table(self) -> Tuple[pd.DataFrame, str, str, str]:
        """Find a CSV with a categorical grouping column (2-6 groups) and a numeric DV column."""
        csvs = self._discover_csvs()
        # Prioritize psychological outcome / rating / label CSVs over transcript tables
        csvs.sort(
            key=lambda p: (
                (
                    0
                    if any(k in p.name.lower() for k in ("observer", "selfreport", "label", "score", "questionnaire"))
                    else (2 if "transcript" in p.name.lower() else 1)
                ),
                p.name.lower(),
            )
        )
        for fp in csvs:
            try:
                df = pd.read_csv(fp)
            except Exception:
                continue
            if len(df) < 10:
                continue
            cat_cols = [
                c
                for c in df.columns
                if 2 <= df[c].dropna().nunique() <= 6
                and not str(c).lower().startswith("unnamed")
                and str(c).lower() not in ("pid", "id", "participant_id", "export_row")
            ]
            num_cols = [
                c
                for c in df.columns
                if pd.api.types.is_numeric_dtype(df[c])
                and df[c].dropna().nunique() >= 4
                and str(c).lower() not in ("pid", "id", "participant_id", "export_row", "n_items_answered")
            ]
            # Prefer explicit condition/group/version/construct columns
            cat_cols.sort(
                key=lambda c: (
                    0 if any(k in str(c).lower() for k in ("cond", "group", "version", "construct", "label")) else 1
                )
            )
            for gcol in cat_cols:
                for dcol in num_cols:
                    if gcol == dcol:
                        continue
                    sub = df[[gcol, dcol]].dropna()
                    if len(sub) >= 10 and sub.groupby(gcol)[dcol].count().min() >= 3:
                        return sub, fp.name, str(gcol), str(dcol)
        # Fallback: median-split first numeric column of primary numeric table
        df, name, cols = self._load_primary_numeric_table()
        sub = df[[cols[0], cols[1]]].dropna().copy()
        med = float(sub[cols[0]].median())
        sub["_group"] = np.where(sub[cols[0]] > med, f"High {cols[0]}", f"Low {cols[0]}")
        return sub[["_group", cols[1]]], name, "_group", cols[1]

    @staticmethod
    def _save_fig(fig: plt.Figure, path: Path) -> None:
        from psychai.visualization.figure_engine import PsychAIFigureEngine

        PsychAIFigureEngine.save_figure(fig, path, dpi=240)

    @staticmethod
    def _draw_corr_heatmap(df: pd.DataFrame, cols: List[str], title: str, out_path: Path) -> None:
        plt.rcParams["font.family"] = "DejaVu Sans"
        corr = df[cols].corr()
        fig, ax = plt.subplots(figsize=(6.4, 4.8), dpi=220)
        im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
        ax.set_xticks(range(len(cols)))
        ax.set_yticks(range(len(cols)))
        short = [c[:16] for c in cols]
        ax.set_xticklabels(short, rotation=32, ha="right", fontsize=9)
        ax.set_yticklabels(short, fontsize=9)
        for i in range(len(cols)):
            for j in range(len(cols)):
                val = corr.values[i, j]
                ax.text(
                    j,
                    i,
                    f"{val:.2f}",
                    ha="center",
                    va="center",
                    fontsize=8.5,
                    color="white" if abs(val) > 0.55 else "#0f172a",
                    fontweight="bold",
                )
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Pearson r")
        ax.set_title(title, fontsize=10.5, fontweight="bold", loc="left")
        plt.tight_layout()
        BaseStatsAnalyzer._save_fig(fig, out_path)

    @staticmethod
    def _normalize_pid(val: Any) -> str:
        s = str(val or "").strip()
        if not s:
            return ""
        m = re.search(r"(\d{2,5})", s)
        return m.group(1).lstrip("0") or "0" if m else s.lower()

    def _load_specified_df(self, variable_spec: Optional[Dict[str, Any]]) -> Tuple[Optional[pd.DataFrame], str, str]:
        if not variable_spec:
            return None, "", ""
        tp = str(variable_spec.get("tablePath") or "").strip()
        if not tp:
            return None, "", ""
        p = Path(tp)
        if not p.exists() or not p.is_file():
            return None, "", ""
        try:
            df = pd.read_csv(p)
            return df, p.name, str(p.resolve())
        except Exception:
            return None, "", ""

    def _resolve_grouped_spec(self, variable_spec: Optional[Dict[str, Any]]) -> Tuple[pd.DataFrame, str, str, str]:
        df_spec, src_name, _ = self._load_specified_df(variable_spec)
        if df_spec is not None and variable_spec:
            gcol = str(variable_spec.get("groupCol") or "").strip()
            dcol = str(variable_spec.get("dv") or "").strip()
            if gcol in df_spec.columns and dcol in df_spec.columns and gcol != dcol:
                sub = df_spec[[gcol, dcol]].dropna().copy()
                sub[dcol] = pd.to_numeric(sub[dcol], errors="coerce")
                sub = sub.dropna()
                if len(sub) >= 6 and sub[gcol].nunique() >= 2:
                    return sub, src_name, gcol, dcol
                raise RuntimeError(
                    f"指定的分組變項「{gcol}」與應變項「{dcol}」在 {src_name} 中有效樣本不足（至少需 2 組、6 筆數值）。"
                )
        return self._load_grouped_table()

    def _resolve_numeric_spec(
        self,
        variable_spec: Optional[Dict[str, Any]],
        min_vars: int = 2,
    ) -> Tuple[pd.DataFrame, str, str, List[str], Optional[str]]:
        """Return (df, src_name, y_col, x_cols, m_col) honoring user/Stage12 variable_spec first."""
        if not variable_spec or not variable_spec.get("tablePath"):
            auto_rec = StatsVariableResolver(self.project_id, self.data_roots, self.output_dir).recommend({})
            if auto_rec.get("recommendedSpec"):
                variable_spec = auto_rec["recommendedSpec"]
        df_spec, src_name, _ = self._load_specified_df(variable_spec)
        if df_spec is not None and variable_spec:
            dv = str(variable_spec.get("dv") or "").strip()
            raw_ivs = variable_spec.get("ivs") or []
            if isinstance(raw_ivs, str):
                raw_ivs = [x.strip() for x in raw_ivs.split(",") if x.strip()]
            ivs = [c for c in raw_ivs if c in df_spec.columns and c != dv]
            med = str(variable_spec.get("mediator") or "").strip()
            if med not in df_spec.columns or med == dv:
                med = ""
            # Fallback to other numeric columns of the same table if ivs not enough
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
            num_cols = [
                c
                for c in df_spec.columns
                if str(c).strip().lower() not in skip
                and not str(c).lower().startswith("unnamed")
                and pd.api.types.is_numeric_dtype(df_spec[c])
                and df_spec[c].dropna().nunique() >= 3
            ]
            if not dv or dv not in df_spec.columns:
                dv = num_cols[0] if num_cols else ""
            if not ivs:
                ivs = [c for c in num_cols if c != dv and c != med][:4]
            if not med:
                rem = [c for c in num_cols if c != dv and c not in ivs]
                med = rem[0] if rem else (ivs[-1] if len(ivs) >= 2 else "")
            if dv and len(ivs) >= max(1, min_vars - 1):
                return df_spec, src_name, dv, ivs, (med or None)

        df, src_name, num_cols = self._load_primary_numeric_table()
        y_col = num_cols[0]
        x_cols = num_cols[1:5]
        m_col = num_cols[2] if len(num_cols) >= 3 else None
        return df, src_name, y_col, x_cols, m_col

    @staticmethod
    def _bh_fdr(pvals: List[float]) -> List[float]:
        arr = np.asarray(pvals, dtype=float)
        m = len(arr)
        if m == 0:
            return []
        order = np.argsort(arr)
        ranked = arr[order]
        q = ranked * m / np.arange(1, m + 1)
        q = np.minimum.accumulate(q[::-1])[::-1]
        out = np.empty(m, dtype=float)
        out[order] = np.clip(q, 0.0, 1.0)
        return [float(x) for x in out]

    @staticmethod
    def _holm_adjust(pvals: List[float]) -> List[float]:
        arr = np.asarray(pvals, dtype=float)
        m = len(arr)
        if m == 0:
            return []
        order = np.argsort(arr)
        ranked = arr[order]
        adj = np.maximum.accumulate(ranked * (m - np.arange(m)))
        out = np.empty(m, dtype=float)
        out[order] = np.clip(adj, 0.0, 1.0)
        return [float(x) for x in out]

    def _run_attached_robustness(
        self,
        table_rows: List[Dict[str, Any]],
        col_keys: Tuple[str, str, str, str],
        robustness_options: Optional[Dict[str, Any]],
        run_mode: str = "full",
        y_vals: Optional[np.ndarray] = None,
        group_vals: Optional[np.ndarray] = None,
        x_mat: Optional[np.ndarray] = None,
        raw_pvals: Optional[List[float]] = None,
    ) -> List[str]:
        """Append attached Bootstrap CI, Permutation empirical p, and Holm/BH-FDR rows into any primary model."""
        opts = robustness_options or {}
        notes: List[str] = []
        k_name, k_stat, k_p, k_eff = col_keys
        n_iter = 500 if run_mode == "pilot" else 5000
        rng = np.random.default_rng(42)

        if opts.get("bootstrap") and y_vals is not None and len(y_vals) >= 5:
            boots = rng.choice(y_vals, size=(n_iter, len(y_vals)), replace=True).mean(axis=1)
            lo, hi = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
            table_rows.append(
                {
                    k_name: f"🔁 附帶 Bootstrap 95% CI ({n_iter:,} 次)",
                    k_stat: f"M = {float(np.mean(y_vals)):.3f}, SE = {float(np.std(boots, ddof=1)):.3f}",
                    k_p: "-",
                    k_eff: f"95% CI [{lo:.3f}, {hi:.3f}]",
                }
            )
            notes.append(f"Bootstrap ({n_iter:,} 次): 95% CI [{lo:.3f}, {hi:.3f}]")

        if opts.get("permutation") and y_vals is not None and len(y_vals) >= 6:
            if group_vals is not None:
                uniq = list(dict.fromkeys(group_vals))
                if len(uniq) >= 2:
                    obs_f = float(stats.f_oneway(*[y_vals[group_vals == u] for u in uniq])[0])
                    cnt = 0
                    for _ in range(n_iter):
                        yp = rng.permutation(y_vals)
                        if float(stats.f_oneway(*[yp[group_vals == u] for u in uniq])[0]) >= obs_f:
                            cnt += 1
                    emp_p = (cnt + 1) / (n_iter + 1)
                    table_rows.append(
                        {
                            k_name: f"🎲 附帶 Permutation 置換檢定 ({n_iter:,} 次)",
                            k_stat: f"Observed F = {obs_f:.3f}",
                            k_p: f"emp p = {emp_p:.4f}",
                            k_eff: "非母數實證虛無分佈",
                        }
                    )
                    notes.append(f"Permutation ({n_iter:,} 次): emp p = {emp_p:.4f}")
            elif x_mat is not None and len(x_mat) == len(y_vals):
                X = np.asarray(x_mat, dtype=float)
                if X.ndim == 1:
                    X = X[:, None]
                X_aug = np.column_stack([np.ones(len(y_vals)), X])
                beta, *_ = np.linalg.lstsq(X_aug, y_vals, rcond=None)
                ss_res = float(np.sum((y_vals - X_aug @ beta) ** 2))
                ss_tot = float(np.sum((y_vals - np.mean(y_vals)) ** 2))
                obs_r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
                cnt = 0
                for _ in range(n_iter):
                    yp = rng.permutation(y_vals)
                    bp, *_ = np.linalg.lstsq(X_aug, yp, rcond=None)
                    sr = float(np.sum((yp - X_aug @ bp) ** 2))
                    if (1.0 - sr / ss_tot if ss_tot > 0 else 0.0) >= obs_r2:
                        cnt += 1
                emp_p = (cnt + 1) / (n_iter + 1)
                table_rows.append(
                    {
                        k_name: f"🎲 附帶 Permutation 置換檢定 ({n_iter:,} 次)",
                        k_stat: f"Observed R² = {obs_r2:.3f}",
                        k_p: f"emp p = {emp_p:.4f}",
                        k_eff: "模型整體解釋力置換檢定",
                    }
                )
                notes.append(f"Permutation ({n_iter:,} 次): R²={obs_r2:.3f}, emp p={emp_p:.4f}")

        if opts.get("fdr") and raw_pvals:
            q_fdr = self._bh_fdr(raw_pvals)
            p_holm = self._holm_adjust(raw_pvals)
            n_sig_fdr = sum(1 for q in q_fdr if q < 0.05)
            n_sig_holm = sum(1 for p in p_holm if p < 0.05)
            table_rows.append(
                {
                    k_name: f"🛡️ 附帶多重比較校正（{len(raw_pvals)} 條檢定）",
                    k_stat: f"min q(FDR) = {min(q_fdr):.4f}",
                    k_p: f"min p(Holm) = {min(p_holm):.4f}",
                    k_eff: f"FDR 顯著 {n_sig_fdr}/{len(raw_pvals)} · Holm 顯著 {n_sig_holm}/{len(raw_pvals)}",
                }
            )
            notes.append(f"多重校正：BH-FDR 顯著 {n_sig_fdr}/{len(raw_pvals)}，Holm 顯著 {n_sig_holm}/{len(raw_pvals)}")

        return notes

    @abstractmethod
    def run(
        self,
        run_mode: str = "full",
        n_iter: Optional[int] = None,
        variable_spec: Optional[Dict[str, Any]] = None,
        robustness_options: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Execute statistical analysis and return uniform 3-part card payload."""


class AnovaLmmAnalyzer(BaseStatsAnalyzer):
    METHOD_KEY = "anova_lmm"
    METHOD_TITLE = "ANOVA / 組間差異分析"

    def run(
        self,
        run_mode: str = "full",
        n_iter: Optional[int] = None,
        variable_spec: Optional[Dict[str, Any]] = None,
        robustness_options: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        df, src_name, gcol, dcol = self._resolve_grouped_spec(variable_spec)
        groups_dict = {str(k): g[dcol].astype(float).values for k, g in df.groupby(gcol)}
        g_names = list(groups_dict.keys())
        g_vals = list(groups_dict.values())

        # Part 1: Assumption diagnostics (2-panel: A. Residual Q-Q Normality Plot; B. Levene Group Residual Spread)
        lev_stat, lev_p = stats.levene(*g_vals)
        shapiro_notes = []
        residuals_all, res_groups = [], []
        for gn, arr in groups_dict.items():
            res_g = arr - float(np.mean(arr))
            residuals_all.append(res_g)
            res_groups.append(res_g)
            if 3 <= len(arr) <= 5000 and np.std(arr) > 0:
                sw_s, sw_p = stats.shapiro(arr)
                shapiro_notes.append(f"{gn}: W={sw_s:.3f} (p={sw_p:.3f})")
        all_res = np.concatenate(residuals_all) if residuals_all else np.array([0.0])

        fig1, (ax1a, ax1b) = plt.subplots(1, 2, figsize=(10.5, 3.8), dpi=220)
        (osm, osr), (slope, intercept, _) = stats.probplot(all_res, dist="norm")
        ax1a.scatter(osm, osr, color="#3C5488", alpha=0.72, s=26)
        ax1a.plot(osm, slope * np.asarray(osm) + intercept, color="#E64B35", linewidth=1.8)
        ax1a.set_xlabel("Theoretical Quantiles", fontsize=9.5, fontweight="bold")
        ax1a.set_ylabel("Model Residuals", fontsize=9.5, fontweight="bold")
        ax1a.set_title("A. Normality Diagnostic (Residual Q-Q Plot)", fontsize=10, fontweight="bold", loc="left")
        ax1a.spines["top"].set_visible(False)
        ax1a.spines["right"].set_visible(False)

        ax1b.boxplot(
            res_groups,
            widths=0.42,
            patch_artist=True,
            boxprops=dict(facecolor="#dbeafe", color="#1e3a8a"),
            medianprops=dict(color="#dc2626", linewidth=1.8),
        )
        ax1b.axhline(0, color="#64748b", linestyle="--", linewidth=1.0)
        ax1b.set_xticks(range(1, len(g_names) + 1))
        ax1b.set_xticklabels(g_names, fontsize=9, fontweight="bold")
        ax1b.set_ylabel("Centered Residuals", fontsize=9.5, fontweight="bold")
        ax1b.set_title(f"B. Homogeneity of Variance (Levene p={lev_p:.3f})", fontsize=10, fontweight="bold", loc="left")
        ax1b.spines["top"].set_visible(False)
        ax1b.spines["right"].set_visible(False)
        plt.tight_layout()
        p1_path = self.fig_dir / "anova_part1_dist.png"
        self._save_fig(fig1, p1_path)

        # Detect / construct a 2×2 Factorial ANOVA design (Factor A × Factor B) whenever possible
        fac_a_col = gcol
        fac_b_col: Optional[str] = None
        df_full, _, _ = self._load_specified_df(variable_spec)
        df_work = df_full.copy() if (df_full is not None and gcol in df_full.columns and dcol in df_full.columns) else df.copy()
        # 1) Look for a second categorical column (2–3 levels) distinct from fac_a_col
        for cand in df_work.columns:
            cs = str(cand)
            if cs in (fac_a_col, dcol) or cs.lower() in {"pid", "participant_id", "subject_id", "id", "filename"}:
                continue
            nunq = df_work[cand].dropna().nunique()
            if (not pd.api.types.is_numeric_dtype(df_work[cand]) or nunq <= 3) and 2 <= nunq <= 3:
                fac_b_col = cs
                break
        # 2) If no second categorical column exists, auto-create Factor B via median split on a secondary numeric predictor
        if fac_b_col is None:
            for cand in df_work.columns:
                cs = str(cand)
                if cs in (fac_a_col, dcol) or cs.lower() in {"pid", "participant_id", "subject_id", "id"}:
                    continue
                if pd.api.types.is_numeric_dtype(df_work[cand]) and df_work[cand].dropna().nunique() >= 4:
                    med_b = float(df_work[cand].median())
                    fac_b_col = f"{cs}_Level"
                    df_work[fac_b_col] = np.where(df_work[cand].astype(float) > med_b, "High", "Low")
                    break

        # Restrict Factor A & Factor B to top-2 levels for crisp 2×2 Factorial ANOVA when >= 2 levels exist
        use_2x2 = False
        if fac_b_col is not None and fac_b_col in df_work.columns:
            top2_a = df_work[fac_a_col].dropna().astype(str).value_counts().index[:2].tolist()
            top2_b = df_work[fac_b_col].dropna().astype(str).value_counts().index[:2].tolist()
            sub_2x2 = df_work[
                df_work[fac_a_col].astype(str).isin(top2_a) & df_work[fac_b_col].astype(str).isin(top2_b)
            ].copy()
            sub_2x2["_A"] = sub_2x2[fac_a_col].astype(str)
            sub_2x2["_B"] = sub_2x2[fac_b_col].astype(str)
            sub_2x2["_Y"] = pd.to_numeric(sub_2x2[dcol], errors="coerce")
            sub_2x2 = sub_2x2.dropna(subset=["_Y"])
            cell_counts = sub_2x2.groupby(["_A", "_B"]).size()
            if len(top2_a) == 2 and len(top2_b) == 2 and len(cell_counts) == 4 and int(cell_counts.min()) >= 2:
                use_2x2 = True

        if use_2x2:
            import statsmodels.api as sm
            import statsmodels.formula.api as smf

            ols_2x2 = smf.ols("_Y ~ C(_A) * C(_B)", data=sub_2x2).fit()
            anova_tbl = sm.stats.anova_lm(ols_2x2, typ=2)
            ss_res = float(anova_tbl.loc["Residual", "sum_sq"])
            df_res = int(anova_tbl.loc["Residual", "df"])

            def _row_stats(term: str) -> Tuple[float, int, float, float]:
                ss_t_v = float(anova_tbl.loc[term, "sum_sq"])
                df_t_v = int(anova_tbl.loc[term, "df"])
                f_v = float(anova_tbl.loc[term, "F"])
                p_v = float(anova_tbl.loc[term, "PR(>F)"])
                etap2 = ss_t_v / max(ss_t_v + ss_res, 1e-12)
                return f_v, df_t_v, p_v, etap2

            fa_f, fa_df, fa_p, fa_ep2 = _row_stats("C(_A)")
            fb_f, fb_df, fb_p, fb_ep2 = _row_stats("C(_B)")
            ab_f, ab_df, ab_p, ab_ep2 = _row_stats("C(_A):C(_B)")

            table_rows = [
                {
                    "項目": f"2×2 主效果 A ({fac_a_col})",
                    "統計量": f"F({fa_df}, {df_res}) = {fa_f:.3f}",
                    "p 值": f"{fa_p:.4f}",
                    "效果量 / CI": f"ηp² = {fa_ep2:.3f}",
                },
                {
                    "項目": f"2×2 主效果 B ({fac_b_col})",
                    "統計量": f"F({fb_df}, {df_res}) = {fb_f:.3f}",
                    "p 值": f"{fb_p:.4f}",
                    "效果量 / CI": f"ηp² = {fb_ep2:.3f}",
                },
                {
                    "項目": f"2×2 交互作用 ({fac_a_col} × {fac_b_col})",
                    "統計量": f"F({ab_df}, {df_res}) = {ab_f:.3f}",
                    "p 值": f"{ab_p:.4f}",
                    "效果量 / CI": f"ηp² = {ab_ep2:.3f}",
                },
            ]
            cell_order: List[Tuple[str, str, np.ndarray]] = []
            for a_lvl in top2_a:
                for b_lvl in top2_b:
                    arr = sub_2x2[(sub_2x2["_A"] == a_lvl) & (sub_2x2["_B"] == b_lvl)]["_Y"].values.astype(float)
                    cell_order.append((a_lvl, b_lvl, arr))
                    se = float(np.std(arr, ddof=1) / math.sqrt(len(arr))) if len(arr) > 1 else 0.0
                    m_v = float(np.mean(arr))
                    table_rows.append(
                        {
                            "項目": f"細格：{a_lvl} × {b_lvl} (n={len(arr)})",
                            "統計量": f"M = {m_v:.3f}, SD = {float(np.std(arr, ddof=1)):.3f}",
                            "p 值": "-",
                            "效果量 / CI": f"95% CI [{m_v - 1.96 * se:.3f}, {m_v + 1.96 * se:.3f}]",
                        }
                    )

            self._run_attached_robustness(
                table_rows,
                ("項目", "統計量", "p 值", "效果量 / CI"),
                robustness_options,
                run_mode=run_mode,
                y_vals=sub_2x2["_Y"].values,
                group_vals=(sub_2x2["_A"] + "×" + sub_2x2["_B"]).values,
                raw_pvals=[fa_p, fb_p, ab_p],
            )

            # Part 3: Enhanced 2-Panel 2×2 Factorial Visualization (A: Interaction Profile + Raw Points; B: Cell Box+Strip)
            rng_p = np.random.default_rng(42)
            fig3, (ax_int, ax_cell) = plt.subplots(1, 2, figsize=(11.6, 4.4), dpi=240)
            b_colors = ["#2563eb", "#dc2626"]
            b_markers = ["o", "s"]
            x_a = np.arange(2)
            for bi, b_lvl in enumerate(top2_b):
                means_b, cis_b = [], []
                for ai, a_lvl in enumerate(top2_a):
                    arr = sub_2x2[(sub_2x2["_A"] == a_lvl) & (sub_2x2["_B"] == b_lvl)]["_Y"].values.astype(float)
                    m_v = float(np.mean(arr))
                    ci_v = 1.96 * float(np.std(arr, ddof=1) / math.sqrt(len(arr))) if len(arr) > 1 else 0.0
                    means_b.append(m_v)
                    cis_b.append(ci_v)
                    jit = rng_p.uniform(-0.08, 0.08, size=len(arr)) + (bi - 0.5) * 0.14
                    ax_int.scatter(ai + jit, arr, color=b_colors[bi], alpha=0.25, s=20, edgecolors="none", zorder=2)
                offset = (bi - 0.5) * 0.14
                ax_int.errorbar(
                    x_a + offset,
                    means_b,
                    yerr=cis_b,
                    color=b_colors[bi],
                    marker=b_markers[bi],
                    markersize=8,
                    linewidth=2.4,
                    capsize=5,
                    label=f"{fac_b_col}: {b_lvl}",
                    zorder=4,
                )
                for ai, (mv, civ) in enumerate(zip(means_b, cis_b)):
                    ax_int.text(
                        ai + offset,
                        mv + civ + 0.03 * max(float(sub_2x2["_Y"].std()), 0.5),
                        f"{mv:.2f}",
                        ha="center",
                        va="bottom",
                        fontsize=8.6,
                        fontweight="bold",
                        color=b_colors[bi],
                    )
            ax_int.set_xticks(x_a)
            ax_int.set_xticklabels([f"{fac_a_col}\n{lvl}" for lvl in top2_a], fontsize=9.2, fontweight="bold")
            ax_int.set_ylabel(f"{dcol} (Mean ± 95% CI)", fontsize=9.8, fontweight="bold")
            int_sig = "*" if ab_p < 0.05 else "n.s."
            ax_int.set_title(
                f"A. 2×2 Interaction ({fac_a_col} × {fac_b_col})\nF({ab_df},{df_res})={ab_f:.2f}, p={ab_p:.4f} ({int_sig}), ηp²={ab_ep2:.3f}",
                fontsize=9.6,
                fontweight="bold",
                loc="left",
            )
            ax_int.legend(frameon=False, fontsize=8.4, loc="best")
            ax_int.spines["top"].set_visible(False)
            ax_int.spines["right"].set_visible(False)

            cell_labels = [f"{a[:9]}\n× {b[:9]}" for a, b, _ in cell_order]
            cell_arrays = [arr for _, _, arr in cell_order]
            cell_cols = ["#93c5fd", "#fca5a5", "#3b82f6", "#ef4444"]
            bp = ax_cell.boxplot(
                cell_arrays,
                widths=0.48,
                patch_artist=True,
                showfliers=False,
                medianprops=dict(color="#0f172a", linewidth=1.8),
            )
            for patch, cc in zip(bp["boxes"], cell_cols):
                patch.set_facecolor(cc)
                patch.set_alpha(0.45)
                patch.set_edgecolor("#0f172a")
            for ci_idx, (arr, cc) in enumerate(zip(cell_arrays, cell_cols), start=1):
                jit = rng_p.uniform(-0.14, 0.14, size=len(arr))
                ax_cell.scatter(ci_idx + jit, arr, color=cc, alpha=0.72, s=22, edgecolors="#1e293b", linewidths=0.35, zorder=3)
                ax_cell.scatter([ci_idx], [float(np.mean(arr))], color="#0f172a", marker="D", s=36, zorder=5)
            ax_cell.set_xticks(range(1, 5))
            ax_cell.set_xticklabels(cell_labels, fontsize=8.4, fontweight="bold")
            ax_cell.set_ylabel(dcol, fontsize=9.8, fontweight="bold")
            ax_cell.set_title(
                f"B. 2×2 Cell Distributions (N={len(sub_2x2)})\nMain A p={fa_p:.3f} | Main B p={fb_p:.3f}",
                fontsize=9.6,
                fontweight="bold",
                loc="left",
            )
            ax_cell.spines["top"].set_visible(False)
            ax_cell.spines["right"].set_visible(False)
            plt.tight_layout()
            p3_path = self.fig_dir / "anova_part3_means.png"
            self._save_fig(fig3, p3_path)

            apa = (
                f"A 2 × 2 factorial ANOVA ({fac_a_col} × {fac_b_col}) on {dcol} (N = {len(sub_2x2)}) revealed "
                f"a {'significant' if fa_p < 0.05 else 'non-significant'} main effect of {fac_a_col}, F({fa_df}, {df_res}) = {fa_f:.2f}, p = {fa_p:.4f}, ηp² = {fa_ep2:.3f}, "
                f"a {'significant' if fb_p < 0.05 else 'non-significant'} main effect of {fac_b_col}, F({fb_df}, {df_res}) = {fb_f:.2f}, p = {fb_p:.4f}, ηp² = {fb_ep2:.3f}, "
                f"and a {'significant' if ab_p < 0.05 else 'non-significant'} interaction, F({ab_df}, {df_res}) = {ab_f:.2f}, p = {ab_p:.4f}, ηp² = {ab_ep2:.3f}."
            )
            return {
                "ok": True,
                "methodKey": self.METHOD_KEY,
                "title": f"📊 2×2 因子變異數分析 (2×2 Factorial ANOVA · {src_name})",
                "part1": {
                    "title": "資料分佈與前提假設檢核（Shapiro-Wilk / Levene）",
                    "summary": f"變異數齊性 Levene F={lev_stat:.3f}, p={lev_p:.3f} ｜ 2×2 因子：{fac_a_col} × {fac_b_col}",
                    "imageUrl": self._img_url(p1_path),
                },
                "part2": {
                    "title": "2×2 ANOVA 主效果、交互作用與四細格描述統計表",
                    "columns": ["項目", "統計量", "p 值", "效果量 / CI"],
                    "rows": table_rows,
                },
                "part3": {
                    "title": "2×2 交互作用折線圖與四細格分佈對照圖",
                    "imageUrl": self._img_url(p3_path),
                    "apaSentence": apa,
                },
                "usedVariables": {"tableName": src_name, "groupCol": f"{fac_a_col} × {fac_b_col}", "dv": dcol},
                "librarySource": "psychai.statistics.stats_analyzers.AnovaLmmAnalyzer",
            }

        # Fallback: One-way ANOVA + Effect Size
        f_stat, p_val = stats.f_oneway(*g_vals)
        grand_mean = float(df[dcol].astype(float).mean())
        ss_b = sum(len(a) * (float(np.mean(a)) - grand_mean) ** 2 for a in g_vals)
        ss_t = float(np.sum((df[dcol].astype(float).values - grand_mean) ** 2))
        eta2 = ss_b / ss_t if ss_t > 0 else 0.0
        df1, df2 = len(g_vals) - 1, len(df) - len(g_vals)

        table_rows = [
            {
                "項目": f"Omnibus ANOVA ({gcol} → {dcol})",
                "統計量": f"F({df1}, {df2}) = {float(f_stat):.3f}",
                "p 值": f"{float(p_val):.4f}",
                "效果量 / CI": f"η² = {eta2:.3f}",
            }
        ]
        for gn, arr in groups_dict.items():
            se = float(np.std(arr, ddof=1) / math.sqrt(len(arr))) if len(arr) > 1 else 0.0
            table_rows.append(
                {
                    "項目": f"組別：{gn} (n={len(arr)})",
                    "統計量": f"M = {float(np.mean(arr)):.3f}, SD = {float(np.std(arr, ddof=1)):.3f}",
                    "p 值": "-",
                    "效果量 / CI": f"95% CI [{float(np.mean(arr) - 1.96 * se):.3f}, {float(np.mean(arr) + 1.96 * se):.3f}]",
                }
            )

        # Pairwise post-hoc p-values for attached FDR/Holm correction
        pair_pvals = []
        for i in range(len(g_names)):
            for j in range(i + 1, len(g_names)):
                if len(g_vals[i]) >= 2 and len(g_vals[j]) >= 2:
                    _, pp = stats.ttest_ind(g_vals[i], g_vals[j], equal_var=False)
                    if np.isfinite(pp):
                        pair_pvals.append(float(pp))
        self._run_attached_robustness(
            table_rows,
            ("項目", "統計量", "p 值", "效果量 / CI"),
            robustness_options,
            run_mode=run_mode,
            y_vals=df[dcol].astype(float).values,
            group_vals=df[gcol].astype(str).values,
            raw_pvals=pair_pvals or [float(p_val)],
        )

        # Part 3: Group means with 95% CI error bars
        fig3, ax3 = plt.subplots(figsize=(6.8, 3.8), dpi=220)
        means = [float(np.mean(a)) for a in g_vals]
        ci95 = [1.96 * float(np.std(a, ddof=1) / math.sqrt(len(a))) if len(a) > 1 else 0.0 for a in g_vals]
        colors = ["#3C5488", "#00A087", "#E64B35", "#F39B7F", "#8491B4", "#4DBBD5"]
        bars = ax3.bar(
            g_names,
            means,
            yerr=ci95,
            capsize=5,
            color=[colors[i % len(colors)] for i in range(len(g_names))],
            edgecolor="#0f172a",
            linewidth=0.8,
        )
        for b, m_v in zip(bars, means):
            ax3.text(
                b.get_x() + b.get_width() / 2,
                m_v + max(ci95) * 0.15 + 0.03,
                f"{m_v:.2f}",
                ha="center",
                va="bottom",
                fontsize=9.5,
                fontweight="bold",
            )
        ax3.set_ylabel(f"{dcol} (Mean ± 95% CI)", fontsize=10, fontweight="bold")
        ax3.set_title(
            f"One-way ANOVA: F({df1}, {df2}) = {float(f_stat):.2f}, p = {float(p_val):.4f}, η² = {eta2:.3f}",
            fontsize=10.5,
            fontweight="bold",
            loc="left",
        )
        ax3.spines["top"].set_visible(False)
        ax3.spines["right"].set_visible(False)
        p3_path = self.fig_dir / "anova_part3_means.png"
        self._save_fig(fig3, p3_path)

        apa = f"One-way ANOVA revealed a {'statistically significant' if p_val < 0.05 else 'non-significant'} effect of {gcol} on {dcol}, F({df1}, {df2}) = {float(f_stat):.2f}, p = {float(p_val):.4f}, η² = {eta2:.3f}."
        return {
            "ok": True,
            "methodKey": self.METHOD_KEY,
            "title": f"📊 {self.METHOD_TITLE}（{src_name}）",
            "part1": {
                "title": "資料分佈與前提假設檢核（Shapiro-Wilk / Levene）",
                "summary": f"變異數齊性 Levene F={lev_stat:.3f}, p={lev_p:.3f} ｜ 常態性：{'；'.join(shapiro_notes[:4])}",
                "imageUrl": self._img_url(p1_path),
            },
            "part2": {
                "title": "核心 ANOVA 與各組描述統計表",
                "columns": ["項目", "統計量", "p 值", "效果量 / CI"],
                "rows": table_rows,
            },
            "part3": {
                "title": "組間均值 95% CI 比較圖與 APA 7 報告句",
                "imageUrl": self._img_url(p3_path),
                "apaSentence": apa,
            },
            "usedVariables": {"tableName": src_name, "groupCol": gcol, "dv": dcol},
            "librarySource": "psychai.statistics.stats_analyzers.AnovaLmmAnalyzer",
        }


class HierarchicalRegressionAnalyzer(BaseStatsAnalyzer):
    """Hierarchical Linear Regression (Block 1 -> Block 2 -> Block 3) with ΔR² Progression & β Forest Diagram."""

    METHOD_KEY = "hierarchical_reg"
    METHOD_TITLE = "階層迴歸分析 (Hierarchical Regression)"

    def run(
        self,
        run_mode: str = "full",
        n_iter: Optional[int] = None,
        variable_spec: Optional[Dict[str, Any]] = None,
        robustness_options: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        import statsmodels.api as sm

        df, src_name, y_col, x_cols, _ = self._resolve_numeric_spec(variable_spec, min_vars=3)
        x_cols = [c for c in x_cols if c != y_col][:5]
        use_cols = [y_col] + x_cols
        sub = df[use_cols].apply(pd.to_numeric, errors="coerce").dropna().astype(float)
        if len(sub) < 10 or len(use_cols) < 3:
            raise RuntimeError(
                f"階層迴歸至少需要 1 個應變項與 2 個自變項（且有效樣本 ≥ 10）；目前為 Y={y_col}, X={x_cols}, N={len(sub)}。"
            )
        # Standardize all columns for comparable standardized β
        sub_z = (sub - sub.mean()) / sub.std(ddof=0).replace(0, 1.0)

        # Part 1: Correlation matrix heatmap
        p1_path = self.fig_dir / "hierarchical_part1_corr.png"
        self._draw_corr_heatmap(sub, use_cols, f"Hierarchical Regression Predictors Correlation ({src_name})", p1_path)

        # Build sequential hierarchical blocks
        blocks: List[Tuple[str, List[str]]] = []
        blocks.append(("Step 1 (基礎控制)", x_cols[:1]))
        if len(x_cols) >= 2:
            blocks.append(("Step 2 (+核心預測)", x_cols[:2]))
        if len(x_cols) >= 3:
            blocks.append(("Step 3 (+延伸變項)", x_cols[: min(4, len(x_cols))]))

        table_rows = []
        r2_list, dr2_list, step_labels = [], [], []
        prev_r2, prev_df_resid = 0.0, len(sub) - 1
        final_model = None

        for step_name, cols_in in blocks:
            X = sm.add_constant(sub_z[cols_in])
            model = sm.OLS(sub_z[y_col], X).fit()
            final_model = model
            r2 = float(model.rsquared)
            dr2 = r2 - prev_r2
            df_diff = max(1, int(prev_df_resid - model.df_resid))
            df_f = (dr2 / df_diff) / max((1.0 - r2) / max(model.df_resid, 1), 1e-9)
            p_change = float(1.0 - stats.f.cdf(df_f, df_diff, max(model.df_resid, 1)))
            r2_list.append(r2)
            dr2_list.append(dr2)
            step_labels.append(step_name.split(" ")[0] + " " + step_name.split(" ")[1])
            table_rows.append(
                {
                    "階層 / 變項": f"{step_name} [{', '.join(cols_in)}]",
                    "R² / β": f"R² = {r2:.3f} (Adj. {float(model.rsquared_adj):.3f})",
                    "ΔR² / SE": f"ΔR² = +{dr2:.3f}",
                    "F / t 與 p 值": f"ΔF({df_diff}, {int(model.df_resid)}) = {df_f:.2f}, p = {p_change:.4f}",
                }
            )
            prev_r2, prev_df_resid = r2, model.df_resid

        # Add final-step predictor β coefficients
        beta_names, beta_vals, beta_errs, beta_ps = [], [], [], []
        if final_model is not None:
            for col in blocks[-1][1]:
                b_val = float(final_model.params[col])
                se_val = float(final_model.bse[col])
                t_val = float(final_model.tvalues[col])
                p_val = float(final_model.pvalues[col])
                beta_names.append(col)
                beta_vals.append(b_val)
                beta_errs.append(1.96 * se_val)
                beta_ps.append(p_val)
                table_rows.append(
                    {
                        "階層 / 變項": f"  └ 預測變項：{col}",
                        "R² / β": f"β = {b_val:+.3f}",
                        "ΔR² / SE": f"SE = {se_val:.3f}",
                        "F / t 與 p 值": f"t = {t_val:+.2f}, p = {p_val:.4f}",
                    }
                )

        # Part 3: Enhanced 2-Panel Hierarchical Regression Figure
        # Panel A: Stacked Cumulative R² / ΔR² Waterfall + Adjusted R² + ΔF/p Callouts
        # Panel B: Clean Standardized β Forest Plot with 95% CI and right-aligned annotations
        fig3, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6), dpi=240, gridspec_kw={"width_ratios": [1.05, 1.15]})
        xs = np.arange(len(r2_list))
        step_colors = ["#93c5fd", "#3b82f6", "#1d4ed8", "#312e81"]
        adj_r2_list = []
        p_chg_list = []
        # Reconstruct adj_r2 and p_change per block for rich annotations
        prev_r2_a, prev_df_a = 0.0, len(sub) - 1
        for _, cols_in in blocks:
            m_tmp = sm.OLS(sub_z[y_col], sm.add_constant(sub_z[cols_in])).fit()
            r2_t = float(m_tmp.rsquared)
            dr2_t = r2_t - prev_r2_a
            dfd = max(1, int(prev_df_a - m_tmp.df_resid))
            df_fv = (dr2_t / dfd) / max((1.0 - r2_t) / max(m_tmp.df_resid, 1), 1e-9)
            p_chg_list.append(float(1.0 - stats.f.cdf(df_fv, dfd, max(m_tmp.df_resid, 1))))
            adj_r2_list.append(max(0.0, float(m_tmp.rsquared_adj)))
            prev_r2_a, prev_df_a = r2_t, m_tmp.df_resid

        # Stacked waterfall bars: base (previous R²) + incremental ΔR² highlight
        for i in range(len(r2_list)):
            base_h = r2_list[i - 1] if i > 0 else 0.0
            inc_h = max(0.0, r2_list[i] - base_h)
            if base_h > 0:
                ax1.bar(i, base_h, color="#cbd5e1", width=0.52, edgecolor="#334155", linewidth=0.7, label="Prior Block R²" if i == 1 else None)
            ax1.bar(
                i,
                inc_h,
                bottom=base_h,
                color=step_colors[i % len(step_colors)],
                width=0.52,
                edgecolor="#0f172a",
                linewidth=0.9,
                label=f"Block {i + 1} ΔR²",
            )
            star = "***" if p_chg_list[i] < 0.001 else ("**" if p_chg_list[i] < 0.01 else ("*" if p_chg_list[i] < 0.05 else "n.s."))
            lbl = f"R²={r2_list[i]:.3f}\nΔR²=+{dr2_list[i]:.3f} ({star})" if i > 0 else f"R²={r2_list[i]:.3f}\n({star})"
            ax1.text(i, r2_list[i] + 0.025, lbl, ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#0f172a")
        ax1.plot(xs, adj_r2_list, color="#dc2626", marker="D", markersize=6, linewidth=1.8, linestyle="--", label="Adjusted R²")
        ax1.set_xticks(xs)
        ax1.set_xticklabels([f"Block {i + 1}\n(k={len(blocks[i][1])})" for i in range(len(r2_list))], fontsize=8.8, fontweight="bold")
        ax1.set_ylim(0, min(1.18, max(r2_list) + 0.26))
        ax1.set_ylabel("Explained Variance (R²)", fontsize=9.8, fontweight="bold")
        ax1.set_title(f"A. Hierarchical ΔR² Waterfall → {y_col}", fontsize=10.2, fontweight="bold", loc="left")
        ax1.legend(frameon=False, fontsize=7.8, loc="upper left")
        ax1.spines["top"].set_visible(False)
        ax1.spines["right"].set_visible(False)

        y_pos = np.arange(len(beta_names))
        ax2.axvspan(-0.05, 0.05, color="#f1f5f9", alpha=0.8, zorder=0)
        ax2.axvline(0, color="#475569", linestyle="--", linewidth=1.1, zorder=1)
        cols_c = ["#dc2626" if p < 0.05 else "#3C5488" for p in beta_ps]
        x_lo = min([b - e for b, e in zip(beta_vals, beta_errs)] + [-0.3])
        x_hi = max([b + e for b, e in zip(beta_vals, beta_errs)] + [0.3])
        x_span = max(x_hi - x_lo, 0.6)
        for yp, bv, ev, cc, pv in zip(y_pos, beta_vals, beta_errs, cols_c, beta_ps):
            ax2.errorbar(
                [bv],
                [yp],
                xerr=[[ev], [ev]],
                fmt="o",
                color=cc,
                ecolor=cc,
                elinewidth=2.0,
                capsize=4,
                markersize=7.5,
                zorder=4,
            )
            star = "***" if pv < 0.001 else ("**" if pv < 0.01 else ("*" if pv < 0.05 else ""))
            ax2.text(
                x_hi + 0.05 * x_span,
                yp,
                f"β={bv:+.2f}{star} (p={pv:.3f})",
                va="center",
                ha="left",
                fontsize=8.4,
                fontweight="bold" if pv < 0.05 else "normal",
                color=cc,
            )
        ax2.set_xlim(x_lo - 0.08 * x_span, x_hi + 0.58 * x_span)
        ax2.set_yticks(y_pos)
        ax2.set_yticklabels([bn[:18] for bn in beta_names], fontsize=9.2, fontweight="bold")
        ax2.invert_yaxis()
        ax2.set_xlabel("Standardized β (95% CI)", fontsize=9.8, fontweight="bold")
        ax2.set_title("B. Full-Model Standardized β Forest Plot", fontsize=10.2, fontweight="bold", loc="left")
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(False)
        plt.tight_layout()
        p3_path = self.fig_dir / "hierarchical_part3_diagram.png"
        self._save_fig(fig3, p3_path)

        self._run_attached_robustness(
            table_rows,
            ("階層 / 變項", "R² / β", "ΔR² / SE", "F / t 與 p 值"),
            robustness_options,
            run_mode=run_mode,
            y_vals=sub[y_col].values,
            x_mat=sub[x_cols[: min(4, len(x_cols))]].values,
            raw_pvals=beta_ps,
        )
        apa = f"Hierarchical multiple regression predicting {y_col} (N = {len(sub)}) showed that the final model accounted for R² = {r2_list[-1]:.3f} of variance (final step ΔR² = {dr2_list[-1]:.3f})."
        return {
            "ok": True,
            "methodKey": self.METHOD_KEY,
            "title": f"📶 {self.METHOD_TITLE}（{src_name} · 應變項 {y_col}）",
            "part1": {
                "title": "各階層變項相關矩陣與樣本檢核",
                "summary": f"有效樣本 N = {len(sub)}，共建立 {len(blocks)} 個階層區塊預測 {y_col}。",
                "imageUrl": self._img_url(p1_path),
            },
            "part2": {
                "title": "階層迴歸模型增量（R² / ΔR² / ΔF）與標準化係數表",
                "columns": ["階層 / 變項", "R² / β", "ΔR² / SE", "F / t 與 p 值"],
                "rows": table_rows,
            },
            "part3": {
                "title": "階層 ΔR² 遞進圖與標準化 β 森林圖",
                "imageUrl": self._img_url(p3_path),
                "apaSentence": apa,
            },
            "usedVariables": {"tableName": src_name, "dv": y_col, "ivs": x_cols},
            "librarySource": "psychai.statistics.stats_analyzers.HierarchicalRegressionAnalyzer",
        }


class PathSemAnalyzer(BaseStatsAnalyzer):
    """Path Analysis / SEM with real standardized path coefficients and publication-grade Path Diagram."""

    METHOD_KEY = "sem_lavaan"
    METHOD_TITLE = "路徑分析 / 結構方程模型 (Path / SEM)"

    def run(
        self,
        run_mode: str = "full",
        n_iter: Optional[int] = None,
        variable_spec: Optional[Dict[str, Any]] = None,
        robustness_options: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        import statsmodels.api as sm

        df, src_name, y1, x_cols, m1 = self._resolve_numeric_spec(variable_spec, min_vars=3)
        x_clean = [c for c in x_cols if c != y1 and c != m1]
        if not m1 or m1 == y1:
            if len(x_clean) >= 2:
                m1 = x_clean[-1]
                x_clean = x_clean[:-1]
        if not m1 or not x_clean:
            raise RuntimeError(
                f"路徑分析／SEM 至少需要 1 個應變項 (Y)、1 個自變項 (X) 與 1 個中介變項 (M)；目前為 Y={y1}, X={x_clean}, M={m1}。"
            )
        x_use = x_clean[:2]
        use_cols = [y1] + x_use + [m1]
        sub = df[use_cols].apply(pd.to_numeric, errors="coerce").dropna().astype(float)
        if len(sub) < 10:
            raise RuntimeError(f"路徑分析有效樣本不足（N={len(sub)} < 10），請檢查所選變項 {use_cols}。")
        sub_z = (sub - sub.mean()) / sub.std(ddof=0).replace(0, 1.0)

        # Part 1: Correlation heatmap
        p1_path = self.fig_dir / "path_sem_part1_corr.png"
        self._draw_corr_heatmap(sub, use_cols, f"Path Analysis Variable Correlations ({src_name})", p1_path)

        # Define clean recursive path model: X1 (+ X2) -> M1, X1 (+ X2) + M1 -> Y1
        if len(x_use) >= 2:
            x1, x2 = x_use[0], x_use[1]
            mod_m = sm.OLS(sub_z[m1], sm.add_constant(sub_z[[x1, x2]])).fit()
            mod_y = sm.OLS(sub_z[y1], sm.add_constant(sub_z[[x1, x2, m1]])).fit()
            paths = [
                (x1, m1, float(mod_m.params[x1]), float(mod_m.bse[x1]), float(mod_m.pvalues[x1])),
                (x2, m1, float(mod_m.params[x2]), float(mod_m.bse[x2]), float(mod_m.pvalues[x2])),
                (m1, y1, float(mod_y.params[m1]), float(mod_y.bse[m1]), float(mod_y.pvalues[m1])),
                (x1, y1, float(mod_y.params[x1]), float(mod_y.bse[x1]), float(mod_y.pvalues[x1])),
                (x2, y1, float(mod_y.params[x2]), float(mod_y.bse[x2]), float(mod_y.pvalues[x2])),
            ]
            node_pos = {x1: (0.14, 0.75), x2: (0.14, 0.25), m1: (0.52, 0.50), y1: (0.86, 0.50)}
        else:
            x1 = x_use[0]
            mod_m = sm.OLS(sub_z[m1], sm.add_constant(sub_z[[x1]])).fit()
            mod_y = sm.OLS(sub_z[y1], sm.add_constant(sub_z[[x1, m1]])).fit()
            paths = [
                (x1, m1, float(mod_m.params[x1]), float(mod_m.bse[x1]), float(mod_m.pvalues[x1])),
                (m1, y1, float(mod_y.params[m1]), float(mod_y.bse[m1]), float(mod_y.pvalues[m1])),
                (x1, y1, float(mod_y.params[x1]), float(mod_y.bse[x1]), float(mod_y.pvalues[x1])),
            ]
            node_pos = {x1: (0.15, 0.30), m1: (0.50, 0.78), y1: (0.85, 0.30)}

        r2_m, r2_y = float(mod_m.rsquared), float(mod_y.rsquared)
        table_rows = [
            {
                "路徑 (Path)": f"{src} → {dst}",
                "標準化 β": f"{b:+.3f}",
                "SE": f"{se:.3f}",
                "p 值與顯著性": f"p = {pv:.4f}"
                + (" ***" if pv < 0.001 else " **" if pv < 0.01 else " *" if pv < 0.05 else " (n.s.)"),
            }
            for src, dst, b, se, pv in paths
        ]
        table_rows.append(
            {
                "路徑 (Path)": f"模型解釋力 R² ({m1} / {y1})",
                "標準化 β": f"R²={r2_m:.3f} / {r2_y:.3f}",
                "SE": "-",
                "p 值與顯著性": f"N = {len(sub)}",
            }
        )
        self._run_attached_robustness(
            table_rows,
            ("路徑 (Path)", "標準化 β", "SE", "p 值與顯著性"),
            robustness_options,
            run_mode=run_mode,
            y_vals=sub[y1].values,
            x_mat=sub[x_use + [m1]].values,
            raw_pvals=[pv for _, _, _, _, pv in paths],
        )

        # Part 3: Draw clean vector Path Diagram with FancyBboxPatch + FancyArrowPatch
        fig3, ax = plt.subplots(figsize=(9.0, 4.6), dpi=240)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")

        r2_map = {m1: r2_m, y1: r2_y}
        for name, (cx, cy) in node_pos.items():
            fc = "#dbeafe" if name == y1 else ("#ccfbf1" if name == m1 else "#f1f5f9")
            ec = "#1d4ed8" if name == y1 else ("#0f766e" if name == m1 else "#334155")
            box = mpatches.FancyBboxPatch(
                (cx - 0.11, cy - 0.09),
                0.22,
                0.18,
                boxstyle="round,pad=0.02,rounding_size=0.03",
                facecolor=fc,
                edgecolor=ec,
                linewidth=2.0,
                zorder=3,
            )
            ax.add_patch(box)
            lbl = f"{name[:14]}\n(R²={r2_map[name]:.2f})" if name in r2_map else name[:16]
            ax.text(cx, cy, lbl, ha="center", va="center", fontsize=9.5, fontweight="bold", color="#0f172a", zorder=4)

        for src, dst, b, se, pv in paths:
            x0, y0 = node_pos[src]
            x1p, y1p = node_pos[dst]
            dx, dy = x1p - x0, y1p - y0
            dist = max(math.hypot(dx, dy), 1e-5)
            ux, uy = dx / dist, dy / dist
            sx, sy = x0 + ux * 0.125, y0 + uy * 0.105
            ex, ey = x1p - ux * 0.125, y1p - uy * 0.105
            sig = pv < 0.05
            arrow = mpatches.FancyArrowPatch(
                (sx, sy),
                (ex, ey),
                arrowstyle="-|>,head_length=8,head_width=4.5",
                color="#dc2626" if sig else "#94a3b8",
                linestyle="-" if sig else "--",
                linewidth=2.2 if sig else 1.4,
                zorder=2,
            )
            ax.add_patch(arrow)
            mx, my = 0.5 * (sx + ex), 0.5 * (sy + ey)
            star = "***" if pv < 0.001 else ("**" if pv < 0.01 else ("*" if pv < 0.05 else ""))
            ax.text(
                mx,
                my + 0.045,
                f"β={b:+.2f}{star}",
                ha="center",
                va="center",
                fontsize=9,
                fontweight="bold",
                color="#b91c1c" if sig else "#64748b",
                bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.85),
                zorder=5,
            )

        ax.set_title(
            f"Standardized Path Diagram (N={len(sub)}; Solid Red: p < .05, Dashed Gray: n.s.)",
            fontsize=11,
            fontweight="bold",
            pad=6,
        )
        p3_path = self.fig_dir / "path_sem_part3_diagram.png"
        self._save_fig(fig3, p3_path)

        apa = (
            f"Path analysis (N = {len(sub)}) explained R² = {r2_m:.3f} of variance in {m1} and R² = {r2_y:.3f} in {y1}."
        )
        return {
            "ok": True,
            "methodKey": self.METHOD_KEY,
            "title": f"🔀 {self.METHOD_TITLE}（{src_name}）",
            "part1": {
                "title": "變項相關矩陣熱圖與樣本檢核",
                "summary": f"納入變項：{', '.join(use_cols)}（有效樣本 N = {len(sub)}）。",
                "imageUrl": self._img_url(p1_path),
            },
            "part2": {
                "title": "結構路徑標準化係數表",
                "columns": ["路徑 (Path)", "標準化 β", "SE", "p 值與顯著性"],
                "rows": table_rows,
            },
            "part3": {
                "title": "標準化路徑圖（Path Diagram）與 APA 7 報告句",
                "imageUrl": self._img_url(p3_path),
                "apaSentence": apa,
            },
            "usedVariables": {"tableName": src_name, "dv": y1, "ivs": x_use, "mediator": m1},
            "librarySource": "psychai.statistics.stats_analyzers.PathSemAnalyzer",
        }


class MediationAnalyzer(BaseStatsAnalyzer):
    """Mediation Analysis (X -> M -> Y) with Bootstrap indirect effect CI + Path Diagram."""

    METHOD_KEY = "mediation"
    METHOD_TITLE = "中介效應分析 (Mediation · Bootstrap CI)"

    def run(
        self,
        run_mode: str = "full",
        n_iter: Optional[int] = None,
        variable_spec: Optional[Dict[str, Any]] = None,
        robustness_options: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        import statsmodels.api as sm

        df, src_name, y_col, x_cols, m_col = self._resolve_numeric_spec(variable_spec, min_vars=3)
        x_clean = [c for c in x_cols if c != y_col and c != m_col]
        if not x_clean or not m_col or m_col == y_col:
            raise RuntimeError(
                f"中介分析需要 1 個自變項 (X)、1 個中介變項 (M) 與 1 個應變項 (Y)；目前為 X={x_clean}, M={m_col}, Y={y_col}。"
            )
        x_col = x_clean[0]
        sub = df[[x_col, m_col, y_col]].apply(pd.to_numeric, errors="coerce").dropna().astype(float)
        if len(sub) < 10:
            raise RuntimeError(f"中介分析有效樣本不足（N={len(sub)} < 10）。")
        sub_z = (sub - sub.mean()) / sub.std(ddof=0).replace(0, 1.0)

        # Part 1: Correlation heatmap
        p1_path = self.fig_dir / "mediation_part1_corr.png"
        self._draw_corr_heatmap(sub, [x_col, m_col, y_col], f"Mediation Triad Correlations ({src_name})", p1_path)

        mod_a = sm.OLS(sub_z[m_col], sm.add_constant(sub_z[[x_col]])).fit()
        mod_c = sm.OLS(sub_z[y_col], sm.add_constant(sub_z[[x_col]])).fit()
        mod_b = sm.OLS(sub_z[y_col], sm.add_constant(sub_z[[x_col, m_col]])).fit()
        a_est, p_a = float(mod_a.params[x_col]), float(mod_a.pvalues[x_col])
        b_est, p_b = float(mod_b.params[m_col]), float(mod_b.pvalues[m_col])
        c_est, p_c = float(mod_c.params[x_col]), float(mod_c.pvalues[x_col])
        cp_est, p_cp = float(mod_b.params[x_col]), float(mod_b.pvalues[x_col])
        ab_est = a_est * b_est

        # Bootstrap indirect effect a*b
        n_boot = int(n_iter) if n_iter else (500 if run_mode == "pilot" else 2000)
        rng = np.random.default_rng(42)
        arr = sub_z[[x_col, m_col, y_col]].values
        n = len(arr)
        boot_ab = np.empty(n_boot, dtype=float)
        for i in range(n_boot):
            idx = rng.integers(0, n, size=n)
            s = arr[idx]
            xv, mv, yv = s[:, 0], s[:, 1], s[:, 2]
            xa = np.column_stack([np.ones(n), xv])
            a_i = np.linalg.lstsq(xa, mv, rcond=None)[0][1]
            xb = np.column_stack([np.ones(n), xv, mv])
            b_i = np.linalg.lstsq(xb, yv, rcond=None)[0][2]
            boot_ab[i] = a_i * b_i
        ci_lo, ci_hi = float(np.percentile(boot_ab, 2.5)), float(np.percentile(boot_ab, 97.5))
        ab_sig = (ci_lo > 0) or (ci_hi < 0)

        table_rows = [
            {"路徑": f"Path a ({x_col} → {m_col})", "估計值 β": f"{a_est:+.3f}", "p / 95% CI": f"p = {p_a:.4f}"},
            {"路徑": f"Path b ({m_col} → {y_col})", "估計值 β": f"{b_est:+.3f}", "p / 95% CI": f"p = {p_b:.4f}"},
            {
                "路徑": f"Total Effect c ({x_col} → {y_col})",
                "估計值 β": f"{c_est:+.3f}",
                "p / 95% CI": f"p = {p_c:.4f}",
            },
            {
                "路徑": f"Direct Effect c' ({x_col} → {y_col})",
                "估計值 β": f"{cp_est:+.3f}",
                "p / 95% CI": f"p = {p_cp:.4f}",
            },
            {
                "路徑": f"Indirect Effect a×b ({n_boot} Boot)",
                "估計值 β": f"{ab_est:+.3f}",
                "p / 95% CI": f"95% CI [{ci_lo:+.3f}, {ci_hi:+.3f}] ({'顯著' if ab_sig else 'n.s.'})",
            },
        ]

        # Part 3: 2-Panel Mediation Path Diagram + Bootstrap Indirect Distribution
        fig3, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3), dpi=240)
        ax1.set_xlim(0, 1)
        ax1.set_ylim(0, 1)
        ax1.axis("off")
        pos = {x_col: (0.16, 0.28), m_col: (0.50, 0.78), y_col: (0.84, 0.28)}
        for nm, (cx, cy) in pos.items():
            box = mpatches.FancyBboxPatch(
                (cx - 0.13, cy - 0.10),
                0.26,
                0.20,
                boxstyle="round,pad=0.02,rounding_size=0.03",
                facecolor="#eff6ff",
                edgecolor="#1e40af",
                linewidth=2.0,
            )
            ax1.add_patch(box)
            ax1.text(cx, cy, nm[:14], ha="center", va="center", fontsize=9.5, fontweight="bold")
        for s_nm, e_nm, lbl, is_sig in [
            (x_col, m_col, f"a={a_est:+.2f}{'*' if p_a < 0.05 else ''}", p_a < 0.05),
            (m_col, y_col, f"b={b_est:+.2f}{'*' if p_b < 0.05 else ''}", p_b < 0.05),
            (x_col, y_col, f"c'={cp_est:+.2f} (c={c_est:+.2f})", p_cp < 0.05),
        ]:
            x0, y0 = pos[s_nm]
            x1p, y1p = pos[e_nm]
            dx, dy = x1p - x0, y1p - y0
            d = max(math.hypot(dx, dy), 1e-5)
            sx, sy = x0 + dx / d * 0.14, y0 + dy / d * 0.11
            ex, ey = x1p - dx / d * 0.14, y1p - dy / d * 0.11
            ax1.add_patch(
                mpatches.FancyArrowPatch(
                    (sx, sy),
                    (ex, ey),
                    arrowstyle="-|>,head_length=8,head_width=4.5",
                    color="#dc2626" if is_sig else "#64748b",
                    linewidth=2.0,
                )
            )
            ax1.text(
                0.5 * (sx + ex),
                0.5 * (sy + ey) + 0.05,
                lbl,
                ha="center",
                fontsize=9,
                fontweight="bold",
                color="#b91c1c" if is_sig else "#475569",
            )
        ax1.set_title("A. Standardized Mediation Path Diagram", fontsize=10.5, fontweight="bold", loc="left")

        ax2.hist(boot_ab, bins=32, color="#93c5fd", edgecolor="#1e3a8a", alpha=0.8)
        ax2.axvline(0, color="#334155", linestyle="--", linewidth=1.2)
        ax2.axvline(ab_est, color="#dc2626", linewidth=2.0, label=f"a×b = {ab_est:+.3f}")
        ax2.axvline(ci_lo, color="#059669", linestyle=":", linewidth=1.6, label=f"95% CI [{ci_lo:+.3f}, {ci_hi:+.3f}]")
        ax2.axvline(ci_hi, color="#059669", linestyle=":", linewidth=1.6)
        ax2.set_xlabel("Bootstrap Indirect Effect (a × b)", fontsize=10, fontweight="bold")
        ax2.set_ylabel("Frequency", fontsize=10, fontweight="bold")
        ax2.set_title(f"B. Indirect Effect Bootstrap ({n_boot} reps)", fontsize=10.5, fontweight="bold", loc="left")
        ax2.legend(frameon=False, fontsize=8.5)
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(False)
        plt.tight_layout()
        p3_path = self.fig_dir / "mediation_part3_diagram.png"
        self._save_fig(fig3, p3_path)

        apa = f"Bootstrap mediation analysis ({n_boot} resamples, N = {n}) indicated an indirect effect of {x_col} on {y_col} via {m_col} of β = {ab_est:+.3f}, 95% CI [{ci_lo:+.3f}, {ci_hi:+.3f}]."
        return {
            "ok": True,
            "methodKey": self.METHOD_KEY,
            "title": f"🔗 {self.METHOD_TITLE}（{src_name}）",
            "part1": {
                "title": "X / M / Y 相關矩陣檢核",
                "summary": f"X = {x_col}, M = {m_col}, Y = {y_col}（N = {n}）。",
                "imageUrl": self._img_url(p1_path),
            },
            "part2": {
                "title": "直接、間接與總效應表",
                "columns": ["路徑", "估計值 β", "p / 95% CI"],
                "rows": table_rows,
            },
            "part3": {
                "title": "中介路徑圖與 Bootstrap 間接效應分佈",
                "imageUrl": self._img_url(p3_path),
                "apaSentence": apa,
            },
            "librarySource": "psychai.statistics.stats_analyzers.MediationAnalyzer",
        }


class BootstrapCiAnalyzer(BaseStatsAnalyzer):
    METHOD_KEY = "bootstrap_10k"
    METHOD_TITLE = "群聚 Bootstrap 95% CI"
    IS_HEAVY = True

    def run(
        self,
        run_mode: str = "full",
        n_iter: Optional[int] = None,
        variable_spec: Optional[Dict[str, Any]] = None,
        robustness_options: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        df, src_name, y_col, x_cols, _ = self._resolve_numeric_spec(variable_spec, min_vars=2)
        n_boot = int(n_iter) if n_iter else (500 if run_mode == "pilot" else 10000)
        rng = np.random.default_rng(42)
        target_cols = [y_col] + [c for c in x_cols if c != y_col][:3]
        rows, first_dist, first_col, first_ci = [], None, target_cols[0], (0.0, 0.0)
        for col in target_cols:
            arr = df[col].dropna().astype(float).values
            if len(arr) < 5:
                continue
            boots = rng.choice(arr, size=(n_boot, len(arr)), replace=True).mean(axis=1)
            lo, hi = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
            if first_dist is None:
                first_dist, first_col, first_ci = boots, col, (lo, hi)
            rows.append(
                {
                    "指標": col,
                    "觀測均值": f"{float(np.mean(arr)):.4f}",
                    "Bootstrap SE": f"{float(np.std(boots, ddof=1)):.4f}",
                    "95% CI": f"[{lo:.4f}, {hi:.4f}]",
                }
            )

        fig3, ax = plt.subplots(figsize=(7.2, 3.8), dpi=240)
        ax.hist(first_dist, bins=40, color="#60a5fa", edgecolor="#1e3a8a", alpha=0.8)
        ax.axvline(
            float(np.mean(first_dist)), color="#dc2626", linewidth=2.0, label=f"Mean = {float(np.mean(first_dist)):.3f}"
        )
        ax.axvline(
            first_ci[0],
            color="#059669",
            linestyle="--",
            linewidth=1.6,
            label=f"95% CI [{first_ci[0]:.3f}, {first_ci[1]:.3f}]",
        )
        ax.axvline(first_ci[1], color="#059669", linestyle="--", linewidth=1.6)
        ax.set_xlabel(f"Bootstrap Mean of {first_col}", fontsize=10, fontweight="bold")
        ax.set_ylabel("Frequency", fontsize=10, fontweight="bold")
        ax.set_title(
            f"Bootstrap Sampling Distribution ({n_boot:,} Resamples)", fontsize=10.5, fontweight="bold", loc="left"
        )
        ax.legend(frameon=False, fontsize=9)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        p3_path = self.fig_dir / "bootstrap_part3_dist.png"
        self._save_fig(fig3, p3_path)

        apa = f"Bootstrap resampling ({n_boot:,} iterations, {src_name}) yielded a 95% CI of [{first_ci[0]:.3f}, {first_ci[1]:.3f}] for {first_col}."
        return {
            "ok": True,
            "methodKey": self.METHOD_KEY,
            "runMode": run_mode,
            "title": f"🔁 {self.METHOD_TITLE}（{n_boot:,} 次 · {src_name}）",
            "part1": {
                "title": "抽樣設定與模式說明",
                "summary": f"來源：{src_name} ｜ 抽樣次數：{n_boot:,} 次（{'🧪 試跑快速模式' if run_mode == 'pilot' else '🚀 完整 10,000 次模式'}）。",
            },
            "part2": {
                "title": "Bootstrap 95% 信賴區間表",
                "columns": ["指標", "觀測均值", "Bootstrap SE", "95% CI"],
                "rows": rows,
            },
            "part3": {"title": "Bootstrap 抽樣分佈直方圖", "imageUrl": self._img_url(p3_path), "apaSentence": apa},
            "librarySource": "psychai.statistics.stats_analyzers.BootstrapCiAnalyzer",
        }


class PermutationTestAnalyzer(BaseStatsAnalyzer):
    METHOD_KEY = "permutation"
    METHOD_TITLE = "Permutation 置換檢定"
    IS_HEAVY = True

    def run(
        self,
        run_mode: str = "full",
        n_iter: Optional[int] = None,
        variable_spec: Optional[Dict[str, Any]] = None,
        robustness_options: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        df, src_name, gcol, dcol = self._resolve_grouped_spec(variable_spec)
        n_perm = int(n_iter) if n_iter else (500 if run_mode == "pilot" else 10000)
        rng = np.random.default_rng(42)
        y = df[dcol].astype(float).values
        g = df[gcol].astype(str).values
        uniq = list(dict.fromkeys(g))
        obs_f = float(stats.f_oneway(*[y[g == u] for u in uniq])[0])
        null_f = np.empty(n_perm, dtype=float)
        for i in range(n_perm):
            yp = rng.permutation(y)
            null_f[i] = float(stats.f_oneway(*[yp[g == u] for u in uniq])[0])
        emp_p = float((np.sum(null_f >= obs_f) + 1) / (n_perm + 1))

        fig3, ax = plt.subplots(figsize=(7.2, 3.8), dpi=240)
        ax.hist(null_f, bins=40, color="#cbd5e1", edgecolor="#475569", alpha=0.85, label="Null Distribution")
        ax.axvline(
            obs_f, color="#dc2626", linestyle="--", linewidth=2.2, label=f"Observed F = {obs_f:.2f} (p = {emp_p:.4f})"
        )
        ax.set_xlabel("Permuted F-statistic", fontsize=10, fontweight="bold")
        ax.set_ylabel("Frequency", fontsize=10, fontweight="bold")
        ax.set_title(
            f"Permutation Null Distribution ({n_perm:,} Permutations): {dcol} by {gcol}",
            fontsize=10.5,
            fontweight="bold",
            loc="left",
        )
        ax.legend(frameon=False, fontsize=9)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        p3_path = self.fig_dir / "permutation_part3_null.png"
        self._save_fig(fig3, p3_path)

        rows = [
            {
                "檢定項目": f"{gcol} → {dcol}",
                "觀測統計量": f"F = {obs_f:.3f}",
                "虛無分佈均值±SD": f"{float(np.mean(null_f)):.3f} ± {float(np.std(null_f)):.3f}",
                "實證置換 p 值": f"p = {emp_p:.4f}",
            }
        ]
        apa = f"A {n_perm:,}-iteration permutation test on {dcol} across {gcol} yielded an empirical p = {emp_p:.4f} (observed F = {obs_f:.2f})."
        return {
            "ok": True,
            "methodKey": self.METHOD_KEY,
            "runMode": run_mode,
            "title": f"🎲 {self.METHOD_TITLE}（{n_perm:,} 次 · {src_name}）",
            "part1": {
                "title": "置換設定與虛無假設",
                "summary": f"來源：{src_name}（N={len(df)}）｜ 置換次數：{n_perm:,} 次（{'🧪 試跑模式' if run_mode == 'pilot' else '🚀 完整模式'}）。",
            },
            "part2": {
                "title": "置換檢定實證結果表",
                "columns": ["檢定項目", "觀測統計量", "虛無分佈均值±SD", "實證置換 p 值"],
                "rows": rows,
            },
            "part3": {
                "title": "置換虛無分佈直方圖與觀測值標記",
                "imageUrl": self._img_url(p3_path),
                "apaSentence": apa,
            },
            "librarySource": "psychai.statistics.stats_analyzers.PermutationTestAnalyzer",
        }


class MultipleCorrectionAnalyzer(BaseStatsAnalyzer):
    METHOD_KEY = "holm_fdr"
    METHOD_TITLE = "Holm / BH-FDR 多重比較校正"

    def run(
        self,
        run_mode: str = "full",
        n_iter: Optional[int] = None,
        variable_spec: Optional[Dict[str, Any]] = None,
        robustness_options: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        df, src_name, y_col, x_cols, _ = self._resolve_numeric_spec(variable_spec, min_vars=2)
        use_cols = [y_col] + [c for c in x_cols if c != y_col][:7]
        pairs = []
        for c in use_cols[1:]:
            sub = df[[y_col, c]].dropna().astype(float)
            if len(sub) >= 5:
                r, p = stats.pearsonr(sub[y_col], sub[c])
                pairs.append((f"{y_col} ↔ {c}", float(r), float(p)))
        if not pairs:
            raise RuntimeError("找不到足夠的變項對以執行多重校正。")

        p_raw = np.array([x[2] for x in pairs], dtype=float)
        m = len(p_raw)
        order = np.argsort(p_raw)
        # Holm
        p_holm = np.empty(m)
        prev = 0.0
        for rank, idx in enumerate(order):
            val = min(1.0, max(prev, p_raw[idx] * (m - rank)))
            p_holm[idx] = val
            prev = val
        # BH-FDR
        p_fdr = np.empty(m)
        prev = 1.0
        for rank in range(m - 1, -1, -1):
            idx = order[rank]
            val = min(prev, p_raw[idx] * m / (rank + 1))
            p_fdr[idx] = min(1.0, val)
            prev = p_fdr[idx]

        rows = [
            {
                "檢定項目": pairs[i][0],
                "r 值": f"{pairs[i][1]:+.3f}",
                "原始 p": f"{p_raw[i]:.4f}",
                "Holm p": f"{p_holm[i]:.4f}",
                "BH-FDR q": f"{p_fdr[i]:.4f}",
            }
            for i in order
        ]
        fig3, ax = plt.subplots(figsize=(7.4, 3.8), dpi=240)
        labels = [pairs[i][0][:24] for i in order]
        y_idx = np.arange(len(labels))
        ax.barh(y_idx - 0.18, -np.log10(np.maximum(p_raw[order], 1e-6)), height=0.34, color="#93c5fd", label="Raw p")
        ax.barh(y_idx + 0.18, -np.log10(np.maximum(p_fdr[order], 1e-6)), height=0.34, color="#1d4ed8", label="BH-FDR q")
        ax.axvline(-np.log10(0.05), color="#dc2626", linestyle="--", linewidth=1.4, label="α = .05")
        ax.set_yticks(y_idx)
        ax.set_yticklabels(labels, fontsize=8.8)
        ax.set_xlabel("-log10(p / q)", fontsize=10, fontweight="bold")
        ax.set_title(
            "Multiple-Testing Correction Comparison (Raw p vs. BH-FDR q)", fontsize=10.5, fontweight="bold", loc="left"
        )
        ax.legend(frameon=False, fontsize=8.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        plt.tight_layout()
        p3_path = self.fig_dir / "holm_fdr_part3_plot.png"
        self._save_fig(fig3, p3_path)

        n_sig_fdr = int(np.sum(p_fdr < 0.05))
        apa = f"Across {m} family-wise tests ({src_name}), {n_sig_fdr} associations remained statistically significant after Benjamini–Hochberg FDR correction (q < .05)."
        return {
            "ok": True,
            "methodKey": self.METHOD_KEY,
            "title": f"🛡️ {self.METHOD_TITLE}（{src_name}）",
            "part1": {
                "title": "校正家族檢定總覽",
                "summary": f"共納入 {m} 組統計檢定；校正前顯著 {int(np.sum(p_raw < 0.05))} 組 → BH-FDR 校正後顯著 {n_sig_fdr} 組。",
            },
            "part2": {
                "title": "原始 p 值 vs Holm vs BH-FDR 對照表",
                "columns": ["檢定項目", "r 值", "原始 p", "Holm p", "BH-FDR q"],
                "rows": rows,
            },
            "part3": {
                "title": "多重校正前後 -log10(p) 顯著門檻對照圖",
                "imageUrl": self._img_url(p3_path),
                "apaSentence": apa,
            },
            "librarySource": "psychai.statistics.stats_analyzers.MultipleCorrectionAnalyzer",
        }


class InterRaterReliabilityAnalyzer(BaseStatsAnalyzer):
    METHOD_KEY = "irr_alpha"
    METHOD_TITLE = "評分者信度 (ICC / Cronbach α)"

    @staticmethod
    def _icc_2k(mat: np.ndarray) -> float:
        n, k = mat.shape
        mean_r = mat.mean(axis=1, keepdims=True)
        mean_c = mat.mean(axis=0, keepdims=True)
        gm = mat.mean()
        msr = k * np.sum((mean_r - gm) ** 2) / max(n - 1, 1)
        msc = n * np.sum((mean_c - gm) ** 2) / max(k - 1, 1)
        mse = np.sum((mat - mean_r - mean_c + gm) ** 2) / max((n - 1) * (k - 1), 1)
        return float((msr - mse) / max(msr + (msc - mse) / max(n, 1), 1e-9))

    @staticmethod
    def _cronbach_alpha(mat: np.ndarray) -> float:
        k = mat.shape[1]
        item_vars = mat.var(axis=0, ddof=1).sum()
        tot_var = mat.sum(axis=1).var(ddof=1)
        return float((k / max(k - 1, 1)) * (1.0 - item_vars / max(tot_var, 1e-9)))

    def run(
        self,
        run_mode: str = "full",
        n_iter: Optional[int] = None,
        variable_spec: Optional[Dict[str, Any]] = None,
        robustness_options: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        csvs = self._discover_csvs()
        rater_df, src_name, rater_cols = None, "", []
        for fp in csvs:
            try:
                df = pd.read_csv(fp)
            except Exception:
                continue
            rcols = [c for c in df.columns if "rater" in str(c).lower() and pd.api.types.is_numeric_dtype(df[c])]
            if len(rcols) >= 2:
                rater_df, src_name, rater_cols = df, fp.name, rcols
                break
        if rater_df is None:
            rater_df, src_name, num_cols = self._load_primary_numeric_table()
            rater_cols = num_cols[: min(4, len(num_cols))]

        # Part 1: Rater correlation heatmap
        p1_path = self.fig_dir / "irr_part1_corr.png"
        self._draw_corr_heatmap(
            rater_df.dropna(subset=rater_cols), rater_cols, f"Inter-Rater / Item Correlation ({src_name})", p1_path
        )

        rows, labels, icc_vals = [], [], []
        if "version" in rater_df.columns and "construct" in rater_df.columns:
            for (ver, con), grp in rater_df.groupby(["version", "construct"]):
                mat = grp[rater_cols].dropna().astype(float).values
                if len(mat) >= 5:
                    icc = self._icc_2k(mat)
                    alp = self._cronbach_alpha(mat)
                    lbl = f"{ver} · {con}"
                    labels.append(lbl)
                    icc_vals.append(icc)
                    rows.append(
                        {
                            "構念 / 條件": lbl,
                            "N × Raters": f"{len(mat)} × {len(rater_cols)}",
                            "ICC(A,k)": f"{icc:.4f}",
                            "Cronbach α": f"{alp:.4f}",
                        }
                    )
        else:
            mat = rater_df[rater_cols].dropna().astype(float).values
            icc = self._icc_2k(mat)
            alp = self._cronbach_alpha(mat)
            labels.append(src_name[:18])
            icc_vals.append(icc)
            rows.append(
                {
                    "構念 / 條件": src_name,
                    "N × Raters": f"{len(mat)} × {len(rater_cols)}",
                    "ICC(A,k)": f"{icc:.4f}",
                    "Cronbach α": f"{alp:.4f}",
                }
            )

        fig3, ax = plt.subplots(figsize=(7.2, 3.8), dpi=240)
        bars = ax.bar(
            labels,
            icc_vals,
            color=["#00A087" if v >= 0.75 else "#F39B7F" for v in icc_vals],
            edgecolor="#0f172a",
            width=0.5,
        )
        ax.axhline(0.75, color="#dc2626", linestyle="--", linewidth=1.4, label="Good Reliability (.75)")
        for b, v in zip(bars, icc_vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.3f}", ha="center", fontsize=9.5, fontweight="bold")
        ax.set_ylim(0, 1.08)
        ax.set_ylabel("ICC(A, k)", fontsize=10, fontweight="bold")
        ax.set_title(f"Inter-Rater Reliability Summary ({src_name})", fontsize=10.5, fontweight="bold", loc="left")
        ax.legend(frameon=False, fontsize=9)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        plt.tight_layout()
        p3_path = self.fig_dir / "irr_part3_bar.png"
        self._save_fig(fig3, p3_path)

        apa = (
            f"Inter-rater reliability across {len(rater_cols)} raters ({src_name}) reached ICC(A, k) = {max(icc_vals):.3f}."
            if icc_vals
            else ""
        )
        return {
            "ok": True,
            "methodKey": self.METHOD_KEY,
            "title": f"🎯 {self.METHOD_TITLE}（{src_name}）",
            "part1": {
                "title": "評分者／題項間相關熱圖",
                "summary": f"共納入 {len(rater_cols)} 位評分者／題項：{', '.join(rater_cols)}。",
                "imageUrl": self._img_url(p1_path),
            },
            "part2": {
                "title": "ICC(A,k) 與 Cronbach α 信度表",
                "columns": ["構念 / 條件", "N × Raters", "ICC(A,k)", "Cronbach α"],
                "rows": rows,
            },
            "part3": {
                "title": "信度指標對照圖（含 .75 優良門檻線）",
                "imageUrl": self._img_url(p3_path),
                "apaSentence": apa,
            },
            "librarySource": "psychai.statistics.stats_analyzers.InterRaterReliabilityAnalyzer",
        }


class CorrelationPartialAnalyzer(BaseStatsAnalyzer):
    """Pearson & Spearman Correlation + Partial Correlation Matrix."""

    METHOD_KEY = "corr_partial"
    METHOD_TITLE = "相關與偏相關分析 (Correlation & Partial)"

    def run(
        self,
        run_mode: str = "full",
        n_iter: Optional[int] = None,
        variable_spec: Optional[Dict[str, Any]] = None,
        robustness_options: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        df, src_name, y_col, x_cols, _ = self._resolve_numeric_spec(variable_spec, min_vars=2)
        use_cols = [y_col] + [c for c in x_cols if c != y_col][:6]
        sub = df[use_cols].apply(pd.to_numeric, errors="coerce").dropna().astype(float)
        if len(sub) < 6 or len(use_cols) < 2:
            raise RuntimeError("相關分析至少需要 2 個數值變項與 6 筆有效樣本。")

        p1_path = self.fig_dir / "corr_part1_heatmap.png"
        self._draw_corr_heatmap(sub, use_cols, f"Pearson Correlation Matrix ({src_name}, N={len(sub)})", p1_path)

        rows, r_vals, p_vals, x_labels = [], [], [], []
        for c in use_cols[1:]:
            r_p, p_p = stats.pearsonr(sub[c], sub[y_col])
            r_s, p_s = stats.spearmanr(sub[c], sub[y_col])
            r_vals.append(float(r_p))
            p_vals.append(float(p_p))
            x_labels.append(c)
            rows.append(
                {
                    "變項對": f"{c} ↔ {y_col}",
                    "Pearson r": f"{r_p:+.3f}",
                    "p 值": f"{p_p:.4f}",
                    "Spearman ρ": f"{r_s:+.3f} (p={p_s:.4f})",
                }
            )
        self._run_attached_robustness(
            rows,
            ("變項對", "Pearson r", "p 值", "Spearman ρ"),
            robustness_options,
            run_mode=run_mode,
            y_vals=sub[y_col].values,
            x_mat=sub[use_cols[1:]].values,
            raw_pvals=p_vals,
        )

        fig3, ax = plt.subplots(figsize=(7.2, 3.8), dpi=240)
        y_pos = np.arange(len(x_labels))
        colors = ["#dc2626" if p < 0.05 else "#64748b" for p in p_vals]
        ax.barh(y_pos, r_vals, color=colors, height=0.55, edgecolor="#0f172a")
        ax.axvline(0, color="#0f172a", linewidth=1.0)
        for i, (rv, pv) in enumerate(zip(r_vals, p_vals)):
            star = "***" if pv < 0.001 else ("**" if pv < 0.01 else ("*" if pv < 0.05 else ""))
            ax.text(
                rv + (0.02 if rv >= 0 else -0.02),
                i,
                f"r={rv:+.2f}{star}",
                va="center",
                ha="left" if rv >= 0 else "right",
                fontsize=9,
                fontweight="bold",
            )
        ax.set_yticks(y_pos)
        ax.set_yticklabels([c[:20] for c in x_labels], fontsize=9.5, fontweight="bold")
        ax.set_xlim(-1.05, 1.05)
        ax.set_xlabel(f"Pearson r with {y_col}", fontsize=10, fontweight="bold")
        ax.set_title(f"Correlation Profile with {y_col} (N={len(sub)})", fontsize=10.5, fontweight="bold", loc="left")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        plt.tight_layout()
        p3_path = self.fig_dir / "corr_part3_bars.png"
        self._save_fig(fig3, p3_path)

        best_i = int(np.argmax(np.abs(r_vals)))
        apa = f"Correlation analysis (N = {len(sub)}) showed the strongest association with {y_col} for {x_labels[best_i]}, r = {r_vals[best_i]:.3f}, p = {p_vals[best_i]:.4f}."
        return {
            "ok": True,
            "methodKey": self.METHOD_KEY,
            "title": f"📈 {self.METHOD_TITLE}（{src_name}）",
            "part1": {
                "title": "變項相關矩陣熱圖",
                "summary": f"有效樣本 N = {len(sub)}，應變項 {y_col} 與 {len(x_labels)} 個自變項之相關矩陣。",
                "imageUrl": self._img_url(p1_path),
            },
            "part2": {
                "title": "Pearson r 與 Spearman ρ 相關檢定表",
                "columns": ["變項對", "Pearson r", "p 值", "Spearman ρ"],
                "rows": rows,
            },
            "part3": {
                "title": "相關係數長條對照圖與 APA 7 報告句",
                "imageUrl": self._img_url(p3_path),
                "apaSentence": apa,
            },
            "usedVariables": {"tableName": src_name, "dv": y_col, "ivs": x_labels},
            "librarySource": "psychai.statistics.stats_analyzers.CorrelationPartialAnalyzer",
        }


class NonparametricGroupAnalyzer(BaseStatsAnalyzer):
    """Nonparametric Group Comparison (Kruskal-Wallis H / Mann-Whitney U) with Median & IQR Plot."""

    METHOD_KEY = "nonparam_group"
    METHOD_TITLE = "無母數組間檢定 (Kruskal-Wallis / Mann-Whitney)"

    def run(
        self,
        run_mode: str = "full",
        n_iter: Optional[int] = None,
        variable_spec: Optional[Dict[str, Any]] = None,
        robustness_options: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        df, src_name, gcol, dcol = self._resolve_grouped_spec(variable_spec)
        groups_dict = {str(k): g[dcol].astype(float).values for k, g in df.groupby(gcol)}
        g_names = list(groups_dict.keys())
        g_vals = list(groups_dict.values())

        if len(g_vals) == 2:
            stat_v, p_v = stats.mannwhitneyu(g_vals[0], g_vals[1], alternative="two-sided")
            stat_lbl = f"Mann-Whitney U = {float(stat_v):.2f}"
        else:
            stat_v, p_v = stats.kruskal(*g_vals)
            stat_lbl = f"Kruskal-Wallis H({len(g_vals) - 1}) = {float(stat_v):.3f}"
        eps2 = float(stat_v / (len(df) - 1)) if len(g_vals) > 2 and len(df) > 1 else 0.0

        # Part 1: Rank distribution strip/box diagnostic
        fig1, ax1 = plt.subplots(figsize=(7.0, 3.6), dpi=220)
        ranks = stats.rankdata(df[dcol].astype(float).values)
        df_r = df.copy()
        df_r["_rank"] = ranks
        r_groups = [df_r[df_r[gcol].astype(str) == gn]["_rank"].values for gn in g_names]
        ax1.boxplot(
            r_groups,
            widths=0.45,
            patch_artist=True,
            boxprops=dict(facecolor="#fef3c7", color="#92400e"),
            medianprops=dict(color="#dc2626", linewidth=2),
        )
        ax1.set_xticks(range(1, len(g_names) + 1))
        ax1.set_xticklabels(g_names, fontsize=9.5, fontweight="bold")
        ax1.set_ylabel("Rank of " + dcol, fontsize=10, fontweight="bold")
        ax1.set_title(
            f"Nonparametric Rank Distribution: {dcol} by {gcol}", fontsize=10.5, fontweight="bold", loc="left"
        )
        ax1.spines["top"].set_visible(False)
        ax1.spines["right"].set_visible(False)
        plt.tight_layout()
        p1_path = self.fig_dir / "nonparam_part1_ranks.png"
        self._save_fig(fig1, p1_path)

        table_rows = [
            {
                "項目": f"整體無母數檢定 ({gcol} → {dcol})",
                "統計量": stat_lbl,
                "p 值": f"{float(p_v):.4f}",
                "中位數 / IQR": f"ε² = {eps2:.3f}" if len(g_vals) > 2 else f"N = {len(df)}",
            }
        ]
        for gn, arr in groups_dict.items():
            q25, med, q75 = np.percentile(arr, [25, 50, 75])
            table_rows.append(
                {
                    "項目": f"組別：{gn} (n={len(arr)})",
                    "統計量": f"Mean Rank = {float(np.mean(df_r[df_r[gcol].astype(str) == gn]['_rank'])):.1f}",
                    "p 值": "-",
                    "中位數 / IQR": f"Mdn = {med:.3f} (IQR [{q25:.3f}, {q75:.3f}])",
                }
            )

        self._run_attached_robustness(
            table_rows,
            ("項目", "統計量", "p 值", "中位數 / IQR"),
            robustness_options,
            run_mode=run_mode,
            y_vals=df[dcol].astype(float).values,
            group_vals=df[gcol].astype(str).values,
            raw_pvals=[float(p_v)],
        )

        # Part 3: Median & IQR comparison chart
        fig3, ax3 = plt.subplots(figsize=(7.0, 3.8), dpi=240)
        meds = [float(np.median(a)) for a in g_vals]
        lo_err = [float(np.median(a) - np.percentile(a, 25)) for a in g_vals]
        hi_err = [float(np.percentile(a, 75) - np.median(a)) for a in g_vals]
        xs = np.arange(len(g_names))
        ax3.errorbar(
            xs,
            meds,
            yerr=[lo_err, hi_err],
            fmt="o",
            color="#b45309",
            ecolor="#92400e",
            elinewidth=2.0,
            capsize=6,
            markersize=8,
        )
        for x, m in zip(xs, meds):
            ax3.text(
                x, m + max(hi_err or [0.1]) * 0.2 + 0.04, f"Mdn={m:.2f}", ha="center", fontsize=9, fontweight="bold"
            )
        ax3.set_xticks(xs)
        ax3.set_xticklabels(g_names, fontsize=9.5, fontweight="bold")
        ax3.set_ylabel(f"{dcol} (Median ± IQR)", fontsize=10, fontweight="bold")
        ax3.set_title(f"{stat_lbl}, p = {float(p_v):.4f}", fontsize=10.5, fontweight="bold", loc="left")
        ax3.spines["top"].set_visible(False)
        ax3.spines["right"].set_visible(False)
        plt.tight_layout()
        p3_path = self.fig_dir / "nonparam_part3_median.png"
        self._save_fig(fig3, p3_path)

        apa = f"Nonparametric group comparison ({stat_lbl}) indicated a {'significant' if p_v < 0.05 else 'non-significant'} difference in {dcol} across {gcol}, p = {float(p_v):.4f}."
        return {
            "ok": True,
            "methodKey": self.METHOD_KEY,
            "title": f"⚖️ {self.METHOD_TITLE}（{src_name}）",
            "part1": {
                "title": "無母數等級分佈診斷圖 (Rank Boxplot)",
                "summary": f"適用非常態或小樣本分佈（N = {len(df)}，共 {len(g_names)} 組）。",
                "imageUrl": self._img_url(p1_path),
            },
            "part2": {
                "title": "Kruskal-Wallis / Mann-Whitney 檢定與各組中位數表",
                "columns": ["項目", "統計量", "p 值", "中位數 / IQR"],
                "rows": table_rows,
            },
            "part3": {
                "title": "各組中位數與四分位距 (Median ± IQR) 比較圖",
                "imageUrl": self._img_url(p3_path),
                "apaSentence": apa,
            },
            "usedVariables": {"tableName": src_name, "groupCol": gcol, "dv": dcol},
            "librarySource": "psychai.statistics.stats_analyzers.NonparametricGroupAnalyzer",
        }


PSYCHAI_STATS_REGISTRY = {
    "anova_lmm": AnovaLmmAnalyzer,
    "hierarchical_reg": HierarchicalRegressionAnalyzer,
    "sem_lavaan": PathSemAnalyzer,
    "mediation": MediationAnalyzer,
    "corr_partial": CorrelationPartialAnalyzer,
    "nonparam_group": NonparametricGroupAnalyzer,
    # Legacy standalone robustness aliases (preferred usage: pass robustness_options to primary analyzers above)
    "bootstrap_10k": BootstrapCiAnalyzer,
    "permutation": PermutationTestAnalyzer,
    "holm_fdr": MultipleCorrectionAnalyzer,
}
# Note: InterRaterReliabilityAnalyzer ("irr_alpha") has been relocated to psychai.psychometrics.PSYCHAI_PSYCH_REGISTRY.


def get_psychai_stats_analyzer(
    method_key: str,
    project_id: str,
    data_roots: List[Path],
    output_dir: Path,
) -> BaseStatsAnalyzer:
    cls = PSYCHAI_STATS_REGISTRY.get(method_key)
    if cls is None and method_key == "irr_alpha":
        cls = InterRaterReliabilityAnalyzer
    if cls is None:
        raise ValueError(f"不支援的統計方法項目：{method_key}")
    return cls(project_id=project_id, data_roots=data_roots, output_dir=output_dir)


class StatsVariableResolver:
    """Discovers real tables (including auto-merged unimodal features + DV) and maps Stage 1/2 hypotheses & variables to real columns."""

    EXCLUDE_DIRS = {"03_reference_baseline", "__pycache__", ".git", "node_modules"}
    SKIP_COLS = {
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

    def __init__(self, project_id: str, data_roots: List[Path], output_dir: Path) -> None:
        self.project_id = project_id
        self.data_roots = [Path(p) for p in data_roots if p and Path(p).exists()]
        self.output_dir = Path(output_dir)
        self.stats_data_dir = self.output_dir / "data" / "stats"
        self.stats_data_dir.mkdir(parents=True, exist_ok=True)

    def _is_excluded(self, p: Path) -> bool:
        parts = {part.lower() for part in p.parts}
        return any(ex in parts for ex in self.EXCLUDE_DIRS)

    @staticmethod
    def _norm_pid(val: Any) -> str:
        s = str(val or "").strip()
        if not s:
            return ""
        m = re.search(r"(\d{2,5})", s)
        return (m.group(1).lstrip("0") or "0") if m else s.lower()

    def _find_pid_col(self, df: pd.DataFrame) -> Optional[str]:
        for c in df.columns:
            cl = str(c).strip().lower()
            if cl in ("participant_id", "pid", "subject_id", "sub_id", "id", "participant", "file", "filename"):
                return str(c)
        return None

    def _try_build_merged_table(self, raw_csvs: List[Path]) -> Optional[Path]:
        """Auto-join extracted unimodal feature CSVs with primary outcome/rating CSV on normalized participant_id."""
        feature_csvs = [p for p in raw_csvs if "features" in p.name.lower() and "merged" not in p.name.lower()]
        outcome_csvs = [
            p
            for p in raw_csvs
            if any(k in p.name.lower() for k in ("selfreport", "questionnaire", "rating", "label", "score"))
            and "features" not in p.name.lower()
            and "transcript" not in p.name.lower()
            and "observer" not in p.name.lower()
        ]
        # Prefer selfreport/questionnaire over raw label tables
        outcome_csvs.sort(
            key=lambda p: (
                0 if any(k in p.name.lower() for k in ("selfreport", "questionnaire")) else 1,
                p.name.lower(),
            )
        )
        if not feature_csvs or not outcome_csvs:
            return None

        # Pick richest outcome CSV with participant ID
        base_df = None
        for op in outcome_csvs:
            try:
                odf = pd.read_csv(op)
            except Exception:
                continue
            pcol = self._find_pid_col(odf)
            if pcol and len(odf) >= 8:
                odf = odf.copy()
                odf["_norm_pid"] = odf[pcol].map(self._norm_pid)
                odf = odf[odf["_norm_pid"] != ""].groupby("_norm_pid", as_index=False).first()
                base_df = odf
                _ = pcol
                break
        if base_df is None:
            return None

        merged = base_df.copy()
        # Also attach experimental condition / ground-truth group column if present in any participant-level CSV
        for cp in raw_csvs:
            try:
                cdf = pd.read_csv(cp)
            except Exception:
                continue
            pcol = self._find_pid_col(cdf)
            if not pcol or len(cdf) < 8:
                continue
            g_cand = next(
                (
                    c
                    for c in cdf.columns
                    if str(c).strip().lower() in ("cond", "true", "condition", "exp_condition", "experimental_group")
                ),
                None,
            )
            if g_cand and 2 <= cdf[g_cand].dropna().nunique() <= 8:
                csub = cdf[[pcol, g_cand]].dropna().copy()
                csub["_norm_pid"] = csub[pcol].map(self._norm_pid)
                csub = csub[csub["_norm_pid"] != ""].groupby("_norm_pid", as_index=False)[g_cand].first()
                csub = csub.rename(columns={g_cand: "exp_condition"})
                tmp = merged.merge(csub, on="_norm_pid", how="left")
                if tmp["exp_condition"].notna().sum() >= 6:
                    merged = tmp
                    break

        joined_any = False
        for fp in feature_csvs:
            try:
                fdf = pd.read_csv(fp)
            except Exception:
                continue
            pcol = self._find_pid_col(fdf)
            if not pcol or len(fdf) < 3:
                continue
            fdf = fdf.copy()
            fdf["_norm_pid"] = fdf[pcol].map(self._norm_pid)
            num_cols = [
                c
                for c in fdf.columns
                if str(c).strip().lower() not in self.SKIP_COLS
                and not str(c).lower().startswith("unnamed")
                and pd.api.types.is_numeric_dtype(fdf[c])
                and fdf[c].dropna().nunique() >= 2
            ][:12]
            if not num_cols:
                continue
            agg = fdf[fdf["_norm_pid"] != ""].groupby("_norm_pid", as_index=False)[num_cols].mean()
            prefix = fp.stem.replace("_features", "")
            rename_map = {c: (c if c not in merged.columns else f"{prefix}_{c}") for c in num_cols}
            agg = agg.rename(columns=rename_map)
            tmp = merged.merge(agg, on="_norm_pid", how="inner")
            if len(tmp) >= 6:
                merged = tmp
                joined_any = True

        if not joined_any or len(merged) < 6:
            return None
        merged = merged.drop(columns=["_norm_pid"], errors="ignore")
        out_path = self.stats_data_dir / "merged_multimodal_dv.csv"
        merged.to_csv(out_path, index=False, encoding="utf-8-sig")
        return out_path

    def discover_tables(self) -> List[Dict[str, Any]]:
        found: List[Path] = []
        seen = set()
        search_roots = list(self.data_roots) + [self.output_dir / "data"]
        for root in search_roots:
            if not root.exists():
                continue
            files = [root] if root.is_file() else sorted(root.rglob("*.csv"))
            for fp in files:
                if not fp.is_file() or self._is_excluded(fp):
                    continue
                if (
                    "stats" in [x.lower() for x in fp.parts]
                    and fp.name != "merged_multimodal_dv.csv"
                    and "_with_" not in fp.name
                ):
                    continue
                rp = str(fp.resolve())
                if rp not in seen:
                    seen.add(rp)
                    found.append(fp)

        merged_path = self._try_build_merged_table(found)
        if merged_path and str(merged_path.resolve()) not in seen:
            found.insert(0, merged_path)

        tables: List[Dict[str, Any]] = []
        for fp in found:
            try:
                df = pd.read_csv(fp)
            except Exception:
                continue
            if len(df) < 5 or len(df.columns) < 2:
                continue
            num_cols = [
                str(c)
                for c in df.columns
                if str(c).strip().lower() not in self.SKIP_COLS
                and not str(c).lower().startswith("unnamed")
                and pd.api.types.is_numeric_dtype(df[c])
                and df[c].dropna().nunique() >= 3
            ]
            cat_cols = [
                str(c)
                for c in df.columns
                if str(c).strip().lower() not in self.SKIP_COLS
                and not str(c).lower().startswith("unnamed")
                and 2 <= df[c].dropna().nunique() <= 8
            ]
            if not num_cols:
                continue
            col_meta = {}
            all_target_cols = []
            for c in df.columns:
                cname = str(c)
                if cname.strip().lower() in self.SKIP_COLS or cname.lower().startswith("unnamed"):
                    continue
                s = df[c].dropna()
                nu = int(s.nunique())
                if nu < 2:
                    continue
                if not pd.api.types.is_numeric_dtype(s):
                    if nu <= 20:
                        col_meta[cname] = {
                            "taskType": "classification",
                            "locked": True,
                            "nunique": nu,
                            "reason": f"類別變項（{nu} 類）→ 僅適用分類模型",
                        }
                        all_target_cols.append(cname)
                else:
                    arr = s.astype(float).values
                    is_int = bool(np.all(np.isclose(arr, np.round(arr), atol=1e-6)))
                    if nu == 2:
                        col_meta[cname] = {
                            "taskType": "classification",
                            "locked": True,
                            "nunique": 2,
                            "reason": "二元目標變項（2 類）→ 僅適用分類模型",
                        }
                    elif is_int and 3 <= nu <= 8:
                        col_meta[cname] = {
                            "taskType": "classification",
                            "locked": False,
                            "nunique": nu,
                            "reason": f"離散整數（{nu} 等級）→ 可選分類或迴歸",
                        }
                    else:
                        col_meta[cname] = {
                            "taskType": "regression",
                            "locked": True,
                            "nunique": nu,
                            "reason": f"連續數值（{nu} 相異值）→ 僅適用迴歸模型",
                        }
                    all_target_cols.append(cname)
            tables.append(
                {
                    "path": str(fp.resolve()),
                    "name": fp.name,
                    "label": (
                        f"🧬 合併表：{fp.name}（{len(df)} 列 × {len(num_cols)} 數值欄）"
                        if fp.name == "merged_multimodal_dv.csv"
                        else f"{fp.name}（{len(df)} 列 × {len(num_cols)} 數值欄）"
                    ),
                    "rows": int(len(df)),
                    "numericCols": num_cols,
                    "categoricalCols": cat_cols,
                    "targetCols": all_target_cols,
                    "colMeta": col_meta,
                    "isMerged": fp.name == "merged_multimodal_dv.csv",
                }
            )
        return tables

    @staticmethod
    def extract_stage12_variables(research_context: Dict[str, Any]) -> Dict[str, Any]:
        hyps_raw = research_context.get("hypotheses") or []
        hyps: List[str] = []
        for h in hyps_raw:
            if isinstance(h, str) and h.strip():
                hyps.append(h.strip())
            elif isinstance(h, dict):
                txt = h.get("text") or h.get("statement") or h.get("hypothesis") or ""
                if str(txt).strip():
                    hyps.append(str(txt).strip())

        vars_raw = research_context.get("variables") or {}
        intro_txt = str(research_context.get("introText") or "")
        method_txt = str(research_context.get("methodText") or "")
        combined = "\n".join(hyps) + "\n" + intro_txt[:4000] + "\n" + method_txt[:4000]

        def _extract_labeled(patterns: List[str]) -> List[str]:
            items: List[str] = []
            for pat in patterns:
                for m in re.finditer(pat, combined, flags=re.IGNORECASE):
                    seg = m.group(1).strip().strip("：:;；。,. ")
                    if 2 <= len(seg) <= 90 and seg not in items:
                        items.append(seg)
            return items[:6]

        dvs = []
        ivs = []
        mediators = []
        groups = []

        if isinstance(vars_raw, dict):
            for k, target in (
                ("dv", dvs),
                ("dvs", dvs),
                ("iv", ivs),
                ("ivs", ivs),
                ("mediator", mediators),
                ("mediators", mediators),
                ("group", groups),
                ("groups", groups),
            ):
                v = vars_raw.get(k)
                if isinstance(v, list):
                    target.extend([str(x).strip() for x in v if str(x).strip()])
                elif isinstance(v, str) and v.strip():
                    target.append(v.strip())

        dvs.extend(
            _extract_labeled(
                [
                    r"(?:應變項|因變項|應變數|因變數|結果變項|dependent variable|DV)[：:\s（(]*([^\n。；;）)]{2,60})",
                ]
            )
        )
        ivs.extend(
            _extract_labeled(
                [
                    r"(?:自變項|自變數|預測變項|independent variable|IV|predictor)[：:\s（(]*([^\n。；;）)]{2,60})",
                ]
            )
        )
        mediators.extend(
            _extract_labeled(
                [
                    r"(?:中介變項|中介變數|調節變項|mediator|moderator)[：:\s（(]*([^\n。；;）)]{2,60})",
                ]
            )
        )
        groups.extend(
            _extract_labeled(
                [
                    r"(?:分組變項|實驗條件|組別|情緒類別|condition|group)[：:\s（(]*([^\n。；;）)]{2,60})",
                ]
            )
        )

        # Domain-aware extraction from hypotheses & method text when explicit IV/DV labels are absent
        low = combined.lower()
        if not dvs:
            if any(k in low for k in ("道德昇華", "elevation", "moral")):
                dvs.append("道德昇華情緒評分 / 情緒類別 (Moral Elevation / Emotion Label)")
            if any(k in low for k in ("準確率", "accuracy", "f1", "kappa")):
                dvs.append("情緒識別準確率 / 構念評分 (Accuracy / Construct Rating)")
        if not ivs:
            if any(k in low for k in ("面部", "表情", "facial", "au12", "au06")):
                ivs.append("面部表情特徵 (Facial AUs / Blendshapes)")
            if any(k in low for k in ("語音", "聲學", "audio", "acoustic", "f0")):
                ivs.append("語音聲學與韻律特徵 (Speech Acoustics / F0)")
            if any(k in low for k in ("文本", "逐字稿", "text", "transcript", "詞典")):
                ivs.append("文本語意與心理詞典特徵 (Text / Lexical Features)")
            if any(k in low for k in ("生理", "心率", "hrv", "ppg", "rppg", "physio")):
                ivs.append("生理心搏與自主神經特徵 (Physiological / HRV)")
            if any(k in low for k in ("模態", "modality", "策略", "prompt", "agentic")):
                ivs.append("模態組合與推理適應策略 (Modality / Strategy)")
        if not mediators:
            if any(k in low for k in ("溫暖", "warmth", "感動", "moved", "敬畏", "admiration", "uplift")):
                mediators.append("情感體驗構念（溫暖感 / 感動 / 敬佩）")
            elif any(k in low for k in ("多模態", "跨模態", "語音", "文本")):
                mediators.append("輔助模態表現／認知評估指標")
        if not groups:
            if any(k in low for k in ("版本", "version", "有聲", "無聲", "條件", "condition", "情緒", "construct")):
                groups.append("實驗條件 / 評分版本 / 構念分組 (Version / Construct / Group)")

        def _dedup(lst: List[str]) -> List[str]:
            out = []
            for x in lst:
                if x and x not in out:
                    out.append(x)
            return out[:6]

        return {
            "hypotheses": hyps[:10],
            "dvs": _dedup(dvs),
            "ivs": _dedup(ivs),
            "mediators": _dedup(mediators),
            "groups": _dedup(groups),
        }

    def recommend(self, research_context: Dict[str, Any]) -> Dict[str, Any]:
        tables = self.discover_tables()
        extracted = self.extract_stage12_variables(research_context or {})
        if not tables:
            return {
                "ok": True,
                "tables": [],
                "extractedFromStage12": extracted,
                "recommendedSpec": {},
                "rationale": "目前資料夾內尚無可分析之數值 CSV 表格，請先完成階段 3 資料連結或階段 4.1 單模態特徵提取。",
            }

        # Score tables: prefer merged_multimodal_dv > selfreport/questionnaire > features > others (penalize observer-rater-only & transcript)
        def _table_score(t: Dict[str, Any]) -> float:
            nl = t["name"].lower()
            s = min(len(t["numericCols"]), 12) + min(t["rows"] / 25.0, 8.0)
            if t.get("isMerged"):
                s += 45.0
            if any(k in nl for k in ("selfreport", "questionnaire")):
                s += 28.0
            if "features" in nl:
                s += 12.0
            if "observer" in nl:
                s -= 20.0
            if "transcript" in nl:
                s -= 25.0
            return s

        tables.sort(key=_table_score, reverse=True)
        best = tables[0]
        num_cols: List[str] = best["numericCols"]
        cat_cols: List[str] = best["categoricalCols"]

        # Keyword scoring for DV, IVs, Mediator, Group based on Stage 1/2 context (never pick Rater A/B/C as IV/DV unless only option)
        dv_kw = (
            "self_inspired",
            "self_sympathy",
            "elevation",
            "moral",
            "昇華",
            "道德",
            "et2_inspired",
            "et3_admiration",
            "et1_sympathy",
            "et4_awe",
            "score",
            "total",
            "acc",
            "f1",
        )
        iv_kw = (
            "smile_",
            "mouth_",
            "brow_",
            "eye_",
            "au12",
            "au06",
            "au01",
            "au04",
            "face",
            "f0",
            "pitch",
            "loudness",
            "rms_",
            "zcr_",
            "speech_rate",
            "pause_ratio",
            "mfcc",
            "vis_face_roi",
            "vis_optflow",
            "hrv",
            "bpm",
            "sdnn",
            "ppg",
            "pose",
            "iris",
            "yaw",
        )
        med_kw = (
            "et1_sympathy",
            "et2_inspired",
            "et3_admiration",
            "self_sympathy",
            "warmth",
            "moved",
            "admiration",
            "uplift",
            "valence",
            "arousal",
            "sentiment",
            "vis_frame_diff",
            "rms_mean",
        )
        grp_kw = (
            "version",
            "construct",
            "group",
            "condition",
            "cond",
            "true",
            "label",
            "emotion",
            "class",
            "category",
            "modality",
            "strategy",
        )

        def _score_col(col: str, kws: Tuple[str, ...]) -> int:
            cl = col.lower()
            return sum(3 if k == cl else (2 if k in cl else 0) for k in kws)

        dv_sorted = sorted(num_cols, key=lambda c: _score_col(c, dv_kw), reverse=True)
        dv = dv_sorted[0]

        rem_num = [c for c in num_cols if c != dv]
        iv_sorted = sorted(rem_num, key=lambda c: _score_col(c, iv_kw), reverse=True)
        ivs = iv_sorted[: min(3, len(iv_sorted))]

        med_candidates = [c for c in rem_num if c not in ivs] or rem_num
        med_sorted = sorted(med_candidates, key=lambda c: _score_col(c, med_kw), reverse=True)
        mediator = med_sorted[0] if med_sorted else ""

        grp_candidates = [c for c in cat_cols if c != dv]
        grp_sorted = sorted(grp_candidates, key=lambda c: _score_col(c, grp_kw), reverse=True)
        group_col = grp_sorted[0] if grp_sorted else ""

        rationale_parts = [f"依前文階段 1/2 假設與變項定義，優先選用資料表「{best['name']}」（N={best['rows']}）。"]
        rationale_parts.append(f"推薦應變項 DV = {dv}")
        if ivs:
            rationale_parts.append(f"自變項 IV = {', '.join(ivs)}")
        if mediator:
            rationale_parts.append(f"中介變項 M = {mediator}")
        if group_col:
            rationale_parts.append(f"分組變項 Group = {group_col}")
        rationale_parts.append("（你可在下方下拉選單隨時調整任何變項，系統將嚴格依你指定的變項執行統計分析與繪圖）。")

        return {
            "ok": True,
            "tables": tables,
            "extractedFromStage12": extracted,
            "recommendedSpec": {
                "tablePath": best["path"],
                "tableName": best["name"],
                "dv": dv,
                "ivs": ivs,
                "mediator": mediator,
                "groupCol": group_col,
            },
            "rationale": "；".join(rationale_parts),
        }


def inspect_stats_variables(
    project_id: str,
    data_roots: List[Path],
    output_dir: Path,
    research_context: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    resolver = StatsVariableResolver(project_id=project_id, data_roots=data_roots, output_dir=output_dir)
    return resolver.recommend(research_context or {})
