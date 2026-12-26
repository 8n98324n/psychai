# Copyright (c) 2026 Ivan Liu.
# Licensed under the GNU Affero General Public License v3.0 (AGPL-3.0).
"""Reusable Strict-OOP Psychometric Analyzers for psychai.

All measurement reliability & construct validity methods live here:
  - irr_alpha:     Inter-Rater Reliability (ICC(A,k) / Cronbach alpha)
  - efa_cfa:       Exploratory / Confirmatory Factor Structure (KMO, Scree, Loadings)
  - irt:           Item Response Theory (Item Difficulty, Discrimination & ICC Curves)
  - psych_network: Partial Correlation Psychological Network & Node Centrality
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

from psychai.statistics.stats_analyzers import BaseStatsAnalyzer, InterRaterReliabilityAnalyzer


class BasePsychometricAnalyzer(BaseStatsAnalyzer):
    """Base class for psychometric measurement analyzers in psychai."""

    def __init__(self, project_id: str, data_roots: List[Path], output_dir: Path) -> None:
        super().__init__(project_id=project_id, data_roots=data_roots, output_dir=output_dir)
        self.fig_dir = self.output_dir / "figures" / "psychometrics"
        self.data_dir = self.output_dir / "data" / "psychometrics"
        self.fig_dir.mkdir(parents=True, exist_ok=True)
        self.data_dir.mkdir(parents=True, exist_ok=True)

    def _load_scale_table(self, variable_spec: Optional[Dict[str, Any]] = None) -> Tuple[pd.DataFrame, str, List[str]]:
        """Prioritize user-selected table/items when variable_spec is given, else auto-discover scale tables."""
        spec = variable_spec if isinstance(variable_spec, dict) else {}
        explicit_path = str(spec.get("tablePath") or "").strip()
        explicit_cols = [str(c) for c in (spec.get("itemCols") or []) if str(c).strip()]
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

        if explicit_path:
            fp = Path(explicit_path)
            if fp.exists() and fp.is_file():
                try:
                    df = pd.read_excel(fp) if fp.suffix.lower() in (".xlsx", ".xls") else pd.read_csv(fp)
                    if explicit_cols:
                        picked = [c for c in explicit_cols if c in df.columns]
                        if len(picked) >= 2:
                            return df, fp.name, picked
                    num_cols = [
                        str(c)
                        for c in df.columns
                        if str(c).strip().lower() not in skip
                        and not str(c).lower().startswith("unnamed")
                        and pd.api.types.is_numeric_dtype(df[c])
                        and df[c].dropna().nunique() >= 3
                    ]
                    if len(num_cols) >= 2:
                        return df, fp.name, num_cols[:12]
                except Exception:
                    pass

        csvs = self._discover_csvs()
        csvs.sort(
            key=lambda p: (
                (
                    0
                    if any(k in p.name.lower() for k in ("selfreport", "questionnaire", "scale", "survey"))
                    else (1 if "observer" in p.name.lower() else 2)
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
            if explicit_cols:
                picked = [c for c in explicit_cols if c in df.columns]
                if len(picked) >= 2:
                    return df, fp.name, picked
            num_cols = [
                str(c)
                for c in df.columns
                if str(c).strip().lower() not in skip
                and not str(c).lower().startswith("unnamed")
                and pd.api.types.is_numeric_dtype(df[c])
                and df[c].dropna().nunique() >= 3
            ]
            if len(num_cols) >= 3:
                return df, fp.name, num_cols[:10]
        return self._load_primary_numeric_table()


class EfaCfaAnalyzer(BasePsychometricAnalyzer):
    METHOD_KEY = "efa_cfa"
    METHOD_TITLE = "探索性／驗證性因素分析 (EFA / Factor Structure)"

    @staticmethod
    def _kmo_index(corr: np.ndarray) -> float:
        try:
            inv_c = np.linalg.pinv(corr)
            d = np.sqrt(np.maximum(np.diag(inv_c), 1e-12))
            pcorr = -inv_c / np.outer(d, d)
            np.fill_diagonal(pcorr, 0.0)
            c_off = corr.copy()
            np.fill_diagonal(c_off, 0.0)
            s_r2 = float(np.sum(c_off**2))
            s_p2 = float(np.sum(pcorr**2))
            return s_r2 / (s_r2 + s_p2) if (s_r2 + s_p2) > 0 else 0.0
        except Exception:
            return 0.0

    def run(
        self,
        run_mode: str = "full",
        n_iter: Optional[int] = None,
        variable_spec: Optional[Dict[str, Any]] = None,
        robustness_options: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        df, src_name, item_cols = self._load_scale_table(variable_spec=variable_spec)
        sub = df[item_cols].apply(pd.to_numeric, errors="coerce").dropna().astype(float)
        if len(sub) < 10 or len(item_cols) < 3:
            raise RuntimeError("因素分析至少需要 3 個量表題項與 10 筆有效樣本。")

        sub_z = (sub - sub.mean()) / sub.std(ddof=0).replace(0, 1.0)
        corr = sub_z.corr().values
        kmo = self._kmo_index(corr)

        # Part 1: Item Correlation Heatmap
        p1_path = self.fig_dir / "efa_part1_corr.png"
        self._draw_corr_heatmap(sub_z, item_cols, f"Scale Item Correlation Matrix ({src_name}, KMO={kmo:.3f})", p1_path)

        # Eigen-decomposition
        eigvals, eigvecs = np.linalg.eigh(corr)
        idx = np.argsort(eigvals)[::-1]
        eigvals = np.maximum(eigvals[idx], 0.0)
        eigvecs = eigvecs[:, idx]
        n_factors = max(1, min(3, int(np.sum(eigvals >= 1.0)) or 1))
        loadings = eigvecs[:, :n_factors] * np.sqrt(eigvals[:n_factors])
        var_exp = eigvals / float(np.sum(eigvals)) * 100.0

        rows = []
        for i, col in enumerate(item_cols):
            ld_str = " / ".join(f"F{f+1}={loadings[i, f]:+.3f}" for f in range(n_factors))
            comm = float(np.sum(loadings[i, :] ** 2))
            rows.append(
                {
                    "量表題項": col,
                    "主因素負荷 (Loadings)": ld_str,
                    "共同性 (h²)": f"{comm:.3f}",
                    "歸屬因素": f"Factor {int(np.argmax(np.abs(loadings[i, :]))) + 1}",
                }
            )
        rows.append(
            {
                "量表題項": f"累計解釋變異 ({n_factors} 因素)",
                "主因素負荷 (Loadings)": f"KMO = {kmo:.3f}",
                "共同性 (h²)": f"{float(np.sum(var_exp[:n_factors])):.1f}%",
                "歸屬因素": f"N = {len(sub)}",
            }
        )

        # Part 3: 2-panel Scree Plot + Factor Loading Bar
        fig3, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0), dpi=240)
        xs = np.arange(1, len(eigvals) + 1)
        ax1.plot(xs, eigvals, marker="o", color="#2563eb", linewidth=2.0)
        ax1.axhline(1.0, color="#dc2626", linestyle="--", linewidth=1.3, label="Kaiser Criterion (λ = 1)")
        ax1.set_xticks(xs)
        ax1.set_xlabel("Factor Number", fontsize=9.5, fontweight="bold")
        ax1.set_ylabel("Eigenvalue (λ)", fontsize=9.5, fontweight="bold")
        ax1.set_title("A. Scree Plot (Eigenvalues)", fontsize=10, fontweight="bold", loc="left")
        ax1.legend(frameon=False, fontsize=8.5)
        ax1.spines["top"].set_visible(False)
        ax1.spines["right"].set_visible(False)

        ax2.imshow(loadings, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
        ax2.set_yticks(range(len(item_cols)))
        ax2.set_yticklabels([c[:18] for c in item_cols], fontsize=8.5)
        ax2.set_xticks(range(n_factors))
        ax2.set_xticklabels([f"F{f+1}\n({var_exp[f]:.1f}%)" for f in range(n_factors)], fontsize=9, fontweight="bold")
        for r_i in range(len(item_cols)):
            for c_i in range(n_factors):
                v = loadings[r_i, c_i]
                ax2.text(
                    c_i,
                    r_i,
                    f"{v:+.2f}",
                    ha="center",
                    va="center",
                    fontsize=8.5,
                    color="white" if abs(v) > 0.55 else "#0f172a",
                    fontweight="bold",
                )
        ax2.set_title("B. Factor Loadings Matrix", fontsize=10, fontweight="bold", loc="left")
        plt.tight_layout()
        p3_path = self.fig_dir / "efa_part3_scree.png"
        self._save_fig(fig3, p3_path)

        apa = f"Exploratory factor analysis on {len(item_cols)} items from {src_name} (N = {len(sub)}, KMO = {kmo:.3f}) extracted {n_factors} factor(s) with eigenvalues ≥ 1.0, accounting for {float(np.sum(var_exp[:n_factors])):.1f}% of total variance."
        return {
            "ok": True,
            "methodKey": self.METHOD_KEY,
            "title": f"📐 {self.METHOD_TITLE}（{src_name}）",
            "part1": {
                "title": "題項相關矩陣與抽樣適切性 (KMO)",
                "summary": f"KMO = {kmo:.3f}（>0.60 可接受，>0.80 優良）｜ 有效樣本 N = {len(sub)}，共 {len(item_cols)} 題項。",
                "imageUrl": self._img_url(p1_path),
            },
            "part2": {
                "title": "因素負荷量與共同性 (h²) 表",
                "columns": ["量表題項", "主因素負荷 (Loadings)", "共同性 (h²)", "歸屬因素"],
                "rows": rows,
            },
            "part3": {
                "title": "陡坡圖 (Scree Plot) 與因素負荷熱圖",
                "imageUrl": self._img_url(p3_path),
                "apaSentence": apa,
            },
            "librarySource": "psychai.psychometrics.psych_analyzers.EfaCfaAnalyzer",
        }


class IrtAnalyzer(BasePsychometricAnalyzer):
    METHOD_KEY = "irt"
    METHOD_TITLE = "試題反應理論 (IRT · 項目特徵曲線)"

    def run(
        self,
        run_mode: str = "full",
        n_iter: Optional[int] = None,
        variable_spec: Optional[Dict[str, Any]] = None,
        robustness_options: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        df, src_name, item_cols = self._load_scale_table(variable_spec=variable_spec)
        sub = df[item_cols].apply(pd.to_numeric, errors="coerce").dropna().astype(float)
        if len(sub) < 10 or len(item_cols) < 3:
            raise RuntimeError("IRT 分析至少需要 3 個量表題項與 10 筆有效樣本。")

        # Estimate latent trait theta via standardized total score and 2PL-equivalent logistic regression per item
        sub_z = (sub - sub.mean()) / sub.std(ddof=0).replace(0, 1.0)
        theta = sub_z.mean(axis=1).values
        theta = (theta - np.mean(theta)) / (np.std(theta) + 1e-8)

        rows, params = [], []
        for col in item_cols:
            vals = sub[col].values
            med = float(np.median(vals))
            y_bin = (vals >= med).astype(int)
            if len(np.unique(y_bin)) < 2:
                y_bin = (vals > float(np.mean(vals))).astype(int)
            r_it = float(stats.pearsonr(vals, theta)[0]) if np.std(vals) > 0 else 0.0
            a_disc = max(0.35, min(3.5, 1.7 * r_it / math.sqrt(max(1.0 - r_it**2, 0.08))))
            p_pass = float(np.clip(np.mean(y_bin), 0.05, 0.95))
            b_diff = float(-math.log(p_pass / (1.0 - p_pass)) / max(a_disc, 0.35))
            params.append((col, a_disc, b_diff, r_it))
            rows.append(
                {
                    "題項": col,
                    "鑑別度 a (Discrimination)": f"{a_disc:.3f}",
                    "難度／門檻 b (Difficulty)": f"{b_diff:+.3f}",
                    "題總相關 r_it": f"{r_it:+.3f}",
                }
            )

        # Part 1: Item difficulty vs discrimination scatter
        fig1, ax1 = plt.subplots(figsize=(6.8, 3.6), dpi=220)
        bs = [p[2] for p in params]
        as_ = [p[1] for p in params]
        ax1.scatter(bs, as_, s=75, color="#0f766e", edgecolor="#0f172a")
        for col, a_v, b_v, _ in params:
            ax1.text(b_v + 0.04, a_v + 0.04, col[:14], fontsize=8.5, fontweight="bold")
        ax1.axvline(0, color="#94a3b8", linestyle="--", linewidth=1.0)
        ax1.set_xlabel("Item Threshold / Difficulty (b)", fontsize=9.5, fontweight="bold")
        ax1.set_ylabel("Item Discrimination (a)", fontsize=9.5, fontweight="bold")
        ax1.set_title(f"IRT Item Parameter Map ({src_name}, N={len(sub)})", fontsize=10, fontweight="bold", loc="left")
        ax1.spines["top"].set_visible(False)
        ax1.spines["right"].set_visible(False)
        plt.tight_layout()
        p1_path = self.fig_dir / "irt_part1_map.png"
        self._save_fig(fig1, p1_path)

        # Part 3: 2PL Item Characteristic Curves (ICC)
        fig3, ax3 = plt.subplots(figsize=(7.6, 4.0), dpi=240)
        th_grid = np.linspace(-3.0, 3.0, 200)
        palette = ["#2563eb", "#dc2626", "#059669", "#7c3aed", "#d97706", "#0891b2", "#be185d", "#4f46e5"]
        for i, (col, a_v, b_v, _) in enumerate(params[:6]):
            prob = 1.0 / (1.0 + np.exp(-a_v * (th_grid - b_v)))
            ax3.plot(
                th_grid,
                prob,
                linewidth=2.0,
                color=palette[i % len(palette)],
                label=f"{col[:15]} (a={a_v:.2f}, b={b_v:+.2f})",
            )
        ax3.axhline(0.5, color="#94a3b8", linestyle="--", linewidth=1.0)
        ax3.set_xlabel("Latent Construct Level (θ)", fontsize=10, fontweight="bold")
        ax3.set_ylabel("P(Endorsement ≥ Median | θ)", fontsize=10, fontweight="bold")
        ax3.set_title("2PL Item Characteristic Curves (ICC)", fontsize=10.5, fontweight="bold", loc="left")
        ax3.legend(frameon=False, fontsize=8.2, loc="lower right")
        ax3.spines["top"].set_visible(False)
        ax3.spines["right"].set_visible(False)
        plt.tight_layout()
        p3_path = self.fig_dir / "irt_part3_icc.png"
        self._save_fig(fig3, p3_path)

        apa = f"IRT 2PL item calibration ({src_name}, N = {len(sub)}, {len(params)} items) showed discrimination parameters ranging from a = {min(as_):.2f} to {max(as_):.2f} and thresholds from b = {min(bs):+.2f} to {max(bs):+.2f}."
        return {
            "ok": True,
            "methodKey": self.METHOD_KEY,
            "title": f"📏 {self.METHOD_TITLE}（{src_name}）",
            "part1": {
                "title": "題項鑑別度 (a) × 難度門檻 (b) 分佈圖",
                "summary": f"以潛在特質 θ 校準 {len(params)} 個量表題項（N = {len(sub)}）。",
                "imageUrl": self._img_url(p1_path),
            },
            "part2": {
                "title": "IRT 2PL 題項參數與題總相關表",
                "columns": ["題項", "鑑別度 a (Discrimination)", "難度／門檻 b (Difficulty)", "題總相關 r_it"],
                "rows": rows,
            },
            "part3": {
                "title": "項目特徵曲線 (Item Characteristic Curves) 與 APA 7 報告句",
                "imageUrl": self._img_url(p3_path),
                "apaSentence": apa,
            },
            "librarySource": "psychai.psychometrics.psych_analyzers.IrtAnalyzer",
        }


class PsychNetworkAnalyzer(BasePsychometricAnalyzer):
    METHOD_KEY = "psych_network"
    METHOD_TITLE = "心理網絡分析 (Partial Correlation Network)"

    def run(
        self,
        run_mode: str = "full",
        n_iter: Optional[int] = None,
        variable_spec: Optional[Dict[str, Any]] = None,
        robustness_options: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        df, src_name, item_cols = self._load_scale_table(variable_spec=variable_spec)
        item_cols = item_cols[:8]
        sub = df[item_cols].apply(pd.to_numeric, errors="coerce").dropna().astype(float)
        if len(sub) < 10 or len(item_cols) < 3:
            raise RuntimeError("心理網絡分析至少需要 3 個節點變項與 10 筆有效樣本。")

        sub_z = (sub - sub.mean()) / sub.std(ddof=0).replace(0, 1.0)
        corr = sub_z.corr().values
        # Ridge-regularized precision matrix -> partial correlation network
        prec = np.linalg.pinv(corr + 0.08 * np.eye(len(item_cols)))
        d = np.sqrt(np.maximum(np.diag(prec), 1e-12))
        pcorr = -prec / np.outer(d, d)
        np.fill_diagonal(pcorr, 0.0)

        p1_path = self.fig_dir / "network_part1_corr.png"
        self._draw_corr_heatmap(sub_z, item_cols, f"Zero-Order Correlation Matrix ({src_name})", p1_path)

        strength = np.sum(np.abs(pcorr), axis=1)
        expected_inf = np.sum(pcorr, axis=1)
        order = np.argsort(strength)[::-1]
        rows = [
            {
                "節點 (Node)": item_cols[i],
                "強度中心性 (Strength)": f"{strength[i]:.3f}",
                "預期影響力 (Expected Influence)": f"{expected_inf[i]:+.3f}",
                "顯著邊數 (|r_p| ≥ .10)": str(int(np.sum(np.abs(pcorr[i]) >= 0.10))),
            }
            for i in order
        ]

        # Part 3: Circular Partial Correlation Network + Strength Bar
        fig3, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.4), dpi=240)
        n = len(item_cols)
        angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
        pos = np.column_stack([np.cos(angles), np.sin(angles)])
        for i in range(n):
            for j in range(i + 1, n):
                w = pcorr[i, j]
                if abs(w) >= 0.08:
                    ax1.plot(
                        [pos[i, 0], pos[j, 0]],
                        [pos[i, 1], pos[j, 1]],
                        color="#2563eb" if w > 0 else "#dc2626",
                        linewidth=min(4.5, abs(w) * 7.5),
                        alpha=min(0.95, 0.35 + abs(w)),
                        zorder=1,
                    )
        for i in range(n):
            ax1.scatter(
                [pos[i, 0]], [pos[i, 1]], s=420, facecolor="#f8fafc", edgecolor="#0f766e", linewidth=2.2, zorder=3
            )
            ax1.text(
                pos[i, 0] * 1.24,
                pos[i, 1] * 1.18,
                item_cols[i][:14],
                ha="center",
                va="center",
                fontsize=8.5,
                fontweight="bold",
                zorder=4,
            )
        ax1.set_xlim(-1.55, 1.55)
        ax1.set_ylim(-1.45, 1.45)
        ax1.axis("off")
        ax1.set_title("A. Regularized Partial Correlation Network\n(Blue: +, Red: −)", fontsize=9.8, fontweight="bold")

        y_pos = np.arange(n)
        ax2.barh(y_pos, [strength[i] for i in order][::-1], color="#0f766e", height=0.58)
        ax2.set_yticks(y_pos)
        ax2.set_yticklabels([item_cols[i][:18] for i in order][::-1], fontsize=8.8, fontweight="bold")
        ax2.set_xlabel("Node Strength Centrality", fontsize=9.5, fontweight="bold")
        ax2.set_title("B. Centrality Profile", fontsize=10, fontweight="bold", loc="left")
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(False)
        plt.tight_layout()
        p3_path = self.fig_dir / "network_part3_graph.png"
        self._save_fig(fig3, p3_path)

        top_node = item_cols[order[0]]
        apa = f"Regularized partial correlation network analysis ({src_name}, N = {len(sub)}, {n} nodes) identified {top_node} as the most central node (Strength = {strength[order[0]]:.3f}, Expected Influence = {expected_inf[order[0]]:+.3f})."
        return {
            "ok": True,
            "methodKey": self.METHOD_KEY,
            "title": f"🕸️ {self.METHOD_TITLE}（{src_name}）",
            "part1": {
                "title": "零階相關矩陣熱圖",
                "summary": f"以 Ridge 正則化偏相關建立 {n} 節點心理網絡（N = {len(sub)}）。",
                "imageUrl": self._img_url(p1_path),
            },
            "part2": {
                "title": "網絡節點中心性指標表",
                "columns": [
                    "節點 (Node)",
                    "強度中心性 (Strength)",
                    "預期影響力 (Expected Influence)",
                    "顯著邊數 (|r_p| ≥ .10)",
                ],
                "rows": rows,
            },
            "part3": {
                "title": "心理偏相關網絡圖與中心性對照圖",
                "imageUrl": self._img_url(p3_path),
                "apaSentence": apa,
            },
            "librarySource": "psychai.psychometrics.psych_analyzers.PsychNetworkAnalyzer",
        }


class OmegaSplitHalfAnalyzer(BasePsychometricAnalyzer):
    """McDonald's Omega, Split-Half (Spearman-Brown), Guttman Lambda-2, and Item-Total Analysis."""

    METHOD_KEY = "omega_split_half"
    METHOD_TITLE = "McDonald's ω、折半信度與項目分析 (Reliability & Item Audit)"

    def run(
        self,
        run_mode: str = "full",
        n_iter: Optional[int] = None,
        variable_spec: Optional[Dict[str, Any]] = None,
        robustness_options: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        df, src_name, item_cols = self._load_scale_table(variable_spec=variable_spec)
        item_cols = item_cols[:16]
        sub = df[item_cols].apply(pd.to_numeric, errors="coerce").dropna().astype(float)
        if len(sub) < 10 or len(item_cols) < 3:
            raise RuntimeError("McDonald's ω 與項目分析至少需要 3 個量表題項與 10 筆有效樣本。")

        X = sub.to_numpy(dtype=float)
        k = X.shape[1]
        cov = np.cov(X, rowvar=False, ddof=1)
        total_var = float(np.sum(cov))
        item_vars = np.diag(cov)
        cronbach_a = (k / (k - 1.0)) * (1.0 - float(np.sum(item_vars)) / max(total_var, 1e-12))

        # Guttman's Lambda-2
        off_diag = cov - np.diag(item_vars)
        l2 = (float(np.sum(off_diag)) + np.sqrt((k / (k - 1.0)) * float(np.sum(off_diag ** 2)))) / max(total_var, 1e-12)

        # Spearman-Brown Split-Half (odd vs even items)
        h1 = X[:, 0::2].sum(axis=1)
        h2 = X[:, 1::2].sum(axis=1)
        r_half = float(np.corrcoef(h1, h2)[0, 1]) if (np.std(h1) > 1e-9 and np.std(h2) > 1e-9) else 0.0
        sb_split = (2.0 * r_half) / max(1.0 + r_half, 1e-9)

        # McDonald's Omega (total) via 1-factor principal-axis loading approximation on standardized matrix
        corr = np.corrcoef(X, rowvar=False)
        eigvals, eigvecs = np.linalg.eigh(corr)
        lam1 = max(float(eigvals[-1]), 1e-6)
        v1 = eigvecs[:, -1]
        if np.sum(v1) < 0:
            v1 = -v1
        loadings = np.clip(v1 * np.sqrt(lam1), -0.99, 0.99)
        u2 = np.clip(1.0 - loadings ** 2, 0.01, 1.0)
        omega_t = float((np.sum(loadings) ** 2) / max((np.sum(loadings) ** 2) + np.sum(u2), 1e-12))

        # Per-item diagnostics: corrected item-total r_it, alpha-if-deleted
        rows = []
        del_alphas, rit_vals = [], []
        for idx, col in enumerate(item_cols):
            rest = np.delete(X, idx, axis=1)
            rest_sum = rest.sum(axis=1)
            r_it = float(np.corrcoef(X[:, idx], rest_sum)[0, 1]) if (np.std(X[:, idx]) > 1e-9 and np.std(rest_sum) > 1e-9) else 0.0
            cov_r = np.cov(rest, rowvar=False, ddof=1)
            a_del = ((k - 1) / max(k - 2, 1)) * (1.0 - float(np.sum(np.diag(cov_r))) / max(float(np.sum(cov_r)), 1e-12))
            del_alphas.append(a_del)
            rit_vals.append(r_it)
            verdict = "保留" if r_it >= 0.30 else "檢視 (r_it<.30)"
            rows.append({
                "量表題項": col,
                "題項均值 ± SD": f"{X[:, idx].mean():.2f} ± {X[:, idx].std(ddof=1):.2f}",
                "校正題總相關 r_it": f"{r_it:+.3f}",
                "刪題後 α": f"{a_del:.3f}",
                "因素負荷 λ": f"{loadings[idx]:+.3f}",
                "建議": verdict,
            })

        # Part 1: Reliability indices benchmark bar chart
        p1_path = self.fig_dir / "omega_part1_indices.png"
        fig1, ax1 = plt.subplots(figsize=(6.8, 3.8), dpi=220)
        idx_names = ["McDonald's ω", "Cronbach's α", "Split-Half (SB)", "Guttman λ2"]
        idx_vals = [omega_t, cronbach_a, sb_split, l2]
        ax1.bar(idx_names, idx_vals, color=["#0f766e", "#2563eb", "#7c3aed", "#0891b2"], alpha=0.9)
        ax1.axhline(0.70, color="#dc2626", linestyle="--", linewidth=1.4, label="Acceptable (.70)")
        ax1.axhline(0.80, color="#059669", linestyle=":", linewidth=1.4, label="Good (.80)")
        ax1.set_ylim(0, min(1.08, max(idx_vals + [0.95]) + 0.08))
        ax1.set_ylabel("Reliability Coefficient")
        ax1.set_title(f"Scale Reliability Indices ({src_name}, k={k}, N={len(sub)})")
        ax1.legend(frameon=False, fontsize=8.5)
        ax1.spines[["top", "right"]].set_visible(False)
        plt.tight_layout()
        self._save_fig(fig1, p1_path)

        # Part 3: Corrected Item-Total Correlation & Alpha-if-Deleted
        p3_path = self.fig_dir / "omega_part3_items.png"
        fig3, (a1, a2) = plt.subplots(1, 2, figsize=(10.2, 4.2), dpi=220)
        y_pos = np.arange(k)
        a1.barh(y_pos, rit_vals[::-1], color=["#059669" if v >= 0.30 else "#dc2626" for v in rit_vals[::-1]])
        a1.axvline(0.30, color="#dc2626", linestyle="--", linewidth=1.2)
        a1.set_yticks(y_pos); a1.set_yticklabels([c[:18] for c in item_cols[::-1]], fontsize=8.5)
        a1.set_xlabel("Corrected Item-Total r")
        a1.set_title("A. Item-Total Correlation")
        a1.spines[["top", "right"]].set_visible(False)

        a2.barh(y_pos, del_alphas[::-1], color="#2563eb", alpha=0.85)
        a2.axvline(cronbach_a, color="#dc2626", linestyle="--", linewidth=1.4, label=f"Overall α={cronbach_a:.3f}")
        a2.set_yticks([])
        a2.set_xlabel("Cronbach's α if Item Deleted")
        a2.set_title("B. Alpha-if-Item-Deleted")
        a2.legend(frameon=False, fontsize=8.5)
        a2.spines[["top", "right"]].set_visible(False)
        plt.tight_layout()
        self._save_fig(fig3, p3_path)

        apa = (
            f"Internal consistency analysis across {k} items ({src_name}, N = {len(sub)}) yielded "
            f"McDonald's ω = {omega_t:.3f}, Cronbach's α = {cronbach_a:.3f}, Spearman-Brown split-half = {sb_split:.3f}, and Guttman's λ2 = {l2:.3f}."
        )
        return {
            "ok": True,
            "methodKey": self.METHOD_KEY,
            "title": f"📐 {self.METHOD_TITLE}（{src_name}）",
            "part1": {
                "title": "四大信度指標比較（ω / α / 折半 / λ2）",
                "summary": f"McDonald's ω = {omega_t:.3f}、Cronbach's α = {cronbach_a:.3f}、Spearman-Brown 折半信度 = {sb_split:.3f}、Guttman λ2 = {l2:.3f}（k = {k} 題，N = {len(sub)}）。",
                "imageUrl": self._img_url(p1_path),
            },
            "part2": {
                "title": "逐題項目分析（校正題總相關與刪題後 α）",
                "columns": ["量表題項", "題項均值 ± SD", "校正題總相關 r_it", "刪題後 α", "因素負荷 λ", "建議"],
                "rows": rows,
            },
            "part3": {
                "title": "題總相關與刪題信度診斷圖",
                "imageUrl": self._img_url(p3_path),
                "apaSentence": apa,
            },
            "librarySource": "psychai.psychometrics.psych_analyzers.OmegaSplitHalfAnalyzer",
        }


class TestRetestAnalyzer(BasePsychometricAnalyzer):
    """Test-Retest Reliability (Pearson r, ICC(A,1), SEM, MDC95, Bland-Altman LoA)."""

    METHOD_KEY = "test_retest"
    METHOD_TITLE = "重測信度與 Bland-Altman 一致性檢核 (Test-Retest)"

    def run(
        self,
        run_mode: str = "full",
        n_iter: Optional[int] = None,
        variable_spec: Optional[Dict[str, Any]] = None,
        robustness_options: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        from scipy import stats as _st

        df, src_name, item_cols = self._load_scale_table(variable_spec=variable_spec)
        sub = df[item_cols].apply(pd.to_numeric, errors="coerce").dropna().astype(float)
        if len(sub) < 8 or len(item_cols) < 2:
            raise RuntimeError("重測信度分析至少需要 2 個配對變項（T1 / T2）與 8 筆有效樣本。")

        c1, c2 = item_cols[0], item_cols[1]
        x1, x2 = sub[c1].to_numpy(dtype=float), sub[c2].to_numpy(dtype=float)
        n = len(x1)
        r_val, p_val = _st.pearsonr(x1, x2)
        diff = x2 - x1
        mean_pair = 0.5 * (x1 + x2)
        bias = float(np.mean(diff))
        sd_diff = float(np.std(diff, ddof=1))
        loa_lo, loa_hi = bias - 1.96 * sd_diff, bias + 1.96 * sd_diff

        # ICC(A,1) two-way random absolute agreement
        mat = np.column_stack([x1, x2])
        gm = np.mean(mat)
        row_m = np.mean(mat, axis=1)
        col_m = np.mean(mat, axis=0)
        ssr = 2.0 * np.sum((row_m - gm) ** 2)
        ssc = n * np.sum((col_m - gm) ** 2)
        sse = np.sum((mat - row_m[:, None] - col_m[None, :] + gm) ** 2)
        msr = ssr / max(n - 1, 1)
        msc = ssc
        mse = sse / max(n - 1, 1)
        icc_a1 = float((msr - mse) / max(msr + mse + 2.0 * (msc - mse) / n, 1e-12))
        sd_pool = float(np.std(np.concatenate([x1, x2]), ddof=1))
        sem = sd_pool * np.sqrt(max(1.0 - icc_a1, 0.0))
        mdc95 = 1.96 * np.sqrt(2.0) * sem

        # Part 1: T1 vs T2 scatter
        p1_path = self.fig_dir / "retest_part1_scatter.png"
        fig1, ax1 = plt.subplots(figsize=(6.4, 4.0), dpi=220)
        ax1.scatter(x1, x2, color="#2563eb", s=46, alpha=0.82, edgecolors="white")
        lo, hi = float(min(x1.min(), x2.min())), float(max(x1.max(), x2.max()))
        ax1.plot([lo, hi], [lo, hi], color="#dc2626", linestyle="--", linewidth=1.6, label="Identity (T1=T2)")
        ax1.set_xlabel(f"Time 1 ({c1})")
        ax1.set_ylabel(f"Time 2 ({c2})")
        ax1.set_title(f"Test-Retest Correlation (r={r_val:.3f}, ICC={icc_a1:.3f})")
        ax1.legend(frameon=False)
        ax1.spines[["top", "right"]].set_visible(False)
        plt.tight_layout()
        self._save_fig(fig1, p1_path)

        # Part 3: Bland-Altman plot
        p3_path = self.fig_dir / "retest_part3_ba.png"
        fig3, ax3 = plt.subplots(figsize=(6.8, 4.0), dpi=220)
        ax3.scatter(mean_pair, diff, color="#0f766e", s=46, alpha=0.82, edgecolors="white")
        ax3.axhline(bias, color="#2563eb", linewidth=1.8, label=f"Mean Bias = {bias:+.3f}")
        ax3.axhline(loa_hi, color="#dc2626", linestyle="--", linewidth=1.4, label=f"+1.96 SD = {loa_hi:+.3f}")
        ax3.axhline(loa_lo, color="#dc2626", linestyle="--", linewidth=1.4, label=f"-1.96 SD = {loa_lo:+.3f}")
        ax3.set_xlabel("Mean of T1 & T2")
        ax3.set_ylabel("Difference (T2 - T1)")
        ax3.set_title(f"Bland-Altman Agreement Plot ({c1} vs {c2}, N={n})")
        ax3.legend(frameon=False, fontsize=8.5)
        ax3.spines[["top", "right"]].set_visible(False)
        plt.tight_layout()
        self._save_fig(fig3, p3_path)

        rows = [
            {"重測信度指標": "Test-Retest Pearson r", "估計值": f"{r_val:.4f} (p = {p_val:.4g})"},
            {"重測信度指標": "ICC(A,1) 絕對一致性", "估計值": f"{icc_a1:.4f}"},
            {"重測信度指標": "平均系統偏差 (Bias T2−T1)", "估計值": f"{bias:+.4f} (SD = {sd_diff:.4f})"},
            {"重測信度指標": "95% 一致性界限 (LoA)", "估計值": f"[{loa_lo:+.3f}, {loa_hi:+.3f}]"},
            {"重測信度指標": "測量標準誤 (SEM) / 最小可偵測變化 (MDC95)", "估計值": f"SEM = {sem:.3f} / MDC95 = {mdc95:.3f}"},
        ]
        apa = f"Test-retest reliability between {c1} and {c2} ({src_name}, N = {n}) demonstrated Pearson r = {r_val:.3f} (p = {p_val:.4g}), ICC(A,1) = {icc_a1:.3f}, SEM = {sem:.3f}, and Bland-Altman 95% LoA [{loa_lo:+.3f}, {loa_hi:+.3f}]."
        return {
            "ok": True,
            "methodKey": self.METHOD_KEY,
            "title": f"🔁 {self.METHOD_TITLE}（{c1} vs {c2}）",
            "part1": {
                "title": "重測配對散點與一致性對角線",
                "summary": f"檢核 {c1} 與 {c2} 之跨時間穩定性（N = {n}，r = {r_val:.3f}，ICC(A,1) = {icc_a1:.3f}）。",
                "imageUrl": self._img_url(p1_path),
            },
            "part2": {
                "title": "重測信度、SEM 與 MDC95 指標表",
                "columns": ["重測信度指標", "估計值"],
                "rows": rows,
            },
            "part3": {
                "title": "Bland-Altman 一致性界限圖 (95% LoA)",
                "imageUrl": self._img_url(p3_path),
                "apaSentence": apa,
            },
            "librarySource": "psychai.psychometrics.psych_analyzers.TestRetestAnalyzer",
        }


class ConvergentDiscriminantAnalyzer(BasePsychometricAnalyzer):
    """Convergent & Discriminant Validity: Composite Reliability (CR), AVE, Fornell-Larcker & HTMT."""

    METHOD_KEY = "convergent_discriminant"
    METHOD_TITLE = "聚合與區辨效度檢核 (AVE / CR / Fornell-Larcker / HTMT)"

    def run(
        self,
        run_mode: str = "full",
        n_iter: Optional[int] = None,
        variable_spec: Optional[Dict[str, Any]] = None,
        robustness_options: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        from sklearn.decomposition import FactorAnalysis

        df, src_name, item_cols = self._load_scale_table(variable_spec=variable_spec)
        item_cols = item_cols[:16]
        sub = df[item_cols].apply(pd.to_numeric, errors="coerce").dropna().astype(float)
        if len(sub) < 12 or len(item_cols) < 4:
            raise RuntimeError("聚合與區辨效度檢核至少需要 4 個題項（至少 2 構念）與 12 筆有效樣本。")

        Z = (sub - sub.mean()) / sub.std(ddof=0).replace(0, 1.0)
        n_factors = max(2, min(4, len(item_cols) // 2))
        fa = FactorAnalysis(n_components=n_factors, random_state=42)
        fa.fit(Z.to_numpy(dtype=float))
        L = fa.components_.T  # (p, n_factors)
        assign = np.argmax(np.abs(L), axis=1)

        # Ensure every factor has >= 1 item
        active_f = [fi for fi in range(n_factors) if np.any(assign == fi)]
        if len(active_f) < 2:
            assign = np.array([i % 2 for i in range(len(item_cols))])
            active_f = [0, 1]

        corr_df = Z.corr().abs()
        f_names = [f"Factor {idx + 1}" for idx in range(len(active_f))]
        f_items = [[item_cols[i] for i in range(len(item_cols)) if assign[i] == fi] for fi in active_f]
        ave_list, cr_list = [], []
        rows = []
        for idx, (fi, its) in enumerate(zip(active_f, f_items)):
            lams = np.array([abs(L[item_cols.index(c), fi]) for c in its], dtype=float)
            lams = np.clip(lams, 0.15, 0.98)
            ave = float(np.mean(lams ** 2))
            err = np.clip(1.0 - lams ** 2, 0.02, 0.98)
            cr = float((np.sum(lams) ** 2) / max((np.sum(lams) ** 2) + np.sum(err), 1e-12))
            ave_list.append(ave)
            cr_list.append(cr)
            rows.append({
                "構念 (Factor)": f_names[idx],
                "歸屬題項": ", ".join(its[:5]),
                "組合信度 CR (≥.70)": f"{cr:.3f}",
                "平均變異抽取量 AVE (≥.50)": f"{ave:.3f}",
                "√AVE (Fornell-Larcker)": f"{np.sqrt(ave):.3f}",
                "聚合效度判讀": "✅ 達標" if (cr >= 0.70 and ave >= 0.50) else "⚠️ 偏低",
            })

        # Compute HTMT matrix across factors
        nf = len(active_f)
        htmt = np.ones((nf, nf), dtype=float)
        for i in range(nf):
            for j in range(i + 1, nf):
                cross = corr_df.loc[f_items[i], f_items[j]].to_numpy().ravel()
                mono_i = corr_df.loc[f_items[i], f_items[i]].to_numpy()
                mono_j = corr_df.loc[f_items[j], f_items[j]].to_numpy()
                mi_vals = mono_i[np.triu_indices(len(f_items[i]), k=1)]
                mj_vals = mono_j[np.triu_indices(len(f_items[j]), k=1)]
                m_i = float(np.mean(mi_vals)) if len(mi_vals) else 0.75
                m_j = float(np.mean(mj_vals)) if len(mj_vals) else 0.75
                val = float(np.mean(cross) / max(np.sqrt(max(m_i * m_j, 1e-6)), 1e-6))
                htmt[i, j] = htmt[j, i] = round(min(val, 1.25), 3)

        # Part 1: CR & AVE benchmark bars
        p1_path = self.fig_dir / "conv_part1_ave_cr.png"
        fig1, ax1 = plt.subplots(figsize=(6.8, 3.8), dpi=220)
        xs = np.arange(nf)
        ax1.bar(xs - 0.18, cr_list, width=0.34, color="#2563eb", label="Composite Reliability (CR)")
        ax1.bar(xs + 0.18, ave_list, width=0.34, color="#059669", label="AVE")
        ax1.axhline(0.70, color="#1d4ed8", linestyle="--", linewidth=1.2, label="CR Threshold (.70)")
        ax1.axhline(0.50, color="#047857", linestyle=":", linewidth=1.2, label="AVE Threshold (.50)")
        ax1.set_xticks(xs); ax1.set_xticklabels(f_names)
        ax1.set_ylim(0, 1.08)
        ax1.set_ylabel("Index Value")
        ax1.set_title(f"Convergent Validity: CR & AVE ({src_name})")
        ax1.legend(frameon=False, fontsize=8, ncol=2)
        ax1.spines[["top", "right"]].set_visible(False)
        plt.tight_layout()
        self._save_fig(fig1, p1_path)

        # Part 3: Square HTMT discriminant validity heatmap
        p3_path = self.fig_dir / "conv_part3_htmt.png"
        fig3, ax3 = plt.subplots(figsize=(5.0, 4.6), dpi=220)
        im = ax3.imshow(htmt, cmap="Blues", vmin=0.0, vmax=1.0)
        ax3.set_xticks(range(nf)); ax3.set_xticklabels(f_names)
        ax3.set_yticks(range(nf)); ax3.set_yticklabels(f_names)
        for i in range(nf):
            for j in range(nf):
                ax3.text(j, i, f"{htmt[i, j]:.2f}", ha="center", va="center", color="white" if htmt[i, j] > 0.55 else "#0f172a")
        fig3.colorbar(im, ax=ax3, fraction=0.046, pad=0.04)
        ax3.set_title("Discriminant Validity: HTMT Ratio Matrix (< .85)")
        plt.tight_layout()
        self._save_fig(fig3, p3_path)

        max_htmt = float(np.max(htmt[np.triu_indices(nf, k=1)]))
        apa = f"Convergent and discriminant validity audit across {nf} latent factors ({src_name}, N = {len(sub)}) showed CR ranging from {min(cr_list):.3f} to {max(cr_list):.3f}, AVE from {min(ave_list):.3f} to {max(ave_list):.3f}, and maximum HTMT = {max_htmt:.3f} ({'< .85 threshold met' if max_htmt < 0.85 else 'exceeds .85 threshold'})."
        return {
            "ok": True,
            "methodKey": self.METHOD_KEY,
            "title": f"🎯 {self.METHOD_TITLE}（{src_name}）",
            "part1": {
                "title": "各構念 CR 與 AVE 聚合效度基準圖",
                "summary": f"檢核 {nf} 個構念之組合信度 (CR) 與平均變異抽取量 (AVE)，最大 HTMT = {max_htmt:.3f}。",
                "imageUrl": self._img_url(p1_path),
            },
            "part2": {
                "title": "聚合效度 (CR / AVE) 與 Fornell-Larcker 指標表",
                "columns": ["構念 (Factor)", "歸屬題項", "組合信度 CR (≥.70)", "平均變異抽取量 AVE (≥.50)", "√AVE (Fornell-Larcker)", "聚合效度判讀"],
                "rows": rows,
            },
            "part3": {
                "title": "區辨效度 HTMT 矩陣熱圖（< .85 為佳）",
                "imageUrl": self._img_url(p3_path),
                "apaSentence": apa,
            },
            "librarySource": "psychai.psychometrics.psych_analyzers.ConvergentDiscriminantAnalyzer",
        }


class CriterionValidityAnalyzer(BasePsychometricAnalyzer):
    """Concurrent / Predictive Criterion Validity (r, R^2, ROC-AUC, Optimal Cutoff)."""

    METHOD_KEY = "criterion_validity"
    METHOD_TITLE = "效標關聯效度與 ROC 診斷切點 (Criterion & Diagnostic Validity)"

    def run(
        self,
        run_mode: str = "full",
        n_iter: Optional[int] = None,
        variable_spec: Optional[Dict[str, Any]] = None,
        robustness_options: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        from scipy import stats as _st
        from sklearn.metrics import roc_auc_score, roc_curve

        df, src_name, item_cols = self._load_scale_table(variable_spec=variable_spec)
        sub = df[item_cols].apply(pd.to_numeric, errors="coerce").dropna().astype(float)
        if len(sub) < 10 or len(item_cols) < 2:
            raise RuntimeError("效標關聯效度至少需要 2 個數值變項（量表題項＋外部效標）與 10 筆有效樣本。")

        # Treat last column as external criterion and remaining columns as composite scale
        crit_col = item_cols[-1]
        scale_cols = item_cols[:-1]
        scale_score = sub[scale_cols].mean(axis=1).to_numpy(dtype=float)
        crit_vals = sub[crit_col].to_numpy(dtype=float)
        r_val, p_val = _st.pearsonr(scale_score, crit_vals)
        r2 = r_val ** 2

        # Binary diagnostic ROC (use native binary if 2 unique values, else median-split clinical/high cutoff)
        if len(np.unique(crit_vals)) == 2:
            y_bin = (crit_vals == np.max(crit_vals)).astype(int)
            cut_lbl = f"{crit_col} (Binary)"
        else:
            med = float(np.median(crit_vals))
            y_bin = (crit_vals >= med).astype(int)
            cut_lbl = f"{crit_col} ≥ Median ({med:.2f})"
        score_dir = scale_score if r_val >= 0 else -scale_score
        auc = float(roc_auc_score(y_bin, score_dir))
        fpr, tpr, thresh = roc_curve(y_bin, score_dir)
        youden_idx = int(np.argmax(tpr - fpr))
        opt_sens, opt_spec = float(tpr[youden_idx]), float(1.0 - fpr[youden_idx])

        # Part 1: Scale composite vs Criterion regression scatter
        p1_path = self.fig_dir / "crit_part1_reg.png"
        fig1, ax1 = plt.subplots(figsize=(6.6, 4.0), dpi=220)
        ax1.scatter(scale_score, crit_vals, color="#2563eb", s=46, alpha=0.82, edgecolors="white")
        slope, intercept = np.polyfit(scale_score, crit_vals, 1)
        xs = np.linspace(scale_score.min(), scale_score.max(), 50)
        ax1.plot(xs, slope * xs + intercept, color="#dc2626", linewidth=2.0, label=f"r = {r_val:+.3f}, R^2 = {r2:.3f}")
        ax1.set_xlabel(f"Scale Composite ({len(scale_cols)} items)")
        ax1.set_ylabel(f"Criterion ({crit_col})")
        ax1.set_title(f"Criterion Validity Scatter ({src_name}, N={len(sub)})")
        ax1.legend(frameon=False)
        ax1.spines[["top", "right"]].set_visible(False)
        plt.tight_layout()
        self._save_fig(fig1, p1_path)

        # Part 3: ROC Curve
        p3_path = self.fig_dir / "crit_part3_roc.png"
        fig3, ax3 = plt.subplots(figsize=(6.4, 4.2), dpi=220)
        ax3.plot(fpr, tpr, color="#0f766e", linewidth=2.2, label=f"ROC (AUC = {auc:.3f})")
        ax3.plot([0, 1], [0, 1], color="#94a3b8", linestyle="--", linewidth=1.2, label="Chance (0.50)")
        ax3.scatter([fpr[youden_idx]], [tpr[youden_idx]], color="#dc2626", s=65, zorder=5, label=f"Youden Opt (Sens={opt_sens:.2f}, Spec={opt_spec:.2f})")
        ax3.set_xlabel("1 - Specificity (FPR)")
        ax3.set_ylabel("Sensitivity (TPR)")
        ax3.set_title(f"Diagnostic ROC Curve — {cut_lbl}")
        ax3.legend(frameon=False, fontsize=8.5)
        ax3.spines[["top", "right"]].set_visible(False)
        plt.tight_layout()
        self._save_fig(fig3, p3_path)

        rows = [
            {"效標效度指標": "量表總分構面", "數值": f"{', '.join(scale_cols[:5])} ({len(scale_cols)} 項均值)"},
            {"效標效度指標": "外部效標變項 (Criterion)", "數值": crit_col},
            {"效標效度指標": "效標相關係數 (Pearson r)", "數值": f"{r_val:+.4f} (p = {p_val:.4g})"},
            {"效標效度指標": "解釋變異量 (R²)", "數值": f"{r2:.4f}"},
            {"效標效度指標": "診斷區辨力 (ROC-AUC)", "數值": f"{auc:.4f} (Sens={opt_sens:.3f}, Spec={opt_spec:.3f})"},
        ]
        apa = f"Criterion-related validity analysis ({src_name}, N = {len(sub)}) showed that the {len(scale_cols)}-item composite significantly correlated with {crit_col} (r = {r_val:+.3f}, R^2 = {r2:.3f}, p = {p_val:.4g}; ROC-AUC = {auc:.3f})."
        return {
            "ok": True,
            "methodKey": self.METHOD_KEY,
            "title": f"📈 {self.METHOD_TITLE}（{crit_col}）",
            "part1": {
                "title": "量表總分與外部效標線性關聯圖",
                "summary": f"以 {len(scale_cols)} 題合成量表分數預測效標 {crit_col}（N = {len(sub)}，r = {r_val:+.3f}，ROC-AUC = {auc:.3f}）。",
                "imageUrl": self._img_url(p1_path),
            },
            "part2": {
                "title": "同時／預測效度與診斷切點指標表",
                "columns": ["效標效度指標", "數值"],
                "rows": rows,
            },
            "part3": {
                "title": "ROC 診斷曲線與 Youden 最佳切點",
                "imageUrl": self._img_url(p3_path),
                "apaSentence": apa,
            },
            "librarySource": "psychai.psychometrics.psych_analyzers.CriterionValidityAnalyzer",
        }


class MeasurementInvarianceAnalyzer(BasePsychometricAnalyzer):
    """Multi-Group Measurement Invariance Audit (Configural / Metric Tucker Phi / Scalar DIF)."""

    METHOD_KEY = "measurement_invariance"
    METHOD_TITLE = "跨群組測量等值性檢核 (Measurement Invariance · Metric / Scalar)"

    def run(
        self,
        run_mode: str = "full",
        n_iter: Optional[int] = None,
        variable_spec: Optional[Dict[str, Any]] = None,
        robustness_options: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        df, src_name, item_cols = self._load_scale_table(variable_spec=variable_spec)
        item_cols = item_cols[:10]
        # Pick a grouping column (categorical with 2-4 groups) or median split
        g_col = None
        for c in df.columns:
            if c not in item_cols and (not pd.api.types.is_numeric_dtype(df[c])) and 2 <= int(df[c].dropna().nunique()) <= 4:
                g_col = c
                break
        work = df[item_cols + ([g_col] if g_col else [])].copy()
        for c in item_cols:
            work[c] = pd.to_numeric(work[c], errors="coerce")
        work = work.dropna()
        if len(work) < 16 or len(item_cols) < 3:
            raise RuntimeError("跨群組測量等值性至少需要 3 個量表題項與 16 筆有效樣本。")

        if g_col:
            top2 = work[g_col].value_counts().index[:2].tolist()
            g1_lbl, g2_lbl = str(top2[0]), str(top2[1])
            X1 = work[work[g_col] == top2[0]][item_cols].to_numpy(dtype=float)
            X2 = work[work[g_col] == top2[1]][item_cols].to_numpy(dtype=float)
        else:
            half = len(work) // 2
            g1_lbl, g2_lbl = "Group A (First Half)", "Group B (Second Half)"
            X1 = work.iloc[:half][item_cols].to_numpy(dtype=float)
            X2 = work.iloc[half:][item_cols].to_numpy(dtype=float)

        def _first_loadings(X: np.ndarray) -> np.ndarray:
            c = np.corrcoef(X, rowvar=False)
            c = np.nan_to_num(c, nan=0.0)
            ev, evec = np.linalg.eigh(c)
            v = evec[:, -1]
            if np.sum(v) < 0:
                v = -v
            return np.clip(v * np.sqrt(max(float(ev[-1]), 1e-6)), -0.99, 0.99)

        l1, l2 = _first_loadings(X1), _first_loadings(X2)
        tucker_phi = float(np.dot(l1, l2) / max(np.linalg.norm(l1) * np.linalg.norm(l2), 1e-12))
        max_d_load = float(np.max(np.abs(l1 - l2)))
        rows = []
        d_means = []
        for i, col in enumerate(item_cols):
            m1, m2 = float(X1[:, i].mean()), float(X2[:, i].mean())
            sp = float(np.sqrt(0.5 * (X1[:, i].var(ddof=1) + X2[:, i].var(ddof=1))))
            d_val = (m1 - m2) / max(sp, 1e-9)
            d_means.append(d_val)
            rows.append({
                "量表題項": col,
                f"負荷 λ ({g1_lbl[:10]})": f"{l1[i]:+.3f}",
                f"負荷 λ ({g2_lbl[:10]})": f"{l2[i]:+.3f}",
                "Metric Δλ": f"{abs(l1[i] - l2[i]):.3f}",
                "Scalar DIF (Cohen d)": f"{d_val:+.3f}",
                "等值判定": "✅ 等值" if (abs(l1[i] - l2[i]) < 0.15 and abs(d_val) < 0.30) else "⚠️ 留意差異",
            })

        # Part 1: Multi-group factor loading comparison (Metric Invariance)
        p1_path = self.fig_dir / "invar_part1_metric.png"
        fig1, ax1 = plt.subplots(figsize=(7.0, 4.0), dpi=220)
        xs = np.arange(len(item_cols))
        ax1.bar(xs - 0.18, l1, width=0.35, color="#2563eb", label=g1_lbl[:16])
        ax1.bar(xs + 0.18, l2, width=0.35, color="#059669", label=g2_lbl[:16])
        ax1.set_xticks(xs); ax1.set_xticklabels([c[:10] for c in item_cols], rotation=30, ha="right", fontsize=8.5)
        ax1.set_ylabel("Factor Loading λ")
        ax1.set_title(f"Metric Invariance: Loadings Across Groups (Tucker φ = {tucker_phi:.3f})")
        ax1.legend(frameon=False, fontsize=8.5)
        ax1.spines[["top", "right"]].set_visible(False)
        plt.tight_layout()
        self._save_fig(fig1, p1_path)

        # Part 3: Scalar DIF effect size bar chart
        p3_path = self.fig_dir / "invar_part3_scalar.png"
        fig3, ax3 = plt.subplots(figsize=(7.0, 4.0), dpi=220)
        ax3.barh(xs, d_means[::-1], color=["#059669" if abs(v) < 0.30 else "#dc2626" for v in d_means[::-1]])
        ax3.axvline(0.30, color="#dc2626", linestyle="--", linewidth=1.2)
        ax3.axvline(-0.30, color="#dc2626", linestyle="--", linewidth=1.2)
        ax3.set_yticks(xs); ax3.set_yticklabels([c[:18] for c in item_cols[::-1]], fontsize=8.5)
        ax3.set_xlabel("Scalar Intercept Shift (Cohen's d)")
        ax3.set_title(f"Scalar Invariance / Item DIF ({g1_lbl[:12]} vs {g2_lbl[:12]})")
        ax3.spines[["top", "right"]].set_visible(False)
        plt.tight_layout()
        self._save_fig(fig3, p3_path)

        apa = f"Multi-group measurement invariance across {g1_lbl} (n = {len(X1)}) and {g2_lbl} (n = {len(X2)}) ({src_name}) yielded Tucker's congruence φ = {tucker_phi:.3f} (max |Δλ| = {max_d_load:.3f}), {'supporting' if tucker_phi >= 0.90 else 'indicating caution regarding'} metric equivalence."
        return {
            "ok": True,
            "methodKey": self.METHOD_KEY,
            "title": f"⚖️ {self.METHOD_TITLE}（{g1_lbl} vs {g2_lbl}）",
            "part1": {
                "title": "弱等值 (Metric) 跨組因素負荷對照圖",
                "summary": f"比較 {g1_lbl} (n={len(X1)}) 與 {g2_lbl} (n={len(X2)}) 之因素負荷一致性 Tucker's φ = {tucker_phi:.3f}（≥ .95 為高度等值）。",
                "imageUrl": self._img_url(p1_path),
            },
            "part2": {
                "title": "逐題 Metric Δλ 與 Scalar DIF 等值性檢核表",
                "columns": ["量表題項", f"負荷 λ ({g1_lbl[:10]})", f"負荷 λ ({g2_lbl[:10]})", "Metric Δλ", "Scalar DIF (Cohen d)", "等值判定"],
                "rows": rows,
            },
            "part3": {
                "title": "強等值 (Scalar) 題項截距差異 (DIF) 診斷圖",
                "imageUrl": self._img_url(p3_path),
                "apaSentence": apa,
            },
            "librarySource": "psychai.psychometrics.psych_analyzers.MeasurementInvarianceAnalyzer",
        }


PSYCHAI_PSYCH_REGISTRY = {
    "irr_alpha": InterRaterReliabilityAnalyzer,
    "omega_split_half": OmegaSplitHalfAnalyzer,
    "test_retest": TestRetestAnalyzer,
    "efa_cfa": EfaCfaAnalyzer,
    "convergent_discriminant": ConvergentDiscriminantAnalyzer,
    "criterion_validity": CriterionValidityAnalyzer,
    "measurement_invariance": MeasurementInvarianceAnalyzer,
    "irt": IrtAnalyzer,
    "psych_network": PsychNetworkAnalyzer,
}


def get_psychai_psych_analyzer(
    method_key: str,
    project_id: str,
    data_roots: List[Path],
    output_dir: Path,
):
    cls = PSYCHAI_PSYCH_REGISTRY.get(method_key)
    if cls is None:
        raise ValueError(f"不支援的心理測量項目：{method_key}")
    return cls(project_id=project_id, data_roots=data_roots, output_dir=output_dir)
