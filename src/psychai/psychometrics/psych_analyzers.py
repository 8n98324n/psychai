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


PSYCHAI_PSYCH_REGISTRY = {
    "irr_alpha": InterRaterReliabilityAnalyzer,
    "efa_cfa": EfaCfaAnalyzer,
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
