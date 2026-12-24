# Copyright (c) 2026 Ivan Liu.
# Licensed under the GNU Affero General Public License v3.0 (AGPL-3.0).
"""Reusable OOP base class for progressive single-modality analyzers in psychai.

Provides shared media discovery, participant ID normalization, dependent-variable (DV)
discovery, Benjamini-Hochberg FDR correction, and reusable univariate statistical
analysis (OLS regression for numeric DVs; One-way ANOVA for categorical DVs) with
300-DPI publication-grade visualization.
"""

from __future__ import annotations

import math
import re
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from psychai.feature.feature_extractor.feature_extractor import IFeatureExtractor


class BaseModalityAnalyzer(IFeatureExtractor, ABC):
    """Abstract base class for all reusable progressive modality analyzers in psychai."""

    IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
    AUDIO_EXTS = {".wav", ".mp3", ".flac", ".m4a", ".ogg"}
    EXCLUDE_DIRS = {"psychai_outputs", "03_reference_baseline", "__pycache__", ".git", "node_modules"}

    def __init__(
        self,
        project_id: str = "default",
        data_roots: Optional[List[Path]] = None,
        output_dir: Optional[Path] = None,
    ) -> None:
        super().__init__()
        self.project_id = project_id
        self.data_roots = [Path(p) for p in (data_roots or []) if p and Path(p).exists()]
        self.output_dir = Path(output_dir) if output_dir else Path("./psychai_outputs")
        self.data_dir = self.output_dir / "data"
        self.fig_dir = self.output_dir / "figures"
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.fig_dir.mkdir(parents=True, exist_ok=True)
        self.configs: Dict[str, Any] = {}

    def set_configs(self, settings: dict) -> None:
        """Apply extraction/analysis configuration settings (IFeatureExtractor contract)."""
        if isinstance(settings, dict):
            self.configs.update(settings)
            if "data_roots" in settings and settings["data_roots"]:
                self.data_roots = [Path(p) for p in settings["data_roots"] if p and Path(p).exists()]
            if "output_dir" in settings and settings["output_dir"]:
                self.output_dir = Path(settings["output_dir"])
                self.data_dir = self.output_dir / "data"
                self.fig_dir = self.output_dir / "figures"
                self.data_dir.mkdir(parents=True, exist_ok=True)
                self.fig_dir.mkdir(parents=True, exist_ok=True)

    def _is_excluded(self, p: Path) -> bool:
        parts = {part.lower() for part in p.parts}
        return any(ex in parts for ex in self.EXCLUDE_DIRS)

    def discover_media_files(self) -> Tuple[List[Path], List[Path]]:
        """Discover all (static_images, dynamic_videos) across registered data roots."""
        images: List[Path] = []
        videos: List[Path] = []
        seen = set()
        for root in self.data_roots:
            candidates = [root] if root.is_file() else list(root.rglob("*"))
            for p in sorted(candidates):
                if not p.is_file() or self._is_excluded(p):
                    continue
                rp = str(p.resolve())
                if rp in seen:
                    continue
                seen.add(rp)
                ext = p.suffix.lower()
                if ext in self.IMAGE_EXTS:
                    images.append(p)
                elif ext in self.VIDEO_EXTS:
                    videos.append(p)
        return images, videos

    @staticmethod
    def normalize_pid(raw: Any) -> str:
        """Normalize participant identifiers (e.g., 'PS-9_001_23_...' -> '1', 'P012' -> '12')."""
        s = str(raw or "").strip()
        if not s:
            return ""
        if re.fullmatch(r"\d+(?:\.0+)?", s):
            return str(int(float(s)))
        m = re.search(r"(?:^|[_\-\s])(?:ps-\d+_|sub[-_]?|subj[-_]?|pid[-_]?|[ps])(\d{1,5})", s, flags=re.I)
        if m:
            return str(int(m.group(1)))
        m2 = re.search(r"(?:^|[_\-\s])(\d{1,5})(?:[_\-\s\.]|$)", s)
        if m2:
            return str(int(m2.group(1)))
        return Path(s).stem.lower()

    def discover_dv_candidates(self) -> List[Dict[str, Any]]:
        """Scan CSV files in data_roots for participant-indexed numeric or categorical DV columns."""
        candidates: List[Dict[str, Any]] = []
        seen_files = set()
        id_col_names = {"pid", "participant_id", "subject_id", "sub_id", "id", "participant"}
        skip_dv_names = {
            "export_row",
            "n_items_answered",
            "start_time",
            "submit_time",
            "timestamp",
            "filename",
            "file",
            "path",
            "video",
            "transcript",
            "text",
            "version",
            "construct",
            "split",
            "fold",
            "group",
        }
        for root in self.data_roots:
            csv_files = [root] if (root.is_file() and root.suffix.lower() == ".csv") else sorted(root.rglob("*.csv"))
            for fp in csv_files:
                if not fp.is_file() or self._is_excluded(fp):
                    continue
                rfp = str(fp.resolve())
                if rfp in seen_files:
                    continue
                seen_files.add(rfp)
                try:
                    df = pd.read_csv(fp, nrows=300)
                except Exception:
                    continue
                if df.empty or len(df.columns) < 2:
                    continue
                id_col = None
                for col in df.columns:
                    if str(col).strip().lower() in id_col_names:
                        id_col = col
                        break
                if not id_col:
                    continue
                if int(df[id_col].nunique(dropna=True)) < 3:
                    continue
                for col in df.columns:
                    cl = str(col).strip().lower()
                    if col == id_col or cl in skip_dv_names or cl.startswith("unnamed"):
                        continue
                    ser = df[col].dropna()
                    if len(ser) < 5:
                        continue
                    n_uniq = int(ser.nunique())
                    if n_uniq < 2:
                        continue
                    is_num = pd.api.types.is_numeric_dtype(ser)
                    if is_num and n_uniq >= 3:
                        dv_type = "numeric"
                    elif n_uniq <= 10:
                        dv_type = "categorical"
                    else:
                        continue
                    priority = 0
                    if any(
                        k in cl
                        for k in (
                            "dv_",
                            "intensity",
                            "consensus",
                            "sympathy",
                            "inspired",
                            "elevation",
                            "score",
                            "rating",
                            "label",
                            "condition",
                            "emotion",
                        )
                    ):
                        priority = 3 if ("dv_" in cl or "master" in fp.name.lower()) else 2
                    elif dv_type == "numeric":
                        priority = 1
                    candidates.append(
                        {
                            "file": rfp,
                            "fileName": fp.name,
                            "idCol": str(id_col),
                            "dvCol": str(col),
                            "dvType": dv_type,
                            "nRows": int(len(ser)),
                            "nUnique": n_uniq,
                            "priority": priority,
                            "label": f"{fp.name} → {col} ({'數值連續' if dv_type == 'numeric' else '類別'})",
                        }
                    )
        candidates.sort(key=lambda x: (-x["priority"], x["fileName"], x["dvCol"]))
        return candidates[:40]

    def load_cached_feature_rows(
        self,
        csv_path: Path,
        key_col: str = "filename",
        required_cols: Optional[List[str]] = None,
    ) -> Tuple[List[Dict[str, Any]], set]:
        """Load already-extracted rows from an existing CSV so full runs skip pilot-cached samples.

        Automatically invalidates stale caches whose feature columns do not match the current
        FEATURE_SPECS schema (e.g., after upgrading from legacy blendshapes to FACS AU features),
        preventing N=0 / blank summaries and downstream univariate failures.
        """
        if not csv_path.exists():
            return [], set()
        try:
            df_old = pd.read_csv(csv_path)
            if df_old.empty or key_col not in df_old.columns:
                return [], set()
            expected = required_cols
            if expected is None:
                specs = getattr(self, "FEATURE_SPECS", None) or []
                expected = [c for c, _, _ in specs]
            if expected:
                present = [c for c in expected if c in df_old.columns]
                if len(present) < max(1, int(len(expected) * 0.5)):
                    # Schema mismatch (legacy cache) -> invalidate so features are freshly extracted
                    return [], set()
            rows = df_old.to_dict(orient="records")
            done_keys = {str(v).strip() for v in df_old[key_col].dropna().tolist() if str(v).strip()}
            return rows, done_keys
        except Exception:
            return [], set()

    @staticmethod
    def bh_fdr(pvals: List[float]) -> List[float]:
        """Benjamini-Hochberg FDR p-value adjustment."""
        n = len(pvals)
        if n == 0:
            return []
        arr = np.array([1.0 if (p is None or math.isnan(p)) else float(p) for p in pvals], dtype=float)
        order = np.argsort(arr)
        ranked = arr[order]
        q = np.empty(n, dtype=float)
        prev = 1.0
        for i in range(n - 1, -1, -1):
            val = min(prev, ranked[i] * n / (i + 1))
            q[i] = min(1.0, max(0.0, val))
            prev = q[i]
        out = np.empty(n, dtype=float)
        out[order] = q
        return [float(x) for x in out]

    def run_univariate_analysis(
        self,
        df_feat: pd.DataFrame,
        feature_specs: List[Tuple[str, str, str]],
        prefix: str = "modality",
        dv_file: Optional[str] = None,
        dv_column: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Reusable univariate statistical analysis (OLS regression or One-way ANOVA) + 300-DPI plot."""
        df_work = df_feat.copy()
        df_work["pid_norm"] = df_work["pid"].apply(self.normalize_pid)
        feat_cols = [c for c, _, _ in feature_specs if c in df_work.columns]
        df_pid = df_work.groupby("pid_norm", as_index=False)[feat_cols].mean(numeric_only=True)

        dv_candidates = self.discover_dv_candidates()
        if not dv_candidates:
            raise RuntimeError("在資料目錄中找不到可對齊受試者編號（pid）的應變項 CSV 檔案。")

        selected = None
        if dv_file and dv_column:
            for c in dv_candidates:
                if (c["file"] == dv_file or c["fileName"] == dv_file) and c["dvCol"] == dv_column:
                    selected = c
                    break
        if selected is None:
            num_cands = [c for c in dv_candidates if c["dvType"] == "numeric"]
            selected = num_cands[0] if num_cands else dv_candidates[0]

        df_dv = pd.read_csv(selected["file"])
        df_dv["pid_norm"] = df_dv[selected["idCol"]].apply(self.normalize_pid)
        dv_col = selected["dvCol"]
        dv_type = selected["dvType"]

        if dv_type == "numeric":
            df_dv[dv_col] = pd.to_numeric(df_dv[dv_col], errors="coerce")
            df_dv_agg = df_dv.groupby("pid_norm", as_index=False)[dv_col].mean()
        else:
            df_dv_agg = df_dv.dropna(subset=[dv_col]).groupby("pid_norm", as_index=False)[dv_col].first()

        merged = pd.merge(df_pid, df_dv_agg, on="pid_norm", how="inner").dropna(subset=[dv_col])
        if len(merged) < 3:
            return {
                "ok": True,
                "dvFile": selected["file"],
                "dvFileName": selected["fileName"],
                "dvSource": selected["fileName"],
                "dvCol": dv_col,
                "dvColumn": dv_col,
                "dvType": dv_type,
                "methodName": "樣本不足（需至少 3 筆對齊樣本）",
                "testType": "樣本不足",
                "nMatched": int(len(merged)),
                "nSignificant": 0,
                "significantCount": 0,
                "results": [],
                "dvCandidates": dv_candidates,
                "note": f"⚠️ 目前僅對齊 N={len(merged)} 筆樣本（相關／迴歸至少需 3 筆），請在「⚙ 設定」將試跑上限調至 ≥3 或改用完整執行。",
                "librarySource": "psychai.feature.modality_analyzer.BaseModalityAnalyzer",
            }

        spec_map = {c: (lbl, kind) for c, lbl, kind in feature_specs}
        results: List[Dict[str, Any]] = []
        raw_pvals: List[float] = []

        for col in feat_cols:
            sub = merged[[col, dv_col]].dropna()
            n_obs = int(len(sub))
            if n_obs < 3 or sub[col].nunique() < 2:
                continue
            lbl, kind = spec_map[col]
            if dv_type == "numeric":
                if sub[dv_col].nunique() < 2:
                    continue
                reg = stats.linregress(sub[col].astype(float), sub[dv_col].astype(float))
                r_val = float(reg.rvalue)
                p_val = float(reg.pvalue) if not math.isnan(float(reg.pvalue)) else 1.0
                results.append(
                    {
                        "feature": col,
                        "label": lbl,
                        "kind": kind,
                        "n": n_obs,
                        "test": "OLS 線性迴歸",
                        "statLabel": f"r = {r_val:+.3f}, β = {reg.slope:+.3f}",
                        "effectSize": round(r_val, 4),
                        "r2": round(r_val**2, 4),
                        "p": round(p_val, 4),
                        "absEffect": abs(r_val),
                    }
                )
                raw_pvals.append(p_val)
            else:
                groups = [g[col].astype(float).values for _, g in sub.groupby(dv_col) if len(g) >= 2]
                if len(groups) < 2:
                    # Small-sample pilot fallback: encode category codes and compute correlation so Part 3 still runs
                    codes = pd.Categorical(sub[dv_col]).codes.astype(float)
                    if len(np.unique(codes)) < 2:
                        continue
                    reg = stats.linregress(sub[col].astype(float), codes)
                    r_val = float(reg.rvalue)
                    p_val = float(reg.pvalue) if not math.isnan(float(reg.pvalue)) else 1.0
                    results.append(
                        {
                            "feature": col,
                            "label": lbl,
                            "kind": kind,
                            "n": n_obs,
                            "test": "小樣本相關 (Pilot r)",
                            "statLabel": f"r = {r_val:+.3f} (N={n_obs})",
                            "effectSize": round(r_val, 4),
                            "r2": round(r_val**2, 4),
                            "p": round(p_val, 4),
                            "absEffect": abs(r_val),
                        }
                    )
                    raw_pvals.append(p_val)
                    continue
                f_stat, p_val = stats.f_oneway(*groups)
                grand_mean = float(sub[col].mean())
                ss_between = sum(len(g) * (float(np.mean(g)) - grand_mean) ** 2 for g in groups)
                ss_total = float(np.sum((sub[col].astype(float) - grand_mean) ** 2))
                eta2 = ss_between / ss_total if ss_total > 0 else 0.0
                results.append(
                    {
                        "feature": col,
                        "label": lbl,
                        "kind": kind,
                        "n": n_obs,
                        "test": "One-way ANOVA",
                        "statLabel": f"F = {float(f_stat):.2f}, η² = {eta2:.3f}",
                        "effectSize": round(eta2, 4),
                        "r2": round(eta2, 4),
                        "p": round(float(p_val), 4),
                        "absEffect": eta2,
                    }
                )
                raw_pvals.append(float(p_val))

        qvals = self.bh_fdr(raw_pvals)
        for rec, qv in zip(results, qvals):
            rec["fdrQ"] = round(qv, 4)
            rec["sig"] = "p < .05" if rec["p"] < 0.05 else "n.s."
            rec["significant"] = bool(rec["p"] < 0.05)
            rec["effectLabel"] = f"R² = {rec['r2']:.3f}" if dv_type == "numeric" else f"η² = {rec['r2']:.3f}"

        results.sort(key=lambda x: (x["p"], -x["absEffect"]))

        uni_csv = self.data_dir / f"{prefix}_univariate_results.csv"
        pd.DataFrame(results).to_csv(uni_csv, index=False, encoding="utf-8-sig")

        fig_path = self.fig_dir / f"{prefix}_univariate_summary.png"
        self.plot_univariate_figure(merged, results, dv_col, dv_type, fig_path)

        from urllib.parse import quote

        plot_url = f"/api/fs/image?path={quote(str(fig_path.resolve()), safe='')}"
        sig_cnt = sum(1 for r in results if r["p"] < 0.05)
        method_lbl = "簡單線性迴歸 (OLS / Pearson r)" if dv_type == "numeric" else "單因子變異數分析 (One-way ANOVA)"

        return {
            "ok": True,
            "dvFile": selected["file"],
            "dvFileName": selected["fileName"],
            "dvSource": selected["fileName"],
            "dvCol": dv_col,
            "dvColumn": dv_col,
            "dvType": dv_type,
            "methodName": method_lbl,
            "testType": method_lbl,
            "nMatched": int(len(merged)),
            "nSignificant": sig_cnt,
            "significantCount": sig_cnt,
            "results": results,
            "dvCandidates": dv_candidates,
            "csvRelPath": f"psychai_outputs/data/{uni_csv.name}",
            "figRelPath": f"psychai_outputs/figures/{fig_path.name}",
            "plotUrl": plot_url,
            "librarySource": "psychai.feature.modality_analyzer.BaseModalityAnalyzer",
        }

    @staticmethod
    def plot_univariate_figure(
        merged: pd.DataFrame,
        results: List[Dict[str, Any]],
        dv_col: str,
        dv_type: str,
        out_path: Path,
    ) -> None:
        """Render a reusable 2-panel 300-DPI English publication figure for univariate results."""
        plt.rcParams["font.family"] = "DejaVu Sans"
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=300)
        top_n = results[:10][::-1]
        if top_n:
            names = [r["feature"].replace("_ratio", "").replace("_mean", " (S)").replace("_std", " (D)") for r in top_n]
            vals = [r["effectSize"] for r in top_n]
            colors = ["#E64B35" if r["p"] < 0.05 else "#4DBBD5" for r in top_n]
            ax1.barh(names, vals, color=colors, edgecolor="#1e293b", linewidth=0.7)
            if dv_type == "numeric":
                ax1.axvline(0, color="#334155", linewidth=0.9, linestyle="--")
                ax1.set_xlabel(f"Pearson r with {dv_col}", fontsize=11, fontweight="bold")
            else:
                ax1.set_xlabel(f"Effect Size (η²) across {dv_col}", fontsize=11, fontweight="bold")
            ax1.set_title("A. Top Features (Red: p < .05)", fontsize=11.5, fontweight="bold", loc="left")
            ax1.spines["top"].set_visible(False)
            ax1.spines["right"].set_visible(False)
            ax1.tick_params(axis="y", labelsize=9.5)

            top1 = results[0]
            f_col = top1["feature"]
            sub = merged[[f_col, dv_col]].dropna()
            if dv_type == "numeric":
                x = sub[f_col].astype(float).values
                y = sub[dv_col].astype(float).values
                ax2.scatter(x, y, color="#3C5488", alpha=0.75, s=36, edgecolor="#fff", linewidth=0.5)
                if len(x) >= 2:
                    slope, intercept = np.polyfit(x, y, 1)
                    xs = np.linspace(x.min(), x.max(), 50)
                    ax2.plot(xs, slope * xs + intercept, color="#E64B35", linewidth=2.0)
                ax2.set_xlabel(f_col, fontsize=10.5, fontweight="bold")
                ax2.set_ylabel(dv_col, fontsize=10.5, fontweight="bold")
                ax2.set_title(
                    f"B. Strongest Predictor (r={top1['effectSize']:+.3f}, p={top1['p']:.4f})",
                    fontsize=11,
                    fontweight="bold",
                    loc="left",
                )
            else:
                grp_names, grp_means, grp_se = [], [], []
                for g_lbl, g_df in sub.groupby(dv_col):
                    grp_names.append(str(g_lbl))
                    grp_means.append(float(g_df[f_col].mean()))
                    grp_se.append(float(g_df[f_col].std(ddof=1) / max(np.sqrt(len(g_df)), 1)))
                ax2.bar(
                    grp_names, grp_means, yerr=grp_se, color="#00A087", capsize=4, edgecolor="#1e293b", linewidth=0.7
                )
                ax2.set_ylabel(f_col, fontsize=10.5, fontweight="bold")
                ax2.set_title(
                    f"B. Top Feature by {dv_col} (p={top1['p']:.4f})", fontsize=11, fontweight="bold", loc="left"
                )
            ax2.spines["top"].set_visible(False)
            ax2.spines["right"].set_visible(False)

        plt.tight_layout()
        from psychai.visualization.figure_engine import PsychAIFigureEngine

        PsychAIFigureEngine.save_figure(fig, out_path, dpi=300)

    @abstractmethod
    def generate_visual_demo(self, sample_path: Optional[str] = None) -> Dict[str, Any]:
        """Part 1: Generate visual feature demonstration."""

    @abstractmethod
    def extract_all_features(self, max_frames_per_video: int = 10) -> Dict[str, Any]:
        """Part 2: Extract all modality features across dataset."""

    @abstractmethod
    def analyze_univariate(
        self,
        dv_file: Optional[str] = None,
        dv_column: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Part 3: Run univariate statistical analysis against primary DV."""
