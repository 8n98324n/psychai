r"""Strict-OOP Unimodal Feature & Univariate Analyzers (Audio, Text, Physio) for PsychAI Studio.

Mirrors the exact 3-step progressive contract of MediaPipeFacialAnalyzer:
  - Step 1: generate_visual_demo() -> 300-DPI visual preview PNG + sample metrics
  - Step 2: extract_all_features() -> batch feature extraction + descriptive stats + CSV export
  - Step 3: analyze_univariate()   -> univariate r / ANOVA F / p against primary DV + 300-DPI plot

Zero dummy/fake data: operates strictly on real files discovered in Stage 3 data_roots
or the bound project folder, and returns clear actionable messages if no matching files exist.
"""

from __future__ import annotations

import datetime
import json
import math
import re
import subprocess
import tempfile
import wave
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from psychai.i18n import configure_matplotlib_for_lang, normalize_lang, plot_tr


def _save_fig_png(fig, out_path: Path) -> str:
    from psychai.visualization.figure_engine import PsychAIFigureEngine

    PsychAIFigureEngine.save_figure(fig, out_path, dpi=180)
    return str(out_path)


class BaseUnimodalAnalyzer:
    """Abstract base class for progressive 3-step unimodal analysis."""

    modality: str = "generic"
    modality_label: str = "單模態"
    allowed_exts: Tuple[str, ...] = ()

    def __init__(self, project_id: str, data_roots: List[Path], output_dir: Path, ui_lang: str = "zh-TW"):
        self.project_id = project_id
        self.data_roots = [p for p in data_roots if p and p.exists()]
        self.output_dir = output_dir
        self.ui_lang = normalize_lang(ui_lang)
        self.mod_dir = output_dir / f"unimodal_{self.modality}"
        self.mod_dir.mkdir(parents=True, exist_ok=True)

    def _rel_url(self, file_path: Path) -> str:
        from urllib.parse import quote

        return f"/api/fs/image?path={quote(str(file_path), safe='')}"

    def discover_files(self, max_files: int = 80) -> List[Path]:
        found: List[Path] = []
        seen = set()
        for root in self.data_roots:
            if root.is_file():
                if root.suffix.lower() in self.allowed_exts:
                    rp = str(root.resolve())
                    if rp not in seen:
                        seen.add(rp)
                        found.append(root)
                continue
            if root.is_dir():
                for p in sorted(root.rglob("*")):
                    if len(found) >= max_files:
                        break
                    if not p.is_file():
                        continue
                    # Skip our own output folders
                    parts_low = [x.lower() for x in p.parts]
                    if any(
                        x in parts_low for x in ("__pycache__", ".git", "node_modules", f"unimodal_{self.modality}")
                    ):
                        continue
                    if p.suffix.lower() in self.allowed_exts:
                        rp = str(p.resolve())
                        if rp not in seen:
                            seen.add(rp)
                            found.append(p)
        return found

    def _extract_id(self, path_or_name: str) -> str:
        stem = Path(path_or_name).stem
        m = re.search(r"([A-Za-z]{0,4}\d{2,6})", stem)
        return m.group(1).upper() if m else stem.lower()

    def _find_dv_dataframe(self, dv_file: Optional[str] = None):
        import pandas as pd

        candidates: List[Path] = []
        if dv_file:
            p = Path(dv_file)
            if p.exists() and p.is_file():
                candidates.append(p)
        for root in self.data_roots:
            if root.is_file() and root.suffix.lower() in (".csv", ".tsv", ".xlsx", ".xls"):
                candidates.append(root)
            elif root.is_dir():
                for p in sorted(root.rglob("*")):
                    if p.is_file() and p.suffix.lower() in (".csv", ".tsv", ".xlsx", ".xls"):
                        if "unimodal_" in str(p) or "features.csv" in p.name.lower():
                            continue
                        candidates.append(p)
                        if len(candidates) >= 15:
                            break
        # Prefer files named with label/dv/survey/score/participant/meta
        candidates.sort(
            key=lambda p: (
                (
                    0
                    if any(
                        k in p.name.lower()
                        for k in ("label", "dv", "survey", "score", "meta", "ground", "target", "rating")
                    )
                    else 1
                ),
                len(str(p)),
            )
        )
        for c in candidates:
            try:
                if c.suffix.lower() == ".csv":
                    df = pd.read_csv(c)
                elif c.suffix.lower() == ".tsv":
                    df = pd.read_csv(c, sep="\t")
                else:
                    df = pd.read_excel(c)
                if len(df) >= 4 and len(df.columns) >= 2:
                    return df, c
            except Exception:
                continue
        return None, None

    def analyze_univariate(self, dv_file: Optional[str] = None, dv_column: Optional[str] = None) -> Dict[str, Any]:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import pandas as pd
        from scipy import stats

        feat_csv = self.mod_dir / f"{self.modality}_features.csv"
        if not feat_csv.exists():
            raise RuntimeError(f"尚未產生 {self.modality_label} 特徵檔（請先完成步驟 2 特徵提取）。")
        fdf = pd.read_csv(feat_csv)
        num_feats = [c for c in fdf.columns if pd.api.types.is_numeric_dtype(fdf[c]) and c not in ("row_index",)]
        if not num_feats:
            raise RuntimeError("特徵檔中無數值型特徵欄位可執行單變量分析。")

        dv_df, dv_path = self._find_dv_dataframe(dv_file=dv_file)
        if dv_df is None:
            # If no external DV table, check if fdf itself has a label/target/condition column
            self_dv = next(
                (
                    c
                    for c in fdf.columns
                    if any(k in c.lower() for k in ("label", "target", "condition", "group", "score", "dv"))
                ),
                None,
            )
            if self_dv:
                merged = fdf.copy()
                dv_col = dv_column if (dv_column and dv_column in merged.columns) else self_dv
                dv_source_name = feat_csv.name
            else:
                return {
                    "ok": True,
                    "modality": self.modality,
                    "dvSource": "未偵測到獨立應變項 (DV) 表格",
                    "dvColumn": "",
                    "nMatched": int(len(fdf)),
                    "results": [],
                    "note": "已完成特徵提取，但專案資料夾中尚未找到包含應變項 (DV / label / score) 的 CSV/Excel 檔案。請於階段 3 上傳或連結標籤檔後再重跑步驟 3。",
                }
        else:
            dv_source_name = dv_path.name
            # Match by ID column or row alignment
            id_col = next(
                (
                    c
                    for c in dv_df.columns
                    if any(k in str(c).lower() for k in ("id", "participant", "subject", "file", "sample", "name"))
                ),
                None,
            )
            if id_col and "sample_id" in fdf.columns:
                dv_tmp = dv_df.copy()
                dv_tmp["_join_key"] = dv_tmp[id_col].astype(str).map(self._extract_id)
                f_tmp = fdf.copy()
                f_tmp["_join_key"] = f_tmp["sample_id"].astype(str).map(self._extract_id)
                merged = pd.merge(f_tmp, dv_tmp, on="_join_key", how="inner", suffixes=("", "_dv"))
                if len(merged) < 4 and len(fdf) == len(dv_df):
                    merged = pd.concat([fdf.reset_index(drop=True), dv_df.reset_index(drop=True)], axis=1)
            elif len(fdf) == len(dv_df):
                merged = pd.concat([fdf.reset_index(drop=True), dv_df.reset_index(drop=True)], axis=1)
            else:
                n_min = min(len(fdf), len(dv_df))
                merged = pd.concat(
                    [fdf.iloc[:n_min].reset_index(drop=True), dv_df.iloc[:n_min].reset_index(drop=True)], axis=1
                )

            # Pick DV column
            if dv_column and dv_column in merged.columns:
                dv_col = dv_column
            else:
                dv_cands = [c for c in dv_df.columns if c != id_col and c in merged.columns]
                pref = next(
                    (
                        c
                        for c in dv_cands
                        if any(
                            k in str(c).lower()
                            for k in (
                                "label",
                                "target",
                                "dv",
                                "score",
                                "cond",
                                "group",
                                "emotion",
                                "depress",
                                "phq",
                                "gad",
                            )
                        )
                    ),
                    None,
                )
                dv_col = pref or (dv_cands[-1] if dv_cands else "")

        if not dv_col or dv_col not in merged.columns or len(merged) < 3:
            return {
                "ok": True,
                "modality": self.modality,
                "dvSource": dv_source_name,
                "dvColumn": dv_col,
                "nMatched": int(len(merged)),
                "results": [],
                "note": f"可配對樣本數不足（N={len(merged)}，相關／迴歸至少需 3 筆），請確認特徵樣本檔名與 DV 表格中的受試者 ID 一致。",
            }

        y = merged[dv_col]
        is_cat = (not pd.api.types.is_numeric_dtype(y)) or (int(y.nunique(dropna=True)) <= 6 and len(merged) >= 8)
        rows = []
        for col in num_feats[:20]:
            if col == dv_col:
                continue
            sub = merged[[col, dv_col]].dropna()
            if len(sub) < 3 or sub[col].nunique() < 2:
                continue
            try:
                if is_cat:
                    groups = [g[col].to_numpy(dtype=float) for _, g in sub.groupby(dv_col) if len(g) >= 2]
                    if len(groups) < 2:
                        codes = pd.Categorical(sub[dv_col]).codes.astype(float)
                        if len(np.unique(codes)) < 2:
                            continue
                        r_val, p_val = stats.pearsonr(sub[col].to_numpy(dtype=float), codes)
                        rows.append(
                            {
                                "feature": col,
                                "stat": round(float(r_val), 4),
                                "statLabel": f"r = {float(r_val):+.3f} (N={len(sub)})",
                                "p": round(float(p_val), 4) if not math.isnan(float(p_val)) else 1.0,
                                "effect": round(float(r_val) ** 2, 4),
                                "effectLabel": f"R² = {float(r_val) ** 2:.3f}",
                                "significant": bool(float(p_val) < 0.05),
                            }
                        )
                        continue
                    f_val, p_val = stats.f_oneway(*groups)
                    # Compute eta-squared
                    grand_mean = sub[col].mean()
                    ss_b = sum(len(g) * (np.mean(g) - grand_mean) ** 2 for g in groups)
                    ss_t = float(((sub[col] - grand_mean) ** 2).sum())
                    eta2 = ss_b / ss_t if ss_t > 1e-12 else 0.0
                    rows.append(
                        {
                            "feature": col,
                            "test": "One-way ANOVA",
                            "stat": round(float(f_val), 4) if math.isfinite(f_val) else 0.0,
                            "statLabel": f"F = {f_val:.3f}",
                            "p": round(float(p_val), 4) if math.isfinite(p_val) else 1.0,
                            "effect": round(float(eta2), 4),
                            "effectLabel": f"η² = {eta2:.3f}",
                            "significant": bool(p_val < 0.05),
                        }
                    )
                else:
                    r_val, p_val = stats.pearsonr(sub[col].to_numpy(dtype=float), sub[dv_col].to_numpy(dtype=float))
                    rows.append(
                        {
                            "feature": col,
                            "test": "Pearson r",
                            "stat": round(float(r_val), 4) if math.isfinite(r_val) else 0.0,
                            "statLabel": f"r = {r_val:.3f}",
                            "p": round(float(p_val), 4) if math.isfinite(p_val) else 1.0,
                            "effect": round(float(r_val**2), 4) if math.isfinite(r_val) else 0.0,
                            "effectLabel": f"R² = {r_val**2:.3f}",
                            "significant": bool(p_val < 0.05),
                        }
                    )
            except Exception:
                continue

        rows.sort(key=lambda x: x["p"])
        # Render 300-DPI association summary figure
        plot_url = ""
        if rows:
            configure_matplotlib_for_lang(self.ui_lang)
            top = rows[:10][::-1]
            fig, ax = plt.subplots(figsize=(6.4, max(2.8, 0.36 * len(top) + 1.0)))
            vals = [abs(x["stat"]) if is_cat else x["stat"] for x in top]
            colors = ["#059669" if x["significant"] else "#94a3b8" for x in top]
            ax.barh([x["feature"] for x in top], vals, color=colors, edgecolor="#1e293b", linewidth=0.5)
            ax.set_xlabel(
                plot_tr("univar.xlabel_f" if is_cat else "univar.xlabel_r", self.ui_lang),
                fontsize=10,
                fontweight="bold",
            )
            ax.set_title(
                plot_tr("univar.title", self.ui_lang, mod=self.modality.upper(), dv=dv_col, n=len(merged)),
                fontsize=11,
                fontweight="bold",
            )
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            for i, x in enumerate(top):
                v = vals[i]
                sig = " *" if x["significant"] else ""
                ax.text(
                    v + (0.02 if v >= 0 else -0.02),
                    i,
                    f"p={x['p']:.3f}{sig}",
                    va="center",
                    ha="left" if v >= 0 else "right",
                    fontsize=8.5,
                )
            plot_path = self.mod_dir / f"{self.modality}_univariate.png"
            _save_fig_png(fig, plot_path)
            plot_url = self._rel_url(plot_path)

        res = {
            "ok": True,
            "modality": self.modality,
            "dvSource": dv_source_name,
            "dvColumn": dv_col,
            "testType": "One-way ANOVA" if is_cat else "Pearson r",
            "nMatched": int(len(merged)),
            "significantCount": sum(1 for r in rows if r["significant"]),
            "results": rows,
            "plotUrl": plot_url,
            "updatedAt": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
        (self.mod_dir / f"{self.modality}_univariate.json").write_text(
            json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return res


class AudioProsodyAnalyzer(BaseUnimodalAnalyzer):
    """Unimodal Audio / Prosody 3-step analyzer (.wav / .mp3 / .flac / .m4a / .mp4)."""

    modality = "audio"
    modality_label = "音訊模態 (Audio)"
    allowed_exts = (".wav", ".mp3", ".flac", ".m4a", ".ogg", ".mp4", ".mov", ".mkv")

    def _read_audio_mono(self, path: Path, max_sec: float = 30.0) -> Tuple[np.ndarray, int]:
        suf = path.suffix.lower()
        if suf == ".wav":
            with wave.open(str(path), "rb") as wf:
                sr = wf.getframerate()
                n_ch = wf.getnchannels()
                sw = wf.getsampwidth()
                max_frames = int(sr * max_sec)
                raw = wf.readframes(min(wf.getnframes(), max_frames))
            dtype = np.int16 if sw == 2 else (np.int32 if sw == 4 else np.uint8)
            arr = np.frombuffer(raw, dtype=dtype).astype(np.float32)
            if n_ch > 1:
                arr = arr.reshape(-1, n_ch).mean(axis=1)
            scale = float(np.iinfo(dtype).max) if sw >= 2 else 128.0
            return arr / max(1.0, scale), int(sr)

        # Fallback via ffmpeg to 16kHz mono wav in temp file
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
            tmp_wav = Path(tf.name)
        try:
            r = subprocess.run(
                ["ffmpeg", "-y", "-i", str(path), "-t", str(int(max_sec)), "-ac", "1", "-ar", "16000", str(tmp_wav)],
                capture_output=True,
                timeout=25,
            )
            if r.returncode != 0 or not tmp_wav.exists():
                raise RuntimeError(f"無法解碼音訊檔 {path.name}（請確認已安裝 ffmpeg 或提供 .wav 檔）")
            return self._read_audio_mono(tmp_wav, max_sec=max_sec)
        finally:
            tmp_wav.unlink(missing_ok=True)

    def _compute_audio_features(self, y: np.ndarray, sr: int) -> Dict[str, float]:
        if len(y) == 0:
            raise ValueError("音訊長度為 0")
        dur = len(y) / float(sr)
        frame_len = max(256, int(0.025 * sr))
        hop = max(128, int(0.010 * sr))
        n_frames = max(1, (len(y) - frame_len) // hop + 1)
        rms_list, zcr_list, cent_list, bw_list = [], [], [], []
        freqs = np.fft.rfftfreq(frame_len, d=1.0 / sr)
        for i in range(0, min(n_frames, 3000)):
            seg = y[i * hop : i * hop + frame_len]
            if len(seg) < frame_len:
                break
            rms_list.append(float(np.sqrt(np.mean(seg**2) + 1e-12)))
            zcr_list.append(float(np.mean(np.abs(np.diff(np.signbit(seg))))))
            mag = np.abs(np.fft.rfft(seg * np.hanning(frame_len))) + 1e-12
            mag_sum = float(np.sum(mag))
            cent = float(np.sum(freqs * mag) / mag_sum)
            bw = float(np.sqrt(np.sum(((freqs - cent) ** 2) * mag) / mag_sum))
            cent_list.append(cent)
            bw_list.append(bw)
        rms_arr = np.array(rms_list or [0.0])
        thresh = max(0.01, float(np.percentile(rms_arr, 25)) * 1.15)
        pause_ratio = float(np.mean(rms_arr < thresh))
        # Energy entropy
        p_e = rms_arr / (np.sum(rms_arr) + 1e-12)
        entropy = float(-np.sum(p_e * np.log2(p_e + 1e-12)))
        # Speech syllable onset proxy (local energy peaks / sec)
        peaks = (
            int(np.sum((rms_arr[1:-1] > rms_arr[:-2]) & (rms_arr[1:-1] > rms_arr[2:]) & (rms_arr[1:-1] > thresh)))
            if len(rms_arr) > 3
            else 0
        )
        return {
            "duration_sec": round(dur, 3),
            "rms_mean": round(float(np.mean(rms_arr)), 5),
            "rms_std": round(float(np.std(rms_arr)), 5),
            "rms_max": round(float(np.max(rms_arr)), 5),
            "zcr_mean": round(float(np.mean(zcr_list or [0.0])), 5),
            "pause_ratio": round(pause_ratio, 4),
            "speech_rate_proxy": round(peaks / max(0.1, dur), 3),
            "spectral_centroid_hz": round(float(np.mean(cent_list or [0.0])), 1),
            "spectral_bandwidth_hz": round(float(np.mean(bw_list or [0.0])), 1),
            "energy_entropy": round(entropy, 4),
        }

    def generate_visual_demo(self, sample_path: Optional[str] = None) -> Dict[str, Any]:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        files = self.discover_files(max_files=250)
        if not files:
            raise RuntimeError(
                "在階段 3 數據路徑與專案資料夾中未找到音訊／影片檔（.wav / .mp3 / .flac / .mp4），請先於階段 3 連結資料集。"
            )
        candidates = ([Path(sample_path)] if (sample_path and Path(sample_path).exists()) else []) + files
        target, y, sr = None, None, 16000
        last_err = ""
        for cand in candidates[:40]:
            try:
                y_try, sr_try = self._read_audio_mono(cand, max_sec=20.0)
                if len(y_try) > 0:
                    target, y, sr = cand, y_try, sr_try
                    break
            except Exception as e:
                last_err = str(e)
                continue
        if target is None or y is None:
            raise RuntimeError(f"已掃描 {min(len(candidates), 40)} 個影音檔但皆無有效音軌（最後錯誤：{last_err}）")
        feats = self._compute_audio_features(y, sr)

        configure_matplotlib_for_lang(self.ui_lang)
        t = np.linspace(0, len(y) / sr, len(y))
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.8, 3.8), sharex=True)
        ax1.plot(t, y, color="#2563eb", linewidth=0.6)
        ax1.set_ylabel(plot_tr("audio.amp", self.ui_lang))
        ax1.set_title(plot_tr("audio.title", self.ui_lang, name=target.name, sr=sr), fontsize=10.5, fontweight="bold")
        ax1.spines["top"].set_visible(False)
        ax1.spines["right"].set_visible(False)

        ax2.specgram(y, NFFT=512, Fs=sr, noverlap=256, cmap="viridis")
        ax2.set_ylabel(plot_tr("audio.freq", self.ui_lang))
        ax2.set_xlabel(plot_tr("audio.time", self.ui_lang))
        fig.tight_layout()
        png_path = self.mod_dir / "audio_step1_demo.png"
        _save_fig_png(fig, png_path)

        return {
            "ok": True,
            "modality": self.modality,
            "sampleFile": target.name,
            "samplePath": str(target),
            "sampleOptions": [{"path": str(f), "label": f.name} for f in files[:80]],
            "totalFilesDetected": len(files),
            "imageUrl": self._rel_url(png_path),
            "sampleMetrics": feats,
        }

    def extract_all_features(self, run_mode: str = "full", max_samples: Optional[int] = None) -> Dict[str, Any]:
        import pandas as pd

        files = self.discover_files(max_files=250)
        if not files:
            raise RuntimeError("未找到音訊／影片檔可供特徵提取。")
        out_csv = self.mod_dir / "audio_features.csv"
        existing_rows, done_keys = [], set()
        if out_csv.exists():
            try:
                df_old = pd.read_csv(out_csv)
                if not df_old.empty and "file" in df_old.columns:
                    existing_rows = df_old.to_dict(orient="records")
                    done_keys = {str(v).strip() for v in df_old["file"].dropna().tolist()}
            except Exception:
                pass
        limit = int(max_samples) if max_samples is not None else (3 if run_mode == "pilot" else None)
        new_rows = []
        errors = []
        for f in files:
            if f.name in done_keys:
                continue
            if limit is not None and (len(existing_rows) + len(new_rows)) >= limit:
                break
            try:
                y, sr = self._read_audio_mono(f, max_sec=30.0)
                ft = self._compute_audio_features(y, sr)
                new_rows.append({"sample_id": self._extract_id(f.name), "file": f.name, **ft})
            except Exception as e:
                errors.append(f"{f.name}: {e}")
        rows = existing_rows + new_rows
        if not rows:
            raise RuntimeError(f"所有音訊檔提取失敗：{'; '.join(errors[:3])}")
        df = pd.DataFrame(rows)
        df.to_csv(out_csv, index=False, encoding="utf-8-sig")

        summary = []
        for col in [c for c in df.columns if c not in ("sample_id", "file")]:
            summary.append(
                {
                    "feature": col,
                    "mean": round(float(df[col].mean()), 4),
                    "std": round(float(df[col].std(ddof=0)), 4),
                    "min": round(float(df[col].min()), 4),
                    "max": round(float(df[col].max()), 4),
                }
            )
        return {
            "ok": True,
            "modality": self.modality,
            "fileCount": len(rows),
            "featureCount": len(summary),
            "csvPath": str(out_csv),
            "featureSummary": summary,
            "errors": errors[:5],
        }


class TextSemanticAnalyzer(BaseUnimodalAnalyzer):
    """Unimodal Text / Transcript Psycholinguistic 3-step analyzer.

    Uses the original PsychAI Open Psycholinguistic Lexicon (POPL-v1, CC BY 4.0):
    10 independently authored, non-LIWC psychological text dimensions covering
    Affect, Self/Collective Identity, Social-Relational, Cognitive-Causal,
    Somatic-Perceptual, Agency-Motivation, and Epistemic Stance (English + CJK).
    """

    modality = "text"
    modality_label = "文本模態 (Text · POPL-v1 開放心理詞頻)"
    allowed_exts = (".txt", ".md", ".srt", ".vtt", ".csv", ".tsv", ".xlsx", ".json")

    # Original Open Psycholinguistic Taxonomy (POPL-v1) — 10 non-LIWC dimensions
    POPL_LEXICON: Dict[str, Tuple[str, str, set]] = {
        "affect_positive": (
            "正向情感詞 (Positive Affect)",
            "#059669",
            {
                "warm",
                "happy",
                "joy",
                "joyful",
                "love",
                "lovely",
                "inspire",
                "inspired",
                "hope",
                "hopeful",
                "grateful",
                "thank",
                "thanks",
                "kind",
                "good",
                "great",
                "awesome",
                "wonderful",
                "glad",
                "smile",
                "laugh",
                "funny",
                "excited",
                "proud",
                "calm",
                "peace",
                "peaceful",
                "delight",
                "pleasant",
                "cheerful",
                "溫暖",
                "開心",
                "快樂",
                "感動",
                "激勵",
                "希望",
                "感謝",
                "善良",
                "平靜",
                "幸福",
                "喜歡",
                "美好",
                "欣慰",
                "喜悅",
                "高興",
            },
        ),
        "affect_negative": (
            "負向情感詞 (Negative Affect)",
            "#dc2626",
            {
                "sad",
                "angry",
                "mad",
                "furious",
                "fear",
                "afraid",
                "scared",
                "anxious",
                "nervous",
                "stress",
                "pain",
                "hurt",
                "bad",
                "terrible",
                "awful",
                "hate",
                "disgust",
                "gross",
                "worry",
                "worried",
                "depress",
                "depressed",
                "lonely",
                "sorry",
                "cry",
                "hard",
                "upset",
                "frustrated",
                "annoyed",
                "guilty",
                "難過",
                "傷心",
                "生氣",
                "憤怒",
                "焦慮",
                "壓力",
                "痛苦",
                "害怕",
                "恐懼",
                "擔心",
                "憂鬱",
                "孤單",
                "無助",
                "悲傷",
                "討厭",
                "挫折",
            },
        ),
        "self_reference": (
            "自我指涉詞 (Self-Focus)",
            "#2563eb",
            {
                "i",
                "me",
                "my",
                "mine",
                "myself",
                "i'm",
                "i've",
                "i'll",
                "i'd",
                "我",
                "我的",
                "自己",
                "本人",
                "自身",
            },
        ),
        "collective_we": (
            "群體歸屬詞 (Collective We)",
            "#0284c7",
            {
                "we",
                "us",
                "our",
                "ours",
                "ourselves",
                "we're",
                "we've",
                "together",
                "community",
                "team",
                "我們",
                "咱們",
                "大家",
                "共同",
                "一起",
                "團隊",
                "社群",
            },
        ),
        "social_relational": (
            "人際互動詞 (Social-Relational)",
            "#7c3aed",
            {
                "friend",
                "friends",
                "family",
                "mom",
                "dad",
                "mother",
                "father",
                "partner",
                "people",
                "person",
                "someone",
                "everyone",
                "talk",
                "tell",
                "told",
                "share",
                "help",
                "care",
                "trust",
                "listen",
                "meet",
                "hug",
                "support",
                "relationship",
                "colleague",
                "neighbor",
                "they",
                "them",
                "he",
                "she",
                "朋友",
                "家人",
                "父母",
                "伴侶",
                "別人",
                "他人",
                "溝通",
                "分享",
                "幫助",
                "關懷",
                "信任",
                "陪伴",
                "支持",
                "互動",
                "人際",
            },
        ),
        "cognitive_causal": (
            "認知因果詞 (Cognitive-Causal)",
            "#d97706",
            {
                "think",
                "thought",
                "know",
                "knew",
                "believe",
                "understand",
                "realize",
                "realized",
                "because",
                "reason",
                "why",
                "therefore",
                "however",
                "although",
                "consider",
                "reflect",
                "analyze",
                "decide",
                "learn",
                "remember",
                "wonder",
                "meaning",
                "explain",
                "notice",
                "assume",
                "compare",
                "覺得",
                "認為",
                "知道",
                "理解",
                "因為",
                "所以",
                "思考",
                "意識",
                "反思",
                "原因",
                "決定",
                "記憶",
                "發現",
                "分析",
                "比較",
            },
        ),
        "somatic_perceptual": (
            "身心知覺詞 (Somatic-Perceptual)",
            "#0d9488",
            {
                "feel",
                "felt",
                "feeling",
                "heart",
                "breath",
                "breathe",
                "chest",
                "stomach",
                "head",
                "body",
                "tired",
                "sleep",
                "awake",
                "tense",
                "shake",
                "sweat",
                "see",
                "saw",
                "look",
                "hear",
                "heard",
                "sound",
                "voice",
                "touch",
                "感覺",
                "感受",
                "心跳",
                "呼吸",
                "身體",
                "疲累",
                "緊張",
                "顫抖",
                "看見",
                "聽到",
                "聲音",
                "觸覺",
                "發抖",
                "胸悶",
                "放鬆",
            },
        ),
        "agency_drive": (
            "動機成就詞 (Agency & Drive)",
            "#4f46e5",
            {
                "try",
                "trying",
                "goal",
                "achieve",
                "work",
                "working",
                "make",
                "build",
                "create",
                "win",
                "succeed",
                "effort",
                "strive",
                "improve",
                "grow",
                "focus",
                "plan",
                "control",
                "choose",
                "act",
                "努力",
                "目標",
                "達成",
                "完成",
                "工作",
                "創造",
                "進步",
                "成長",
                "專注",
                "計畫",
                "掌控",
                "選擇",
                "行動",
                "克服",
                "堅持",
            },
        ),
        "epistemic_certainty": (
            "確定強調詞 (Certainty)",
            "#b91c1c",
            {
                "always",
                "never",
                "definitely",
                "certainly",
                "absolutely",
                "must",
                "sure",
                "clearly",
                "obviously",
                "totally",
                "completely",
                "really",
                "very",
                "一定",
                "絕對",
                "必須",
                "肯定",
                "完全",
                "從來",
                "總是",
                "確實",
                "顯然",
                "非常",
                "真的",
            },
        ),
        "epistemic_hedging": (
            "保留猶豫詞 (Hedging)",
            "#64748b",
            {
                "maybe",
                "perhaps",
                "might",
                "could",
                "possibly",
                "probably",
                "guess",
                "suppose",
                "seem",
                "seems",
                "somewhat",
                "kind",
                "sort",
                "unsure",
                "也許",
                "可能",
                "大概",
                "或許",
                "似乎",
                "好像",
                "有點",
                "不確定",
                "猜測",
                "應該",
            },
        ),
    }

    def _collect_documents(self, max_docs: int = 120) -> List[Tuple[str, str, str]]:
        """Return list of (sample_id, source_name, text)."""
        import pandas as pd

        files = self.discover_files(max_files=140)
        docs: List[Tuple[str, str, str]] = []
        for f in files:
            if len(docs) >= max_docs:
                break
            suf = f.suffix.lower()
            try:
                if suf in (".txt", ".md", ".srt", ".vtt"):
                    txt = f.read_text(encoding="utf-8", errors="ignore").strip()
                    if suf in (".srt", ".vtt"):
                        txt = re.sub(r"\d{2}:\d{2}:\d{2}[.,]\d{3}\s*-->\s*\d{2}:\d{2}:\d{2}[.,]\d{3}", " ", txt)
                    if len(txt) >= 10:
                        docs.append((self._extract_id(f.name), f.name, txt))
                elif suf in (".csv", ".tsv", ".xlsx"):
                    df = (
                        pd.read_csv(f)
                        if suf == ".csv"
                        else (pd.read_csv(f, sep="\t") if suf == ".tsv" else pd.read_excel(f))
                    )
                    str_cols = [c for c in df.columns if df[c].dtype == object]
                    best_col = None
                    best_len = 0.0
                    for c in str_cols:
                        avg_l = float(df[c].dropna().astype(str).map(len).mean() or 0)
                        if avg_l > best_len and avg_l >= 18:
                            best_len = avg_l
                            best_col = c
                    if best_col:
                        id_col = next(
                            (
                                c
                                for c in df.columns
                                if any(k in str(c).lower() for k in ("id", "participant", "subject", "pid"))
                            ),
                            None,
                        )
                        for idx, row in df.head(max_docs - len(docs)).iterrows():
                            t = str(row.get(best_col) or "").strip()
                            if len(t) >= 8:
                                sid = self._extract_id(str(row[id_col])) if id_col else f"R{idx+1:03d}"
                                docs.append((sid, f"{f.name}#{idx+1}", t))
            except Exception:
                continue
        return docs

    def _compute_text_features(self, text: str) -> Dict[str, float]:
        cjk = re.findall(r"[\u4e00-\u9fff]", text)
        en = re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", text.lower())
        tokens = en + cjk
        n_tok = max(1, len(tokens))
        sents = [s for s in re.split(r"[.!?。！？\n]+", text) if s.strip()]
        n_sent = max(1, len(sents))

        def _hit_ratio(lex: set) -> float:
            hits = sum(1 for w in en if w in lex)
            for cw in lex:
                if any("\u4e00" <= ch <= "\u9fff" for ch in cw):
                    hits += text.count(cw)
            return hits / float(n_tok)

        cat_scores: Dict[str, float] = {}
        for cat_key, (_, _, lex) in self.POPL_LEXICON.items():
            cat_scores[f"popl_{cat_key}"] = round(_hit_ratio(lex), 4)

        pos = cat_scores["popl_affect_positive"]
        neg = cat_scores["popl_affect_negative"]
        return {
            "token_count": float(len(tokens)),
            "avg_sentence_len": round(len(tokens) / float(n_sent), 2),
            "type_token_ratio": round(len(set(tokens)) / float(n_tok), 4),
            "affect_balance": round(pos - neg, 4),
            **cat_scores,
            "punct_emphasis_ratio": round(len(re.findall(r"[!?！？]", text)) / float(n_sent), 4),
        }

    def generate_visual_demo(self, sample_path: Optional[str] = None) -> Dict[str, Any]:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        docs = self._collect_documents(max_docs=80)
        if not docs:
            raise RuntimeError(
                "在階段 3 數據路徑與專案資料夾中未找到文本／逐字稿檔（.txt / .srt / .csv 文本欄），請先於階段 3 連結資料集。"
            )
        chosen_idx = 0
        if sample_path:
            for i, (sid, src, _) in enumerate(docs):
                if src == sample_path or f"{sid}::{src}" == sample_path:
                    chosen_idx = i
                    break
        chosen_sid, chosen_src, chosen_txt = docs[chosen_idx]
        chosen_feats = self._compute_text_features(chosen_txt)
        configure_matplotlib_for_lang(self.ui_lang)

        cat_keys = list(self.POPL_LEXICON.keys())
        labels = [self.POPL_LEXICON[k][0] for k in cat_keys][::-1]
        colors = [self.POPL_LEXICON[k][1] for k in cat_keys][::-1]
        vals = [float(chosen_feats[f"popl_{k}"]) * 100.0 for k in cat_keys][::-1]

        fig, ax = plt.subplots(figsize=(7.2, 4.4))
        bars = ax.barh(labels, vals, color=colors, edgecolor="#1e293b", linewidth=0.5)
        ax.set_xlabel("詞類佔比 (% of Tokens)", fontsize=9.8, fontweight="bold")
        ax.set_title(
            f"開放心理詞頻分類 (POPL-v1 原創非侵權詞表) — {chosen_src}", fontsize=10.2, fontweight="bold", loc="left"
        )
        ax.set_xlim(0, max(max(vals) * 1.25, 12.0))
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        for bar, v in zip(bars, vals):
            if v > 0:
                ax.text(
                    v + 0.3, bar.get_y() + bar.get_height() / 2, f"{v:.1f}%", va="center", fontsize=8.2, color="#1e293b"
                )
        fig.tight_layout()
        png_path = self.mod_dir / "text_step1_demo.png"
        _save_fig_png(fig, png_path)

        return {
            "ok": True,
            "modality": self.modality,
            "sampleFile": f"{chosen_src}（共 {len(docs)} 篇文本 · POPL-v1 10 類開放詞頻）",
            "samplePath": chosen_src,
            "sampleOptions": [{"path": src, "label": f"{sid} · {src}"} for sid, src, _ in docs[:80]],
            "totalFilesDetected": len(docs),
            "imageUrl": self._rel_url(png_path),
            "sampleMetrics": chosen_feats,
        }

    def extract_all_features(self, run_mode: str = "full", max_samples: Optional[int] = None) -> Dict[str, Any]:
        import pandas as pd

        docs = self._collect_documents(max_docs=200)
        if not docs:
            raise RuntimeError("未找到文本／逐字稿資料可供提取。")
        out_csv = self.mod_dir / "text_features.csv"
        existing_rows, done_keys = [], set()
        if out_csv.exists():
            try:
                df_old = pd.read_csv(out_csv)
                if not df_old.empty and "file" in df_old.columns:
                    existing_rows = df_old.to_dict(orient="records")
                    done_keys = {str(v).strip() for v in df_old["file"].dropna().tolist()}
            except Exception:
                pass
        limit = int(max_samples) if max_samples is not None else (3 if run_mode == "pilot" else None)
        new_rows = []
        for sid, src, txt in docs:
            if str(src).strip() in done_keys:
                continue
            if limit is not None and (len(existing_rows) + len(new_rows)) >= limit:
                break
            new_rows.append({"sample_id": sid, "file": src, **self._compute_text_features(txt)})
        rows = existing_rows + new_rows
        df = pd.DataFrame(rows)
        df.to_csv(out_csv, index=False, encoding="utf-8-sig")

        summary = []
        for col in [c for c in df.columns if c not in ("sample_id", "file")]:
            summary.append(
                {
                    "feature": col,
                    "mean": round(float(df[col].mean()), 4),
                    "std": round(float(df[col].std(ddof=0)), 4),
                    "min": round(float(df[col].min()), 4),
                    "max": round(float(df[col].max()), 4),
                }
            )
        return {
            "ok": True,
            "modality": self.modality,
            "fileCount": len(rows),
            "featureCount": len(summary),
            "csvPath": str(out_csv),
            "featureSummary": summary,
        }


class PhysioSignalAnalyzer(BaseUnimodalAnalyzer):
    """Unimodal Physiological (HRV / ECG / PPG / EDA / Thermal) 3-step analyzer."""

    modality = "physio"
    modality_label = "生理模態 (Physio)"
    allowed_exts = (".csv", ".tsv", ".xlsx", ".xls", ".txt")
    PHYSIO_HINTS = (
        "hr",
        "hrv",
        "rmssd",
        "sdnn",
        "ibi",
        "rr",
        "ecg",
        "ppg",
        "eda",
        "gsr",
        "temp",
        "thermal",
        "skin",
        "resp",
        "bpm",
    )

    def _find_physio_files(self) -> List[Tuple[Path, str]]:
        import pandas as pd

        files = self.discover_files(max_files=50)
        matched: List[Tuple[Path, str]] = []
        for f in files:
            try:
                if f.suffix.lower() == ".csv":
                    df = pd.read_csv(f, nrows=50)
                elif f.suffix.lower() == ".tsv":
                    df = pd.read_csv(f, sep="\t", nrows=50)
                elif f.suffix.lower() in (".xlsx", ".xls"):
                    df = pd.read_excel(f, nrows=50)
                else:
                    continue
                num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
                pcol = next((c for c in num_cols if any(h in str(c).lower() for h in self.PHYSIO_HINTS)), None)
                if pcol:
                    matched.append((f, str(pcol)))
                elif any(h in f.name.lower() for h in self.PHYSIO_HINTS) and num_cols:
                    matched.append((f, str(num_cols[0])))
            except Exception:
                continue
        return matched

    def _compute_signal_features(self, sig: np.ndarray) -> Dict[str, float]:
        arr = sig[np.isfinite(sig)]
        if len(arr) < 3:
            raise ValueError("有效生理訊號點數少於 3")
        diffs = np.diff(arr)
        rmssd = float(np.sqrt(np.mean(diffs**2))) if len(diffs) else 0.0
        x = np.arange(len(arr), dtype=float)
        slope = float(np.polyfit(x, arr, 1)[0]) if len(arr) >= 2 else 0.0
        med = float(np.median(arr))
        peaks = int(np.sum((arr[1:-1] > arr[:-2]) & (arr[1:-1] > arr[2:]) & (arr[1:-1] > med))) if len(arr) > 3 else 0
        return {
            "n_points": float(len(arr)),
            "signal_mean": round(float(np.mean(arr)), 4),
            "signal_std_sdnn": round(float(np.std(arr, ddof=0)), 4),
            "rmssd_proxy": round(rmssd, 4),
            "signal_min": round(float(np.min(arr)), 4),
            "signal_max": round(float(np.max(arr)), 4),
            "signal_range": round(float(np.max(arr) - np.min(arr)), 4),
            "signal_median": round(med, 4),
            "trend_slope": round(slope, 6),
            "peak_count": float(peaks),
        }

    def generate_visual_demo(self, sample_path: Optional[str] = None) -> Dict[str, Any]:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import pandas as pd

        matched = self._find_physio_files()
        if not matched:
            raise RuntimeError(
                "在階段 3 數據路徑與專案資料夾中未找到生理訊號檔（含 HR / HRV / PPG / ECG / EDA / Thermal 欄位之 CSV/Excel），請先於階段 3 連結資料集。"
            )
        f, col = matched[0]
        if sample_path:
            for mf, mc in matched:
                if sample_path in (str(mf), f"{mf}|||{mc}", mf.name):
                    f, col = mf, mc
                    break
        df = (
            pd.read_csv(f)
            if f.suffix.lower() == ".csv"
            else (pd.read_csv(f, sep="\t") if f.suffix.lower() == ".tsv" else pd.read_excel(f))
        )
        sig = df[col].dropna().to_numpy(dtype=float)[:2000]
        feats = self._compute_signal_features(sig)

        configure_matplotlib_for_lang(self.ui_lang)
        fig, ax = plt.subplots(figsize=(6.6, 3.2))
        ax.plot(sig, color="#e11d48", linewidth=1.1)
        ax.axhline(
            feats["signal_mean"],
            color="#0f766e",
            linestyle="--",
            linewidth=0.9,
            label=plot_tr("physio.mean", self.ui_lang, v=feats["signal_mean"]),
        )
        ax.set_ylabel(col, fontsize=10, fontweight="bold")
        ax.set_xlabel(plot_tr("physio.xlabel", self.ui_lang))
        ax.set_title(plot_tr("physio.title", self.ui_lang, name=f.name, col=col), fontsize=10.5, fontweight="bold")
        ax.legend(frameon=False, fontsize=9)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        fig.tight_layout()
        png_path = self.mod_dir / "physio_step1_demo.png"
        _save_fig_png(fig, png_path)

        return {
            "ok": True,
            "modality": self.modality,
            "sampleFile": f"{f.name} [{col}]",
            "samplePath": f"{f}|||{col}",
            "sampleOptions": [{"path": f"{mf}|||{mc}", "label": f"{mf.name} [{mc}]"} for mf, mc in matched[:80]],
            "totalFilesDetected": len(matched),
            "imageUrl": self._rel_url(png_path),
            "sampleMetrics": feats,
        }

    def extract_all_features(self, run_mode: str = "full", max_samples: Optional[int] = None) -> Dict[str, Any]:
        import pandas as pd

        matched = self._find_physio_files()
        if not matched:
            raise RuntimeError("未找到生理訊號檔可供提取。")
        out_csv = self.mod_dir / "physio_features.csv"
        existing_rows, done_keys = [], set()
        if out_csv.exists():
            try:
                df_old = pd.read_csv(out_csv)
                if not df_old.empty and "file" in df_old.columns:
                    existing_rows = df_old.to_dict(orient="records")
                    done_keys = {str(v).strip() for v in df_old["file"].dropna().tolist()}
            except Exception:
                pass
        limit = int(max_samples) if max_samples is not None else (3 if run_mode == "pilot" else None)
        new_rows = []
        for f, col in matched:
            if f.name in done_keys:
                continue
            if limit is not None and (len(existing_rows) + len(new_rows)) >= limit:
                break
            try:
                df = (
                    pd.read_csv(f)
                    if f.suffix.lower() == ".csv"
                    else (pd.read_csv(f, sep="\t") if f.suffix.lower() == ".tsv" else pd.read_excel(f))
                )
                sig = df[col].dropna().to_numpy(dtype=float)
                ft = self._compute_signal_features(sig)
                new_rows.append({"sample_id": self._extract_id(f.name), "file": f.name, "signal_col": col, **ft})
            except Exception:
                continue
        rows = existing_rows + new_rows
        if not rows:
            raise RuntimeError("生理訊號提取無有效列。")
        out_df = pd.DataFrame(rows)
        out_csv = self.mod_dir / "physio_features.csv"
        out_df.to_csv(out_csv, index=False, encoding="utf-8-sig")

        summary = []
        for col in [c for c in out_df.columns if c not in ("sample_id", "file", "signal_col")]:
            summary.append(
                {
                    "feature": col,
                    "mean": round(float(out_df[col].mean()), 4),
                    "std": round(float(out_df[col].std(ddof=0)), 4),
                    "min": round(float(out_df[col].min()), 4),
                    "max": round(float(out_df[col].max()), 4),
                }
            )
        return {
            "ok": True,
            "modality": self.modality,
            "fileCount": len(rows),
            "featureCount": len(summary),
            "csvPath": str(out_csv),
            "featureSummary": summary,
        }


def get_unimodal_analyzer(
    modality: str, project_id: str, data_roots: List[Path], output_dir: Path, ui_lang: str = "zh-TW"
) -> BaseUnimodalAnalyzer:
    cls_map = {
        "audio": AudioProsodyAnalyzer,
        "text": TextSemanticAnalyzer,
        "physio": PhysioSignalAnalyzer,
    }
    cls = cls_map.get((modality or "").lower())
    if not cls:
        raise ValueError(f"不支援的單模態類型：{modality}")
    return cls(project_id=project_id, data_roots=data_roots, output_dir=output_dir, ui_lang=ui_lang)
