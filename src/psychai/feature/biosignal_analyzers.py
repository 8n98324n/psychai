# Copyright (c) 2026 Ivan Liu.
# Licensed under the GNU Affero General Public License v3.0 (AGPL-3.0).
"""Reusable OOP Unimodal Analyzers for Eye Tracking, Thermal Imaging, Body Pose,
Gait, Cardiac Waveform (ECG/PPG/HRV), and Electrodermal Activity (EDA/GSR) in psychai.

All classes inherit from BaseModalityAnalyzer (IFeatureExtractor) and follow the exact
3-step progressive contract:
  1. generate_visual_demo(): real-data visualization PNG
  2. extract_all_features(): participant/file-level feature extraction -> CSV + summary table
  3. analyze_univariate(): reusable OLS regression / One-way ANOVA + BH-FDR + 300-DPI plot
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from psychai.feature.modality_analyzer import BaseModalityAnalyzer


class TabularSignalModalityAnalyzer(BaseModalityAnalyzer):
    """Reusable base class for biosignal/behavioral modalities stored in CSV/TSV/JSON (or video fallback)."""

    MODALITY_KEY: str = "generic"
    MODALITY_LABEL: str = "單模態訊號"
    FILE_KEYWORDS: Tuple[str, ...] = ()
    COL_KEYWORDS: Tuple[str, ...] = ()
    FEATURE_SPECS: List[Tuple[str, str, str]] = []
    UNIT_LABEL: str = "Signal"

    def _discover_matching_tables(self) -> List[Path]:
        """Discover CSV/TSV/JSON files matching modality keywords (filename OR column names)."""
        matched: List[Path] = []
        fallback: List[Path] = []
        seen = set()
        for root in self.data_roots:
            files = [root] if root.is_file() else sorted(root.rglob("*"))
            for p in files:
                if not p.is_file() or self._is_excluded(p):
                    continue
                ext = p.suffix.lower()
                if ext not in (".csv", ".tsv", ".json"):
                    continue
                rp = str(p.resolve())
                if rp in seen:
                    continue
                seen.add(rp)
                nl = p.name.lower()
                if any(k in nl for k in self.FILE_KEYWORDS):
                    matched.append(p)
                else:
                    fallback.append(p)
        if matched:
            return matched
        # Inspect column headers of fallback CSV/JSON files for matching signal columns
        for p in fallback[:60]:
            try:
                df = self._load_table(p, nrows=20)
                if df is None or df.empty:
                    continue
                cols_low = " ".join(str(c).lower() for c in df.columns)
                if any(k in cols_low for k in self.COL_KEYWORDS):
                    matched.append(p)
            except Exception:
                continue
        return matched

    @staticmethod
    def _load_table(path: Path, nrows: Optional[int] = None) -> Optional[pd.DataFrame]:
        ext = path.suffix.lower()
        if ext == ".csv":
            return pd.read_csv(path, nrows=nrows)
        if ext == ".tsv":
            return pd.read_csv(path, sep="\t", nrows=nrows)
        if ext == ".json":
            raw = json.loads(path.read_text(encoding="utf-8", errors="replace"))
            if isinstance(raw, list) and raw and isinstance(raw[0], dict):
                return pd.DataFrame(raw[:nrows] if nrows else raw)
            if isinstance(raw, dict):
                # Support {pid: {metric: val}} dicts (e.g. study2_physio_table.json)
                vals = list(raw.values())
                if vals and isinstance(vals[0], dict):
                    rows = []
                    for k, v in raw.items():
                        if isinstance(v, dict):
                            rec = {"pid": k}
                            rec.update(v)
                            rows.append(rec)
                    return pd.DataFrame(rows[:nrows] if nrows else rows)
        return None

    def _select_signal_columns(self, df: pd.DataFrame) -> List[str]:
        id_cols = {"pid", "participant_id", "subject_id", "sub_id", "id", "participant", "time", "timestamp", "frame"}
        num_cols = [
            c for c in df.columns if str(c).strip().lower() not in id_cols and pd.api.types.is_numeric_dtype(df[c])
        ]
        kw_cols = [c for c in num_cols if any(k in str(c).lower() for k in self.COL_KEYWORDS)]
        return (kw_cols or num_cols)[:10]

    def get_features(self, file_path: Optional[str] = None) -> pd.DataFrame:
        self.extract_all_features()
        return pd.read_csv(self.data_dir / f"{self.MODALITY_KEY}_features.csv")

    @staticmethod
    def _render_moving_timeseries_panel(
        height: int,
        panel_w: int,
        title: str,
        times_sec: List[float],
        series_specs: List[Tuple[str, str, List[float], Tuple[int, int, int], Tuple[int, int, int]]],
        cur_idx: int,
        y_bounds: Optional[Tuple[float, float]] = None,
        x_label: str = "Time (sec)",
    ) -> np.ndarray:
        """Reusable ultra-fast OpenCV animated time-series panel (RGB) with moving playhead."""
        import cv2

        canvas = np.full((height, panel_w, 3), 255, dtype=np.uint8)
        cv2.rectangle(canvas, (0, 0), (panel_w, 34), (241, 245, 249), -1)
        cv2.line(canvas, (0, 34), (panel_w, 34), (203, 213, 225), 1)
        t_cur = times_sec[cur_idx] if cur_idx < len(times_sec) else 0.0
        t_max = max(times_sec[-1] if times_sec else 1.0, 0.1)
        cv2.putText(
            canvas,
            f"{title}  (t = {t_cur:.2f}s / {t_max:.2f}s)",
            (10, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (15, 23, 42),
            1,
            cv2.LINE_AA,
        )

        left, right = 50, panel_w - 16
        top, bottom = 58, max(height - 34, 120)
        pw, ph = max(right - left, 40), max(bottom - top, 40)

        if y_bounds is not None:
            y_lo, y_hi = y_bounds
        else:
            all_vals = [v for _, _, arr, _, _ in series_specs for v in arr if np.isfinite(v)]
            if all_vals:
                vmin, vmax = float(np.min(all_vals)), float(np.max(all_vals))
                pad = max((vmax - vmin) * 0.12, 0.05)
                y_lo, y_hi = vmin - pad, vmax + pad
            else:
                y_lo, y_hi = -1.0, 1.0
        y_span = max(y_hi - y_lo, 1e-4)

        for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
            yy = int(bottom - frac * ph)
            v_lbl = y_lo + frac * y_span
            cv2.line(canvas, (left, yy), (right, yy), (226, 232, 240), 1)
            fmt = f"{v_lbl:.1f}" if abs(v_lbl) >= 10 else f"{v_lbl:.2f}"
            cv2.putText(canvas, fmt, (3, yy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (100, 116, 139), 1, cv2.LINE_AA)

        cv2.line(canvas, (left, top), (left, bottom), (100, 116, 139), 1)
        cv2.line(canvas, (left, bottom), (right, bottom), (100, 116, 139), 1)

        n_pts = max(len(times_sec), 1)
        for frac in (0.0, 0.5, 1.0):
            xx = int(left + frac * pw)
            cv2.line(canvas, (xx, bottom), (xx, bottom + 4), (100, 116, 139), 1)
            cv2.putText(
                canvas,
                f"{frac * t_max:.1f}s",
                (max(left, xx - 16), bottom + 17),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                (71, 85, 105),
                1,
                cv2.LINE_AA,
            )
        cv2.putText(
            canvas,
            x_label,
            (left + pw // 2 - 28, height - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.36,
            (51, 65, 85),
            1,
            cv2.LINE_AA,
        )

        def _xy(i: int, v: float) -> Tuple[int, int]:
            xf = i / max(n_pts - 1, 1)
            yf = float(np.clip((v - y_lo) / y_span, 0.0, 1.0))
            return int(left + xf * pw), int(bottom - yf * ph)

        # Faint full trace
        for _, _, vals, _, faint_rgb in series_specs:
            pts_all = [_xy(i, vals[i]) for i in range(len(vals)) if np.isfinite(vals[i])]
            if len(pts_all) >= 2:
                cv2.polylines(canvas, [np.array(pts_all, dtype=np.int32)], False, faint_rgb, 1, cv2.LINE_AA)

        # Moving crimson playhead
        cx = int(left + (cur_idx / max(n_pts - 1, 1)) * pw)
        cv2.line(canvas, (cx, top - 2), (cx, bottom), (225, 29, 72), 2, cv2.LINE_AA)

        # Bold trace up to cur_idx + live markers + legend
        n_ser = max(len(series_specs), 1)
        step_x = max(90, (panel_w - 20) // n_ser)
        leg_x = 10
        for _, short_lbl, vals, rgb_col, _ in series_specs:
            pts_so_far = [_xy(i, vals[i]) for i in range(min(cur_idx + 1, len(vals))) if np.isfinite(vals[i])]
            if len(pts_so_far) >= 2:
                cv2.polylines(canvas, [np.array(pts_so_far, dtype=np.int32)], False, rgb_col, 2, cv2.LINE_AA)
            cur_v = vals[cur_idx] if (cur_idx < len(vals) and np.isfinite(vals[cur_idx])) else float("nan")
            if np.isfinite(cur_v):
                px, py = _xy(cur_idx, cur_v)
                cv2.circle(canvas, (px, py), 4, rgb_col, -1, cv2.LINE_AA)
                cv2.circle(canvas, (px, py), 5, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.rectangle(canvas, (leg_x, 40), (leg_x + 8, 48), rgb_col, -1)
            vtxt = (f"{cur_v:.1f}" if abs(cur_v) >= 10 else f"{cur_v:.2f}") if np.isfinite(cur_v) else "--"
            cv2.putText(
                canvas,
                f"{short_lbl}:{vtxt}",
                (leg_x + 11, 48),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.34,
                (30, 41, 59),
                1,
                cv2.LINE_AA,
            )
            leg_x += step_x
        return canvas

    def generate_visual_demo(self, sample_path: Optional[str] = None) -> Dict[str, Any]:
        files = self._discover_matching_tables()
        if not files:
            raise RuntimeError(
                f"在階段 3 資料中找不到符合「{self.MODALITY_LABEL}」的資料檔"
                f"（建議檔名或欄位含：{', '.join(self.FILE_KEYWORDS[:5])}）。請先在階段 3 補齊對應感測器資料。"
            )
        target = Path(sample_path) if (sample_path and Path(sample_path).exists()) else files[0]
        df = self._load_table(target)
        if df is None or df.empty:
            raise RuntimeError(f"無法解析資料檔：{target.name}")
        sig_cols = self._select_signal_columns(df)
        if not sig_cols:
            raise RuntimeError(f"檔案 {target.name} 中找不到數值型訊號欄位。")

        import imageio.v2 as imageio

        # Window up to 600 samples (~5-6 sec for 100-125 Hz biosignals) and downsample to 160 plot points
        n_win = min(len(df), 600)
        sub_df = df.iloc[:n_win].reset_index(drop=True)
        time_col = next(
            (c for c in sub_df.columns if str(c).strip().lower() in ("time_sec", "time", "timestamp", "t")), None
        )
        if time_col:
            t_raw = pd.to_numeric(sub_df[time_col], errors="coerce").to_numpy(dtype=float)
            t_raw = t_raw - (t_raw[0] if len(t_raw) and np.isfinite(t_raw[0]) else 0.0)
        else:
            t_raw = np.arange(n_win, dtype=float) / 100.0

        n_pts = min(n_win, 160)
        idx_map = np.linspace(0, max(n_win - 1, 0), n_pts).astype(int)
        times_sec = [float(t_raw[i]) for i in idx_map]

        pal = [
            ((230, 75, 53), (248, 210, 204)),
            ((0, 160, 135), (195, 236, 229)),
            ((60, 84, 136), (206, 214, 232)),
        ]
        sample_metrics: Dict[str, float] = {}
        series_specs = []
        multi_ch = len(sig_cols[:3]) > 1
        for i, col in enumerate(sig_cols[:3]):
            y_full = pd.to_numeric(sub_df[col], errors="coerce")
            y_valid = y_full.dropna()
            if len(y_valid) < 2:
                continue
            mu, sd = float(y_valid.mean()), max(float(y_valid.std()), 1e-6)
            sample_metrics[f"{col}_mean"] = round(mu, 4)
            sample_metrics[f"{col}_sd"] = round(float(y_valid.std()), 4)
            # Keep raw units if single channel (e.g. EDA microsiemens); Z-normalize if multi-channel (PPG+ECG)
            y_plot = ((y_full - mu) / sd) if multi_ch else y_full
            vals = [float(y_plot.iloc[k]) for k in idx_map]
            short_lbl = str(col).replace("_microsiemens", "").replace("_pleth", "").replace("_lead_", "_")[:10]
            series_specs.append((str(col), short_lbl, vals, pal[i % len(pal)][0], pal[i % len(pal)][1]))

        n_anim = 24
        frame_indices = np.linspace(0, max(n_pts - 1, 0), n_anim).astype(int)
        gif_frames = [
            self._render_moving_timeseries_panel(
                height=320,
                panel_w=720,
                title=f"{self.MODALITY_KEY.upper()} Live Waveform - {target.name}",
                times_sec=times_sec,
                series_specs=series_specs,
                cur_idx=int(fi),
                x_label="Time (sec)" if time_col else "Time Proxy (sec)",
            )
            for fi in frame_indices
        ]
        gif_path = self.fig_dir / f"{self.MODALITY_KEY}_demo_anim.gif"
        imageio.mimsave(str(gif_path), gif_frames, duration=0.14, loop=0)

        from urllib.parse import quote

        return {
            "ok": True,
            "sampleFile": target.name,
            "sampleName": target.name,
            "samplePath": str(target),
            "sampleOptions": [{"path": str(f), "label": f.name} for f in files[:80]],
            "sampleKind": self.MODALITY_LABEL,
            "totalFilesDetected": len(files),
            "nTotalFiles": len(files),
            "imageUrl": f"/api/fs/image?path={quote(str(gif_path.resolve()), safe='')}",
            "gifRelPath": f"psychai_outputs/figures/{gif_path.name}",
            "sampleMetrics": sample_metrics,
            "sampleAvgMetrics": sample_metrics,
            "librarySource": f"psychai.feature.biosignal_analyzers.{self.__class__.__name__} (Animated Waveform)",
        }

    def extract_all_features(
        self, max_frames_per_video: int = 10, run_mode: str = "full", max_samples: Optional[int] = None
    ) -> Dict[str, Any]:
        files = self._discover_matching_tables()
        if not files:
            raise RuntimeError(f"找不到符合「{self.MODALITY_LABEL}」的資料檔。")
        csv_path = self.data_dir / f"{self.MODALITY_KEY}_features.csv"
        existing_rows, done_keys = self.load_cached_feature_rows(csv_path, key_col="filename")
        limit = int(max_samples) if max_samples is not None else (3 if run_mode == "pilot" else None)
        files_to_run = [f for f in files if f.name not in done_keys]
        if limit is not None:
            need = max(0, limit - len(existing_rows))
            files_to_run = files_to_run[:need]

        id_col_names = {"pid", "participant_id", "subject_id", "sub_id", "id", "participant"}
        rows: List[Dict[str, Any]] = []
        dynamic_specs: List[Tuple[str, str, str]] = []
        seen_spec = set()

        for fp in files_to_run:
            df = self._load_table(fp)
            if df is None or df.empty:
                continue
            sig_cols = self._select_signal_columns(df)
            if not sig_cols:
                continue
            id_col = next((c for c in df.columns if str(c).strip().lower() in id_col_names), None)
            if id_col and df[id_col].nunique() > 1:
                for pid_val, grp in df.groupby(id_col):
                    rec: Dict[str, Any] = {"pid": self.normalize_pid(pid_val), "filename": fp.name}
                    for col in sig_cols:
                        ser = pd.to_numeric(grp[col], errors="coerce").dropna()
                        if len(ser):
                            c_mean = f"{col}_mean"
                            rec[c_mean] = round(float(ser.mean()), 5)
                            if c_mean not in seen_spec:
                                seen_spec.add(c_mean)
                                dynamic_specs.append((c_mean, f"{col} 均值", "靜態"))
                            if len(ser) > 1:
                                c_sd = f"{col}_sd"
                                rec[c_sd] = round(float(ser.std(ddof=0)), 5)
                                if c_sd not in seen_spec:
                                    seen_spec.add(c_sd)
                                    dynamic_specs.append((c_sd, f"{col} 動態波動 (SD)", "動態"))
                    rows.append(rec)
            else:
                rec = {"pid": self.normalize_pid(fp.name), "filename": fp.name}
                for col in sig_cols:
                    ser = pd.to_numeric(df[col], errors="coerce").dropna()
                    if len(ser):
                        c_mean, c_sd, c_max = f"{col}_mean", f"{col}_sd", f"{col}_max"
                        rec[c_mean] = round(float(ser.mean()), 5)
                        rec[c_sd] = round(float(ser.std(ddof=0)), 5) if len(ser) > 1 else 0.0
                        rec[c_max] = round(float(ser.max()), 5)
                        for cname, clbl, ckind in (
                            (c_mean, f"{col} 均值", "靜態"),
                            (c_sd, f"{col} 動態波動 (SD)", "動態"),
                            (c_max, f"{col} 峰值", "動態"),
                        ):
                            if cname not in seen_spec:
                                seen_spec.add(cname)
                                dynamic_specs.append((cname, clbl, ckind))
                rows.append(rec)

        rows = existing_rows + rows
        if not rows:
            raise RuntimeError(f"未能從 {self.MODALITY_LABEL} 檔案中提取有效特徵。")

        df_all = pd.DataFrame(rows)
        df_all.to_csv(csv_path, index=False, encoding="utf-8-sig")

        feature_summary = []
        for col, zh_label, kind in dynamic_specs[:24]:
            ser = (
                pd.to_numeric(df_all[col], errors="coerce").dropna()
                if col in df_all.columns
                else pd.Series(dtype=float)
            )
            feature_summary.append(
                {
                    "feature": col,
                    "label": zh_label,
                    "kind": kind,
                    "n": int(len(ser)),
                    "mean": round(float(ser.mean()), 4) if len(ser) else None,
                    "sd": round(float(ser.std(ddof=1)), 4) if len(ser) > 1 else None,
                    "min": round(float(ser.min()), 4) if len(ser) else None,
                    "max": round(float(ser.max()), 4) if len(ser) else None,
                }
            )

        return {
            "ok": True,
            "csvRelPath": f"psychai_outputs/data/{csv_path.name}",
            "nFilesTotal": len(files),
            "nUniqueParticipants": int(df_all["pid"].nunique()),
            "nFeatures": len(feature_summary),
            "featureSummary": feature_summary,
            "librarySource": f"psychai.feature.biosignal_analyzers.{self.__class__.__name__}",
        }

    def analyze_univariate(
        self,
        dv_file: Optional[str] = None,
        dv_column: Optional[str] = None,
    ) -> Dict[str, Any]:
        csv_path = self.data_dir / f"{self.MODALITY_KEY}_features.csv"
        if not csv_path.exists():
            raise RuntimeError(f"尚未提取 {self.MODALITY_LABEL} 特徵，請先執行步驟 2。")
        df_feat = pd.read_csv(csv_path)
        specs = [
            (c, c, "動態" if c.endswith(("_sd", "_std", "_max", "_peak")) else "靜態")
            for c in df_feat.columns
            if c not in ("pid", "filename") and pd.api.types.is_numeric_dtype(df_feat[c])
        ][:24]
        return self.run_univariate_analysis(
            df_feat=df_feat,
            feature_specs=specs,
            prefix=self.MODALITY_KEY,
            dv_file=dv_file,
            dv_column=dv_column,
        )


class EyeTrackingAnalyzer(TabularSignalModalityAnalyzer):
    """Eye Tracking Analyzer: supports dedicated eye-tracker CSV/TSV OR direct video Iris/Gaze tracking
    via MediaPipe FaceLandmarker 478 landmarks (mirroring 5_eye_movement.ipynb)."""

    MODALITY_KEY = "eye_tracking"
    MODALITY_LABEL = "眼動追蹤 (Eye Tracking · MediaPipe Iris)"
    FILE_KEYWORDS = ("eye", "gaze", "tobii", "pupil", "fixation", "saccade", "eyetrack")
    COL_KEYWORDS = ("gaze", "pupil", "fixation", "saccade", "blink", "aoi", "dwell")
    UNIT_LABEL = "Gaze / Pupil"

    VIDEO_FEATURE_SPECS: List[Tuple[str, str, str]] = [
        ("mean_left_iris_relative_x", "左眼虹膜相對水平位置均值 (5_eye_movement)", "靜態"),
        ("mean_left_iris_relative_y", "左眼虹膜相對垂直位置均值", "靜態"),
        ("mean_right_iris_relative_x", "右眼虹膜相對水平位置均值", "靜態"),
        ("mean_right_iris_relative_y", "右眼虹膜相對垂直位置均值", "靜態"),
        ("max_left_iris_relative_x", "左眼虹膜相對水平峰值 (max)", "動態"),
        ("max_right_iris_relative_x", "右眼虹膜相對水平峰值 (max)", "動態"),
        ("max_left_iris_relative_y", "左眼虹膜相對垂直峰值 (max)", "動態"),
        ("max_right_iris_relative_y", "右眼虹膜相對垂直峰值 (max)", "動態"),
        ("variance_left_iris_relative_x", "左眼虹膜水平移動變異數 (variance)", "動態"),
        ("variance_right_iris_relative_x", "右眼虹膜水平移動變異數 (variance)", "動態"),
        ("variance_left_iris_relative_y", "左眼虹膜垂直移動變異數 (variance)", "動態"),
        ("variance_right_iris_relative_y", "右眼虹膜垂直移動變異數 (variance)", "動態"),
        ("end_to_begin_left_iris_relative_x", "左眼虹膜水平終始位移 (end_to_begin)", "動態"),
        ("end_to_begin_right_iris_relative_x", "右眼虹膜水平終始位移 (end_to_begin)", "動態"),
    ]

    @staticmethod
    def _eye_metrics_from_478(pts: np.ndarray) -> Dict[str, float]:
        # Exact formula from 5_eye_movement.ipynb Cell 3:
        # Left eye: outer=33, inner=133, top=159, bottom=145, iris_center=468
        # Right eye: inner=362, outer=263, top=386, bottom=374, iris_center=473
        l_w = max(abs(float(pts[133, 0] - pts[33, 0])), 1e-5)
        r_w = max(abs(float(pts[263, 0] - pts[362, 0])), 1e-5)
        mean_l_y = 0.5 * (float(pts[159, 1]) + float(pts[145, 1]))
        mean_r_y = 0.5 * (float(pts[386, 1]) + float(pts[374, 1]))
        l_iris = pts[468, :2] if len(pts) >= 478 else 0.5 * (pts[33, :2] + pts[133, :2])
        r_iris = pts[473, :2] if len(pts) >= 478 else 0.5 * (pts[362, :2] + pts[263, :2])
        return {
            "left_iris_relative_x": float((l_iris[0] - pts[33, 0]) / l_w),
            "left_iris_relative_y": float((mean_l_y - l_iris[1]) / l_w),
            "right_iris_relative_x": float((r_iris[0] - pts[362, 0]) / r_w),
            "right_iris_relative_y": float((mean_r_y - r_iris[1]) / r_w),
        }

    def _discover_eye_media(self) -> Tuple[List[Path], List[Path]]:
        """Discover frontal face videos/images, skipping gait/thermal folders unless explicitly scoped."""
        images, videos = self.discover_media_files()
        non_eye = ("gait", "walk", "thermal", "infrared", "flir")
        explicit_roots = {str(r.resolve()).lower() for r in self.data_roots}

        def _skip(p: Path) -> bool:
            if any(any(k in er for k in non_eye) for er in explicit_roots):
                return False
            return any(k in str(p).lower() for k in non_eye)

        fv = [v for v in videos if not _skip(v)]
        fi = [im for im in images if not _skip(im)]
        return (fi, fv) if (fv or fi) else (images, videos)

    @staticmethod
    def _render_eye_timeseries_panel(
        height: int,
        times_sec: List[float],
        series_map: Dict[str, List[float]],
        cur_idx: int,
        panel_w: int = 440,
    ) -> np.ndarray:
        """Render a crisp, synchronized Gaze/Iris X-Y time-series panel (RGB) for eye-tracking video demo."""
        import cv2

        canvas = np.full((height, panel_w, 3), 255, dtype=np.uint8)
        cv2.rectangle(canvas, (0, 0), (panel_w, 34), (241, 245, 249), -1)
        cv2.line(canvas, (0, 34), (panel_w, 34), (203, 213, 225), 1)
        t_cur = times_sec[cur_idx] if cur_idx < len(times_sec) else 0.0
        t_max = max(times_sec[-1] if times_sec else 1.0, 0.1)
        cv2.putText(
            canvas,
            f"Iris Gaze Trajectory vs. Time  (t = {t_cur:.2f}s / {t_max:.2f}s)",
            (10, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.43,
            (15, 23, 42),
            1,
            cv2.LINE_AA,
        )

        left, right = 48, panel_w - 16
        top, bottom = 58, max(height - 34, 120)
        pw, ph = max(right - left, 40), max(bottom - top, 40)

        # Dynamic y-range covering both X (~0.2..0.8) and Y (~-0.3..0.3)
        all_vals = [v for arr in series_map.values() for v in arr if np.isfinite(v)]
        y_lo = min(-0.25, float(np.min(all_vals)) - 0.05) if all_vals else -0.25
        y_hi = max(0.85, float(np.max(all_vals)) + 0.05) if all_vals else 0.85
        y_span = max(y_hi - y_lo, 0.2)

        for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
            yy = int(bottom - frac * ph)
            v_lbl = y_lo + frac * y_span
            cv2.line(canvas, (left, yy), (right, yy), (226, 232, 240), 1)
            cv2.putText(
                canvas, f"{v_lbl:+.2f}", (3, yy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (100, 116, 139), 1, cv2.LINE_AA
            )

        cv2.line(canvas, (left, top), (left, bottom), (100, 116, 139), 1)
        cv2.line(canvas, (left, bottom), (right, bottom), (100, 116, 139), 1)

        n_pts = max(len(times_sec), 1)
        for frac in (0.0, 0.5, 1.0):
            xx = int(left + frac * pw)
            cv2.line(canvas, (xx, bottom), (xx, bottom + 4), (100, 116, 139), 1)
            cv2.putText(
                canvas,
                f"{frac * t_max:.1f}s",
                (max(left, xx - 16), bottom + 17),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                (71, 85, 105),
                1,
                cv2.LINE_AA,
            )
        cv2.putText(
            canvas,
            "Time (sec)",
            (left + pw // 2 - 28, height - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.36,
            (51, 65, 85),
            1,
            cv2.LINE_AA,
        )

        specs = [
            ("left_iris_relative_x", "L_X", (0, 160, 135), (195, 236, 229)),
            ("right_iris_relative_x", "R_X", (60, 84, 136), (206, 214, 232)),
            ("left_iris_relative_y", "L_Y", (230, 75, 53), (248, 210, 204)),
            ("right_iris_relative_y", "R_Y", (217, 119, 6), (249, 224, 186)),
        ]

        def _xy(i: int, v: float) -> Tuple[int, int]:
            xf = i / max(n_pts - 1, 1)
            yf = float(np.clip((v - y_lo) / y_span, 0.0, 1.0))
            return int(left + xf * pw), int(bottom - yf * ph)

        for key, _, _, faint_rgb in specs:
            vals = series_map.get(key, [])
            pts_all = [_xy(i, vals[i]) for i in range(len(vals)) if np.isfinite(vals[i])]
            if len(pts_all) >= 2:
                cv2.polylines(canvas, [np.array(pts_all, dtype=np.int32)], False, faint_rgb, 1, cv2.LINE_AA)

        cx = int(left + (cur_idx / max(n_pts - 1, 1)) * pw)
        cv2.line(canvas, (cx, top - 2), (cx, bottom), (225, 29, 72), 1, cv2.LINE_AA)

        leg_x = 10
        for key, short_lbl, rgb_col, _ in specs:
            vals = series_map.get(key, [])
            pts_so_far = [_xy(i, vals[i]) for i in range(min(cur_idx + 1, len(vals))) if np.isfinite(vals[i])]
            if len(pts_so_far) >= 2:
                cv2.polylines(canvas, [np.array(pts_so_far, dtype=np.int32)], False, rgb_col, 2, cv2.LINE_AA)
            cur_v = vals[cur_idx] if (cur_idx < len(vals) and np.isfinite(vals[cur_idx])) else float("nan")
            if np.isfinite(cur_v):
                px, py = _xy(cur_idx, cur_v)
                cv2.circle(canvas, (px, py), 4, rgb_col, -1, cv2.LINE_AA)
                cv2.circle(canvas, (px, py), 5, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.rectangle(canvas, (leg_x, 40), (leg_x + 8, 48), rgb_col, -1)
            vtxt = f"{cur_v:+.2f}" if np.isfinite(cur_v) else "--"
            cv2.putText(
                canvas,
                f"{short_lbl}:{vtxt}",
                (leg_x + 11, 48),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                (30, 41, 59),
                1,
                cv2.LINE_AA,
            )
            leg_x += 105
        return canvas

    def generate_visual_demo(self, sample_path: Optional[str] = None) -> Dict[str, Any]:
        if self._discover_matching_tables():
            return super().generate_visual_demo(sample_path=sample_path)
        import cv2
        import imageio.v2 as imageio
        import mediapipe as mp
        from psychai.facial_expression.feature_extractor.mediapipe_extractor import MediaPipeFacialAnalyzer

        images, videos = self._discover_eye_media()
        media = videos + images
        if not media:
            raise RuntimeError("找不到眼動資料表或影片檔，請先在階段 3 連結資料夾。")
        target = Path(sample_path) if (sample_path and Path(sample_path).exists()) else media[0]
        is_vid = target.suffix.lower() in self.VIDEO_EXTS
        fps = 25.0
        if is_vid:
            _cap = cv2.VideoCapture(str(target))
            _f = float(_cap.get(cv2.CAP_PROP_FPS) or 25.0)
            _cap.release()
            if 5.0 <= _f <= 120.0:
                fps = _f
        frames = MediaPipeFacialAnalyzer._sample_video_frames(target, 24) if is_vid else [(0, cv2.imread(str(target)))]
        frames = [(i, fr) for i, fr in frames if fr is not None]
        fa = MediaPipeFacialAnalyzer(project_id=self.project_id, data_roots=self.data_roots, output_dir=self.output_dir)
        detector = fa._create_landmarker()
        raw_ann_frames, metrics_list, times_sec = [], [], []
        series_map: Dict[str, List[float]] = {
            k: []
            for k in ("left_iris_relative_x", "right_iris_relative_x", "left_iris_relative_y", "right_iris_relative_y")
        }
        try:
            for orig_idx, bgr in frames:
                h, w = bgr.shape[:2]
                tw = 420 if is_vid else 480
                resized = cv2.resize(bgr, (tw, max(1, int(h * tw / max(w, 1)))))
                rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
                res = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
                ann = resized.copy()
                t_sec = round(float(orig_idx) / fps, 3) if is_vid else 0.0
                times_sec.append(t_sec)
                txt = f"t={t_sec:.2f}s | Eye/Iris: No face"
                if res.face_landmarks:
                    pts = np.array([[lm.x, lm.y, lm.z] for lm in res.face_landmarks[0]], dtype=np.float32)
                    em = self._eye_metrics_from_478(pts)
                    metrics_list.append(em)
                    for k in series_map:
                        series_map[k].append(float(em.get(k, float("nan"))))
                    ah, aw = ann.shape[:2]
                    for idx_list, col in (
                        (MediaPipeFacialAnalyzer.LEFT_EYE, (80, 230, 140)),
                        (MediaPipeFacialAnalyzer.RIGHT_EYE, (80, 230, 140)),
                    ):
                        poly = np.array(
                            [[int(pts[i, 0] * aw), int(pts[i, 1] * ah)] for i in idx_list if i < len(pts)],
                            dtype=np.int32,
                        )
                        cv2.polylines(ann, [poly], False, col, 2, cv2.LINE_AA)
                    if len(pts) >= 478:
                        for ir_i, dx, dy in (
                            (468, em["left_iris_relative_x"] - 0.5, -em["left_iris_relative_y"]),
                            (473, em["right_iris_relative_x"] - 0.5, -em["right_iris_relative_y"]),
                        ):
                            cx, cy = int(pts[ir_i, 0] * aw), int(pts[ir_i, 1] * ah)
                            cv2.circle(ann, (cx, cy), 4, (0, 220, 255), -1, cv2.LINE_AA)
                            cv2.arrowedLine(
                                ann, (cx, cy), (int(cx + dx * 45), int(cy + dy * 35)), (0, 180, 255), 2, tipLength=0.35
                            )
                    txt = f"t={t_sec:.2f}s | L=({em['left_iris_relative_x']:.2f},{em['left_iris_relative_y']:+.2f}) R=({em['right_iris_relative_x']:.2f},{em['right_iris_relative_y']:+.2f})"
                else:
                    for k in series_map:
                        series_map[k].append(float("nan"))
                cv2.rectangle(ann, (0, ann.shape[0] - 26), (ann.shape[1], ann.shape[0]), (15, 23, 42), -1)
                cv2.putText(
                    ann, txt, (8, ann.shape[0] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (248, 250, 252), 1, cv2.LINE_AA
                )
                raw_ann_frames.append(cv2.cvtColor(ann, cv2.COLOR_BGR2RGB))
        finally:
            detector.close()

        if is_vid and len(raw_ann_frames) >= 2:
            gif_frames = []
            for f_i, eye_rgb in enumerate(raw_ann_frames):
                chart_rgb = self._render_eye_timeseries_panel(
                    height=eye_rgb.shape[0],
                    times_sec=times_sec,
                    series_map=series_map,
                    cur_idx=f_i,
                    panel_w=440,
                )
                sep = np.full((eye_rgb.shape[0], 3, 3), 203, dtype=np.uint8)
                gif_frames.append(np.hstack([eye_rgb, sep, chart_rgb]))
        else:
            gif_frames = raw_ann_frames

        gif_path = self.fig_dir / "eye_tracking_demo.gif"
        imageio.mimsave(str(gif_path), gif_frames, duration=0.18, loop=0)
        avg = (
            {k: round(float(np.mean([m[k] for m in metrics_list])), 4) for k in metrics_list[0]} if metrics_list else {}
        )
        from urllib.parse import quote

        return {
            "ok": True,
            "sampleFile": target.name,
            "sampleName": target.name,
            "samplePath": str(target),
            "sampleOptions": [{"path": str(m), "label": m.name} for m in media[:80]],
            "totalFilesDetected": len(media),
            "imageUrl": f"/api/fs/image?path={quote(str(gif_path.resolve()), safe='')}",
            "gifRelPath": f"psychai_outputs/figures/{gif_path.name}",
            "sampleMetrics": avg,
            "librarySource": "psychai.feature.biosignal_analyzers.EyeTrackingAnalyzer (MediaPipe Iris · Synced)",
        }

    def extract_all_features(
        self, max_frames_per_video: int = 10, run_mode: str = "full", max_samples: Optional[int] = None
    ) -> Dict[str, Any]:
        if self._discover_matching_tables():
            return super().extract_all_features(
                max_frames_per_video=max_frames_per_video, run_mode=run_mode, max_samples=max_samples
            )
        import cv2
        import mediapipe as mp
        from psychai.facial_expression.feature_extractor.mediapipe_extractor import MediaPipeFacialAnalyzer

        csv_path = self.data_dir / "eye_tracking_features.csv"
        existing_rows, done_keys = self.load_cached_feature_rows(csv_path, key_col="filename")
        limit = int(max_samples) if max_samples is not None else (3 if run_mode == "pilot" else None)

        images, videos = self._discover_eye_media()
        rem_videos = [v for v in videos[:120] if v.name not in done_keys]
        if limit is not None:
            rem_videos = rem_videos[: max(0, limit - len(existing_rows))]
        new_rows: List[Dict[str, Any]] = []
        if rem_videos:
            fa = MediaPipeFacialAnalyzer(
                project_id=self.project_id, data_roots=self.data_roots, output_dir=self.output_dir
            )
            detector = fa._create_landmarker()
            try:
                for vid_p in rem_videos:
                    frames = MediaPipeFacialAnalyzer._sample_video_frames(vid_p, n_frames=max_frames_per_video)
                    f_ms = []
                    for _, bgr in frames:
                        h, w = bgr.shape[:2]
                        if w > 360:
                            bgr = cv2.resize(bgr, (360, max(1, int(h * 360 / w))))
                        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                        res = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
                        if res.face_landmarks:
                            pts = np.array([[lm.x, lm.y, lm.z] for lm in res.face_landmarks[0]], dtype=np.float32)
                            f_ms.append(self._eye_metrics_from_478(pts))
                    if f_ms:
                        df_f = pd.DataFrame(f_ms)
                        rec_eye: Dict[str, Any] = {"pid": self.normalize_pid(vid_p.name), "filename": vid_p.name}
                        for c_base in (
                            "left_iris_relative_x",
                            "left_iris_relative_y",
                            "right_iris_relative_x",
                            "right_iris_relative_y",
                        ):
                            rec_eye[f"mean_{c_base}"] = round(float(df_f[c_base].mean()), 5)
                            rec_eye[f"max_{c_base}"] = round(float(df_f[c_base].max()), 5)
                            rec_eye[f"variance_{c_base}"] = round(float(df_f[c_base].var(ddof=0)), 6)
                        for c_base in ("left_iris_relative_x", "right_iris_relative_x"):
                            rec_eye[f"end_to_begin_{c_base}"] = round(
                                float(df_f[c_base].iloc[-1] - df_f[c_base].iloc[0]), 5
                            )
                        new_rows.append(rec_eye)
            finally:
                detector.close()
        rows = existing_rows + new_rows
        if not rows:
            raise RuntimeError("未能從影片中提取有效眼動特徵。")
        df_all = pd.DataFrame(rows)
        df_all.to_csv(csv_path, index=False, encoding="utf-8-sig")
        summary = []
        for col, lbl, kind in self.VIDEO_FEATURE_SPECS:
            ser = pd.to_numeric(df_all[col], errors="coerce").dropna()
            summary.append(
                {
                    "feature": col,
                    "label": lbl,
                    "kind": kind,
                    "n": int(len(ser)),
                    "mean": round(float(ser.mean()), 4),
                    "std": round(float(ser.std(ddof=1)), 4) if len(ser) > 1 else 0.0,
                    "min": round(float(ser.min()), 4),
                    "max": round(float(ser.max()), 4),
                }
            )
        return {
            "ok": True,
            "runMode": run_mode,
            "skippedCachedCount": len(existing_rows),
            "newlyProcessedCount": len(new_rows),
            "fileCount": len(rows),
            "featureCount": len(summary),
            "csvPath": str(csv_path),
            "csvRelPath": f"psychai_outputs/data/{csv_path.name}",
            "featureSummary": summary,
        }


class ThermalImagingAnalyzer(TabularSignalModalityAnalyzer):
    """Thermal Imaging Analyzer: supports thermal ROI CSV/JSON tables OR direct raw thermal
    camera videos/images (.mp4/.avi/.jpg/.png/.tiff), implementing the IS2AI dlib HOG-SVM
    thermal face detector + 54/68 facial landmarks + 7 custom anatomical ROI points
    (left_cheek, left_nose, right_cheek, right_nose, forehead, chin, throat) from
    7_thermal_features.ipynb."""

    MODALITY_KEY = "thermal"
    MODALITY_LABEL = "紅外熱成像 (Thermal Imaging · dlib 54+7 / 68+7)"
    FILE_KEYWORDS = ("thermal", "flir", "infrared", "temp", "ir_")
    COL_KEYWORDS = ("temp", "thermal", "nose", "forehead", "cheek", "celsius", "kelvin")
    UNIT_LABEL = "Thermal Intensity (0-255)"

    IMAGE_FEATURE_SPECS: List[Tuple[str, str, str]] = [
        ("forehead_intensity", "前額衍生點熱強度 (Forehead, 0-255)", "靜態"),
        ("left_eyebrow_intensity", "左眉特徵點熱強度 (Point 22)", "靜態"),
        ("right_eyebrow_intensity", "右眉特徵點熱強度 (Point 23)", "靜態"),
        ("nose_tip_intensity", "鼻尖特徵點熱強度 (Point 31)", "靜態"),
        ("left_cheek_intensity", "左臉頰衍生點熱強度 (Left Cheek)", "靜態"),
        ("right_cheek_intensity", "右臉頰衍生點熱強度 (Right Cheek)", "靜態"),
        ("chin_intensity", "下巴衍生點熱強度 (Chin)", "靜態"),
        ("throat_intensity", "喉部衍生點熱強度 (Throat)", "靜態"),
        ("forehead_nose_gradient", "前額—鼻尖熱強度梯度 (ΔFH-Nose)", "動態"),
        ("cheek_asymmetry", "左右臉頰熱不對稱性 (|L-R|)", "動態"),
        ("nose_tip_sd", "鼻尖熱強度時間波動 (SD)", "動態"),
        ("forehead_end_to_begin", "前額熱強度終始變化量 (end_to_begin)", "動態"),
    ]

    _DLIB_CACHE: Optional[Tuple[Any, Any, int, str]] = None

    @classmethod
    def _load_thermal_dlib_models(cls) -> Tuple[Any, Any, int, str]:
        """Load IS2AI thermal HOG-SVM face detector and landmark predictor (54-pt preferred, 68-pt fallback)."""
        if cls._DLIB_CACHE is not None:
            return cls._DLIB_CACHE
        import dlib

        from psychai.utils.model_cache import ModelCacheManager

        candidate_dirs = ModelCacheManager.get_search_dirs(subdir="thermal")
        det_path = None
        pred_path = None
        n_base_pts = 54
        pred_label = ""
        for d in candidate_dirs:
            if not d.exists():
                continue
            if det_path is None and (d / "dlib_face_detector.svm").exists():
                det_path = d / "dlib_face_detector.svm"
            if pred_path is None:
                if (d / "dlib_landmark_predictor.dat").exists():
                    pred_path = d / "dlib_landmark_predictor.dat"
                    n_base_pts = 54
                    pred_label = "IS2AI dlib 54+7=61pts"
                elif (d / "dlib_landmarks_predictor.dat").exists():
                    pred_path = d / "dlib_landmarks_predictor.dat"
                    n_base_pts = 54
                    pred_label = "IS2AI dlib 54+7=61pts"
                elif (d / "shape_predictor_68_face_landmarks.dat").exists():
                    pred_path = d / "shape_predictor_68_face_landmarks.dat"
                    n_base_pts = 68
                    pred_label = "dlib Thermal-HOG + 68+7=75pts"
        if det_path is None or pred_path is None:
            raise RuntimeError(
                "找不到熱成像 dlib 模型檔（dlib_face_detector.svm 與 dlib_landmark_predictor.dat / shape_predictor_68_face_landmarks.dat）。"
            )
        detector = dlib.simple_object_detector(str(det_path))
        predictor = dlib.shape_predictor(str(pred_path))
        cls._DLIB_CACHE = (detector, predictor, n_base_pts, pred_label)
        return cls._DLIB_CACHE

    def _discover_thermal_media(self) -> List[Path]:
        """Discover raw thermal videos (preferred) or images matching thermal keywords."""
        vid_exts = (".mp4", ".avi", ".mov", ".mkv")
        img_exts = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
        vids: List[Path] = []
        imgs: List[Path] = []
        seen = set()
        for root in self.data_roots:
            files = [root] if root.is_file() else sorted(root.rglob("*"))
            for p in files:
                if not p.is_file() or self._is_excluded(p):
                    continue
                suf = p.suffix.lower()
                if suf not in img_exts and suf not in vid_exts:
                    continue
                full_low = str(p).lower()
                if any(k in full_low for k in self.FILE_KEYWORDS):
                    rp = str(p.resolve())
                    if rp not in seen:
                        seen.add(rp)
                        if suf in vid_exts:
                            vids.append(p)
                        else:
                            imgs.append(p)
        return vids + imgs

    @staticmethod
    def _sample_thermal_frames(path: Path, n_frames: int = 20) -> Tuple[bool, List[Tuple[float, np.ndarray]]]:
        import cv2

        is_vid = path.suffix.lower() in (".mp4", ".avi", ".mov", ".mkv")
        if not is_vid:
            bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if bgr is None:
                raise RuntimeError(f"無法讀取熱成像原圖：{path.name}")
            return False, [(0.0, bgr)]
        cap = cv2.VideoCapture(str(path))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        fps = float(cap.get(cv2.CAP_PROP_FPS)) or 25.0
        idxs = np.linspace(0, max(total - 1, 0), min(max(n_frames, 2), max(total, 1))).astype(int)
        frames: List[Tuple[float, np.ndarray]] = []
        for idx in idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, bgr = cap.read()
            if ok and bgr is not None:
                frames.append((float(idx) / max(fps, 1.0), bgr))
        cap.release()
        if not frames:
            raise RuntimeError(f"無法讀取熱成像影片幀：{path.name}")
        return True, frames

    @classmethod
    def _extract_frame_landmarks_and_metrics(
        cls,
        raw_bgr: np.ndarray,
        resize_height: int = 420,
    ) -> Tuple[
        np.ndarray,
        Optional[Tuple[int, int, int, int]],
        Optional[np.ndarray],
        Optional[Dict[str, Tuple[int, int]]],
        Dict[str, float],
        bool,
    ]:
        """Run IS2AI dlib HOG-SVM detector + 54/68 landmark predictor + 7 custom anatomical points
        from 7_thermal_features.ipynb on a single thermal frame."""
        import cv2
        import dlib

        detector, predictor, _, _ = cls._load_thermal_dlib_models()
        h0, w0 = raw_bgr.shape[:2]
        scale = float(resize_height) / max(h0, 1)
        frame = cv2.resize(raw_bgr, (max(1, int(round(w0 * scale))), resize_height))
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame.copy()
        H, W = gray.shape[:2]

        rects = detector(gray, 1)
        detected = len(rects) > 0
        if detected:
            # Pick largest detected thermal face rectangle
            rect = max(rects, key=lambda r: max(0, r.right() - r.left()) * max(0, r.bottom() - r.top()))
        else:
            # Fallback centered warm bounding box so close-up thermal frames still get landmarked
            norm = gray.astype(np.float32)
            ys, xs = np.where(norm > float(np.percentile(norm, 55)))
            if len(ys) >= 40:
                y0, y1 = int(np.percentile(ys, 5)), int(np.percentile(ys, 90))
                x0, x1 = int(np.percentile(xs, 10)), int(np.percentile(xs, 90))
                rect = dlib.rectangle(max(0, x0), max(0, y0), min(W - 1, x1), min(H - 1, y1))
            else:
                rect = dlib.rectangle(int(W * 0.18), int(H * 0.12), int(W * 0.82), int(H * 0.88))

        bx, by, bw, bh = rect.left(), rect.top(), rect.right() - rect.left(), rect.bottom() - rect.top()
        shape_obj = predictor(gray, rect)
        n_base = shape_obj.num_parts
        base_pts = np.array([[shape_obj.part(i).x, shape_obj.part(i).y] for i in range(n_base)], dtype=np.int32)

        def _clip_pt(px: float, py: float) -> Tuple[int, int]:
            return (int(np.clip(round(px), 0, W - 1)), int(np.clip(round(py), 0, H - 1)))

        # Exact 7 derived anatomical ROI points from 7_thermal_features.ipynb (indices match both 54-pt & 68-pt)
        p4, p32 = base_pts[3], base_pts[31]
        p14, p36 = base_pts[13], base_pts[35]
        p22, p23, p28 = base_pts[21], base_pts[22], base_pts[27]
        p9, p52 = base_pts[8], base_pts[51]

        pt_left_cheek = _clip_pt(0.7 * p4[0] + 0.3 * p32[0], 0.7 * p4[1] + 0.3 * p32[1])
        pt_left_nose = _clip_pt(0.2 * p4[0] + 0.8 * p32[0], 0.2 * p4[1] + 0.8 * p32[1])
        pt_right_cheek = _clip_pt(0.7 * p14[0] + 0.3 * p36[0], 0.7 * p14[1] + 0.3 * p36[1])
        pt_right_nose = _clip_pt(0.2 * p14[0] + 0.8 * p36[0], 0.2 * p14[1] + 0.8 * p36[1])
        pt_forehead = _clip_pt(p22[0] + p23[0] - p28[0], 0.75 * p22[1] + 0.75 * p23[1] - 0.5 * p28[1])
        pt_chin = _clip_pt(0.5 * p9[0] + 0.5 * p52[0], 0.5 * p9[1] + 0.5 * p52[1])
        if base_pts[30][0] - base_pts[27][0] > 0:
            p_jaw = base_pts[7]
        else:
            p_jaw = base_pts[9]
        pt_throat = _clip_pt(1.4 * p_jaw[0] - 0.4 * p52[0], 1.4 * p_jaw[1] - 0.4 * p52[1])

        derived = {
            "left_cheek": pt_left_cheek,
            "left_nose": pt_left_nose,
            "right_cheek": pt_right_cheek,
            "right_nose": pt_right_nose,
            "forehead": pt_forehead,
            "chin": pt_chin,
            "throat": pt_throat,
        }

        def _sample_val(pt: Tuple[int, int]) -> float:
            cx, cy = pt
            patch = gray[max(0, cy - 2) : min(H, cy + 3), max(0, cx - 2) : min(W, cx + 3)]
            val = float(np.median(patch)) if patch.size else float(gray[cy, cx])
            return max(val, 30.0)  # minimum_gray_color=30 floor from 7_thermal_features.ipynb

        fh_v = _sample_val(pt_forehead)
        leb_v = _sample_val(_clip_pt(base_pts[21][0], base_pts[21][1]))
        reb_v = _sample_val(_clip_pt(base_pts[22][0], base_pts[22][1]))
        nt_v = _sample_val(_clip_pt(base_pts[30][0], base_pts[30][1]))
        lc_v = _sample_val(pt_left_cheek)
        rc_v = _sample_val(pt_right_cheek)
        ch_v = _sample_val(pt_chin)
        th_v = _sample_val(pt_throat)

        metrics = {
            "forehead_intensity": round(fh_v, 2),
            "left_eyebrow_intensity": round(leb_v, 2),
            "right_eyebrow_intensity": round(reb_v, 2),
            "nose_tip_intensity": round(nt_v, 2),
            "left_cheek_intensity": round(lc_v, 2),
            "right_cheek_intensity": round(rc_v, 2),
            "chin_intensity": round(ch_v, 2),
            "throat_intensity": round(th_v, 2),
            "forehead_nose_gradient": round(fh_v - nt_v, 2),
            "cheek_asymmetry": round(abs(lc_v - rc_v), 2),
        }
        return frame, (bx, by, bw, bh), base_pts, derived, metrics, detected

    def generate_visual_demo(self, sample_path: Optional[str] = None) -> Dict[str, Any]:
        if self._discover_matching_tables():
            return super().generate_visual_demo(sample_path=sample_path)
        media = self._discover_thermal_media()
        if not media:
            raise RuntimeError(
                "在階段 3 資料中找不到紅外熱成像資料表或原圖／影片（建議檔名或資料夾含 thermal / flir / infrared）。"
            )
        target = Path(sample_path) if (sample_path and Path(sample_path).exists()) else media[0]
        is_vid, sampled = self._sample_thermal_frames(target, n_frames=20)
        _, _, n_base, pred_label = self._load_thermal_dlib_models()

        import cv2
        import imageio.v2 as imageio

        raw_ann_frames: List[np.ndarray] = []
        times_sec: List[float] = []
        metrics_list: List[Dict[str, float]] = []
        series_map: Dict[str, List[float]] = {"FH": [], "Nose": [], "L-Chk": [], "R-Chk": [], "Chin": []}

        for t_sec, bgr in sampled:
            frame, bbox, base_pts, derived, m, detected = self._extract_frame_landmarks_and_metrics(
                bgr, resize_height=340
            )
            ann = frame.copy()
            if bbox is not None:
                bx, by, bw, bh = bbox
                cv2.rectangle(ann, (bx, by), (bx + bw, by + bh), (0, 255, 0) if detected else (0, 200, 255), 2)
            if base_pts is not None:
                for sx, sy in base_pts:
                    cv2.circle(ann, (int(sx), int(sy)), 2, (255, 110, 30), -1, cv2.LINE_AA)
            if derived is not None:
                for lbl, (dx, dy) in derived.items():
                    cv2.circle(ann, (int(dx), int(dy)), 4, (0, 0, 255), -1, cv2.LINE_AA)
                    cv2.circle(ann, (int(dx), int(dy)), 5, (255, 255, 255), 1, cv2.LINE_AA)
            n_tot = (len(base_pts) if base_pts is not None else n_base) + 7
            bar_txt = (
                f"t={t_sec:.2f}s | {n_tot}pts | FH:{m['forehead_intensity']:.0f} Nose:{m['nose_tip_intensity']:.0f}"
            )
            cv2.rectangle(ann, (0, ann.shape[0] - 24), (ann.shape[1], ann.shape[0]), (15, 23, 42), -1)
            cv2.putText(
                ann, bar_txt, (8, ann.shape[0] - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (248, 250, 252), 1, cv2.LINE_AA
            )
            raw_ann_frames.append(cv2.cvtColor(ann, cv2.COLOR_BGR2RGB))
            times_sec.append(t_sec)
            metrics_list.append(m)
            series_map["FH"].append(m["forehead_intensity"])
            series_map["Nose"].append(m["nose_tip_intensity"])
            series_map["L-Chk"].append(m["left_cheek_intensity"])
            series_map["R-Chk"].append(m["right_cheek_intensity"])
            series_map["Chin"].append(m["chin_intensity"])

        avg_metrics = {k: round(float(np.mean([x[k] for x in metrics_list])), 2) for k in metrics_list[0].keys()}
        avg_metrics["nose_tip_sd"] = round(float(np.std([x["nose_tip_intensity"] for x in metrics_list], ddof=0)), 2)
        avg_metrics["forehead_end_to_begin"] = round(
            float(metrics_list[-1]["forehead_intensity"] - metrics_list[0]["forehead_intensity"]), 2
        )

        from urllib.parse import quote

        if is_vid and len(raw_ann_frames) >= 2:
            series_specs = [
                ("Forehead", "FH", series_map["FH"], (230, 75, 53), (248, 210, 204)),
                ("NoseTip", "Nose", series_map["Nose"], (0, 160, 135), (195, 236, 229)),
                ("L-Cheek", "L-Chk", series_map["L-Chk"], (60, 84, 136), (206, 214, 232)),
                ("R-Cheek", "R-Chk", series_map["R-Chk"], (147, 51, 234), (233, 213, 255)),
            ]
            gif_frames = []
            for f_i, th_rgb in enumerate(raw_ann_frames):
                chart_rgb = self._render_moving_timeseries_panel(
                    height=th_rgb.shape[0],
                    panel_w=460,
                    title=f"Thermal ROI Trajectory ({pred_label})",
                    times_sec=times_sec,
                    series_specs=series_specs,
                    cur_idx=f_i,
                    x_label="Time (sec)",
                )
                sep = np.full((th_rgb.shape[0], 3, 3), 203, dtype=np.uint8)
                gif_frames.append(np.hstack([th_rgb, sep, chart_rgb]))
            out_path = self.fig_dir / "thermal_roi_demo.gif"
            imageio.mimsave(str(out_path), gif_frames, duration=0.18, loop=0)
        else:
            plt.rcParams["font.family"] = "DejaVu Sans"
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.9), dpi=220, gridspec_kw={"width_ratios": [1.15, 1.0]})
            ax1.imshow(raw_ann_frames[0])
            ax1.set_title(f"{pred_label} — {target.name}", fontsize=9.5, fontweight="bold", loc="left")
            ax1.axis("off")

            labels = ["Forehead", "L-Eyebrow", "R-Eyebrow", "Nose Tip", "L-Cheek", "R-Cheek", "Chin", "Throat"]
            keys = [
                "forehead_intensity",
                "left_eyebrow_intensity",
                "right_eyebrow_intensity",
                "nose_tip_intensity",
                "left_cheek_intensity",
                "right_cheek_intensity",
                "chin_intensity",
                "throat_intensity",
            ]
            vals = [avg_metrics[k] for k in keys]
            colors = ["#ef4444", "#f97316", "#f59e0b", "#10b981", "#06b6d4", "#3b82f6", "#8b5cf6", "#ec4899"]
            bars = ax2.barh(labels[::-1], vals[::-1], color=colors[::-1], edgecolor="#1e293b", linewidth=0.5)
            ax2.set_xlim(0, 275)
            ax2.set_xlabel("Thermal Grayscale Intensity (0–255)", fontsize=9, fontweight="bold")
            ax2.set_title(
                f"Anatomical ROI Profile (ΔFH-Nose = {avg_metrics['forehead_nose_gradient']:+.1f})",
                fontsize=9.2,
                fontweight="bold",
                loc="left",
            )
            ax2.spines["top"].set_visible(False)
            ax2.spines["right"].set_visible(False)
            for bar, v in zip(bars, vals[::-1]):
                ax2.text(v + 3, bar.get_y() + bar.get_height() / 2, f"{v:.1f}", va="center", fontsize=8)
            plt.tight_layout()
            out_path = self.fig_dir / "thermal_roi_demo.png"
            from psychai.visualization.figure_engine import PsychAIFigureEngine

            PsychAIFigureEngine.save_figure(fig, out_path, dpi=220)

        return {
            "ok": True,
            "sampleFile": target.name,
            "sampleName": target.name,
            "samplePath": str(target),
            "sampleOptions": [{"path": str(f), "label": f.name} for f in media[:80]],
            "sampleKind": self.MODALITY_LABEL,
            "totalFilesDetected": len(media),
            "nTotalFiles": len(media),
            "imageUrl": f"/api/fs/image?path={quote(str(out_path.resolve()), safe='')}",
            "gifRelPath": f"psychai_outputs/figures/{out_path.name}",
            "sampleMetrics": avg_metrics,
            "sampleAvgMetrics": avg_metrics,
            "librarySource": f"psychai.feature.biosignal_analyzers.ThermalImagingAnalyzer ({pred_label})",
        }

    def extract_all_features(
        self, max_frames_per_video: int = 10, run_mode: str = "full", max_samples: Optional[int] = None
    ) -> Dict[str, Any]:
        if self._discover_matching_tables():
            return super().extract_all_features(
                max_frames_per_video=max_frames_per_video, run_mode=run_mode, max_samples=max_samples
            )
        media = self._discover_thermal_media()
        if not media:
            raise RuntimeError("找不到紅外熱成像資料表或原圖／影片可供特徵提取。")
        _, _, _, pred_label = self._load_thermal_dlib_models()
        csv_path = self.data_dir / "thermal_features.csv"
        existing_rows, done_keys = self.load_cached_feature_rows(csv_path, key_col="filename")
        limit = int(max_samples) if max_samples is not None else (3 if run_mode == "pilot" else None)
        rem = [m for m in media[:150] if m.name not in done_keys]
        if limit is not None:
            rem = rem[: max(0, limit - len(existing_rows))]

        new_rows: List[Dict[str, Any]] = []
        for mp_file in rem:
            try:
                _, sampled = self._sample_thermal_frames(mp_file, n_frames=max_frames_per_video)
                f_ms = []
                for _, bgr in sampled:
                    _, _, _, _, m, _ = self._extract_frame_landmarks_and_metrics(bgr, resize_height=340)
                    f_ms.append(m)
                if not f_ms:
                    continue
                agg = {k: round(float(np.mean([x[k] for x in f_ms])), 3) for k in f_ms[0].keys()}
                agg["nose_tip_sd"] = round(float(np.std([x["nose_tip_intensity"] for x in f_ms], ddof=0)), 3)
                agg["forehead_end_to_begin"] = round(
                    float(f_ms[-1]["forehead_intensity"] - f_ms[0]["forehead_intensity"]), 3
                )
                new_rows.append({"pid": self.normalize_pid(mp_file.name), "filename": mp_file.name, **agg})
            except Exception:
                continue
        rows = existing_rows + new_rows
        if not rows:
            raise RuntimeError("未能從熱成像原圖／影片中提取有效特徵點。")
        df_all = pd.DataFrame(rows)
        df_all.to_csv(csv_path, index=False, encoding="utf-8-sig")

        summary = []
        for col, lbl, kind in self.IMAGE_FEATURE_SPECS:
            ser = (
                pd.to_numeric(df_all[col], errors="coerce").dropna()
                if col in df_all.columns
                else pd.Series(dtype=float)
            )
            summary.append(
                {
                    "feature": col,
                    "label": lbl,
                    "kind": kind,
                    "n": int(len(ser)),
                    "mean": round(float(ser.mean()), 4) if len(ser) else None,
                    "sd": round(float(ser.std(ddof=1)), 4) if len(ser) > 1 else 0.0,
                    "min": round(float(ser.min()), 4) if len(ser) else None,
                    "max": round(float(ser.max()), 4) if len(ser) else None,
                }
            )
        return {
            "ok": True,
            "runMode": run_mode,
            "skippedCachedCount": len(existing_rows),
            "newlyProcessedCount": len(new_rows),
            "fileCount": len(rows),
            "nFilesTotal": len(media),
            "nUniqueParticipants": int(df_all["pid"].nunique()),
            "nFeatures": len(summary),
            "featureCount": len(summary),
            "csvPath": str(csv_path),
            "csvRelPath": f"psychai_outputs/data/{csv_path.name}",
            "featureSummary": summary,
            "librarySource": f"psychai.feature.biosignal_analyzers.ThermalImagingAnalyzer ({pred_label})",
        }


class BodyPoseAnalyzer(TabularSignalModalityAnalyzer):
    """Body Pose Analyzer: supports dedicated pose CSV/JSON OR direct video skeleton tracking
    via MediaPipe Tasks PoseLandmarker (33 landmarks, mirroring 4_pose_features.ipynb)."""

    MODALITY_KEY = "pose"
    MODALITY_LABEL = "姿態估計 (Body Pose · MediaPipe 33pts)"
    FILE_KEYWORDS = ("pose", "skeleton", "body", "kinect", "openpose", "posture")
    COL_KEYWORDS = ("shoulder", "neck", "spine", "head_tilt", "posture", "pose", "elbow", "wrist")
    UNIT_LABEL = "Pose Angle / Coord"

    POSE_MODEL_URL = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
    UPPER_BODY_EDGES = [
        (11, 12),
        (11, 13),
        (13, 15),
        (12, 14),
        (14, 16),
        (11, 23),
        (12, 24),
        (23, 24),
        (0, 11),
        (0, 12),
    ]
    VIDEO_FEATURE_SPECS: List[Tuple[str, str, str]] = [
        ("mean_left_head_angle", "左肩—鼻尖頭部夾角均值 (deg)", "靜態"),
        ("mean_right_head_angle", "右肩—鼻尖頭部夾角均值 (deg)", "靜態"),
        ("mean_shoulder_angle", "雙肩水平傾角均值 (deg)", "靜態"),
        ("max_left_head_angle", "左頭肩夾角峰值 (pose-max_left_head_angle)", "動態"),
        ("max_right_head_angle", "右頭肩夾角峰值 (max_right_head_angle)", "動態"),
        ("variance_left_head_angle", "左頭肩夾角動態變異數 (pose-variance)", "動態"),
        ("variance_right_head_angle", "右頭肩夾角動態變異數 (pose-variance)", "動態"),
        ("variance_shoulder_angle", "雙肩傾角動態變異數 (pose-variance)", "動態"),
        ("end_to_begin_left_head_angle", "左頭肩夾角終始變化量 (end_to_begin)", "動態"),
    ]

    @classmethod
    def _resolve_pose_model(cls) -> Path:
        from psychai.utils.model_cache import ModelCacheManager

        return ModelCacheManager.ensure_file("pose_landmarker_lite.task", download_url=cls.POSE_MODEL_URL)

    def _create_pose_landmarker(self):
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision as mp_vision

        return mp_vision.PoseLandmarker.create_from_options(
            mp_vision.PoseLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(self._resolve_pose_model())),
                running_mode=mp_vision.RunningMode.IMAGE,
                num_poses=1,
            )
        )

    @staticmethod
    def _pose_metrics(pts: np.ndarray) -> Dict[str, float]:
        # Exact angle calculation from 4_pose_features.ipynb Cell 7 (nose=0, left_shoulder=11, right_shoulder=12)
        ls, rs, nose = pts[11, :2], pts[12, :2], pts[0, :2]

        def _ang(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
            v1, v2 = a - b, c - b
            cos_t = np.clip(np.dot(v1, v2) / max(np.linalg.norm(v1) * np.linalg.norm(v2), 1e-6), -1.0, 1.0)
            return float(np.degrees(np.arccos(cos_t)))

        left_head_angle = _ang(nose, ls, rs)
        right_head_angle = _ang(nose, rs, ls)
        shoulder_angle = float(np.degrees(np.arctan2(rs[1] - ls[1], max(abs(rs[0] - ls[0]), 1e-5))))
        return {
            "left_head_angle": left_head_angle,
            "right_head_angle": right_head_angle,
            "shoulder_angle": shoulder_angle,
        }

    def generate_visual_demo(self, sample_path: Optional[str] = None) -> Dict[str, Any]:
        if self._discover_matching_tables():
            return super().generate_visual_demo(sample_path=sample_path)
        import cv2
        import imageio.v2 as imageio
        import mediapipe as mp
        from psychai.facial_expression.feature_extractor.mediapipe_extractor import MediaPipeFacialAnalyzer

        images, videos = self.discover_media_files()
        non_pose = ("gait", "walk", "thermal", "infrared", "flir")
        explicit_roots = {str(r.resolve()).lower() for r in self.data_roots}
        if not any(any(k in er for k in non_pose) for er in explicit_roots):
            fv = [v for v in videos if not any(k in str(v).lower() for k in non_pose)]
            fi = [im for im in images if not any(k in str(im).lower() for k in non_pose)]
            if fv or fi:
                images, videos = fi, fv
        media = videos + images
        if not media:
            raise RuntimeError("找不到姿態資料表或影片檔，請先在階段 3 連結資料夾。")
        target = Path(sample_path) if (sample_path and Path(sample_path).exists()) else media[0]
        is_vid = target.suffix.lower() in self.VIDEO_EXTS
        fps = 25.0
        if is_vid:
            _cap = cv2.VideoCapture(str(target))
            _f = float(_cap.get(cv2.CAP_PROP_FPS) or 25.0)
            _cap.release()
            if 5.0 <= _f <= 120.0:
                fps = _f
        frames = MediaPipeFacialAnalyzer._sample_video_frames(target, 24) if is_vid else [(0, cv2.imread(str(target)))]
        frames = [(i, fr) for i, fr in frames if fr is not None]
        det = self._create_pose_landmarker()
        raw_ann, m_list, times_sec = [], [], []
        series_map: Dict[str, List[float]] = {"left_head_angle": [], "right_head_angle": [], "shoulder_angle": []}
        try:
            for orig_idx, bgr in frames:
                h, w = bgr.shape[:2]
                tw = 420 if is_vid else 480
                resized = cv2.resize(bgr, (tw, max(1, int(h * tw / max(w, 1)))))
                rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
                res = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
                ann = resized.copy()
                t_sec = round(float(orig_idx) / fps, 3) if is_vid else 0.0
                times_sec.append(t_sec)
                txt = f"t={t_sec:.2f}s | Pose 33pts: No person"
                if res.pose_landmarks:
                    pts = np.array([[lm.x, lm.y, lm.z] for lm in res.pose_landmarks[0]], dtype=np.float32)
                    pm = self._pose_metrics(pts)
                    m_list.append(pm)
                    for k in series_map:
                        series_map[k].append(float(pm[k]))
                    ah, aw = ann.shape[:2]
                    for a, b in self.UPPER_BODY_EDGES:
                        if a < len(pts) and b < len(pts):
                            cv2.line(
                                ann,
                                (int(pts[a, 0] * aw), int(pts[a, 1] * ah)),
                                (int(pts[b, 0] * aw), int(pts[b, 1] * ah)),
                                (99, 102, 241),
                                2,
                                cv2.LINE_AA,
                            )
                    for idx_p in (0, 11, 12, 13, 14, 15, 16):
                        if idx_p < len(pts):
                            cv2.circle(
                                ann,
                                (int(pts[idx_p, 0] * aw), int(pts[idx_p, 1] * ah)),
                                4,
                                (56, 189, 248),
                                -1,
                                cv2.LINE_AA,
                            )
                    txt = f"t={t_sec:.2f}s | L_Hd={pm['left_head_angle']:.1f} R_Hd={pm['right_head_angle']:.1f} Sh={pm['shoulder_angle']:+.1f}"
                else:
                    for k in series_map:
                        series_map[k].append(float("nan"))
                cv2.rectangle(ann, (0, ann.shape[0] - 26), (ann.shape[1], ann.shape[0]), (15, 23, 42), -1)
                cv2.putText(
                    ann, txt, (8, ann.shape[0] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (248, 250, 252), 1, cv2.LINE_AA
                )
                raw_ann.append(cv2.cvtColor(ann, cv2.COLOR_BGR2RGB))
        finally:
            det.close()

        if is_vid and len(raw_ann) >= 2:
            specs = [
                ("left_head_angle", "L_Head", series_map["left_head_angle"], (0, 160, 135), (195, 236, 229)),
                ("right_head_angle", "R_Head", series_map["right_head_angle"], (60, 84, 136), (206, 214, 232)),
                ("shoulder_angle", "Shoulder", series_map["shoulder_angle"], (230, 75, 53), (248, 210, 204)),
            ]
            gif_frames = []
            for f_i, frm in enumerate(raw_ann):
                chart = self._render_moving_timeseries_panel(
                    height=frm.shape[0],
                    panel_w=440,
                    title="Body Pose Angles vs. Time (deg)",
                    times_sec=times_sec,
                    series_specs=specs,
                    cur_idx=f_i,
                )
                sep = np.full((frm.shape[0], 3, 3), 203, dtype=np.uint8)
                gif_frames.append(np.hstack([frm, sep, chart]))
        else:
            gif_frames = raw_ann

        gif_path = self.fig_dir / "pose_demo.gif"
        imageio.mimsave(str(gif_path), gif_frames, duration=0.18, loop=0)
        avg = (
            {
                k: round(float(np.mean([m[k] for m in m_list])), 4)
                for k in ("left_head_angle", "right_head_angle", "shoulder_angle")
            }
            if m_list
            else {}
        )
        from urllib.parse import quote

        return {
            "ok": True,
            "sampleFile": target.name,
            "sampleName": target.name,
            "samplePath": str(target),
            "sampleOptions": [{"path": str(m), "label": m.name} for m in media[:80]],
            "totalFilesDetected": len(media),
            "imageUrl": f"/api/fs/image?path={quote(str(gif_path.resolve()), safe='')}",
            "gifRelPath": f"psychai_outputs/figures/{gif_path.name}",
            "sampleMetrics": avg,
            "librarySource": "psychai.feature.biosignal_analyzers.BodyPoseAnalyzer (MediaPipe Pose-33 · Synced)",
        }

    def extract_all_features(
        self, max_frames_per_video: int = 10, run_mode: str = "full", max_samples: Optional[int] = None
    ) -> Dict[str, Any]:
        if self._discover_matching_tables():
            return super().extract_all_features(
                max_frames_per_video=max_frames_per_video, run_mode=run_mode, max_samples=max_samples
            )
        import cv2
        import mediapipe as mp
        from psychai.facial_expression.feature_extractor.mediapipe_extractor import MediaPipeFacialAnalyzer

        csv_path = self.data_dir / "pose_features.csv"
        existing_rows, done_keys = self.load_cached_feature_rows(csv_path, key_col="filename")
        limit = int(max_samples) if max_samples is not None else (3 if run_mode == "pilot" else None)

        _, videos = self.discover_media_files()
        rem_videos = [v for v in videos[:120] if v.name not in done_keys]
        if limit is not None:
            rem_videos = rem_videos[: max(0, limit - len(existing_rows))]
        new_rows: List[Dict[str, Any]] = []
        if rem_videos:
            det = self._create_pose_landmarker()
            try:
                for vid_p in rem_videos:
                    frames = MediaPipeFacialAnalyzer._sample_video_frames(vid_p, n_frames=max_frames_per_video)
                    f_ms, motions, prev_pts = [], [], None
                    for _, bgr in frames:
                        h, w = bgr.shape[:2]
                        if w > 360:
                            bgr = cv2.resize(bgr, (360, max(1, int(h * 360 / w))))
                        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                        res = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
                        if res.pose_landmarks:
                            pts = np.array([[lm.x, lm.y, lm.z] for lm in res.pose_landmarks[0]], dtype=np.float32)
                            f_ms.append(self._pose_metrics(pts))
                            if prev_pts is not None:
                                motions.append(float(np.mean(np.linalg.norm(pts[:17, :2] - prev_pts[:17, :2], axis=1))))
                            prev_pts = pts
                    if f_ms:
                        df_f = pd.DataFrame(f_ms)
                        new_rows.append(
                            {
                                "pid": self.normalize_pid(vid_p.name),
                                "filename": vid_p.name,
                                "mean_left_head_angle": round(float(df_f["left_head_angle"].mean()), 4),
                                "mean_right_head_angle": round(float(df_f["right_head_angle"].mean()), 4),
                                "mean_shoulder_angle": round(float(df_f["shoulder_angle"].mean()), 4),
                                "max_left_head_angle": round(float(df_f["left_head_angle"].max()), 4),
                                "max_right_head_angle": round(float(df_f["right_head_angle"].max()), 4),
                                "variance_left_head_angle": round(float(df_f["left_head_angle"].var(ddof=0)), 4),
                                "variance_right_head_angle": round(float(df_f["right_head_angle"].var(ddof=0)), 4),
                                "variance_shoulder_angle": round(float(df_f["shoulder_angle"].var(ddof=0)), 4),
                                "end_to_begin_left_head_angle": round(
                                    float(df_f["left_head_angle"].iloc[-1] - df_f["left_head_angle"].iloc[0]), 4
                                ),
                            }
                        )
            finally:
                det.close()
        rows = existing_rows + new_rows
        if not rows:
            raise RuntimeError("未能從影片中提取有效姿態特徵。")
        df_all = pd.DataFrame(rows)
        df_all.to_csv(csv_path, index=False, encoding="utf-8-sig")
        summary = []
        for col, lbl, kind in self.VIDEO_FEATURE_SPECS:
            ser = pd.to_numeric(df_all[col], errors="coerce").dropna()
            summary.append(
                {
                    "feature": col,
                    "label": lbl,
                    "kind": kind,
                    "n": int(len(ser)),
                    "mean": round(float(ser.mean()), 4),
                    "std": round(float(ser.std(ddof=1)), 4) if len(ser) > 1 else 0.0,
                    "min": round(float(ser.min()), 4),
                    "max": round(float(ser.max()), 4),
                }
            )
        return {
            "ok": True,
            "runMode": run_mode,
            "skippedCachedCount": len(existing_rows),
            "newlyProcessedCount": len(new_rows),
            "fileCount": len(rows),
            "featureCount": len(summary),
            "csvPath": str(csv_path),
            "csvRelPath": f"psychai_outputs/data/{csv_path.name}",
            "featureSummary": summary,
        }


class GaitAnalyzer(TabularSignalModalityAnalyzer):
    """Gait Analyzer: supports gait kinematics CSV/JSON tables OR direct raw walking videos
    (.mp4/.avi/.mov) tracked via MediaPipe PoseLandmarker (33 full-body landmarks)."""

    MODALITY_KEY = "gait"
    MODALITY_LABEL = "步態分析 (Gait Analysis · MediaPipe 33pts)"
    FILE_KEYWORDS = ("gait", "walk", "stride", "step", "imu", "accel", "locomot")
    COL_KEYWORDS = ("stride", "cadence", "step", "gait", "velocity", "swing", "stance", "accel")
    UNIT_LABEL = "Gait Kinematics"

    FULL_BODY_EDGES = [
        (11, 12),
        (11, 23),
        (12, 24),
        (23, 24),
        (11, 13),
        (13, 15),
        (12, 14),
        (14, 16),
        (23, 25),
        (25, 27),
        (27, 29),
        (27, 31),
        (24, 26),
        (26, 28),
        (28, 30),
        (28, 32),
    ]
    VIDEO_FEATURE_SPECS: List[Tuple[str, str, str]] = [
        ("mean_stride_span", "平均步幅跨距 (標準化腿長比)", "靜態"),
        ("max_stride_span", "最大步幅跨距 (峰值)", "動態"),
        ("stride_variability_sd", "步幅動態變異數 (SD)", "動態"),
        ("mean_left_knee_angle", "左膝屈伸平均夾角 (deg)", "靜態"),
        ("mean_right_knee_angle", "右膝屈伸平均夾角 (deg)", "靜態"),
        ("knee_symmetry_diff", "左右膝不對稱差值 (deg)", "動態"),
        ("hip_com_vertical_sway", "骨盆重心垂直擺動幅度 (SD)", "動態"),
        ("cadence_proxy_hz", "步頻週期估計 (Hz)", "動態"),
        ("mean_ankle_lift", "擺動期踝部抬升差均值", "動態"),
    ]

    def _discover_gait_videos(self) -> List[Path]:
        """Prefer videos whose path/name contains gait/walk keywords; fall back to all videos."""
        _, all_vids = self.discover_media_files()
        gait_vids = [v for v in all_vids if any(k in str(v).lower() for k in ("gait", "walk", "stride", "locomot"))]
        return gait_vids or all_vids

    @staticmethod
    def _gait_frame_metrics(pts: np.ndarray) -> Dict[str, float]:
        """Compute lower-limb gait kinematics from MediaPipe 33 pose landmarks."""

        def _ang(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
            v1, v2 = a - b, c - b
            cos_t = np.clip(np.dot(v1, v2) / max(np.linalg.norm(v1) * np.linalg.norm(v2), 1e-6), -1.0, 1.0)
            return float(np.degrees(np.arccos(cos_t)))

        lh, rh = pts[23, :2], pts[24, :2]
        lk, rk = pts[25, :2], pts[26, :2]
        la, ra = pts[27, :2], pts[28, :2]
        leg_len = max(0.5 * (float(np.linalg.norm(lh - la)) + float(np.linalg.norm(rh - ra))), 0.05)
        stride_span = float(abs(la[0] - ra[0])) / leg_len
        left_knee = _ang(lh, lk, la)
        right_knee = _ang(rh, rk, ra)
        hip_com_y = float(0.5 * (lh[1] + rh[1]))
        ankle_lift = float(abs(la[1] - ra[1])) / leg_len
        return {
            "stride_span": stride_span,
            "left_knee_angle": left_knee,
            "right_knee_angle": right_knee,
            "hip_com_y": hip_com_y,
            "ankle_lift": ankle_lift,
        }

    def _create_pose_landmarker(self):
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision as mp_vision

        return mp_vision.PoseLandmarker.create_from_options(
            mp_vision.PoseLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(BodyPoseAnalyzer._resolve_pose_model())),
                running_mode=mp_vision.RunningMode.IMAGE,
                num_poses=1,
            )
        )

    def generate_visual_demo(self, sample_path: Optional[str] = None) -> Dict[str, Any]:
        if self._discover_matching_tables():
            return super().generate_visual_demo(sample_path=sample_path)
        import cv2
        import imageio.v2 as imageio
        import mediapipe as mp
        from psychai.facial_expression.feature_extractor.mediapipe_extractor import MediaPipeFacialAnalyzer

        videos = self._discover_gait_videos()
        if not videos:
            raise RuntimeError("找不到步態資料表或行走影片檔（建議放於 gait/ 資料夾或檔名含 gait/walk）。")
        target = Path(sample_path) if (sample_path and Path(sample_path).exists()) else videos[0]
        _cap = cv2.VideoCapture(str(target))
        fps = float(_cap.get(cv2.CAP_PROP_FPS) or 25.0)
        _cap.release()
        if fps < 5.0 or fps > 120.0:
            fps = 25.0
        frames = [(i, fr) for i, fr in MediaPipeFacialAnalyzer._sample_video_frames(target, 24) if fr is not None]
        det = self._create_pose_landmarker()
        raw_ann, m_list, times_sec = [], [], []
        series_map: Dict[str, List[float]] = {
            "stride_span": [],
            "left_knee_norm": [],
            "right_knee_norm": [],
            "ankle_lift": [],
        }
        try:
            for orig_idx, bgr in frames:
                h, w = bgr.shape[:2]
                tw = 400
                resized = cv2.resize(bgr, (tw, max(1, int(h * tw / max(w, 1)))))
                rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
                res = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
                ann = resized.copy()
                t_sec = round(float(orig_idx) / fps, 3)
                times_sec.append(t_sec)
                txt = f"t={t_sec:.2f}s | Gait-33: No walker"
                if res.pose_landmarks:
                    pts = np.array([[lm.x, lm.y, lm.z] for lm in res.pose_landmarks[0]], dtype=np.float32)
                    gm = self._gait_frame_metrics(pts)
                    m_list.append(gm)
                    series_map["stride_span"].append(float(gm["stride_span"]))
                    series_map["left_knee_norm"].append(float(gm["left_knee_angle"]) / 180.0)
                    series_map["right_knee_norm"].append(float(gm["right_knee_angle"]) / 180.0)
                    series_map["ankle_lift"].append(float(gm["ankle_lift"]))
                    ah, aw = ann.shape[:2]
                    for a, b in self.FULL_BODY_EDGES:
                        if a < len(pts) and b < len(pts):
                            col = (16, 185, 129) if a >= 23 or b >= 23 else (99, 102, 241)
                            cv2.line(
                                ann,
                                (int(pts[a, 0] * aw), int(pts[a, 1] * ah)),
                                (int(pts[b, 0] * aw), int(pts[b, 1] * ah)),
                                col,
                                2,
                                cv2.LINE_AA,
                            )
                    for idx_p in (23, 24, 25, 26, 27, 28, 31, 32):
                        if idx_p < len(pts):
                            cv2.circle(
                                ann,
                                (int(pts[idx_p, 0] * aw), int(pts[idx_p, 1] * ah)),
                                4,
                                (250, 204, 21),
                                -1,
                                cv2.LINE_AA,
                            )
                    txt = f"t={t_sec:.2f}s | Stride={gm['stride_span']:.2f} LK={gm['left_knee_angle']:.0f} RK={gm['right_knee_angle']:.0f}"
                else:
                    for k in series_map:
                        series_map[k].append(float("nan"))
                cv2.rectangle(ann, (0, ann.shape[0] - 24), (ann.shape[1], ann.shape[0]), (15, 23, 42), -1)
                cv2.putText(
                    ann, txt, (6, ann.shape[0] - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (248, 250, 252), 1, cv2.LINE_AA
                )
                raw_ann.append(cv2.cvtColor(ann, cv2.COLOR_BGR2RGB))
        finally:
            det.close()

        if len(raw_ann) >= 2:
            specs = [
                ("stride_span", "Stride", series_map["stride_span"], (230, 75, 53), (248, 210, 204)),
                ("left_knee_norm", "LK/180", series_map["left_knee_norm"], (0, 160, 135), (195, 236, 229)),
                ("right_knee_norm", "RK/180", series_map["right_knee_norm"], (60, 84, 136), (206, 214, 232)),
                ("ankle_lift", "Lift", series_map["ankle_lift"], (217, 119, 6), (249, 224, 186)),
            ]
            gif_frames = []
            for f_i, frm in enumerate(raw_ann):
                chart = self._render_moving_timeseries_panel(
                    height=frm.shape[0],
                    panel_w=440,
                    title="Gait Kinematics vs. Time",
                    times_sec=times_sec,
                    series_specs=specs,
                    cur_idx=f_i,
                    y_bounds=(0.0, 1.15),
                )
                sep = np.full((frm.shape[0], 3, 3), 203, dtype=np.uint8)
                gif_frames.append(np.hstack([frm, sep, chart]))
        else:
            gif_frames = raw_ann

        gif_path = self.fig_dir / "gait_demo.gif"
        imageio.mimsave(str(gif_path), gif_frames, duration=0.14, loop=0)
        avg = (
            {
                "mean_stride_span": round(float(np.mean([m["stride_span"] for m in m_list])), 4),
                "mean_left_knee_angle": round(float(np.mean([m["left_knee_angle"] for m in m_list])), 2),
                "mean_right_knee_angle": round(float(np.mean([m["right_knee_angle"] for m in m_list])), 2),
                "hip_com_vertical_sway": round(float(np.std([m["hip_com_y"] for m in m_list])), 4),
            }
            if m_list
            else {}
        )
        from urllib.parse import quote

        return {
            "ok": True,
            "sampleFile": target.name,
            "sampleName": target.name,
            "samplePath": str(target),
            "sampleOptions": [{"path": str(f), "label": f.name} for f in videos[:80]],
            "sampleKind": self.MODALITY_LABEL,
            "totalFilesDetected": len(videos),
            "nTotalFiles": len(videos),
            "imageUrl": f"/api/fs/image?path={quote(str(gif_path.resolve()), safe='')}",
            "gifRelPath": f"psychai_outputs/figures/{gif_path.name}",
            "sampleMetrics": avg,
            "sampleAvgMetrics": avg,
            "librarySource": "psychai.feature.biosignal_analyzers.GaitAnalyzer (MediaPipe Pose-33 Gait)",
        }

    def extract_all_features(
        self, max_frames_per_video: int = 18, run_mode: str = "full", max_samples: Optional[int] = None
    ) -> Dict[str, Any]:
        if self._discover_matching_tables():
            return super().extract_all_features(
                max_frames_per_video=max_frames_per_video, run_mode=run_mode, max_samples=max_samples
            )
        import cv2
        import mediapipe as mp
        from psychai.facial_expression.feature_extractor.mediapipe_extractor import MediaPipeFacialAnalyzer

        videos = self._discover_gait_videos()
        if not videos:
            raise RuntimeError("找不到步態資料表或行走影片檔可供特徵提取。")
        csv_path = self.data_dir / "gait_features.csv"
        existing_rows, done_keys = self.load_cached_feature_rows(csv_path, key_col="filename")
        limit = int(max_samples) if max_samples is not None else (3 if run_mode == "pilot" else None)
        rem = [v for v in videos[:120] if v.name not in done_keys]
        if limit is not None:
            rem = rem[: max(0, limit - len(existing_rows))]

        new_rows: List[Dict[str, Any]] = []
        if rem:
            det = self._create_pose_landmarker()
            try:
                for vid_p in rem:
                    cap = cv2.VideoCapture(str(vid_p))
                    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
                    total_f = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
                    cap.release()
                    dur_s = max(total_f / max(fps, 1.0), 1.0)
                    frames = MediaPipeFacialAnalyzer._sample_video_frames(vid_p, n_frames=max(16, max_frames_per_video))
                    f_ms = []
                    for _, bgr in frames:
                        if bgr is None:
                            continue
                        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                        res = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
                        if res.pose_landmarks:
                            pts = np.array([[lm.x, lm.y, lm.z] for lm in res.pose_landmarks[0]], dtype=np.float32)
                            f_ms.append(self._gait_frame_metrics(pts))
                    if f_ms:
                        df_f = pd.DataFrame(f_ms)
                        spans = df_f["stride_span"].to_numpy(dtype=float)
                        # Count local stride peaks as cadence proxy
                        peaks = (
                            int(np.sum((spans[1:-1] > spans[:-2]) & (spans[1:-1] > spans[2:])))
                            if len(spans) >= 4
                            else 1
                        )
                        new_rows.append(
                            {
                                "pid": self.normalize_pid(vid_p.name),
                                "filename": vid_p.name,
                                "mean_stride_span": round(float(np.mean(spans)), 4),
                                "max_stride_span": round(float(np.max(spans)), 4),
                                "stride_variability_sd": round(float(np.std(spans, ddof=0)), 4),
                                "mean_left_knee_angle": round(float(df_f["left_knee_angle"].mean()), 2),
                                "mean_right_knee_angle": round(float(df_f["right_knee_angle"].mean()), 2),
                                "knee_symmetry_diff": round(
                                    float(abs(df_f["left_knee_angle"].mean() - df_f["right_knee_angle"].mean())), 2
                                ),
                                "hip_com_vertical_sway": round(float(df_f["hip_com_y"].std(ddof=0)), 5),
                                "cadence_proxy_hz": round(float(peaks / dur_s), 3),
                                "mean_ankle_lift": round(float(df_f["ankle_lift"].mean()), 4),
                            }
                        )
            finally:
                det.close()

        rows = existing_rows + new_rows
        if not rows:
            raise RuntimeError("未能從行走影片中提取有效步態骨架特徵。")
        df_all = pd.DataFrame(rows)
        df_all.to_csv(csv_path, index=False, encoding="utf-8-sig")

        summary = []
        for col, lbl, kind in self.VIDEO_FEATURE_SPECS:
            ser = (
                pd.to_numeric(df_all[col], errors="coerce").dropna()
                if col in df_all.columns
                else pd.Series(dtype=float)
            )
            summary.append(
                {
                    "feature": col,
                    "label": lbl,
                    "kind": kind,
                    "n": int(len(ser)),
                    "mean": round(float(ser.mean()), 4) if len(ser) else None,
                    "sd": round(float(ser.std(ddof=1)), 4) if len(ser) > 1 else 0.0,
                    "min": round(float(ser.min()), 4) if len(ser) else None,
                    "max": round(float(ser.max()), 4) if len(ser) else None,
                }
            )
        return {
            "ok": True,
            "runMode": run_mode,
            "skippedCachedCount": len(existing_rows),
            "newlyProcessedCount": len(new_rows),
            "fileCount": len(rows),
            "nFilesTotal": len(videos),
            "nUniqueParticipants": int(df_all["pid"].nunique()),
            "nFeatures": len(summary),
            "featureCount": len(summary),
            "csvPath": str(csv_path),
            "csvRelPath": f"psychai_outputs/data/{csv_path.name}",
            "featureSummary": summary,
            "librarySource": "psychai.feature.biosignal_analyzers.GaitAnalyzer (MediaPipe Pose-33 Gait)",
        }


class CardiacWaveformAnalyzer(TabularSignalModalityAnalyzer):
    """Cardiac / HRV Analyzer: uses ECG/PPG/Physio tables when available (e.g. study2_physio_table.json),
    OR extracts real remote PPG (CHROM rPPG) BVP waveform & BPM/HRV directly from facial video
    (mirroring 6_remote_ppg.ipynb)."""

    MODALITY_KEY = "cardiac"
    MODALITY_LABEL = "心搏波形與 HRV (ECG / PPG / rPPG)"
    FILE_KEYWORDS = ("cardiac", "ecg", "ppg", "rppg", "hrv", "heart", "ibi", "physio")
    COL_KEYWORDS = ("hr", "hrv", "rmssd", "sdnn", "ibi", "bpm", "lf", "hf", "ppg", "ecg", "pulse")
    UNIT_LABEL = "Cardiac / HRV"

    @staticmethod
    def _extract_rppg_chrom(video_path: Path, max_frames: int = 180) -> Tuple[np.ndarray, float, Dict[str, float]]:
        import cv2
        from scipy.signal import butter, filtfilt, find_peaks

        cap = cv2.VideoCapture(str(video_path))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        if fps < 5 or fps > 120:
            fps = 30.0
        rgb_means = []
        while len(rgb_means) < max_frames:
            ok, bgr = cap.read()
            if not ok or bgr is None:
                break
            h, w = bgr.shape[:2]
            # Central forehead/face ROI proxy for fast robust CHROM rPPG
            roi = bgr[int(h * 0.22) : int(h * 0.58), int(w * 0.34) : int(w * 0.66)]
            if roi.size == 0:
                continue
            b_m, g_m, r_m = roi[:, :, 0].mean(), roi[:, :, 1].mean(), roi[:, :, 2].mean()
            rgb_means.append([r_m, g_m, b_m])
        cap.release()
        arr = np.array(rgb_means, dtype=np.float64)
        if len(arr) < 30:
            raise RuntimeError(f"影片 {video_path.name} 有效幀數不足（{len(arr)} 幀），無法估計 rPPG 心搏波形。")
        # CHROM method (de Haan & Jeanne, 2013)
        norm = arr / np.maximum(arr.mean(axis=0, keepdims=True), 1e-6)
        xs = 3.0 * norm[:, 0] - 2.0 * norm[:, 1]
        ys = 1.5 * norm[:, 0] + norm[:, 1] - 1.5 * norm[:, 2]
        alpha = np.std(xs) / max(np.std(ys), 1e-6)
        bvp_raw = xs - alpha * ys
        # Bandpass 0.75 - 2.8 Hz (45 - 168 BPM)
        nyq = 0.5 * fps
        b, a = butter(3, [min(0.75 / nyq, 0.9), min(2.8 / nyq, 0.98)], btype="band")
        bvp = filtfilt(b, a, bvp_raw)
        # FFT peak BPM
        freqs = np.fft.rfftfreq(len(bvp), d=1.0 / fps)
        psd = np.abs(np.fft.rfft(bvp)) ** 2
        mask = (freqs >= 0.75) & (freqs <= 2.8)
        bpm_fft = float(freqs[mask][np.argmax(psd[mask])] * 60.0) if np.any(mask) else 72.0
        # Peak-based IBI / HRV
        peaks, _ = find_peaks(bvp, distance=max(1, int(fps * 0.4)))
        if len(peaks) >= 3:
            ibis_ms = np.diff(peaks) / fps * 1000.0
            ibis_ms = ibis_ms[(ibis_ms >= 350) & (ibis_ms <= 1400)]
        else:
            ibis_ms = np.array([])
        sdnn = float(np.std(ibis_ms, ddof=1)) if len(ibis_ms) >= 2 else 0.0
        rmssd = float(np.sqrt(np.mean(np.diff(ibis_ms) ** 2))) if len(ibis_ms) >= 3 else 0.0
        pnn50 = float(np.mean(np.abs(np.diff(ibis_ms)) > 50.0) * 100.0) if len(ibis_ms) >= 3 else 0.0
        return (
            bvp,
            fps,
            {
                "median_r_ppg-BPM": round(bpm_fft, 2),
                "median_r_ppg-IBI": round(float(np.mean(ibis_ms)) if len(ibis_ms) else 60000.0 / max(bpm_fft, 40.0), 2),
                "median_r_ppg-SDNN": round(sdnn, 2),
                "median_r_ppg-rMSSD": round(rmssd, 2),
                "median_r_ppg-pNN50": round(pnn50, 2),
                "variance_r_ppg-BVP": round(float(np.var(bvp)), 7),
            },
        )

    def generate_visual_demo(self, sample_path: Optional[str] = None) -> Dict[str, Any]:
        if self._discover_matching_tables():
            try:
                return super().generate_visual_demo(sample_path=sample_path)
            except Exception:
                pass
        _, videos = self.discover_media_files()
        if not videos:
            raise RuntimeError("找不到心搏/HRV 資料表或影片檔。")
        target = Path(sample_path) if (sample_path and Path(sample_path).exists()) else videos[0]
        bvp, fps, metrics = self._extract_rppg_chrom(target)
        t = np.arange(len(bvp)) / fps
        freqs = np.fft.rfftfreq(len(bvp), d=1.0 / fps) * 60.0
        psd = np.abs(np.fft.rfft(bvp)) ** 2
        mask = (freqs >= 45) & (freqs <= 168)
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.0, 4.2), dpi=220)
        ax1.plot(t, bvp, color="#be123c", linewidth=1.4)
        ax1.set_title(
            f"Remote PPG (CHROM) BVP Waveform — {target.name} (Est. {metrics['median_r_ppg-BPM']:.1f} BPM)",
            fontsize=10.5,
            fontweight="bold",
            loc="left",
        )
        ax1.set_ylabel("BVP (a.u.)")
        ax1.spines["top"].set_visible(False)
        ax1.spines["right"].set_visible(False)
        ax2.plot(freqs[mask], psd[mask], color="#3C5488", linewidth=1.6)
        ax2.axvline(
            metrics["median_r_ppg-BPM"],
            color="#E64B35",
            linestyle="--",
            label=f"Peak {metrics['median_r_ppg-BPM']:.1f} BPM",
        )
        ax2.set_xlabel("Heart Rate (BPM)")
        ax2.set_ylabel("Power")
        ax2.legend(frameon=False, fontsize=9)
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(False)
        plt.tight_layout()
        png_path = self.fig_dir / "cardiac_rppg_demo.png"
        from psychai.visualization.figure_engine import PsychAIFigureEngine

        PsychAIFigureEngine.save_figure(fig, png_path, dpi=220)
        from urllib.parse import quote

        return {
            "ok": True,
            "sampleFile": target.name,
            "sampleName": target.name,
            "totalFilesDetected": len(videos),
            "imageUrl": f"/api/fs/image?path={quote(str(png_path.resolve()), safe='')}",
            "sampleMetrics": metrics,
            "librarySource": "psychai.feature.biosignal_analyzers.CardiacWaveformAnalyzer (CHROM rPPG)",
        }

    def extract_all_features(
        self, max_frames_per_video: int = 10, run_mode: str = "full", max_samples: Optional[int] = None
    ) -> Dict[str, Any]:
        if self._discover_matching_tables():
            try:
                return super().extract_all_features(
                    max_frames_per_video=max_frames_per_video, run_mode=run_mode, max_samples=max_samples
                )
            except Exception:
                pass
        csv_path = self.data_dir / "cardiac_features.csv"
        existing_rows, done_keys = self.load_cached_feature_rows(csv_path, key_col="filename")
        limit = int(max_samples) if max_samples is not None else (3 if run_mode == "pilot" else None)

        _, videos = self.discover_media_files()
        rem_videos = [v for v in videos[:120] if v.name not in done_keys]
        if limit is not None:
            rem_videos = rem_videos[: max(0, limit - len(existing_rows))]
        new_rows = []
        for vid_p in rem_videos:
            try:
                _, _, m = self._extract_rppg_chrom(vid_p, max_frames=150)
                new_rows.append({"pid": self.normalize_pid(vid_p.name), "filename": vid_p.name, **m})
            except Exception:
                continue
        rows = existing_rows + new_rows
        if not rows:
            raise RuntimeError("未能從影片提取 rPPG 心搏特徵。")
        df_all = pd.DataFrame(rows)
        df_all.to_csv(csv_path, index=False, encoding="utf-8-sig")
        summary = [
            {
                "feature": c,
                "label": c,
                "kind": "動態",
                "n": int(df_all[c].notna().sum()),
                "mean": round(float(df_all[c].mean()), 4),
                "std": round(float(df_all[c].std(ddof=1)), 4) if len(df_all) > 1 else 0.0,
                "min": round(float(df_all[c].min()), 4),
                "max": round(float(df_all[c].max()), 4),
            }
            for c in df_all.columns
            if c not in ("pid", "filename")
        ]
        return {
            "ok": True,
            "runMode": run_mode,
            "skippedCachedCount": len(existing_rows),
            "newlyProcessedCount": len(new_rows),
            "fileCount": len(rows),
            "featureCount": len(summary),
            "csvPath": str(csv_path),
            "csvRelPath": f"psychai_outputs/data/{csv_path.name}",
            "featureSummary": summary,
        }


class ElectrodermalAnalyzer(TabularSignalModalityAnalyzer):
    MODALITY_KEY = "eda"
    MODALITY_LABEL = "皮電反應 (EDA / GSR)"
    FILE_KEYWORDS = ("eda", "gsr", "skin", "conductance", "scl", "scr", "physio")
    COL_KEYWORDS = ("eda", "gsr", "scl", "scr", "conductance", "phasic", "tonic", "microsiemens")
    UNIT_LABEL = "Skin Conductance"


class EegBrainwaveAnalyzer(TabularSignalModalityAnalyzer):
    """EEG Brainwave & Spectral Feature Analyzer (inspired by MNE / ERP & Spectral Affective Computing).

    Supports CSV/TSV/JSON (wide multi-channel or long sensor-position format), MNE formats
    (.edf/.bdf/.fif/.set), and MATLAB (.mat) EEG recordings. Extracts Welch PSD band powers
    (Delta, Theta, Alpha, Beta, Gamma), Frontal Alpha Asymmetry (FAA), Theta/Beta ratio,
    Hjorth parameters (Activity, Mobility, Complexity), Spectral Entropy, and inter-channel correlation.
    """

    MODALITY_KEY = "eeg"
    MODALITY_LABEL = "腦電信號與頻譜 (EEG)"
    FILE_KEYWORDS = ("eeg", "erp", "brainwave", "muse", "emotiv", "openbci", "bdf", "edf")
    COL_KEYWORDS = (
        "eeg", "fp1", "fp2", "f3", "f4", "fcz", "cz", "pz", "o1", "o2", "af3", "af4",
        "alpha", "beta", "theta", "delta", "gamma", "sensor value", "sensor position",
    )
    UNIT_LABEL = "EEG (µV)"
    EEG_BANDS = (
        ("delta", 0.5, 4.0, "#6366f1"),
        ("theta", 4.0, 8.0, "#0891b2"),
        ("alpha", 8.0, 13.0, "#059669"),
        ("beta", 13.0, 30.0, "#d97706"),
        ("gamma", 30.0, 45.0, "#dc2626"),
    )

    def _discover_eeg_files(self) -> List[Path]:
        matched: List[Path] = []
        seen = set()
        for root in self.data_roots:
            files = [root] if root.is_file() else sorted(root.rglob("*"))
            for p in files:
                if not p.is_file() or self._is_excluded(p):
                    continue
                ext = p.suffix.lower()
                if ext in (".edf", ".bdf", ".fif", ".set", ".mat"):
                    rp = str(p.resolve())
                    if rp not in seen:
                        seen.add(rp)
                        matched.append(p)
        if matched:
            return matched
        return self._discover_matching_tables()

    @staticmethod
    def _load_eeg_matrix(path: Path) -> Tuple[np.ndarray, List[str], float]:
        """Return (channels_by_time_array, channel_names, sfreq_hz)."""
        ext = path.suffix.lower()
        if ext in (".edf", ".bdf", ".fif", ".set"):
            import mne
            mne.set_log_level("ERROR")
            if ext == ".edf":
                raw = mne.io.read_raw_edf(str(path), preload=True, verbose=False)
            elif ext == ".bdf":
                raw = mne.io.read_raw_bdf(str(path), preload=True, verbose=False)
            elif ext == ".set":
                raw = mne.io.read_raw_eeglab(str(path), preload=True, verbose=False)
            else:
                raw = mne.io.read_raw_fif(str(path), preload=True, verbose=False)
            data = raw.get_data() * 1e6  # V -> uV
            return data[:, : min(data.shape[1], 10000)], list(raw.ch_names), float(raw.info["sfreq"])

        if ext == ".mat":
            from scipy.io import loadmat
            mat = loadmat(str(path), squeeze_me=True, struct_as_record=False)
            if "EEG" in mat and hasattr(mat["EEG"], "data"):
                arr = np.asarray(mat["EEG"].data, dtype=float)
                if arr.ndim == 3:
                    arr = arr.mean(axis=2)  # ERP average across trials
                if arr.ndim == 1:
                    arr = arr[None, :]
                sf = float(getattr(mat["EEG"], "srate", 256.0) or 256.0)
                ch_names = [f"Ch{i+1}" for i in range(arr.shape[0])]
                return arr[:, : min(arr.shape[1], 10000)], ch_names, sf
            for k, v in mat.items():
                if not k.startswith("__") and isinstance(v, np.ndarray) and v.ndim >= 2:
                    arr = v.mean(axis=2) if v.ndim == 3 else v
                    arr = np.asarray(arr, dtype=float)
                    if arr.shape[0] > arr.shape[1]:
                        arr = arr.T
                    return arr[:, : min(arr.shape[1], 10000)], [f"Ch{i+1}" for i in range(arr.shape[0])], 256.0

        df = TabularSignalModalityAnalyzer._load_table(path)
        if df is None or df.empty:
            raise RuntimeError(f"無法讀取腦電資料檔：{path.name}")

        # Long format (UCI EEG Alcohol style: sensor position + sensor value)
        cols_map = {str(c).strip().lower(): c for c in df.columns}
        if "sensor position" in cols_map and "sensor value" in cols_map:
            pos_c, val_c = cols_map["sensor position"], cols_map["sensor value"]
            piv = df.pivot_table(index=df.groupby(pos_c).cumcount(), columns=pos_c, values=val_c, aggfunc="mean").dropna(axis=1, how="all")
            piv = piv.ffill().bfill().fillna(0.0)
            return piv.to_numpy(dtype=float).T, [str(c) for c in piv.columns], 256.0

        # Wide format: numeric channel columns
        skip = {"time", "timestamp", "sec", "ms", "sample", "index", "trial", "pid", "id", "subject_id", "label", "target", "cond"}
        num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and str(c).strip().lower() not in skip]
        if not num_cols:
            raise RuntimeError(f"腦電檔案 {path.name} 中找不到數值通道欄位。")
        mat = df[num_cols].ffill().bfill().fillna(0.0).to_numpy(dtype=float).T
        sfreq = 256.0
        for tc in ("time", "timestamp", "sec"):
            if tc in cols_map and pd.api.types.is_numeric_dtype(df[cols_map[tc]]):
                diffs = np.diff(df[cols_map[tc]].dropna().to_numpy(dtype=float))
                diffs = diffs[diffs > 0]
                if len(diffs) > 0:
                    dt = float(np.median(diffs))
                    if 0.0005 <= dt <= 0.1:
                        sfreq = round(1.0 / dt, 1)
                break
        return mat[:, : min(mat.shape[1], 10000)], [str(c) for c in num_cols], sfreq

    @classmethod
    def _compute_eeg_features(cls, mat: np.ndarray, ch_names: List[str], sfreq: float) -> Tuple[Dict[str, float], np.ndarray, np.ndarray]:
        import math
        from scipy.signal import welch

        n_ch, n_t = mat.shape
        nperseg = min(n_t, max(32, int(sfreq * 2)))
        freqs, psd = welch(mat, fs=sfreq, nperseg=nperseg, axis=1)
        mean_psd = np.mean(psd, axis=0)

        def _band_power(p_arr: np.ndarray, f_lo: float, f_hi: float) -> float:
            mask = (freqs >= f_lo) & (freqs <= f_hi)
            if not np.any(mask):
                return 0.0
            return float(np.trapz(p_arr[mask], freqs[mask]))

        total_p = max(_band_power(mean_psd, 0.5, 45.0), 1e-12)
        feats: Dict[str, float] = {}
        band_vals: Dict[str, float] = {}
        for bname, flo, fhi, _ in cls.EEG_BANDS:
            bp = _band_power(mean_psd, flo, fhi)
            band_vals[bname] = bp
            feats[f"eeg_{bname}_rel"] = round(bp / total_p, 4)

        feats["eeg_theta_beta_ratio"] = round(band_vals["theta"] / max(band_vals["beta"], 1e-12), 4)
        feats["eeg_alpha_theta_ratio"] = round(band_vals["alpha"] / max(band_vals["theta"], 1e-12), 4)

        # Frontal Alpha Asymmetry: log(right_alpha) - log(left_alpha)
        low_names = [c.strip().lower() for c in ch_names]
        faa = 0.0
        for left_c, right_c in (("f3", "f4"), ("fp1", "fp2"), ("af3", "af4"), ("f7", "f8")):
            if left_c in low_names and right_c in low_names:
                li, ri = low_names.index(left_c), low_names.index(right_c)
                pa_l = max(_band_power(psd[li], 8.0, 13.0), 1e-12)
                pa_r = max(_band_power(psd[ri], 8.0, 13.0), 1e-12)
                faa = float(math.log(pa_r) - math.log(pa_l))
                break
        feats["eeg_frontal_alpha_asymmetry"] = round(faa, 4)

        # Hjorth parameters & time-domain stats
        sig = np.mean(mat, axis=0)
        d1 = np.diff(sig)
        d2 = np.diff(d1)
        var0 = float(np.var(sig))
        var1 = float(np.var(d1)) if len(d1) > 1 else 0.0
        var2 = float(np.var(d2)) if len(d2) > 1 else 0.0
        mob = math.sqrt(var1 / max(var0, 1e-12))
        comp = math.sqrt(var2 / max(var1, 1e-12)) / max(mob, 1e-12) if var1 > 1e-12 else 0.0
        feats["eeg_rms_uv"] = round(float(np.sqrt(np.mean(sig ** 2))), 4)
        feats["eeg_peak_to_peak"] = round(float(np.max(sig) - np.min(sig)), 4)
        feats["eeg_hjorth_activity"] = round(var0, 4)
        feats["eeg_hjorth_mobility"] = round(mob, 4)
        feats["eeg_hjorth_complexity"] = round(comp, 4)

        # Spectral entropy
        p_norm = mean_psd / max(float(np.sum(mean_psd)), 1e-12)
        p_norm = p_norm[p_norm > 0]
        feats["eeg_spectral_entropy"] = round(float(-np.sum(p_norm * np.log2(p_norm))), 4)

        # Inter-channel mean correlation (functional connectivity proxy)
        if n_ch >= 2:
            cmat = np.corrcoef(mat)
            iu = np.triu_indices(n_ch, k=1)
            vals = cmat[iu]
            vals = vals[np.isfinite(vals)]
            feats["eeg_mean_channel_corr"] = round(float(np.mean(np.abs(vals))) if len(vals) else 0.0, 4)
        else:
            feats["eeg_mean_channel_corr"] = 0.0

        return feats, freqs, mean_psd

    # Standard International 10-20 2D scalp coordinates (unit circle, +y = nose, +x = right)
    STD_1020_2D = {
        "fp1": (-0.31, 0.85), "fp2": (0.31, 0.85), "fpz": (0.00, 0.90),
        "af3": (-0.34, 0.68), "af4": (0.34, 0.68),
        "f7":  (-0.78, 0.45), "f3":  (-0.39, 0.45), "fz":  (0.00, 0.45),
        "f4":  (0.39, 0.45),  "f8":  (0.78, 0.45),
        "fc5": (-0.65, 0.22), "fc1": (-0.22, 0.22), "fcz": (0.00, 0.22),
        "fc2": (0.22, 0.22),  "fc6": (0.65, 0.22),
        "t7":  (-0.90, 0.00), "t3":  (-0.90, 0.00), "c3":  (-0.45, 0.00),
        "cz":  (0.00, 0.00),  "c4":  (0.45, 0.00),  "t8":  (0.90, 0.00), "t4": (0.90, 0.00),
        "cp5": (-0.65, -0.22), "cp1": (-0.22, -0.22), "cp2": (0.22, -0.22), "cp6": (0.65, -0.22),
        "p7":  (-0.78, -0.45), "t5": (-0.78, -0.45), "p3": (-0.39, -0.45), "pz": (0.00, -0.45),
        "p4":  (0.39, -0.45),  "p8": (0.78, -0.45),  "t6": (0.78, -0.45),
        "po3": (-0.34, -0.68), "po4": (0.34, -0.68),
        "o1":  (-0.31, -0.85), "oz": (0.00, -0.90), "o2": (0.31, -0.85),
    }

    @classmethod
    def _resolve_electrode_xy(cls, ch_names: List[str]) -> Tuple[np.ndarray, np.ndarray]:
        xs, ys = [], []
        n = max(1, len(ch_names))
        for idx, name in enumerate(ch_names):
            key = str(name or "").strip().lower().replace("eeg", "").replace("-", "").replace("_", "").strip()
            if key in cls.STD_1020_2D:
                x, y = cls.STD_1020_2D[key]
            else:
                ang = 2.0 * math.pi * idx / n + math.pi / 4.0
                x, y = 0.62 * math.cos(ang), 0.62 * math.sin(ang)
            xs.append(x)
            ys.append(y)
        return np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)

    def generate_visual_demo(self, sample_path: Optional[str] = None) -> Dict[str, Any]:
        files = self._discover_eeg_files()
        if not files:
            raise RuntimeError(
                "在階段 3 資料中找不到腦電（EEG）檔案（支援 .edf/.bdf/.fif/.set/.mat 或含 eeg/Fp1/F3/F4/alpha/beta 欄位之 CSV）。"
            )
        target = files[0]
        if sample_path:
            sp = Path(sample_path)
            if sp.exists():
                target = sp
        mat, ch_names, sfreq = self._load_eeg_matrix(target)
        feats, freqs, mean_psd = self._compute_eeg_features(mat, ch_names, sfreq)

        # Per-channel band relative power (Theta, Alpha, Beta) for MNE-style top-down brain scalp maps
        from scipy.signal import welch
        from psychai.visualization.figure_engine import PsychAIFigureEngine

        nperseg = min(mat.shape[1], max(32, int(sfreq * 2)))
        f_ch, psd_ch = welch(mat, fs=sfreq, nperseg=nperseg, axis=1)
        m_tot = (f_ch >= 0.5) & (f_ch <= 45.0)
        band_specs_topo = [
            ("Theta (4–8 Hz)", 4.0, 8.0),
            ("Alpha (8–13 Hz)", 8.0, 13.0),
            ("Beta (13–30 Hz)", 13.0, 30.0),
        ]
        topo_maps: List[Tuple[str, np.ndarray]] = []
        for b_lbl, f_lo, f_hi in band_specs_topo:
            m_b = (f_ch >= f_lo) & (f_ch <= f_hi)
            vals_b = []
            for ci in range(mat.shape[0]):
                tot_p = float(np.trapz(psd_ch[ci, m_tot], f_ch[m_tot])) if np.any(m_tot) else 1.0
                b_p = float(np.trapz(psd_ch[ci, m_b], f_ch[m_b])) if np.any(m_b) else 0.0
                vals_b.append(100.0 * b_p / max(tot_p, 1e-12))
            arr_b = np.asarray(vals_b, dtype=float)
            if np.std(arr_b) < 1e-6:
                arr_b = np.sqrt(np.mean(mat ** 2, axis=1))
            topo_maps.append((b_lbl, arr_b))

        ex, ey = self._resolve_electrode_xy(ch_names)

        # ── Figure 1: Top-Down Multi-Band Brain Scalp Topomaps + Multi-Channel Waveform (MNE [5.1] style) ──
        fig = plt.figure(figsize=(12.6, 8.6), dpi=240)
        gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.15], hspace=0.34, wspace=0.22)
        ax_wave = fig.add_subplot(gs[0, :2])
        ax_psd = fig.add_subplot(gs[0, 2])

        # Top-left: Multi-channel EEG waveform
        n_show = min(mat.shape[1], int(sfreq * 4))
        t_axis = np.arange(n_show) / max(sfreq, 1.0)
        pal = ["#2563eb", "#059669", "#7c3aed", "#d97706", "#dc2626", "#0891b2"]
        for ci in range(min(6, mat.shape[0])):
            sig = mat[ci, :n_show]
            sig_z = (sig - np.mean(sig)) / max(float(np.std(sig)), 1e-6)
            ax_wave.plot(t_axis, sig_z + ci * 2.8, color=pal[ci % len(pal)], linewidth=1.1, label=ch_names[ci][:10])
        ax_wave.set_xlabel("Time (sec)", fontsize=9.2, fontweight="bold")
        ax_wave.set_ylabel("Channels (Z + offset)", fontsize=9.2, fontweight="bold")
        ax_wave.set_title(f"A. Multi-Channel EEG Waveform ({target.name}, fs={sfreq:.0f} Hz)", fontsize=10.2, fontweight="bold", loc="left")
        ax_wave.legend(frameon=False, fontsize=7.8, ncol=3, loc="upper right")
        ax_wave.spines[["top", "right"]].set_visible(False)

        # Top-right: Welch 5-band relative power
        band_names = [b[0].capitalize() for b in self.EEG_BANDS]
        band_pcts = [feats[f"eeg_{b[0]}_rel"] * 100.0 for b in self.EEG_BANDS]
        band_cols = [b[3] for b in self.EEG_BANDS]
        bars = ax_psd.bar(band_names, band_pcts, color=band_cols, alpha=0.9, edgecolor="#1e293b", linewidth=0.7)
        for bar, pct in zip(bars, band_pcts):
            ax_psd.text(bar.get_x() + bar.get_width() / 2.0, pct + 1.0, f"{pct:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
        ax_psd.set_ylabel("Relative Power (%)", fontsize=9.0, fontweight="bold")
        ax_psd.set_ylim(0, max(band_pcts + [20.0]) * 1.20)
        ax_psd.set_title(f"B. Welch Band Power ({mat.shape[0]} ch)", fontsize=10.2, fontweight="bold", loc="left")
        ax_psd.tick_params(axis="x", labelsize=8.2)
        ax_psd.spines[["top", "right"]].set_visible(False)

        # Bottom row: 3 Top-Down Scalp Topographic Brain Maps (Theta, Alpha, Beta)
        gx = np.linspace(-1.02, 1.02, 160)
        gy = np.linspace(-1.02, 1.02, 160)
        GX, GY = np.meshgrid(gx, gy)
        d2 = (GX[:, :, None] - ex[None, None, :]) ** 2 + (GY[:, :, None] - ey[None, None, :]) ** 2
        w_idw = np.exp(-d2 / (2.0 * 0.36 ** 2)) + 1e-6
        w_sum = np.sum(w_idw, axis=2)
        mask_head = (GX ** 2 + GY ** 2) > 1.0
        theta_c = np.linspace(0, 2 * np.pi, 240)
        ear_t = np.linspace(-0.22, 0.22, 40)

        for t_idx, (b_lbl, vals_b) in enumerate(topo_maps):
            ax_t = fig.add_subplot(gs[1, t_idx])
            GZ = np.sum(w_idw * vals_b[None, None, :], axis=2) / w_sum
            GZ_masked = np.ma.array(GZ, mask=mask_head)
            vmin, vmax = float(vals_b.min()), float(vals_b.max())
            if vmax - vmin < 1e-6:
                vmin, vmax = vmin - 1.0, vmax + 1.0
            cf = ax_t.contourf(GX, GY, GZ_masked, levels=24, cmap="RdBu_r", vmin=vmin, vmax=vmax)
            ax_t.contour(GX, GY, GZ_masked, levels=6, colors="#1e293b", linewidths=0.5, alpha=0.45)
            # Head circle, nose triangle, left/right ears
            ax_t.plot(np.cos(theta_c), np.sin(theta_c), color="#0f172a", linewidth=2.0)
            ax_t.plot([-0.14, 0.0, 0.14], [0.99, 1.15, 0.99], color="#0f172a", linewidth=2.0)
            ax_t.plot(-1.0 - 0.08 * np.cos(ear_t * np.pi / 0.44), ear_t, color="#0f172a", linewidth=1.8)
            ax_t.plot(1.0 + 0.08 * np.cos(ear_t * np.pi / 0.44), ear_t, color="#0f172a", linewidth=1.8)
            ax_t.scatter(ex, ey, c="#0f172a", s=34, edgecolors="white", linewidths=1.1, zorder=5)
            if len(ch_names) <= 20:
                for xi, yi, nm in zip(ex, ey, ch_names):
                    ax_t.text(
                        xi, yi - 0.085, nm[:6], ha="center", va="top", fontsize=7.6, fontweight="bold", color="#0f172a",
                        bbox=dict(boxstyle="round,pad=0.10", facecolor="white", edgecolor="none", alpha=0.72), zorder=6,
                    )
            cb = fig.colorbar(cf, ax=ax_t, fraction=0.045, pad=0.02)
            cb.ax.tick_params(labelsize=7.5)
            cb.set_label("Power (%)", fontsize=7.8)
            ax_t.set_xlim(-1.20, 1.20)
            ax_t.set_ylim(-1.12, 1.22)
            ax_t.set_aspect("equal")
            ax_t.axis("off")
            panel_letter = chr(ord("C") + t_idx)
            ax_t.set_title(f"{panel_letter}. Topomap · {b_lbl}", fontsize=9.6, fontweight="bold")

        out_png = self.fig_dir / "eeg_demo_spectral.png"
        # Keep topomap figure as crisp 240-DPI static PNG (contourf + scalp outline)
        PsychAIFigureEngine.save_figure(fig, out_png, dpi=240, interactive=False)

        # ── Figure 1B: Synchronized Animated GIF (Playhead on Panel A + Dynamic Band Bars B + Time-Varying Topomaps C/D/E) ──
        out_gif = self.fig_dir / "eeg_demo_spectral_anim.gif"
        display_img = out_png
        try:
            import imageio.v2 as imageio

            n_frames = 18
            win_n = min(n_show, max(32, int(sfreq * 1.0)))
            if n_show >= 32:
                max_start = max(0, n_show - win_n)
                starts = np.linspace(0, max_start, n_frames, dtype=int) if max_start > 0 else np.zeros(n_frames, dtype=int)
                # Precompute per-frame (Theta, Alpha, Beta) scalp maps & 5-band mean power
                frame_topos: List[List[np.ndarray]] = []
                frame_5bands: List[List[float]] = []
                frame_times: List[Tuple[float, float, float]] = []

                gx_a = np.linspace(-1.02, 1.02, 110)
                gy_a = np.linspace(-1.02, 1.02, 110)
                GX_a, GY_a = np.meshgrid(gx_a, gy_a)
                d2_a = (GX_a[:, :, None] - ex[None, None, :]) ** 2 + (GY_a[:, :, None] - ey[None, None, :]) ** 2
                w_idw_a = np.exp(-d2_a / (2.0 * 0.36 ** 2)) + 1e-6
                w_sum_a = np.sum(w_idw_a, axis=2)
                mask_head_a = (GX_a ** 2 + GY_a ** 2) > 1.0

                all_band_vals: List[List[np.ndarray]] = [[], [], []]
                for st_i in starts:
                    seg = mat[:, st_i : st_i + win_n]
                    nper_s = min(seg.shape[1], max(16, int(sfreq)))
                    f_s, psd_s = welch(seg, fs=sfreq, nperseg=nper_s, axis=1)
                    m_tot_s = (f_s >= 0.5) & (f_s <= 45.0)
                    mean_psd_s = np.mean(psd_s, axis=0)
                    tot_mean_s = float(np.trapz(mean_psd_s[m_tot_s], f_s[m_tot_s])) if np.any(m_tot_s) else 1.0
                    b5 = []
                    for _, flo5, fhi5, _ in self.EEG_BANDS:
                        m5 = (f_s >= flo5) & (f_s <= fhi5)
                        bp5 = float(np.trapz(mean_psd_s[m5], f_s[m5])) if np.any(m5) else 0.0
                        b5.append(100.0 * bp5 / max(tot_mean_s, 1e-12))
                    frame_5bands.append(b5)

                    cur_topos = []
                    for bi, (_, f_lo, f_hi) in enumerate(band_specs_topo):
                        m_b = (f_s >= f_lo) & (f_s <= f_hi)
                        vals_b = []
                        for ci in range(seg.shape[0]):
                            tp_c = float(np.trapz(psd_s[ci, m_tot_s], f_s[m_tot_s])) if np.any(m_tot_s) else 1.0
                            bp_c = float(np.trapz(psd_s[ci, m_b], f_s[m_b])) if np.any(m_b) else 0.0
                            vals_b.append(100.0 * bp_c / max(tp_c, 1e-12))
                        arr_b = np.asarray(vals_b, dtype=float)
                        if np.std(arr_b) < 1e-6:
                            arr_b = np.sqrt(np.mean(seg ** 2, axis=1))
                        all_band_vals[bi].append(arr_b)
                        gz = np.sum(w_idw_a * arr_b[None, None, :], axis=2) / w_sum_a
                        cur_topos.append(gz)
                    frame_topos.append(cur_topos)
                    t_lo = float(st_i) / max(sfreq, 1.0)
                    t_hi = float(st_i + win_n) / max(sfreq, 1.0)
                    frame_times.append((t_lo, 0.5 * (t_lo + t_hi), t_hi))

                # Lock consistent global vmin/vmax per band across all frames
                band_vlims: List[Tuple[float, float]] = []
                for bi in range(3):
                    cat_v = np.concatenate(all_band_vals[bi])
                    lo_v, hi_v = float(np.percentile(cat_v, 3)), float(np.percentile(cat_v, 97))
                    if hi_v - lo_v < 1e-4:
                        lo_v, hi_v = float(cat_v.min()) - 1.0, float(cat_v.max()) + 1.0
                    band_vlims.append((lo_v, hi_v))

                t_total = float(n_show) / max(sfreq, 1.0)
                max_b5 = max([max(b5) for b5 in frame_5bands] + [20.0]) * 1.22
                gif_frames: List[np.ndarray] = []

                for fi in range(n_frames):
                    t_lo, t_mid, t_hi = frame_times[fi]
                    fa = plt.figure(figsize=(10.8, 7.2), dpi=112)
                    gsa = fa.add_gridspec(2, 3, height_ratios=[1.0, 1.15], hspace=0.35, wspace=0.22)
                    ax_wa = fa.add_subplot(gsa[0, :2])
                    ax_pa = fa.add_subplot(gsa[0, 2])

                    for ci in range(min(6, mat.shape[0])):
                        sig = mat[ci, :n_show]
                        sig_z = (sig - np.mean(sig)) / max(float(np.std(sig)), 1e-6)
                        ax_wa.plot(t_axis, sig_z + ci * 2.8, color=pal[ci % len(pal)], linewidth=1.0, label=ch_names[ci][:10])
                    ax_wa.axvspan(t_lo, t_hi, color="#fecdd3", alpha=0.40, zorder=1)
                    ax_wa.axvline(t_mid, color="#e11d48", linewidth=2.2, zorder=5)
                    ax_wa.set_xlabel("Time (sec)", fontsize=8.8, fontweight="bold")
                    ax_wa.set_ylabel("Channels (Z + offset)", fontsize=8.8, fontweight="bold")
                    ax_wa.set_title(
                        f"A. Multi-Channel EEG Waveform  (t = {t_mid:.2f}s / {t_total:.2f}s)",
                        fontsize=9.8,
                        fontweight="bold",
                        loc="left",
                    )
                    ax_wa.legend(frameon=False, fontsize=7.4, ncol=3, loc="upper right")
                    ax_wa.spines[["top", "right"]].set_visible(False)

                    b5_cur = frame_5bands[fi]
                    bars_a = ax_pa.bar(band_names, b5_cur, color=band_cols, alpha=0.90, edgecolor="#1e293b", linewidth=0.7)
                    for bar_i, pct_i in zip(bars_a, b5_cur):
                        ax_pa.text(bar_i.get_x() + bar_i.get_width() / 2.0, pct_i + 0.8, f"{pct_i:.1f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
                    ax_pa.set_ylabel("Window Power (%)", fontsize=8.6, fontweight="bold")
                    ax_pa.set_ylim(0, max_b5)
                    ax_pa.set_title(f"B. Instant Band Power (t={t_mid:.2f}s)", fontsize=9.8, fontweight="bold", loc="left")
                    ax_pa.tick_params(axis="x", labelsize=8.0)
                    ax_pa.spines[["top", "right"]].set_visible(False)

                    for t_idx, (b_lbl, _) in enumerate(topo_maps):
                        ax_ta = fa.add_subplot(gsa[1, t_idx])
                        gz_m = np.ma.array(frame_topos[fi][t_idx], mask=mask_head_a)
                        vmin_b, vmax_b = band_vlims[t_idx]
                        levels_b = np.linspace(vmin_b, vmax_b, 20)
                        cf_a = ax_ta.contourf(GX_a, GY_a, gz_m, levels=levels_b, cmap="RdBu_r", extend="both")
                        ax_ta.contour(GX_a, GY_a, gz_m, levels=6, colors="#1e293b", linewidths=0.45, alpha=0.42)
                        ax_ta.plot(np.cos(theta_c), np.sin(theta_c), color="#0f172a", linewidth=1.8)
                        ax_ta.plot([-0.14, 0.0, 0.14], [0.99, 1.15, 0.99], color="#0f172a", linewidth=1.8)
                        ax_ta.plot(-1.0 - 0.08 * np.cos(ear_t * np.pi / 0.44), ear_t, color="#0f172a", linewidth=1.6)
                        ax_ta.plot(1.0 + 0.08 * np.cos(ear_t * np.pi / 0.44), ear_t, color="#0f172a", linewidth=1.6)
                        ax_ta.scatter(ex, ey, c="#0f172a", s=28, edgecolors="white", linewidths=0.9, zorder=5)
                        if len(ch_names) <= 20:
                            for xi, yi, nm in zip(ex, ey, ch_names):
                                ax_ta.text(
                                    xi, yi - 0.09, nm[:6], ha="center", va="top", fontsize=7.0, fontweight="bold", color="#0f172a",
                                    bbox=dict(boxstyle="round,pad=0.08", facecolor="white", edgecolor="none", alpha=0.72), zorder=6,
                                )
                        cb_a = fa.colorbar(cf_a, ax=ax_ta, fraction=0.045, pad=0.02)
                        cb_a.ax.tick_params(labelsize=7.0)
                        cb_a.set_label("Power (%)", fontsize=7.2)
                        ax_ta.set_xlim(-1.20, 1.20)
                        ax_ta.set_ylim(-1.12, 1.22)
                        ax_ta.set_aspect("equal")
                        ax_ta.axis("off")
                        panel_letter = chr(ord("C") + t_idx)
                        ax_ta.set_title(f"{panel_letter}. Topomap · {b_lbl}", fontsize=9.2, fontweight="bold")

                    fa.canvas.draw()
                    buf = np.asarray(fa.canvas.buffer_rgba())[:, :, :3].copy()
                    gif_frames.append(buf)
                    plt.close(fa)

                if gif_frames:
                    imageio.mimsave(str(out_gif), gif_frames, duration=0.24, loop=0)
                    display_img = out_gif
        except Exception:
            display_img = out_png

        # ── Figure 2: Interactive 360° 3D EEG Surface Waveform (Course [5.2] eeg_alcohol style) ──
        n_ch_surf = min(mat.shape[0], 32)
        n_t_raw = min(mat.shape[1], max(64, int(sfreq * 3)))
        t_step = max(1, n_t_raw // 120)
        Z_surf = mat[:n_ch_surf, :n_t_raw:t_step].astype(float)
        # Ensure at least 2 rows for a 3D surface if single-channel CSV
        ch_surf_names = [str(c)[:10] for c in ch_names[:n_ch_surf]]
        if Z_surf.shape[0] == 1:
            Z_surf = np.vstack([Z_surf, Z_surf * 0.96])
            ch_surf_names = [ch_surf_names[0], f"{ch_surf_names[0]} (ref)"]
        t_surf = np.round(np.arange(Z_surf.shape[1]) * t_step / max(sfreq, 1.0), 3)
        y_idx = list(range(len(ch_surf_names)))

        # Crisp Matplotlib 3D surface PNG fallback
        fig3d = plt.figure(figsize=(10.2, 5.2), dpi=220)
        ax3d = fig3d.add_subplot(111, projection="3d")
        TT, CC = np.meshgrid(t_surf, np.arange(len(ch_surf_names)))
        surf = ax3d.plot_surface(TT, CC, Z_surf, cmap="RdBu_r", linewidth=0, antialiased=True, alpha=0.92)
        ax3d.set_xlabel("Time (sec)", fontsize=9.0, fontweight="bold")
        ax3d.set_ylabel("EEG Channel", fontsize=9.0, fontweight="bold")
        ax3d.set_zlabel("Amplitude (µV)", fontsize=9.0, fontweight="bold")
        ax3d.set_yticks(y_idx[:: max(1, len(y_idx) // 8)])
        ax3d.set_yticklabels(ch_surf_names[:: max(1, len(ch_surf_names) // 8)], fontsize=7.5)
        ax3d.view_init(elev=32, azim=-55)
        ax3d.set_title(f"3D EEG Spatiotemporal Surface Waveform ({target.name})", fontsize=10.5, fontweight="bold")
        fig3d.colorbar(surf, ax=ax3d, shrink=0.58, pad=0.08, label="Amplitude (µV)")
        plt.tight_layout()
        out_3d_png = self.fig_dir / "eeg_demo_3d_surface.png"
        PsychAIFigureEngine.save_figure(fig3d, out_3d_png, dpi=220, interactive=False)

        # Native offline Plotly go.Surface JSON sidecar (drag 360°, zoom, floor heatmap contour)
        try:
            import json as _json
            import plotly.graph_objects as go

            pfig_3d = go.Figure(
                data=[
                    go.Surface(
                        z=np.round(Z_surf, 3).tolist(),
                        x=t_surf.tolist(),
                        y=y_idx,
                        colorscale="Bluered",
                        colorbar=dict(title="µV", len=0.75),
                        contours=dict(
                            z=dict(show=True, usecolormap=True, highlightcolor="#0f172a", project_z=True)
                        ),
                        hovertemplate="Time: %{x:.3f}s<br>ChannelIdx: %{y}<br>Amplitude: %{z:.2f} µV<extra></extra>",
                    )
                ]
            )
            pfig_3d.update_layout(
                template="plotly_white",
                title=dict(text=f"Interactive 3D EEG Surface Waveform & Floor Heatmap ({target.name})", x=0.02, font=dict(size=13)),
                height=440,
                margin=dict(l=16, r=16, t=44, b=16),
                scene=dict(
                    xaxis=dict(title="Time (sec)", showbackground=True, backgroundcolor="rgba(241,245,249,0.65)", gridcolor="#cbd5e1"),
                    yaxis=dict(
                        title="EEG Channel",
                        tickvals=y_idx,
                        ticktext=ch_surf_names,
                        showbackground=True,
                        backgroundcolor="rgba(241,245,249,0.65)",
                        gridcolor="#cbd5e1",
                    ),
                    zaxis=dict(title="Amplitude (µV)", showbackground=True, backgroundcolor="rgba(241,245,249,0.65)", gridcolor="#cbd5e1"),
                    camera=dict(eye=dict(x=1.65, y=-1.55, z=1.15)),
                ),
            )
            sidecar_3d = PsychAIFigureEngine.plotly_sidecar_path(out_3d_png)
            sidecar_3d.write_text(_json.dumps(pfig_3d.to_plotly_json(), ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        except Exception:
            pass

        from urllib.parse import quote
        return {
            "ok": True,
            "sampleFile": target.name,
            "sampleName": target.name,
            "samplePath": str(target),
            "sampleOptions": [{"path": str(f), "label": f.name} for f in files[:80]],
            "imageUrl": f"/api/fs/image?path={quote(str(display_img.resolve()), safe='')}",
            "staticImageUrl": f"/api/fs/image?path={quote(str(out_png.resolve()), safe='')}",
            "surface3dImageUrl": f"/api/fs/image?path={quote(str(out_3d_png.resolve()), safe='')}",
            "caption": f"腦電多通道波形（含移動時間遊標）、動態 5 頻段功率譜、Theta/Alpha/Beta 三頻段隨時間變化頭頂俯視腦地形圖 (C/D/E Topomap 動畫) 與互動 3D 時空波形曲面圖｜Theta/Beta = {feats['eeg_theta_beta_ratio']}｜FAA = {feats['eeg_frontal_alpha_asymmetry']}",
            "quickMetrics": {
                "alpha_rel": feats["eeg_alpha_rel"],
                "beta_rel": feats["eeg_beta_rel"],
                "theta_beta": feats["eeg_theta_beta_ratio"],
                "faa": feats["eeg_frontal_alpha_asymmetry"],
                "spectral_entropy": feats["eeg_spectral_entropy"],
            },
        }

    def extract_all_features(
        self,
        run_mode: str = "full",
        max_samples: Optional[int] = None,
        pilot_max: int = 3,
    ) -> Dict[str, Any]:
        files = self._discover_eeg_files()
        if not files:
            raise RuntimeError("在階段 3 資料中找不到腦電（EEG）檔案。")
        limit = max_samples if max_samples is not None else (max(1, pilot_max) if run_mode == "pilot" else None)
        target_files = files[: max(1, int(limit))] if limit is not None else files
        rows = []
        for idx, fp in enumerate(target_files):
            try:
                mat, ch_names, sfreq = self._load_eeg_matrix(fp)
                feats, _, _ = self._compute_eeg_features(mat, ch_names, sfreq)
                pid_val = fp.stem.split("_")[0] if "_" in fp.stem else (fp.stem or f"S{idx + 1:02d}")
                rec = {"pid": pid_val, "filename": fp.name, "n_channels": int(mat.shape[0]), "sfreq_hz": float(sfreq)}
                rec.update(feats)
                rows.append(rec)
            except Exception:
                continue
        if not rows:
            raise RuntimeError("未能從腦電資料檔成功提取有效頻譜與時域特徵。")
        df_all = pd.DataFrame(rows)
        csv_path = self.data_dir / "eeg_features.csv"
        df_all.to_csv(csv_path, index=False, encoding="utf-8-sig")
        summary = [
            {
                "feature": c,
                "label": c,
                "kind": "EEG頻譜/時域",
                "n": int(df_all[c].notna().sum()),
                "mean": round(float(df_all[c].mean()), 4),
                "std": round(float(df_all[c].std(ddof=1)), 4) if len(df_all) > 1 else 0.0,
                "min": round(float(df_all[c].min()), 4),
                "max": round(float(df_all[c].max()), 4),
            }
            for c in df_all.columns
            if c not in ("pid", "filename")
        ]
        return {
            "ok": True,
            "runMode": run_mode,
            "fileCount": len(rows),
            "featureCount": len(summary),
            "csvPath": str(csv_path),
            "csvRelPath": f"psychai_outputs/data/{csv_path.name}",
            "featureSummary": summary,
        }


class MicroExpressionAnalyzer(TabularSignalModalityAnalyzer):
    """Micro-Expression Spotting & Optical-Flow Strain Analyzer (40–500 ms transient facial movements).

    Implements dense Farneback optical flow + optical strain across three canonical FACS
    micro-expression regions (Upper Brow, Mid Eye/Cheek, Lower Mouth), detecting transient
    onset-apex-offset micro-expression bursts (<= 500 ms) from face videos or pre-extracted CSVs.
    """

    MODALITY_KEY = "micro_expression"
    MODALITY_LABEL = "微表情識別 (Micro-Expression · Optical Strain & Onset-Apex-Offset)"
    FILE_KEYWORDS = ("micro", "micro_exp", "microexpression", "casme", "samm", "apex", "strain")
    COL_KEYWORDS = ("micro", "strain", "apex", "onset", "offset", "optical_flow", "me_")
    UNIT_LABEL = "Optical Flow / Strain"

    def _discover_micro_videos(self) -> List[Path]:
        _, videos = self.discover_media_files()
        non_face = ("gait", "walk", "thermal", "infrared", "flir")
        explicit_roots = {str(r.resolve()).lower() for r in self.data_roots}

        def _skip(p: Path) -> bool:
            if any(any(k in er for k in non_face) for er in explicit_roots):
                return False
            return any(k in str(p).lower() for k in non_face)

        fv = [v for v in videos if not _skip(v)]
        return fv if fv else videos

    @staticmethod
    def _extract_face_crop_box(gray_frame: np.ndarray) -> Tuple[int, int, int, int]:
        """Locate primary frontal face bounding box (Haar cascade with clean center fallback)."""
        h, w = gray_frame.shape[:2]
        try:
            import cv2
            cascade_p = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
            if cascade_p.exists():
                det = cv2.CascadeClassifier(str(cascade_p))
                faces = det.detectMultiScale(gray_frame, scaleFactor=1.12, minNeighbors=4, minSize=(48, 48))
                if len(faces) > 0:
                    x, y, fw, fh = max(faces, key=lambda r: int(r[2]) * int(r[3]))
                    pad_x, pad_y = int(fw * 0.08), int(fh * 0.08)
                    x0 = max(0, int(x) - pad_x)
                    y0 = max(0, int(y) - pad_y)
                    x1 = min(w, int(x + fw) + pad_x)
                    y1 = min(h, int(y + fh) + pad_y)
                    if (x1 - x0) >= 40 and (y1 - y0) >= 40:
                        return x0, y0, x1, y1
        except Exception:
            pass
        # Clean centered upper-torso/face fallback
        x0, x1 = int(w * 0.22), int(w * 0.78)
        y0, y1 = int(h * 0.08), int(h * 0.84)
        return x0, y0, max(x0 + 40, x1), max(y0 + 40, y1)

    def _analyze_video_micro_expressions(
        self,
        video_path: Path,
        max_frames: int = 120,
    ) -> Dict[str, Any]:
        """Compute Farneback dense optical flow, optical strain, and <=500ms onset-apex-offset events."""
        import cv2

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"無法開啟影片檔案：{video_path.name}")
        try:
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
            if not (5.0 <= fps <= 240.0):
                fps = 25.0
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            # Keep high temporal resolution (~25-30 fps) to capture <=500ms micro-expressions
            step = max(1, int(round(fps / 25.0))) if fps > 35.0 else 1
            if total_frames > 0 and (total_frames // step) > max_frames:
                # Focus on the densest contiguous window (up to ~4.8s at 25fps) so dt stays <=40ms
                start_f = max(0, (total_frames - max_frames * step) // 4)
                cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)
            else:
                start_f = 0

            raw_rgb: List[np.ndarray] = []
            gray_rois: List[np.ndarray] = []
            frame_times: List[float] = []
            crop_box: Optional[Tuple[int, int, int, int]] = None
            idx = 0
            while len(gray_rois) < max_frames:
                ok, bgr = cap.read()
                if not ok or bgr is None:
                    break
                if idx % step == 0:
                    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
                    if crop_box is None:
                        crop_box = self._extract_face_crop_box(gray)
                    x0, y0, x1, y1 = crop_box
                    roi_g = cv2.resize(gray[y0:y1, x0:x1], (160, 160), interpolation=cv2.INTER_AREA)
                    roi_rgb = cv2.resize(cv2.cvtColor(bgr[y0:y1, x0:x1], cv2.COLOR_BGR2RGB), (160, 160), interpolation=cv2.INTER_AREA)
                    gray_rois.append(roi_g)
                    raw_rgb.append(roi_rgb)
                    frame_times.append(round((start_f + idx) / fps, 4))
                idx += 1
        finally:
            cap.release()

        if len(gray_rois) < 4:
            raise RuntimeError(f"影片 {video_path.name} 有效影格數不足（需至少 4 幀）以偵測微表情。")

        # Store higher-res 240x240 RGB frames for crisp face optical-flow GIF overlay + 160x160 gray for fast Farneback flow
        raw_rgb_hi: List[np.ndarray] = []
        cap2 = cv2.VideoCapture(str(video_path))
        try:
            if start_f > 0:
                cap2.set(cv2.CAP_PROP_POS_FRAMES, start_f)
            idx2 = 0
            while len(raw_rgb_hi) < len(gray_rois):
                ok2, bgr2 = cap2.read()
                if not ok2 or bgr2 is None:
                    break
                if idx2 % step == 0:
                    x0, y0, x1, y1 = crop_box
                    raw_rgb_hi.append(cv2.resize(cv2.cvtColor(bgr2[y0:y1, x0:x1], cv2.COLOR_BGR2RGB), (240, 240), interpolation=cv2.INTER_AREA))
                idx2 += 1
        finally:
            cap2.release()
        if len(raw_rgb_hi) < len(gray_rois):
            raw_rgb_hi = [cv2.resize(fr, (240, 240), interpolation=cv2.INTER_LINEAR) for fr in raw_rgb]

        dt_ms = (step / fps) * 1000.0
        n_pairs = len(gray_rois) - 1
        flow_mags = np.zeros(n_pairs, dtype=float)
        strain_vals = np.zeros(n_pairs, dtype=float)
        upper_vals = np.zeros(n_pairs, dtype=float)
        mid_vals = np.zeros(n_pairs, dtype=float)
        lower_vals = np.zeros(n_pairs, dtype=float)
        lr_asym = np.zeros(n_pairs, dtype=float)
        mag_maps: List[np.ndarray] = []
        flow_uvs: List[Tuple[np.ndarray, np.ndarray]] = []

        # Canonical FACS face bands inside 160x160 aligned face ROI:
        # Upper (Brow/Glabella): y in [18:62], Mid (Eye/Cheek): [62:106], Lower (Nose/Mouth): [106:148]
        for i in range(n_pairs):
            flow = cv2.calcOpticalFlowFarneback(
                gray_rois[i], gray_rois[i + 1], None,
                pyr_scale=0.5, levels=3, winsize=13, iterations=3, poly_n=5, poly_sigma=1.1, flags=0,
            )
            u = flow[:, :, 0]
            v = flow[:, :, 1]
            # Subtract median global head translation to isolate intrinsic facial muscle micro-motion
            u = u - np.median(u)
            v = v - np.median(v)
            mag = np.sqrt(u * u + v * v)
            du_dx = np.gradient(u, axis=1)
            du_dy = np.gradient(u, axis=0)
            dv_dx = np.gradient(v, axis=1)
            dv_dy = np.gradient(v, axis=0)
            strain = np.sqrt(du_dx ** 2 + dv_dy ** 2 + 0.5 * (du_dy + dv_dx) ** 2)

            flow_mags[i] = float(np.percentile(mag[18:148, 20:140], 90))
            strain_vals[i] = float(np.percentile(strain[18:148, 20:140], 90))
            upper_vals[i] = float(np.mean(mag[18:62, 24:136]))
            mid_vals[i] = float(np.mean(mag[62:106, 20:140]))
            lower_vals[i] = float(np.mean(mag[106:148, 28:132]))
            left_m = float(np.mean(mag[18:148, 20:80]))
            right_m = float(np.mean(mag[18:148, 80:140]))
            lr_asym[i] = abs(left_m - right_m) / max(left_m + right_m, 1e-6)
            mag_maps.append(mag)
            flow_uvs.append((u, v))

        # High-pass temporal baseline subtraction (~650 ms rolling median) to suppress slow macro-expressions (>500 ms)
        # and isolate ONLY ultra-brief (40–500 ms) transient micro-expression bursts!
        hp_win = max(5, int(round(650.0 / max(dt_ms, 10.0))))
        if hp_win % 2 == 0:
            hp_win += 1
        baseline_strain = pd.Series(strain_vals).rolling(window=min(hp_win, max(3, n_pairs)), center=True, min_periods=1).median().to_numpy(dtype=float)
        micro_signal = np.maximum(0.0, strain_vals - baseline_strain)

        mu = float(np.mean(flow_mags))
        sd = float(np.std(flow_mags))
        ms_mu = float(np.mean(micro_signal))
        ms_sd = float(np.std(micro_signal))
        thresh = ms_mu + 1.25 * max(ms_sd, 1e-5)
        above = micro_signal > thresh
        events: List[Dict[str, Any]] = []
        i = 0
        while i < n_pairs:
            if above[i]:
                j = i
                while j + 1 < n_pairs and above[j + 1]:
                    j += 1
                dur_ms = (j - i + 1) * dt_ms
                # Strict Ekman micro-expression temporal criterion: 40 ms <= duration <= 500 ms
                if 35.0 <= dur_ms <= 500.0:
                    apex_idx = i + int(np.argmax(micro_signal[i : j + 1]))
                    events.append({
                        "onset_idx": max(0, i - 1),
                        "apex_idx": apex_idx,
                        "offset_idx": min(n_pairs - 1, j + 1),
                        "duration_ms": round(dur_ms, 1),
                        "apex_flow": round(float(flow_mags[apex_idx]), 4),
                        "apex_strain": round(float(strain_vals[apex_idx]), 4),
                        "apex_micro": round(float(micro_signal[apex_idx]), 4),
                    })
                i = j + 1
            else:
                i += 1

        # Select sharpest transient <=500ms micro-expression burst
        if events:
            best_ev = max(events, key=lambda e: e["apex_micro"])
        else:
            ap = int(np.argmax(micro_signal))
            half_w = max(1, min(3, int(round(160.0 / max(dt_ms, 10.0)))))
            best_ev = {
                "onset_idx": max(0, ap - half_w),
                "apex_idx": ap,
                "offset_idx": min(n_pairs - 1, ap + half_w),
                "duration_ms": round(min(480.0, (2 * half_w + 1) * dt_ms), 1),
                "apex_flow": round(float(flow_mags[ap]), 4),
                "apex_strain": round(float(strain_vals[ap]), 4),
                "apex_micro": round(float(micro_signal[ap]), 4),
            }

        total_dur_sec = max(frame_times[-1] - frame_times[0], dt_ms / 1000.0)
        durs = [e["duration_ms"] for e in events] if events else [best_ev["duration_ms"]]
        ap_i = best_ev["apex_idx"]
        on_i = best_ev["onset_idx"]
        off_i = best_ev["offset_idx"]
        onset_vel = (micro_signal[ap_i] - micro_signal[on_i]) / max((ap_i - on_i) * dt_ms / 1000.0, 0.02)
        offset_vel = (micro_signal[ap_i] - micro_signal[off_i]) / max((off_i - ap_i) * dt_ms / 1000.0, 0.02)
        u_mean, m_mean, l_mean = float(np.mean(upper_vals)), float(np.mean(mid_vals)), float(np.mean(lower_vals))
        dom_idx = int(np.argmax([u_mean, m_mean, l_mean]))
        dom_label = ["Upper-Brow (AU1/2/4)", "Mid-Eye/Cheek (AU6/9)", "Lower-Mouth (AU12/15/20)"][dom_idx]

        feats = {
            "me_event_count": int(len(events)),
            "me_rate_per_min": round(float(len(events)) * 60.0 / max(total_dur_sec, 0.5), 3),
            "me_mean_duration_ms": round(float(np.mean(durs)), 2),
            "me_min_duration_ms": round(float(np.min(durs)), 2),
            "me_max_duration_ms": round(float(np.max(durs)), 2),
            "me_apex_flow_peak": round(float(best_ev["apex_flow"]), 4),
            "me_apex_strain_peak": round(float(best_ev["apex_strain"]), 4),
            "me_mean_flow_mag": round(mu, 4),
            "me_flow_std": round(sd, 4),
            "me_upper_brow_flow": round(u_mean, 4),
            "me_mid_eye_flow": round(m_mean, 4),
            "me_lower_mouth_flow": round(l_mean, 4),
            "me_upper_lower_ratio": round(u_mean / max(l_mean, 1e-5), 4),
            "me_left_right_asymmetry": round(float(np.mean(lr_asym)), 4),
            "me_onset_velocity": round(float(onset_vel), 4),
            "me_offset_velocity": round(float(offset_vel), 4),
            "me_suppression_index": round(float(offset_vel / max(abs(onset_vel) + 1e-4, 1e-4)), 4),
            "me_dominant_region_code": int(dom_idx),
        }
        return {
            "features": feats,
            "dominantRegion": dom_label,
            "events": events,
            "bestEvent": best_ev,
            "times": frame_times[1:],
            "flowMags": flow_mags,
            "strainVals": strain_vals,
            "microSignal": micro_signal,
            "upperVals": upper_vals,
            "midVals": mid_vals,
            "lowerVals": lower_vals,
            "thresh": thresh,
            "rawRgb": raw_rgb_hi,
            "magMaps": mag_maps,
            "flowUvs": flow_uvs,
            "fps": fps,
        }

    @staticmethod
    def _render_micro_flow_face_frame(
        rgb_240: np.ndarray,
        u_160: np.ndarray,
        v_160: np.ndarray,
        mag_160: np.ndarray,
        vmax: float,
        in_burst: bool,
        is_apex: bool,
        t_rel_ms: float,
        burst_dur_ms: float,
    ) -> np.ndarray:
        """Overlay live optical-flow heatmap + directional arrows + FACS ROI bands directly on a face frame."""
        import cv2

        h, w = rgb_240.shape[:2]
        frame = rgb_240.copy()
        mag_hi = cv2.resize(mag_160.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        u_hi = cv2.resize(u_160.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        v_hi = cv2.resize(v_160.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)

        # Blend optical-flow heatmap ONLY where motion exceeds noise floor so face remains crisp
        norm_m = np.clip(mag_hi / max(vmax, 0.35), 0.0, 1.0)
        heat_bgr = cv2.applyColorMap((norm_m * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
        heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)
        alpha_mask = np.clip((norm_m - 0.14) / 0.86, 0.0, 1.0)[:, :, None] * 0.52
        frame = np.clip(frame * (1.0 - alpha_mask) + heat_rgb * alpha_mask, 0, 255).astype(np.uint8)

        # Draw crisp optical-flow vector arrows on a 16-px grid across the face
        arrow_thresh = max(0.18, vmax * 0.16)
        scale_arrow = 6.5 / max(vmax, 0.6)
        for yy in range(26, h - 22, 16):
            for xx in range(26, w - 26, 16):
                m_val = float(mag_hi[yy, xx])
                if m_val < arrow_thresh:
                    continue
                dx = int(np.clip(u_hi[yy, xx] * scale_arrow * 3.2, -16, 16))
                dy = int(np.clip(v_hi[yy, xx] * scale_arrow * 3.2, -16, 16))
                if abs(dx) + abs(dy) < 2:
                    continue
                col = (244, 63, 94) if m_val > vmax * 0.65 else ((250, 204, 21) if m_val > vmax * 0.38 else (56, 189, 248))
                cv2.arrowedLine(frame, (xx, yy), (xx + dx, yy + dy), col, 1, cv2.LINE_AA, tipLength=0.35)

        # Subtle FACS ROI bands (scaled from 160->240, factor 1.5)
        for y0, y1, rcol in [(27, 93, (56, 189, 248)), (93, 159, (52, 211, 153)), (159, 222, (251, 191, 36))]:
            cv2.rectangle(frame, (30, y0), (210, y1), rcol, 1, cv2.LINE_AA)

        # Top status banner indicating exact transient micro-expression phase
        banner_col = (190, 18, 60) if is_apex else ((225, 29, 72) if in_burst else (15, 23, 42))
        cv2.rectangle(frame, (0, 0), (w, 26), banner_col, -1)
        status_txt = (
            f"APEX! Micro-Exp ({burst_dur_ms:.0f}ms) t={t_rel_ms:.0f}ms"
            if is_apex
            else (f"MICRO-EXP BURST ({burst_dur_ms:.0f}ms) t={t_rel_ms:.0f}ms" if in_burst else f"Optical Flow Live  t={t_rel_ms:.0f}ms")
        )
        cv2.putText(frame, status_txt, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)
        return frame

    @staticmethod
    def _render_micro_timeline_panel(
        height: int,
        width: int,
        times_ms: np.ndarray,
        micro_sig: np.ndarray,
        thresh: float,
        upper_v: np.ndarray,
        mid_v: np.ndarray,
        lower_v: np.ndarray,
        win_indices: List[int],
        cur_global_idx: int,
        best_ev: Dict[str, Any],
    ) -> np.ndarray:
        """Render synchronized live micro-expression spotting curve + regional flow meters (RGB)."""
        import cv2

        canvas = np.full((height, width, 3), 255, dtype=np.uint8)
        cv2.rectangle(canvas, (0, 0), (width, 26), (241, 245, 249), -1)
        cv2.line(canvas, (0, 26), (width, 26), (203, 213, 225), 1)
        cv2.putText(
            canvas,
            f"Macro-Filtered Micro-Strain (<=500ms) | Dur={best_ev['duration_ms']:.0f}ms",
            (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (15, 23, 42), 1, cv2.LINE_AA,
        )

        # Plot box
        x_l, x_r = 40, width - 14
        y_t, y_b = 42, height - 74
        pw, ph = max(x_r - x_l, 40), max(y_b - y_t, 40)

        seg_t = times_ms[win_indices]
        seg_s = micro_sig[win_indices]
        t0, t1 = float(seg_t[0]), max(float(seg_t[-1]), float(seg_t[0]) + 10.0)
        y_max = max(float(np.max(seg_s)) * 1.22, float(thresh) * 1.45, 0.2)

        def _tx(tv: float) -> int:
            return int(x_l + np.clip((tv - t0) / (t1 - t0), 0.0, 1.0) * pw)

        def _ty(sv: float) -> int:
            return int(y_b - np.clip(sv / y_max, 0.0, 1.0) * ph)

        # Shaded <=500ms micro-expression window [onset..offset]
        bx0 = _tx(float(times_ms[best_ev["onset_idx"]]))
        bx1 = _tx(float(times_ms[best_ev["offset_idx"]]))
        overlay = canvas.copy()
        cv2.rectangle(overlay, (bx0, y_t), (max(bx0 + 3, bx1), y_b), (254, 205, 211), -1)
        canvas = cv2.addWeighted(overlay, 0.55, canvas, 0.45, 0)

        # Threshold dashed line
        ty_th = _ty(thresh)
        for dx in range(x_l, x_r, 8):
            cv2.line(canvas, (dx, ty_th), (min(dx + 4, x_r), ty_th), (148, 163, 184), 1)
        cv2.line(canvas, (x_l, y_t), (x_l, y_b), (100, 116, 139), 1)
        cv2.line(canvas, (x_l, y_b), (x_r, y_b), (100, 116, 139), 1)

        # Full curve + Apex star
        pts = np.array([[_tx(float(tv)), _ty(float(sv))] for tv, sv in zip(seg_t, seg_s)], dtype=np.int32)
        if len(pts) >= 2:
            cv2.polylines(canvas, [pts], False, (37, 99, 235), 2, cv2.LINE_AA)
        ap_x = _tx(float(times_ms[best_ev["apex_idx"]]))
        ap_y = _ty(float(micro_sig[best_ev["apex_idx"]]))
        cv2.circle(canvas, (ap_x, ap_y), 5, (225, 29, 72), -1, cv2.LINE_AA)
        cv2.putText(canvas, "Apex", (min(x_r - 32, ap_x + 5), max(y_t + 10, ap_y - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (190, 18, 60), 1, cv2.LINE_AA)

        # Live playhead
        cur_x = _tx(float(times_ms[cur_global_idx]))
        cur_y = _ty(float(micro_sig[cur_global_idx]))
        cv2.line(canvas, (cur_x, y_t), (cur_x, y_b), (225, 29, 72), 2, cv2.LINE_AA)
        cv2.circle(canvas, (cur_x, cur_y), 4, (15, 23, 42), -1, cv2.LINE_AA)

        # Time axis labels
        cv2.putText(canvas, f"{t0:.0f}ms", (x_l, y_b + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (71, 85, 105), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"{t1:.0f}ms", (x_r - 40, y_b + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (71, 85, 105), 1, cv2.LINE_AA)

        # Live regional optical-flow meters (Brow / Eye-Cheek / Mouth)
        reg_max = max(float(np.max(upper_v[win_indices])), float(np.max(mid_v[win_indices])), float(np.max(lower_v[win_indices])), 0.2)
        bars_spec = [
            ("Brow (AU1/2/4)", float(upper_v[cur_global_idx]), (2, 132, 199)),
            ("Eye/Cheek", float(mid_v[cur_global_idx]), (5, 150, 105)),
            ("Mouth", float(lower_v[cur_global_idx]), (217, 119, 6)),
        ]
        by = y_b + 24
        for lbl_b, val_b, col_b in bars_spec:
            cv2.putText(canvas, lbl_b, (8, by + 9), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (30, 41, 59), 1, cv2.LINE_AA)
            bar_x0, bar_w = 108, width - 160
            cv2.rectangle(canvas, (bar_x0, by), (bar_x0 + bar_w, by + 10), (241, 245, 249), -1)
            fill_w = int(np.clip(val_b / reg_max, 0.0, 1.0) * bar_w)
            cv2.rectangle(canvas, (bar_x0, by), (bar_x0 + fill_w, by + 10), col_b, -1)
            cv2.putText(canvas, f"{val_b:.2f}", (bar_x0 + bar_w + 6, by + 9), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (51, 65, 85), 1, cv2.LINE_AA)
            by += 15
        return canvas

    def generate_visual_demo(self, sample_path: Optional[str] = None) -> Dict[str, Any]:
        if self._discover_matching_tables():
            return super().generate_visual_demo(sample_path=sample_path)
        videos = self._discover_micro_videos()
        if not videos:
            raise RuntimeError("在階段 3 資料中找不到可供微表情偵測的人臉影片檔（支援 .mp4/.avi/.mov/.mkv）或微表情特徵表。")
        target = videos[0]
        if sample_path and Path(sample_path).exists():
            target = Path(sample_path)

        import imageio.v2 as imageio

        res = self._analyze_video_micro_expressions(target)
        feats = res["features"]
        best = res["bestEvent"]
        raw_rgb = res["rawRgb"]
        mag_maps = res["magMaps"]
        flow_uvs = res["flowUvs"]
        t_arr = np.asarray(res["times"], dtype=float)
        t_rel_ms = (t_arr - (t_arr[0] if len(t_arr) else 0.0)) * 1000.0
        n_pairs = len(mag_maps)

        # Build a focused ~1.0–1.2s clip centered on the spotted <=500ms micro-expression apex
        ap = best["apex_idx"]
        win_lo = max(0, ap - 12)
        win_hi = min(n_pairs - 1, ap + 12)
        win_indices = list(range(win_lo, win_hi + 1))
        vmax_m = max(float(np.percentile(mag_maps[ap], 98)), 0.45)

        gif_frames: List[np.ndarray] = []
        for gi in win_indices:
            u_i, v_i = flow_uvs[gi]
            in_b = best["onset_idx"] <= gi <= best["offset_idx"]
            is_ap = abs(gi - ap) <= 1
            face_panel = self._render_micro_flow_face_frame(
                raw_rgb[min(gi, len(raw_rgb) - 1)],
                u_i, v_i, mag_maps[gi], vmax_m,
                in_burst=in_b, is_apex=is_ap,
                t_rel_ms=float(t_rel_ms[gi]),
                burst_dur_ms=float(best["duration_ms"]),
            )
            chart_panel = self._render_micro_timeline_panel(
                height=face_panel.shape[0],
                width=360,
                times_ms=t_rel_ms,
                micro_sig=res["microSignal"],
                thresh=res["thresh"],
                upper_v=res["upperVals"],
                mid_v=res["midVals"],
                lower_v=res["lowerVals"],
                win_indices=win_indices,
                cur_global_idx=gi,
                best_ev=best,
            )
            sep = np.full((face_panel.shape[0], 3, 3), 203, dtype=np.uint8)
            gif_frames.append(np.hstack([face_panel, sep, chart_panel]))

        out_gif = self.fig_dir / "micro_expression_demo.gif"
        imageio.mimsave(str(out_gif), gif_frames, fps=6.5, loop=0)

        from urllib.parse import quote
        return {
            "ok": True,
            "sampleFile": target.name,
            "sampleName": target.name,
            "samplePath": str(target),
            "sampleOptions": [{"path": str(v), "label": v.name} for v in videos[:80]],
            "totalFilesDetected": len(videos),
            "imageUrl": f"/api/fs/image?path={quote(str(out_gif.resolve()), safe='')}",
            "sampleMetrics": {
                "spotted_events": feats["me_event_count"],
                "burst_dur_ms": best["duration_ms"],
                "apex_strain": feats["me_apex_strain_peak"],
                "lr_asymmetry": feats["me_left_right_asymmetry"],
                "dominant_region": res["dominantRegion"],
            },
        }

    def extract_all_features(
        self,
        run_mode: str = "full",
        max_samples: Optional[int] = None,
        pilot_max: int = 3,
    ) -> Dict[str, Any]:
        limit = max_samples if max_samples is not None else (max(1, pilot_max) if run_mode == "pilot" else None)
        if self._discover_matching_tables():
            return super().extract_all_features(run_mode=run_mode, max_samples=limit)
        videos = self._discover_micro_videos()
        if not videos:
            raise RuntimeError("在階段 3 資料中找不到可供微表情提取的人臉影片檔。")
        target_videos = videos[: max(1, int(limit))] if limit is not None else videos
        rows = []
        for idx, vp in enumerate(target_videos):
            try:
                res = self._analyze_video_micro_expressions(vp)
                pid_val = vp.stem.split("_")[0] if "_" in vp.stem else (vp.stem or f"S{idx + 1:02d}")
                rec = {"pid": pid_val, "filename": vp.name}
                rec.update(res["features"])
                rows.append(rec)
            except Exception:
                continue
        if not rows:
            raise RuntimeError("未能從人臉影片中成功提取微表情光流與應變特徵。")
        df_all = pd.DataFrame(rows)
        csv_path = self.data_dir / "micro_expression_features.csv"
        df_all.to_csv(csv_path, index=False, encoding="utf-8-sig")
        summary = [
            {
                "feature": c,
                "label": c,
                "kind": "微表情光流/應變",
                "n": int(df_all[c].notna().sum()),
                "mean": round(float(df_all[c].mean()), 4),
                "std": round(float(df_all[c].std(ddof=1)), 4) if len(df_all) > 1 else 0.0,
                "min": round(float(df_all[c].min()), 4),
                "max": round(float(df_all[c].max()), 4),
            }
            for c in df_all.columns
            if c not in ("pid", "filename")
        ]
        return {
            "ok": True,
            "runMode": run_mode,
            "fileCount": len(rows),
            "featureCount": len(summary),
            "csvPath": str(csv_path),
            "csvRelPath": f"psychai_outputs/data/{csv_path.name}",
            "featureSummary": summary,
        }


PSYCHAI_BIOSIGNAL_REGISTRY = {
    "micro_expression": MicroExpressionAnalyzer,
    "eye_tracking": EyeTrackingAnalyzer,
    "thermal": ThermalImagingAnalyzer,
    "pose": BodyPoseAnalyzer,
    "gait": GaitAnalyzer,
    "cardiac": CardiacWaveformAnalyzer,
    "eda": ElectrodermalAnalyzer,
    "eeg": EegBrainwaveAnalyzer,
}


def get_psychai_unimodal_analyzer(
    modality: str,
    project_id: str,
    data_roots: List[Path],
    output_dir: Path,
) -> BaseModalityAnalyzer:
    """Factory returning the canonical OOP psychai analyzer for any supported unimodal key."""
    if modality == "facial":
        from psychai.facial_expression.feature_extractor.mediapipe_extractor import MediaPipeFacialAnalyzer

        return MediaPipeFacialAnalyzer(project_id=project_id, data_roots=data_roots, output_dir=output_dir)
    cls = PSYCHAI_BIOSIGNAL_REGISTRY.get(modality)
    if cls is not None:
        return cls(project_id=project_id, data_roots=data_roots, output_dir=output_dir)
    raise ValueError(f"Unsupported psychai unimodal key: {modality}")
