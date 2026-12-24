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
                title=f"{self.MODALITY_KEY.upper()} Live Waveform — {target.name}",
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


PSYCHAI_BIOSIGNAL_REGISTRY = {
    "eye_tracking": EyeTrackingAnalyzer,
    "thermal": ThermalImagingAnalyzer,
    "pose": BodyPoseAnalyzer,
    "gait": GaitAnalyzer,
    "cardiac": CardiacWaveformAnalyzer,
    "eda": ElectrodermalAnalyzer,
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
