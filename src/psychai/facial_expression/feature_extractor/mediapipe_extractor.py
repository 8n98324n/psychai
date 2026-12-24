# Copyright (c) 2026 Ivan Liu.
# Licensed under the GNU Affero General Public License v3.0 (AGPL-3.0).
"""Reusable MediaPipe Tasks FaceLandmarker Facial Expression Analyzer for psychai.

Implements BaseModalityAnalyzer (IFeatureExtractor) using MediaPipe Tasks FaceLandmarker
(478 3D landmarks + 52 ARKit facial blendshapes, fully compatible with protobuf >= 5.x):
  - generate_visual_demo(): Animated MediaPipe landmark & blendshape GIF on a real sample
  - extract_all_features(): Full 24-feature static + dynamic extraction across all images & videos
  - analyze_univariate(): OLS linear regression (numeric DV) / One-way ANOVA (categorical DV) + 300-DPI plot
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import imageio.v2 as imageio
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import numpy as np
import pandas as pd

from psychai.feature.modality_analyzer import BaseModalityAnalyzer


class MediaPipeFacialAnalyzer(BaseModalityAnalyzer):
    """Reusable OOP MediaPipe FaceLandmarker analyzer for static images and dynamic videos."""

    MODEL_URL = (
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
    )

    # Standard MediaPipe 478-landmark contour polylines for clean OpenCV overlay rendering
    FACE_OVAL = [
        10,
        338,
        297,
        332,
        284,
        251,
        389,
        356,
        454,
        323,
        361,
        288,
        397,
        365,
        379,
        378,
        400,
        377,
        152,
        148,
        176,
        149,
        150,
        136,
        172,
        58,
        132,
        93,
        234,
        127,
        162,
        21,
        54,
        103,
        67,
        109,
        10,
    ]
    LEFT_EYE = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246, 33]
    RIGHT_EYE = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398, 362]
    LEFT_BROW = [70, 63, 105, 66, 107]
    RIGHT_BROW = [336, 296, 334, 293, 300]
    OUTER_LIPS = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146, 61]
    INNER_LIPS = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95, 78]

    # Exact FACS Action Units + Head Pose features matching 3_face_expression.ipynb & experiment_10_13.ipynb
    AU_LIST: List[Tuple[str, str]] = [
        ("AU01", "內眉上揚 (Inner Brow Raiser)"),
        ("AU02", "外眉上揚 (Outer Brow Raiser)"),
        ("AU04", "眉頭緊皺 (Brow Lowerer)"),
        ("AU05", "上眼瞼抬高 (Upper Lid Raiser)"),
        ("AU06", "臉頰抬升 (Cheek Raiser · 杜興微笑)"),
        ("AU07", "眼瞼緊繃 (Lid Tightener)"),
        ("AU09", "皺鼻 (Nose Wrinkler)"),
        ("AU10", "上唇抬升 (Upper Lip Raiser)"),
        ("AU12", "嘴角上揚 (Lip Corner Puller · 微笑)"),
        ("AU14", "酒窩收緊 (Dimpler)"),
        ("AU15", "嘴角下壓 (Lip Corner Depressor)"),
        ("AU17", "下巴抬升 (Chin Raiser)"),
        ("AU20", "嘴唇水平拉伸 (Lip Stretcher)"),
        ("AU23", "嘴唇緊抿 (Lip Tightener)"),
        ("AU25", "雙唇微張 (Lips Part)"),
        ("AU26", "下頷張開 (Jaw Drop)"),
        ("AU43", "閉眼／眨眼 (Eyes Closed)"),
    ]

    FEATURE_SPECS: List[Tuple[str, str, str]] = [
        *[("median_" + au, f"{au} 中位數 · {desc}", "靜態") for au, desc in AU_LIST],
        ("median_Yaw", "頭部水平偏轉 Yaw 中位數", "靜態"),
        ("median_Pitch", "頭部俯仰傾角 Pitch 中位數", "靜態"),
        ("median_FaceRectWidth", "臉部框寬度 FaceRectWidth 中位數", "靜態"),
        ("variance_AU06", "AU06 (臉頰抬升) 動態變異數", "動態"),
        ("variance_AU12", "AU12 (嘴角上揚) 動態變異數", "動態"),
        ("variance_AU01", "AU01 (內眉上揚) 動態變異數", "動態"),
        ("variance_AU04", "AU04 (皺眉) 動態變異數", "動態"),
        ("end_to_begin_AU12", "AU12 終始變化量 (End − Begin)", "動態"),
        ("end_to_begin_AU06", "AU06 終始變化量 (End − Begin)", "動態"),
        ("end_to_begin_Yaw", "Yaw 頭部偏轉終始變化量", "動態"),
        ("variance_FaceRectWidth", "FaceRectWidth 動態變異數", "動態"),
    ]

    def __init__(
        self,
        project_id: str = "default",
        data_roots: Optional[List[Path]] = None,
        output_dir: Optional[Path] = None,
        model_path: Optional[Path] = None,
    ) -> None:
        super().__init__(project_id=project_id, data_roots=data_roots, output_dir=output_dir)
        self.model_path = Path(model_path) if model_path else self._resolve_default_model_path()

    @classmethod
    def _resolve_default_model_path(cls) -> Path:
        from psychai.utils.model_cache import ModelCacheManager

        return ModelCacheManager.ensure_file("face_landmarker.task", download_url=cls.MODEL_URL)

    def _create_landmarker(self) -> mp_vision.FaceLandmarker:
        opts = mp_vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(self.model_path)),
            running_mode=mp_vision.RunningMode.IMAGE,
            output_face_blendshapes=True,
            num_faces=1,
            min_face_detection_confidence=0.45,
            min_face_presence_confidence=0.45,
        )
        return mp_vision.FaceLandmarker.create_from_options(opts)

    @staticmethod
    def _dist(pts: np.ndarray, i: int, j: int) -> float:
        return float(np.linalg.norm(pts[i, :2] - pts[j, :2]))

    def _compute_frame_metrics(self, pts: np.ndarray, bs_map: Dict[str, float]) -> Dict[str, float]:
        """Map MediaPipe 52 ARKit Blendshapes + 478 landmarks to exact FACS AU01-AU43 + Head Pose."""
        face_height = max(self._dist(pts, 10, 152), 1e-5)
        d_left = self._dist(pts, 1, 234)
        d_right = self._dist(pts, 1, 454)
        yaw_deg = float(45.0 * (d_right - d_left) / max(d_right + d_left, 1e-5))
        eye_mid_y = 0.5 * (pts[33, 1] + pts[263, 1])
        pitch_deg = float(45.0 * ((pts[1, 1] - eye_mid_y) / face_height - 0.35))
        face_rect_w = float(max(0.0, float(pts[:, 0].max()) - float(pts[:, 0].min())))

        def avg2(a: str, b: str) -> float:
            return 0.5 * (bs_map.get(a, 0.0) + bs_map.get(b, 0.0))

        return {
            "AU01": float(bs_map.get("browInnerUp", 0.0)),
            "AU02": avg2("browOuterUpLeft", "browOuterUpRight"),
            "AU04": avg2("browDownLeft", "browDownRight"),
            "AU05": avg2("eyeWideLeft", "eyeWideRight"),
            "AU06": avg2("cheekSquintLeft", "cheekSquintRight"),
            "AU07": avg2("eyeSquintLeft", "eyeSquintRight"),
            "AU09": avg2("noseSneerLeft", "noseSneerRight"),
            "AU10": avg2("mouthUpperUpLeft", "mouthUpperUpRight"),
            "AU12": avg2("mouthSmileLeft", "mouthSmileRight"),
            "AU14": avg2("mouthDimpleLeft", "mouthDimpleRight"),
            "AU15": avg2("mouthFrownLeft", "mouthFrownRight"),
            "AU17": float(bs_map.get("mouthShrugLower", 0.0)),
            "AU20": avg2("mouthStretchLeft", "mouthStretchRight"),
            "AU23": avg2("mouthPressLeft", "mouthPressRight"),
            "AU25": float(bs_map.get("jawOpen", 0.0)),
            "AU26": avg2("mouthLowerDownLeft", "mouthLowerDownRight"),
            "AU43": avg2("eyeBlinkLeft", "eyeBlinkRight"),
            "Yaw": yaw_deg,
            "Pitch": pitch_deg,
            "FaceRectWidth": face_rect_w,
        }

    def _draw_landmarks_overlay(self, bgr: np.ndarray, pts: np.ndarray) -> np.ndarray:
        """Draw crisp MediaPipe 478-point facial mesh & key feature contours using OpenCV."""
        out = bgr.copy()
        h, w = out.shape[:2]
        px = np.stack([pts[:, 0] * w, pts[:, 1] * h], axis=1).astype(np.int32)

        for i in range(0, min(len(px), 468), 2):
            cv2.circle(out, (int(px[i, 0]), int(px[i, 1])), 1, (220, 240, 255), -1, cv2.LINE_AA)

        def draw_poly(idxs: List[int], color: Tuple[int, int, int], thickness: int = 1) -> None:
            valid = [px[i] for i in idxs if i < len(px)]
            if len(valid) >= 2:
                cv2.polylines(out, [np.array(valid, dtype=np.int32)], False, color, thickness, cv2.LINE_AA)

        draw_poly(self.FACE_OVAL, (180, 210, 255), 1)
        draw_poly(self.LEFT_EYE, (80, 230, 140), 2)
        draw_poly(self.RIGHT_EYE, (80, 230, 140), 2)
        draw_poly(self.LEFT_BROW, (255, 200, 60), 2)
        draw_poly(self.RIGHT_BROW, (255, 200, 60), 2)
        draw_poly(self.OUTER_LIPS, (90, 120, 255), 2)
        draw_poly(self.INNER_LIPS, (130, 170, 255), 1)
        return out

    @staticmethod
    def _sample_video_frames(video_path: Path, n_frames: int) -> List[Tuple[int, np.ndarray]]:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return []
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        frames: List[Tuple[int, np.ndarray]] = []
        if total > 0:
            idxs = np.linspace(0, max(0, total - 1), min(n_frames, total), dtype=int)
            for idx in sorted(set(int(i) for i in idxs)):
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ok, frame = cap.read()
                if ok and frame is not None:
                    frames.append((idx, frame))
        else:
            step = 0
            while len(frames) < n_frames:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                if step % 15 == 0:
                    frames.append((step, frame))
                step += 1
        cap.release()
        return frames

    def get_features(self, file_path: Optional[str] = None) -> pd.DataFrame:
        """IFeatureExtractor contract: extract features for a single file or all discovered media."""
        if file_path:
            p = Path(file_path)
            if p.is_file():
                orig_roots = self.data_roots
                self.data_roots = [p]
                try:
                    self.extract_all_features(max_frames_per_video=int(self.configs.get("max_frames_per_video", 10)))
                    return pd.read_csv(self.data_dir / "facial_expression_features.csv")
                finally:
                    self.data_roots = orig_roots
        self.extract_all_features(max_frames_per_video=int(self.configs.get("max_frames_per_video", 10)))
        return pd.read_csv(self.data_dir / "facial_expression_features.csv")

    def discover_media_files(self) -> Tuple[List[Path], List[Path]]:
        """Discover RGB frontal face images/videos, skipping non-facial modality folders
        (gait, thermal, infrared, flir) unless explicitly scoped directly into them."""
        images, videos = super().discover_media_files()
        non_facial = ("gait", "walk", "thermal", "infrared", "flir")
        explicit_roots = {str(r.resolve()).lower() for r in self.data_roots}

        def _is_non_facial(p: Path) -> bool:
            pl = str(p).lower()
            # If user explicitly scoped into a thermal/gait folder, respect their explicit choice
            if any(any(k in er for k in non_facial) for er in explicit_roots):
                return False
            return any(k in pl for k in non_facial)

        filt_vids = [v for v in videos if not _is_non_facial(v)]
        filt_imgs = [im for im in images if not _is_non_facial(im)]
        if filt_vids or filt_imgs:
            return filt_imgs, filt_vids
        return images, videos

    @staticmethod
    def _render_synced_timeseries_panel(
        height: int,
        times_sec: List[float],
        series_map: Dict[str, List[float]],
        cur_idx: int,
        panel_w: int = 440,
    ) -> np.ndarray:
        """Render a crisp, fast OpenCV time-series chart panel synchronized to `cur_idx` (RGB)."""
        canvas = np.full((height, panel_w, 3), 255, dtype=np.uint8)
        # Header band
        cv2.rectangle(canvas, (0, 0), (panel_w, 34), (241, 245, 249), -1)
        cv2.line(canvas, (0, 34), (panel_w, 34), (203, 213, 225), 1)
        t_cur = times_sec[cur_idx] if cur_idx < len(times_sec) else 0.0
        t_max = max(times_sec[-1] if times_sec else 1.0, 0.1)
        cv2.putText(
            canvas,
            f"FACS Action Units vs. Time  (t = {t_cur:.2f}s / {t_max:.2f}s)",
            (10, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (15, 23, 42),
            1,
            cv2.LINE_AA,
        )

        # Plot area bounds
        left, right = 44, panel_w - 16
        top, bottom = 58, max(height - 34, 120)
        pw = max(right - left, 40)
        ph = max(bottom - top, 40)

        # Y-axis gridlines (0.0 to 1.0)
        for tick in (0.0, 0.25, 0.5, 0.75, 1.0):
            yy = int(bottom - tick * ph)
            cv2.line(canvas, (left, yy), (right, yy), (226, 232, 240), 1)
            cv2.putText(
                canvas, f"{tick:.2f}", (4, yy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (100, 116, 139), 1, cv2.LINE_AA
            )

        # Axes border
        cv2.line(canvas, (left, top), (left, bottom), (100, 116, 139), 1)
        cv2.line(canvas, (left, bottom), (right, bottom), (100, 116, 139), 1)

        # X-axis ticks (Time in seconds)
        n_pts = max(len(times_sec), 1)
        for frac in (0.0, 0.5, 1.0):
            xx = int(left + frac * pw)
            cv2.line(canvas, (xx, bottom), (xx, bottom + 4), (100, 116, 139), 1)
            lbl = f"{frac * t_max:.1f}s"
            cv2.putText(
                canvas,
                lbl,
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

        # Palette in RGB: (key, short label, RGB color, faint RGB color)
        specs = [
            ("AU12", "AU12 Smile", (230, 75, 53), (248, 210, 204)),
            ("AU06", "AU06 Cheek", (0, 160, 135), (195, 236, 229)),
            ("AU01", "AU01 BrowUp", (60, 84, 136), (206, 214, 232)),
            ("AU04", "AU04 Frown", (217, 119, 6), (249, 224, 186)),
        ]

        def _xy(i: int, v: float) -> Tuple[int, int]:
            x_frac = i / max(n_pts - 1, 1)
            y_val = float(np.clip(v, 0.0, 1.0))
            return int(left + x_frac * pw), int(bottom - y_val * ph)

        # Draw faint full-clip trajectories first
        for key, _, _, faint_rgb in specs:
            vals = series_map.get(key, [])
            pts_all = [_xy(i, vals[i]) for i in range(len(vals)) if np.isfinite(vals[i])]
            if len(pts_all) >= 2:
                cv2.polylines(canvas, [np.array(pts_all, dtype=np.int32)], False, faint_rgb, 1, cv2.LINE_AA)

        # Moving vertical playhead cursor at cur_idx
        cx = int(left + (cur_idx / max(n_pts - 1, 1)) * pw)
        cv2.line(canvas, (cx, top - 2), (cx, bottom), (225, 29, 72), 1, cv2.LINE_AA)

        # Draw bold animated trajectories up to cur_idx + live dots + legend values
        leg_x = 10
        for key, lbl, rgb_col, _ in specs:
            vals = series_map.get(key, [])
            pts_so_far = [_xy(i, vals[i]) for i in range(min(cur_idx + 1, len(vals))) if np.isfinite(vals[i])]
            if len(pts_so_far) >= 2:
                cv2.polylines(canvas, [np.array(pts_so_far, dtype=np.int32)], False, rgb_col, 2, cv2.LINE_AA)
            cur_v = vals[cur_idx] if (cur_idx < len(vals) and np.isfinite(vals[cur_idx])) else float("nan")
            if np.isfinite(cur_v):
                px, py = _xy(cur_idx, cur_v)
                cv2.circle(canvas, (px, py), 4, rgb_col, -1, cv2.LINE_AA)
                cv2.circle(canvas, (px, py), 5, (255, 255, 255), 1, cv2.LINE_AA)
            # Compact top legend strip
            cv2.rectangle(canvas, (leg_x, 40), (leg_x + 8, 48), rgb_col, -1)
            val_txt = f"{cur_v:.2f}" if np.isfinite(cur_v) else "--"
            cv2.putText(
                canvas,
                f"{key}:{val_txt}",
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
        """Part 1: Render animated MediaPipe FaceLandmarker GIF on a real video/image sample.
        For videos, renders a synchronized dual-panel animation (Left: 478-pt face video;
        Right: live-moving FACS AU time-series curves with synchronized playhead)."""
        images, videos = self.discover_media_files()
        all_media = videos + images
        if not all_media:
            raise RuntimeError("在階段 3 資料夾中找不到任何圖片或影片檔案，無法執行面部表情視覺化展示。")

        target: Optional[Path] = None
        if sample_path:
            sp = Path(sample_path)
            if sp.exists() and sp.is_file():
                target = sp
            else:
                for m in all_media:
                    if m.name == sample_path or str(m) == sample_path:
                        target = m
                        break
        if target is None:
            target = videos[0] if videos else images[0]

        is_video = target.suffix.lower() in self.VIDEO_EXTS
        fps = 25.0
        if is_video:
            _cap = cv2.VideoCapture(str(target))
            _f = float(_cap.get(cv2.CAP_PROP_FPS) or 25.0)
            _cap.release()
            if 5.0 <= _f <= 120.0:
                fps = _f
        raw_frames = self._sample_video_frames(target, n_frames=24) if is_video else [(0, cv2.imread(str(target)))]
        raw_frames = [(idx, fr) for idx, fr in raw_frames if fr is not None]
        if not raw_frames:
            raise RuntimeError(f"無法讀取樣本畫面：{target.name}")

        detector = self._create_landmarker()
        raw_ann_frames: List[np.ndarray] = []
        times_sec: List[float] = []
        series_map: Dict[str, List[float]] = {k: [] for k in ("AU12", "AU06", "AU01", "AU04")}
        detected_count = 0
        keyframe_rgb: Optional[np.ndarray] = None
        sample_metrics: List[Dict[str, float]] = []

        try:
            for f_i, (orig_idx, bgr) in enumerate(raw_frames):
                h, w = bgr.shape[:2]
                target_w = 420 if is_video else 480
                scale = target_w / max(w, 1)
                resized = cv2.resize(bgr, (target_w, max(1, int(h * scale))))
                rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                res = detector.detect(mp_img)

                annotated = resized.copy()
                t_sec = round(float(orig_idx) / fps, 3) if is_video else 0.0
                times_sec.append(t_sec)
                overlay_txt = f"t={t_sec:.2f}s | Frame {f_i + 1}/{len(raw_frames)} | No face"
                if res.face_landmarks:
                    detected_count += 1
                    pts = np.array([[lm.x, lm.y, lm.z] for lm in res.face_landmarks[0]], dtype=np.float32)
                    bs_map = (
                        {b.category_name: float(b.score) for b in res.face_blendshapes[0]}
                        if res.face_blendshapes
                        else {}
                    )
                    m_dict = self._compute_frame_metrics(pts, bs_map)
                    sample_metrics.append(m_dict)
                    for k in series_map:
                        series_map[k].append(float(m_dict.get(k, float("nan"))))
                    annotated = self._draw_landmarks_overlay(annotated, pts)
                    overlay_txt = (
                        f"t={t_sec:.2f}s | AU12={m_dict['AU12']:.2f} AU06={m_dict['AU06']:.2f} "
                        f"AU01={m_dict['AU01']:.2f} AU04={m_dict['AU04']:.2f}"
                    )
                else:
                    for k in series_map:
                        series_map[k].append(float("nan"))

                cv2.rectangle(
                    annotated, (0, annotated.shape[0] - 26), (annotated.shape[1], annotated.shape[0]), (15, 23, 42), -1
                )
                cv2.putText(
                    annotated,
                    overlay_txt,
                    (8, annotated.shape[0] - 8),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.39,
                    (248, 250, 252),
                    1,
                    cv2.LINE_AA,
                )
                ann_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
                raw_ann_frames.append(ann_rgb)
                if keyframe_rgb is None and res.face_landmarks:
                    keyframe_rgb = ann_rgb
        finally:
            detector.close()

        # Compose synchronized dual-panel frames (Video + Moving Time-Series Plot) for videos
        if is_video and len(raw_ann_frames) >= 2:
            gif_frames: List[np.ndarray] = []
            for f_i, face_rgb in enumerate(raw_ann_frames):
                chart_rgb = self._render_synced_timeseries_panel(
                    height=face_rgb.shape[0],
                    times_sec=times_sec,
                    series_map=series_map,
                    cur_idx=f_i,
                    panel_w=440,
                )
                sep = np.full((face_rgb.shape[0], 3, 3), 203, dtype=np.uint8)
                gif_frames.append(np.hstack([face_rgb, sep, chart_rgb]))
            keyframe_rgb = gif_frames[len(gif_frames) // 2]
        else:
            gif_frames = raw_ann_frames
            if keyframe_rgb is None:
                keyframe_rgb = gif_frames[0]

        gif_path = self.fig_dir / "facial_demo_animation.gif"
        png_path = self.fig_dir / "facial_demo_keyframe.png"
        imageio.mimsave(str(gif_path), gif_frames, duration=0.18, loop=0)
        imageio.imwrite(str(png_path), keyframe_rgb)

        sample_options = [
            {"name": m.name, "path": str(m), "kind": "影片" if m.suffix.lower() in self.VIDEO_EXTS else "圖片"}
            for m in all_media[:40]
        ]

        return {
            "ok": True,
            "sampleName": target.name,
            "sampleKind": "動態影片" if is_video else "靜態圖片",
            "nTotalImages": len(images),
            "nTotalVideos": len(videos),
            "nSampledFrames": len(gif_frames),
            "nDetectedFrames": detected_count,
            "gifRelPath": f"psychai_outputs/figures/{gif_path.name}",
            "keyframeRelPath": f"psychai_outputs/figures/{png_path.name}",
            "sampleOptions": sample_options,
            "sampleAvgMetrics": (
                {k: round(float(np.mean([d[k] for d in sample_metrics])), 4) for k in sample_metrics[0].keys()}
                if sample_metrics
                else {}
            ),
            "librarySource": "psychai.facial_expression.feature_extractor.mediapipe_extractor.MediaPipeFacialAnalyzer",
        }

    def extract_all_features(
        self,
        max_frames_per_video: int = 10,
        run_mode: str = "full",
        max_samples: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Part 2: Extract 24 static & dynamic facial features with incremental resume (never re-runs pilot samples)."""
        images, videos = self.discover_media_files()
        if not images and not videos:
            raise RuntimeError("找不到任何圖片或影片檔案。")

        csv_path = self.data_dir / "facial_expression_features.csv"
        existing_rows, done_keys = self.load_cached_feature_rows(csv_path, key_col="filename")
        limit = int(max_samples) if max_samples is not None else (3 if run_mode == "pilot" else None)

        rem_images = [p for p in images if p.name not in done_keys]
        rem_videos = [p for p in videos if p.name not in done_keys]
        if limit is not None:
            need = max(0, limit - len(existing_rows))
            # Allocate pilot quota across videos first (then images)
            rem_videos = rem_videos[:need]
            rem_images = rem_images[: max(0, need - len(rem_videos))]

        new_rows: List[Dict[str, Any]] = []
        if rem_images or rem_videos:
            detector = self._create_landmarker()
            try:
                for img_p in rem_images:
                    bgr = cv2.imread(str(img_p))
                    if bgr is None:
                        continue
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    res = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
                    row: Dict[str, Any] = {
                        "pid": self.normalize_pid(img_p.name),
                        "filename": img_p.name,
                        "media_type": "static_image",
                        "frames_sampled": 1,
                        "frames_detected": 1 if res.face_landmarks else 0,
                    }
                    if res.face_landmarks:
                        pts = np.array([[lm.x, lm.y, lm.z] for lm in res.face_landmarks[0]], dtype=np.float32)
                        bs_map = (
                            {b.category_name: float(b.score) for b in res.face_blendshapes[0]}
                            if res.face_blendshapes
                            else {}
                        )
                        m = self._compute_frame_metrics(pts, bs_map)
                        for k, v in m.items():
                            row[f"median_{k}"] = round(v, 5)
                    new_rows.append(row)

                for vid_p in rem_videos:
                    frames = self._sample_video_frames(vid_p, n_frames=max_frames_per_video)
                    frame_metrics: List[Dict[str, float]] = []
                    for _, bgr in frames:
                        h, w = bgr.shape[:2]
                        if w > 360:
                            bgr = cv2.resize(bgr, (360, max(1, int(h * 360 / w))))
                        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                        res = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
                        if res.face_landmarks:
                            pts = np.array([[lm.x, lm.y, lm.z] for lm in res.face_landmarks[0]], dtype=np.float32)
                            bs_map = (
                                {b.category_name: float(b.score) for b in res.face_blendshapes[0]}
                                if res.face_blendshapes
                                else {}
                            )
                            frame_metrics.append(self._compute_frame_metrics(pts, bs_map))
                    row = {
                        "pid": self.normalize_pid(vid_p.name),
                        "filename": vid_p.name,
                        "media_type": "dynamic_video",
                        "frames_sampled": len(frames),
                        "frames_detected": len(frame_metrics),
                    }
                    if frame_metrics:
                        df_f = pd.DataFrame(frame_metrics)
                        for col in df_f.columns:
                            row[f"median_{col}"] = round(float(df_f[col].median()), 5)
                        for col in ("AU06", "AU12", "AU01", "AU04", "FaceRectWidth"):
                            if col in df_f.columns:
                                row[f"variance_{col}"] = round(float(df_f[col].var(ddof=0)), 6)
                        for col in ("AU12", "AU06", "Yaw"):
                            if col in df_f.columns:
                                row[f"end_to_begin_{col}"] = round(float(df_f[col].iloc[-1] - df_f[col].iloc[0]), 5)
                    new_rows.append(row)
            finally:
                detector.close()

        rows = existing_rows + new_rows
        df_all = pd.DataFrame(rows)
        df_all.to_csv(csv_path, index=False, encoding="utf-8-sig")

        feature_summary: List[Dict[str, Any]] = []
        for col, zh_label, kind in self.FEATURE_SPECS:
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
            "runMode": run_mode,
            "skippedCachedCount": len(existing_rows),
            "newlyProcessedCount": len(new_rows),
            "csvRelPath": f"psychai_outputs/data/{csv_path.name}",
            "nImages": len(images),
            "nVideos": len(videos),
            "nFilesTotal": int(len(df_all)),
            "nFilesDetected": int((df_all["frames_detected"] > 0).sum()) if not df_all.empty else 0,
            "nUniqueParticipants": int(df_all["pid"].nunique()) if not df_all.empty else 0,
            "nFeatures": len(self.FEATURE_SPECS),
            "featureSummary": feature_summary,
            "previewRows": df_all.head(5).fillna("").to_dict(orient="records"),
            "librarySource": "psychai.facial_expression.feature_extractor.mediapipe_extractor.MediaPipeFacialAnalyzer",
        }

    def analyze_univariate(
        self,
        dv_file: Optional[str] = None,
        dv_column: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Part 3: Delegate to reusable BaseModalityAnalyzer.run_univariate_analysis()."""
        csv_path = self.data_dir / "facial_expression_features.csv"
        if not csv_path.exists():
            raise RuntimeError("尚未提取面部特徵（facial_expression_features.csv），請先執行步驟 2。")
        df_feat = pd.read_csv(csv_path)
        return self.run_univariate_analysis(
            df_feat=df_feat,
            feature_specs=self.FEATURE_SPECS,
            prefix="facial",
            dv_file=dv_file,
            dv_column=dv_column,
        )
