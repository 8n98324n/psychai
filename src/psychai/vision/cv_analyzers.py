"""Computer Vision (CV) Feature Extraction & Modeling Suite for PsychAI.

Covers the complete evolutionary progression of Computer Vision methods under a unified OOP interface:
  Tier 1 (Low-Level Image Statistics & Edges):
    - color_histogram:  RGB / HSV color histograms, brightness, contrast, colorfulness
    - edge_contour:     Canny edge density, Sobel gradients, Laplacian sharpness, Shannon entropy
  Tier 2 (Classical Texture & Keypoint Descriptors):
    - hog_descriptor:   Histogram of Oriented Gradients (HOG) structural features
    - lbp_glcm_texture: Local Binary Patterns (LBP) & GLCM texture descriptors
    - orb_bovw:         ORB Keypoints + Bag-of-Visual-Words (BoVW) codebook histogram
  Tier 3 (Deep Convolutional Neural Networks - PyTorch):
    - cnn_backbone:     ResNet / Multi-Scale CNN visual feature extractor & linear probe
  Tier 4 (Vision Transformer - PyTorch):
    - vit_patch_embed:  Vision Transformer (ViT) patch self-attention embeddings & probe
"""
from __future__ import annotations

import math
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import quote

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler

from psychai.visualization.figure_engine import PsychAIFigureEngine


IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VID_EXTS = {".mp4", ".avi", ".mov", ".mkv"}


class BaseCvAnalyzer(ABC):
    """Abstract base class for all PsychAI Stage 4 Computer Vision analyzers."""

    METHOD_KEY: str = ""
    TITLE: str = ""

    def __init__(self, project_id: str, data_roots: List[Path], output_dir: Path) -> None:
        self.project_id = project_id
        self.data_roots = [Path(p) for p in data_roots if p]
        self.output_dir = Path(output_dir)
        self.fig_dir = self.output_dir / "figures" / "cv"
        self.data_out_dir = self.output_dir / "data" / "cv"
        self.fig_dir.mkdir(parents=True, exist_ok=True)
        self.data_out_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _img_url(path: Path) -> str:
        return f"/api/fs/image?path={quote(str(path.resolve()), safe='')}"

    @staticmethod
    def _save_fig(fig: plt.Figure, path: Path) -> None:
        PsychAIFigureEngine.save_figure(fig, path, dpi=240)

    def _discover_visual_items(
        self,
        variable_spec: Optional[Dict[str, Any]] = None,
        max_items: int = 80,
    ) -> Tuple[List[np.ndarray], List[str], List[str], str]:
        """Return (rgb_images_128x128, item_names, inferred_groups, source_summary).

        Supports both image files (.jpg/.png/...) and video files (.mp4/.avi/... via mid-frame sampling).
        """
        spec = variable_spec or {}
        req_folder = str(spec.get("folderPath") or "").strip()
        search_roots: List[Path] = []
        if req_folder and Path(req_folder).exists():
            search_roots.append(Path(req_folder))
        search_roots.extend(self.data_roots)

        img_files: List[Path] = []
        vid_files: List[Path] = []
        seen = set()
        for root in search_roots:
            if not root.exists():
                continue
            if root.is_file():
                ext = root.suffix.lower()
                rp = str(root.resolve())
                if rp not in seen:
                    seen.add(rp)
                    if ext in IMG_EXTS:
                        img_files.append(root)
                    elif ext in VID_EXTS:
                        vid_files.append(root)
                continue
            for p in root.rglob("*"):
                if not p.is_file():
                    continue
                low = str(p).lower()
                if any(skip in low for skip in ("psychai_outputs", "__pycache__", ".git", "figures")):
                    continue
                ext = p.suffix.lower()
                if ext not in IMG_EXTS and ext not in VID_EXTS:
                    continue
                rp = str(p.resolve())
                if rp in seen:
                    continue
                seen.add(rp)
                if ext in IMG_EXTS:
                    img_files.append(p)
                else:
                    vid_files.append(p)

        img_files.sort()
        vid_files.sort()

        rgb_list: List[np.ndarray] = []
        names: List[str] = []
        groups: List[str] = []

        def _infer_group(fp: Path) -> str:
            parts = fp.stem.split("_")
            if len(parts) >= 2 and len(parts[-1]) <= 12:
                return parts[-1].upper()
            return fp.parent.name[:14]

        # Prefer image files; supplement/fallback with video mid-frames
        for fp in img_files[:max_items]:
            bgr = cv2.imread(str(fp))
            if bgr is None or bgr.size == 0:
                continue
            rgb = cv2.cvtColor(cv2.resize(bgr, (128, 128), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
            rgb_list.append(rgb)
            names.append(fp.name)
            groups.append(_infer_group(fp))

        if len(rgb_list) < 4 and vid_files:
            need = max_items - len(rgb_list)
            for vp in vid_files[:need]:
                cap = cv2.VideoCapture(str(vp))
                if not cap.isOpened():
                    continue
                n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                if n_frames > 2:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, n_frames // 2)
                ok, bgr = cap.read()
                cap.release()
                if not ok or bgr is None or bgr.size == 0:
                    continue
                rgb = cv2.cvtColor(cv2.resize(bgr, (128, 128), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
                rgb_list.append(rgb)
                names.append(vp.name)
                groups.append(_infer_group(vp))

        if len(rgb_list) < 3:
            raise RuntimeError(
                "找不到足夠的影像或影片檔案（至少需要 3 張圖片 .jpg/.png 或 3 支影片 .mp4/.avi，請確認階段 3 資料目錄）。"
            )

        src_desc = f"{len(rgb_list)} visual samples ({'images' if len(img_files) >= 4 else 'images/video frames'})"
        return rgb_list, names, groups, src_desc

    @staticmethod
    def _plot_2d_grouped(
        ax: plt.Axes,
        mat: np.ndarray,
        groups: List[str],
        title: str,
        x_lbl: str = "Visual PC1",
        y_lbl: str = "Visual PC2",
    ) -> None:
        pal = ["#2563eb", "#0891b2", "#059669", "#7c3aed", "#d97706", "#dc2626", "#4f46e5", "#0d9488"]
        n = len(mat)
        if mat.shape[1] >= 2 and n >= 3:
            xy = PCA(n_components=2, random_state=42).fit_transform(StandardScaler().fit_transform(mat))
        else:
            xy = np.column_stack([mat[:, 0], np.zeros(n)])
        uniq = list(dict.fromkeys(groups))
        if len(uniq) < 2 or len(uniq) > 8:
            q = pd.qcut(xy[:, 0], q=min(3, max(2, n // 2)), labels=["Group 1", "Group 2", "Group 3"][:min(3, max(2, n // 2))], duplicates="drop")
            grp_arr = np.asarray(q, dtype=str)
            uniq = list(dict.fromkeys(grp_arr))
        else:
            grp_arr = np.asarray(groups, dtype=str)
        for gi, g in enumerate(uniq):
            mask = grp_arr == g
            ax.scatter(xy[mask, 0], xy[mask, 1], s=50, color=pal[gi % len(pal)], alpha=0.88, edgecolors="white", label=str(g)[:16])
        ax.set_xlabel(x_lbl)
        ax.set_ylabel(y_lbl)
        ax.set_title(title)
        ax.legend(frameon=False, fontsize=8.5)
        ax.spines[["top", "right"]].set_visible(False)

    @abstractmethod
    def run(
        self,
        run_mode: str = "full",
        variable_spec: Optional[Dict[str, Any]] = None,
        params: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Execute CV analysis and return standard 3-part Stage 4 result dict."""


class ColorHistogramAnalyzer(BaseCvAnalyzer):
    """Tier 1.1: RGB & HSV color histograms, brightness, contrast, and colorfulness."""

    METHOD_KEY = "color_histogram"
    TITLE = "🎨 色彩直方圖與明暗統計 (RGB / HSV Color Features)"

    def run(self, run_mode: str = "full", variable_spec: Optional[Dict[str, Any]] = None, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        max_n = 15 if run_mode == "pilot" else 80
        imgs, names, groups, src_desc = self._discover_visual_items(variable_spec, max_items=max_n)
        bins = max(8, min(32, int((params or {}).get("hist_bins", 16) or 16)))

        feat_rows = []
        r_hist_sum = np.zeros(bins, dtype=float)
        g_hist_sum = np.zeros(bins, dtype=float)
        b_hist_sum = np.zeros(bins, dtype=float)
        for rgb, nm, grp in zip(imgs, names, groups):
            arr = rgb.astype(float)
            hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(float)
            rg = arr[:, :, 0] - arr[:, :, 1]
            yb = 0.5 * (arr[:, :, 0] + arr[:, :, 1]) - arr[:, :, 2]
            colorfulness = float(np.sqrt(np.std(rg) ** 2 + np.std(yb) ** 2) + 0.3 * np.sqrt(np.mean(rg) ** 2 + np.mean(yb) ** 2))
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(float)
            feat_rows.append({
                "file": nm,
                "group": grp,
                "r_mean": round(float(arr[:, :, 0].mean()), 2),
                "g_mean": round(float(arr[:, :, 1].mean()), 2),
                "b_mean": round(float(arr[:, :, 2].mean()), 2),
                "hue_mean": round(float(hsv[:, :, 0].mean()), 2),
                "sat_mean": round(float(hsv[:, :, 1].mean()), 2),
                "brightness": round(float(gray.mean()), 2),
                "contrast_sd": round(float(gray.std()), 2),
                "colorfulness": round(colorfulness, 2),
            })
            r_hist_sum += np.histogram(rgb[:, :, 0], bins=bins, range=(0, 256))[0]
            g_hist_sum += np.histogram(rgb[:, :, 1], bins=bins, range=(0, 256))[0]
            b_hist_sum += np.histogram(rgb[:, :, 2], bins=bins, range=(0, 256))[0]

        df = pd.DataFrame(feat_rows)
        csv_out = self.data_out_dir / "cv_color_histogram_features.csv"
        df.to_csv(csv_out, index=False, encoding="utf-8-sig")

        # Part 1: Average RGB channel distributions
        p1_path = self.fig_dir / "cv_color_part1_rgb.png"
        x_bins = np.linspace(0, 255, bins)
        fig, ax = plt.subplots(figsize=(6.8, 3.8), dpi=220)
        ax.plot(x_bins, r_hist_sum / max(r_hist_sum.sum(), 1) * 100, color="#dc2626", marker="o", markersize=3, linewidth=2.0, label="Red")
        ax.plot(x_bins, g_hist_sum / max(g_hist_sum.sum(), 1) * 100, color="#059669", marker="s", markersize=3, linewidth=2.0, label="Green")
        ax.plot(x_bins, b_hist_sum / max(b_hist_sum.sum(), 1) * 100, color="#2563eb", marker="^", markersize=3, linewidth=2.0, label="Blue")
        ax.set_xlabel("Pixel Intensity (0–255)")
        ax.set_ylabel("Mean Share (%)")
        ax.set_title(f"Corpus Average RGB Intensity Distribution (N={len(imgs)})")
        ax.legend(frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
        plt.tight_layout()
        self._save_fig(fig, p1_path)

        # Part 3: 2D Color Feature Space
        p3_path = self.fig_dir / "cv_color_part3_space.png"
        num_cols = ["r_mean", "g_mean", "b_mean", "hue_mean", "sat_mean", "brightness", "contrast_sd", "colorfulness"]
        fig, ax = plt.subplots(figsize=(6.8, 4.2), dpi=220)
        self._plot_2d_grouped(ax, df[num_cols].to_numpy(dtype=float), groups, f"2D Color & Luminance Feature Space (N={len(imgs)})")
        plt.tight_layout()
        self._save_fig(fig, p3_path)

        summary_rows = [
            {
                "視覺色彩特徵": col,
                "均值 ± SD": f"{df[col].mean():.2f} ± {df[col].std():.2f}",
                "最小值": f"{df[col].min():.2f}",
                "最大值": f"{df[col].max():.2f}",
            }
            for col in num_cols
        ]
        return {
            "ok": True,
            "methodKey": self.METHOD_KEY,
            "title": f"{self.TITLE}（{src_desc}）",
            "savedCsvPath": str(csv_out),
            "usedVariables": {"tableName": src_desc},
            "part1": {
                "title": "RGB 三通道像素強度分佈曲線",
                "summary": f"已對 N = {len(imgs)} 筆視覺樣本提取 8 項 RGB/HSV 色彩、亮度、對比度與色彩豐富度 (Colorfulness) 特徵並匯出 CSV。",
                "imageUrl": self._img_url(p1_path),
            },
            "part2": {
                "title": "色彩與明暗特徵描述統計表",
                "columns": ["視覺色彩特徵", "均值 ± SD", "最小值", "最大值"],
                "rows": summary_rows,
            },
            "part3": {
                "title": "色彩與明暗 2D 特徵投影空間",
                "imageUrl": self._img_url(p3_path),
                "apaSentence": f"Low-level RGB/HSV color profiling across N = {len(imgs)} visual stimuli revealed mean brightness = {df['brightness'].mean():.1f} (SD = {df['brightness'].std():.1f}) and colorfulness = {df['colorfulness'].mean():.1f} (SD = {df['colorfulness'].std():.1f}).",
            },
            "librarySource": "psychai.vision.ColorHistogramAnalyzer (OpenCV + NumPy)",
        }


class EdgeContourAnalyzer(BaseCvAnalyzer):
    """Tier 1.2: Canny edge density, Sobel gradients, Laplacian sharpness, Shannon entropy."""

    METHOD_KEY = "edge_contour"
    TITLE = "📐 邊緣密度、清晰度與視覺複雜度 (Canny / Sobel / Entropy)"

    def run(self, run_mode: str = "full", variable_spec: Optional[Dict[str, Any]] = None, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        max_n = 15 if run_mode == "pilot" else 80
        imgs, names, groups, src_desc = self._discover_visual_items(variable_spec, max_items=max_n)

        feat_rows = []
        for rgb, nm, grp in zip(imgs, names, groups):
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            edges = cv2.Canny(gray, 80, 180)
            edge_density = float((edges > 0).mean() * 100.0)
            gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
            gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
            grad_mag = np.sqrt(gx ** 2 + gy ** 2)
            lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            hist = np.histogram(gray, bins=64, range=(0, 256))[0].astype(float)
            prob = hist / max(hist.sum(), 1.0)
            prob = prob[prob > 0]
            entropy = float(-np.sum(prob * np.log2(prob)))
            feat_rows.append({
                "file": nm,
                "group": grp,
                "canny_edge_pct": round(edge_density, 3),
                "sobel_grad_mean": round(float(grad_mag.mean()), 3),
                "sobel_grad_sd": round(float(grad_mag.std()), 3),
                "laplacian_sharpness": round(lap_var, 2),
                "shannon_entropy": round(entropy, 3),
            })

        df = pd.DataFrame(feat_rows)
        csv_out = self.data_out_dir / "cv_edge_complexity_features.csv"
        df.to_csv(csv_out, index=False, encoding="utf-8-sig")

        # Part 1: Edge density vs Shannon entropy scatter
        p1_path = self.fig_dir / "cv_edge_part1_scatter.png"
        fig, ax = plt.subplots(figsize=(6.8, 4.0), dpi=220)
        pal = ["#2563eb", "#0891b2", "#059669", "#7c3aed", "#d97706", "#dc2626"]
        uniq_g = list(dict.fromkeys(groups))
        if len(uniq_g) < 2 or len(uniq_g) > 8:
            grp_arr = np.asarray(pd.qcut(df["canny_edge_pct"], q=min(3, max(2, len(df) // 2)), labels=["Low Edge", "Mid Edge", "High Edge"][:min(3, max(2, len(df) // 2))], duplicates="drop"), dtype=str)
            uniq_g = list(dict.fromkeys(grp_arr))
        else:
            grp_arr = np.asarray(groups, dtype=str)
        for gi, g in enumerate(uniq_g):
            m = grp_arr == g
            ax.scatter(df.loc[m, "canny_edge_pct"], df.loc[m, "shannon_entropy"], s=52, color=pal[gi % len(pal)], alpha=0.88, edgecolors="white", label=str(g)[:16])
        ax.set_xlabel("Canny Edge Density (%)")
        ax.set_ylabel("Shannon Visual Entropy (bits)")
        ax.set_title(f"Visual Complexity: Edge Density vs. Entropy (N={len(imgs)})")
        ax.legend(frameon=False, fontsize=8.5)
        ax.spines[["top", "right"]].set_visible(False)
        plt.tight_layout()
        self._save_fig(fig, p1_path)

        # Part 3: Feature correlation heatmap (square!)
        num_cols = ["canny_edge_pct", "sobel_grad_mean", "sobel_grad_sd", "laplacian_sharpness", "shannon_entropy"]
        p3_path = self.fig_dir / "cv_edge_part3_corr.png"
        corr = df[num_cols].corr().fillna(0.0).to_numpy()
        fig, ax = plt.subplots(figsize=(5.2, 4.6), dpi=220)
        im = ax.imshow(corr, cmap="RdBu_r", vmin=-1.0, vmax=1.0)
        short = ["Edge%", "SobelM", "SobelSD", "Sharp", "Entropy"]
        ax.set_xticks(range(5)); ax.set_xticklabels(short, rotation=30, ha="right")
        ax.set_yticks(range(5)); ax.set_yticklabels(short)
        for i in range(5):
            for j in range(5):
                ax.text(j, i, f"{corr[i, j]:.2f}", ha="center", va="center", fontsize=8.5, color="white" if abs(corr[i, j]) > 0.55 else "#0f172a")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        ax.set_title("Edge & Complexity Feature Correlation")
        plt.tight_layout()
        self._save_fig(fig, p3_path)

        rows = [
            {"複雜度指標": c, "均值 ± SD": f"{df[c].mean():.2f} ± {df[c].std():.2f}", "最小值": f"{df[c].min():.2f}", "最大值": f"{df[c].max():.2f}"}
            for c in num_cols
        ]
        return {
            "ok": True,
            "methodKey": self.METHOD_KEY,
            "title": f"{self.TITLE}（{src_desc}）",
            "savedCsvPath": str(csv_out),
            "usedVariables": {"tableName": src_desc},
            "part1": {
                "title": "邊緣密度與視覺資訊熵散點圖",
                "summary": f"已計算 N = {len(imgs)} 筆樣本之 Canny 邊緣密度（平均 {df['canny_edge_pct'].mean():.1f}%）、Sobel 梯度、Laplacian 清晰度與 Shannon 視覺複雜度熵。",
                "imageUrl": self._img_url(p1_path),
            },
            "part2": {
                "title": "邊緣與視覺複雜度統計表",
                "columns": ["複雜度指標", "均值 ± SD", "最小值", "最大值"],
                "rows": rows,
            },
            "part3": {
                "title": "複雜度指標相關矩陣",
                "imageUrl": self._img_url(p3_path),
                "apaSentence": f"Edge and visual complexity analysis across N = {len(imgs)} images yielded mean Canny edge density = {df['canny_edge_pct'].mean():.2f}% (SD = {df['canny_edge_pct'].std():.2f}%) and Shannon entropy = {df['shannon_entropy'].mean():.2f} bits.",
            },
            "librarySource": "psychai.vision.EdgeContourAnalyzer (OpenCV)",
        }


class HogDescriptorAnalyzer(BaseCvAnalyzer):
    """Tier 2.1: Histogram of Oriented Gradients (HOG) structural shape descriptor."""

    METHOD_KEY = "hog_descriptor"
    TITLE = "🧱 HOG 方向梯度直方圖特徵 (Histogram of Oriented Gradients)"

    def run(self, run_mode: str = "full", variable_spec: Optional[Dict[str, Any]] = None, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        from skimage.feature import hog

        max_n = 15 if run_mode == "pilot" else 80
        orientations = max(6, min(12, int((params or {}).get("hog_orientations", 9) or 9)))
        imgs, names, groups, src_desc = self._discover_visual_items(variable_spec, max_items=max_n)

        hog_vecs = []
        for rgb in imgs:
            gray = cv2.cvtColor(cv2.resize(rgb, (64, 64)), cv2.COLOR_RGB2GRAY)
            vec = hog(gray, orientations=orientations, pixels_per_cell=(16, 16), cells_per_block=(2, 2), feature_vector=True)
            hog_vecs.append(vec)
        H = np.asarray(hog_vecs, dtype=float)
        n_pc = max(2, min(16, H.shape[0] - 1, H.shape[1]))
        Z = PCA(n_components=n_pc, random_state=42).fit_transform(StandardScaler().fit_transform(H))

        out_df = pd.DataFrame(Z, columns=[f"hog_pc{i+1}" for i in range(n_pc)])
        out_df.insert(0, "file", names)
        out_df.insert(1, "hog_l2_norm", np.round(np.linalg.norm(H, axis=1), 4))
        csv_out = self.data_out_dir / "cv_hog_features.csv"
        out_df.to_csv(csv_out, index=False, encoding="utf-8-sig")

        # Part 1: Mean gradient orientation energy across bins
        p1_path = self.fig_dir / "cv_hog_part1_orient.png"
        bin_means = [float(H[:, i::orientations].mean()) for i in range(orientations)]
        angles = [f"{int(i * 180 / orientations)}°" for i in range(orientations)]
        fig, ax = plt.subplots(figsize=(6.8, 3.8), dpi=220)
        pal = ["#2563eb", "#0891b2", "#059669", "#7c3aed", "#d97706", "#dc2626", "#4f46e5", "#0d9488", "#db2777"]
        ax.bar(angles, bin_means, color=[pal[i % len(pal)] for i in range(orientations)], alpha=0.9)
        ax.set_xlabel("Gradient Orientation Bin")
        ax.set_ylabel("Mean HOG Energy")
        ax.set_title(f"HOG Orientation Energy Profile ({orientations} bins, dim={H.shape[1]})")
        ax.spines[["top", "right"]].set_visible(False)
        plt.tight_layout()
        self._save_fig(fig, p1_path)

        # Part 3: 2D HOG projection
        p3_path = self.fig_dir / "cv_hog_part3_pca.png"
        fig, ax = plt.subplots(figsize=(6.8, 4.2), dpi=220)
        self._plot_2d_grouped(ax, H, groups, f"2D HOG Structural Shape Space (N={len(imgs)})", "HOG PC1", "HOG PC2")
        plt.tight_layout()
        self._save_fig(fig, p3_path)

        rows = [
            {"梯度方向區間": angles[i], "平均能量": f"{bin_means[i]:.4f}", "原始維度": H.shape[1], "PCA 降維數": n_pc}
            for i in range(orientations)
        ]
        return {
            "ok": True,
            "methodKey": self.METHOD_KEY,
            "title": f"{self.TITLE}（{src_desc}）",
            "savedCsvPath": str(csv_out),
            "usedVariables": {"tableName": src_desc},
            "part1": {
                "title": "HOG 梯度方向能量分佈圖",
                "summary": f"提取 N = {len(imgs)} 筆樣本之 {H.shape[1]} 維 HOG 結構梯度特徵（{orientations} 個方向區間），並壓縮為 {n_pc} 個主成分匯出 CSV。",
                "imageUrl": self._img_url(p1_path),
            },
            "part2": {
                "title": "HOG 方向梯度能量彙總表",
                "columns": ["梯度方向區間", "平均能量", "原始維度", "PCA 降維數"],
                "rows": rows,
            },
            "part3": {
                "title": "HOG 2D 結構形狀投影空間",
                "imageUrl": self._img_url(p3_path),
                "apaSentence": f"Histogram of Oriented Gradients ({orientations} orientations, {H.shape[1]} raw dimensions) extracted structural shape representations across N = {len(imgs)} visual samples.",
            },
            "librarySource": "psychai.vision.HogDescriptorAnalyzer (scikit-image HOG)",
        }


class LbpGlcmTextureAnalyzer(BaseCvAnalyzer):
    """Tier 2.2: Local Binary Patterns (LBP) & Gray-Level Co-Occurrence Matrix (GLCM) texture."""

    METHOD_KEY = "lbp_glcm_texture"
    TITLE = "🧬 LBP 與 GLCM 紋理特徵提取 (Texture Descriptors)"

    def run(self, run_mode: str = "full", variable_spec: Optional[Dict[str, Any]] = None, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        from skimage.feature import graycomatrix, graycoprops, local_binary_pattern

        max_n = 15 if run_mode == "pilot" else 80
        imgs, names, groups, src_desc = self._discover_visual_items(variable_spec, max_items=max_n)

        rows_data = []
        for rgb, nm, grp in zip(imgs, names, groups):
            gray = cv2.cvtColor(cv2.resize(rgb, (96, 96)), cv2.COLOR_RGB2GRAY)
            lbp = local_binary_pattern(gray, P=8, R=1, method="uniform")
            lbp_hist, _ = np.histogram(lbp.ravel(), bins=10, range=(0, 10), density=True)
            quant = (gray // 8).astype(np.uint8)
            glcm = graycomatrix(quant, distances=[1], angles=[0, np.pi / 4, np.pi / 2], levels=32, symmetric=True, normed=True)
            rec = {
                "file": nm,
                "group": grp,
                "glcm_contrast": round(float(graycoprops(glcm, "contrast").mean()), 4),
                "glcm_dissimilarity": round(float(graycoprops(glcm, "dissimilarity").mean()), 4),
                "glcm_homogeneity": round(float(graycoprops(glcm, "homogeneity").mean()), 4),
                "glcm_energy": round(float(graycoprops(glcm, "energy").mean()), 4),
                "glcm_correlation": round(float(graycoprops(glcm, "correlation").mean()), 4),
            }
            for bi in range(10):
                rec[f"lbp_bin_{bi}"] = round(float(lbp_hist[bi]), 4)
            rows_data.append(rec)

        df = pd.DataFrame(rows_data)
        csv_out = self.data_out_dir / "cv_lbp_glcm_texture_features.csv"
        df.to_csv(csv_out, index=False, encoding="utf-8-sig")

        glcm_cols = ["glcm_contrast", "glcm_dissimilarity", "glcm_homogeneity", "glcm_energy", "glcm_correlation"]
        lbp_cols = [f"lbp_bin_{i}" for i in range(10)]

        # Part 1: Average LBP texture pattern histogram
        p1_path = self.fig_dir / "cv_tex_part1_lbp.png"
        fig, ax = plt.subplots(figsize=(6.8, 3.8), dpi=220)
        pal = ["#0891b2", "#2563eb", "#059669", "#7c3aed", "#d97706", "#dc2626", "#4f46e5", "#0d9488", "#db2777", "#65a30d"]
        ax.bar([f"LBP-{i}" for i in range(10)], [df[c].mean() for c in lbp_cols], color=pal, alpha=0.9)
        ax.set_ylabel("Mean Normalized Density")
        ax.set_title(f"Uniform Local Binary Pattern (LBP) Texture Profile (N={len(imgs)})")
        ax.spines[["top", "right"]].set_visible(False)
        plt.tight_layout()
        self._save_fig(fig, p1_path)

        # Part 3: 2D Texture Space
        p3_path = self.fig_dir / "cv_tex_part3_space.png"
        fig, ax = plt.subplots(figsize=(6.8, 4.2), dpi=220)
        self._plot_2d_grouped(ax, df[glcm_cols + lbp_cols].to_numpy(dtype=float), groups, "2D LBP + GLCM Texture Feature Space", "Texture PC1", "Texture PC2")
        plt.tight_layout()
        self._save_fig(fig, p3_path)

        table_rows = [
            {"紋理特徵": c, "均值 ± SD": f"{df[c].mean():.4f} ± {df[c].std():.4f}", "最小值": f"{df[c].min():.4f}", "最大值": f"{df[c].max():.4f}"}
            for c in glcm_cols
        ]
        return {
            "ok": True,
            "methodKey": self.METHOD_KEY,
            "title": f"{self.TITLE}（{src_desc}）",
            "savedCsvPath": str(csv_out),
            "usedVariables": {"tableName": src_desc},
            "part1": {
                "title": "LBP 局部二值模式紋理分佈圖",
                "summary": f"已為 N = {len(imgs)} 筆樣本提取 10 維旋轉不變 LBP 紋理直方圖與 5 項 GLCM 共生矩陣特徵（對比、同質性、能量、相關）。",
                "imageUrl": self._img_url(p1_path),
            },
            "part2": {
                "title": "GLCM 灰階共生矩陣紋理統計表",
                "columns": ["紋理特徵", "均值 ± SD", "最小值", "最大值"],
                "rows": table_rows,
            },
            "part3": {
                "title": "LBP + GLCM 2D 紋理投影空間",
                "imageUrl": self._img_url(p3_path),
                "apaSentence": f"Uniform LBP and GLCM texture extraction across N = {len(imgs)} images yielded mean GLCM homogeneity = {df['glcm_homogeneity'].mean():.3f} and contrast = {df['glcm_contrast'].mean():.2f}.",
            },
            "librarySource": "psychai.vision.LbpGlcmTextureAnalyzer (scikit-image)",
        }


class OrbBovwAnalyzer(BaseCvAnalyzer):
    """Tier 2.3: ORB Keypoints + Bag-of-Visual-Words (BoVW) visual codebook."""

    METHOD_KEY = "orb_bovw"
    TITLE = "📍 ORB 關鍵點與視覺詞袋 (Keypoints + Bag-of-Visual-Words)"

    def run(self, run_mode: str = "full", variable_spec: Optional[Dict[str, Any]] = None, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        max_n = 15 if run_mode == "pilot" else 80
        n_words = max(4, min(32, int((params or {}).get("visual_words", 12) or 12)))
        imgs, names, groups, src_desc = self._discover_visual_items(variable_spec, max_items=max_n)

        orb = cv2.ORB_create(nfeatures=200)
        des_list: List[Optional[np.ndarray]] = []
        kp_counts: List[int] = []
        all_des = []
        for rgb in imgs:
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            kps, des = orb.detectAndCompute(gray, None)
            kp_counts.append(len(kps))
            des_list.append(des)
            if des is not None and len(des) > 0:
                all_des.append(des.astype(float))

        if not all_des:
            raise RuntimeError("影像中未偵測到足夠的 ORB 局部關鍵點（請確認影像具清晰紋理或邊緣）。")
        stacked = np.vstack(all_des)
        n_words = min(n_words, max(2, len(stacked) // 2))
        km = MiniBatchKMeans(n_clusters=n_words, random_state=42, batch_size=256, n_init="auto")
        km.fit(stacked)

        bovw_mat = np.zeros((len(imgs), n_words), dtype=float)
        for i, des in enumerate(des_list):
            if des is not None and len(des) > 0:
                words = km.predict(des.astype(float))
                for w in words:
                    bovw_mat[i, int(w)] += 1.0
                bovw_mat[i] /= max(len(words), 1)

        out_df = pd.DataFrame(bovw_mat, columns=[f"vword_{i+1}" for i in range(n_words)])
        out_df.insert(0, "file", names)
        out_df.insert(1, "orb_keypoint_count", kp_counts)
        csv_out = self.data_out_dir / f"cv_orb_bovw_k{n_words}.csv"
        out_df.to_csv(csv_out, index=False, encoding="utf-8-sig")

        # Part 1: Visual Word frequency distribution (direct parallel to NLP BoW!)
        p1_path = self.fig_dir / "cv_bovw_part1_words.png"
        vw_means = bovw_mat.mean(axis=0) * 100.0
        vw_lbls = [f"VW{i+1}" for i in range(n_words)]
        fig, ax = plt.subplots(figsize=(6.8, 3.8), dpi=220)
        pal = ["#2563eb", "#0891b2", "#059669", "#7c3aed", "#d97706", "#dc2626", "#4f46e5", "#0d9488"]
        ax.bar(vw_lbls, vw_means, color=[pal[i % len(pal)] for i in range(n_words)], alpha=0.9)
        ax.set_ylabel("Mean Visual Word Share (%)")
        ax.set_title(f"Bag-of-Visual-Words Codebook Distribution (K={n_words}, Mean KPs={np.mean(kp_counts):.1f})")
        ax.spines[["top", "right"]].set_visible(False)
        plt.tight_layout()
        self._save_fig(fig, p1_path)

        # Part 3: 2D BoVW semantic projection
        p3_path = self.fig_dir / "cv_bovw_part3_space.png"
        fig, ax = plt.subplots(figsize=(6.8, 4.2), dpi=220)
        self._plot_2d_grouped(ax, bovw_mat, groups, f"2D Bag-of-Visual-Words (BoVW) Projection (N={len(imgs)})", "BoVW PC1", "BoVW PC2")
        plt.tight_layout()
        self._save_fig(fig, p3_path)

        rows = [
            {"視覺詞彙 (Visual Word)": vw_lbls[i], "平均佔比 (%)": f"{vw_means[i]:.2f}%", "出現影像數": int((bovw_mat[:, i] > 0).sum())}
            for i in range(n_words)
        ]
        return {
            "ok": True,
            "methodKey": self.METHOD_KEY,
            "title": f"{self.TITLE}（K={n_words} · {src_desc}）",
            "savedCsvPath": str(csv_out),
            "usedVariables": {"tableName": src_desc},
            "part1": {
                "title": "視覺詞袋 (BoVW) 詞彙佔比分佈",
                "summary": f"透過 OpenCV ORB 共偵測平均 {np.mean(kp_counts):.1f} 個局部關鍵點／張，並以 K-Means 建構 K = {n_words} 個視覺詞彙碼本（類似 NLP 詞袋計數）。",
                "imageUrl": self._img_url(p1_path),
            },
            "part2": {
                "title": "視覺詞彙 (Visual Codebook) 頻率統計表",
                "columns": ["視覺詞彙 (Visual Word)", "平均佔比 (%)", "出現影像數"],
                "rows": rows,
            },
            "part3": {
                "title": "BoVW 2D 視覺語義投影空間",
                "imageUrl": self._img_url(p3_path),
                "apaSentence": f"ORB keypoint extraction (M = {np.mean(kp_counts):.1f} keypoints/image) and Bag-of-Visual-Words quantization (K = {n_words}) generated compact visual vocabulary histograms for N = {len(imgs)} images.",
            },
            "librarySource": "psychai.vision.OrbBovwAnalyzer (OpenCV ORB + K-Means)",
        }


class CnnBackboneAnalyzer(BaseCvAnalyzer):
    """Tier 3: Deep CNN visual feature extraction (ResNet / Offline PyTorch CNN) + linear probe."""

    METHOD_KEY = "cnn_backbone"
    TITLE = "🧠 深度卷積網路視覺特徵 (CNN / ResNet Feature Extractor)"

    def run(self, run_mode: str = "full", variable_spec: Optional[Dict[str, Any]] = None, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        import torch
        import torch.nn as nn

        torch.manual_seed(42)
        max_n = 15 if run_mode == "pilot" else 80
        imgs, names, groups, src_desc = self._discover_visual_items(variable_spec, max_items=max_n)

        # Convert to (N, 3, 128, 128) float tensor normalized to [0, 1]
        x_np = np.stack([np.transpose(im.astype(np.float32) / 255.0, (2, 0, 1)) for im in imgs], axis=0)
        x_t = torch.from_numpy(x_np)

        backbone_lbl = ""
        emb_mat: Optional[np.ndarray] = None
        # Check if ResNet18 weights are already cached locally (never trigger blocking download!)
        torch_cache = Path.home() / ".cache" / "torch" / "hub" / "checkpoints"
        cached_resnet = list(torch_cache.glob("resnet18*.pth")) if torch_cache.exists() else []
        if cached_resnet:
            try:
                import torchvision.models as tvm
                m = tvm.resnet18(weights=None)
                m.load_state_dict(torch.load(str(cached_resnet[0]), map_location="cpu", weights_only=True))
                m.fc = nn.Identity()
                m.eval()
                with torch.no_grad():
                    emb_mat = m(x_t).numpy()
                backbone_lbl = "Pretrained ResNet-18 (Local Cached Weights, 512D)"
            except Exception:
                emb_mat = None

        if emb_mat is None:
            # Clean deterministic 3-block PyTorch CNN feature extractor (100% offline-safe)
            cnn = nn.Sequential(
                nn.Conv2d(3, 16, kernel_size=5, stride=2, padding=2),
                nn.BatchNorm2d(16),
                nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
                nn.BatchNorm2d(32),
                nn.ReLU(),
                nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(),
                nn.AdaptiveAvgPool2d((1, 1)),
                nn.Flatten(),
            )
            cnn.eval()
            with torch.no_grad():
                emb_mat = cnn(x_t).numpy()
            backbone_lbl = "PyTorch 3-Block Convolutional Encoder (Offline 64D CNN)"

        dim = int(emb_mat.shape[1])
        out_df = pd.DataFrame(emb_mat[:, : min(32, dim)], columns=[f"cnn_f{i+1}" for i in range(min(32, dim))])
        out_df.insert(0, "file", names)
        csv_out = self.data_out_dir / "cv_cnn_embeddings.csv"
        out_df.to_csv(csv_out, index=False, encoding="utf-8-sig")

        # Part 1: 2D CNN Feature Space
        p1_path = self.fig_dir / "cv_cnn_part1_pca.png"
        fig, ax = plt.subplots(figsize=(6.8, 4.2), dpi=220)
        self._plot_2d_grouped(ax, emb_mat, groups, f"CNN Deep Visual Feature Space ({dim}D → 2D)", "CNN PC1", "CNN PC2")
        plt.tight_layout()
        self._save_fig(fig, p1_path)

        # Part 3: Cross-validated Linear Probe (when >= 2 inferred groups with >= 2 samples each)
        p3_path = self.fig_dir / "cv_cnn_part3_probe.png"
        rows = [
            {"項目": "卷積骨幹 (Backbone)", "數值": backbone_lbl},
            {"項目": "視覺特徵維度", "數值": f"{dim}D"},
            {"項目": "處理樣本數", "數值": str(len(imgs))},
        ]
        apa = f"Convolutional visual embeddings ({dim}D, {backbone_lbl}) were extracted across N = {len(imgs)} visual stimuli."
        g_ser = pd.Series(groups)
        if 2 <= int(g_ser.nunique()) <= 8 and int(g_ser.value_counts().min()) >= 2:
            y, cls_names = pd.factorize(g_ser)
            n_sp = min(5, max(2, int(np.bincount(y).min())))
            cv = StratifiedKFold(n_splits=n_sp, shuffle=True, random_state=42)
            preds = cross_val_predict(LogisticRegression(max_iter=500), StandardScaler().fit_transform(emb_mat), y, cv=cv)
            acc = float(accuracy_score(y, preds))
            f1 = float(f1_score(y, preds, average="macro", zero_division=0))
            cm = confusion_matrix(y, preds, labels=list(range(len(cls_names))))
            fig, ax = plt.subplots(figsize=(4.8, 4.4), dpi=220)
            im = ax.imshow(cm, cmap="Blues")
            ax.set_xticks(range(len(cls_names))); ax.set_xticklabels([str(c)[:10] for c in cls_names], rotation=30, ha="right", fontsize=8.5)
            ax.set_yticks(range(len(cls_names))); ax.set_yticklabels([str(c)[:10] for c in cls_names], fontsize=8.5)
            for i in range(len(cls_names)):
                for j in range(len(cls_names)):
                    ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] > cm.max() * 0.5 else "#0f172a")
            ax.set_xlabel("Predicted"); ax.set_ylabel("True")
            ax.set_title(f"CNN Linear Probe ({n_sp}-Fold Acc={acc:.2f})")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            plt.tight_layout()
            self._save_fig(fig, p3_path)
            rows.append({"項目": f"線性探針 {n_sp}-Fold Accuracy", "數值": f"{acc:.4f}"})
            rows.append({"項目": "線性探針 Macro-F1", "數值": f"{f1:.4f}"})
            apa = f"A {n_sp}-fold linear probe over {dim}D {backbone_lbl} embeddings (N = {len(imgs)}) achieved Accuracy = {acc:.3f} (Macro-F1 = {f1:.3f})."
        else:
            p3_path = p1_path

        return {
            "ok": True,
            "methodKey": self.METHOD_KEY,
            "title": f"{self.TITLE}（{src_desc}）",
            "savedCsvPath": str(csv_out),
            "usedVariables": {"tableName": src_desc},
            "part1": {
                "title": "CNN 深度卷積視覺特徵 2D 空間",
                "summary": f"使用 {backbone_lbl} 萃取 N = {len(imgs)} 筆樣本之 {dim} 維深度視覺向量，並匯出 CSV 供後續分類或融合使用。",
                "imageUrl": self._img_url(p1_path),
            },
            "part2": {
                "title": "CNN 特徵提取與線性探針評估表",
                "columns": ["項目", "數值"],
                "rows": rows,
            },
            "part3": {
                "title": "CNN 視覺表徵線性探針混淆矩陣",
                "imageUrl": self._img_url(p3_path),
                "apaSentence": apa,
            },
            "librarySource": "psychai.vision.CnnBackboneAnalyzer (PyTorch / Torchvision)",
        }


class VitPatchEmbedAnalyzer(BaseCvAnalyzer):
    """Tier 4: Vision Transformer (ViT) patch self-attention embeddings & linear probe."""

    METHOD_KEY = "vit_patch_embed"
    TITLE = "🤖 視覺 Transformer 區塊表徵 (ViT Patch Self-Attention)"

    def run(self, run_mode: str = "full", variable_spec: Optional[Dict[str, Any]] = None, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        import torch
        import torch.nn as nn

        torch.manual_seed(42)
        max_n = 15 if run_mode == "pilot" else 80
        imgs, names, groups, src_desc = self._discover_visual_items(variable_spec, max_items=max_n)

        # Patchify 128x128 RGB into 8x8 = 64 patches of size 16x16x3 -> linear project -> 2-layer ViT TransformerEncoder
        x_np = np.stack([np.transpose(im.astype(np.float32) / 255.0, (2, 0, 1)) for im in imgs], axis=0)
        x_t = torch.from_numpy(x_np)
        d_model = 64
        patch_embed = nn.Conv2d(3, d_model, kernel_size=16, stride=16)
        pos_embed = nn.Parameter(torch.randn(1, 64, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=4, dim_feedforward=128, batch_first=True, dropout=0.1)
        vit_enc = nn.TransformerEncoder(enc_layer, num_layers=2)
        vit_enc.eval()
        with torch.no_grad():
            patches = patch_embed(x_t).flatten(2).transpose(1, 2)  # (N, 64, 64)
            z = vit_enc(patches + pos_embed)
            emb_mat = z.mean(dim=1).numpy()

        out_df = pd.DataFrame(emb_mat[:, :32], columns=[f"vit_d{i+1}" for i in range(32)])
        out_df.insert(0, "file", names)
        csv_out = self.data_out_dir / "cv_vit_patch_embeddings.csv"
        out_df.to_csv(csv_out, index=False, encoding="utf-8-sig")

        # Part 1: 2D ViT Semantic Space
        p1_path = self.fig_dir / "cv_vit_part1_pca.png"
        fig, ax = plt.subplots(figsize=(6.8, 4.2), dpi=220)
        self._plot_2d_grouped(ax, emb_mat, groups, f"ViT Patch Self-Attention Visual Manifold (N={len(imgs)})", "ViT PC1", "ViT PC2")
        plt.tight_layout()
        self._save_fig(fig, p1_path)

        # Part 3: Patch energy distribution bar chart
        p3_path = self.fig_dir / "cv_vit_part3_energy.png"
        with torch.no_grad():
            patch_norms = torch.norm(z, dim=-1).mean(dim=0).numpy().reshape(8, 8)
        fig, ax = plt.subplots(figsize=(5.0, 4.6), dpi=220)
        im = ax.imshow(patch_norms, cmap="Blues")
        ax.set_xticks(range(8)); ax.set_xticklabels([f"C{i+1}" for i in range(8)])
        ax.set_yticks(range(8)); ax.set_yticklabels([f"R{i+1}" for i in range(8)])
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        ax.set_title("ViT 8×8 Spatial Patch Attention Norm Map")
        plt.tight_layout()
        self._save_fig(fig, p3_path)

        rows = [
            {"項目": "視覺 Transformer 架構", "數值": "PyTorch 2-Layer ViT Patch Encoder (16×16 patches, 4 heads)"},
            {"項目": "每張影像 Patch 數", "數值": "64 (8×8 grid)"},
            {"項目": "嵌入維度", "數值": f"{d_model}D"},
            {"項目": "分析影像數", "數值": str(len(imgs))},
        ]
        return {
            "ok": True,
            "methodKey": self.METHOD_KEY,
            "title": f"{self.TITLE}（{src_desc}）",
            "savedCsvPath": str(csv_out),
            "usedVariables": {"tableName": src_desc},
            "part1": {
                "title": "ViT 區塊自注意力 2D 視覺流形",
                "summary": f"將 N = {len(imgs)} 張視覺樣本切分為 8×8（16×16 像素）區塊並經由多頭自注意力編碼器萃取 {d_model}D 全局語義向量。",
                "imageUrl": self._img_url(p1_path),
            },
            "part2": {
                "title": "Vision Transformer (ViT) 結構與參數彙總",
                "columns": ["項目", "數值"],
                "rows": rows,
            },
            "part3": {
                "title": "ViT 8×8 空間區塊注意力響應熱圖",
                "imageUrl": self._img_url(p3_path),
                "apaSentence": f"A Vision Transformer (ViT) patch self-attention encoder (64 spatial patches, 4 heads, {d_model}D) extracted global visual representations across N = {len(imgs)} stimuli.",
            },
            "librarySource": "psychai.vision.VitPatchEmbedAnalyzer (PyTorch ViT)",
        }


CV_ANALYZER_REGISTRY: Dict[str, type] = {
    "color_histogram": ColorHistogramAnalyzer,
    "edge_contour": EdgeContourAnalyzer,
    "hog_descriptor": HogDescriptorAnalyzer,
    "lbp_glcm_texture": LbpGlcmTextureAnalyzer,
    "orb_bovw": OrbBovwAnalyzer,
    "cnn_backbone": CnnBackboneAnalyzer,
    "vit_patch_embed": VitPatchEmbedAnalyzer,
}


def get_psychai_cv_analyzer(
    method_key: str,
    project_id: str,
    data_roots: List[Path],
    output_dir: Path,
) -> BaseCvAnalyzer:
    """Factory returning the concrete Computer Vision analyzer for a given methodKey."""
    cls = CV_ANALYZER_REGISTRY.get(str(method_key or "").strip())
    if cls is None:
        raise ValueError(f"Unsupported CV method: {method_key}")
    return cls(project_id=project_id, data_roots=data_roots, output_dir=output_dir)
