# Copyright (c) 2026 Ivan Liu.
# Licensed under the GNU Affero General Public License v3.0 (AGPL-3.0).
"""Reusable openSMILE GeMAPS + Librosa Speech Acoustics Analyzer for psychai.

Matches the exact feature definitions from llm_moral_emotion/feature_extraction/1_speech_acoustics.ipynb
and final/experiment_10_13.ipynb (openSMILE GeMAPS Functionals + Librosa ZCR/Spectral/MFCC).
"""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import quote

import librosa
import librosa.display
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import opensmile
import pandas as pd

from psychai.feature.modality_analyzer import BaseModalityAnalyzer


class OpenSmileSpeechAnalyzer(BaseModalityAnalyzer):
    """Reusable OOP Speech Acoustics Analyzer using openSMILE GeMAPS + Librosa."""

    AUDIO_VIDEO_EXTS = {".wav", ".mp3", ".flac", ".m4a", ".ogg", ".mp4", ".mov", ".avi", ".mkv"}

    # Exact 24 canonical openSMILE GeMAPS features from experiment_10_13.ipynb Cell 15 + 10 Librosa features
    GEMAPS_COLS: List[Tuple[str, str]] = [
        ("F0semitoneFrom27.5Hz_sma3nz_amean", "基頻 F0 均值 (GeMAPS)"),
        ("F0semitoneFrom27.5Hz_sma3nz_stddevNorm", "基頻 F0 正規化標準差"),
        ("F0semitoneFrom27.5Hz_sma3nz_percentile20.0", "基頻 F0 第 20 百分位"),
        ("F0semitoneFrom27.5Hz_sma3nz_percentile50.0", "基頻 F0 中位數 (P50)"),
        ("F0semitoneFrom27.5Hz_sma3nz_percentile80.0", "基頻 F0 第 80 百分位"),
        ("F0semitoneFrom27.5Hz_sma3nz_pctlrange0-2", "基頻 F0 四分位全距"),
        ("F0semitoneFrom27.5Hz_sma3nz_meanRisingSlope", "基頻上升斜率均值"),
        ("F0semitoneFrom27.5Hz_sma3nz_stddevRisingSlope", "基頻上升斜率標準差"),
        ("F0semitoneFrom27.5Hz_sma3nz_meanFallingSlope", "基頻下降斜率均值"),
        ("F0semitoneFrom27.5Hz_sma3nz_stddevFallingSlope", "基頻下降斜率標準差"),
        ("loudness_sma3_amean", "響度均值 (Loudness)"),
        ("loudness_sma3_stddevNorm", "響度變異度 (Loudness SD)"),
        ("jitterLocal_sma3nz_amean", "頻率微擾 Jitter 均值"),
        ("shimmerLocaldB_sma3nz_amean", "振幅微擾 Shimmer 均值"),
        ("HNRdBACF_sma3nz_amean", "諧噪比 HNR 均值"),
        ("logRelF0-H1-H2_sma3nz_amean", "發聲品質 H1-H2 均值"),
        ("logRelF0-H1-H2_sma3nz_stddevNorm", "發聲品質 H1-H2 變異度"),
        ("logRelF0-H1-A3_sma3nz_amean", "發聲品質 H1-A3 均值"),
        ("logRelF0-H1-A3_sma3nz_stddevNorm", "發聲品質 H1-A3 變異度"),
        ("spectralFlux_sma3_amean", "頻譜通量均值"),
    ]

    LIBROSA_COLS: List[Tuple[str, str]] = [
        ("zero_crossing_rate_mu", "過零率均值 (Librosa ZCR)"),
        ("zero_crossing_rate_std", "過零率標準差"),
        ("spectral_centroid_mu", "頻譜質心均值 (Hz)"),
        ("spectral_centroid_std", "頻譜質心標準差"),
        ("spectral_bandwidth_mu", "頻譜帶寬均值 (Hz)"),
        ("spectral_bandwidth_std", "頻譜帶寬標準差"),
        ("mfcc_1_mu", "MFCC-1 均值"),
        ("mfcc_1_std", "MFCC-1 標準差"),
        ("mfcc_2_mu", "MFCC-2 均值"),
        ("mfcc_2_std", "MFCC-2 標準差"),
    ]

    def __init__(
        self, project_id: str = "default", data_roots: Optional[List[Path]] = None, output_dir: Optional[Path] = None
    ) -> None:
        super().__init__(project_id=project_id, data_roots=data_roots, output_dir=output_dir)
        self._smile = None

    def _get_smile(self) -> opensmile.Smile:
        if self._smile is None:
            self._smile = opensmile.Smile(
                feature_set=opensmile.FeatureSet.GeMAPSv01b,
                feature_level=opensmile.FeatureLevel.Functionals,
            )
        return self._smile

    def _discover_audio_video_files(self) -> List[Path]:
        found, seen = [], set()
        for root in self.data_roots:
            cands = [root] if root.is_file() else sorted(root.rglob("*"))
            for p in cands:
                if not p.is_file() or self._is_excluded(p):
                    continue
                if p.suffix.lower() in self.AUDIO_VIDEO_EXTS:
                    rp = str(p.resolve())
                    if rp not in seen:
                        seen.add(rp)
                        found.append(p)
        # Prioritize pure audio files & speech/video_audio folders ahead of silent gait/thermal videos
        pure_audio_exts = {".wav", ".mp3", ".flac", ".m4a", ".ogg"}
        speech_hints = ("audio", "speech", "voice", "sound", "wav", "crema", "ravdess", "video_audio")
        silent_hints = ("gait", "walk", "thermal", "infrared", "flir", "skeleton")

        def _priority(p: Path) -> Tuple[int, str]:
            low = str(p).lower()
            if p.suffix.lower() in pure_audio_exts:
                return (0, low)
            if any(h in low for h in speech_hints) and not any(s in low for s in silent_hints):
                return (1, low)
            if any(s in low for s in silent_hints):
                return (3, low)
            return (2, low)

        found.sort(key=_priority)
        return found

    @staticmethod
    def _to_temp_wav(path: Path, max_sec: float = 45.0) -> Optional[Path]:
        if path.suffix.lower() == ".wav":
            return path
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
            tmp_wav = Path(tf.name)
        r = subprocess.run(
            ["ffmpeg", "-y", "-i", str(path), "-t", str(int(max_sec)), "-ac", "1", "-ar", "16000", str(tmp_wav)],
            capture_output=True,
            timeout=25,
        )
        if r.returncode != 0 or not tmp_wav.exists() or tmp_wav.stat().st_size < 1000:
            tmp_wav.unlink(missing_ok=True)
            return None
        return tmp_wav

    def _extract_single_wav(self, wav_path: Path) -> Tuple[np.ndarray, int, Dict[str, float]]:
        y, sr = librosa.load(str(wav_path), sr=16000, mono=True, duration=45.0)
        if len(y) < 1600:
            raise ValueError("音訊長度不足 0.1 秒")
        feats: Dict[str, float] = {}
        # 1. openSMILE GeMAPS Functionals
        df_sm = self._get_smile().process_file(str(wav_path))
        if not df_sm.empty:
            row_sm = df_sm.iloc[0]
            for col, _ in self.GEMAPS_COLS:
                if col in row_sm.index and pd.notna(row_sm[col]):
                    feats[col] = round(float(row_sm[col]), 5)
        # 2. Librosa features (exact 1_speech_acoustics.ipynb naming)
        zcr = librosa.feature.zero_crossing_rate(y)[0]
        sc = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
        sb = librosa.feature.spectral_bandwidth(y=y, sr=sr)[0]
        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=4)
        feats["zero_crossing_rate_mu"] = round(float(np.mean(zcr)), 5)
        feats["zero_crossing_rate_std"] = round(float(np.std(zcr)), 5)
        feats["spectral_centroid_mu"] = round(float(np.mean(sc)), 2)
        feats["spectral_centroid_std"] = round(float(np.std(sc)), 2)
        feats["spectral_bandwidth_mu"] = round(float(np.mean(sb)), 2)
        feats["spectral_bandwidth_std"] = round(float(np.std(sb)), 2)
        for i in range(min(2, mfccs.shape[0])):
            feats[f"mfcc_{i + 1}_mu"] = round(float(np.mean(mfccs[i])), 4)
            feats[f"mfcc_{i + 1}_std"] = round(float(np.std(mfccs[i])), 4)
        return y, sr, feats

    def get_features(self, file_path: Optional[str] = None) -> pd.DataFrame:
        self.extract_all_features()
        return pd.read_csv(self.data_dir / "audio_features.csv")

    def generate_visual_demo(self, sample_path: Optional[str] = None) -> Dict[str, Any]:
        files = self._discover_audio_video_files()
        if not files:
            raise RuntimeError("找不到音訊／影片檔（.wav / .mp3 / .mp4），請先於階段 3 連結資料夾。")
        cands = ([Path(sample_path)] if (sample_path and Path(sample_path).exists()) else []) + files
        target, y, sr, feats = None, None, 16000, {}
        for cand in cands[:120]:
            wav_p = self._to_temp_wav(cand, max_sec=25.0)
            if wav_p is None:
                continue
            try:
                y, sr, feats = self._extract_single_wav(wav_p)
                target = cand
                break
            except Exception:
                continue
            finally:
                if wav_p != cand:
                    wav_p.unlink(missing_ok=True)
        if target is None or y is None:
            raise RuntimeError("掃描影音檔後未找到含有效音軌之檔案（靜音影片已自動略過）。")

        # 3-panel plot matching 1_speech_acoustics.ipynb: Waveform + Spectrogram + MFCC
        # Use fixed subplot margins so the HTML5 audio playhead aligns pixel-perfectly with x-axis time
        fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(7.6, 5.2), dpi=200)
        fig.subplots_adjust(left=0.11, right=0.98, top=0.93, bottom=0.09, hspace=0.42)
        dur_sec = float(len(y)) / float(max(sr, 1))
        librosa.display.waveshow(y, sr=sr, ax=ax1, color="#2563eb")
        ax1.set_xlim(0, dur_sec)
        ax1.set_title(
            f"openSMILE GeMAPS + Librosa — {target.name} ({dur_sec:.2f}s)", fontsize=10.5, fontweight="bold", loc="left"
        )
        ax1.set_ylabel("Amplitude")
        ax1.spines["top"].set_visible(False)
        ax1.spines["right"].set_visible(False)

        D = librosa.amplitude_to_db(np.abs(librosa.stft(y)), ref=np.max)
        librosa.display.specshow(D, sr=sr, x_axis="time", y_axis="hz", ax=ax2, cmap="viridis")
        ax2.set_xlim(0, dur_sec)
        ax2.set_ylabel("Freq (Hz)")

        mf = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
        librosa.display.specshow(mf, sr=sr, x_axis="time", ax=ax3, cmap="coolwarm")
        ax3.set_xlim(0, dur_sec)
        ax3.set_ylabel("MFCC")

        png_path = self.fig_dir / "audio_opensmile_demo.png"
        from psychai.visualization.figure_engine import PsychAIFigureEngine

        PsychAIFigureEngine.save_figure(fig, png_path, dpi=200)

        # Save a browser-playable WAV preview matching the exact displayed waveform y/sr
        import wave as _wave

        wav_preview = self.fig_dir / "audio_demo_preview.wav"
        y_clip = np.clip(y, -1.0, 1.0)
        pcm16 = (y_clip * 32767.0).astype(np.int16)
        with _wave.open(str(wav_preview), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(int(sr))
            wf.writeframes(pcm16.tobytes())

        return {
            "ok": True,
            "modality": "audio",
            "sampleFile": target.name,
            "samplePath": str(target),
            "sampleOptions": [{"path": str(f), "label": f.name} for f in files[:80]],
            "totalFilesDetected": len(files),
            "durationSec": round(dur_sec, 3),
            "plotLeftPct": 11.0,
            "plotRightPct": 98.0,
            "audioUrl": f"/api/fs/audio?path={quote(str(wav_preview.resolve()), safe='')}",
            "imageUrl": f"/api/fs/image?path={quote(str(png_path.resolve()), safe='')}",
            "sampleMetrics": {k: feats[k] for k in list(feats.keys())[:6]},
            "librarySource": "psychai.speech_acoustics.feature_extractor.opensmile_analyzer.OpenSmileSpeechAnalyzer",
        }

    def extract_all_features(
        self, max_frames_per_video: int = 10, run_mode: str = "full", max_samples: Optional[int] = None
    ) -> Dict[str, Any]:
        files = self._discover_audio_video_files()
        if not files:
            raise RuntimeError("找不到音訊／影片檔可供提取。")
        csv_path = self.data_dir / "audio_features.csv"
        existing_rows, done_keys = self.load_cached_feature_rows(csv_path, key_col="filename")
        limit = int(max_samples) if max_samples is not None else (3 if run_mode == "pilot" else None)

        new_rows: List[Dict[str, Any]] = []
        for f in files:
            if f.name in done_keys:
                continue
            if limit is not None and (len(existing_rows) + len(new_rows)) >= limit:
                break
            wav_p = self._to_temp_wav(f, max_sec=45.0)
            if wav_p is None:
                continue
            try:
                _, _, ft = self._extract_single_wav(wav_p)
                new_rows.append({"pid": self.normalize_pid(f.name), "filename": f.name, **ft})
            except Exception:
                continue
            finally:
                if wav_p != f:
                    wav_p.unlink(missing_ok=True)

        rows = existing_rows + new_rows
        if not rows:
            raise RuntimeError("未能從任何檔案提取有效語音聲學特徵。")
        df_all = pd.DataFrame(rows)
        df_all.to_csv(csv_path, index=False, encoding="utf-8-sig")

        all_specs = [(c, lbl) for c, lbl in self.GEMAPS_COLS + self.LIBROSA_COLS if c in df_all.columns]
        summary = []
        for col, lbl in all_specs:
            ser = pd.to_numeric(df_all[col], errors="coerce").dropna()
            if len(ser):
                summary.append(
                    {
                        "feature": col,
                        "label": lbl,
                        "mean": round(float(ser.mean()), 4),
                        "std": round(float(ser.std(ddof=1)), 4) if len(ser) > 1 else 0.0,
                        "min": round(float(ser.min()), 4),
                        "max": round(float(ser.max()), 4),
                    }
                )
        return {
            "ok": True,
            "modality": "audio",
            "runMode": run_mode,
            "skippedCachedCount": len(existing_rows),
            "newlyProcessedCount": len(new_rows),
            "fileCount": len(rows),
            "featureCount": len(summary),
            "csvPath": str(csv_path),
            "csvRelPath": f"psychai_outputs/data/{csv_path.name}",
            "featureSummary": summary,
            "librarySource": "psychai.speech_acoustics.feature_extractor.opensmile_analyzer.OpenSmileSpeechAnalyzer",
        }

    def analyze_univariate(self, dv_file: Optional[str] = None, dv_column: Optional[str] = None) -> Dict[str, Any]:
        csv_path = self.data_dir / "audio_features.csv"
        if not csv_path.exists():
            raise RuntimeError("尚未提取語音聲學特徵，請先執行步驟 2。")
        df_feat = pd.read_csv(csv_path)
        specs = [
            (c, lbl, "靜態" if c.endswith(("_amean", "_mu")) else "動態")
            for c, lbl in (self.GEMAPS_COLS + self.LIBROSA_COLS)
            if c in df_feat.columns
        ]
        return self.run_univariate_analysis(
            df_feat=df_feat, feature_specs=specs, prefix="audio", dv_file=dv_file, dv_column=dv_column
        )
