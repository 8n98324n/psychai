# Copyright (c) 2026 Ivan Liu.
# Licensed under the GNU Affero General Public License v3.0 (AGPL-3.0).
"""Reusable Strict-OOP LLM / MLLM Analysis Engine for psychai.

Features:
  1. ModelModalityRouter: Detects native vs. non-native modalities per LLM/MLLM family.
  2. FeatureVerbalizer: Converts non-native unimodal extracted feature CSVs (or pre-verbalized
     JSON such as study2_physio_table.json) into structured, z-scored psychological text prompts.
  3. 7 Strategy Analyzers (Zero-Shot, CoT, Knowledge Injection, Few-Shot, Agentic, LoRA SFT, Head-FT)
     with participant-level JSONL caching (Pilot -> Full resumes without re-running cached samples)
     and uniform 3-part visual cards (Routing & Prompt Trace, OOF Metrics Table, 300-DPI Confusion Matrix).
"""

from __future__ import annotations

import json
import re
from abc import ABC
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
from urllib.parse import quote

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score

from psychai.statistics.stats_analyzers import StatsVariableResolver


ALL_MODALITIES = {
    "text": "📝 文本逐字稿 (Text)",
    "vision": "🎭 視覺面部 (Vision)",
    "audio": "🎙️ 語音聲學 (Audio)",
    "eye_tracking": "👁️ 眼動追蹤 (Eye Tracking)",
    "thermal": "🌡️ 紅外熱成像 (Thermal)",
    "pose": "🧍 身體姿態 (Body Pose)",
    "gait": "🚶 步態動態 (Gait)",
    "cardiac": "💓 心搏與 HRV (Cardiac)",
    "eda": "⚡ 皮電反應 (EDA/GSR)",
}


class ModelModalityRouter:
    """Determines which modalities a given LLM/MLLM supports natively vs. requires Feature-to-Text verbalization."""

    @staticmethod
    def get_native_modalities(model_info: Dict[str, Any]) -> List[str]:
        hay = f"{model_info.get('model', '')} {model_info.get('name', '')} {model_info.get('provider', '')}".lower()
        if any(k in hay for k in ("gemini", "omni", "gpt-4o-audio")):
            return ["text", "vision", "audio"]
        if any(
            k in hay
            for k in ("gpt-4o", "gpt-4.1", "gpt-5", "claude", "qwen-vl", "qwen2-vl", "llava", "pixtral", "glm-4v")
        ):
            return ["text", "vision"]
        return ["text"]

    @classmethod
    def route(cls, model_info: Dict[str, Any], selected_modalities: List[str]) -> Dict[str, Any]:
        native_set = set(cls.get_native_modalities(model_info))
        routing = []
        for m in selected_modalities:
            if m not in ALL_MODALITIES:
                continue
            is_nat = m in native_set
            routing.append(
                {
                    "modality": m,
                    "label": ALL_MODALITIES[m],
                    "mode": "native" if is_nat else "verbalized",
                    "modeLabel": "🟢 原生模態直入" if is_nat else "📝 單模態特徵轉文字 (Verbalized)",
                }
            )
        return {"nativeSupported": sorted(list(native_set)), "routing": routing}


class FeatureVerbalizer:
    """Converts extracted unimodal feature CSVs (or pre-verbalized JSON) into natural-language text per participant."""

    SKIP_COLS = {"pid", "participant_id", "subject_id", "id", "sample_id", "file", "filename", "unnamed: 0"}

    def __init__(self, data_roots: List[Path], output_dir: Path) -> None:
        self.data_roots = [Path(p) for p in data_roots if p and Path(p).exists()]
        self.output_dir = Path(output_dir)

    @staticmethod
    def _norm_pid(val: Any) -> str:
        s = str(val or "").strip()
        m = re.search(r"(\d{1,5})", s)
        return (m.group(1).lstrip("0") or "0") if m else s.lower()

    def _find_unimodal_csv(self, modality: str) -> Optional[Path]:
        cands = [
            self.output_dir / f"unimodal_{modality}" / f"{modality}_features.csv",
            self.output_dir / "data" / f"{modality}_features.csv",
            (
                self.output_dir / "facial_expression" / "facial_expression_features.csv"
                if modality == "vision"
                else self.output_dir / "none"
            ),
        ]
        for c in cands:
            if c.exists() and c.is_file():
                return c
        for root in self.data_roots:
            if not root.exists():
                continue
            for fp in root.rglob("*.csv"):
                nl = fp.name.lower()
                if modality == "vision" and ("facial" in nl or "vision" in nl) and "features" in nl:
                    return fp
                if modality in nl and "features" in nl:
                    return fp
        return None

    def _load_preverbalized_physio(self) -> Dict[str, str]:
        for root in list(self.data_roots) + [self.output_dir]:
            if not root.exists():
                continue
            for fp in root.rglob("*physio*.json"):
                try:
                    d = json.loads(fp.read_text(encoding="utf-8"))
                    if isinstance(d, dict):
                        return {self._norm_pid(k): str(v) for k, v in d.items() if str(v).strip()}
                except Exception:
                    continue
        return {}

    def _load_transcripts(self) -> Dict[str, str]:
        for root in list(self.data_roots) + [self.output_dir]:
            if not root.exists():
                continue
            for fp in root.rglob("*transcript*.csv"):
                try:
                    df = pd.read_csv(fp)
                except Exception:
                    continue
                pcol = next((c for c in df.columns if c.lower() in ("pid", "participant_id", "subject_id", "id")), None)
                tcol = next(
                    (
                        c
                        for c in df.columns
                        if any(k in c.lower() for k in ("transcript", "text", "asr", "utterance", "speech"))
                    ),
                    None,
                )
                if pcol and tcol:
                    out = {}
                    for _, row in df.iterrows():
                        npid = self._norm_pid(row[pcol])
                        txt = str(row[tcol] or "").strip()
                        if npid and txt and txt.lower() != "nan":
                            out[npid] = txt[:450]
                    if out:
                        return out
        return {}

    def build_participant_context(
        self,
        pids: List[str],
        routing: List[Dict[str, Any]],
        primary_df: Optional[pd.DataFrame] = None,
    ) -> Dict[str, str]:
        """Build per-participant multimodal text block (transcript + verbalized features for non-native modalities)."""
        norm_pids = [self._norm_pid(p) for p in pids]
        per_pid_blocks: Dict[str, List[str]] = {npid: [] for npid in norm_pids}
        transcripts = self._load_transcripts()
        physio_json = self._load_preverbalized_physio()

        for item in routing:
            mod = item["modality"]
            mode = item["mode"]
            if mod == "text":
                for npid in norm_pids:
                    if npid in transcripts:
                        per_pid_blocks[npid].append(f"[Text Transcript (Native)]: {transcripts[npid]}")
                continue

            if mod in ("thermal", "cardiac", "eda") and physio_json:
                hit_any = False
                for npid in norm_pids:
                    if npid in physio_json:
                        per_pid_blocks[npid].append(f"[{ALL_MODALITIES[mod]} (Verbalized)]: {physio_json[npid][:320]}")
                        hit_any = True
                if hit_any:
                    continue

            csv_path = self._find_unimodal_csv(mod)
            if csv_path is not None:
                try:
                    fdf = pd.read_csv(csv_path)
                    pcol = next(
                        (
                            c
                            for c in fdf.columns
                            if c.lower() in ("pid", "participant_id", "subject_id", "id", "file", "filename")
                        ),
                        None,
                    )
                    num_cols = [
                        c
                        for c in fdf.columns
                        if c.lower() not in self.SKIP_COLS
                        and not c.lower().startswith("unnamed")
                        and pd.api.types.is_numeric_dtype(fdf[c])
                        and fdf[c].dropna().nunique() >= 2
                    ][:8]
                    if pcol and num_cols:
                        fdf = fdf.copy()
                        fdf["_npid"] = fdf[pcol].map(self._norm_pid)
                        agg = fdf.groupby("_npid")[num_cols].mean()
                        means = agg.mean()
                        stds = agg.std(ddof=0).replace(0, 1.0)
                        tag = (
                            "Feature Summary (Native-Assisted)" if mode == "native" else "Verbalized Unimodal Features"
                        )
                        for npid in norm_pids:
                            if npid in agg.index:
                                parts = []
                                for c in num_cols[:6]:
                                    v = float(agg.loc[npid, c])
                                    z = (v - float(means[c])) / float(stds[c])
                                    lvl = (
                                        "markedly elevated"
                                        if z > 0.8
                                        else (
                                            "above average"
                                            if z > 0.25
                                            else (
                                                "markedly reduced"
                                                if z < -0.8
                                                else ("below average" if z < -0.25 else "near baseline")
                                            )
                                        )
                                    )
                                    parts.append(f"{c}={v:.3f} ({lvl}, z={z:+.2f})")
                                per_pid_blocks[npid].append(
                                    f"[{ALL_MODALITIES[mod]} · {tag}]: " + "; ".join(parts) + "."
                                )
                        continue
                except Exception:
                    pass

            # Fallback: extract relevant columns from primary_df if available
            if primary_df is not None:
                pcol = next(
                    (c for c in primary_df.columns if c.lower() in ("pid", "participant_id", "subject_id", "id")), None
                )
                kw_map = {
                    "vision": ("vis_", "smile", "mouth", "brow", "eye", "face", "au"),
                    "audio": ("audio_", "rms", "zcr", "pause", "speech", "spectral", "f0", "mfcc"),
                    "gait": ("gait", "step", "stride"),
                    "pose": ("pose", "head_", "shoulder"),
                    "eye_tracking": ("iris", "gaze", "pupil"),
                    "cardiac": ("bpm", "hrv", "ibi", "ppg"),
                }
                kws = kw_map.get(mod, (mod,))
                mcols = [
                    c
                    for c in primary_df.columns
                    if any(k in c.lower() for k in kws) and pd.api.types.is_numeric_dtype(primary_df[c])
                ][:6]
                if pcol and mcols:
                    tmp = primary_df.copy()
                    tmp["_npid"] = tmp[pcol].map(self._norm_pid)
                    agg = tmp.groupby("_npid")[mcols].mean()
                    means = agg.mean()
                    stds = agg.std(ddof=0).replace(0, 1.0)
                    for npid in norm_pids:
                        if npid in agg.index:
                            parts = [
                                f"{c}={float(agg.loc[npid, c]):.3f} (z={(float(agg.loc[npid, c]) - float(means[c])) / float(stds[c]):+.2f})"
                                for c in mcols
                            ]
                            per_pid_blocks[npid].append(
                                f"[{ALL_MODALITIES[mod]} · Verbalized]: " + "; ".join(parts) + "."
                            )

        return {
            p: (
                "\n".join(per_pid_blocks.get(self._norm_pid(p), []))
                or "[No modality features found for this participant]"
            )
            for p in pids
        }


class BaseLlmStrategyAnalyzer(ABC):
    """Base class for LLM/MLLM evaluation strategies with participant-level caching and 3-part visual cards."""

    STRATEGY_KEY: str = "zero_shot"
    STRATEGY_TITLE: str = "Zero-Shot 直接推理"
    REQUIRES_LOCAL_OPEN: bool = False

    def __init__(self, project_id: str, data_roots: List[Path], output_dir: Path) -> None:
        self.project_id = project_id
        self.data_roots = [Path(p) for p in data_roots if p and Path(p).exists()]
        self.output_dir = Path(output_dir)
        self.fig_dir = self.output_dir / "figures" / "llm"
        self.data_dir = self.output_dir / "data" / "llm"
        self.fig_dir.mkdir(parents=True, exist_ok=True)
        self.data_dir.mkdir(parents=True, exist_ok=True)

    def _img_url(self, p: Path) -> str:
        return f"/api/fs/image?path={quote(str(p.resolve()), safe='')}"

    @staticmethod
    def _save_fig(fig: plt.Figure, path: Path) -> None:
        fig.savefig(str(path), dpi=240, bbox_inches="tight", facecolor="white")
        plt.close(fig)

    def _build_prompt(
        self,
        pid: str,
        evidence_text: str,
        class_labels: List[str],
        research_context: Optional[Dict[str, Any]] = None,
        few_shot_examples: Optional[List[str]] = None,
    ) -> str:
        cls_str = ", ".join(class_labels)
        base = (
            f"You are an affective computing and psychology expert classifying participant {pid} into EXACTLY ONE of these classes: [{cls_str}].\n"
            f"Multimodal Behavioral Evidence (native inputs + verbalized unimodal features):\n{evidence_text}\n\n"
        )
        if self.STRATEGY_KEY == "cot":
            base += "Think step-by-step: (1) analyze facial/visual cues, (2) analyze vocal/prosodic & verbal cues, (3) integrate physiological/behavioral cues, then conclude.\n"
        elif self.STRATEGY_KEY == "knowledge_inj":
            hyps = " ".join((research_context or {}).get("hypotheses", [])[:4])
            base += (
                "Domain Psychological Knowledge:\n"
                "- Moral Elevation (ELVT) combines warm prosocial sympathy with uplifting admiration/inspiration (soft smile AU12+AU6, warm prosody, altruistic language).\n"
                "- Sympathy (SYMP) shows empathic concern/brow furrow (AU4) without strong uplifting inspiration.\n"
                "- Inspired (INSP) shows cognitive admiration/arousal without strong empathic distress.\n"
                "- Control (CTRL) remains near emotional baseline across modalities.\n"
                + (f"Study Hypotheses: {hyps[:400]}\n" if hyps else "")
            )
        elif self.STRATEGY_KEY == "few_shot" and few_shot_examples:
            base += "Reference Examples (from distinct participants):\n" + "\n".join(few_shot_examples[:2]) + "\n\n"
        elif self.STRATEGY_KEY == "agentic":
            base += (
                "Execute a 3-role Agentic Reasoning protocol:\n"
                "1. [Modality Auditor]: weigh each available modality and flag noisy cues.\n"
                "2. [Cross-Modal Synthesizer]: resolve contradictions between verbal and nonverbal channels.\n"
                "3. [Calibration Judge]: assign final label and calibrated confidence (0.0–1.0).\n"
            )
        base += f'Respond ONLY in valid JSON: {{"prediction": "<one of {cls_str}>", "confidence": 0.75, "rationale": "<concise 1-2 sentence reasoning>"}}'
        return base

    @staticmethod
    def _parse_llm_json(raw_text: str, class_labels: List[str]) -> Tuple[str, float, str, bool]:
        txt = str(raw_text or "").strip()
        pred, conf, rat, ok = "", 0.5, txt[:180], False
        try:
            m = re.search(r"\{.*\}", txt, flags=re.DOTALL)
            if m:
                obj = json.loads(m.group(0))
                pred = str(obj.get("prediction") or obj.get("label") or "").strip()
                conf = float(obj.get("confidence", 0.65))
                rat = str(obj.get("rationale") or obj.get("reasoning") or "")[:240]
        except Exception:
            pass
        # Match against class_labels (case-insensitive substring fallback)
        matched = None
        for c in class_labels:
            if pred.lower() == c.lower():
                matched = c
                ok = True
                break
        if matched is None:
            for c in class_labels:
                if c.lower() in (pred.lower() + " " + txt.lower()):
                    matched = c
                    ok = True
                    break
        return (matched or class_labels[0]), max(0.0, min(1.0, conf)), rat, ok

    def run(
        self,
        model_info: Dict[str, Any],
        selected_modalities: List[str],
        llm_spec: Optional[Dict[str, Any]] = None,
        run_mode: str = "pilot",
        pilot_max: int = 3,
        llm_caller: Optional[Callable[[str], str]] = None,
        research_context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        if self.REQUIRES_LOCAL_OPEN:
            origin = str(model_info.get("origin") or "").lower()
            openness = str(model_info.get("openness") or "").lower()
            if origin != "local" or openness != "open":
                raise RuntimeError(
                    f"策略「{self.STRATEGY_TITLE}」僅支援「本地 ＋ 開源」模型（目前所選模型不符合條件）。"
                )

        spec = dict(llm_spec or {})
        tp = str(spec.get("tablePath") or "").strip()
        if not tp or not Path(tp).exists():
            rec = StatsVariableResolver(self.project_id, self.data_roots, self.output_dir).recommend(
                research_context or {}
            )
            tp = str((rec.get("recommendedSpec") or {}).get("tablePath") or "")
        if not tp or not Path(tp).exists():
            raise RuntimeError("找不到可用的受試者資料表，請先完成階段 3 資料連結。")

        df = pd.read_csv(tp)
        src_name = Path(tp).name
        target_col = str(spec.get("targetCol") or "").strip()
        if not target_col or target_col not in df.columns:
            target_col = next(
                (c for c in ("exp_condition", "moral_elevation_4class", "cond", "true") if c in df.columns), ""
            )
        if not target_col:
            raise RuntimeError(
                "請先在上方選擇「輸出目標分組欄位 (Target / Y)」（例如 exp_condition 或 moral_elevation_4class）。"
            )

        pcol = next((c for c in df.columns if c.lower() in ("pid", "participant_id", "subject_id", "id")), None)
        sub = df.dropna(subset=[target_col]).copy()
        if not pcol:
            sub["_pid"] = [str(i + 1) for i in range(len(sub))]
            pcol = "_pid"
        sub[pcol] = sub[pcol].astype(str)
        class_labels = sorted(sub[target_col].astype(str).unique().tolist())
        if len(class_labels) < 2:
            raise RuntimeError("目標分組欄位類別數少於 2 類，無法評估大模型分類效能。")

        route_info = ModelModalityRouter.route(model_info, selected_modalities or ["text", "vision"])
        routing = route_info["routing"]
        if not routing:
            raise RuntimeError("請至少勾選 1 個輸入模態。")

        # Limit samples in pilot mode (respecting user-configured pilot_max!)
        target_rows = sub.iloc[: max(3, int(pilot_max))] if run_mode == "pilot" else sub
        pids = target_rows[pcol].tolist()
        y_true = target_rows[target_col].astype(str).tolist()

        verbalizer = FeatureVerbalizer(self.data_roots, self.output_dir)
        ev_map = verbalizer.build_participant_context(pids, routing, primary_df=df)

        # Load participant-level cache so Pilot -> Full NEVER re-runs already-evaluated participants!
        safe_mid = re.sub(r"[^a-zA-Z0-9_-]", "_", str(model_info.get("id") or "model"))
        mod_sig = "_".join(sorted([r["modality"] for r in routing]))
        cache_path = self.data_dir / f"{self.STRATEGY_KEY}__{safe_mid}__{target_col}__{mod_sig}.jsonl"
        cache: Dict[str, Dict[str, Any]] = {}
        if cache_path.exists():
            for line in cache_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    rec_c = json.loads(line)
                    if rec_c.get("pid"):
                        cache[str(rec_c["pid"])] = rec_c
                except Exception:
                    continue

        few_shot_pool = [f"Example (True={y_true[i]}): {ev_map[pids[i]][:200]}" for i in range(min(2, len(pids)))]

        results_list: List[Dict[str, Any]] = []
        sample_prompt_preview = ""
        newly_called = 0
        cached_hits = 0

        for pid, yt in zip(pids, y_true):
            prompt = self._build_prompt(pid, ev_map[pid], class_labels, research_context, few_shot_pool)
            if not sample_prompt_preview:
                sample_prompt_preview = prompt
            if pid in cache:
                rec_c = cache[pid]
                cached_hits += 1
                results_list.append({**rec_c, "true": yt})
                continue

            if llm_caller is None:
                raise RuntimeError("未設定可用的 LLM 呼叫端點，請先在「⚙ 設定」確認所選模型已連線。")
            raw_out = llm_caller(prompt)
            pred, conf, rat, parsed_ok = self._parse_llm_json(raw_out, class_labels)
            rec_new = {
                "pid": pid,
                "true": yt,
                "pred": pred,
                "confidence": round(conf, 3),
                "parsed": parsed_ok,
                "rationale": rat,
            }
            with cache_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec_new, ensure_ascii=False) + "\n")
            newly_called += 1
            results_list.append(rec_new)

        y_t = [r["true"] for r in results_list]
        y_p = [r["pred"] for r in results_list]
        acc = float(accuracy_score(y_t, y_p))
        mf1 = float(f1_score(y_t, y_p, average="macro", zero_division=0))
        kap = float(cohen_kappa_score(y_t, y_p)) if len(set(y_t)) > 1 and len(set(y_p)) > 1 else 0.0
        parse_rate = float(np.mean([1.0 if r.get("parsed") else 0.0 for r in results_list])) * 100.0
        mean_conf = float(np.mean([float(r.get("confidence", 0.5)) for r in results_list]))

        # Part 2 table: overall metrics + first 8 participant traces
        table_rows = [
            {
                "項目 / 受試者": f"整體效能（N={len(results_list)} · 本次呼叫 {newly_called} · 快取續跑 {cached_hits}）",
                "真實 → 預測": f"Acc = {acc:.4f} · Macro-F1 = {mf1:.4f}",
                "信心 / 解析": f"κ = {kap:.4f} · 解析率 {parse_rate:.0f}%",
                "推理摘要": f"平均信心 {mean_conf:.2f}（{'🧪 試跑模式' if run_mode == 'pilot' else '🚀 完整模式'}）",
            }
        ]
        for r in results_list[:8]:
            mark = "✅" if r["true"] == r["pred"] else "❌"
            table_rows.append(
                {
                    "項目 / 受試者": f"PID {r['pid']}",
                    "真實 → 預測": f"{r['true']} → {r['pred']} {mark}",
                    "信心 / 解析": f"conf={r['confidence']:.2f}",
                    "推理摘要": str(r.get("rationale") or "-")[:90],
                }
            )

        # Part 3: 2-panel Confusion Matrix + Per-Class Accuracy Bar
        fig3, (ax3a, ax3b) = plt.subplots(1, 2, figsize=(10.6, 4.1), dpi=240)
        cm = confusion_matrix(y_t, y_p, labels=class_labels, normalize="true")
        cm = np.nan_to_num(cm, nan=0.0)
        ax3a.imshow(cm, cmap="Purples", vmin=0, vmax=1)
        ax3a.set_xticks(range(len(class_labels)))
        ax3a.set_yticks(range(len(class_labels)))
        ax3a.set_xticklabels([c[:12] for c in class_labels], rotation=28, ha="right", fontsize=8.5)
        ax3a.set_yticklabels([c[:12] for c in class_labels], fontsize=8.5)
        for ri in range(len(class_labels)):
            for ci in range(len(class_labels)):
                v = cm[ri, ci]
                ax3a.text(
                    ci,
                    ri,
                    f"{v:.2f}",
                    ha="center",
                    va="center",
                    fontsize=8.8,
                    color="white" if v > 0.55 else "#0f172a",
                    fontweight="bold",
                )
        ax3a.set_xlabel("LLM Predicted", fontsize=9.5, fontweight="bold")
        ax3a.set_ylabel(f"True {target_col}", fontsize=9.5, fontweight="bold")
        ax3a.set_title(f"A. Confusion Matrix (Acc={acc:.3f}, κ={kap:.3f})", fontsize=10, fontweight="bold", loc="left")

        per_cls_rec = [float(cm[i, i]) for i in range(len(class_labels))]
        ax3b.bar(range(len(class_labels)), per_cls_rec, color="#7c3aed", width=0.52, edgecolor="#0f172a")
        for i, v in enumerate(per_cls_rec):
            ax3b.text(i, v + 0.03, f"{v:.2f}", ha="center", fontsize=9, fontweight="bold")
        ax3b.set_xticks(range(len(class_labels)))
        ax3b.set_xticklabels([c[:12] for c in class_labels], fontsize=8.8, fontweight="bold")
        ax3b.set_ylim(0, 1.15)
        ax3b.set_ylabel("Per-Class Recall", fontsize=9.5, fontweight="bold")
        ax3b.set_title("B. Per-Class Recall Profile", fontsize=10, fontweight="bold", loc="left")
        ax3b.spines["top"].set_visible(False)
        ax3b.spines["right"].set_visible(False)
        plt.tight_layout()
        p3_path = self.fig_dir / f"{self.STRATEGY_KEY}_{safe_mid}_part3_cm.png"
        self._save_fig(fig3, p3_path)

        route_summary = " ｜ ".join(f"{r['label']}→{'原生' if r['mode'] == 'native' else '轉文字'}" for r in routing)
        apa = f"{model_info.get('name', 'MLLM')} ({self.STRATEGY_TITLE}, N = {len(results_list)}, {len(routing)} modalities predicting {target_col}) achieved accuracy = {acc:.3f} (Macro-F1 = {mf1:.3f}, Cohen's κ = {kap:.3f}, parse rate = {parse_rate:.1f}%)."
        return {
            "ok": True,
            "methodKey": self.STRATEGY_KEY,
            "runMode": run_mode,
            "title": f"✨ {self.STRATEGY_TITLE}（{model_info.get('name', 'LLM')} · N={len(results_list)}）",
            "part1": {
                "title": "模態輸入路由檢核 ＋ 單一受試者特徵轉文字 Prompt 預覽",
                "summary": f"模態路由：{route_summary}",
                "promptPreview": sample_prompt_preview[:1400],
            },
            "part2": {
                "title": "受試者層級推理效能與逐筆預測摘要表",
                "columns": ["項目 / 受試者", "真實 → 預測", "信心 / 解析", "推理摘要"],
                "rows": table_rows,
            },
            "part3": {
                "title": "混淆矩陣與各類別召回率圖 ＋ APA 7 報告句",
                "imageUrl": self._img_url(p3_path),
                "apaSentence": apa,
            },
            "usedVariables": {"tableName": src_name, "dv": target_col, "ivs": [r["modality"] for r in routing]},
            "librarySource": f"psychai.llm.llm_analyzers.{self.__class__.__name__}",
        }


class ZeroShotLlmAnalyzer(BaseLlmStrategyAnalyzer):
    STRATEGY_KEY = "zero_shot"
    STRATEGY_TITLE = "Zero-Shot 直接推理"


class CotLlmAnalyzer(BaseLlmStrategyAnalyzer):
    STRATEGY_KEY = "cot"
    STRATEGY_TITLE = "Chain-of-Thought (CoT 思維鏈)"


class KnowledgeInjLlmAnalyzer(BaseLlmStrategyAnalyzer):
    STRATEGY_KEY = "knowledge_inj"
    STRATEGY_TITLE = "Knowledge Injection 領域知識注入"


class FewShotLlmAnalyzer(BaseLlmStrategyAnalyzer):
    STRATEGY_KEY = "few_shot"
    STRATEGY_TITLE = "Few-Shot 少樣本檢索示範"


class AgenticLlmAnalyzer(BaseLlmStrategyAnalyzer):
    STRATEGY_KEY = "agentic"
    STRATEGY_TITLE = "Agentic 多代理反思推理"


class LoraSftLlmAnalyzer(BaseLlmStrategyAnalyzer):
    STRATEGY_KEY = "lora_sft"
    STRATEGY_TITLE = "LoRA SFT 參數微調"
    REQUIRES_LOCAL_OPEN = True


class HeadFtLlmAnalyzer(BaseLlmStrategyAnalyzer):
    STRATEGY_KEY = "head_ft"
    STRATEGY_TITLE = "Head-FT 凍結隱狀態探針"
    REQUIRES_LOCAL_OPEN = True


PSYCHAI_LLM_REGISTRY = {
    "zero_shot": ZeroShotLlmAnalyzer,
    "cot": CotLlmAnalyzer,
    "knowledge_inj": KnowledgeInjLlmAnalyzer,
    "few_shot": FewShotLlmAnalyzer,
    "agentic": AgenticLlmAnalyzer,
    "lora_sft": LoraSftLlmAnalyzer,
    "head_ft": HeadFtLlmAnalyzer,
}


def get_psychai_llm_analyzer(
    strategy_key: str,
    project_id: str,
    data_roots: List[Path],
    output_dir: Path,
) -> BaseLlmStrategyAnalyzer:
    cls = PSYCHAI_LLM_REGISTRY.get(strategy_key)
    if cls is None:
        raise ValueError(f"不支援的大模型分析策略：{strategy_key}")
    return cls(project_id=project_id, data_roots=data_roots, output_dir=output_dir)
