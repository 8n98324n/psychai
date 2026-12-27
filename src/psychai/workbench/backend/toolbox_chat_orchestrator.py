"""Prompt-Engineered Controlled Toolbox Chat Orchestrator for Stage 4.1.

Strictly constrains the LLM to orchestrate ONLY PsychAI Scientist's built-in
Manual Data Analysis Toolboxes using the project's mounted data sources.
Free-form coding, arbitrary file edits, or off-topic chat are explicitly
blocked and redirected to the top-right Universal Research Agent.
"""
from __future__ import annotations

import json
import re
from typing import Any, Callable, Dict, List, Optional


# Strict whitelist of all built-in Stage 4.1 Manual Toolbox methods
ALLOWED_TOOLBOX_METHODS: Dict[str, Dict[str, str]] = {
    "preprocess": {
        "missing_impute": "缺失值診斷與填補 (Missing Value Imputation)",
        "outlier_winsorize": "離群值偵測與縮尾 (Outlier Detection & Winsorizing)",
        "scale_transform": "標準化與分佈轉換 (Scaling & Transform)",
        "encode_balance": "類別編碼與樣本平衡 (Categorical Encoding & Balance)",
        "pca_dr": "PCA 主成分降維 (2D + 互動 3D)",
        "tsne_dr": "t-SNE 非線性流形降維 (2D + 互動 3D)",
        "lda_dr": "LDA 監督式線性判別降維 (2D + 互動 3D)",
        "feature_interaction": "交互作用與多項式特徵構造 (Feature Interaction)",
        "feature_select_vif": "特徵選擇與共線性 VIF 篩選 (Feature Selection & VIF)",
    },
    "stats": {
        "anova_lmm": "ANOVA / 混合效應模型 (ANOVA / LMM)",
        "hierarchical_reg": "階層迴歸分析 (Hierarchical Regression)",
        "sem_lavaan": "路徑分析 / 結構方程模型 (Path / SEM)",
        "mediation": "中介與調節效應分析 (Mediation / Moderation)",
        "corr_partial": "相關與偏相關分析 (Correlation & Partial)",
        "nonparam_group": "無母數組間檢定 (Kruskal-Wallis / Mann-Whitney)",
        "bootstrap": "Bootstrap 重抽樣信賴區間",
        "holm_fdr": "多重比較校正 (Holm-Bonferroni / FDR)",
    },
    "psych": {
        "reliability_icc": "評分者信度與內部一致性 (ICC / Cronbach's α)",
        "omega_split_half": "McDonald's ω 與折半信度 (Split-Half)",
        "test_retest": "再測信度分析 (Test-Retest Reliability)",
        "efa_cfa": "探索性與驗證性因素分析 (EFA / CFA)",
        "convergent_discriminant": "收斂與區別效度 (AVE / CR / HTMT)",
        "criterion_validity": "效標關聯效度 (Criterion Validity)",
        "measurement_invariance": "跨群組測量恆等性 (Measurement Invariance)",
        "irt_rasch": "題目反應理論 (IRT / Rasch)",
        "psych_network": "心理測量網路分析 (Psychometric Network)",
    },
    "ml": {
        "ml_rf": "隨機森林 (Random Forest)",
        "ml_xgb": "梯度提升樹 (XGBoost / GBDT)",
        "ml_svm": "支援向量機 (SVM)",
        "ml_mlp": "多層感知器神經網路 (MLP)",
        "ml_ridge": "正則化線性迴歸 / 分類 (Ridge / Lasso)",
        "ml_knn": "K 最近鄰演算法 (k-NN)",
        "ml_kmeans": "K-Means 非監督分群",
        "ml_hier": "階層式分群 (Hierarchical Clustering)",
    },
    "nlp": {
        "psycholinguistic_lexicon": "心理語言學詞典與情緒效價 (POPL)",
        "bow_ngram": "詞袋模型與 N-Gram 詞頻統計 (BoW / N-Gram)",
        "tfidf_features": "TF-IDF 文本加權特徵提取",
        "topic_modeling": "主題模型分析 (LDA / NMF Topic Modeling)",
        "word2vec_300d": "分散式靜態詞向量嵌入 (Word2Vec)",
        "fasttext_embed": "子詞向量嵌入 (FastText Subword Embedding)",
        "rnn_sequence": "循環神經網路序列建模 (RNN)",
        "lstm_bilstm": "雙向長短期記憶網路 (Bi-LSTM)",
        "transformer_base_llm": "預訓練 Transformer / 基礎大語言模型表徵",
    },
    "cv": {
        "color_histogram": "色彩直方圖與 HSV 光照統計",
        "edge_contour": "邊緣密度與輪廓幾何特徵 (Canny / Sobel)",
        "hog_descriptor": "方向梯度直方圖 (HOG Descriptor)",
        "lbp_glcm_texture": "局部二值模式與紋理特徵 (LBP / GLCM)",
        "orb_bovw": "局部關鍵點與視覺詞袋 (ORB + BoVW)",
        "cnn_backbone": "卷積神經網路骨幹特徵提取 (CNN Backbone)",
        "vit_patch_embed": "視覺變換器圖塊嵌入 (ViT Patch Embedding)",
    },
    "unimodal": {
        "facial": "視覺表情與面部動作單元 (Facial AU)",
        "micro_expression": "微表情識別 (Micro-Expression · 光流應變與 ≤500ms 起始-峰值-消退偵測)",
        "pose": "身體姿態骨架特徵 (Body Pose)",
        "gait": "步態動態與節律分析 (Gait)",
        "audio": "語音聲學與韻律特徵 (Audio eGeMAPS)",
        "eyetracking": "眼動追蹤注視與虹膜特徵 (Eye-Tracking)",
        "thermal": "臉部紅外熱成像特徵 (Thermal ROI)",
        "eeg": "腦電信號與頻譜分析 (EEG Band Power / FAA)",
        "ppg": "光電容積脈搏與心率變異 (PPG / HRV)",
        "eda": "皮膚電導反應特徵 (EDA / GSR)",
    },
    "multimodal": {
        "early": "早期特徵級融合 (Early / Feature-Level Fusion)",
        "late": "晚期決策級融合 (Late / Decision-Level Fusion)",
        "hybrid": "混合式多層融合 (Hybrid Fusion)",
        "cross_attention": "跨模態注意力融合 (Cross-Modal Attention)",
    },
}


class ControlledToolboxChatOrchestrator:
    """Translates natural-language analysis requests into whitelisted toolbox execution plans."""

    @classmethod
    def _build_catalog_text(cls) -> str:
        lines: List[str] = []
        for tb, methods in ALLOWED_TOOLBOX_METHODS.items():
            m_str = ", ".join(f"{k} ({v})" for k, v in methods.items())
            lines.append(f"- toolbox='{tb}': {m_str}")
        return "\n".join(lines)

    @classmethod
    def _validate_actions(cls, raw_actions: Any) -> List[Dict[str, Any]]:
        if not isinstance(raw_actions, list):
            return []
        validated: List[Dict[str, Any]] = []
        seen = set()
        for item in raw_actions[:8]:
            if not isinstance(item, dict):
                continue
            tb = str(item.get("toolbox") or "").strip().lower()
            mk = str(item.get("methodKey") or "").strip()
            if tb not in ALLOWED_TOOLBOX_METHODS or mk not in ALLOWED_TOOLBOX_METHODS[tb]:
                continue
            dedup_key = (tb, mk, str(item.get("fileName") or ""), str(item.get("dvCol") or ""))
            if dedup_key in seen:
                continue
            seen.add(dedup_key)
            validated.append({
                "toolbox": tb,
                "methodKey": mk,
                "label": ALLOWED_TOOLBOX_METHODS[tb][mk],
                "fileName": str(item.get("fileName") or "").strip(),
                "dvCol": str(item.get("dvCol") or "").strip(),
                "groupCol": str(item.get("groupCol") or "").strip(),
                "ivCols": [str(c).strip() for c in (item.get("ivCols") or []) if str(c).strip()][:12],
                "reason": str(item.get("reason") or "").strip(),
            })
        return validated

    @classmethod
    def run_chat(
        cls,
        *,
        message: str,
        history: List[Dict[str, Any]],
        mounted_tables: List[Dict[str, Any]],
        completed_methods: List[str],
        invoke_fn: Callable[..., str],
        model: Dict[str, Any],
    ) -> Dict[str, Any]:
        catalog_text = cls._build_catalog_text()
        tables_summary = []
        for t in (mounted_tables or [])[:12]:
            if isinstance(t, dict):
                cols = t.get("columns") or []
                tables_summary.append(
                    f"- {t.get('name', 'table.csv')} (rows={t.get('rows', '?')}): {', '.join(str(c) for c in cols[:18])}"
                )
        tables_block = "\n".join(tables_summary) if tables_summary else "(No tabular CSV tables mounted yet; unimodal raw files may still exist in the data folder.)"
        conv_block = "\n".join(
            f"{'User' if m.get('role') == 'user' else 'ToolboxAssistant'}: {str(m.get('text') or '')[:400]}"
            for m in (history or [])[-8:]
        )

        system = (
            "You are PsychAI Scientist's **Controlled Manual-Toolbox Analysis Assistant** (Stage 4.1).\n"
            "CRITICAL GUARDRAIL — STRICTLY ENFORCED:\n"
            "1. You are NOT a free-form coding assistant or general chatbot. You may ONLY plan and execute analyses by operating the built-in Manual Data Analysis Toolboxes listed below on the project's mounted data sources.\n"
            "2. You MUST NEVER write arbitrary Python code to execute outside the toolboxes, NEVER invent toolbox keys that are not in the whitelist, and NEVER engage in off-topic / free-form AI conversation.\n"
            "3. If the user asks for custom Python scripts, arbitrary file edits, web scraping, external tasks, or anything NOT achievable via the built-in toolboxes below, set `outOfScope: true`, leave `actions: []`, and politely remind them:\n"
            "   「此處僅限操作系統內建的『手動數據分析工具箱』並使用本專案已掛載之數據來源；若您需要完全自由的 AI 對話、自訂 Python 腳本或任意檔案操作，請使用畫面右上角的 **⚡ 萬用助手 (檔案/腳本)**！」\n"
            "4. When the user's request CAN be fulfilled by one or more built-in toolboxes, select the exact `toolbox` and `methodKey` from the whitelist, pick the best matching mounted `fileName` and columns (`dvCol`, `ivCols`, `groupCol`) if applicable, explain your plan concisely in `reply`, and return `outOfScope: false`.\n\n"
            f"=== WHITELISTED BUILT-IN TOOLBOXES ===\n{catalog_text}\n\n"
            "Return STRICT JSON ONLY inside ```json ... ``` with schema:\n"
            '{"reply": "concise explanation for the researcher", "outOfScope": false, "actions": [{"toolbox": "preprocess", "methodKey": "pca_dr", "fileName": "optional.csv", "ivCols": [], "dvCol": "", "groupCol": "", "reason": "short rationale"}]}'
        )

        prompt = (
            f"=== Mounted Project Data Sources ===\n{tables_block}\n\n"
            f"=== Already Completed Analyses ===\n{', '.join(completed_methods[:30]) or '(None yet)'}\n\n"
            f"=== Recent Controlled Toolbox Chat ===\n{conv_block or '(New session)'}\n\n"
            f"=== Researcher's Latest Request ===\n{message}\n\n"
            "Respond with strict JSON only:"
        )

        raw = invoke_fn(model, prompt, system=system, timeout=120)
        jm = re.search(r"```json\s*([\s\S]*?)```", raw)
        jstr = jm.group(1).strip() if jm else raw.strip()
        parsed: Dict[str, Any] = {}
        try:
            parsed = json.loads(jstr)
        except Exception:
            m_obj = re.search(r"\{[\s\S]*\}", raw)
            if m_obj:
                try:
                    parsed = json.loads(m_obj.group(0))
                except Exception:
                    parsed = {}

        if not isinstance(parsed, dict) or not parsed.get("reply"):
            return {
                "reply": raw.strip()[:800] or "請告訴我你想透過「手動數據分析工具箱」執行哪類分析（例如：數據預處理、統計方法、心理測量、機器學習、NLP、CV 或單／多模態分析）。如需完全自由的 AI 對話或客製化腳本，請使用右上角 **⚡ 萬用助手**。",
                "outOfScope": True,
                "actions": [],
                "model": model.get("name", ""),
            }

        actions = cls._validate_actions(parsed.get("actions"))
        out_of_scope = bool(parsed.get("outOfScope", False))
        reply = str(parsed.get("reply") or "").strip()
        if out_of_scope and "萬用助手" not in reply and "万能助手" not in reply and "Agent" not in reply:
            reply += "\n\n💡 提醒：此處僅限操作內建「手動數據分析工具箱」；若需要完全自由的 AI 對話或客製化腳本，請點擊右上角的 **⚡ 萬用助手 (檔案/腳本)**。"

        return {
            "reply": reply,
            "outOfScope": out_of_scope,
            "actions": actions,
            "model": model.get("name", ""),
        }
