r"""OpenScientist-Inspired Scientific Rigor Engine for PsychAI Studio.

Implements two core mechanisms adapted from OpenScientist (Apache-2.0):
  1. Automated Falsification & Negative Controls:
     - Runs real Python permutation / shuffled-label negative controls on bound datasets
       (respecting subject-level group splits when a group column exists) to detect
       false positives, p-hacking, and data leakage.
     - Runs outlier / extreme-value sensitivity checks.
  2. Structured Knowledge State & Hypothesis Evolution Tree:
     - Links Stage 1.4 hypotheses (H1–Hn) with Stage 4.1 empirical stats & negative controls,
       updating each hypothesis status (supported / partial / falsified / pending) and
       issuing an explicit exploration stopping-criterion recommendation.
"""

from __future__ import annotations

import datetime
import json
import re
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional


def _load_dataframe(data_path: Path):
    import pandas as pd

    suf = data_path.suffix.lower()
    if suf == ".csv":
        return pd.read_csv(data_path)
    if suf == ".tsv":
        return pd.read_csv(data_path, sep="\t")
    if suf in (".xlsx", ".xls"):
        return pd.read_excel(data_path)
    if suf == ".json":
        return pd.read_json(data_path)
    raise ValueError(f"不支援的資料格式：{suf}（支援 .csv / .tsv / .xlsx / .json）")


def run_negative_control_experiment(
    data_path: Path,
    target_col: str = "",
    feature_cols: Optional[List[str]] = None,
    group_col: str = "",
    n_permutations: int = 80,
) -> Dict[str, Any]:
    """Run real shuffled-label negative control + outlier sensitivity test on a tabular dataset."""
    import numpy as np
    import pandas as pd
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.metrics import accuracy_score, roc_auc_score
    from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    df = _load_dataframe(data_path)
    if df.empty or len(df) < 12:
        raise ValueError(f"資料列數過少（N={len(df)}），至少需 12 筆才能執行交叉驗證與陰性對照。")

    num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    # Auto-detect group column if not provided
    if not group_col:
        for cand in df.columns:
            low = str(cand).lower()
            if any(k in low for k in ("participant", "subject", "sub_id", "user_id", "pid", "group_id")):
                if 3 <= df[cand].nunique() < len(df):
                    group_col = str(cand)
                    break

    # Auto-detect target column if not provided
    if not target_col or target_col not in df.columns:
        non_id = [
            c for c in df.columns if c != group_col and not str(c).lower().endswith("_id") and str(c).lower() != "id"
        ]
        if not non_id:
            raise ValueError("無法自動偵測目標欄位 (target)，請手動指定 targetCol。")
        target_col = str(non_id[-1])

    # Auto-detect feature columns
    if feature_cols:
        feats = [c for c in feature_cols if c in df.columns and c not in (target_col, group_col)]
    else:
        feats = [
            c
            for c in num_cols
            if c not in (target_col, group_col) and not str(c).lower().endswith("_id") and str(c).lower() != "id"
        ]

    if not feats:
        raise ValueError(f"找不到可用於建模的數值特徵欄位（已排除目標欄 {target_col}）。")

    sub = df[feats + [target_col] + ([group_col] if group_col and group_col in df.columns else [])].dropna().copy()
    if len(sub) < 12:
        raise ValueError(f"移除缺失值後樣本數不足（N={len(sub)}）。")

    X = sub[feats].to_numpy(dtype=float)
    y_raw = sub[target_col]
    groups = sub[group_col].to_numpy() if (group_col and group_col in sub.columns) else None

    # Decide classification vs regression
    n_unique = int(y_raw.nunique())
    is_clf = (not pd.api.types.is_numeric_dtype(y_raw)) or (n_unique <= 6)
    n_perm = max(20, min(int(n_permutations or 80), 300))
    rng = np.random.default_rng(42)

    if is_clf:
        y_codes, _ = pd.factorize(y_raw)
        n_classes = int(len(np.unique(y_codes)))
        n_splits = min(5, max(2, int(np.bincount(y_codes).min())))
        if groups is not None and len(np.unique(groups)) >= n_splits:
            splitter = GroupKFold(n_splits=n_splits)
            split_indices = list(splitter.split(X, y_codes, groups))
            split_label = f"GroupKFold(k={n_splits}, group={group_col})"
        else:
            splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
            split_indices = list(splitter.split(X, y_codes))
            split_label = f"StratifiedKFold(k={n_splits})"

        metric_name = "ROC-AUC" if n_classes == 2 else "Accuracy"

        def _eval_y(y_vec: np.ndarray) -> float:
            scores = []
            for tr, te in split_indices:
                if len(np.unique(y_vec[tr])) < 2:
                    continue
                clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=400))
                clf.fit(X[tr], y_vec[tr])
                if n_classes == 2 and len(np.unique(y_vec[te])) == 2:
                    prob = clf.predict_proba(X[te])[:, 1]
                    scores.append(float(roc_auc_score(y_vec[te], prob)))
                else:
                    pred = clf.predict(X[te])
                    scores.append(float(accuracy_score(y_vec[te], pred)))
            return float(np.mean(scores)) if scores else 0.5

        observed = _eval_y(y_codes)
        null_scores = []
        for _ in range(n_perm):
            y_shuf = rng.permutation(y_codes)
            null_scores.append(_eval_y(y_shuf))
        chance_expected = 0.5 if n_classes == 2 else (1.0 / max(2, n_classes))
        leakage_flag = float(np.mean(null_scores)) > (chance_expected + 0.08)
        trimmed_score = None
    else:
        y_num = y_raw.to_numpy(dtype=float)
        n_splits = min(5, max(2, len(sub) // 6))
        if groups is not None and len(np.unique(groups)) >= n_splits:
            splitter = GroupKFold(n_splits=n_splits)
            split_indices = list(splitter.split(X, y_num, groups))
            split_label = f"GroupKFold(k={n_splits}, group={group_col})"
        else:
            splitter = KFold(n_splits=n_splits, shuffle=True, random_state=42)
            split_indices = list(splitter.split(X, y_num))
            split_label = f"KFold(k={n_splits})"

        metric_name = "Pearson r (CV)"

        def _eval_reg(y_vec: np.ndarray) -> float:
            preds = np.zeros_like(y_vec, dtype=float)
            for tr, te in split_indices:
                reg = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
                reg.fit(X[tr], y_vec[tr])
                preds[te] = reg.predict(X[te])
            if np.std(preds) < 1e-12 or np.std(y_vec) < 1e-12:
                return 0.0
            return float(np.corrcoef(y_vec, preds)[0, 1])

        observed = _eval_reg(y_num)
        null_scores = [_eval_reg(rng.permutation(y_num)) for _ in range(n_perm)]
        leakage_flag = float(np.mean(null_scores)) > 0.18
        # Sensitivity check: drop top/bottom 5% extreme target values
        lo, hi = np.percentile(y_num, [5, 95])
        mask = (y_num >= lo) & (y_num <= hi)
        trimmed_score = None
        if int(mask.sum()) >= 12:
            X_t, y_t = X[mask], y_num[mask]
            kf_t = KFold(n_splits=min(5, max(2, len(y_t) // 6)), shuffle=True, random_state=42)
            pr_t = np.zeros_like(y_t, dtype=float)
            for tr, te in kf_t.split(X_t):
                reg = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
                reg.fit(X_t[tr], y_t[tr])
                pr_t[te] = reg.predict(X_t[te])
            if np.std(pr_t) > 1e-12 and np.std(y_t) > 1e-12:
                trimmed_score = round(float(np.corrcoef(y_t, pr_t)[0, 1]), 4)

    null_arr = np.array(null_scores, dtype=float)
    p_perm = float((np.sum(null_arr >= observed) + 1) / (len(null_arr) + 1))
    null_mean = float(np.mean(null_arr))
    null_std = float(np.std(null_arr))
    null_95 = float(np.percentile(null_arr, 95))

    if leakage_flag:
        verdict = "leakage_warning"
        verdict_label = "⚠️ 陰性對照異常偏高（疑似資料洩漏或切分問題）"
    elif p_perm < 0.05:
        verdict = "passed"
        verdict_label = f"✅ 通過陰性對照證偽檢驗（p_perm = {p_perm:.4f} < .05）"
    else:
        verdict = "falsified"
        verdict_label = f"❌ 未通過陰性對照（p_perm = {p_perm:.4f} ≥ .05，與隨機雜訊無顯著差異）"

    return {
        "ok": True,
        "datasetFile": str(data_path.name),
        "nSamples": int(len(sub)),
        "targetCol": target_col,
        "featureCols": feats[:20],
        "groupCol": group_col or "",
        "splitStrategy": split_label,
        "taskType": "classification" if is_clf else "regression",
        "metricName": metric_name,
        "observedScore": round(observed, 4),
        "nPermutations": n_perm,
        "nullMean": round(null_mean, 4),
        "nullStd": round(null_std, 4),
        "null95Upper": round(null_95, 4),
        "pPerm": round(p_perm, 4),
        "leakageWarning": leakage_flag,
        "outlierTrimmedScore": trimmed_score,
        "verdict": verdict,
        "verdictLabel": verdict_label,
        "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }


def synthesize_knowledge_state(
    invoke_fn: Callable[..., str],
    model: Dict[str, Any],
    hypotheses: List[Dict[str, Any]],
    neg_ctrl: Optional[Dict[str, Any]],
    master_results: Optional[Dict[str, Any]],
    analysis_notes: str = "",
    profile_prompt: str = "",
) -> Dict[str, Any]:
    """Use LLM to synthesize OpenScientist-style Counter-Hypotheses + Knowledge State Tree."""
    system = (
        "你是嚴謹的心理學與計算社會科學審稿專家（仿照 OpenScientist 證偽與知識狀態樹架構）。\n"
        "請根據研究假設清單（H1–Hn）、實證統計結果與陰性對照（置換檢定）報告，輸出嚴格 JSON 物件（包在 ```json ... ``` 內）：\n"
        "{\n"
        '  "stoppingVerdict": "ready_to_write 或 needs_more_falsification",\n'
        '  "stoppingReason": "一句精準說明目前證據是否足夠進入撰寫，或仍需補做哪些檢驗",\n'
        '  "counterHypotheses": [\n'
        '    {"title": "反假設／混淆變項名稱", "mechanism": "可能造成偽相關或偏差的機制", "testSuggestion": "具體可執行的證偽檢驗方法"}\n'
        "  ],\n"
        '  "hypothesisStates": [\n'
        '    {"id": "H1", "statement": "假設摘要", "status": "supported|partial|falsified|pending", "confidence": 75, "evidenceSummary": "對應的統計與陰性對照證據", "nextAction": "下一步建議"}\n'
        "  ]\n"
        "}\n"
        "規則：若陰性對照未通過（p_perm >= 0.05）或出現資料洩漏警告，嚴禁將對應假設標為 supported。"
        + (profile_prompt or "")
    )
    prompt = (
        f"【研究假設清單】\n{json.dumps(hypotheses[:12], ensure_ascii=False, indent=2)}\n\n"
        f"【陰性對照與置換檢定實算結果】\n{json.dumps(neg_ctrl or {'note': '尚未執行本機資料檔置換檢定'}, ensure_ascii=False, indent=2)}\n\n"
        f"【階段 4 master_results 摘要】\n{json.dumps(master_results or {}, ensure_ascii=False)[:3500]}\n\n"
        f"【額外分析筆記】\n{(analysis_notes or '')[:1500]}"
    )
    raw = invoke_fn(model, prompt, system=system, timeout=150)
    jm = re.search(r"```json\s*([\s\S]*?)```", raw)
    jstr = jm.group(1).strip() if jm else raw.strip()
    try:
        obj = json.loads(jstr)
    except Exception:
        obj = {
            "stoppingVerdict": "needs_more_falsification",
            "stoppingReason": raw[:320],
            "counterHypotheses": [],
            "hypothesisStates": [],
        }
    return {
        "stoppingVerdict": obj.get("stoppingVerdict") or "needs_more_falsification",
        "stoppingReason": obj.get("stoppingReason") or "",
        "counterHypotheses": obj.get("counterHypotheses") or [],
        "hypothesisStates": obj.get("hypothesisStates") or [],
        "updatedAt": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }


class ScientificRigorEvaluator:
    """Object-oriented facade for permutation negative controls and knowledge-state synthesis."""

    @staticmethod
    def run_negative_control(
        csv_path: str,
        target_col: Optional[str] = None,
        group_col: Optional[str] = None,
        n_perm: int = 30,
        output_dir: Optional[str] = None,
        lang: str = "zh-TW",
    ) -> Dict[str, Any]:
        """Run a label-permutation negative control experiment with GroupKFold leakage protection."""
        return run_negative_control_experiment(
            csv_path=csv_path,
            target_col=target_col,
            group_col=group_col,
            n_perm=n_perm,
            output_dir=output_dir,
            lang=lang,
        )

    @staticmethod
    def synthesize_knowledge(
        project_state: Dict[str, Any],
        output_dir: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Synthesize a structured knowledge-state report from project findings and rigor checks."""
        return synthesize_knowledge_state(project_state=project_state, output_dir=output_dir)
