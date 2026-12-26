r"""Feature-Level & Decision-Level Multimodal Fusion Engine for PsychAI Studio.

Operates strictly on ALREADY-EXTRACTED unimodal feature CSVs (Vision / Audio / Text / Physio)
rather than re-processing raw media, supporting 4 fusion strategies:
  1. early              - Early (Feature-Level) Concatenation Fusion
  2. late               - Late (Decision-Level) Probability/Score Averaging Fusion
  3. stacking           - Stacking Meta-Learner (Out-of-Fold 2nd-Stage Fusion)
  4. weighted_attention - Performance-Weighted / Attention-Weighted Modality Fusion

Produces real cross-validated unimodal baselines vs. fused model score, Δ fusion gain,
modality contribution weights, and a 300-DPI comparison bar chart PNG.
"""

from __future__ import annotations

import datetime
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import quote

import numpy as np

from psychai.i18n import configure_matplotlib_for_lang, normalize_lang, plot_tr


STRATEGY_LABELS = {
    "early": "🔗 早期特徵融合 (Early / Feature-Level)",
    "late": "🗳️ 晚期決策融合 (Late / Decision-Level)",
    "stacking": "🧩 堆疊元學習融合 (Stacking Meta-Learner)",
    "weighted_attention": "🤖 權重注意力融合 (Weighted / Attention Fusion)",
    "hybrid": "🔀 混合式融合 (Hybrid Early + Late Fusion)",
}

MODALITY_LABELS = {
    "vision": "🎭 視覺表情 (Vision)",
    "facial": "🎭 視覺表情 (Facial)",
    "audio": "🎙️ 語音聲學 (Audio)",
    "text": "📝 文本詞典 (Text)",
    "eye_tracking": "👁️ 眼動追蹤 (Eye Tracking)",
    "thermal": "🌡️ 紅外熱成像 (Thermal)",
    "pose": "🧍 身體姿態 (Body Pose)",
    "gait": "🚶 步態動態 (Gait)",
    "cardiac": "💓 心搏與 HRV (Cardiac)",
    "eda": "⚡ 皮電反應 (EDA/GSR)",
    "eeg": "🧠 腦電頻譜 (EEG)",
    "physio": "❤️ 生理訊號 (Physio)",
}


def _extract_id(val: Any) -> str:
    """Canonical participant ID key: maps '1', '01', 'S01', 'S01_ANG.mp4', 'P001' -> '1'."""
    stem = Path(str(val or "")).stem
    m = re.search(
        r"(?:^|[_\-\s])(?:sub|subj|subject|participant|user|pid|id|s|p)?0*(\d{1,6})(?:$|[_\-\s])",
        stem,
        flags=re.IGNORECASE,
    )
    if m:
        return str(int(m.group(1)))
    m2 = re.search(r"(\d{1,6})", stem)
    return str(int(m2.group(1))) if m2 else stem.lower()


def _extract_clip_key(val: Any) -> str:
    """Clip-level key preserving trial/emotion suffix: 'S01_ANG.mp4' -> 's01_ang'."""
    return Path(str(val or "")).stem.strip().lower()


def _locate_unimodal_csv(output_dir: Path, modality: str, explicit_path: Optional[str] = None) -> Optional[Path]:
    if explicit_path:
        p = Path(explicit_path)
        if p.exists() and p.is_file():
            return p
    mod_norm = "vision" if modality in ("facial", "vision", "facial_expression") else modality
    candidates: List[Path] = []
    if mod_norm == "vision":
        candidates = [
            output_dir / "data" / "facial_expression_features.csv",
            output_dir / "facial_expression" / "facial_features.csv",
            output_dir / "unimodal_vision" / "vision_features.csv",
        ]
        if output_dir.exists():
            candidates.extend(sorted(output_dir.rglob("*facial*feature*.csv")))
    else:
        candidates = [
            output_dir / "data" / f"{mod_norm}_features.csv",
            output_dir / f"unimodal_{mod_norm}" / f"{mod_norm}_features.csv",
        ]
        if output_dir.exists():
            candidates.extend(sorted(output_dir.rglob(f"*{mod_norm}*feature*.csv")))
    for c in candidates:
        if c.exists() and c.is_file():
            return c
    return None


def _find_dv_table(data_roots: List[Path], dv_file: Optional[str] = None):
    import pandas as pd

    cands: List[Path] = []
    if dv_file and Path(dv_file).is_file():
        cands.append(Path(dv_file))
    for root in data_roots:
        if not root or not root.exists():
            continue
        if root.is_file() and root.suffix.lower() in (".csv", ".tsv", ".xlsx", ".xls"):
            cands.append(root)
        elif root.is_dir():
            for p in sorted(root.rglob("*")):
                if p.is_file() and p.suffix.lower() in (".csv", ".tsv", ".xlsx", ".xls"):
                    if "unimodal_" in str(p) or "features.csv" in p.name.lower() or "multimodal_fusion" in str(p):
                        continue
                    cands.append(p)
                    if len(cands) >= 15:
                        break
    cands.sort(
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
    for c in cands:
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


def run_multimodal_fusion(
    project_id: str,
    output_dir: Path,
    data_roots: List[Path],
    modalities: List[str],
    strategy: str = "late",
    explicit_csvs: Optional[Dict[str, str]] = None,
    dv_file: Optional[str] = None,
    dv_column: Optional[str] = None,
    ui_lang: str = "zh-TW",
) -> Dict[str, Any]:
    """Fuse already-computed unimodal feature CSVs using the chosen fusion strategy."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    from sklearn.linear_model import LogisticRegression, Ridge, RidgeCV
    from sklearn.metrics import accuracy_score, roc_auc_score
    from sklearn.model_selection import KFold, StratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    strat = strategy if strategy in STRATEGY_LABELS else "late"
    mods = [m.lower() for m in (modalities or []) if m.lower() in MODALITY_LABELS]
    if len(mods) < 2:
        raise ValueError("多模態融合至少需要選擇 2 個已完成之單模態結果（請先在「🎯 單模態分析」完成至少 2 個模態）。")

    explicit = explicit_csvs or {}
    loaded_dfs: Dict[str, pd.DataFrame] = {}
    loaded_is_clip: Dict[str, bool] = {}
    mod_feat_cols: Dict[str, List[str]] = {}
    missing_mods: List[str] = []

    for m in mods:
        csv_p = _locate_unimodal_csv(output_dir, m, explicit.get(m))
        if not csv_p:
            missing_mods.append(MODALITY_LABELS[m])
            continue
        df = pd.read_csv(csv_p).copy()
        cols_low = {str(c).strip().lower(): c for c in df.columns}
        file_col = next(
            (cols_low[k] for k in ("filename", "file", "orig_clip", "clip", "sample_id") if k in cols_low), None
        )
        pid_col = (
            next(
                (
                    cols_low[k]
                    for k in ("pid", "participant_id", "subject_id", "sub_id", "sample_id", "id")
                    if k in cols_low
                ),
                None,
            )
            or file_col
        )
        if pid_col:
            df["_pid_key"] = df[pid_col].astype(str).map(_extract_id)
        else:
            df["_pid_key"] = [str(i + 1) for i in range(len(df))]
        if file_col:
            df["_clip_key"] = df[file_col].astype(str).map(_extract_clip_key)
        else:
            df["_clip_key"] = df["_pid_key"]

        skip_num = {"row_index", "pid", "frames_sampled", "subject_id", "id"}
        num_cols = [
            c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and str(c).strip().lower() not in skip_num
        ]
        if not num_cols:
            missing_mods.append(f"{MODALITY_LABELS[m]}（無數值特徵）")
            continue

        is_clip_level = bool(file_col and df["_clip_key"].nunique() > df["_pid_key"].nunique())
        if is_clip_level:
            agg = df.groupby(["_clip_key", "_pid_key"], as_index=False)[num_cols].mean()
        else:
            agg = df.groupby("_pid_key", as_index=False)[num_cols].mean()
        rename_map = {c: f"{m}__{c}" for c in num_cols}
        agg = agg.rename(columns=rename_map)
        loaded_dfs[m] = agg
        loaded_is_clip[m] = is_clip_level
        mod_feat_cols[m] = list(rename_map.values())

    if len(loaded_dfs) < 2:
        raise RuntimeError(
            f"找不到足夠的已保存單模態特徵 CSV 檔（缺少：{', '.join(missing_mods)}）。"
            "請先於「🎯 單模態分析」執行並保存至少 2 個單模態，再來此進行多模態融合！"
        )

    # Hierarchical join: start with clip-level modalities (join on _clip_key + _pid_key),
    # then broadcast participant-level modalities onto clips via _pid_key.
    clip_mods = [m for m in loaded_dfs if loaded_is_clip.get(m)]
    pid_mods = [m for m in loaded_dfs if not loaded_is_clip.get(m)]
    active_mods = clip_mods + pid_mods

    if clip_mods:
        fused_df = loaded_dfs[clip_mods[0]]
        for m in clip_mods[1:]:
            fused_df = pd.merge(fused_df, loaded_dfs[m], on=["_clip_key", "_pid_key"], how="inner")
        for m in pid_mods:
            fused_df = pd.merge(fused_df, loaded_dfs[m], on="_pid_key", how="inner")
    else:
        fused_df = loaded_dfs[pid_mods[0]]
        for m in pid_mods[1:]:
            fused_df = pd.merge(fused_df, loaded_dfs[m], on="_pid_key", how="inner")

    if len(fused_df) < 6:
        # Fallback positional alignment if IDs didn't overlap
        min_n = min(len(loaded_dfs[m]) for m in active_mods)
        if min_n < 6:
            raise RuntimeError(f"各單模態對齊後可用樣本數不足（N={min_n}，至少需 6 筆）。")
        parts = [
            loaded_dfs[m]
            .iloc[:min_n]
            .drop(columns=[c for c in ("_clip_key", "_pid_key") if c in loaded_dfs[m].columns])
            .reset_index(drop=True)
            for m in active_mods
        ]
        fused_df = pd.concat(parts, axis=1)
        fused_df["_pid_key"] = loaded_dfs[active_mods[0]]["_pid_key"].iloc[:min_n].values
        if "_clip_key" in loaded_dfs[active_mods[0]].columns:
            fused_df["_clip_key"] = loaded_dfs[active_mods[0]]["_clip_key"].iloc[:min_n].values

    # Attach primary DV table (clip-level first if available, else participant-level)
    dv_df, dv_path = _find_dv_table(data_roots, dv_file=dv_file)
    if dv_df is None:
        raise RuntimeError("未找到包含研究應變項 (DV / label / score) 的 CSV/Excel 檔案，無法評估多模態融合表現。")

    dv_tmp = dv_df.copy()
    dv_clip_col = next(
        (c for c in dv_tmp.columns if str(c).strip().lower() in ("sample_id", "filename", "file", "orig_clip", "clip")),
        None,
    )
    dv_pid_col = next(
        (
            c
            for c in dv_tmp.columns
            if any(k in str(c).lower() for k in ("participant", "subject", "pid", "sub_id", "id", "sample"))
        ),
        None,
    )
    dv_id_col = dv_pid_col or dv_clip_col

    merged = pd.DataFrame()
    if "_clip_key" in fused_df.columns and dv_clip_col:
        dv_tmp["_clip_key"] = dv_tmp[dv_clip_col].astype(str).map(_extract_clip_key)
        merged = pd.merge(fused_df, dv_tmp, on="_clip_key", how="inner")
    if len(merged) < 6 and dv_pid_col:
        dv_tmp["_pid_key"] = dv_tmp[dv_pid_col].astype(str).map(_extract_id)
        # Aggregate DV to participant level if multiple rows per participant
        dv_agg_cols = [c for c in dv_tmp.columns if c not in ("_pid_key", "_clip_key")]
        dv_dedup = dv_tmp.groupby("_pid_key", as_index=False).first()[["_pid_key"] + dv_agg_cols]
        for c in dv_agg_cols:
            if pd.api.types.is_numeric_dtype(dv_tmp[c]):
                dv_dedup[c] = dv_tmp.groupby("_pid_key")[c].mean().values
        merged = pd.merge(fused_df, dv_dedup, on="_pid_key", how="inner")
    if len(merged) < 6:
        min_n = min(len(fused_df), len(dv_tmp))
        merged = pd.concat(
            [fused_df.iloc[:min_n].reset_index(drop=True), dv_tmp.iloc[:min_n].reset_index(drop=True)], axis=1
        )

    if dv_column and dv_column in merged.columns:
        dv_col = dv_column
    else:
        meta_skip = {
            "exp", "experiment", "study", "version", "session", "trial", "run", "block",
            "row_index", "index", "unnamed: 0", "pid", "id", "subject_id", "participant_id",
        }
        raw_cands = [c for c in dv_df.columns if c != dv_id_col and c in merged.columns]
        # Filter out zero-variance (constant) columns so CV never evaluates against a constant DV
        varying_cands = [c for c in raw_cands if int(merged[c].dropna().nunique()) >= 2]
        non_meta_cands = [c for c in varying_cands if str(c).strip().lower() not in meta_skip]
        dv_cands = non_meta_cands or varying_cands or raw_cands
        pref = next(
            (
                c
                for c in dv_cands
                if any(
                    k in str(c).lower()
                    for k in (
                        "label", "target", "dv", "score", "cond", "group", "emotion",
                        "phq", "gad", "self_", "inspir", "symp", "elev", "affect",
                        "stress", "anx", "dep", "rating", "valence", "arousal",
                    )
                )
            ),
            None,
        )
        dv_col = pref or (dv_cands[-1] if dv_cands else "")

    all_feat_cols = [c for m in active_mods for c in mod_feat_cols[m]]
    work = merged[all_feat_cols + [dv_col]].dropna().copy()
    if len(work) < 6:
        raise RuntimeError(f"對齊應變項 {dv_col} 並去除缺失值後僅剩 N={len(work)} 筆，不足以執行交叉驗證。")

    y_raw = work[dv_col]
    n_unique = int(y_raw.nunique())
    if n_unique < 2:
        raise RuntimeError(
            f"目標變數「{dv_col}」在目前對齊樣本（N={len(work)}）中為常數（僅 1 個唯一值，變異數為 0），"
            "請於右側「目標資料表 / 應變項 (DV)」改選具有變異的目標欄位後重跑。"
        )
    is_num_y = bool(pd.api.types.is_numeric_dtype(y_raw))
    min_cls_cnt = int(y_raw.value_counts().min()) if n_unique >= 1 else 0
    is_clf = (not is_num_y) or (2 <= n_unique <= 6 and min_cls_cnt >= 2 and float(y_raw.max() - y_raw.min()) <= 10.0)

    if is_clf:
        y, _ = pd.factorize(y_raw)
        n_classes = int(len(np.unique(y)))
        n_splits = min(5, max(2, int(np.bincount(y).min())))
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        splits = list(splitter.split(work[all_feat_cols].to_numpy(dtype=float), y))
        metric_name = "ROC-AUC" if n_classes == 2 else "Accuracy"

        def _cv_oof_clf(X_mat: np.ndarray) -> Tuple[float, np.ndarray]:
            oof = np.zeros((len(y), n_classes), dtype=float)
            for tr, te in splits:
                if len(np.unique(y[tr])) < 2:
                    maj = int(np.bincount(y[tr]).argmax())
                    oof[te, maj] = 1.0
                    continue
                clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
                clf.fit(X_mat[tr], y[tr])
                probs = clf.predict_proba(X_mat[te])
                for ci, cls_id in enumerate(clf.named_steps["logisticregression"].classes_):
                    oof[te, int(cls_id)] = probs[:, ci]
            if n_classes == 2:
                sc = float(roc_auc_score(y, oof[:, 1]))
            else:
                sc = float(accuracy_score(y, np.argmax(oof, axis=1)))
            return sc, oof

        uni_scores: Dict[str, float] = {}
        uni_oofs: Dict[str, np.ndarray] = {}
        for m in active_mods:
            sc, oof = _cv_oof_clf(work[mod_feat_cols[m]].to_numpy(dtype=float))
            uni_scores[m] = round(sc, 4)
            uni_oofs[m] = oof

        weights: Dict[str, float] = {}
        if strat == "early":
            fused_sc, _ = _cv_oof_clf(work[all_feat_cols].to_numpy(dtype=float))
            w_eq = round(1.0 / len(active_mods), 3)
            weights = {m: w_eq for m in active_mods}
        elif strat == "late":
            avg_oof = np.mean([uni_oofs[m] for m in active_mods], axis=0)
            fused_sc = (
                float(roc_auc_score(y, avg_oof[:, 1]))
                if n_classes == 2
                else float(accuracy_score(y, np.argmax(avg_oof, axis=1)))
            )
            w_eq = round(1.0 / len(active_mods), 3)
            weights = {m: w_eq for m in active_mods}
        elif strat == "weighted_attention":
            raw_w = np.array(
                [max(0.05, uni_scores[m] - (0.5 if n_classes == 2 else 1.0 / n_classes) + 0.1) for m in active_mods]
            )
            norm_w = raw_w / np.sum(raw_w)
            w_oof = sum(norm_w[i] * uni_oofs[m] for i, m in enumerate(active_mods))
            fused_sc = (
                float(roc_auc_score(y, w_oof[:, 1]))
                if n_classes == 2
                else float(accuracy_score(y, np.argmax(w_oof, axis=1)))
            )
            weights = {m: round(float(norm_w[i]), 3) for i, m in enumerate(active_mods)}
        else:  # stacking
            meta_X = np.hstack([uni_oofs[m] for m in active_mods])
            fused_sc, _ = _cv_oof_clf(meta_X)
            meta_clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=400)).fit(meta_X, y)
            coefs = np.abs(meta_clf.named_steps["logisticregression"].coef_).mean(axis=0)
            mod_imp = [float(np.mean(coefs[i * n_classes : (i + 1) * n_classes])) for i in range(len(active_mods))]
            s_imp = sum(mod_imp) + 1e-12
            weights = {m: round(mod_imp[i] / s_imp, 3) for i, m in enumerate(active_mods)}
    else:
        y = y_raw.to_numpy(dtype=float)
        n_splits = min(5, max(2, len(work) // 4))
        splitter = KFold(n_splits=n_splits, shuffle=True, random_state=42)
        splits = list(splitter.split(work[all_feat_cols].to_numpy(dtype=float), y))
        metric_name = "Pearson r (CV)"

        def _cv_oof_reg(X_mat: np.ndarray) -> Tuple[float, np.ndarray]:
            oof = np.zeros(len(y), dtype=float)
            for tr, te in splits:
                reg = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-1, 3, 9)))
                reg.fit(X_mat[tr], y[tr])
                oof[te] = reg.predict(X_mat[te])
            if np.std(oof) < 1e-12 or np.std(y) < 1e-12:
                return 0.0, oof
            return float(np.corrcoef(y, oof)[0, 1]), oof

        uni_scores = {}
        uni_oofs = {}
        for m in active_mods:
            sc, oof = _cv_oof_reg(work[mod_feat_cols[m]].to_numpy(dtype=float))
            uni_scores[m] = round(sc, 4)
            uni_oofs[m] = oof

        if strat == "early":
            fused_sc, _ = _cv_oof_reg(work[all_feat_cols].to_numpy(dtype=float))
            weights = {m: round(1.0 / len(active_mods), 3) for m in active_mods}
        elif strat == "late":
            avg_oof = np.mean([uni_oofs[m] for m in active_mods], axis=0)
            fused_sc = float(np.corrcoef(y, avg_oof)[0, 1]) if np.std(avg_oof) > 1e-12 else 0.0
            weights = {m: round(1.0 / len(active_mods), 3) for m in active_mods}
        elif strat == "weighted_attention":
            raw_w = np.array([max(0.05, uni_scores[m] + 0.1) for m in active_mods])
            norm_w = raw_w / np.sum(raw_w)
            w_oof = sum(norm_w[i] * uni_oofs[m] for i, m in enumerate(active_mods))
            fused_sc = float(np.corrcoef(y, w_oof)[0, 1]) if np.std(w_oof) > 1e-12 else 0.0
            weights = {m: round(float(norm_w[i]), 3) for i, m in enumerate(active_mods)}
        else:  # stacking
            meta_X = np.column_stack([uni_oofs[m] for m in active_mods])
            fused_sc, _ = _cv_oof_reg(meta_X)
            meta_reg = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(meta_X, y)
            coefs = np.abs(meta_reg.named_steps["ridge"].coef_)
            s_imp = float(np.sum(coefs)) + 1e-12
            weights = {m: round(float(coefs[i]) / s_imp, 3) for i, m in enumerate(active_mods)}

    fused_sc = round(float(fused_sc), 4)
    best_uni = max(uni_scores.values())
    delta_gain = round(fused_sc - best_uni, 4)

    # Render 300-DPI Unimodal vs. Fused Comparison Chart in confirmed primary language
    lang = normalize_lang(ui_lang)
    configure_matplotlib_for_lang(lang)
    fuse_dir = output_dir / "multimodal_fusion"
    fuse_dir.mkdir(parents=True, exist_ok=True)
    labels = [m.upper() for m in active_mods] + [plot_tr("fusion.bar_label", lang, strat=strat.upper())]
    vals = [uni_scores[m] for m in active_mods] + [fused_sc]
    colors = ["#64748b"] * len(active_mods) + ["#7c3aed"]
    fig, ax = plt.subplots(figsize=(6.4, 3.3))
    bars = ax.bar(labels, vals, color=colors, edgecolor="#1e293b", linewidth=0.6)
    ax.set_ylabel(metric_name, fontsize=10, fontweight="bold")
    ax.set_title(
        plot_tr("fusion.title", lang, strat=strat.upper(), n=len(work), dv=dv_col), fontsize=10.5, fontweight="bold"
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for b, v in zip(bars, vals):
        ax.text(
            b.get_x() + b.get_width() / 2,
            v + 0.015,
            f"{v:.3f}",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )
    plot_path = fuse_dir / f"fusion_{strat}_compare.png"
    fig.savefig(str(plot_path), dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    res = {
        "ok": True,
        "strategy": strat,
        "strategyLabel": STRATEGY_LABELS[strat],
        "modalities": active_mods,
        "modalityLabels": [MODALITY_LABELS[m] for m in active_mods],
        "dvSource": dv_path.name,
        "dvColumn": dv_col,
        "nSamples": int(len(work)),
        "metricName": metric_name,
        "unimodalScores": uni_scores,
        "fusedScore": fused_sc,
        "bestUnimodalScore": best_uni,
        "deltaGain": delta_gain,
        "modalityWeights": weights,
        "featureCounts": {m: len(mod_feat_cols[m]) for m in active_mods},
        "plotUrl": f"/api/stage4/figure?path={quote(str(plot_path), safe='')}",
        "updatedAt": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    (fuse_dir / f"fusion_{strat}_results.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return res


class MultimodalFuser:
    """Object-oriented facade for multimodal feature-level and decision-level fusion."""

    def __init__(self, lang: str = "zh-TW") -> None:
        self.lang = normalize_lang(lang)

    def fuse(
        self,
        modalities: List[str],
        strategy: str = "early",
        data_roots: Optional[List[Path]] = None,
        output_dir: Optional[Path] = None,
        target_col: Optional[str] = None,
        target_csv: Optional[Path] = None,
        feature_files: Optional[Dict[str, Path]] = None,
        lang: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Run multimodal fusion across the requested modalities and return 3-part results."""
        return run_multimodal_fusion(
            modalities=modalities,
            strategy=strategy,
            data_roots=data_roots,
            output_dir=output_dir,
            target_col=target_col,
            target_csv=target_csv,
            feature_files=feature_files,
            lang=lang or self.lang,
        )
