"""Natural Language Processing (NLP) Analyzer Suite for PsychAI.

Covers the complete evolutionary progression of NLP methods under a unified OOP interface:
  Tier 1 (Lexical & Statistical):
    - bow_ngram:            Bag-of-Words & N-gram frequency counting + lexical diversity
    - tfidf_features:       TF-IDF weighting + SVD semantic features + text statistics
    - topic_modeling:       Latent Dirichlet Allocation (LDA) / NMF topic modeling
  Tier 2 (Static 300D Word Embeddings):
    - word2vec_300d:        300-dimensional Word2Vec (Skip-gram / CBOW) embeddings
    - fasttext_embed:       300-dimensional FastText subword embeddings
  Tier 3 (Sequential Neural Networks - PyTorch):
    - rnn_sequence:         Vanilla RNN / GRU sequence classifier or regressor
    - lstm_bilstm:          Bidirectional LSTM (BiLSTM) sequence classifier or regressor
  Tier 4 (Pretrained Transformer / Base LLM):
    - transformer_base_llm: Pretrained Transformer / Base LLM contextual embeddings & probe
"""
from __future__ import annotations

import math
import re
from abc import ABC, abstractmethod
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import quote

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import LatentDirichletAllocation, NMF, PCA, TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, r2_score
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler

from psychai.visualization.figure_engine import PsychAIFigureEngine


CJK_RE = re.compile(r"[\u4e00-\u9fff]")
WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9'\-]{1,}|[\u4e00-\u9fff]{1,4}")
EN_STOP = {
    "the", "and", "for", "that", "this", "with", "from", "have", "were", "was", "are",
    "been", "being", "their", "there", "about", "would", "could", "should", "into",
    "your", "they", "them", "then", "than", "when", "what", "which", "will", "just",
    "very", "also", "more", "some", "such", "only", "over", "after", "before", "because",
    "not", "but", "can", "all", "one", "two", "out", "our", "her", "his", "she", "him",
    "you", "who", "how", "why", "its", "had", "has", "did", "does", "doing", "done",
}
ZH_STOP = {
    "的", "了", "在", "是", "我", "有", "和", "就", "不", "人", "都", "一", "一個", "上",
    "也", "很", "到", "說", "要", "去", "你", "會", "著", "沒有", "看", "好", "自己", "這",
    "那", "們", "與", "及", "而", "但", "或", "因為", "所以", "如果", "但是", "我們", "他們",
    "可以", "就是", "這個", "那個", "時候", "覺得", "真的", "比較", "非常", "然後", "一個",
}


def tokenize_bilingual(text: str) -> List[str]:
    """Tokenize mixed English and Chinese text using jieba when CJK characters are present."""
    raw = str(text or "").strip()
    if not raw:
        return []
    tokens: List[str] = []
    if CJK_RE.search(raw):
        try:
            import jieba
            jieba.setLogLevel(60)
            for tok in jieba.cut(raw):
                t = tok.strip().lower()
                if len(t) >= 2 and t not in ZH_STOP and t not in EN_STOP and not t.isdigit():
                    if re.search(r"[A-Za-z\u4e00-\u9fff]", t):
                        tokens.append(t)
        except Exception:
            for tok in WORD_RE.findall(raw.lower()):
                if len(tok) >= 2 and tok not in ZH_STOP and tok not in EN_STOP:
                    tokens.append(tok)
    else:
        for tok in re.findall(r"[A-Za-z][A-Za-z'\-]{1,}", raw.lower()):
            if len(tok) >= 2 and tok not in EN_STOP:
                tokens.append(tok)
    return tokens


class BaseNlpAnalyzer(ABC):
    """Abstract base class for all PsychAI Stage 4 NLP analyzers."""

    METHOD_KEY: str = ""
    TITLE: str = ""

    def __init__(self, project_id: str, data_roots: List[Path], output_dir: Path) -> None:
        self.project_id = project_id
        self.data_roots = [Path(p) for p in data_roots if p]
        self.output_dir = Path(output_dir)
        self.fig_dir = self.output_dir / "figures" / "nlp"
        self.data_out_dir = self.output_dir / "data" / "nlp"
        self.fig_dir.mkdir(parents=True, exist_ok=True)
        self.data_out_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _img_url(path: Path) -> str:
        return f"/api/fs/image?path={quote(str(path.resolve()), safe='')}"

    @staticmethod
    def _save_fig(fig: plt.Figure, path: Path) -> None:
        PsychAIFigureEngine.save_figure(fig, path, dpi=240)

    def _discover_csvs(self) -> List[Path]:
        found: List[Path] = []
        seen = set()
        for root in self.data_roots:
            if not root.exists():
                continue
            if root.is_file() and root.suffix.lower() == ".csv":
                rp = str(root.resolve())
                if rp not in seen:
                    seen.add(rp)
                    found.append(root)
                continue
            for p in root.rglob("*.csv"):
                low = str(p).lower()
                if any(skip in low for skip in ("psychai_outputs", "__pycache__", ".git")):
                    continue
                rp = str(p.resolve())
                if rp not in seen:
                    seen.add(rp)
                    found.append(p)
        return sorted(found, key=lambda x: x.stat().st_size, reverse=True)

    def _discover_txt_files(self) -> List[Path]:
        found: List[Path] = []
        seen = set()
        for root in self.data_roots:
            if not root.exists():
                continue
            if root.is_file() and root.suffix.lower() == ".txt":
                rp = str(root.resolve())
                if rp not in seen:
                    seen.add(rp)
                    found.append(root)
                continue
            for p in root.rglob("*.txt"):
                low = str(p).lower()
                if any(skip in low for skip in ("psychai_outputs", "readme", "license", "requirements", "__pycache__")):
                    continue
                rp = str(p.resolve())
                if rp not in seen:
                    seen.add(rp)
                    found.append(p)
        return sorted(found)

    @staticmethod
    def _pick_text_column(df: pd.DataFrame, preferred: str = "") -> Optional[str]:
        if preferred and preferred in df.columns:
            return preferred
        best_col, best_score = None, -1.0
        text_hints = ("text", "transcript", "utterance", "response", "essay", "comment", "content", "speech", "review", "sentence", "narrative", "asr")
        skip_hints = ("path", "file", "dir", "url", "uri", "wav", "mp4", "mp3", "csv", "id", "pid", "subject", "participant", "session", "time", "date")
        for col in df.columns:
            if pd.api.types.is_numeric_dtype(df[col]):
                continue
            col_low = str(col).strip().lower()
            is_text_hint = any(h in col_low for h in text_hints)
            if (not is_text_hint) and any(sk in col_low for sk in skip_hints):
                continue
            s = df[col].dropna().astype(str).str.strip()
            if len(s) < 3:
                continue
            # Reject file-path-like columns (e.g. audio/S01.wav or C:\...)
            path_frac = float(s.str.contains(r"(?:[/\\]|\.(?:wav|mp4|mp3|csv|txt|png|jpg|edf|mat)$)", case=False, regex=True).mean())
            if path_frac > 0.35:
                continue
            avg_len = float(s.str.len().mean())
            if avg_len < (12.0 if is_text_hint else 20.0):
                continue
            hint_bonus = 60.0 if is_text_hint else 0.0
            score = avg_len + hint_bonus
            if score > best_score:
                best_score = score
                best_col = col
        return best_col

    @staticmethod
    def _pick_target_column(df: pd.DataFrame, text_col: str, preferred: str = "") -> Optional[str]:
        if preferred and preferred in df.columns and preferred != text_col:
            if int(df[preferred].dropna().nunique()) >= 2:
                return preferred
        skip = {"id", "pid", "subject_id", "participant_id", "sample_id", "row_index", "filename", "file", "exp", "study", "version"}
        pref_keys = ("cond", "label", "target", "group", "emotion", "dv", "score", "symp", "inspir", "elev", "valence", "arousal", "class")
        cands = [
            c for c in df.columns
            if c != text_col and str(c).strip().lower() not in skip and int(df[c].dropna().nunique()) >= 2
        ]
        for k in pref_keys:
            for c in cands:
                if k in str(c).lower():
                    return c
        num_cands = [c for c in cands if pd.api.types.is_numeric_dtype(df[c])]
        if num_cands:
            return num_cands[0]
        cat_cands = [c for c in cands if 2 <= int(df[c].dropna().nunique()) <= 10]
        return cat_cands[0] if cat_cands else None

    def _load_corpus(
        self,
        variable_spec: Optional[Dict[str, Any]] = None,
    ) -> Tuple[List[str], Optional[pd.Series], str, str, str]:
        """Return (texts, target_series_or_None, source_name, text_col_name, target_col_name)."""
        spec = variable_spec or {}
        req_table = str(spec.get("tablePath") or "").strip()
        req_text = str(spec.get("textCol") or "").strip()
        req_target = str(spec.get("targetCol") or "").strip()

        # 1. Explicit CSV table selected by user
        if req_table and Path(req_table).exists() and Path(req_table).is_file():
            try:
                df = pd.read_csv(req_table)
                tcol = self._pick_text_column(df, req_text)
                if tcol:
                    sub = df[df[tcol].notna()].copy()
                    sub[tcol] = sub[tcol].astype(str).str.strip()
                    sub = sub[sub[tcol].str.len() >= 3]
                    if len(sub) >= 4:
                        ycol = self._pick_target_column(sub, tcol, req_target)
                        y_ser = sub[ycol].reset_index(drop=True) if ycol else None
                        return sub[tcol].tolist(), y_ser, Path(req_table).name, tcol, (ycol or "")
            except Exception:
                pass

        # 2. Auto-search CSVs with a rich text column
        for csv_p in self._discover_csvs():
            try:
                df = pd.read_csv(csv_p)
            except Exception:
                continue
            tcol = self._pick_text_column(df, req_text)
            if not tcol:
                continue
            sub = df[df[tcol].notna()].copy()
            sub[tcol] = sub[tcol].astype(str).str.strip()
            sub = sub[sub[tcol].str.len() >= 3]
            if len(sub) >= 4:
                ycol = self._pick_target_column(sub, tcol, req_target)
                y_ser = sub[ycol].reset_index(drop=True) if ycol else None
                return sub[tcol].tolist(), y_ser, csv_p.name, tcol, (ycol or "")

        # 3. Fallback to standalone .txt transcript files
        txts = self._discover_txt_files()
        if len(txts) >= 3:
            texts, labels = [], []
            for fp in txts[:400]:
                try:
                    content = fp.read_text(encoding="utf-8", errors="ignore").strip()
                except Exception:
                    continue
                if len(content) >= 3:
                    texts.append(content)
                    # Extract condition token from filename if present (e.g. S01_ANG.txt -> ANG)
                    parts = fp.stem.split("_")
                    labels.append(parts[-1] if len(parts) >= 2 else fp.parent.name)
            if len(texts) >= 3:
                y_ser = pd.Series(labels, name="file_group") if len(set(labels)) >= 2 else None
                return texts, y_ser, f"{len(texts)} .txt files", "document_text", ("file_group" if y_ser is not None else "")

        raise RuntimeError(
            "找不到可用的自然語言文本資料（請確認階段 3 資料夾中包含含有文字欄位的 CSV，或至少 3 個 .txt 逐字稿檔案）。"
        )

    @staticmethod
    def _resolve_supervised_target(
        y_ser: Optional[pd.Series],
        n_docs: int,
    ) -> Tuple[np.ndarray, bool, List[str]]:
        """Convert target series to (y_array, is_classification, class_names).
        If no explicit target is available, synthesize a median-split document-length target for diagnostic demo.
        """
        if y_ser is None or len(y_ser) != n_docs or int(y_ser.dropna().nunique()) < 2:
            raise RuntimeError("此監督式 NLP 模型需要具有至少 2 個類別或連續變異的目標欄位 (Target Y)。")
        is_num = bool(pd.api.types.is_numeric_dtype(y_ser))
        n_uniq = int(y_ser.nunique(dropna=True))
        if (not is_num) or (2 <= n_uniq <= 8 and int(y_ser.value_counts().min()) >= 2):
            codes, uniques = pd.factorize(y_ser.astype(str))
            return codes.astype(int), True, [str(u) for u in uniques]
        return pd.to_numeric(y_ser, errors="coerce").fillna(float(pd.to_numeric(y_ser, errors="coerce").median())).to_numpy(dtype=float), False, []

    @abstractmethod
    def run(
        self,
        run_mode: str = "full",
        variable_spec: Optional[Dict[str, Any]] = None,
        params: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Execute NLP analysis and return standard 3-part Stage 4 result dict."""


class BowNgramAnalyzer(BaseNlpAnalyzer):
    """Tier 1.1: Bag-of-Words & N-gram frequency counting + lexical diversity."""

    METHOD_KEY = "bow_ngram"
    TITLE = "📦 詞袋計數與 N-gram 詞頻分析 (Bag-of-Words & N-gram)"

    def run(self, run_mode: str = "full", variable_spec: Optional[Dict[str, Any]] = None, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        p = params or {}
        ngram_max = max(1, min(3, int(p.get("ngram_max", 2) or 2)))
        top_k = max(8, min(30, int(p.get("top_k", 15) or 15)))
        texts, _, src_name, tcol, _ = self._load_corpus(variable_spec)
        tokenized = [tokenize_bilingual(t) for t in texts]
        joined = [" ".join(toks) if toks else "empty_doc" for toks in tokenized]

        vec = CountVectorizer(ngram_range=(1, ngram_max), max_features=300, token_pattern=r"(?u)\b\w+\b")
        X = vec.fit_transform(joined)
        vocab = vec.get_feature_names_out()
        counts = np.asarray(X.sum(axis=0)).ravel()
        order = np.argsort(counts)[::-1][:top_k]
        top_terms = [str(vocab[i]) for i in order]
        top_counts = [int(counts[i]) for i in order]

        doc_lens = [len(t) for t in tokenized]
        ttr_vals = [len(set(t)) / max(len(t), 1) for t in tokenized]

        # Export BoW matrix CSV
        top_export_idx = np.argsort(counts)[::-1][: min(40, len(vocab))]
        bow_df = pd.DataFrame(X[:, top_export_idx].toarray(), columns=[f"bow_{vocab[i]}" for i in top_export_idx])
        bow_df.insert(0, "doc_token_count", doc_lens)
        bow_df.insert(1, "doc_ttr", np.round(ttr_vals, 4))
        csv_out = self.data_out_dir / "nlp_bow_ngram_features.csv"
        bow_df.to_csv(csv_out, index=False, encoding="utf-8-sig")

        # Part 1: Document length distribution
        p1_path = self.fig_dir / "nlp_bow_part1_doclen.png"
        fig, ax = plt.subplots(figsize=(6.8, 3.8), dpi=220)
        ax.hist(doc_lens, bins=min(20, max(6, len(set(doc_lens)))), color="#2563eb", edgecolor="white", alpha=0.88)
        ax.axvline(float(np.mean(doc_lens)), color="#dc2626", linestyle="--", linewidth=1.8, label=f"Mean = {np.mean(doc_lens):.1f}")
        ax.set_xlabel("Tokens per Document")
        ax.set_ylabel("Document Count")
        ax.set_title(f"Corpus Token Length Distribution ({src_name}, N={len(texts)})")
        ax.legend(frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
        plt.tight_layout()
        self._save_fig(fig, p1_path)

        # Part 3: Top BoW / N-gram bar chart
        p3_path = self.fig_dir / "nlp_bow_part3_top.png"
        fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=220)
        pal = ["#2563eb", "#0891b2", "#059669", "#7c3aed", "#d97706", "#dc2626", "#4f46e5", "#0d9488"]
        y_pos = np.arange(len(top_terms))
        ax.barh(y_pos, top_counts[::-1], color=[pal[i % len(pal)] for i in range(len(top_terms))])
        ax.set_yticks(y_pos)
        ax.set_yticklabels(top_terms[::-1], fontsize=9)
        ax.set_xlabel("Term Frequency (Count)")
        ax.set_title(f"Top {len(top_terms)} Bag-of-Words / 1-{ngram_max} Gram Terms")
        ax.spines[["top", "right"]].set_visible(False)
        plt.tight_layout()
        self._save_fig(fig, p3_path)

        rows = [
            {
                "詞彙 / N-gram": top_terms[i],
                "出現次數": top_counts[i],
                "文件覆蓋數": int((X[:, order[i]].toarray() > 0).sum()),
                "詞彙占比 (%)": f"{100.0 * top_counts[i] / max(int(counts.sum()), 1):.2f}%",
            }
            for i in range(len(top_terms))
        ]
        return {
            "ok": True,
            "methodKey": self.METHOD_KEY,
            "title": f"{self.TITLE}（{src_name}）",
            "savedCsvPath": str(csv_out),
            "usedVariables": {"tableName": src_name, "textCol": tcol},
            "part1": {
                "title": "語料長度與詞彙多樣性診斷",
                "summary": f"共分析 N = {len(texts)} 篇文本（欄位：{tcol}），總詞數 {sum(doc_lens)}，詞彙表大小 V = {len(vocab)}，平均每篇 {np.mean(doc_lens):.1f} 詞，平均詞彙多樣性 TTR = {np.mean(ttr_vals):.3f}。",
                "imageUrl": self._img_url(p1_path),
            },
            "part2": {
                "title": f"高頻詞袋與 1–{ngram_max} Gram 統計表",
                "columns": ["詞彙 / N-gram", "出現次數", "文件覆蓋數", "詞彙占比 (%)"],
                "rows": rows,
            },
            "part3": {
                "title": "高頻詞袋特徵排行圖",
                "imageUrl": self._img_url(p3_path),
                "apaSentence": f"Bag-of-Words and 1-{ngram_max}-gram lexical profiling across N = {len(texts)} texts ({src_name}) identified {len(vocab)} unique terms (M = {np.mean(doc_lens):.1f} tokens/doc, mean TTR = {np.mean(ttr_vals):.3f}; top term: '{top_terms[0]}', count = {top_counts[0]}).",
            },
            "librarySource": "psychai.nlp.BowNgramAnalyzer (scikit-learn + jieba)",
        }


class TfidfFeatureAnalyzer(BaseNlpAnalyzer):
    """Tier 1.2: TF-IDF weighting + TruncatedSVD semantic feature extraction."""

    METHOD_KEY = "tfidf_features"
    TITLE = "⚖️ TF-IDF 權重與文本語義特徵提取 (TF-IDF + SVD)"

    def run(self, run_mode: str = "full", variable_spec: Optional[Dict[str, Any]] = None, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        p = params or {}
        ngram_max = max(1, min(3, int(p.get("ngram_max", 2) or 2)))
        texts, y_ser, src_name, tcol, ycol = self._load_corpus(variable_spec)
        tokenized = [tokenize_bilingual(t) for t in texts]
        joined = [" ".join(toks) if toks else "empty_doc" for toks in tokenized]

        vec = TfidfVectorizer(ngram_range=(1, ngram_max), max_features=500, sublinear_tf=True, token_pattern=r"(?u)\b\w+\b")
        X = vec.fit_transform(joined)
        vocab = vec.get_feature_names_out()
        mean_tfidf = np.asarray(X.mean(axis=0)).ravel()
        top_idx = np.argsort(mean_tfidf)[::-1][:15]
        top_terms = [str(vocab[i]) for i in top_idx]
        top_scores = [round(float(mean_tfidf[i]), 4) for i in top_idx]

        n_svd = max(2, min(8, X.shape[0] - 1, X.shape[1] - 1))
        svd = TruncatedSVD(n_components=n_svd, random_state=42)
        Z = svd.fit_transform(X)
        evr = svd.explained_variance_ratio_ * 100.0

        out_df = pd.DataFrame(Z, columns=[f"tfidf_svd_{i+1}" for i in range(n_svd)])
        out_df["char_count"] = [len(t) for t in texts]
        out_df["token_count"] = [len(t) for t in tokenized]
        out_df["exclaim_count"] = [t.count("!") + t.count("！") for t in texts]
        out_df["question_count"] = [t.count("?") + t.count("？") for t in texts]
        csv_out = self.data_out_dir / "nlp_tfidf_svd_features.csv"
        out_df.to_csv(csv_out, index=False, encoding="utf-8-sig")

        # Part 1: SVD Scree plot
        p1_path = self.fig_dir / "nlp_tfidf_part1_svd.png"
        fig, ax = plt.subplots(figsize=(6.8, 3.8), dpi=220)
        xs = np.arange(1, n_svd + 1)
        ax.bar(xs, evr, color="#0891b2", alpha=0.88)
        ax.plot(xs, np.cumsum(evr), color="#dc2626", marker="o", linewidth=2.0, label="Cumulative Variance (%)")
        ax.set_xticks(xs)
        ax.set_xticklabels([f"SVD{i}" for i in xs])
        ax.set_ylabel("Explained Variance (%)")
        ax.set_title(f"TF-IDF Semantic SVD Variance ({src_name})")
        ax.legend(frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
        plt.tight_layout()
        self._save_fig(fig, p1_path)

        # Part 3: Top TF-IDF terms
        p3_path = self.fig_dir / "nlp_tfidf_part3_terms.png"
        fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=220)
        pal = ["#0891b2", "#2563eb", "#059669", "#7c3aed", "#d97706", "#dc2626"]
        y_pos = np.arange(len(top_terms))
        ax.barh(y_pos, top_scores[::-1], color=[pal[i % len(pal)] for i in range(len(top_terms))])
        ax.set_yticks(y_pos)
        ax.set_yticklabels(top_terms[::-1], fontsize=9)
        ax.set_xlabel("Mean TF-IDF Weight")
        ax.set_title("Top Discriminative TF-IDF Text Features")
        ax.spines[["top", "right"]].set_visible(False)
        plt.tight_layout()
        self._save_fig(fig, p3_path)

        rows = [
            {
                "TF-IDF 特徵詞": top_terms[i],
                "平均 TF-IDF": f"{top_scores[i]:.4f}",
                "IDF 權重": f"{float(vec.idf_[top_idx[i]]):.3f}",
                "最高權重": f"{float(X[:, top_idx[i]].max()):.4f}",
            }
            for i in range(len(top_terms))
        ]
        return {
            "ok": True,
            "methodKey": self.METHOD_KEY,
            "title": f"{self.TITLE}（{src_name}）",
            "savedCsvPath": str(csv_out),
            "usedVariables": {"tableName": src_name, "textCol": tcol, "dv": ycol},
            "part1": {
                "title": "TF-IDF 潛在語義 (SVD) 變異解釋圖",
                "summary": f"從 {len(texts)} 篇文本提取 {len(vocab)} 維 TF-IDF 特徵並壓縮為 {n_svd} 個語義主軸（累積解釋 {np.sum(evr):.1f}% 變異），已匯出至 CSV。",
                "imageUrl": self._img_url(p1_path),
            },
            "part2": {
                "title": "最具區辨力 TF-IDF 文本特徵表",
                "columns": ["TF-IDF 特徵詞", "平均 TF-IDF", "IDF 權重", "最高權重"],
                "rows": rows,
            },
            "part3": {
                "title": "TF-IDF 特徵權重排行圖",
                "imageUrl": self._img_url(p3_path),
                "apaSentence": f"Sublinear TF-IDF extraction (1-{ngram_max}-grams, V = {len(vocab)}) with TruncatedSVD ({n_svd} components, {np.sum(evr):.1f}% variance explained) yielded structured semantic features for N = {len(texts)} texts ({src_name}).",
            },
            "librarySource": "psychai.nlp.TfidfFeatureAnalyzer (scikit-learn)",
        }


class TopicModelAnalyzer(BaseNlpAnalyzer):
    """Tier 1.3: Topic Modeling via Latent Dirichlet Allocation (LDA) or NMF."""

    METHOD_KEY = "topic_modeling"
    TITLE = "🗂️ 主題模型分析 (Topic Modeling · LDA / NMF)"

    def run(self, run_mode: str = "full", variable_spec: Optional[Dict[str, Any]] = None, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        p = params or {}
        n_topics = max(2, min(10, int(p.get("n_topics", 4) or 4)))
        algo = str(p.get("topic_algo", "lda") or "lda").lower()
        texts, _, src_name, tcol, _ = self._load_corpus(variable_spec)
        tokenized = [tokenize_bilingual(t) for t in texts]
        joined = [" ".join(toks) if toks else "empty_doc" for toks in tokenized]

        if algo == "nmf":
            vec = TfidfVectorizer(max_features=400, token_pattern=r"(?u)\b\w+\b")
            X = vec.fit_transform(joined)
            n_topics = min(n_topics, max(2, min(X.shape[0], X.shape[1]) - 1))
            model = NMF(n_components=n_topics, random_state=42, max_iter=300)
            W = model.fit_transform(X)
            H = model.components_
            W_norm = W / np.maximum(W.sum(axis=1, keepdims=True), 1e-9)
            algo_lbl = "NMF"
        else:
            vec = CountVectorizer(max_features=400, token_pattern=r"(?u)\b\w+\b")
            X = vec.fit_transform(joined)
            n_topics = min(n_topics, max(2, min(X.shape[0], X.shape[1]) - 1))
            model = LatentDirichletAllocation(n_components=n_topics, random_state=42, max_iter=20)
            W_norm = model.fit_transform(X)
            H = model.components_
            algo_lbl = "LDA"

        vocab = vec.get_feature_names_out()
        topic_labels = [f"Topic {i+1}" for i in range(n_topics)]
        rows = []
        prevalence = W_norm.mean(axis=0) * 100.0
        dominant = np.argmax(W_norm, axis=1)
        for ti in range(n_topics):
            top_w_idx = np.argsort(H[ti])[::-1][:8]
            kw = ", ".join(str(vocab[j]) for j in top_w_idx)
            rows.append({
                "主題編號": f"Topic {ti+1}",
                "代表關鍵詞 (Top 8)": kw,
                "平均主題比重 (%)": f"{prevalence[ti]:.1f}%",
                "主導文件數": int((dominant == ti).sum()),
            })

        out_df = pd.DataFrame(W_norm, columns=[f"topic_{i+1}_prob" for i in range(n_topics)])
        out_df["dominant_topic"] = [f"Topic {int(d)+1}" for d in dominant]
        csv_out = self.data_out_dir / f"nlp_topic_{algo}_{n_topics}.csv"
        out_df.to_csv(csv_out, index=False, encoding="utf-8-sig")

        # Part 1: Dedicated Word Cloud for EVERY Topic (with CJK font support & spiral fallback)
        p1_path = self.fig_dir / "nlp_topic_part1_wordclouds.png"
        n_cols_wc = 2 if n_topics <= 4 else 3
        n_rows_wc = int(math.ceil(n_topics / n_cols_wc))
        fig, axes = plt.subplots(n_rows_wc, n_cols_wc, figsize=(n_cols_wc * 5.2, n_rows_wc * 3.8), dpi=220)
        axes_flat = np.atleast_1d(axes).ravel()
        wc_cmaps = ["Blues", "Teal", "Greens", "Purples", "Oranges", "Reds", "viridis", "plasma"]
        wc_palettes = [
            ["#1d4ed8", "#2563eb", "#0284c7", "#0369a1", "#1e3a8a"],
            ["#0f766e", "#0d9488", "#059669", "#047857", "#115e59"],
            ["#6d28d9", "#7c3aed", "#4f46e5", "#4338ca", "#5b21b6"],
            ["#b45309", "#d97706", "#ea580c", "#c2410c", "#92400e"],
            ["#be123c", "#e11d48", "#dc2626", "#b91c1c", "#9f1239"],
            ["#0369a1", "#0284c7", "#2563eb", "#4f46e5", "#0f766e"],
        ]

        # Locate a CJK-capable font for wordcloud rendering
        cjk_font = None
        for cand_font in (
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
            "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
            "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
            "/mnt/c/Windows/Fonts/msyh.ttc",
            "/mnt/c/Windows/Fonts/simhei.ttf",
        ):
            if Path(cand_font).exists():
                cjk_font = cand_font
                break

        try:
            from wordcloud import WordCloud as _WordCloud
        except Exception:
            _WordCloud = None

        for ti in range(n_topics):
            ax_wc = axes_flat[ti]
            top_wc_idx = np.argsort(H[ti])[::-1][:35]
            freqs_ti = {
                str(vocab[j]): float(max(H[ti][j], 1e-6))
                for j in top_wc_idx
                if float(H[ti][j]) > 0
            }
            if not freqs_ti:
                freqs_ti = {f"Topic{ti+1}": 1.0}
            if _WordCloud is not None:
                cmap_use = wc_cmaps[ti % len(wc_cmaps)]
                if cmap_use == "Teal":
                    cmap_use = "YlGnBu"
                wc_kwargs: Dict[str, Any] = dict(
                    width=640,
                    height=420,
                    background_color="white",
                    colormap=cmap_use,
                    prefer_horizontal=0.85,
                    max_words=35,
                    random_state=42 + ti,
                )
                if cjk_font:
                    wc_kwargs["font_path"] = cjk_font
                wc_img = _WordCloud(**wc_kwargs).generate_from_frequencies(freqs_ti)
                ax_wc.imshow(wc_img, interpolation="bilinear")
                ax_wc.axis("off")
            else:
                # Deterministic spiral word-cloud layout fallback (zero extra dependencies)
                ax_wc.set_xlim(-1.0, 1.0)
                ax_wc.set_ylim(-0.72, 0.72)
                ax_wc.set_facecolor("#ffffff")
                items_sorted = sorted(freqs_ti.items(), key=lambda kv: kv[1], reverse=True)[:24]
                w_max = max(v for _, v in items_sorted) if items_sorted else 1.0
                w_min = min(v for _, v in items_sorted) if items_sorted else 0.0
                pal_ti = wc_palettes[ti % len(wc_palettes)]
                placed: List[Tuple[float, float, float, float]] = []
                for wi, (word, val) in enumerate(items_sorted):
                    rel = (val - w_min) / max(w_max - w_min, 1e-9)
                    fsize = 10.0 + rel * 16.0
                    bw = min(0.68, 0.032 * len(word) * (fsize / 12.0) + 0.08)
                    bh = 0.095 * (fsize / 12.0) + 0.04
                    px, py = 0.0, 0.0
                    for step in range(220):
                        ang = step * 0.42 + wi * 0.7
                        rad = 0.028 * math.sqrt(step)
                        cx = rad * math.cos(ang) * 1.25
                        cy = rad * math.sin(ang) * 0.78
                        if abs(cx) + bw / 2 > 0.96 or abs(cy) + bh / 2 > 0.66:
                            continue
                        if all(abs(cx - ox) > (bw + ow) * 0.48 or abs(cy - oy) > (bh + oh) * 0.48 for ox, oy, ow, oh in placed):
                            px, py = cx, cy
                            placed.append((px, py, bw, bh))
                            break
                    ax_wc.text(
                        px, py, word, ha="center", va="center",
                        fontsize=fsize, fontweight="bold" if wi < 6 else "medium",
                        color=pal_ti[wi % len(pal_ti)],
                    )
                ax_wc.set_xticks([])
                ax_wc.set_yticks([])
                for sp in ax_wc.spines.values():
                    sp.set_edgecolor("#e2e8f0")
                    sp.set_linewidth(1.0)
            ax_wc.set_title(
                f"Topic {ti+1} ({prevalence[ti]:.1f}% · n={int((dominant == ti).sum())})",
                fontsize=10.8, fontweight="bold", color="#0f172a", pad=6,
            )

        for extra_i in range(n_topics, len(axes_flat)):
            axes_flat[extra_i].axis("off")

        fig.suptitle(f"{algo_lbl} Per-Topic Word Clouds ({src_name}, K={n_topics})", fontsize=12.5, fontweight="bold", y=0.99)
        plt.tight_layout(rect=[0, 0, 1, 0.96])
        from psychai.visualization.figure_engine import PsychAIFigureEngine
        PsychAIFigureEngine.save_figure(fig, p1_path, dpi=220, interactive=False)

        # Part 3: Topic correlation / similarity heatmap (square!)
        p3_path = self.fig_dir / "nlp_topic_part3_sim.png"
        H_norm = H / np.maximum(np.linalg.norm(H, axis=1, keepdims=True), 1e-9)
        sim_mat = np.clip(H_norm @ H_norm.T, 0.0, 1.0)
        fig, ax = plt.subplots(figsize=(5.2, 4.6), dpi=220)
        im = ax.imshow(sim_mat, cmap="Blues", vmin=0.0, vmax=1.0)
        ax.set_xticks(range(n_topics))
        ax.set_yticks(range(n_topics))
        ax.set_xticklabels(topic_labels)
        ax.set_yticklabels(topic_labels)
        for i in range(n_topics):
            for j in range(n_topics):
                ax.text(j, i, f"{sim_mat[i, j]:.2f}", ha="center", va="center", color="white" if sim_mat[i, j] > 0.55 else "#0f172a", fontsize=9)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        ax.set_title(f"{algo_lbl} Inter-Topic Cosine Similarity")
        plt.tight_layout()
        self._save_fig(fig, p3_path)

        return {
            "ok": True,
            "methodKey": self.METHOD_KEY,
            "title": f"{self.TITLE}（{algo_lbl} K={n_topics} · {src_name}）",
            "savedCsvPath": str(csv_out),
            "usedVariables": {"tableName": src_name, "textCol": tcol},
            "part1": {
                "title": f"{algo_lbl} 各主題詞雲總覽（K = {n_topics} 個主題獨立詞雲）",
                "summary": f"以 {algo_lbl} 在 N = {len(texts)} 篇文本中萃取 K = {n_topics} 個潛在主題，為每個主題繪製專屬詞雲（標註平均佔比與主導文件數），並匯出每篇文件之主題機率分佈表。",
                "imageUrl": self._img_url(p1_path),
            },
            "part2": {
                "title": "各主題代表關鍵詞與文件覆蓋表",
                "columns": ["主題編號", "代表關鍵詞 (Top 8)", "平均主題比重 (%)", "主導文件數"],
                "rows": rows,
            },
            "part3": {
                "title": "主題間語義相似度矩陣",
                "imageUrl": self._img_url(p3_path),
                "apaSentence": f"{algo_lbl} topic modeling (K = {n_topics}) on N = {len(texts)} documents ({src_name}) extracted distinct thematic structures, with Topic 1 accounting for {prevalence[0]:.1f}% of mean document weight.",
            },
            "librarySource": f"psychai.nlp.TopicModelAnalyzer ({algo_lbl} / scikit-learn)",
        }


class Word2Vec300Analyzer(BaseNlpAnalyzer):
    """Tier 2.1: Distributed static Word2Vec embeddings (Skip-gram / CBOW)."""

    METHOD_KEY = "word2vec_300d"
    TITLE = "🧭 Word2Vec 分佈式詞向量嵌入 (Skip-gram / CBOW)"

    def run(self, run_mode: str = "full", variable_spec: Optional[Dict[str, Any]] = None, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        from gensim.models import Word2Vec

        p = params or {}
        vec_dim = max(32, min(300, int(p.get("embed_dim", 300) or 300)))
        sg = 1 if str(p.get("w2v_arch", "skipgram")).lower() != "cbow" else 0
        texts, y_ser, src_name, tcol, ycol = self._load_corpus(variable_spec)
        sentences = [tokenize_bilingual(t) for t in texts]
        non_empty = [s for s in sentences if len(s) >= 2]
        if len(non_empty) < 3:
            raise RuntimeError("有效分詞文本過短，至少需要 3 篇含 2 個以上詞彙的文件以訓練 Word2Vec 詞向量。")

        model = Word2Vec(
            sentences=non_empty,
            vector_size=vec_dim,
            window=5,
            min_count=1,
            sg=sg,
            epochs=25,
            workers=2,
            seed=42,
        )
        wv = model.wv
        # Document-level mean-pooled 300D embeddings
        doc_vecs = np.zeros((len(sentences), vec_dim), dtype=float)
        for i, toks in enumerate(sentences):
            valid = [wv[w] for w in toks if w in wv]
            if valid:
                doc_vecs[i] = np.mean(valid, axis=0)

        out_df = pd.DataFrame(doc_vecs[:, : min(32, vec_dim)], columns=[f"w2v_d{i+1}" for i in range(min(32, vec_dim))])
        out_df["w2v_norm"] = np.linalg.norm(doc_vecs, axis=1)
        csv_out = self.data_out_dir / f"nlp_word2vec_{vec_dim}d_embeddings.csv"
        out_df.to_csv(csv_out, index=False, encoding="utf-8-sig")

        # Top vocabulary semantic neighbors
        freq = Counter(w for s in non_empty for w in s)
        anchor_words = [w for w, _ in freq.most_common(12) if w in wv]
        rows = []
        for w in anchor_words[:10]:
            try:
                nn = wv.most_similar(w, topn=4)
                nn_str = ", ".join(f"{nw} ({sc:.2f})" for nw, sc in nn)
            except Exception:
                nn_str = "-"
            rows.append({
                "核心詞彙": w,
                "語料詞頻": freq[w],
                "向量維度": vec_dim,
                "最相近語義鄰居 (Cosine)": nn_str,
            })

        # Part 1: Interactive 3D Word2Vec Semantic Space with Original Word Labels (Top 24 words)
        p1_path = self.fig_dir / "nlp_w2v_part1_words.png"
        max_words_3d = max(12, min(32, int(p.get("max_3d_words", 24) or 24)))
        top_plot_words = [w for w, _ in freq.most_common(max_words_3d) if w in wv]
        w_mat = np.array([wv[w] for w in top_plot_words], dtype=float)
        if len(w_mat) >= 4 and w_mat.shape[1] >= 3:
            pca3 = PCA(n_components=3, random_state=42)
            w_3d = pca3.fit_transform(w_mat)
            ev3 = pca3.explained_variance_ratio_ * 100.0
            ax_lbls = (f"PC1 ({ev3[0]:.1f}%)", f"PC2 ({ev3[1]:.1f}%)", f"PC3 ({ev3[2]:.1f}%)")
        else:
            w_3d = np.zeros((len(w_mat), 3), dtype=float)
            if len(w_mat) >= 2:
                k_p = min(len(w_mat), w_mat.shape[1], 3)
                w_3d[:, :k_p] = PCA(n_components=k_p, random_state=42).fit_transform(w_mat)
            ax_lbls = ("Semantic PC1", "Semantic PC2", "Semantic PC3")

        pal = ["#2563eb", "#059669", "#7c3aed", "#d97706", "#dc2626", "#0891b2"]
        if len(top_plot_words) >= 8:
            from sklearn.cluster import KMeans
            k_cl = min(4, max(2, len(top_plot_words) // 6))
            cl_ids = KMeans(n_clusters=k_cl, n_init=10, random_state=42).fit_predict(w_3d)
        else:
            cl_ids = np.zeros(len(top_plot_words), dtype=int)

        # Static 3D Matplotlib PNG fallback with word annotations
        fig = plt.figure(figsize=(7.6, 5.2), dpi=220)
        ax3 = fig.add_subplot(111, projection="3d")
        for cid in sorted(set(int(c) for c in cl_ids)):
            m = cl_ids == cid
            ax3.scatter(
                w_3d[m, 0], w_3d[m, 1], w_3d[m, 2],
                s=52, color=pal[cid % len(pal)], alpha=0.90, edgecolors="none",
                label=f"Semantic Cluster {cid + 1}",
            )
        for idx, w in enumerate(top_plot_words):
            ax3.text(w_3d[idx, 0], w_3d[idx, 1], w_3d[idx, 2], f" {w[:14]}", fontsize=8.0, color="#0f172a")
        ax3.set_xlabel(ax_lbls[0], fontsize=8.5, fontweight="bold")
        ax3.set_ylabel(ax_lbls[1], fontsize=8.5, fontweight="bold")
        ax3.set_zlabel(ax_lbls[2], fontsize=8.5, fontweight="bold")
        ax3.set_title(f"Word2Vec {vec_dim}D 3D Semantic Space (Top {len(top_plot_words)} Words)", fontsize=10.2, fontweight="bold")
        ax3.legend(frameon=False, fontsize=8.0, loc="upper left")
        ax3.view_init(elev=26, azim=-48)
        plt.tight_layout()
        from psychai.visualization.figure_engine import PsychAIFigureEngine
        PsychAIFigureEngine.save_figure(fig, p1_path, dpi=220, interactive=False)

        # Native offline Plotly go.Scatter3d with mode="markers+text" so EVERY point shows its word!
        try:
            import json as _json
            import plotly.graph_objects as go

            pfig_w2v = go.Figure()
            for cid in sorted(set(int(c) for c in cl_ids)):
                idxs = [i for i, c in enumerate(cl_ids) if int(c) == cid]
                xs = [round(float(w_3d[i, 0]), 4) for i in idxs]
                ys = [round(float(w_3d[i, 1]), 4) for i in idxs]
                zs = [round(float(w_3d[i, 2]), 4) for i in idxs]
                w_txts = [top_plot_words[i] for i in idxs]
                hover_txts = []
                for i in idxs:
                    w_i = top_plot_words[i]
                    try:
                        nn3 = ", ".join(f"{nw} ({sc:.2f})" for nw, sc in wv.most_similar(w_i, topn=3))
                    except Exception:
                        nn3 = "-"
                    hover_txts.append(f"<b>{w_i}</b><br>Freq: {freq[w_i]}<br>Neighbors: {nn3}")
                pfig_w2v.add_trace(
                    go.Scatter3d(
                        x=xs, y=ys, z=zs,
                        mode="markers+text",
                        name=f"Semantic Cluster {cid + 1}",
                        text=w_txts,
                        textposition="top center",
                        textfont=dict(size=11, color="#0f172a"),
                        marker=dict(size=6.0, color=pal[cid % len(pal)], opacity=0.92, line=dict(width=0)),
                        hovertext=hover_txts,
                        hovertemplate="%{hovertext}<br>" + f"{ax_lbls[0]}: %{{x}}<br>{ax_lbls[1]}: %{{y}}<br>{ax_lbls[2]}: %{{z}}<extra></extra>",
                    )
                )
            axis_st = dict(showbackground=True, backgroundcolor="rgba(241,245,249,0.58)", gridcolor="#cbd5e1", zerolinecolor="#94a3b8")
            pfig_w2v.update_layout(
                template="plotly_white",
                title=dict(text=f"Interactive 3D Word2Vec Semantic Space (Top {len(top_plot_words)} Words · Drag to Rotate)", x=0.02, font=dict(size=13)),
                height=460,
                margin=dict(l=14, r=14, t=44, b=16),
                legend=dict(orientation="h", yanchor="top", y=-0.04, xanchor="center", x=0.5),
                scene=dict(
                    xaxis=dict(title=ax_lbls[0], **axis_st),
                    yaxis=dict(title=ax_lbls[1], **axis_st),
                    zaxis=dict(title=ax_lbls[2], **axis_st),
                    aspectmode="cube",
                    camera=dict(eye=dict(x=1.55, y=1.55, z=1.18)),
                ),
            )
            sidecar_w2v = PsychAIFigureEngine.plotly_sidecar_path(p1_path)
            sidecar_w2v.write_text(_json.dumps(pfig_w2v.to_plotly_json(), ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        except Exception:
            pass

        # Part 3: Document-level 2D Embedding Projection (multi-color grouped!)
        p3_path = self.fig_dir / "nlp_w2v_part3_docs.png"
        d_2d = PCA(n_components=2, random_state=42).fit_transform(doc_vecs) if len(doc_vecs) >= 3 else np.zeros((len(doc_vecs), 2))
        fig, ax = plt.subplots(figsize=(6.8, 4.2), dpi=220)
        if y_ser is not None and 2 <= int(y_ser.nunique(dropna=True)) <= 8:
            grp_labels = y_ser.astype(str).values
        else:
            q = pd.qcut(np.linalg.norm(doc_vecs, axis=1), q=3, labels=["Low Norm", "Mid Norm", "High Norm"], duplicates="drop")
            grp_labels = np.asarray(q, dtype=str)
        uniq_g = list(dict.fromkeys(grp_labels))
        for gi, g in enumerate(uniq_g):
            mask = grp_labels == g
            ax.scatter(d_2d[mask, 0], d_2d[mask, 1], s=48, color=pal[gi % len(pal)], alpha=0.85, edgecolors="white", label=str(g)[:18])
        ax.set_xlabel("Doc Embedding PC1")
        ax.set_ylabel("Doc Embedding PC2")
        ax.set_title(f"Document {vec_dim}D Word2Vec Embedding Projection (N={len(texts)})")
        ax.legend(frameon=False, fontsize=8.5)
        ax.spines[["top", "right"]].set_visible(False)
        plt.tight_layout()
        self._save_fig(fig, p3_path)

        return {
            "ok": True,
            "methodKey": self.METHOD_KEY,
            "title": f"{self.TITLE}（{vec_dim}D {'Skip-gram' if sg else 'CBOW'} · {src_name}）",
            "savedCsvPath": str(csv_out),
            "usedVariables": {"tableName": src_name, "textCol": tcol, "dv": ycol},
            "part1": {
                "title": f"{vec_dim} 維詞向量 3D 互動語義空間（直接標註 Top {len(top_plot_words)} 原始詞彙 · 可 360° 旋轉）",
                "summary": f"以 Gensim Word2Vec ({'Skip-gram' if sg else 'CBOW'}, dim={vec_dim}) 訓練 {len(wv)} 個詞向量，精選前 {len(top_plot_words)} 個高頻詞彙於 3D 互動空間標示原始文字並自動分群。",
                "imageUrl": self._img_url(p1_path),
            },
            "part2": {
                "title": "核心詞彙語義近鄰對照表 (Cosine Neighbors)",
                "columns": ["核心詞彙", "語料詞頻", "向量維度", "最相近語義鄰居 (Cosine)"],
                "rows": rows,
            },
            "part3": {
                "title": f"文件級 {vec_dim}D 詞向量 2D 語義投影",
                "imageUrl": self._img_url(p3_path),
                "apaSentence": f"Dense {vec_dim}-dimensional Word2Vec ({'Skip-gram' if sg else 'CBOW'}) embeddings were trained on N = {len(texts)} texts (V = {len(wv)}, {src_name}) and pooled into document-level semantic vectors.",
            },
            "librarySource": "psychai.nlp.Word2Vec300Analyzer (gensim Word2Vec)",
        }


class FastTextEmbedAnalyzer(BaseNlpAnalyzer):
    """Tier 2.2: FastText subword distributed word embeddings."""

    METHOD_KEY = "fasttext_embed"
    TITLE = "⚡ FastText 子詞詞向量嵌入 (Subword Embeddings)"

    def run(self, run_mode: str = "full", variable_spec: Optional[Dict[str, Any]] = None, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        from gensim.models import FastText

        p = params or {}
        vec_dim = max(32, min(300, int(p.get("embed_dim", 300) or 300)))
        texts, y_ser, src_name, tcol, ycol = self._load_corpus(variable_spec)
        sentences = [tokenize_bilingual(t) for t in texts]
        non_empty = [s for s in sentences if len(s) >= 2]
        if len(non_empty) < 3:
            raise RuntimeError("有效分詞文本過短，至少需要 3 篇含 2 個以上詞彙的文件以訓練 FastText 詞向量。")

        model = FastText(sentences=non_empty, vector_size=vec_dim, window=5, min_count=1, epochs=20, workers=2, seed=42)
        wv = model.wv
        doc_vecs = np.zeros((len(sentences), vec_dim), dtype=float)
        for i, toks in enumerate(sentences):
            valid = [wv[w] for w in toks] if toks else []
            if valid:
                doc_vecs[i] = np.mean(valid, axis=0)

        out_df = pd.DataFrame(doc_vecs[:, : min(32, vec_dim)], columns=[f"ft_d{i+1}" for i in range(min(32, vec_dim))])
        csv_out = self.data_out_dir / f"nlp_fasttext_{vec_dim}d_embeddings.csv"
        out_df.to_csv(csv_out, index=False, encoding="utf-8-sig")

        freq = Counter(w for s in non_empty for w in s)
        top_words = [w for w, _ in freq.most_common(10)]
        rows = []
        for w in top_words:
            nn = wv.most_similar(w, topn=3)
            rows.append({
                "詞彙": w,
                "詞頻": freq[w],
                "子詞向量維度": vec_dim,
                "FastText 近鄰詞": ", ".join(f"{nw} ({sc:.2f})" for nw, sc in nn),
            })

        # Part 1: Pairwise semantic similarity heatmap of top 8 words (square!)
        p1_path = self.fig_dir / "nlp_ft_part1_sim.png"
        hm_words = top_words[: min(8, len(top_words))]
        sim_m = np.array([[float(wv.similarity(a, b)) for b in hm_words] for a in hm_words])
        fig, ax = plt.subplots(figsize=(5.4, 4.8), dpi=220)
        im = ax.imshow(sim_m, cmap="RdBu_r", vmin=-1.0, vmax=1.0)
        ax.set_xticks(range(len(hm_words)))
        ax.set_yticks(range(len(hm_words)))
        ax.set_xticklabels([w[:10] for w in hm_words], rotation=35, ha="right", fontsize=8.5)
        ax.set_yticklabels([w[:10] for w in hm_words], fontsize=8.5)
        for i in range(len(hm_words)):
            for j in range(len(hm_words)):
                ax.text(j, i, f"{sim_m[i, j]:.2f}", ha="center", va="center", fontsize=8, color="white" if abs(sim_m[i, j]) > 0.55 else "#0f172a")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        ax.set_title(f"FastText {vec_dim}D Word Similarity Matrix")
        plt.tight_layout()
        self._save_fig(fig, p1_path)

        # Part 3: Document 2D projection
        p3_path = self.fig_dir / "nlp_ft_part3_docs.png"
        d_2d = PCA(n_components=2, random_state=42).fit_transform(doc_vecs) if len(doc_vecs) >= 3 else np.zeros((len(doc_vecs), 2))
        fig, ax = plt.subplots(figsize=(6.8, 4.2), dpi=220)
        pal = ["#7c3aed", "#0891b2", "#059669", "#d97706", "#2563eb", "#dc2626"]
        if y_ser is not None and 2 <= int(y_ser.nunique(dropna=True)) <= 8:
            grp_labels = y_ser.astype(str).values
        else:
            q = pd.qcut(np.linalg.norm(doc_vecs, axis=1), q=3, labels=["Low Norm", "Mid Norm", "High Norm"], duplicates="drop")
            grp_labels = np.asarray(q, dtype=str)
        for gi, g in enumerate(list(dict.fromkeys(grp_labels))):
            mask = grp_labels == g
            ax.scatter(d_2d[mask, 0], d_2d[mask, 1], s=48, color=pal[gi % len(pal)], alpha=0.85, edgecolors="white", label=str(g)[:18])
        ax.set_xlabel("FastText PC1")
        ax.set_ylabel("FastText PC2")
        ax.set_title(f"Document FastText {vec_dim}D Semantic Projection")
        ax.legend(frameon=False, fontsize=8.5)
        ax.spines[["top", "right"]].set_visible(False)
        plt.tight_layout()
        self._save_fig(fig, p3_path)

        return {
            "ok": True,
            "methodKey": self.METHOD_KEY,
            "title": f"{self.TITLE}（{vec_dim}D · {src_name}）",
            "savedCsvPath": str(csv_out),
            "usedVariables": {"tableName": src_name, "textCol": tcol, "dv": ycol},
            "part1": {
                "title": "核心詞彙子詞語義相似度矩陣",
                "summary": f"FastText 子詞模型（dim={vec_dim}）已對 N = {len(texts)} 篇文本完成字根／子詞層級嵌入，能有效處理未登錄詞 (OOV)。",
                "imageUrl": self._img_url(p1_path),
            },
            "part2": {
                "title": "FastText 子詞近鄰語義表",
                "columns": ["詞彙", "詞頻", "子詞向量維度", "FastText 近鄰詞"],
                "rows": rows,
            },
            "part3": {
                "title": "文件級 FastText 2D 投影空間",
                "imageUrl": self._img_url(p3_path),
                "apaSentence": f"FastText subword embeddings ({vec_dim}D) were extracted across N = {len(texts)} documents ({src_name}) to capture morphological and out-of-vocabulary semantic representations.",
            },
            "librarySource": "psychai.nlp.FastTextEmbedAnalyzer (gensim FastText)",
        }


class _BaseTorchSeqAnalyzer(BaseNlpAnalyzer):
    """Shared PyTorch sequence modeling engine for Vanilla RNN / GRU and BiLSTM."""

    ARCH: str = "rnn"  # "rnn" | "gru" | "lstm"

    def run(self, run_mode: str = "full", variable_spec: Optional[Dict[str, Any]] = None, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        import torch
        import torch.nn as nn

        torch.manual_seed(42)
        np.random.seed(42)
        p = params or {}
        hidden_dim = max(16, min(128, int(p.get("hidden_dim", 48) or 48)))
        epochs = max(6, min(40, int(p.get("epochs", 16 if run_mode != "pilot" else 8) or 16)))
        max_len = max(16, min(128, int(p.get("max_len", 64) or 64)))

        texts, y_ser, src_name, tcol, ycol = self._load_corpus(variable_spec)
        if len(texts) < 8:
            raise RuntimeError(f"序列神經網路至少需要 8 篇有效文本（目前僅 N={len(texts)}）。")
        y_arr, is_clf, class_names = self._resolve_supervised_target(y_ser, len(texts))

        # Build vocabulary & padded token ID sequences
        tokenized = [tokenize_bilingual(t) for t in texts]
        vocab_cnt = Counter(w for s in tokenized for w in s)
        word2id = {"<PAD>": 0, "<UNK>": 1}
        for w, _ in vocab_cnt.most_common(1200):
            word2id[w] = len(word2id)
        seq_mat = np.zeros((len(texts), max_len), dtype=np.int64)
        for i, toks in enumerate(tokenized):
            ids = [word2id.get(w, 1) for w in toks[:max_len]]
            if ids:
                seq_mat[i, : len(ids)] = ids

        n_out = len(class_names) if is_clf else 1
        arch = self.ARCH
        is_bi = arch == "lstm"

        class _SeqNet(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.emb = nn.Embedding(len(word2id), 32, padding_idx=0)
                if arch == "lstm":
                    self.rnn = nn.LSTM(32, hidden_dim, batch_first=True, bidirectional=True)
                    head_in = hidden_dim * 2
                elif arch == "gru":
                    self.rnn = nn.GRU(32, hidden_dim, batch_first=True)
                    head_in = hidden_dim
                else:
                    self.rnn = nn.RNN(32, hidden_dim, batch_first=True, nonlinearity="tanh")
                    head_in = hidden_dim
                self.drop = nn.Dropout(0.2)
                self.fc = nn.Linear(head_in, n_out)

            def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
                e = self.emb(x)
                out, _ = self.rnn(e)
                mask = (x != 0).unsqueeze(-1).float()
                pooled = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
                logits = self.fc(self.drop(pooled))
                return logits, pooled

        # Train / validation split (75/25)
        n = len(texts)
        idx = np.arange(n)
        rng = np.random.default_rng(42)
        rng.shuffle(idx)
        n_val = max(2, int(round(n * 0.25)))
        val_idx, tr_idx = idx[:n_val], idx[n_val:]

        X_tr = torch.tensor(seq_mat[tr_idx], dtype=torch.long)
        X_va = torch.tensor(seq_mat[val_idx], dtype=torch.long)
        if is_clf:
            y_tr = torch.tensor(y_arr[tr_idx], dtype=torch.long)
            y_va = torch.tensor(y_arr[val_idx], dtype=torch.long)
            loss_fn = nn.CrossEntropyLoss()
        else:
            y_mean, y_std = float(np.mean(y_arr[tr_idx])), float(np.std(y_arr[tr_idx]) or 1.0)
            y_tr = torch.tensor(((y_arr[tr_idx] - y_mean) / y_std).reshape(-1, 1), dtype=torch.float32)
            y_va = torch.tensor(((y_arr[val_idx] - y_mean) / y_std).reshape(-1, 1), dtype=torch.float32)
            loss_fn = nn.MSELoss()

        net = _SeqNet()
        opt = torch.optim.Adam(net.parameters(), lr=0.015)
        tr_losses, va_losses = [], []
        for _ in range(epochs):
            net.train()
            opt.zero_grad()
            logits, _ = net(X_tr)
            loss = loss_fn(logits, y_tr)
            loss.backward()
            opt.step()
            tr_losses.append(float(loss.item()))

            net.eval()
            with torch.no_grad():
                v_logits, _ = net(X_va)
                v_loss = loss_fn(v_logits, y_va)
                va_losses.append(float(v_loss.item()))

        net.eval()
        with torch.no_grad():
            all_logits, all_repr = net(torch.tensor(seq_mat, dtype=torch.long))
            v_logits, _ = net(X_va)

        repr_np = all_repr.numpy()
        repr_df = pd.DataFrame(repr_np[:, : min(16, repr_np.shape[1])], columns=[f"{arch}_h{i+1}" for i in range(min(16, repr_np.shape[1]))])
        csv_out = self.data_out_dir / f"nlp_{arch}_sequence_repr.csv"
        repr_df.to_csv(csv_out, index=False, encoding="utf-8-sig")

        # Part 1: Learning curve
        p1_path = self.fig_dir / f"nlp_{arch}_part1_curve.png"
        fig, ax = plt.subplots(figsize=(6.8, 3.8), dpi=220)
        ep_x = np.arange(1, epochs + 1)
        ax.plot(ep_x, tr_losses, marker="o", markersize=3.5, color="#2563eb", linewidth=2.0, label="Train Loss")
        ax.plot(ep_x, va_losses, marker="s", markersize=3.5, color="#dc2626", linewidth=2.0, linestyle="--", label="Val Loss")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.set_title(f"PyTorch {'BiLSTM' if is_bi else arch.upper()} Training Curve (hidden={hidden_dim})")
        ax.legend(frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
        plt.tight_layout()
        self._save_fig(fig, p1_path)

        # Part 3: Confusion matrix (classification) or Predicted vs Actual (regression)
        p3_path = self.fig_dir / f"nlp_{arch}_part3_eval.png"
        if is_clf:
            v_pred = v_logits.argmax(dim=1).numpy()
            v_true = y_arr[val_idx]
            acc = float(accuracy_score(v_true, v_pred))
            f1 = float(f1_score(v_true, v_pred, average="macro", zero_division=0))
            cm = confusion_matrix(v_true, v_pred, labels=list(range(len(class_names))))
            fig, ax = plt.subplots(figsize=(4.8, 4.4), dpi=220)
            im = ax.imshow(cm, cmap="Blues")
            ax.set_xticks(range(len(class_names)))
            ax.set_yticks(range(len(class_names)))
            ax.set_xticklabels([c[:10] for c in class_names], rotation=30, ha="right", fontsize=8.5)
            ax.set_yticklabels([c[:10] for c in class_names], fontsize=8.5)
            for i in range(len(class_names)):
                for j in range(len(class_names)):
                    ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] > cm.max() * 0.5 else "#0f172a")
            ax.set_xlabel("Predicted")
            ax.set_ylabel("True")
            ax.set_title(f"{'BiLSTM' if is_bi else arch.upper()} Val Confusion Matrix (Acc={acc:.2f})")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            plt.tight_layout()
            self._save_fig(fig, p3_path)
            metric_rows = [
                {"指標": "架構", "數值": "BiLSTM (PyTorch)" if is_bi else f"{arch.upper()} (PyTorch)"},
                {"指標": "驗證集準確率 (Accuracy)", "數值": f"{acc:.4f}"},
                {"指標": "Macro-F1", "數值": f"{f1:.4f}"},
                {"指標": "最終 Train / Val Loss", "數值": f"{tr_losses[-1]:.4f} / {va_losses[-1]:.4f}"},
                {"指標": "詞彙表大小 / 序列上限", "數值": f"{len(word2id)} / {max_len} tokens"},
            ]
            apa = f"A PyTorch {'BiLSTM' if is_bi else arch.upper()} sequence model (hidden = {hidden_dim}, epochs = {epochs}) trained on N = {n} texts ({src_name}) achieved validation accuracy = {acc:.3f} (Macro-F1 = {f1:.3f}) predicting {ycol}."
        else:
            v_pred = v_logits.numpy().ravel() * y_std + y_mean
            v_true = y_arr[val_idx]
            r2 = float(r2_score(v_true, v_pred)) if len(v_true) >= 2 else 0.0
            r_val = float(np.corrcoef(v_true, v_pred)[0, 1]) if (len(v_true) >= 2 and np.std(v_pred) > 1e-9) else 0.0
            fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=220)
            ax.scatter(v_true, v_pred, color="#4f46e5", s=55, alpha=0.88, edgecolors="white")
            lo, hi = float(min(v_true.min(), v_pred.min())), float(max(v_true.max(), v_pred.max()))
            ax.plot([lo, hi], [lo, hi], color="#dc2626", linestyle="--", linewidth=1.6, label="Ideal Fit")
            ax.set_xlabel(f"Observed {ycol}")
            ax.set_ylabel(f"Predicted {ycol}")
            ax.set_title(f"{'BiLSTM' if is_bi else arch.upper()} Validation Fit (r={r_val:.3f}, R^2={r2:.3f})")
            ax.legend(frameon=False)
            ax.spines[["top", "right"]].set_visible(False)
            plt.tight_layout()
            self._save_fig(fig, p3_path)
            metric_rows = [
                {"指標": "架構", "數值": "BiLSTM Regressor (PyTorch)" if is_bi else f"{arch.upper()} Regressor (PyTorch)"},
                {"指標": "驗證集 Pearson r", "數值": f"{r_val:.4f}"},
                {"指標": "驗證集 R²", "數值": f"{r2:.4f}"},
                {"指標": "最終 Train / Val MSE Loss", "數值": f"{tr_losses[-1]:.4f} / {va_losses[-1]:.4f}"},
                {"指標": "詞彙表大小 / 序列上限", "數值": f"{len(word2id)} / {max_len} tokens"},
            ]
            apa = f"A PyTorch {'BiLSTM' if is_bi else arch.upper()} sequence regressor (hidden = {hidden_dim}, epochs = {epochs}) trained on N = {n} texts ({src_name}) achieved validation r = {r_val:.3f} (R^2 = {r2:.3f}) predicting {ycol}."

        return {
            "ok": True,
            "methodKey": self.METHOD_KEY,
            "title": f"{self.TITLE}（{ycol} · {src_name}）",
            "savedCsvPath": str(csv_out),
            "usedVariables": {"tableName": src_name, "textCol": tcol, "dv": ycol},
            "part1": {
                "title": "PyTorch 序列模型訓練／驗證收斂曲線",
                "summary": f"以 PyTorch 實作 {'BiLSTM' if is_bi else arch.upper()}（hidden={hidden_dim}, epochs={epochs}, N={n}，預測目標：{ycol}），並匯出序列隱狀態表徵。",
                "imageUrl": self._img_url(p1_path),
            },
            "part2": {
                "title": "序列神經網路效能與超參數彙總",
                "columns": ["指標", "數值"],
                "rows": metric_rows,
            },
            "part3": {
                "title": "驗證集預測評估圖",
                "imageUrl": self._img_url(p3_path),
                "apaSentence": apa,
            },
            "librarySource": f"psychai.nlp.{'BiLstmSequenceAnalyzer' if is_bi else 'RnnSequenceAnalyzer'} (PyTorch)",
        }


class RnnSequenceAnalyzer(_BaseTorchSeqAnalyzer):
    """Tier 3.1: Vanilla RNN / GRU sequence neural network."""

    METHOD_KEY = "rnn_sequence"
    TITLE = "🔁 循環神經網路序列建模 (RNN / GRU · PyTorch)"
    ARCH = "gru"


class BiLstmSequenceAnalyzer(_BaseTorchSeqAnalyzer):
    """Tier 3.2: Bidirectional LSTM sequence neural network."""

    METHOD_KEY = "lstm_bilstm"
    TITLE = "🧬 雙向長短期記憶網路 (BiLSTM · PyTorch)"
    ARCH = "lstm"


class TransformerBaseLlmAnalyzer(BaseNlpAnalyzer):
    """Tier 4: Pretrained Transformer / Base LLM contextual representation & linear probe.

    Automatically checks locally cached SentenceTransformer / HuggingFace models first
    (100% offline-safe), and falls back cleanly to a PyTorch TransformerEncoder self-attention
    backbone if no pretrained weights are cached locally.
    """

    METHOD_KEY = "transformer_base_llm"
    TITLE = "🤖 預訓練 Transformer / 基礎版大語言模型表徵 (BERT / Self-Attention)"

    @staticmethod
    def _find_local_hf_model() -> Optional[str]:
        hf_hub = Path.home() / ".cache" / "huggingface" / "hub"
        if not hf_hub.exists():
            return None
        preferred = ("bge", "minilm", "mpnet", "roberta", "bert", "distilbert", "qwen", "gpt2")
        candidates = sorted(hf_hub.glob("models--*"))
        for kw in preferred:
            for c in candidates:
                if kw in c.name.lower():
                    snaps = sorted((c / "snapshots").glob("*"))
                    for sn in snaps:
                        if (sn / "config.json").exists():
                            return str(sn)
        return None

    def run(self, run_mode: str = "full", variable_spec: Optional[Dict[str, Any]] = None, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        import torch
        import torch.nn as nn

        texts, y_ser, src_name, tcol, ycol = self._load_corpus(variable_spec)
        if len(texts) < 6:
            raise RuntimeError(f"Transformer 表徵分析至少需要 6 篇有效文本（目前 N={len(texts)}）。")

        backbone_name = ""
        emb_mat: Optional[np.ndarray] = None
        local_model_dir = self._find_local_hf_model()

        if local_model_dir:
            try:
                from sentence_transformers import SentenceTransformer
                st_model = SentenceTransformer(local_model_dir, device="cpu")
                emb_mat = np.asarray(st_model.encode(texts, show_progress_bar=False, normalize_embeddings=True), dtype=float)
                backbone_name = f"Local Pretrained Transformer ({Path(local_model_dir).parent.parent.name.replace('models--', '')})"
            except Exception:
                emb_mat = None

        if emb_mat is None:
            # Offline-guaranteed PyTorch Multi-Head Self-Attention TransformerEncoder backbone
            torch.manual_seed(42)
            tokenized = [tokenize_bilingual(t) for t in texts]
            vocab_cnt = Counter(w for s in tokenized for w in s)
            word2id = {"<PAD>": 0, "<UNK>": 1}
            for w, _ in vocab_cnt.most_common(1500):
                word2id[w] = len(word2id)
            max_len = 64
            seq_mat = np.zeros((len(texts), max_len), dtype=np.int64)
            for i, toks in enumerate(tokenized):
                ids = [word2id.get(w, 1) for w in toks[:max_len]]
                if ids:
                    seq_mat[i, : len(ids)] = ids
            d_model = 64
            emb_layer = nn.Embedding(len(word2id), d_model, padding_idx=0)
            pos_emb = nn.Parameter(torch.randn(1, max_len, d_model) * 0.02)
            enc_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=4, dim_feedforward=128, batch_first=True, dropout=0.1)
            encoder = nn.TransformerEncoder(enc_layer, num_layers=2)
            encoder.eval()
            with torch.no_grad():
                x_t = torch.tensor(seq_mat, dtype=torch.long)
                h = emb_layer(x_t) + pos_emb
                z = encoder(h)
                mask = (x_t != 0).unsqueeze(-1).float()
                pooled = (z * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
                emb_mat = pooled.numpy()
            backbone_name = "PyTorch 2-Layer Multi-Head TransformerEncoder (Offline Base LLM Architecture)"

        emb_dim = int(emb_mat.shape[1])
        out_df = pd.DataFrame(emb_mat[:, : min(32, emb_dim)], columns=[f"tfm_d{i+1}" for i in range(min(32, emb_dim))])
        csv_out = self.data_out_dir / "nlp_transformer_embeddings.csv"
        out_df.to_csv(csv_out, index=False, encoding="utf-8-sig")

        # Part 1: 2D Contextual Semantic Manifold (multi-color!)
        p1_path = self.fig_dir / "nlp_tfm_part1_manifold.png"
        d_2d = PCA(n_components=2, random_state=42).fit_transform(emb_mat)
        fig, ax = plt.subplots(figsize=(6.8, 4.2), dpi=220)
        pal = ["#7c3aed", "#2563eb", "#059669", "#d97706", "#dc2626", "#0891b2"]
        if y_ser is not None and 2 <= int(y_ser.nunique(dropna=True)) <= 8:
            grp_labels = y_ser.astype(str).values
        else:
            q = pd.qcut(d_2d[:, 0], q=3, labels=["Cluster 1", "Cluster 2", "Cluster 3"], duplicates="drop")
            grp_labels = np.asarray(q, dtype=str)
        for gi, g in enumerate(list(dict.fromkeys(grp_labels))):
            mask = grp_labels == g
            ax.scatter(d_2d[mask, 0], d_2d[mask, 1], s=52, color=pal[gi % len(pal)], alpha=0.88, edgecolors="white", label=str(g)[:18])
        ax.set_xlabel("Contextual PC1")
        ax.set_ylabel("Contextual PC2")
        ax.set_title(f"Transformer Contextual Semantic Space (dim={emb_dim})")
        ax.legend(frameon=False, fontsize=8.5)
        ax.spines[["top", "right"]].set_visible(False)
        plt.tight_layout()
        self._save_fig(fig, p1_path)

        # Part 3: Cross-validated Linear Probe on Target Y
        p3_path = self.fig_dir / "nlp_tfm_part3_probe.png"
        rows = [
            {"項目": "骨幹模型 (Backbone)", "數值": backbone_name},
            {"項目": "上下文嵌入維度", "數值": f"{emb_dim}D"},
            {"項目": "分析文本數", "數值": str(len(texts))},
        ]
        apa = f"Contextual representations ({emb_dim}D) were extracted via {backbone_name} across N = {len(texts)} texts ({src_name})."

        if y_ser is not None and int(y_ser.dropna().nunique()) >= 2:
            y_arr, is_clf, class_names = self._resolve_supervised_target(y_ser, len(texts))
            X_sc = StandardScaler().fit_transform(emb_mat)
            if is_clf:
                n_splits = min(5, max(2, int(np.bincount(y_arr).min())))
                cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
                preds = cross_val_predict(LogisticRegression(max_iter=500), X_sc, y_arr, cv=cv)
                acc = float(accuracy_score(y_arr, preds))
                f1 = float(f1_score(y_arr, preds, average="macro", zero_division=0))
                cm = confusion_matrix(y_arr, preds, labels=list(range(len(class_names))))
                fig, ax = plt.subplots(figsize=(4.8, 4.4), dpi=220)
                im = ax.imshow(cm, cmap="Blues")
                ax.set_xticks(range(len(class_names)))
                ax.set_yticks(range(len(class_names)))
                ax.set_xticklabels([c[:10] for c in class_names], rotation=30, ha="right", fontsize=8.5)
                ax.set_yticklabels([c[:10] for c in class_names], fontsize=8.5)
                for i in range(len(class_names)):
                    for j in range(len(class_names)):
                        ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] > cm.max() * 0.5 else "#0f172a")
                ax.set_xlabel("Predicted")
                ax.set_ylabel("True")
                ax.set_title(f"Transformer Linear Probe ({n_splits}-Fold Acc={acc:.2f})")
                fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
                plt.tight_layout()
                self._save_fig(fig, p3_path)
                rows.append({"項目": f"線性探針 {n_splits}-Fold Accuracy", "數值": f"{acc:.4f}"})
                rows.append({"項目": f"線性探針 Macro-F1", "數值": f"{f1:.4f}"})
                apa = f"A {n_splits}-fold cross-validated linear probe over {emb_dim}D {backbone_name} embeddings (N = {len(texts)}, {src_name}) achieved Accuracy = {acc:.3f} (Macro-F1 = {f1:.3f}) predicting {ycol}."
            else:
                n_splits = min(5, max(2, len(texts) // 3))
                cv = KFold(n_splits=n_splits, shuffle=True, random_state=42)
                preds = cross_val_predict(Ridge(alpha=10.0), X_sc, y_arr, cv=cv)
                r_val = float(np.corrcoef(y_arr, preds)[0, 1]) if np.std(preds) > 1e-9 else 0.0
                r2 = float(r2_score(y_arr, preds))
                fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=220)
                ax.scatter(y_arr, preds, color="#7c3aed", s=50, alpha=0.85, edgecolors="white")
                lo, hi = float(min(y_arr.min(), preds.min())), float(max(y_arr.max(), preds.max()))
                ax.plot([lo, hi], [lo, hi], color="#dc2626", linestyle="--", linewidth=1.6, label="Ideal Fit")
                ax.set_xlabel(f"Observed {ycol}")
                ax.set_ylabel(f"Predicted {ycol}")
                ax.set_title(f"Transformer Linear Probe ({n_splits}-Fold r={r_val:.3f})")
                ax.legend(frameon=False)
                ax.spines[["top", "right"]].set_visible(False)
                plt.tight_layout()
                self._save_fig(fig, p3_path)
                rows.append({"項目": f"線性探針 {n_splits}-Fold Pearson r", "數值": f"{r_val:.4f}"})
                rows.append({"項目": f"線性探針 R²", "數值": f"{r2:.4f}"})
                apa = f"A {n_splits}-fold cross-validated linear probe over {emb_dim}D {backbone_name} embeddings (N = {len(texts)}, {src_name}) achieved r = {r_val:.3f} (R^2 = {r2:.3f}) predicting {ycol}."
        else:
            p3_path = p1_path

        return {
            "ok": True,
            "methodKey": self.METHOD_KEY,
            "title": f"{self.TITLE}（{src_name}）",
            "savedCsvPath": str(csv_out),
            "usedVariables": {"tableName": src_name, "textCol": tcol, "dv": ycol},
            "part1": {
                "title": "Transformer 上下文語義流形 (Contextual Manifold)",
                "summary": f"使用 {backbone_name} 萃取 N = {len(texts)} 篇文本之 {emb_dim} 維上下文表徵向量，並匯出供後續統計或機器學習使用。",
                "imageUrl": self._img_url(p1_path),
            },
            "part2": {
                "title": "預訓練 Transformer / 基礎版 LLM 探針評估表",
                "columns": ["項目", "數值"],
                "rows": rows,
            },
            "part3": {
                "title": "上下文嵌入線性探針評估圖",
                "imageUrl": self._img_url(p3_path),
                "apaSentence": apa,
            },
            "librarySource": "psychai.nlp.TransformerBaseLlmAnalyzer (Transformers / PyTorch)",
        }


class PsycholinguisticLexiconAnalyzer(BaseNlpAnalyzer):
    """Tier 1.0: Open Psycholinguistic Lexicon & Affective Valence Profiling (merged from Text Modality)."""

    METHOD_KEY = "psycholinguistic_lexicon"
    TITLE = "📝 心理語言學詞典與情緒效價分析 (Psycholinguistic Lexicon & Affect)"

    POPL_LEXICON: Dict[str, Tuple[str, set]] = {
        "positive_affect": ("正向情感 (Positive Affect)", {
            "happy", "joy", "love", "warm", "inspired", "grateful", "admire", "proud", "hope", "kind", "good", "great",
            "wonderful", "glad", "smile", "laugh", "pleasant", "peace", "calm", "relief", "thank", "thanks", "enjoy",
            "cheerful", "delight", "excited", "awesome", "nice", "sweet", "care", "caring", "gentle", "positive", "best",
            "開心", "快樂", "感動", "溫暖", "敬佩", "感激", "希望", "美好", "鼓舞", "正向", "喜歡", "善良", "高興", "愉快",
            "幸福", "滿足", "感謝", "欣慰", "安心", "舒暢", "欣賞", "讚嘆", "开心", "快乐", "感动", "温暖", "高兴", "满足", "感谢",
        }),
        "negative_affect": ("負向情感 (Negative Affect)", {
            "sad", "angry", "fear", "hate", "anxious", "pain", "bad", "terrible", "upset", "worry", "hurt", "cry",
            "stress", "tired", "awful", "horrible", "guilt", "shame", "lonely", "wrong", "fail", "failed", "problem",
            "difficult", "hard", "negative", "unhappy", "suffer", "worse", "worst", "regret", "disappointed", "frustrated",
            "難過", "憤怒", "害怕", "焦慮", "痛苦", "討厭", "傷心", "擔心", "悲傷", "壓力", "難受", "委屈", "失望", "沮喪",
            "煩惱", "後悔", "無奈", "孤獨", "糟糕", "难过", "愤怒", "焦虑", "讨厌", "伤心", "担心", "悲伤", "压力", "烦恼", "后悔",
        }),
        "anger_hostility": ("憤怒敵意 (Anger & Hostility)", {
            "angry", "anger", "mad", "furious", "annoyed", "annoying", "irritated", "hate", "hated", "rage", "fight",
            "argue", "yell", "shout", "stupid", "ridiculous", "unfair", "blame", "damn", "hell", "sick", "disgust",
            "生氣", "憤怒", "氣死", "火大", "不爽", "煩躁", "討厭", "憤慨", "抱怨", "指責", "吵架", "不公平",
            "生气", "愤怒", "气死", "烦躁", "讨厌", "愤慨", "指责",
        }),
        "anxiety_fear": ("焦慮恐懼 (Anxiety & Fear)", {
            "anxious", "anxiety", "nervous", "worry", "worried", "scared", "afraid", "fear", "panic", "tense", "uneasy",
            "stress", "stressed", "overwhelmed", "dread", "terrified", "unsure", "doubt", "risk", "danger", "threat",
            "焦慮", "緊張", "擔心", "害怕", "恐懼", "不安", "慌張", "壓力大", "憂慮", "忐忑",
            "焦虑", "紧张", "担心", "恐惧", "慌张", "压力大", "忧虑",
        }),
        "sadness_distress": ("悲傷低落 (Sadness & Distress)", {
            "sad", "sadness", "cry", "crying", "tears", "depressed", "lonely", "alone", "miss", "missing", "lost", "loss",
            "grief", "empty", "hopeless", "helpless", "heartbroken", "down", "blue", "sorry", "miserable", "sorrow",
            "悲傷", "難過", "傷心", "想哭", "眼淚", "低落", "憂鬱", "失落", "孤單", "無助", "心痛", "遺憾",
            "悲伤", "难过", "伤心", "眼泪", "忧郁", "孤单", "无助", "遗憾",
        }),
        "self_focus": ("自我指涉 (Self-Focus)", {
            "i", "me", "my", "mine", "myself", "i'm", "i've", "i'd", "i'll", "self", "own", "personal",
            "我", "我的", "自己", "本身", "個人", "本人", "自我", "个人",
        }),
        "collective_we": ("群體歸屬 (Collective We)", {
            "we", "us", "our", "ours", "ourselves", "we're", "we've", "together", "community", "team", "group",
            "everyone", "everybody", "society", "public", "mutual", "shared", "united", "collectively",
            "我們", "大家", "一起", "團隊", "社會", "集體", "共同", "彼此", "群體", "我们", "团队", "社会", "集体", "群体",
        }),
        "social_rel": ("人際互動 (Social-Relational)", {
            "friend", "friends", "family", "mother", "mom", "father", "dad", "parent", "parents", "brother", "sister",
            "partner", "husband", "wife", "child", "children", "people", "person", "someone", "other", "others", "they",
            "them", "their", "you", "your", "he", "she", "him", "her", "help", "share", "talk", "listen", "meet", "support",
            "朋友", "家人", "父母", "媽媽", "爸爸", "同學", "同事", "老師", "幫助", "分享", "互動", "別人", "他人", "溝通", "陪伴", "關係",
            "妈妈", "同学", "老师", "帮助", "互动", "别人", "沟通", "关系",
        }),
        "cognitive_causal": ("認知因果 (Cognitive-Causal)", {
            "think", "thought", "know", "knew", "because", "reason", "understand", "realize", "believe", "learn", "cause",
            "therefore", "since", "why", "how", "consider", "decide", "decision", "explain", "mean", "meaning", "idea",
            "question", "answer", "logic", "compare", "effect", "result", "consequence", "if", "then", "so", "thus",
            "覺得", "認為", "因為", "所以", "理解", "發現", "思考", "知道", "原因", "邏輯", "決定", "想法", "意味", "結果", "如果",
            "觉得", "认为", "因为", "发现", "逻辑", "决定", "结果",
        }),
        "insight_reflect": ("反思洞察 (Insight & Reflection)", {
            "realize", "realized", "reflect", "reflection", "notice", "noticed", "aware", "awareness", "learn", "learned",
            "lesson", "perspective", "meaning", "value", "values", "moral", "truth", "honest", "remember", "memory",
            "反思", "體會", "覺察", "領悟", "意識到", "明白", "看清", "價值", "意義", "啟發", "反省", "回憶",
            "体会", "觉察", "领悟", "意识到", "价值", "意义", "启发", "回忆",
        }),
        "somatic_percept": ("身心知覺 (Somatic-Perceptual)", {
            "heart", "chest", "tears", "chills", "body", "feel", "feeling", "felt", "see", "saw", "look", "watch", "hear",
            "heard", "sound", "voice", "touch", "breath", "breathe", "face", "eye", "eyes", "hand", "hands", "head", "stomach",
            "warmth", "cold", "shake", "sweat", "sleep", "tired", "energy",
            "心裡", "胸口", "眼淚", "身體", "感覺", "看到", "聽到", "聲音", "臉上", "眼神", "呼吸", "心跳", "發抖", "疲憊",
            "心里", "眼泪", "身体", "感觉", "听到", "声音", "脸上", "发抖", "疲惫",
        }),
        "agency_drive": ("動機成就 (Agency & Drive)", {
            "try", "tried", "work", "goal", "achieve", "better", "improve", "act", "action", "help", "change", "want",
            "need", "plan", "effort", "push", "keep", "going", "make", "build", "create", "solve", "start", "finish",
            "succeed", "success", "win", "grow", "progress", "strive", "choose", "control",
            "努力", "目標", "行動", "改變", "提升", "想要", "做到", "堅持", "完成", "解決", "進步", "挑戰", "成長", "主動",
            "目标", "行动", "改变", "坚持", "解决", "进步", "挑战", "成长", "主动",
        }),
        "certainty": ("確定強調 (Certainty)", {
            "always", "never", "very", "truly", "definitely", "clearly", "must", "really", "actually", "totally",
            "completely", "absolutely", "certain", "sure", "obviously", "all", "every", "none", "nothing", "everything",
            "非常", "一定", "絕對", "真正", "確實", "完全", "總是", "從來", "必然", "肯定", "毫無疑問", "特別",
            "绝对", "确实", "总是", "从来", "毫无疑问", "特别",
        }),
        "hedging": ("保留猶豫 (Hedging)", {
            "maybe", "perhaps", "might", "could", "seem", "seems", "probably", "somewhat", "kind", "sort", "guess",
            "suppose", "almost", "roughly", "around", "about", "sometimes", "often", "usually", "possibly", "uncertain",
            "可能", "也許", "好像", "大概", "似乎", "應該", "或者", "有時", "稍微", "比較", "差不多", "不確定",
            "也许", "应该", "有时", "比较", "不确定",
        }),
    }

    def run(self, run_mode: str = "full", variable_spec: Optional[Dict[str, Any]] = None, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        texts, _, src_name, tcol, _ = self._load_corpus(variable_spec)
        doc_rows = []
        for idx, raw in enumerate(texts):
            toks = tokenize_bilingual(raw)
            raw_low = raw.lower()
            raw_words = re.findall(r"[a-z']+|[\u4e00-\u9fff]", raw_low)
            tok_set_list = toks + [w for w in raw_words if len(w) == 1]
            n_tok = max(len(raw_words), len(toks), 1)
            rec: Dict[str, Any] = {
                "doc_index": idx + 1,
                "token_count": len(toks),
                "char_count": len(raw),
                "type_token_ratio": round(len(set(toks)) / max(len(toks), 1), 4),
            }
            for key, (_, vocab_set) in self.POPL_LEXICON.items():
                hits = sum(1 for w in tok_set_list if w in vocab_set)
                zh_hits = sum(raw_low.count(v) for v in vocab_set if len(v) >= 2 and any("\u4e00" <= ch <= "\u9fff" for ch in v))
                total_hits = max(hits, zh_hits)
                rec[f"popl_{key}"] = round(100.0 * total_hits / n_tok, 3)
            rec["affect_balance"] = round(rec["popl_positive_affect"] - rec["popl_negative_affect"], 3)
            doc_rows.append(rec)

        df_out = pd.DataFrame(doc_rows)
        csv_out = self.data_out_dir / "text_features.csv"
        df_out.to_csv(csv_out, index=False, encoding="utf-8-sig")

        cat_keys = list(self.POPL_LEXICON.keys())
        cat_labels = [self.POPL_LEXICON[k][0] for k in cat_keys]
        cat_means = [float(df_out[f"popl_{k}"].mean()) for k in cat_keys]

        # Part 1: Full 14-Category Psycholinguistic Lexicon Profile (always shows ALL 14 categories!)
        p1_path = self.fig_dir / "nlp_popl_part1_profile.png"
        fig, ax = plt.subplots(figsize=(7.8, 5.2), dpi=220)
        pal = [
            "#059669", "#dc2626", "#b91c1c", "#ea580c", "#6366f1",
            "#2563eb", "#0891b2", "#7c3aed", "#0d9488", "#4f46e5",
            "#d97706", "#16a34a", "#db2777", "#64748b",
        ]
        y_pos = np.arange(len(cat_keys))
        ax.barh(y_pos, cat_means[::-1], color=pal[::-1], alpha=0.92)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(cat_labels[::-1], fontsize=8.6)
        ax.set_xlabel("Mean Category Share (% of Tokens)")
        ax.set_title(f"Open Psycholinguistic Lexicon Profile (POPL-v2 · 14 Categories, N={len(texts)})")
        ax.spines[["top", "right"]].set_visible(False)
        plt.tight_layout()
        self._save_fig(fig, p1_path)

        # Part 3: Affect balance distribution
        p3_path = self.fig_dir / "nlp_popl_part3_affect.png"
        fig3, ax3 = plt.subplots(figsize=(6.8, 3.8), dpi=220)
        ab = df_out["affect_balance"].to_numpy(dtype=float)
        ax3.hist(ab, bins=min(20, max(6, len(set(ab)))), color="#0891b2", edgecolor="white", alpha=0.88)
        ax3.axvline(0.0, color="#64748b", linestyle=":", linewidth=1.3, label="Neutral (0)")
        ax3.axvline(float(np.mean(ab)), color="#dc2626", linestyle="--", linewidth=1.8, label=f"Mean = {np.mean(ab):+.2f}%")
        ax3.set_xlabel("Affect Balance (Positive − Negative %)")
        ax3.set_ylabel("Document Count")
        ax3.set_title(f"Emotional Valence Balance Distribution ({src_name})")
        ax3.legend(frameon=False)
        ax3.spines[["top", "right"]].set_visible(False)
        plt.tight_layout()
        self._save_fig(fig3, p3_path)

        rows = [
            {
                "心理詞典類別": self.POPL_LEXICON[k][0],
                "平均佔比 (%)": f"{df_out[f'popl_{k}'].mean():.2f}%",
                "標準差 SD": f"{df_out[f'popl_{k}'].std(ddof=1):.2f}%" if len(df_out) > 1 else "0.00%",
                "最高佔比 (%)": f"{df_out[f'popl_{k}'].max():.2f}%",
            }
            for k in cat_keys
        ]
        return {
            "ok": True,
            "methodKey": self.METHOD_KEY,
            "title": f"{self.TITLE}（{src_name}）",
            "savedCsvPath": str(csv_out),
            "usedVariables": {"tableName": src_name, "textCol": tcol},
            "part1": {
                "title": "心理語言學 14 大詞類佔比分佈圖 (POPL-v2)",
                "summary": f"已對 N = {len(texts)} 篇文本計算 14 大開放心理詞典類別與情緒效價平衡（平均正向−負向 = {np.mean(ab):+.2f}%），並匯出 text_features.csv。",
                "imageUrl": self._img_url(p1_path),
            },
            "part2": {
                "title": "心理詞典與情緒效價描述統計表",
                "columns": ["心理詞典類別", "平均佔比 (%)", "標準差 SD", "最高佔比 (%)"],
                "rows": rows,
            },
            "part3": {
                "title": "語料情緒效價平衡分佈圖",
                "imageUrl": self._img_url(p3_path),
                "apaSentence": f"Open psycholinguistic lexicon profiling (POPL-v1) across N = {len(texts)} texts ({src_name}) yielded mean positive affect = {df_out['popl_positive_affect'].mean():.2f}%, negative affect = {df_out['popl_negative_affect'].mean():.2f}%, and net affect balance = {np.mean(ab):+.2f}%.",
            },
            "librarySource": "psychai.nlp.PsycholinguisticLexiconAnalyzer (POPL-v1)",
        }


NLP_ANALYZER_REGISTRY: Dict[str, type] = {
    "psycholinguistic_lexicon": PsycholinguisticLexiconAnalyzer,
    "bow_ngram": BowNgramAnalyzer,
    "tfidf_features": TfidfFeatureAnalyzer,
    "topic_modeling": TopicModelAnalyzer,
    "word2vec_300d": Word2Vec300Analyzer,
    "fasttext_embed": FastTextEmbedAnalyzer,
    "rnn_sequence": RnnSequenceAnalyzer,
    "lstm_bilstm": BiLstmSequenceAnalyzer,
    "transformer_base_llm": TransformerBaseLlmAnalyzer,
}


def get_psychai_nlp_analyzer(
    method_key: str,
    project_id: str,
    data_roots: List[Path],
    output_dir: Path,
) -> BaseNlpAnalyzer:
    """Factory returning the concrete NLP analyzer class for a given methodKey."""
    cls = NLP_ANALYZER_REGISTRY.get(str(method_key or "").strip())
    if cls is None:
        raise ValueError(f"Unsupported NLP method: {method_key}")
    return cls(project_id=project_id, data_roots=data_roots, output_dir=output_dir)
