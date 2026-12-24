r"""Backend Primary-Language Confirmation, Matplotlib CJK Font Config & Localized Plot String Table.

Ensures EVERY generated result — LLM replies, reports, pre-submission drafts, AND
ALL matplotlib charts (unimodal, multimodal fusion, Stage 4.2 interactive plots) —
strictly follows the active primary language (`zh-TW` / `zh-CN` / `en`) with
idiomatic regional terminology and zero CJK font tofu boxes.
"""

from __future__ import annotations

import re
import threading
from typing import Any, Dict, Optional

_ACTIVE_LANG_CTX = threading.local()
_OPENCC_TW2SP = None
_OPENCC_INIT = False


def set_active_lang(lang: str) -> str:
    code = normalize_lang(lang)
    _ACTIVE_LANG_CTX.lang = code
    return code


def get_active_lang() -> str:
    return normalize_lang(getattr(_ACTIVE_LANG_CTX, "lang", "zh-TW"))


def _get_tw2sp():
    global _OPENCC_TW2SP, _OPENCC_INIT
    if not _OPENCC_INIT:
        _OPENCC_INIT = True
        try:
            import opencc

            _OPENCC_TW2SP = opencc.OpenCC("tw2sp")
        except Exception:
            _OPENCC_TW2SP = None
    return _OPENCC_TW2SP


_ZH_CN_TERM_FIXES = (
    ("應變項", "因变量"),
    ("自變項", "自变量"),
    ("中介變項", "中介变量"),
    ("調節變項", "调节变量"),
    ("單變量", "单变量"),
    ("多變量", "多变量"),
    ("變項", "变量"),
    ("受試者", "被试"),
    ("本機", "本地"),
    ("資料夾", "文件夹"),
    ("檔案", "文件"),
    ("音訊", "音频"),
    ("視訊", "视频"),
    ("影片", "视频"),
    ("專案", "项目"),
    ("硬碟", "硬盘"),
    ("磁碟", "磁盘"),
    ("詞類佔比", "词类占比"),
    ("佔比", "占比"),
)


def localize_output_text(text: str, lang: str = "zh-TW") -> str:
    """Localize generated chart/report text to the active primary language (zh-TW / zh-CN / en)."""
    if not text or not isinstance(text, str):
        return text
    code = normalize_lang(lang)
    if code == "zh-TW" or not re.search(r"[\u4e00-\u9fff]", text):
        return text
    if code == "zh-CN":
        out = text
        for a, b in _ZH_CN_TERM_FIXES:
            out = out.replace(a, b)
        cc = _get_tw2sp()
        if cc is not None:
            out = cc.convert(out)
        for a, b in _ZH_CN_TERM_FIXES:
            out = out.replace(a, b)
        return out
    # code == "en": if string is bilingual like "正向情感詞 (Positive Affect)", extract clean English
    m = re.match(r"^[\u4e00-\u9fff\s・·、／/：:（）()\-]+\(([^()]+)\)$", text.strip())
    if m and not re.search(r"[\u4e00-\u9fff]", m.group(1)):
        return m.group(1).strip()
    return text


_SKIP_LOC_KEYS = {
    "path",
    "filepath",
    "file_path",
    "csvpath",
    "savedcsvpath",
    "imageurl",
    "ploturl",
    "audiourl",
    "videourl",
    "gifurl",
    "samplefile",
    "samplename",
    "id",
    "key",
    "methodkey",
    "projectid",
    "librarysource",
    "tablepath",
    "dvfile",
    "dvcolumn",
    "targetcol",
    "featurecols",
    "itemcols",
    "rawname",
    "filename",
    "url",
}


def localize_output_obj(obj: Any, lang: str = "zh-TW", _key: str = "") -> Any:
    """Recursively localize display strings in generated result dicts while preserving paths & identifiers."""
    code = normalize_lang(lang)
    if code == "zh-TW":
        return obj
    if isinstance(obj, str):
        if _key.lower() in _SKIP_LOC_KEYS:
            return obj
        if obj.startswith(("/", "http://", "https://", "C:\\", "D:\\", "E:\\", "F:\\")):
            return obj
        return localize_output_text(obj, code)
    if isinstance(obj, list):
        return [localize_output_obj(x, code, _key) for x in obj]
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            kl = str(k).lower()
            new_k = localize_output_text(k, code) if (isinstance(k, str) and re.search(r"[\u4e00-\u9fff]", k)) else k
            out[new_k] = v if kl in _SKIP_LOC_KEYS else localize_output_obj(v, code, kl)
        return out
    return obj


SUPPORTED_LANGS = ("zh-TW", "zh-CN", "en")

# Idiomatic LLM language directives enforcing regional vocabulary differences
LANG_DIRECTIVES: Dict[str, str] = {
    "zh-TW": (
        "【確認當前主語言：繁體中文（台灣學術與慣用語）】\n"
        "1. 無論上方提示詞或範例使用何種語言，所有對話回覆、分析報告、圖表說明與投稿前草稿正文"
        "（緒論、研究設計、方法、預註冊、結果、討論、審稿回覆）均須嚴格使用自然道地的「繁體中文」。\n"
        "2. 詞彙必須符合台灣學術慣例：使用「專案、資料集、檔案、資料夾、受試者、變項、緒論、迴歸、顯著、視訊、音訊、程式碼、預設、檢核」，"
        "避免混用大陸簡體或中國大陸專有慣用語。\n"
        "3. 僅保留必要的專有名詞縮寫（如 AUC、p 值、95% CI）、英文引用與 JSON 鍵名。"
    ),
    "zh-CN": (
        "【确认当前主语言：简体中文（中国大陆学术规范用语）】\n"
        "1. 无论上方提示词或范例使用何种语言，所有对话回复、分析报告、图表说明与投稿前草稿正文"
        "（引言/绪论、研究设计、方法、预注册、结果、讨论、审稿回复）均须严格使用自然地道的「简体中文」。\n"
        "2. 词汇必须符合中国大陆学术规范：使用「项目、数据集、文件、文件夹、被试、变量、引言、回归、显著、视频、音频、代码、默认、核查」，"
        "避免混用繁体字或台湾地区特有惯用词。\n"
        "3. 仅保留必要的专有名词缩写（如 AUC、p 值、95% CI）、英文引用与 JSON 键名。"
    ),
    "en": (
        "[CONFIRMED PRIMARY LANGUAGE: Academic English (APA 7)]\n"
        "1. Regardless of the language used in the prompt instructions or examples above, ALL conversational replies, "
        "analytical reports, figure titles/captions, and pre-submission manuscript drafts (Introduction, Design, "
        "Methods, Preregistration, Results, Discussion, Rebuttal) MUST be written strictly in natural, publication-grade Academic English.\n"
        "2. Use standard international psychology & computational social science terminology (e.g., Participants, Variables, Regression, Significant, Dataset, Visualization).\n"
        "3. Preserve required JSON field names exactly as specified."
    ),
}

# Android-style string resource table for backend-generated Matplotlib plots
PLOT_STRINGS: Dict[str, Dict[str, str]] = {
    "audio.title": {
        "zh-TW": "音訊波形與頻譜圖 — {name} ({sr} Hz)",
        "zh-CN": "音频波形与频谱图 — {name} ({sr} Hz)",
        "en": "Audio Waveform & Spectrogram — {name} ({sr} Hz)",
    },
    "audio.amp": {"zh-TW": "振幅", "zh-CN": "振幅", "en": "Amplitude"},
    "audio.freq": {"zh-TW": "頻率 (Hz)", "zh-CN": "频率 (Hz)", "en": "Freq (Hz)"},
    "audio.time": {"zh-TW": "時間 (秒)", "zh-CN": "时间 (秒)", "en": "Time (s)"},
    "text.title": {
        "zh-TW": "心理語言學特徵分佈 — {name} (共 {n} 篇)",
        "zh-CN": "心理语言学特征分布 — {name} (共 {n} 篇)",
        "en": "Psycholinguistic Profile — {name} (N={n})",
    },
    "text.ylabel": {"zh-TW": "詞彙比例 (%)", "zh-CN": "词汇比例 (%)", "en": "Ratio (%)"},
    "text.pos": {"zh-TW": "正向情緒", "zh-CN": "正向情绪", "en": "Positive Affect"},
    "text.neg": {"zh-TW": "負向情緒", "zh-CN": "负向情绪", "en": "Negative Affect"},
    "text.fp": {"zh-TW": "第一人稱", "zh-CN": "第一人称", "en": "1st-Person"},
    "text.soc": {"zh-TW": "社交詞彙", "zh-CN": "社交词汇", "en": "Social Words"},
    "text.cog": {"zh-TW": "認知詞彙", "zh-CN": "认知词汇", "en": "Cognitive Words"},
    "physio.title": {
        "zh-TW": "生理訊號時間序列 — {name} ({col})",
        "zh-CN": "生理信号时间序列 — {name} ({col})",
        "en": "Physiological Signal Trace — {name} ({col})",
    },
    "physio.xlabel": {"zh-TW": "取樣點序號", "zh-CN": "采样点序号", "en": "Sample Index"},
    "physio.mean": {"zh-TW": "均值={v:.2f}", "zh-CN": "均值={v:.2f}", "en": "Mean={v:.2f}"},
    "univar.title": {
        "zh-TW": "{mod} 特徵與 {dv} 之單變量關聯 (N={n})",
        "zh-CN": "{mod} 特征与 {dv} 的单变量关联 (N={n})",
        "en": "{mod} Features vs. {dv} (N={n})",
    },
    "univar.xlabel_f": {"zh-TW": "單因子變異數分析 F 值", "zh-CN": "单因素方差分析 F 值", "en": "ANOVA F-statistic"},
    "univar.xlabel_r": {"zh-TW": "皮爾森相關係數 r", "zh-CN": "皮尔逊相关系数 r", "en": "Pearson r"},
    "fusion.title": {
        "zh-TW": "單模態基線 vs. {strat} 多模態融合 (N={n}, DV={dv})",
        "zh-CN": "单模态基线 vs. {strat} 多模态融合 (N={n}, DV={dv})",
        "en": "Unimodal Baselines vs. {strat} Fusion (N={n}, DV={dv})",
    },
    "fusion.bar_label": {"zh-TW": "融合 ({strat})", "zh-CN": "融合 ({strat})", "en": "FUSED ({strat})"},
}


def normalize_lang(lang: Optional[str]) -> str:
    raw = (lang or "").strip().replace("_", "-").lower()
    if raw in ("zh-cn", "zh-hans", "zh-sg"):
        return "zh-CN"
    if raw == "en" or raw.startswith("en-"):
        return "en"
    if raw in ("zh-tw", "zh-hant", "zh-hk", ""):
        return "zh-TW"
    return lang if lang in SUPPORTED_LANGS else "zh-TW"


def localize_prompt_for_lang(text: str, lang: str = "zh-TW") -> str:
    """Eliminate conflicting hardcoded Traditional Chinese prompt instructions when primary language is zh-CN or en."""
    if not text:
        return text
    code = normalize_lang(lang)
    if code == "zh-TW":
        return text
    out = text
    if code == "zh-CN":
        repls = [
            ("繁體中文字", "简体中文字"),
            ("繁體中文", "简体中文"),
            ("繁中", "简体中文"),
            ("台灣學術用語", "中国大陆学术规范用语"),
        ]
        for a, b in repls:
            out = out.replace(a, b)
        return out
    # code == "en"
    repls = [
        ("目標至少 3,000 繁體中文字", "target at least 1,500–2,000 English words"),
        ("3,500–5,000 繁體中文字", "1,800–2,500 English words"),
        ("目標 3,500–5,000 字", "target 1,800–2,500 English words"),
        ("建議 2,000–3,500 字", "target 1,200–1,800 English words"),
        ("務必充實達 2,800–4,000 字", "target 1,500–2,200 English words"),
        ("請用繁體中文", "Please respond in Academic English"),
        ("以繁體中文撰寫", "write in publication-grade Academic English"),
        ("請以繁體中文", "Please write in publication-grade Academic English"),
        ("繁體中文初稿", "Academic English draft"),
        ("## 2. 研究方法", "## 2. Method"),
        ("「## 3. 結果（Results）」", "`## 3. Results`"),
        ("「## 4. 討論（Discussion）」", "`## 4. Discussion`"),
        ("繁體中文", "Academic English"),
        ("簡明繁中", "concise English"),
        ("簡短繁中", "concise English"),
        ("一句繁中", "one-sentence English"),
        ("繁中", "English"),
    ]
    for a, b in repls:
        out = out.replace(a, b)
    return out


def plot_tr(key: str, lang: str = "zh-TW", **kwargs) -> str:
    code = normalize_lang(lang)
    entry = PLOT_STRINGS.get(key) or {}
    tmpl = entry.get(code) or entry.get("zh-TW") or key
    return tmpl.format(**kwargs) if kwargs else tmpl


def configure_matplotlib_for_lang(lang: str = "zh-TW") -> None:
    """Configure matplotlib fonts so Traditional Chinese, Simplified Chinese, and English render crisply."""
    import matplotlib.pyplot as plt

    code = normalize_lang(lang)
    plt.rcParams["font.family"] = "sans-serif"
    if code == "zh-CN":
        plt.rcParams["font.sans-serif"] = ["SimHei", "Noto Sans CJK JP", "Droid Sans Fallback", "DejaVu Sans"]
    elif code == "zh-TW":
        plt.rcParams["font.sans-serif"] = ["Noto Sans CJK JP", "SimHei", "Droid Sans Fallback", "DejaVu Sans"]
    else:
        plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Noto Sans CJK JP", "SimHei", "Arial"]
    plt.rcParams["axes.unicode_minus"] = False


def get_matplotlib_font_preamble(lang: str = "zh-TW") -> str:
    """Python snippet prepended to generated Stage 4.2 plotting scripts so CJK labels never render as boxes."""
    code = normalize_lang(lang)
    if code == "zh-CN":
        return (
            "import matplotlib as _mpl\n"
            "_mpl.rcParams['font.sans-serif'] = ['SimHei', 'Noto Sans CJK JP', 'Droid Sans Fallback', 'DejaVu Sans']\n"
            "_mpl.rcParams['axes.unicode_minus'] = False\n"
        )
    if code == "zh-TW":
        return (
            "import matplotlib as _mpl\n"
            "_mpl.rcParams['font.sans-serif'] = ['Noto Sans CJK JP', 'SimHei', 'Droid Sans Fallback', 'DejaVu Sans']\n"
            "_mpl.rcParams['axes.unicode_minus'] = False\n"
        )
    return (
        "import matplotlib as _mpl\n"
        "_mpl.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Helvetica']\n"
        "_mpl.rcParams['axes.unicode_minus'] = False\n"
    )


def get_viz_language_rule(lang: str = "zh-TW") -> str:
    """Explicit chart-language instruction for Stage 4.2 Viz Chat & Viz Execute."""
    code = normalize_lang(lang)
    if code == "zh-TW":
        return (
            "【作圖主語言：繁體中文（台灣學術用語）】圖表內所有座標軸標籤、圖例、類別名稱與標註文字"
            "一律使用自然道地的**繁體中文**（例如「準確率」、「受試者」、「變項」、「顯著」；統計符號如 p、95% CI、AUC 可保留英文），"
            "並確保已設定 `plt.rcParams['font.sans-serif'] = ['Noto Sans CJK JP', 'SimHei', 'DejaVu Sans']` 與 `plt.rcParams['axes.unicode_minus'] = False`。"
        )
    if code == "zh-CN":
        return (
            "【作图主语言：简体中文（中国大陆学术规范）】图表内所有坐标轴标签、图例、类别名称与标注文字"
            "一律使用自然地道的**简体中文**（例如「准确率」、「被试」、「变量」、「显著」；统计符号如 p、95% CI、AUC 可保留英文），"
            "并确保已设置 `plt.rcParams['font.sans-serif'] = ['SimHei', 'Noto Sans CJK JP', 'DejaVu Sans']` 与 `plt.rcParams['axes.unicode_minus'] = False`。"
        )
    return (
        "[CHART PRIMARY LANGUAGE: Academic English] ALL axis labels, tick labels, legends, annotations, and "
        "category names inside the figure MUST be written strictly in clean publication-grade Academic English."
    )


class LocalizationManager:
    """Object-oriented facade managing thread-local active language and bilingual output localization."""

    @staticmethod
    def set_lang(lang: Optional[str]) -> str:
        return set_active_lang(lang)

    @staticmethod
    def get_lang() -> str:
        return get_active_lang()

    @staticmethod
    def normalize(lang: Optional[str]) -> str:
        return normalize_lang(lang)

    @staticmethod
    def localize_text(text: str, lang: Optional[str] = None) -> str:
        return localize_output_text(text, lang=lang)

    @staticmethod
    def localize_obj(obj: Any, lang: Optional[str] = None) -> Any:
        return localize_output_obj(obj, lang=lang)

    @staticmethod
    def localize_prompt(prompt: str, lang: Optional[str] = None) -> str:
        return localize_prompt_for_lang(prompt, lang=lang)
