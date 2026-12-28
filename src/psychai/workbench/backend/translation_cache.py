# Copyright (c) 2026 Ivan Liu.
# Licensed under the GNU Affero General Public License v3.0 (AGPL-3.0).
"""Global cross-module persistent translation cache for PsychAI Workbench.

Ensures that any article (abstract or PDF full-text pages) translated once in:
  - Bilingual PDF Reader (Learning & Reading)
  - PRISMA Stage 3 Abstract Screening
  - PRISMA Stage 3 Full-Text Screening
is persisted under `<PSYCHAI_DATA_DIR>/config/translation_cache/` and automatically
reused across all modules and projects without redundant LLM calls.

Keys are content-addressed in priority order:
  1. PDF SHA-256 digest (`pdf:<sha256[:20]>`)
  2. Normalized DOI (`doi:<lowercase_doi>`)
  3. Normalized title digest (`title:<sha1[:20]>`)
"""

from __future__ import annotations

import datetime
import hashlib
import json
import re
import threading
from pathlib import Path
from typing import Any, Dict, Optional


_CACHE_LOCK = threading.Lock()


class GlobalTranslationCache:
    """Thread-safe, content-addressed JSON store for article abstract and PDF translations."""

    def __init__(self, cache_dir: Path) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.abstracts_dir = self.cache_dir / "abstracts"
        self.pdfs_dir = self.cache_dir / "pdfs"
        self.abstracts_dir.mkdir(parents=True, exist_ok=True)
        self.pdfs_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _norm_doi(doi: str) -> str:
        s = str(doi or "").strip().lower()
        s = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", s)
        return s.strip()

    @staticmethod
    def _norm_title_hash(title: str) -> str:
        norm = re.sub(r"[^a-z0-9\u4e00-\u9fff]+", "", str(title or "").lower())
        if not norm:
            return ""
        return hashlib.sha1(norm.encode("utf-8")).hexdigest()[:20]

    @staticmethod
    def _pdf_sha256(pdf_path: Path) -> str:
        h = hashlib.sha256()
        with open(pdf_path, "rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
        return h.hexdigest()[:20]

    def _abstract_key(self, doi: str, title: str, target_lang: str) -> str:
        lang = (target_lang or "zh-CN").strip()
        nd = self._norm_doi(doi)
        if nd:
            d_hash = hashlib.sha1(nd.encode("utf-8")).hexdigest()[:20]
            return f"doi_{d_hash}_{lang}"
        th = self._norm_title_hash(title)
        if th:
            return f"title_{th}_{lang}"
        return ""

    def get_abstract(
        self,
        doi: str = "",
        title: str = "",
        target_lang: str = "zh-CN",
    ) -> Optional[Dict[str, Any]]:
        """Look up a cached abstract translation by DOI or normalized title."""
        key = self._abstract_key(doi, title, target_lang)
        if not key:
            return None
        fp = self.abstracts_dir / f"{key}.json"
        if not fp.is_file():
            # Fallback: try title key if DOI missed
            th = self._norm_title_hash(title)
            if th:
                alt = self.abstracts_dir / f"title_{th}_{(target_lang or 'zh-CN').strip()}.json"
                if alt.is_file():
                    fp = alt
                else:
                    return None
            else:
                return None
        with _CACHE_LOCK:
            try:
                data = json.loads(fp.read_text(encoding="utf-8"))
                if data.get("zhAbstract") or data.get("zhTitle"):
                    return data
            except Exception:
                return None
        return None

    def put_abstract(
        self,
        doi: str,
        title: str,
        target_lang: str,
        zh_title: str,
        zh_abstract: str,
        model_used: str = "",
    ) -> None:
        """Persist an abstract translation under both DOI and normalized-title keys."""
        if not (zh_title or zh_abstract):
            return
        payload = {
            "doi": self._norm_doi(doi),
            "title": str(title or "").strip(),
            "targetLang": (target_lang or "zh-CN").strip(),
            "zhTitle": zh_title,
            "zhAbstract": zh_abstract,
            "modelUsed": model_used,
            "updatedAt": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
        keys = set()
        k_primary = self._abstract_key(doi, title, target_lang)
        if k_primary:
            keys.add(k_primary)
        th = self._norm_title_hash(title)
        if th:
            keys.add(f"title_{th}_{(target_lang or 'zh-CN').strip()}")
        with _CACHE_LOCK:
            for k in keys:
                fp = self.abstracts_dir / f"{k}.json"
                try:
                    fp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
                except Exception:
                    pass

    def _pdf_cache_file(self, pdf_path: Path, target_lang: str = "zh-TW") -> Optional[Path]:
        if not pdf_path.is_file():
            return None
        try:
            digest = self._pdf_sha256(pdf_path)
        except Exception:
            return None
        lang = (target_lang or "zh-TW").strip()
        return self.pdfs_dir / f"pdf_{digest}_{lang}.json"

    def get_pdf_entry(self, pdf_path: Path, target_lang: str = "zh-TW") -> Optional[Dict[str, Any]]:
        """Retrieve all cached page translations for a PDF identified by its SHA-256 content hash."""
        fp = self._pdf_cache_file(pdf_path, target_lang)
        if not fp or not fp.is_file():
            # Also try alternate CJK variant if primary lang not yet cached
            alt_lang = "zh-CN" if target_lang == "zh-TW" else "zh-TW"
            fp_alt = self._pdf_cache_file(pdf_path, alt_lang)
            if not fp_alt or not fp_alt.is_file():
                return None
            fp = fp_alt
        with _CACHE_LOCK:
            try:
                return json.loads(fp.read_text(encoding="utf-8"))
            except Exception:
                return None

    def get_pdf_pages(
        self,
        pdf_path: Path,
        page_start: int,
        page_end: int,
        target_lang: str = "zh-TW",
    ) -> Optional[Dict[str, Any]]:
        """Return cached translation if the exact page range (or all covered single pages) exists."""
        entry = self.get_pdf_entry(pdf_path, target_lang)
        if not entry:
            return None
        pages_map = entry.get("pages") if isinstance(entry.get("pages"), dict) else {}
        range_key = f"{page_start}-{page_end}" if page_start != page_end else str(page_start)
        if range_key in pages_map and pages_map[range_key].get("text"):
            return pages_map[range_key]
        # Check if every single page in [page_start, page_end] is cached individually
        if page_start <= page_end:
            parts = []
            labels = []
            for pg in range(page_start, page_end + 1):
                item = pages_map.get(str(pg))
                if not (isinstance(item, dict) and item.get("text")):
                    return None
                parts.append(item["text"])
                if item.get("label"):
                    labels.append(item["label"])
            if parts:
                return {
                    "text": "\n\n".join(parts),
                    "label": labels[0] if labels else f"第 {page_start}–{page_end} 頁（全域快取命中）",
                    "updatedAt": entry.get("updatedAt", ""),
                }
        return None

    def put_pdf_pages(
        self,
        pdf_path: Path,
        page_start: int,
        page_end: int,
        translated_text: str,
        label: str,
        target_lang: str = "zh-TW",
        dual_pdf_path: str = "",
    ) -> None:
        """Persist translated PDF page(s) in the global SHA-256-indexed translation cache."""
        fp = self._pdf_cache_file(pdf_path, target_lang)
        if not fp:
            return
        now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with _CACHE_LOCK:
            existing: Dict[str, Any] = {}
            if fp.is_file():
                try:
                    existing = json.loads(fp.read_text(encoding="utf-8"))
                except Exception:
                    existing = {}
            pages_map = existing.get("pages") if isinstance(existing.get("pages"), dict) else {}
            if translated_text:
                if page_start == page_end:
                    pages_map[str(page_start)] = {"text": translated_text, "label": label, "updatedAt": now_str}
                else:
                    pages_map[f"{page_start}-{page_end}"] = {"text": translated_text, "label": label, "updatedAt": now_str}
                    for pg in range(page_start, page_end + 1):
                        if str(pg) not in pages_map:
                            pages_map[str(pg)] = {"text": translated_text, "label": label, "updatedAt": now_str}
            existing.update({
                "filename": pdf_path.name,
                "targetLang": (target_lang or "zh-TW").strip(),
                "pages": pages_map,
                "translatedText": translated_text or existing.get("translatedText", ""),
                "translatedPagesLabel": label or existing.get("translatedPagesLabel", ""),
                "dualPdfPath": dual_pdf_path or existing.get("dualPdfPath", ""),
                "updatedAt": now_str,
            })
            try:
                fp.write_text(json.dumps(existing, ensure_ascii=False, indent=2), encoding="utf-8")
            except Exception:
                pass


class FreeMachineTranslator:
    """Zero-API-key free machine translation engines with chunking and automatic fallback.

    Supported engine IDs:
      - ``free_auto_mt``: Mainland-China-friendly auto router (MyMemory <-> Google fallback)
      - ``free_google_mt``: Google Translate public free endpoint (fast, high capacity)
      - ``free_mymemory_mt``: MyMemory public free REST API (directly reachable in Mainland China)
    """

    FREE_ENGINE_IDS = {
        "free_auto_mt": "🆓 免費自動路由 (MyMemory ⇄ Google)",
        "free_google_mt": "🆓 Google Translate (免 Key)",
        "free_mymemory_mt": "🆓 MyMemory 公共翻譯 (大陸直連免 Key)",
    }

    @classmethod
    def is_free_engine(cls, model_id: str) -> bool:
        return str(model_id or "").strip() in cls.FREE_ENGINE_IDS

    @staticmethod
    def _chunk_text(text: str, max_chars: int) -> list:
        """Split text into clean paragraph/sentence chunks respecting max_chars."""
        raw = str(text or "").strip()
        if not raw:
            return []
        if len(raw) <= max_chars:
            return [raw]
        chunks = []
        cur = ""
        for para in re.split(r"(\n+)", raw):
            if len(cur) + len(para) <= max_chars:
                cur += para
            else:
                if cur.strip():
                    chunks.append(cur)
                if len(para) <= max_chars:
                    cur = para
                else:
                    # Split long paragraph by sentence boundaries
                    cur = ""
                    for sent in re.split(r"(?<=[.!?。！？])\s+", para):
                        if len(cur) + len(sent) + 1 <= max_chars:
                            cur = (cur + " " + sent).strip()
                        else:
                            if cur:
                                chunks.append(cur)
                            while len(sent) > max_chars:
                                chunks.append(sent[:max_chars])
                                sent = sent[max_chars:]
                            cur = sent
        if cur.strip():
            chunks.append(cur)
        return chunks

    @staticmethod
    def _normalize_cjk_variant(text: str, target_lang: str) -> str:
        try:
            from opencc import OpenCC
            cc = OpenCC("s2t" if target_lang == "zh-TW" else "t2s")
            return cc.convert(text)
        except Exception:
            return text

    @classmethod
    def _translate_google(cls, text: str, target_lang: str) -> str:
        import urllib.parse
        import urllib.request

        tl = "zh-TW" if target_lang == "zh-TW" else "zh-CN"
        out_parts = []
        for chunk in cls._chunk_text(text, max_chars=1600):
            q = urllib.parse.quote(chunk)
            url = f"https://translate.googleapis.com/translate_a/single?client=gtx&sl=auto&tl={tl}&dt=t&q={q}"
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            data = json.loads(urllib.request.urlopen(req, timeout=7).read().decode("utf-8"))
            translated = "".join(seg[0] for seg in (data[0] or []) if seg and seg[0])
            out_parts.append(translated)
        return cls._normalize_cjk_variant("\n".join(out_parts), target_lang)

    @classmethod
    def _translate_mymemory(cls, text: str, target_lang: str) -> str:
        import urllib.parse
        import urllib.request

        tl = "zh-TW" if target_lang == "zh-TW" else "zh-CN"
        out_parts = []
        for chunk in cls._chunk_text(text, max_chars=420):
            q = urllib.parse.quote(chunk)
            url = f"https://api.mymemory.translated.net/get?q={q}&langpair=en|{tl}"
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            data = json.loads(urllib.request.urlopen(req, timeout=7).read().decode("utf-8"))
            resp = data.get("responseData") or {}
            txt = str(resp.get("translatedText") or "").strip()
            if not txt or "MYMEMORY WARNING" in txt.upper():
                raise RuntimeError(txt or "MyMemory empty response")
            out_parts.append(txt)
        return cls._normalize_cjk_variant("\n".join(out_parts), target_lang)

    @classmethod
    def translate(cls, text: str, engine_id: str = "free_auto_mt", target_lang: str = "zh-CN") -> tuple:
        """Translate text using the chosen free engine, returning (translated_text, label)."""
        if not str(text or "").strip():
            return "", cls.FREE_ENGINE_IDS.get(engine_id, "🆓 免費翻譯")
        eid = str(engine_id or "free_auto_mt").strip()
        if eid == "free_google_mt":
            try:
                return cls._translate_google(text, target_lang), cls.FREE_ENGINE_IDS["free_google_mt"]
            except Exception as e_g:
                # Fallback to MyMemory if Google is unreachable in Mainland China
                try:
                    return cls._translate_mymemory(text, target_lang), f"{cls.FREE_ENGINE_IDS['free_mymemory_mt']} (自動備援)"
                except Exception:
                    raise RuntimeError(f"Google 免費翻譯連線失敗：{e_g}")
        if eid == "free_mymemory_mt":
            try:
                return cls._translate_mymemory(text, target_lang), cls.FREE_ENGINE_IDS["free_mymemory_mt"]
            except Exception as e_m:
                try:
                    return cls._translate_google(text, target_lang), f"{cls.FREE_ENGINE_IDS['free_google_mt']} (自動備援)"
                except Exception:
                    raise RuntimeError(f"MyMemory 免費翻譯連線失敗：{e_m}")
        # Default: free_auto_mt — try MyMemory first (China-accessible), fallback to Google
        errors = []
        for fn, lbl in (
            (cls._translate_mymemory, cls.FREE_ENGINE_IDS["free_mymemory_mt"]),
            (cls._translate_google, cls.FREE_ENGINE_IDS["free_google_mt"]),
        ):
            try:
                return fn(text, target_lang), lbl
            except Exception as exc:
                errors.append(str(exc))
        raise RuntimeError("免費翻譯引擎均無法連線：" + " | ".join(errors))

