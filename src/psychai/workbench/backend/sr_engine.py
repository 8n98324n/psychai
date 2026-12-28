# Copyright (c) 2026 Ivan Liu.
# Licensed under the GNU Affero General Public License v3.0 (AGPL-3.0).
"""Systematic Review (PRISMA 2020) Real Search, Multi-Format Citation Import,
Deterministic Deduplication, and Dual-AI Screening Engine.
"""

from __future__ import annotations

import base64
import csv
import io
import json
import re
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple


@dataclass
class SRRecord:
    """Normalized bibliographic record for PRISMA 2020 screening."""

    id: str
    title: str
    authors: str = ""
    year: str = ""
    journal: str = ""
    doi: str = ""
    abstract: str = ""
    source: str = ""
    url: str = ""
    decision: str = "pending"  # pending | include | exclude | maybe
    reason: str = ""
    aiA: str = ""
    aiA_reason: str = ""
    aiB: str = ""
    aiB_reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        # Keep backward-compatible `abs` alias used by legacy UI cards
        d["abs"] = self.abstract
        return d


class SRQueryTranslator:
    """Builds and translates PICO/SPIDER/PECO boolean queries for major databases."""

    @staticmethod
    def _split_terms(raw: str) -> List[str]:
        if not raw or not str(raw).strip():
            return []
        parts = re.split(r"[,;/、，；\n]+|\s+OR\s+", str(raw), flags=re.IGNORECASE)
        out: List[str] = []
        for p in parts:
            t = p.strip().strip('"').strip("'")
            if t and t not in out:
                out.append(t)
        return out

    @classmethod
    def build_boolean_query(cls, pico: Dict[str, str], custom_query: str = "") -> str:
        if custom_query and custom_query.strip():
            return custom_query.strip()
        groups: List[str] = []
        for key in ("P", "I", "C", "O"):
            terms = cls._split_terms(pico.get(key, ""))
            if not terms:
                continue
            quoted = [f'"{t}"' if " " in t else t for t in terms[:6]]
            groups.append("(" + " OR ".join(quoted) + ")")
        if not groups:
            return '("psychology" OR "mental health") AND ("intervention" OR "assessment")'
        return "\nAND ".join(groups)

    @staticmethod
    def _strip_outer_parens(expr: str) -> str:
        s = expr.strip()
        while len(s) >= 2 and s[0] == "(" and s[-1] == ")":
            depth = 0
            in_quote = False
            wraps_all = True
            for i, ch in enumerate(s):
                if ch == '"':
                    in_quote = not in_quote
                elif not in_quote:
                    if ch == "(":
                        depth += 1
                    elif ch == ")":
                        depth -= 1
                        if depth == 0 and i < len(s) - 1:
                            wraps_all = False
                            break
            if wraps_all and depth == 0:
                s = s[1:-1].strip()
            else:
                break
        return s

    @classmethod
    def split_boolean_clauses(cls, expr: str) -> Tuple[List[str], List[str]]:
        """Split a top-level boolean expression into positive (AND) and negative (NOT) clauses."""
        s = cls._strip_outer_parens(expr)
        if not s:
            return [], []
        pos_clauses: List[str] = []
        neg_clauses: List[str] = []
        depth = 0
        in_quote = False
        buf: List[str] = []
        mode = "AND"
        i = 0
        n = len(s)
        while i < n:
            ch = s[i]
            if ch == '"':
                in_quote = not in_quote
                buf.append(ch)
                i += 1
                continue
            if not in_quote:
                if ch == "(":
                    depth += 1
                    buf.append(ch)
                    i += 1
                    continue
                if ch == ")":
                    depth = max(0, depth - 1)
                    buf.append(ch)
                    i += 1
                    continue
                if depth == 0:
                    m_and = re.match(r"\s+AND\s+", s[i:], flags=re.IGNORECASE)
                    m_not = re.match(r"\s+(?:AND\s+)?NOT\s+", s[i:], flags=re.IGNORECASE)
                    if m_not:
                        chunk = cls._strip_outer_parens("".join(buf))
                        if chunk:
                            (neg_clauses if mode == "NOT" else pos_clauses).append(chunk)
                        buf = []
                        mode = "NOT"
                        i += m_not.end()
                        continue
                    if m_and:
                        chunk = cls._strip_outer_parens("".join(buf))
                        if chunk:
                            (neg_clauses if mode == "NOT" else pos_clauses).append(chunk)
                        buf = []
                        mode = "AND"
                        i += m_and.end()
                        continue
            buf.append(ch)
            i += 1
        tail = cls._strip_outer_parens("".join(buf))
        if tail:
            (neg_clauses if mode == "NOT" else pos_clauses).append(tail)
        return pos_clauses, neg_clauses

    @classmethod
    def _build_plain_representative_query(cls, flat_boolean: str) -> str:
        """Build a concise plain-text query (for Crossref / fallback) using top 2 phrases per AND group."""
        pos_clauses, _ = cls.split_boolean_clauses(flat_boolean)
        picked: List[str] = []
        for cl in pos_clauses:
            quoted = re.findall(r'"([^"]+)"', cl)
            if quoted:
                for q in quoted[:2]:
                    if q not in picked:
                        picked.append(q)
            else:
                cleaned = re.sub(r'[()"*]+|\b(AND|OR|NOT)\b', " ", cl)
                words = [w for w in cleaned.split() if len(w) >= 2]
                for w in words[:2]:
                    if w not in picked:
                        picked.append(w)
        if not picked:
            fallback = re.sub(r'[()"*]+|\b(AND|OR|NOT)\b', " ", flat_boolean)
            picked = fallback.split()[:6]
        return " ".join(picked[:8]).strip()

    _SPELLING_PAIRS: Dict[str, str] = {
        "dialogue": "dialog",
        "dialog": "dialogue",
        "behaviour": "behavior",
        "behavior": "behaviour",
        "behavioural": "behavioral",
        "behavioral": "behavioural",
        "counselling": "counseling",
        "counseling": "counselling",
        "modelling": "modeling",
        "modeling": "modelling",
        "analyse": "analyze",
        "analyze": "analyse",
        "randomised": "randomized",
        "randomized": "randomised",
        "psychometric": "psychometrics",
        "psychometrics": "psychometric",
    }

    _BRAND_OR_INVARIANT = {
        "gpt", "chatgpt", "gpt-4", "gpt-3", "gpt-3.5", "gpt-4o", "claude",
        "gemini", "llama", "qwen", "deepseek", "bert", "roberta", "ai", "nlp",
    }

    @classmethod
    def _pluralize_english_term(cls, term: str) -> Optional[str]:
        """Return a safe plural form for singular English nouns/acronyms, or None if not applicable."""
        t = term.strip()
        if not t or "*" in t or re.search(r"[\u4e00-\u9fff]", t):
            return None
        low = t.lower()
        if low in cls._BRAND_OR_INVARIANT:
            return None
        # Uppercase acronyms like LLM -> LLMs (2-5 letters)
        if re.fullmatch(r"[A-Z]{2,5}", t) and not t.endswith("S"):
            return f"{t}s"
        words = t.split()
        last = words[-1]
        last_low = last.lower()
        if last_low in cls._BRAND_OR_INVARIANT or len(last_low) < 3:
            return None
        # Skip already-plural or non-noun suffixes (adjectives/participles/adverbs)
        if last_low.endswith(("s", "ing", "ed", "al", "ive", "ous", "ic", "ly", "ful", "less", "able", "ible", "ary", "ory")):
            return None
        if not re.fullmatch(r"[a-zA-Z][a-zA-Z-]*", last):
            return None
        if last_low.endswith(("ch", "sh", "x", "z")):
            pl = last + "es"
        elif last_low.endswith("y") and len(last_low) >= 4 and last_low[-2] not in "aeiou":
            pl = last[:-1] + "ies"
        else:
            pl = last + "s"
        return " ".join(words[:-1] + [pl])

    @classmethod
    def _spelling_variants(cls, term: str) -> List[str]:
        out: List[str] = []
        words = term.strip().split()
        for idx, w in enumerate(words):
            alt = cls._SPELLING_PAIRS.get(w.lower())
            if alt:
                cand = " ".join(words[:idx] + [alt] + words[idx + 1 :])
                if cand.lower() != term.lower() and cand not in out:
                    out.append(cand)
        return out

    @classmethod
    def adapt_boolean_for_db(cls, flat_boolean: str, db: str) -> str:
        """Adapt a clean human-written boolean expression to each database's quoting/morphology rules."""
        def _replace_quoted(m: re.Match) -> str:
            raw = m.group(1).strip()
            if not raw:
                return m.group(0)
            clean = raw.rstrip("*").strip()
            if db == "pubmed":
                if raw.endswith("*") and " " not in raw:
                    return f"{raw}[Title/Abstract]"
                variants = [clean]
                pl = cls._pluralize_english_term(clean)
                if pl and pl.lower() not in {v.lower() for v in variants}:
                    variants.append(pl)
                for sp in cls._spelling_variants(clean):
                    if sp.lower() not in {v.lower() for v in variants}:
                        variants.append(sp)
                parts = [f'"{v}"[Title/Abstract]' for v in variants]
                return parts[0] if len(parts) == 1 else "(" + " OR ".join(parts) + ")"
            if db == "openalex":
                # OpenAlex natively stems regular English plurals; only add non-stemmed acronyms & US/UK spelling pairs
                variants = [clean]
                if re.fullmatch(r"[A-Z]{2,5}", clean) and clean.lower() not in cls._BRAND_OR_INVARIANT and not clean.endswith("S"):
                    variants.append(f"{clean}s")
                for sp in cls._spelling_variants(clean):
                    if sp.lower() not in {v.lower() for v in variants}:
                        variants.append(sp)
                parts = [f'"{v}"' for v in variants]
                return parts[0] if len(parts) == 1 else "(" + " OR ".join(parts) + ")"
            if db in ("wos", "psycinfo"):
                # WoS and PsycINFO support right-truncation * inside quotes for phrases and on single words
                pl = cls._pluralize_english_term(clean)
                base_tok = f'"{clean}*"' if (pl and not clean.endswith("y")) else f'"{clean}"'
                variants = [base_tok]
                if pl and clean.endswith("y"):
                    variants.append(f'"{pl}"')
                for sp in cls._spelling_variants(clean):
                    sp_tok = f'"{sp}"'
                    if sp_tok.lower() not in {v.lower() for v in variants}:
                        variants.append(sp_tok)
                return variants[0] if len(variants) == 1 else "(" + " OR ".join(variants) + ")"
            if db == "scopus":
                # Scopus loose quotes "..." natively match simple plurals & US/UK variants; add acronym plural
                variants = [f'"{clean}"']
                if re.fullmatch(r"[A-Z]{2,5}", clean) and clean.lower() not in cls._BRAND_OR_INVARIANT and not clean.endswith("S"):
                    variants.append(f'"{clean}s"')
                return variants[0] if len(variants) == 1 else "(" + " OR ".join(variants) + ")"
            return f'"{clean}"'

        adapted = re.sub(r'"([^"]+)"', _replace_quoted, flat_boolean)
        return adapted

    @classmethod
    def translate_all(cls, pico: Dict[str, str], custom_query: str = "") -> Dict[str, str]:
        master = cls.build_boolean_query(pico, custom_query)
        flat = " ".join(line.strip() for line in master.splitlines() if line.strip())

        pubmed_q = cls.adapt_boolean_for_db(flat, "pubmed")
        openalex_q = cls.adapt_boolean_for_db(flat, "openalex")
        wos_inner = cls.adapt_boolean_for_db(flat, "wos")
        psycinfo_inner = cls.adapt_boolean_for_db(flat, "psycinfo")
        scopus_inner = cls.adapt_boolean_for_db(flat, "scopus")
        crossref_q = cls._build_plain_representative_query(flat)

        return {
            "master": master,
            "pubmed": pubmed_q,
            "wos": f"TS=({wos_inner})",
            "psycinfo": f"TI({psycinfo_inner}) OR AB({psycinfo_inner})",
            "scopus": f"TITLE-ABS-KEY({scopus_inner})",
            "cnki": f"SU=({flat})",
            "openalex": openalex_q,
            "crossref": crossref_q,
        }


class SRDatabaseSearcher:
    """Queries open academic APIs (PubMed, OpenAlex, Crossref) and local library."""

    USER_AGENT = "PsychAI-Scientist/1.0 (mailto:psychai@open-science.org)"

    def _http_get(self, url: str, timeout: int = 20) -> bytes:
        req = urllib.request.Request(url, headers={"User-Agent": self.USER_AGENT})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.read()

    def search_pubmed(self, query: str, max_results: int = 50) -> List[SRRecord]:
        term = urllib.parse.quote(query)
        esearch_url = (
            f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
            f"?db=pubmed&retmode=json&retmax={int(max_results)}&sort=relevance&term={term}"
        )
        data = json.loads(self._http_get(esearch_url, timeout=20).decode("utf-8", errors="replace"))
        id_list = data.get("esearchresult", {}).get("idlist", [])
        if not id_list:
            return []

        records: List[SRRecord] = []
        # Fetch in chunks of 50 to respect URL length limits
        for i in range(0, len(id_list), 50):
            chunk = ",".join(id_list[i : i + 50])
            efetch_url = (
                f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
                f"?db=pubmed&retmode=xml&id={chunk}"
            )
            xml_bytes = self._http_get(efetch_url, timeout=25)
            root = ET.fromstring(xml_bytes)
            for art in root.findall(".//PubmedArticle"):
                pmid = (art.findtext(".//MedlineCitation/PMID") or "").strip()
                title_el = art.find(".//ArticleTitle")
                title = "".join(title_el.itertext()).strip() if title_el is not None else ""
                if not title:
                    continue

                abs_parts: List[str] = []
                for ab_el in art.findall(".//Abstract/AbstractText"):
                    lbl = ab_el.attrib.get("Label", "").strip()
                    txt = "".join(ab_el.itertext()).strip()
                    if txt:
                        abs_parts.append(f"{lbl}: {txt}" if lbl else txt)
                abstract = " ".join(abs_parts).strip()

                authors: List[str] = []
                for au in art.findall(".//AuthorList/Author"):
                    last = (au.findtext("LastName") or "").strip()
                    init = (au.findtext("Initials") or "").strip()
                    coll = (au.findtext("CollectiveName") or "").strip()
                    if last:
                        authors.append(f"{last} {init}".strip())
                    elif coll:
                        authors.append(coll)
                author_str = ", ".join(authors[:5]) + (" et al." if len(authors) > 5 else "")

                year = (
                    art.findtext(".//Journal/JournalIssue/PubDate/Year")
                    or art.findtext(".//Journal/JournalIssue/PubDate/MedlineDate")
                    or ""
                ).strip()[:4]
                journal = (art.findtext(".//Journal/Title") or "").strip()

                doi = ""
                for aid in art.findall(".//ArticleIdList/ArticleId"):
                    if aid.attrib.get("IdType") == "doi" and aid.text:
                        doi = aid.text.strip()
                        break

                records.append(
                    SRRecord(
                        id="",
                        title=title,
                        authors=author_str,
                        year=year,
                        journal=journal,
                        doi=doi,
                        abstract=abstract,
                        source="PubMed",
                        url=f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/" if pmid else "",
                    )
                )
        return records

    @staticmethod
    def _reconstruct_openalex_abstract(inv_idx: Optional[Dict[str, List[int]]]) -> str:
        if not inv_idx or not isinstance(inv_idx, dict):
            return ""
        pos_map: Dict[int, str] = {}
        for word, positions in inv_idx.items():
            if not isinstance(positions, list):
                continue
            for pos in positions:
                pos_map[int(pos)] = word
        if not pos_map:
            return ""
        return " ".join(pos_map[k] for k in sorted(pos_map.keys()))

    def search_openalex(self, query: str, max_results: int = 50) -> List[SRRecord]:
        target = max(1, min(int(max_results), 5000))
        per_page = min(target, 200)
        has_bool = bool(re.search(r'\b(AND|OR|NOT)\b|[()"]', query or ""))
        base_url = None
        data = None
        if has_bool:
            pos_clauses, neg_clauses = SRQueryTranslator.split_boolean_clauses(query)
            filter_parts: List[str] = []
            for cl in pos_clauses:
                clean_cl = cl.replace(",", " ").strip()
                if clean_cl:
                    filter_parts.append(f"title_and_abstract.search:({clean_cl})")
            for cl in neg_clauses:
                clean_cl = cl.replace(",", " ").strip()
                if clean_cl:
                    filter_parts.append(f"title_and_abstract.search:!({clean_cl})")
            if filter_parts:
                flt = ",".join(filter_parts)
                cand_url = (
                    "https://api.openalex.org/works?filter="
                    + urllib.parse.quote(flt, safe=":,")
                    + f"&per-page={per_page}"
                )
                try:
                    data = json.loads(self._http_get(cand_url + "&page=1", timeout=25).decode("utf-8", errors="replace"))
                    base_url = cand_url
                except Exception:
                    pos_only = [p for p in filter_parts if ":!(" not in p]
                    if pos_only and len(pos_only) < len(filter_parts):
                        cand_url2 = (
                            "https://api.openalex.org/works?filter="
                            + urllib.parse.quote(",".join(pos_only), safe=":,")
                            + f"&per-page={per_page}"
                        )
                        try:
                            data = json.loads(self._http_get(cand_url2 + "&page=1", timeout=25).decode("utf-8", errors="replace"))
                            base_url = cand_url2
                        except Exception:
                            data = None
        if data is None:
            plain_q = SRQueryTranslator._build_plain_representative_query(query) if has_bool else query
            q = urllib.parse.quote(plain_q)
            base_url = f"https://api.openalex.org/works?search={q}&per-page={per_page}"
            data = json.loads(self._http_get(base_url + "&page=1", timeout=25).decode("utf-8", errors="replace"))

        records: List[SRRecord] = []
        page = 1
        while data is not None and len(records) < target:
            results = data.get("results") or []
            if not results:
                break
            for w in results:
                title = (w.get("title") or w.get("display_name") or "").strip()
                if not title:
                    continue
                authors: List[str] = []
                for a in (w.get("authorships") or [])[:6]:
                    name = (a.get("author") or {}).get("display_name") or ""
                    if name:
                        authors.append(name)
                author_str = ", ".join(authors[:5]) + (" et al." if len(authors) > 5 else "")
                year = str(w.get("publication_year") or "")
                loc = w.get("primary_location") or {}
                journal = ((loc.get("source") or {}).get("display_name") or "").strip()
                doi = (w.get("doi") or "").replace("https://doi.org/", "").strip()
                abstract = self._reconstruct_openalex_abstract(w.get("abstract_inverted_index"))
                records.append(
                    SRRecord(
                        id="",
                        title=title,
                        authors=author_str,
                        year=year,
                        journal=journal,
                        doi=doi,
                        abstract=abstract,
                        source="OpenAlex",
                        url=w.get("doi") or w.get("id") or "",
                    )
                )
                if len(records) >= target:
                    break
            total_avail = int((data.get("meta") or {}).get("count") or 0)
            if len(records) >= target or len(results) < per_page or (total_avail and page * per_page >= total_avail) or page >= 25:
                break
            page += 1
            try:
                data = json.loads(self._http_get(f"{base_url}&page={page}", timeout=25).decode("utf-8", errors="replace"))
            except Exception:
                break
        return records

    def search_crossref(self, query: str, max_results: int = 50) -> List[SRRecord]:
        target = max(1, min(int(max_results), 5000))
        q = urllib.parse.quote(query)
        records: List[SRRecord] = []
        offset = 0
        while len(records) < target and offset < 2500:
            rows = min(100, target - len(records))
            url = f"https://api.crossref.org/works?query={q}&rows={rows}&offset={offset}"
            data = json.loads(self._http_get(url, timeout=20).decode("utf-8", errors="replace"))
            items = data.get("message", {}).get("items", []) or []
            if not items:
                break
            for item in items:
                titles = item.get("title") or []
                title = str(titles[0]).strip() if titles else ""
                if not title:
                    continue
                authors: List[str] = []
                for a in (item.get("author") or [])[:6]:
                    nm = f"{a.get('family', '')} {a.get('given', '')}".strip()
                    if nm:
                        authors.append(nm)
                author_str = ", ".join(authors[:5]) + (" et al." if len(authors) > 5 else "")
                dp = ((item.get("published") or item.get("issued") or {}).get("date-parts") or [[""]])[0]
                year = str(dp[0]) if dp else ""
                ct = item.get("container-title") or []
                journal = str(ct[0]).strip() if ct else ""
                doi = str(item.get("DOI") or "").strip()
                raw_abs = str(item.get("abstract") or "")
                abstract = re.sub(r"<[^>]+>", " ", raw_abs)
                abstract = re.sub(r"\s+", " ", abstract).strip()
                records.append(
                    SRRecord(
                        id="",
                        title=title,
                        authors=author_str,
                        year=year,
                        journal=journal,
                        doi=doi,
                        abstract=abstract,
                        source="Crossref",
                        url=f"https://doi.org/{doi}" if doi else "",
                    )
                )
                if len(records) >= target:
                    break
            if len(items) < rows:
                break
            offset += rows
        return records

    def search_central_library(self, paper_lib_dir: Optional[str], query: str, max_results: int = 50) -> List[SRRecord]:
        if not paper_lib_dir:
            return []
        root = Path(paper_lib_dir).expanduser()
        if not root.is_dir():
            return []
        kw = [w.lower() for w in re.findall(r"[a-zA-Z0-9\u4e00-\u9fff]{2,}", query) if w.lower() not in {"and", "or", "not"}]
        records: List[SRRecord] = []
        for fp in root.rglob("*"):
            if fp.suffix.lower() not in (".pdf", ".docx", ".txt", ".md"):
                continue
            stem = fp.stem
            low = stem.lower()
            if kw and not any(k in low for k in kw):
                continue
            yr_m = re.search(r"(19|20)\d{2}", stem)
            records.append(
                SRRecord(
                    id="",
                    title=stem.replace("_", " "),
                    authors="Local Library",
                    year=yr_m.group(0) if yr_m else "",
                    journal=fp.parent.name,
                    doi="",
                    abstract=f"[本機中央文獻庫檔案] {fp}",
                    source="Central Library",
                    url=str(fp),
                )
            )
            if len(records) >= max_results:
                break
        return records


class SRCitationImporter:
    """Parses external bibliographic exports (.ris, .nbib, .bib, .csv, .tsv, .xlsx)."""

    @classmethod
    def parse_bytes(cls, filename: str, raw_bytes: bytes, source_label: str = "") -> List[SRRecord]:
        ext = Path(filename).suffix.lower()
        src = source_label or f"Upload:{Path(filename).name}"
        if ext == ".xlsx":
            return cls._parse_xlsx(raw_bytes, src)
        text = raw_bytes.decode("utf-8-sig", errors="replace")
        if ext == ".ris":
            return cls._parse_ris(text, src)
        if ext in (".nbib", ".medline"):
            return cls._parse_nbib(text, src)
        if ext in (".bib", ".bibtex"):
            return cls._parse_bibtex(text, src)
        if ext in (".csv", ".tsv"):
            return cls._parse_delimited(text, src, delimiter="\t" if ext == ".tsv" else ",")
        # Auto-detect format for .txt exports
        head = text[:800]
        if re.search(r"^TY\s{1,2}-", head, re.MULTILINE):
            return cls._parse_ris(text, src)
        if re.search(r"^PMID-", head, re.MULTILINE):
            return cls._parse_nbib(text, src)
        if re.search(r"^@\w+\s*\{", head, re.MULTILINE):
            return cls._parse_bibtex(text, src)
        return cls._parse_delimited(text, src, delimiter="\t" if "\t" in head else ",")

    @classmethod
    def _parse_ris(cls, text: str, src: str) -> List[SRRecord]:
        records: List[SRRecord] = []
        cur: Dict[str, List[str]] = {}
        last_tag = ""
        for raw_line in text.splitlines():
            m = re.match(r"^([A-Z0-9]{2})\s{1,2}-\s?(.*)$", raw_line)
            if m:
                tag, val = m.group(1), m.group(2).strip()
                if tag == "ER":
                    rec = cls._ris_dict_to_record(cur, src)
                    if rec:
                        records.append(rec)
                    cur = {}
                    last_tag = ""
                else:
                    cur.setdefault(tag, []).append(val)
                    last_tag = tag
            elif last_tag and raw_line.strip():
                cur[last_tag][-1] = (cur[last_tag][-1] + " " + raw_line.strip()).strip()
        if cur:
            rec = cls._ris_dict_to_record(cur, src)
            if rec:
                records.append(rec)
        return records

    @staticmethod
    def _ris_dict_to_record(d: Dict[str, List[str]], src: str) -> Optional[SRRecord]:
        title = " ".join(d.get("TI") or d.get("T1") or d.get("ST") or []).strip()
        if not title:
            return None
        abstract = " ".join(d.get("AB") or d.get("N2") or []).strip()
        authors_list = d.get("AU") or d.get("A1") or []
        authors = ", ".join(authors_list[:5]) + (" et al." if len(authors_list) > 5 else "")
        year_raw = " ".join(d.get("PY") or d.get("Y1") or d.get("DA") or [])
        yr_m = re.search(r"(19|20)\d{2}", year_raw)
        year = yr_m.group(0) if yr_m else ""
        journal = " ".join(d.get("JO") or d.get("JF") or d.get("T2") or []).strip()
        doi = " ".join(d.get("DO") or []).strip()
        url = " ".join(d.get("UR") or d.get("L2") or []).strip()
        return SRRecord(
            id="",
            title=title,
            authors=authors,
            year=year,
            journal=journal,
            doi=doi,
            abstract=abstract,
            source=src,
            url=url,
        )

    @classmethod
    def _parse_nbib(cls, text: str, src: str) -> List[SRRecord]:
        records: List[SRRecord] = []
        blocks = re.split(r"\r?\n\r?\n+", text.strip())
        for blk in blocks:
            fields: Dict[str, List[str]] = {}
            last_tag = ""
            for line in blk.splitlines():
                m = re.match(r"^([A-Z]{2,4})\s*-\s+(.*)$", line)
                if m:
                    tag, val = m.group(1).strip(), m.group(2).strip()
                    fields.setdefault(tag, []).append(val)
                    last_tag = tag
                elif last_tag and line.startswith("      "):
                    fields[last_tag][-1] = (fields[last_tag][-1] + " " + line.strip()).strip()
            title = " ".join(fields.get("TI") or []).strip()
            if not title:
                continue
            abstract = " ".join(fields.get("AB") or []).strip()
            aus = fields.get("FAU") or fields.get("AU") or []
            authors = ", ".join(aus[:5]) + (" et al." if len(aus) > 5 else "")
            dp = " ".join(fields.get("DP") or [])
            yr_m = re.search(r"(19|20)\d{2}", dp)
            year = yr_m.group(0) if yr_m else ""
            journal = " ".join(fields.get("JT") or fields.get("TA") or []).strip()
            doi = ""
            for lid in (fields.get("LID") or []) + (fields.get("AID") or []):
                if "[doi]" in lid.lower():
                    doi = re.sub(r"\s*\[doi\]\s*", "", lid, flags=re.IGNORECASE).strip()
                    break
            pmid = " ".join(fields.get("PMID") or []).strip()
            records.append(
                SRRecord(
                    id="",
                    title=title,
                    authors=authors,
                    year=year,
                    journal=journal,
                    doi=doi,
                    abstract=abstract,
                    source=src,
                    url=f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/" if pmid else "",
                )
            )
        return records

    @classmethod
    def _parse_bibtex(cls, text: str, src: str) -> List[SRRecord]:
        records: List[SRRecord] = []
        entries = re.split(r"(?=@\w+\s*\{)", text)
        for ent in entries:
            if not ent.strip().startswith("@"):
                continue

            def _field(name: str) -> str:
                m = re.search(
                    rf"\b{name}\s*=\s*(?:\{{((?:[^{{}}]|\{{[^{{}}]*\}})*)\}}|\"([^\"]*)\"|(\d{{4}}))",
                    ent,
                    flags=re.IGNORECASE | re.DOTALL,
                )
                if not m:
                    return ""
                val = m.group(1) or m.group(2) or m.group(3) or ""
                return re.sub(r"\s+", " ", val.replace("{", "").replace("}", "")).strip()

            title = _field("title")
            if not title:
                continue
            records.append(
                SRRecord(
                    id="",
                    title=title,
                    authors=_field("author"),
                    year=_field("year")[:4],
                    journal=_field("journal") or _field("booktitle"),
                    doi=_field("doi"),
                    abstract=_field("abstract"),
                    source=src,
                    url=_field("url"),
                )
            )
        return records

    @classmethod
    def _rows_to_records(cls, headers: List[str], rows: List[Dict[str, Any]], src: str) -> List[SRRecord]:
        def _pick(row: Dict[str, Any], candidates: Tuple[str, ...]) -> str:
            low_map = {str(k or "").strip().lower(): v for k, v in row.items()}
            for c in candidates:
                if c in low_map and low_map[c] is not None and str(low_map[c]).strip():
                    return str(low_map[c]).strip()
            return ""

        records: List[SRRecord] = []
        for row in rows:
            title = _pick(row, ("title", "article title", "ti", "document title", "篇名", "標題", "标题"))
            if not title:
                continue
            abstract = _pick(row, ("abstract", "ab", "summary", "摘要"))
            authors = _pick(row, ("authors", "author", "author full names", "au", "作者"))
            year = _pick(row, ("year", "publication year", "py", "pub_year", "年份", "出版年"))[:4]
            journal = _pick(row, ("journal", "source title", "so", "publication name", "期刊", "來源", "来源"))
            doi = _pick(row, ("doi", "di", "electronic doi"))
            url = _pick(row, ("url", "link", "網址", "链接"))
            records.append(
                SRRecord(
                    id="",
                    title=title,
                    authors=authors,
                    year=year,
                    journal=journal,
                    doi=doi,
                    abstract=abstract,
                    source=src,
                    url=url,
                )
            )
        return records

    @classmethod
    def _parse_delimited(cls, text: str, src: str, delimiter: str = ",") -> List[SRRecord]:
        reader = csv.DictReader(io.StringIO(text), delimiter=delimiter)
        headers = list(reader.fieldnames or [])
        rows = list(reader)
        return cls._rows_to_records(headers, rows, src)

    @classmethod
    def _parse_xlsx(cls, raw_bytes: bytes, src: str) -> List[SRRecord]:
        import openpyxl

        wb = openpyxl.load_workbook(io.BytesIO(raw_bytes), read_only=True, data_only=True)
        ws = wb.active
        it = ws.iter_rows(values_only=True)
        headers = [str(c or "").strip() for c in next(it, ())]
        rows = [dict(zip(headers, r)) for r in it]
        return cls._rows_to_records(headers, rows, src)


class SRDeduplicator:
    """Deterministic DOI + normalized-title deduplication (zero LLM)."""

    @staticmethod
    def _norm_doi(doi: str) -> str:
        s = str(doi or "").strip().lower()
        s = re.sub(r"^https?://(dx\.)?doi\.org/", "", s)
        return s.strip()

    @staticmethod
    def _norm_title(title: str) -> str:
        s = str(title or "").strip().lower()
        return re.sub(r"[^a-z0-9\u4e00-\u9fff]+", "", s)

    @classmethod
    def merge_and_deduplicate(cls, records: List[Dict[str, Any]]) -> Dict[str, Any]:
        seen_doi: Dict[str, int] = {}
        seen_title: Dict[str, int] = {}
        unique: List[Dict[str, Any]] = []
        by_source: Dict[str, int] = {}
        dup_count = 0

        for raw in records:
            rec = dict(raw)
            title = str(rec.get("title") or "").strip()
            if not title:
                continue
            src = str(rec.get("source") or "Unknown").strip()
            by_source[src] = by_source.get(src, 0) + 1

            doi_k = cls._norm_doi(rec.get("doi", ""))
            title_k = cls._norm_title(title)

            existing_idx: Optional[int] = None
            if doi_k and doi_k in seen_doi:
                existing_idx = seen_doi[doi_k]
            elif len(title_k) >= 12 and title_k in seen_title:
                existing_idx = seen_title[title_k]

            if existing_idx is not None:
                dup_count += 1
                # Enrich existing record if it was missing abstract/doi/url
                ex = unique[existing_idx]
                if not ex.get("abstract") and (rec.get("abstract") or rec.get("abs")):
                    ex["abstract"] = rec.get("abstract") or rec.get("abs") or ""
                    ex["abs"] = ex["abstract"]
                if not ex.get("doi") and rec.get("doi"):
                    ex["doi"] = rec["doi"]
                if not ex.get("url") and rec.get("url"):
                    ex["url"] = rec["url"]
                continue

            idx = len(unique)
            if doi_k:
                seen_doi[doi_k] = idx
            if len(title_k) >= 12:
                seen_title[title_k] = idx

            ab = str(rec.get("abstract") or rec.get("abs") or "").strip()
            rec["abstract"] = ab
            rec["abs"] = ab
            rec["decision"] = rec.get("decision") or "pending"
            unique.append(rec)

        for idx, rec in enumerate(unique, 1):
            rec["id"] = f"SR{idx:04d}"

        return {
            "totalRaw": len(records),
            "dedupRemoved": dup_count,
            "uniqueCount": len(unique),
            "bySource": by_source,
            "records": unique,
        }


class SRDualAIScreener:
    """Runs two independent LLM reviewers on title+abstract against PICO criteria."""

    @staticmethod
    def _build_prompt(rec: Dict[str, Any], pico: Dict[str, str], reviewer_label: str) -> str:
        return (
            f"You are Independent Reviewer {reviewer_label} conducting PRISMA 2020 title/abstract screening.\n"
            f"Inclusion Criteria ({pico.get('framework', 'PICO')}):\n"
            f"- P (Population): {pico.get('P', '')}\n"
            f"- I (Intervention/Method): {pico.get('I', '')}\n"
            f"- C (Comparator): {pico.get('C', '')}\n"
            f"- O (Outcomes): {pico.get('O', '')}\n\n"
            f"Paper to screen:\n"
            f"Title: {rec.get('title', '')}\n"
            f"Authors ({rec.get('year', '')}): {rec.get('authors', '')}\n"
            f"Abstract: {rec.get('abstract') or rec.get('abs') or '(No abstract provided)'}\n\n"
            'Respond ONLY in strict JSON: {"decision": "include" | "exclude" | "maybe", "reason": "brief <=20 word reason"}'
        )

    @staticmethod
    def _parse_decision(raw_text: str) -> Tuple[str, str]:
        m = re.search(r"\{.*\}", str(raw_text or ""), flags=re.DOTALL)
        if m:
            try:
                obj = json.loads(m.group(0))
                dec = str(obj.get("decision", "maybe")).strip().lower()
                if dec not in ("include", "exclude", "maybe"):
                    dec = "maybe"
                return dec, str(obj.get("reason", "")).strip()
            except Exception:
                pass
        low = str(raw_text or "").lower()
        if "exclude" in low:
            return "exclude", "LLM excluded"
        if "include" in low:
            return "include", "LLM included"
        return "maybe", "Uncertain"

    @classmethod
    def compute_kappa(cls, pairs: List[Tuple[str, str]]) -> float:
        if not pairs:
            return 0.0
        n = len(pairs)
        agree = sum(1 for a, b in pairs if a == b)
        po = agree / n
        cats = ("include", "exclude", "maybe")
        pe = sum(
            (sum(1 for a, _ in pairs if a == c) / n) * (sum(1 for _, b in pairs if b == c) / n)
            for c in cats
        )
        if abs(1.0 - pe) < 1e-9:
            return 1.0 if po == 1.0 else 0.0
        return round((po - pe) / (1.0 - pe), 3)

    @classmethod
    def screen_batch(
        cls,
        records: List[Dict[str, Any]],
        pico: Dict[str, str],
        model_a: Dict[str, Any],
        model_b: Dict[str, Any],
        invoke_fn: Callable[..., str],
        limit: int = 15,
    ) -> Dict[str, Any]:
        screened = 0
        pairs: List[Tuple[str, str]] = []
        conflicts = 0
        for rec in records:
            if screened >= limit:
                break
            if rec.get("aiA") and rec.get("aiB"):
                pairs.append((rec["aiA"], rec["aiB"]))
                if rec["aiA"] != rec["aiB"]:
                    conflicts += 1
                continue
            out_a = invoke_fn(model_a, cls._build_prompt(rec, pico, "A"), timeout=60)
            dec_a, rsn_a = cls._parse_decision(out_a)
            out_b = invoke_fn(model_b, cls._build_prompt(rec, pico, "B"), timeout=60)
            dec_b, rsn_b = cls._parse_decision(out_b)
            rec["aiA"] = dec_a
            rec["aiA_reason"] = rsn_a
            rec["aiB"] = dec_b
            rec["aiB_reason"] = rsn_b
            if dec_a == dec_b and rec.get("decision", "pending") == "pending":
                rec["decision"] = dec_a
                if dec_a == "exclude":
                    rec["reason"] = rsn_a or rsn_b or "AI 雙評排除"
            elif dec_a != dec_b:
                rec["decision"] = "maybe"
                conflicts += 1
            pairs.append((dec_a, dec_b))
            screened += 1

        agree_pct = round(100.0 * sum(1 for a, b in pairs if a == b) / len(pairs), 1) if pairs else 0.0
        return {
            "screenedNow": screened,
            "totalEvaluated": len(pairs),
            "agreementPct": agree_pct,
            "kappa": cls.compute_kappa(pairs),
            "conflicts": conflicts,
            "records": records,
        }


class ASReviewActiveScreener:
    """Native ASReview-compatible Active Learning engine for PRISMA Stage 3 screening.

    Implements the standard ASReview Researcher-in-the-Loop pipeline
    (van de Schoot et al., 2021, Nature Machine Intelligence):
      - TF-IDF feature extraction over title + abstract (word & CJK n-grams)
      - Dynamic double-balanced resampling for severe class imbalance
      - Multinomial Naive Bayes (default alpha=3.822), Logistic Regression, or Linear SVM
      - Maximum-relevance (max) query strategy ranking unlabeled records by P(Include)
      - SAFE stopping-rule consecutive-exclusion counter & cumulative discovery curve
    """

    SUPPORTED_MODELS = ("nb", "lr", "svm")

    @staticmethod
    def _build_corpus(records: List[Dict[str, Any]]) -> List[str]:
        corpus: List[str] = []
        for rec in records:
            title = str(rec.get("title") or "").strip()
            abstract = str(rec.get("abstract") or rec.get("abs") or "").strip()
            journal = str(rec.get("journal") or "").strip()
            # Weight title twice to match standard bibliographic active-learning practice
            text = f"{title} {title} {abstract} {journal}".strip()
            corpus.append(text if text else "empty")
        return corpus

    @staticmethod
    def _is_mostly_cjk(corpus: List[str]) -> bool:
        sample = "".join(corpus[:30])
        if not sample:
            return False
        cjk = len(re.findall(r"[\u4e00-\u9fff]", sample))
        return (cjk / max(1, len(sample))) > 0.15

    @staticmethod
    def _double_balance_indices(y: List[int], seed: int = 42) -> List[int]:
        """Dynamic double-resampling balance strategy (mirrors ASReview DoubleBalance)."""
        import numpy as np

        rng = np.random.default_rng(seed)
        pos_idx = [i for i, v in enumerate(y) if v == 1]
        neg_idx = [i for i, v in enumerate(y) if v == 0]
        n_pos, n_neg = len(pos_idx), len(neg_idx)
        if n_pos == 0 or n_neg == 0:
            return list(range(len(y)))
        target = max(n_pos, n_neg)
        pos_bal = rng.choice(pos_idx, size=target, replace=(n_pos < target)).tolist()
        neg_bal = rng.choice(neg_idx, size=target, replace=(n_neg < target)).tolist()
        combined = pos_bal + neg_bal
        rng.shuffle(combined)
        return combined

    @staticmethod
    def _compute_discovery_and_stopping(
        records: List[Dict[str, Any]],
        screening_history: Optional[List[Dict[str, Any]]],
        stopping_target: int,
    ) -> Dict[str, Any]:
        """Compute cumulative discovery curve and SAFE consecutive-exclusion stopping status."""
        seq: List[str] = []
        if screening_history:
            for item in screening_history:
                dec = str(item.get("decision") or "").strip().lower()
                if dec in ("include", "exclude"):
                    seq.append(dec)
        if not seq:
            for rec in records:
                dec = str(rec.get("decision") or "").strip().lower()
                if dec in ("include", "exclude"):
                    seq.append(dec)

        curve: List[Dict[str, int]] = [{"screened": 0, "included": 0}]
        cum_inc = 0
        last_rel_step = 0
        for step_i, dec in enumerate(seq, 1):
            if dec == "include":
                cum_inc += 1
                last_rel_step = step_i
            curve.append({"screened": step_i, "included": cum_inc})

        consec_exc = 0
        for dec in reversed(seq):
            if dec == "exclude":
                consec_exc += 1
            else:
                break

        n_total = max(1, len(records))
        n_screened = len(seq)
        recent_win = seq[-10:] if seq else []
        recent_hit_pct = round(100.0 * sum(1 for d in recent_win if d == "include") / len(recent_win), 1) if recent_win else 0.0
        precision_pct = round(100.0 * cum_inc / n_screened, 1) if n_screened else 0.0
        work_saved_pct = round(100.0 * max(0, n_total - n_screened) / n_total, 1)
        # Normalized area under discovery curve vs random diagonal (ATD / Recall Gain proxy)
        area_actual = sum(pt["included"] for pt in curve[1:])
        area_random = cum_inc * (n_screened + 1) / 2.0
        recall_gain = round(area_actual / area_random, 2) if area_random > 0 else 1.0

        return {
            "discoveryCurve": curve,
            "decisionSequence": seq,
            "consecutiveExcludes": consec_exc,
            "stoppingTarget": stopping_target,
            "stoppingReached": consec_exc >= stopping_target and cum_inc > 0,
            "totalScreened": n_screened,
            "lastRelevantStep": last_rel_step,
            "precisionPct": precision_pct,
            "recentHitRatePct": recent_hit_pct,
            "workSavedPct": work_saved_pct,
            "recallGainRatio": recall_gain,
        }

    @classmethod
    def rank_records(
        cls,
        records: List[Dict[str, Any]],
        model: str = "nb",
        use_ai_priors: bool = False,
        screening_history: Optional[List[Dict[str, Any]]] = None,
        stopping_target: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Fit active-learning classifier on labeled priors and rank all pending records."""
        import numpy as np
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.naive_bayes import MultinomialNB
        from sklearn.linear_model import LogisticRegression
        from sklearn.svm import LinearSVC

        model_key = str(model or "nb").strip().lower()
        if model_key not in cls.SUPPORTED_MODELS:
            model_key = "nb"

        n_total = len(records)
        if stopping_target is None or int(stopping_target) <= 0:
            eff_stop = min(50, max(10, int(round(0.10 * max(1, n_total)))))
        else:
            eff_stop = max(5, min(500, int(stopping_target)))

        stop_info = cls._compute_discovery_and_stopping(records, screening_history, eff_stop)

        labeled_idx: List[int] = []
        labeled_y: List[int] = []
        pending_idx: List[int] = []
        n_human_inc = 0
        n_human_exc = 0

        decided_idx: List[int] = []
        for idx, rec in enumerate(records):
            dec = str(rec.get("decision") or "pending").strip().lower()
            if dec == "include":
                labeled_idx.append(idx)
                labeled_y.append(1)
                decided_idx.append(idx)
                n_human_inc += 1
            elif dec == "exclude":
                labeled_idx.append(idx)
                labeled_y.append(0)
                decided_idx.append(idx)
                n_human_exc += 1
            elif dec == "maybe":
                decided_idx.append(idx)
            else:
                pending_idx.append(idx)

        # Optional cold-start bootstrap from unanimous AI Reviewer A == B labels
        ai_prior_used = 0
        if use_ai_priors and (n_human_inc == 0 or n_human_exc == 0):
            for idx in list(pending_idx):
                rec = records[idx]
                a_dec = str(rec.get("aiA") or "").strip().lower()
                b_dec = str(rec.get("aiB") or "").strip().lower()
                if a_dec in ("include", "exclude") and a_dec == b_dec:
                    labeled_idx.append(idx)
                    labeled_y.append(1 if a_dec == "include" else 0)
                    ai_prior_used += 1

        n_pos_train = sum(1 for y in labeled_y if y == 1)
        n_neg_train = sum(1 for y in labeled_y if y == 0)

        if n_pos_train < 1 or n_neg_train < 1 or not pending_idx:
            return {
                "ready": False,
                "reason": (
                    "所有文獻均已標註完成。"
                    if not pending_idx
                    else "啟動 ASReview 主動學習至少需要 1 篇「納入」與 1 篇「排除」作為先驗知識（Prior Knowledge）。"
                ),
                "model": model_key,
                "nextIdx": pending_idx[0] if pending_idx else 0,
                "rankedCount": 0,
                "nIncluded": n_human_inc,
                "nExcluded": n_human_exc,
                "nPending": len(pending_idx),
                "aiPriorUsed": ai_prior_used,
                "topSuggestions": [],
                "records": records,
                **stop_info,
            }

        corpus = cls._build_corpus(records)
        if cls._is_mostly_cjk(corpus):
            vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 3), max_features=8000, sublinear_tf=True)
        else:
            vec = TfidfVectorizer(ngram_range=(1, 2), max_features=8000, sublinear_tf=True, stop_words="english")

        X_all = vec.fit_transform(corpus)
        bal_local = cls._double_balance_indices(labeled_y)
        train_rows = [labeled_idx[i] for i in bal_local]
        train_y = np.asarray([labeled_y[i] for i in bal_local], dtype=int)

        X_train = X_all[train_rows]
        X_pend = X_all[pending_idx]

        if model_key == "lr":
            clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=500, random_state=42)
            clf.fit(X_train, train_y)
            probs = clf.predict_proba(X_pend)[:, 1]
        elif model_key == "svm":
            clf = LinearSVC(C=1.0, class_weight="balanced", random_state=42, max_iter=2000)
            clf.fit(X_train, train_y)
            scores = clf.decision_function(X_pend)
            probs = 1.0 / (1.0 + np.exp(-np.clip(scores, -15.0, 15.0)))
        else:
            # ASReview default MultinomialNB(alpha=3.822)
            clf = MultinomialNB(alpha=3.822)
            clf.fit(X_train, train_y)
            probs = clf.predict_proba(X_pend)[:, 1]

        scored_pairs = sorted(
            [(pending_idx[i], float(probs[i])) for i in range(len(pending_idx))],
            key=lambda kv: kv[1],
            reverse=True,
        )

        # Annotate every pending record with its active-learning relevance score and rank
        for rank_i, (rec_idx, prob) in enumerate(scored_pairs, 1):
            records[rec_idx]["asreviewProb"] = round(prob, 4)
            records[rec_idx]["asreviewRank"] = rank_i
        for rec_idx in decided_idx:
            records[rec_idx]["asreviewRank"] = None

        # Keep all already-decided papers (include/exclude/maybe) pinned in exact order at the front,
        # and reorder ONLY the remaining unscreened (pending) papers after them by relevance descending.
        decided_records = [records[i] for i in decided_idx]
        ranked_pending_records = [records[rec_idx] for rec_idx, _ in scored_pairs]
        ordered_records = decided_records + ranked_pending_records
        next_idx = len(decided_records)

        top_suggestions = [
            {
                "idx": next_idx + rank_offset,
                "id": str(ordered_records[next_idx + rank_offset].get("id") or f"R{next_idx + rank_offset + 1}"),
                "title": str(ordered_records[next_idx + rank_offset].get("title") or "")[:90],
                "prob": round(prob, 4),
            }
            for rank_offset, (_, prob) in enumerate(scored_pairs[:5])
        ]

        return {
            "ready": True,
            "model": model_key,
            "nextIdx": next_idx,
            "nextProb": round(scored_pairs[0][1], 4),
            "rankedCount": len(scored_pairs),
            "nIncluded": n_human_inc,
            "nExcluded": n_human_exc,
            "nPending": len(pending_idx),
            "aiPriorUsed": ai_prior_used,
            "topSuggestions": top_suggestions,
            "records": ordered_records,
            **stop_info,
        }


def decode_base64_payload(b64_str: str) -> bytes:
    """Decode raw or data-URI base64 string into bytes."""
    s = str(b64_str or "").strip()
    if "," in s and s.startswith("data:"):
        s = s.split(",", 1)[1]
    return base64.b64decode(s)
