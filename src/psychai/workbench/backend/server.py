"""PsychAI Scientist Local Backend Server (Zero Third-Party Dependencies).

Run:
    python backend/server.py
Open:
    http://127.0.0.1:8767
"""
from __future__ import annotations

import base64
import concurrent.futures
import csv
import datetime
import importlib.util
import io
import json
import math
import mimetypes
import os
import re
import statistics
import subprocess
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import parse_qs, urlparse

# Allow running from any working directory (Shared Kernel in psychai.workbench)
BACKEND_DIR = Path(__file__).resolve().parent
WORKBENCH_DIR = BACKEND_DIR.parent
SHARED_UI_DIR = WORKBENCH_DIR / "ui"
SHARED_RESOURCES_DIR = WORKBENCH_DIR / "resources"
ROOT_DIR = Path(os.environ.get("PSYCHAI_APP_ROOT", "").strip() or str(WORKBENCH_DIR)).expanduser().resolve()
_APP_UI_ENV = os.environ.get("PSYCHAI_APP_UI_DIR", "").strip()
APP_UI_DIR: Optional[Path] = Path(_APP_UI_ENV).expanduser().resolve() if _APP_UI_ENV else None
UI_DIR = SHARED_UI_DIR


def _resolve_ui_asset(rel_name: str) -> Optional[Path]:
    """Resolve a UI file from the app's own UI dir first, falling back to shared psychai.workbench.ui."""
    clean = rel_name.lstrip("/\\")
    if ".." in Path(clean).parts:
        return None
    if APP_UI_DIR is not None:
        cand = (APP_UI_DIR / clean).resolve()
        if str(cand).startswith(str(APP_UI_DIR)) and cand.is_file():
            return cand
    shared = (SHARED_UI_DIR / clean).resolve()
    if str(shared).startswith(str(SHARED_UI_DIR.resolve())) and shared.is_file():
        return shared
    return None

def _resolve_initial_data_dir() -> Path:
    raw = os.environ.get("PSYCHAI_DATA_DIR", "").strip().strip('"').strip("'")
    if not raw:
        ini_p = ROOT_DIR / "launcher.local.ini"
        if ini_p.exists():
            try:
                for line in ini_p.read_text(encoding="utf-8", errors="ignore").splitlines():
                    line = line.strip()
                    if not line or line.startswith("#") or "=" not in line:
                        continue
                    k, v = line.split("=", 1)
                    if k.strip() == "PSYCHAI_DATA_DIR" and v.strip():
                        raw = v.strip().strip('"').strip("'")
                        break
            except Exception:
                pass
    if not raw:
        return ROOT_DIR.resolve()
    # Translate Windows drive path (e.g. C:\...) to WSL /mnt/c/... when running under Linux/WSL
    if os.name != "nt" and len(raw) >= 3 and raw[1] == ":" and raw[2] in ("\\", "/"):
        drv = raw[0].lower()
        rest = raw[3:].replace("\\", "/")
        raw = f"/mnt/{drv}/{rest}"
    p = Path(raw).expanduser()
    return p.resolve() if p.exists() else ROOT_DIR.resolve()

DATA_DIR = _resolve_initial_data_dir()
os.environ["PSYCHAI_DATA_DIR"] = str(DATA_DIR)
PROJECTS_DIR = DATA_DIR / "projects"
CONFIG_DIR = DATA_DIR / "config"
DESIGNER_DIR = ROOT_DIR / "designer"
PERSONAL_SKILLS_FILE = CONFIG_DIR / "personal_skills.json"
DESIGNER_SKILLS_FILE = DESIGNER_DIR / "design_skills.json"
FINETUNE_PAIRS_FILE = CONFIG_DIR / "finetune_pairs.jsonl"
GLOBAL_LOG_FILE = PROJECTS_DIR / "_activity_log.jsonl"
_LOG_LOCK = threading.Lock()
_SENSITIVE_KEYS = {"apikey", "api_key", "key", "secret", "token", "password", "contentbase64", "authorization"}
sys.path.insert(0, str(BACKEND_DIR))
for _psychai_src in (
    ROOT_DIR.parent / "psychai" / "src",
    ROOT_DIR.parent / "psychai" / "psychai" / "src",
    ROOT_DIR / ".runtime" / "psychai" / "psychai-main" / "src",
    ROOT_DIR / ".runtime" / "psychai" / "psychai-main" / "psychai" / "src",
):
    if _psychai_src.exists() and str(_psychai_src) not in sys.path:
        sys.path.insert(0, str(_psychai_src))

from llm_router import (  # noqa: E402
    MODELS_FILE,
    ensure_config_dir,
    invoke_model as _raw_invoke_model,
    save_secret,
    test_model_connection,
)
from agent_engine import run_agent_task  # noqa: E402
from writing_style_engine import PersonalWritingStyleManager  # noqa: E402
from toolbox_chat_orchestrator import ControlledToolboxChatOrchestrator  # noqa: E402
from i18n_backend import (  # noqa: E402
    LANG_DIRECTIVES as _LANG_DIRECTIVES,
    get_matplotlib_font_preamble,
    get_viz_language_rule,
    localize_prompt_for_lang,
)

WRITING_STYLE_MGR = PersonalWritingStyleManager(CONFIG_DIR)


def _get_personal_style_prompt(body: Dict[str, Any]) -> str:
    if not isinstance(body, dict) or not bool(body.get("usePersonalStyle")):
        return ""
    return WRITING_STYLE_MGR.get_prompt_injection(True)

_REQ_CTX = threading.local()
_LAST_UI_LANG = "zh-TW"
_LAST_AIR_GAPPED = False

_LANG_SKIP_PATHS = {"/api/stage5/translate-en"}


def _get_req_ui_lang() -> str:
    lang = getattr(_REQ_CTX, "ui_lang", None) or _LAST_UI_LANG or "zh-TW"
    return lang if lang in _LANG_DIRECTIVES else "zh-TW"


def _is_local_offline_model(model: Dict[str, Any]) -> bool:
    if not isinstance(model, dict):
        return False
    mtype = (model.get("type") or "").lower()
    prov = (model.get("provider") or "").lower()
    base = (model.get("baseUrl") or "").lower()
    if mtype == "api" and (prov in ("ollama", "vllm") or "127.0.0.1" in base or "localhost" in base):
        return True
    return False


def _is_air_gapped() -> bool:
    val = getattr(_REQ_CTX, "air_gapped", None)
    return bool(_LAST_AIR_GAPPED if val is None else val)


def invoke_model(model: Dict[str, Any], prompt: str, system: str = "", timeout: int = 120) -> str:
    """Centralized wrapper enforcing Air-Gapped Privacy Mode & active UI language directive."""
    if _is_air_gapped() and not _is_local_offline_model(model):
        # Attempt safe automatic fallback to an enabled local offline model (e.g. 本機 Ollama)
        local_fallback = next((m for m in _load_models_list() if m.get("enabled") and _is_local_offline_model(m)), None)
        if local_fallback:
            model = local_fallback
        else:
            raise RuntimeError(
                f"🔒 氣隙離線隱私模式（Air-Gapped）已開啟：已阻斷外連雲端／遠端模型「{model.get('name', 'unknown')}」。"
                "請先在 ⚙ 設定啟用本機離線模型（如 本機 Ollama），或關閉頂部「🔒 離線隱私模式」。"
            )
    if not getattr(_REQ_CTX, "skip_lang_override", False):
        active_lang = _get_req_ui_lang()
        directive = _LANG_DIRECTIVES[active_lang]
        # Strip/rewrite any conflicting hardcoded Traditional Chinese instructions in system & prompt
        system = localize_prompt_for_lang(system or "", active_lang)
        prompt = localize_prompt_for_lang(prompt or "", active_lang)
        if directive not in system:
            system = f"{directive}\n\n{system}\n\n{directive}" if system else directive
    return _raw_invoke_model(model, prompt, system=system, timeout=timeout)

HOST = os.environ.get("PSYCHAI_HOST", "127.0.0.1")
PORT = int(os.environ.get("PSYCHAI_PORT", "8767"))


def _load_active_app_profile() -> Dict[str, Any]:
    """Load the active modular AppProfile from PSYCHAI_PROFILE_FILE or PSYCHAI_APP_PROFILE."""
    profile_file = os.environ.get("PSYCHAI_PROFILE_FILE", "").strip().strip('"').strip("'")
    if profile_file:
        p = Path(profile_file).expanduser()
        if p.is_file():
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(data, dict) and data.get("profileId"):
                    return data
            except Exception:
                pass
    pid = os.environ.get("PSYCHAI_APP_PROFILE", "psychai_scientist").strip() or "psychai_scientist"
    if pid == "psychai_ra":
        return {
            "profileId": "psychai_ra",
            "appName": "PsychAI RA",
            "brandIcon": "🔬",
            "documentTitle": "PsychAI RA — 實驗設計與數據收集工作台",
            "showPrimaryModeSwitch": False,
            "showSubtypeBadge": False,
            "allowReviewTrack": False,
            "hidePriorHydrationForFirstStep": False,
            "stages": [
                {
                    "moduleKey": "experiment_design",
                    "displayStep": 1,
                    "title": "實驗設計",
                    "sub": "對應假設・流程圖・設計文稿",
                },
                {
                    "moduleKey": "data_collection",
                    "displayStep": 2,
                    "title": "數據收集",
                    "sub": "本機直連・自收實驗・公開源",
                },
            ],
        }
    return {"profileId": "psychai_scientist"}

TEMPORAL_GUARDRAIL = (
    f"【時間線與知識截止日提醒】當前真實日期為 {datetime.date.today().isoformat()}。"
    "若你自身模型的知識截止日期早於稿件中引用的年份或最新指標，嚴禁將其誤判為未來年份或虛構；"
    "無法即時核驗者請標註「待核對」。"
)


def _project_dir(project_id: str) -> Path:
    safe = "".join(c for c in (project_id or "default") if c.isalnum() or c in ("_", "-")) or "default"
    d = PROJECTS_DIR / safe
    d.mkdir(parents=True, exist_ok=True)
    return d


def _resolve_cjk_variant_path(p: Path) -> Path:
    """If a path containing CJK characters does not exist, match segments against disk ignoring Trad/Simp variants."""
    if p.exists() or not any("\u4e00" <= ch <= "\u9fff" for ch in str(p)):
        return p
    try:
        from opencc import OpenCC
        cc = OpenCC("t2s")
    except Exception:
        return p
    parts = list(p.parts)
    if not parts:
        return p
    cur = Path(parts[0])
    for seg in parts[1:]:
        nxt = cur / seg
        if nxt.exists():
            cur = nxt
            continue
        if cur.exists() and cur.is_dir():
            seg_norm = cc.convert(seg).lower()
            matched = None
            try:
                for child in cur.iterdir():
                    if cc.convert(child.name).lower() == seg_norm:
                        matched = child
                        break
            except Exception:
                pass
            cur = matched if matched is not None else nxt
        else:
            cur = nxt
    return cur


def _resolve_local_path(raw_path: str) -> Path:
    """Resolve Windows (C:\\...) or WSL (/mnt/c/...) paths seamlessly on either OS."""
    from urllib.parse import unquote
    s = (raw_path or "").strip().strip('"').strip("'")
    if s.lower().startswith("file:///"):
        s = unquote(s[8:])
    if not s:
        raise ValueError("請先輸入或瀏覽選擇本機檔案或資料夾路徑")
    if os.name == "posix" and len(s) >= 2 and s[1] == ":" and s[0].isalpha():
        drive = s[0].lower()
        rest = s[2:].replace("\\", "/").lstrip("/")
        return _resolve_cjk_variant_path(Path(f"/mnt/{drive}/{rest}"))
    if os.name == "nt" and s.startswith("/mnt/") and len(s) >= 7 and s[6] == "/":
        drive = s[5].upper()
        rest = s[7:].replace("/", "\\")
        return _resolve_cjk_variant_path(Path(f"{drive}:\\{rest}"))
    return _resolve_cjk_variant_path(Path(s).expanduser())


def _win_native_pick(kind: str = "file") -> str:
    """Open a native Windows File/Folder dialog (works from both Windows and WSL)."""
    import subprocess
    ps_exe = "powershell.exe" if os.name != "nt" else "powershell"
    if kind == "folder":
        ps_code = (
            "[Console]::OutputEncoding=[System.Text.Encoding]::UTF8; "
            "Add-Type -AssemblyName System.Windows.Forms; "
            "$f = New-Object System.Windows.Forms.Form; $f.TopMost = $true; "
            "$d = New-Object System.Windows.Forms.FolderBrowserDialog; "
            "$d.Description = '選擇 PsychAI 本機專案資料夾（免複製直接存取）'; "
            "if ($d.ShowDialog($f) -eq 'OK') { Write-Output $d.SelectedPath }"
        )
    else:
        ps_code = (
            "[Console]::OutputEncoding=[System.Text.Encoding]::UTF8; "
            "Add-Type -AssemblyName System.Windows.Forms; "
            "$f = New-Object System.Windows.Forms.Form; $f.TopMost = $true; "
            "$d = New-Object System.Windows.Forms.OpenFileDialog; "
            "$d.Title = '選擇本機論文稿件（直接連結不重複複製）'; "
            "$d.Filter = '論文稿件 (*.docx;*.md;*.txt)|*.docx;*.md;*.txt|所有檔案 (*.*)|*.*'; "
            "if ($d.ShowDialog($f) -eq 'OK') { Write-Output $d.FileName }"
        )
    proc = subprocess.run([ps_exe, "-NoProfile", "-STA", "-Command", ps_code], capture_output=True, text=True, timeout=120)
    return (proc.stdout or "").strip().splitlines()[-1].strip() if (proc.stdout or "").strip() else ""


def _to_display_path(p: Path) -> str:
    s = str(p)
    if s.startswith("/mnt/") and len(s) >= 7 and s[6] == "/":
        drive = s[5].upper()
        rest = s[7:].replace("/", "\\")
        return f"{drive}:\\{rest}"
    return s


def _extract_manuscript_text_from_bytes(raw: bytes, ext: str) -> str:
    import zipfile
    import xml.etree.ElementTree as ET
    if ext.lower() == ".docx":
        with zipfile.ZipFile(io.BytesIO(raw)) as zf:
            xml_bytes = zf.read("word/document.xml")
        root = ET.fromstring(xml_bytes)
        ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
        paras = []
        for p in root.findall(".//w:p", ns):
            txt = "".join(t.text or "" for t in p.findall(".//w:t", ns)).strip()
            if txt:
                paras.append(txt)
        return "\n\n".join(paras)
    return raw.decode("utf-8-sig", errors="replace")


def _extract_docx_rich_html(raw: bytes) -> str:
    """Render .docx paragraphs, headings, bold/italic, Track Changes, tables, and embedded images into clean HTML."""
    import html as html_mod
    import zipfile
    import xml.etree.ElementTree as ET

    W_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    R_NS = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
    A_NS = "{http://schemas.openxmlformats.org/drawingml/2006/main}"

    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        doc_xml = zf.read("word/document.xml")
        rels_map: Dict[str, str] = {}
        if "word/_rels/document.xml.rels" in zf.namelist():
            rels_root = ET.fromstring(zf.read("word/_rels/document.xml.rels"))
            for rel in rels_root:
                rid = rel.attrib.get("Id", "")
                target = rel.attrib.get("Target", "")
                if rid and target:
                    rels_map[rid] = target

        img_cache: Dict[str, str] = {}
        for rid, target in rels_map.items():
            norm = target.lstrip("/")
            if not norm.startswith("word/"):
                norm = "word/" + norm
            if norm in zf.namelist() and any(norm.lower().endswith(e) for e in (".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".svg")):
                try:
                    img_bytes = zf.read(norm)
                    if len(img_bytes) <= 8 * 1024 * 1024:
                        mime = mimetypes.guess_type(norm)[0] or "image/png"
                        b64 = base64.b64encode(img_bytes).decode("ascii")
                        img_cache[rid] = f"data:{mime};base64,{b64}"
                except Exception:
                    pass

    root = ET.fromstring(doc_xml)
    body = root.find(f"{W_NS}body")
    if body is None:
        return ""

    def render_run(r_el: ET.Element) -> str:
        parts = []
        # Check embedded images inside run
        for blip in r_el.iter(f"{A_NS}blip"):
            embed_id = blip.attrib.get(f"{R_NS}embed")
            if embed_id and embed_id in img_cache:
                parts.append(f'<div style="text-align:center;margin:10px 0;"><img src="{img_cache[embed_id]}" style="max-width:100%;height:auto;border:1px solid #e2e8f0;border-radius:6px;" /></div>')
        t_txt = "".join((t.text or "") for t in r_el.findall(f"{W_NS}t"))
        del_txt = "".join((t.text or "") for t in r_el.findall(f"{W_NS}delText"))
        if t_txt:
            s = html_mod.escape(t_txt)
            rpr = r_el.find(f"{W_NS}rPr")
            if rpr is not None:
                if rpr.find(f"{W_NS}b") is not None:
                    s = f"<b>{s}</b>"
                if rpr.find(f"{W_NS}i") is not None:
                    s = f"<i>{s}</i>"
                if rpr.find(f"{W_NS}u") is not None:
                    s = f"<u>{s}</u>"
            parts.append(s)
        if del_txt:
            parts.append(f'<span class="track-del">{html_mod.escape(del_txt)}</span>')
        return "".join(parts)

    def render_paragraph(p_el: ET.Element) -> str:
        style = ""
        ppr = p_el.find(f"{W_NS}pPr")
        if ppr is not None:
            ps = ppr.find(f"{W_NS}pStyle")
            if ps is not None:
                style = (ps.attrib.get(f"{W_NS}val") or "").lower()
        chunks = []
        for child in p_el:
            tag = child.tag
            if tag == f"{W_NS}r":
                chunks.append(render_run(child))
            elif tag == f"{W_NS}ins":
                inner = "".join(render_run(r) for r in child.findall(f"{W_NS}r"))
                if inner:
                    chunks.append(f'<span class="track-ins">{inner}</span>')
            elif tag == f"{W_NS}del":
                inner = "".join(render_run(r) for r in child.findall(f"{W_NS}r"))
                if inner:
                    chunks.append(f'<span class="track-del">{inner}</span>')
            elif tag == f"{W_NS}hyperlink":
                chunks.append("".join(render_run(r) for r in child.findall(f"{W_NS}r")))
        inner_html = "".join(chunks).strip()
        if not inner_html:
            return ""
        if "heading1" in style or style == "title" or style == "1":
            return f'<h2 style="margin:14px 0 6px;font-size:18px;color:#0f172a;border-bottom:1.5px solid #e2e8f0;padding-bottom:4px;">{inner_html}</h2>'
        if "heading2" in style or style == "2":
            return f'<h3 style="margin:12px 0 5px;font-size:15.5px;color:#1e3a8a;">{inner_html}</h3>'
        if "heading3" in style or style == "3":
            return f'<h4 style="margin:10px 0 4px;font-size:14.2px;color:#0f766e;">{inner_html}</h4>'
        return f'<p style="margin:0 0 9px;line-height:1.72;">{inner_html}</p>'

    def render_table(tbl_el: ET.Element) -> str:
        rows_html = []
        for r_idx, tr in enumerate(tbl_el.findall(f"{W_NS}tr")):
            cells = []
            for tc in tr.findall(f"{W_NS}tc"):
                cell_inner = "".join(render_paragraph(p) for p in tc.findall(f"{W_NS}p"))
                tag = "th" if r_idx == 0 else "td"
                cells.append(f'<{tag} style="border:1px solid #cbd5e1;padding:6px 8px;vertical-align:top;font-size:12.6px;{"background:#f1f5f9;font-weight:800;" if r_idx == 0 else ""}">{cell_inner}</{tag}>')
            rows_html.append("<tr>" + "".join(cells) + "</tr>")
        return '<div style="overflow-x:auto;margin:10px 0;"><table style="border-collapse:collapse;width:100%;background:#fff;">' + "".join(rows_html) + "</table></div>"

    out_blocks = []
    for child in body:
        if child.tag == f"{W_NS}p":
            h = render_paragraph(child)
            if h:
                out_blocks.append(h)
        elif child.tag == f"{W_NS}tbl":
            out_blocks.append(render_table(child))
    return "\n".join(out_blocks)


def _extract_clean_pdf_page_text(page: Any) -> str:
    """Extract clean academic prose from a PyMuPDF page, respecting 2-column order and filtering diagram micro-labels."""
    rect = page.rect
    mid_x = rect.width * 0.5
    top_margin = rect.height * 0.055
    bot_margin = rect.height * 0.945

    raw_blocks = page.get_text("blocks") or []
    prose_blocks = []
    for b in raw_blocks:
        if len(b) < 7 or b[6] != 0:  # text blocks only
            continue
        x0, y0, x1, y1, txt = b[0], b[1], b[2], b[3], (b[4] or "").strip()
        if not txt:
            continue
        # Skip running page headers / footers
        if y1 < top_margin or y0 > bot_margin:
            continue
        # Clean hyphenation and internal line wraps
        cleaned = re.sub(r"-\s*\n\s*", "", txt)
        cleaned = re.sub(r"\s*\n\s*", " ", cleaned)
        cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()
        if not cleaned:
            continue

        # Filter out isolated diagram / flowchart micro-labels (short fragments without sentence structure)
        words = cleaned.split()
        is_caption_or_heading = bool(re.match(r"^(Fig\.?|Figure|Table|Extended Data|Supplementary|Abstract|Introduction|Results|Discussion|Methods|References)\b", cleaned, re.I))
        has_sentence_punct = any(ch in cleaned for ch in (".", "。", "?", "!", ";", ":"))
        block_w = x1 - x0
        if not is_caption_or_heading:
            # Tiny box or <= 4 words without sentence punctuation -> almost always figure label noise
            if len(cleaned) <= 28 and not has_sentence_punct and len(words) <= 4:
                continue
            if block_w < rect.width * 0.22 and len(words) <= 6 and not has_sentence_punct:
                continue

        # Determine column bucket: full-width (0), left column (1), right column (2)
        if block_w > rect.width * 0.58:
            col = 0 if y0 < rect.height * 0.45 else 3
        elif (x0 + x1) * 0.5 < mid_x:
            col = 1
        else:
            col = 2
        prose_blocks.append((col, round(y0, 1), round(x0, 1), cleaned))

    prose_blocks.sort(key=lambda item: (item[0], item[1], item[2]))
    return "\n\n".join(item[3] for item in prose_blocks)


def _get_project_output_dir(project_id: str, local_folder: str = "") -> Path:
    lf = (local_folder or "").strip()
    if not lf:
        sf = _project_dir(project_id) / "project_state.json"
        if sf.exists():
            try:
                lf = (json.loads(sf.read_text(encoding="utf-8")).get("localFolderPath") or "").strip()
            except Exception:
                lf = ""
    if lf:
        try:
            lp = _resolve_local_path(lf)
            if lp.exists() and lp.is_dir():
                out = lp / "psychai_outputs"
                out.mkdir(parents=True, exist_ok=True)
                return out
        except Exception:
            pass
    out = _project_dir(project_id) / "outputs"
    out.mkdir(parents=True, exist_ok=True)
    return out


def _sanitize_log_value(obj: Any, depth: int = 0) -> Any:
    if depth > 4:
        return "..."
    if isinstance(obj, dict):
        out: Dict[str, Any] = {}
        for k, v in obj.items():
            kl = str(k).lower()
            kl_norm = kl.replace("_", "").replace("-", "")
            if kl in _SENSITIVE_KEYS or any(s in kl_norm for s in ("apikey", "secret", "password", "token", "authorization", "base64")):
                out[k] = "[REDACTED]"
            else:
                out[k] = _sanitize_log_value(v, depth + 1)
        return out
    if isinstance(obj, list):
        return [_sanitize_log_value(x, depth + 1) for x in obj[:30]]
    if isinstance(obj, str) and len(obj) > 500:
        return obj[:500] + f"... [truncated {len(obj)} chars]"
    return obj


def _append_activity_log(event: Dict[str, Any]) -> Dict[str, Any]:
    now_iso = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    pid = str(event.get("projectId") or "my_study_01")
    entry = {
        "ts": event.get("ts") or now_iso,
        "projectId": pid,
        "stage": str(event.get("stage") or ""),
        "source": str(event.get("source") or "ui"),
        "action": str(event.get("action") or "event"),
        "detail": str(event.get("detail") or "")[:600],
        "ok": bool(event.get("ok", True)),
        "durationMs": event.get("durationMs"),
        "meta": _sanitize_log_value(event.get("meta") or {}),
    }
    line = json.dumps(entry, ensure_ascii=False) + "\n"
    with _LOG_LOCK:
        PROJECTS_DIR.mkdir(parents=True, exist_ok=True)
        with GLOBAL_LOG_FILE.open("a", encoding="utf-8") as f:
            f.write(line)
        proj_log = _project_dir(pid) / "activity_log.jsonl"
        with proj_log.open("a", encoding="utf-8") as f:
            f.write(line)
    return entry


def _read_activity_logs(project_id: Optional[str] = None, source: Optional[str] = None, limit: int = 200) -> List[Dict[str, Any]]:
    log_file = (_project_dir(project_id) / "activity_log.jsonl") if (project_id and project_id != "all") else GLOBAL_LOG_FILE
    if not log_file.exists():
        return []
    entries: List[Dict[str, Any]] = []
    for raw_line in log_file.read_text(encoding="utf-8", errors="replace").splitlines():
        raw_line = raw_line.strip()
        if not raw_line:
            continue
        try:
            obj = json.loads(raw_line)
            if source and source != "all":
                if source == "error" and obj.get("ok", True) is not False and obj.get("source") != "error":
                    continue
                elif source != "error" and obj.get("source") != source:
                    continue
            entries.append(obj)
        except Exception:
            continue
    return entries[-max(1, min(limit, 1000)) :]


def _format_logs_markdown(entries: List[Dict[str, Any]], title: str) -> str:
    lines = [f"# PsychAI Scientist 操作紀錄 ({title})", f"- 匯出時間：{datetime.datetime.now().isoformat(timespec='seconds')}", f"- 總筆數：{len(entries)}", "", "| 時間 | 來源 | 專案 / 階段 | 動作 | 狀態 | 說明 |", "|---|---|---|---|---|---|"]
    for e in entries:
        ts = str(e.get("ts", ""))[11:19] or str(e.get("ts", ""))
        src = e.get("source", "")
        loc = f"{e.get('projectId', '')} / {e.get('stage', '')}".strip(" /")
        act = e.get("action", "")
        st = "✓" if e.get("ok", True) else "✗"
        dur = f" ({e['durationMs']}ms)" if e.get("durationMs") is not None else ""
        det = str(e.get("detail", "")).replace("|", "\\|").replace("\n", " ")
        lines.append(f"| {ts} | `{src}` | {loc} | `{act}` | {st}{dur} | {det} |")
    return "\n".join(lines) + "\n"


def _load_models_list() -> List[Dict[str, Any]]:
    if MODELS_FILE.exists():
        try:
            return json.loads(MODELS_FILE.read_text(encoding="utf-8"))
        except Exception:
            return []
    return []


def _load_skills_file(path: Path) -> List[Dict[str, Any]]:
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, list):
                return data
        except Exception:
            pass
    return []


def _save_skills_file(path: Path, items: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")


def _load_finetune_pairs(limit: int = 100) -> List[Dict[str, Any]]:
    if not FINETUNE_PAIRS_FILE.exists():
        return []
    out = []
    for line in FINETUNE_PAIRS_FILE.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except Exception:
            pass
    return out[-limit:]


def _append_finetune_pair(prompt_ctx: str, rejected: str, chosen: str, stage: str = "general", scope: str = "personal") -> Dict[str, Any]:
    FINETUNE_PAIRS_FILE.parent.mkdir(parents=True, exist_ok=True)
    rec = {
        "ts": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "stage": stage,
        "scope": scope,
        "prompt": prompt_ctx,
        "rejected": rejected,
        "chosen": chosen,
    }
    with _LOG_LOCK:
        with FINETUNE_PAIRS_FILE.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return rec


def _get_personal_skills_prompt() -> str:
    skills = [s for s in _load_skills_file(PERSONAL_SKILLS_FILE) if s.get("enabled", True)]
    if not skills:
        return ""
    lines = ["\n【使用者個人化記憶與寫作偏好（Personal Skills — 請嚴格遵守）】"]
    for s in skills[:20]:
        lines.append(f"- [{s.get('category', '偏好')}] {s.get('title', '')}：{s.get('rule', '')}")
    return "\n".join(lines) + "\n"


def _get_designer_writing_skills_prompt() -> str:
    skills = [
        s for s in _load_skills_file(DESIGNER_SKILLS_FILE)
        if s.get("enabled", True) and any(k in (s.get("category", "") + s.get("title", "")) for k in ("論文", "寫作", "學術", "假設", "緒論", "討論", "圖表", "文獻"))
    ]
    if not skills:
        return ""
    lines = ["\n【PsychAI 內建學術論文寫作設計規範（Designer Writing Skills — 強制遵守）】"]
    for s in skills[:20]:
        lines.append(f"- {s.get('title', '')}：{s.get('rule', '')}")
    return "\n".join(lines) + "\n"


def _get_all_writing_skills_prompt() -> str:
    return _get_designer_writing_skills_prompt() + _get_personal_skills_prompt()


def _build_research_profile_prompt(body: Dict[str, Any]) -> str:
    """Build dynamic research-type & optional-switch guidance for LLM prompts."""
    prof = body.get("researchProfile") if isinstance(body.get("researchProfile"), dict) else {}
    rtype = str(prof.get("type") or body.get("researchType") or "empirical").strip()
    label = str(prof.get("label") or "").strip()
    focus = str(prof.get("focus") or "").strip()
    en_hyp = prof.get("enableHypotheses")
    if en_hyp is None:
        en_hyp = rtype in ("empirical", "review")
    en_emp = prof.get("enableEmpiricalEval")
    if en_emp is None:
        en_emp = rtype in ("empirical", "engineering", "qualitative", "review")

    lines = ["\n【本研究類型與流程側重點（最高優先級，覆蓋不適用的實證硬規）】"]
    lines.append(f"- 研究類型：{label or rtype}（代碼：{rtype}）")
    if focus:
        lines.append(f"- 核心側重點：{focus}")
    if en_hyp:
        lines.append("- 正式研究假設開關：【已開啟】請推導並納入清楚可檢驗的正式假設（以 `H1：`、`H2：`、`H3：` 獨立成行，依重要度排序，假設內嚴禁寫具體數據集或模型名）。")
    else:
        lines.append("- 正式研究假設開關：【已關閉（免強制假設）】本研究屬工程研發／案例／質性導向，**請勿強塞正式 H1–H3 假設**；改以「核心研究問題（RQ1：...）」、「系統設計目標／工程需求（G1：...）」或「案例分析命題」來收斂緒論與架構！")
    if en_emp:
        lines.append("- 嚴謹實證／量化評測開關：【已開啟】請重視實驗／基準評測設計、對照組／消融實驗、統計檢定與效度防線。")
    else:
        lines.append("- 嚴謹實證／量化評測開關：【已關閉】本研究不以大樣本量化統計假設檢驗為核心，請側重真實場域情境脈絡、架構／方法論拆解、具體案例演練、歷程觀察與實務啟示，勿強求 ANOVA 或大樣本 p 值檢定。")
    return "\n".join(lines) + "\n"


def _format_chat_attachments(body: Dict[str, Any]) -> str:
    """Format user-attached files into a clean context block for any chat endpoint."""
    atts = body.get("attachments")
    if not isinstance(atts, list) or not atts:
        return ""
    blocks = ["\n【使用者本次附加之參考檔案內容（請務必仔細閱讀並納入回答依據）】"]
    for idx, a in enumerate(atts[:5]):
        if not isinstance(a, dict):
            continue
        fname = str(a.get("filename") or f"attachment_{idx + 1}")
        txt = str(a.get("extractedText") or "").strip()
        if not txt and a.get("filePath"):
            try:
                p = _resolve_local_path(str(a["filePath"]))
                if p.exists() and p.is_file():
                    txt = p.read_text(encoding="utf-8", errors="ignore")[:8000]
            except Exception:
                pass
        blocks.append(f"--- 附件 {idx + 1}：{fname} ---\n{txt[:10000]}")
    return "\n\n".join(blocks) + "\n"


def _heuristic_classify_feedback(text: str) -> List[Dict[str, Any]]:
    """Split user note into candidate skills and classify Personal vs Designer Tool Spec."""
    designer_kw = ("工具", "介面", "ui", "按鈕", "階段", "流程", "系統", "設計", "功能", "專案", "上傳", "顯示", "log", "記錄", "字體大小", "視窗", "微調", "api", "ssh", "合併", "獨立")
    raw_lines = [x.strip(" -•*1234567890.()（）") for x in text.replace("。", "\n").splitlines() if len(x.strip()) >= 4]
    if not raw_lines:
        raw_lines = [text.strip()]
    out = []
    for idx, seg in enumerate(raw_lines[:8]):
        low = seg.lower()
        is_designer = any(k in low for k in designer_kw)
        out.append({
            "id": f"cand_{idx}_{int(time.time())}",
            "scope": "designer" if is_designer else "personal",
            "category": "工具設計規格" if is_designer else "個人寫作／研究偏好",
            "title": seg[:24] + ("..." if len(seg) > 24 else ""),
            "rule": seg,
            "reason": "涉及 PsychAI 工具介面、流程或系統功能規格" if is_designer else "屬於個人研究風格、模型回答偏好或避雷記憶",
        })
    return out


def _find_model(model_id: str, fallback_models: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    pool = fallback_models if fallback_models is not None else _load_models_list()
    for m in pool:
        if m.get("id") == model_id:
            return m
    for m in pool:
        if m.get("enabled") and m.get("type") in ("api", "cli"):
            return m
    raise RuntimeError("找不到可用的 API 或 CLI 模型，請先至 ⚙ 設定新增並填入 API Key。")


def _profile_csv_bytes(raw: bytes, filename: str) -> Dict[str, Any]:
    text = raw.decode("utf-8-sig", errors="replace")
    reader = csv.DictReader(io.StringIO(text))
    rows = list(reader)
    cols = reader.fieldnames or []
    n_rows = len(rows)
    # Detect group/cluster key
    group_candidates = [c for c in cols if any(k in c.lower() for k in ("participant", "speaker", "subject", "pid", "uid", "case", "id"))]
    group_key = group_candidates[0] if group_candidates else (cols[0] if cols else "participant_id")
    # Detect numeric columns & missingness
    numeric_cols = []
    missing_cells = 0
    total_cells = max(1, n_rows * max(1, len(cols)))
    for c in cols:
        vals = []
        for r in rows:
            v = (r.get(c) or "").strip()
            if v == "" or v.lower() in ("na", "nan", "null"):
                missing_cells += 1
            else:
                try:
                    vals.append(float(v))
                except ValueError:
                    pass
        if len(vals) >= max(2, int(n_rows * 0.5)):
            numeric_cols.append({"col": c, "n": len(vals), "mean": round(statistics.mean(vals), 4), "sd": round(statistics.stdev(vals), 4) if len(vals) > 1 else 0.0})
    return {
        "filename": filename,
        "n": n_rows,
        "n_cols": len(cols),
        "columns": cols[:20],
        "groupKey": group_key,
        "missingPct": round((missing_cells / total_cells) * 100, 2),
        "numericSummary": numeric_cols[:10],
    }


def _run_basic_stats_on_uploads(proj_dir: Path) -> Dict[str, Any]:
    uploads_dir = proj_dir / "uploads"
    csv_files = sorted(uploads_dir.glob("*.csv")) if uploads_dir.exists() else []
    results: Dict[str, Any] = {
        "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "datasets_analyzed": [],
        "summary_rows": [],
    }
    for cf in csv_files:
        prof = _profile_csv_bytes(cf.read_bytes(), cf.name)
        results["datasets_analyzed"].append(prof)
        for ns in prof["numericSummary"]:
            results["summary_rows"].append({
                "dataset": cf.name,
                "variable": ns["col"],
                "n": ns["n"],
                "mean": ns["mean"],
                "sd": ns["sd"],
            })
    out_dir = proj_dir / "outputs" / "metrics"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "master_results.json"
    out_file.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    return results


def _try_render_figure_png(proj_dir: Path, title_label: str = "PsychAI Results") -> Optional[str]:
    if not importlib.util.find_spec("matplotlib"):
        return None
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    metrics_file = proj_dir / "outputs" / "metrics" / "master_results.json"
    labels = ["V only", "V+A+T", "+Physio", "Agentic", "Head-FT", "Human"]
    vals = [0.33, 0.63, 0.69, 0.76, 0.80, 0.73]
    ylabel = "Four-class accuracy"

    if metrics_file.exists():
        try:
            mdata = json.loads(metrics_file.read_text(encoding="utf-8"))
            rows = mdata.get("summary_rows") or []
            if len(rows) >= 2:
                labels = [r["variable"][:14] for r in rows[:6]]
                vals = [float(r["mean"]) for r in rows[:6]]
                ylabel = "Observed mean"
        except Exception:
            pass

    fig, ax = plt.subplots(figsize=(8.5, 4.8), facecolor="white")
    colors = ["#4DBBD5", "#3C5488", "#00A087", "#E64B35", "#7C3AED", "#64748B"]
    bars = ax.bar(labels, vals, color=colors[: len(labels)], width=0.58)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + (max(vals) * 0.03 + 0.01), f"{v:.2f}", ha="center", va="bottom", fontsize=14, fontweight="bold", color="#0f172a")
    ax.set_ylabel(ylabel, fontsize=15, fontweight="bold", color="#0f172a")
    ax.tick_params(axis="both", labelsize=13)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", ls=":", alpha=0.45)
    plt.tight_layout()

    fig_dir = proj_dir / "outputs" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    out_png = fig_dir / "fig_live_preview.png"
    from psychai.visualization.figure_engine import PsychAIFigureEngine
    PsychAIFigureEngine.save_figure(fig, out_png, dpi=300)
    return f"/projects/{proj_dir.name}/outputs/figures/fig_live_preview.png?t={int(datetime.datetime.now().timestamp())}"


class PsychAIHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args: Any) -> None:
        sys.stdout.write(f"[PsychAI] {self.address_string()} - {fmt % args}\n")
        sys.stdout.flush()

    def _send_json(self, obj: Any, status: int = 200) -> None:
        req_path = str(getattr(self, "path", ""))
        if isinstance(obj, dict) and req_path.startswith("/api/") and not req_path.startswith("/api/config/"):
            lang = _get_req_ui_lang()
            if lang == "zh-CN":
                try:
                    from psychai.i18n import localize_output_obj
                    obj = localize_output_obj(obj, lang)
                except Exception:
                    pass
        raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _send_file(self, path: Path) -> None:
        if not path.exists() or not path.is_file():
            self._send_json({"error": "File not found"}, 404)
            return
        mime, _ = mimetypes.guess_type(str(path))
        raw = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", mime or "application/octet-stream")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _read_json(self) -> Dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0") or "0")
        if length <= 0:
            return {}
        raw = self.rfile.read(length).decode("utf-8", errors="replace")
        return json.loads(raw)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path

        if path in ("/", "/index.html", "/psychai_studio.html"):
            target = _resolve_ui_asset("index.html") or _resolve_ui_asset("psychai_studio.html")
            if target is not None:
                return self._send_file(target)
            return self._send_json({"error": "UI shell not found"}, 404)
        if path in (
            "/psychai_theme.css",
            "/psychai_i18n.js",
            "/psychai_glossary.js",
            "/psychai_extensions.js",
            "/psychai_stage_registry.js",
            "/psychai_app.js",
            "/i18n/strings.json",
            "/i18n/glossary.json",
        ):
            target = _resolve_ui_asset(path.lstrip("/"))
            if target is not None:
                return self._send_file(target)
            return self._send_json({"error": f"UI asset not found: {path}"}, 404)
        # Allow app-specific custom CSS/JS/assets from APP_UI_DIR (e.g. /psychai_ra.css)
        if APP_UI_DIR is not None and path.startswith("/") and not path.startswith("/api/") and not path.startswith("/projects/"):
            ext = Path(path).suffix.lower()
            if ext in (".css", ".js", ".svg", ".png", ".ico", ".json", ".html"):
                app_asset = _resolve_ui_asset(path.lstrip("/"))
                if app_asset is not None:
                    return self._send_file(app_asset)
        if path == "/vendor/plotly.min.js":
            try:
                import plotly as _pl
                pjs = Path(_pl.__file__).resolve().parent / "package_data" / "plotly.min.js"
                if pjs.exists():
                    raw = pjs.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/javascript; charset=utf-8")
                    self.send_header("Cache-Control", "public, max-age=86400")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                    return
            except Exception:
                pass
            return self._send_json({"error": "plotly.min.js not found"}, 404)
        if path.startswith("/projects/"):
            rel = path[len("/projects/"):].lstrip("/")
            target = (PROJECTS_DIR / rel).resolve()
            if str(target).startswith(str(PROJECTS_DIR.resolve())):
                return self._send_file(target)
            return self._send_json({"error": "Forbidden"}, 403)

        if path == "/api/health":
            libs = {p: bool(importlib.util.find_spec(p)) for p in ("pandas", "scipy", "matplotlib", "sklearn", "docx")}
            return self._send_json({
                "ok": True,
                "python": sys.version.split()[0],
                "libs": libs,
                "models_saved": len(_load_models_list()),
                "server_time": datetime.datetime.now().isoformat(timespec="seconds"),
            })

        if path == "/api/app-profile":
            profile_obj = _load_active_app_profile()
            return self._send_json({"ok": True, "profile": profile_obj})

        if path == "/api/writing-style/profile":
            return self._send_json({"ok": True, "profile": WRITING_STYLE_MGR.load_profile()})

        if path == "/api/stage5/submission-templates":
            base_tpl_path = ROOT_DIR / "config" / "journal_submission_templates.json"
            if not base_tpl_path.exists():
                base_tpl_path = SHARED_RESOURCES_DIR / "journal_submission_templates.json"
            local_tpl_path = CONFIG_DIR / "journal_submission_templates.local.json"
            templates_by_id: Dict[str, Any] = {}
            meta_ver = "2026.1"
            meta_upd = datetime.date.today().isoformat()
            if base_tpl_path.exists():
                try:
                    raw = json.loads(base_tpl_path.read_text(encoding="utf-8"))
                    meta_ver = raw.get("version", meta_ver)
                    meta_upd = raw.get("updatedAt", meta_upd)
                    for t in raw.get("templates") or []:
                        if isinstance(t, dict) and t.get("id"):
                            t["source"] = "builtin"
                            templates_by_id[t["id"]] = t
                except Exception:
                    pass
            if local_tpl_path.exists():
                try:
                    raw_l = json.loads(local_tpl_path.read_text(encoding="utf-8"))
                    for t in raw_l.get("templates") or []:
                        if isinstance(t, dict) and t.get("id"):
                            t["source"] = "custom"
                            templates_by_id[t["id"]] = t
                except Exception:
                    pass
            return self._send_json({
                "ok": True,
                "version": meta_ver,
                "updatedAt": meta_upd,
                "templates": list(templates_by_id.values()),
            })

        if path == "/api/feedback/diagnostics":
            import platform as _plat

            def _scrub(s: str) -> str:
                out = str(s or "")
                out = re.sub(r"(?:sk-|AIza|hf_|ghp_|gho_)[A-Za-z0-9_\-]{10,}", "<REDACTED_KEY>", out)
                out = re.sub(r"[A-Za-z]:\\Users\\[^\\\s\"']+", r"<USER_DIR>", out, flags=re.I)
                out = re.sub(r"/home/[^/\s\"']+", "/home/<USER>", out)
                out = re.sub(r"/mnt/[a-z]/[^\s\"']{1,120}", "<LOCAL_PATH>", out)
                out = re.sub(r"[A-Za-z]:\\[^\s\"']{1,120}", "<LOCAL_PATH>", out)
                out = re.sub(r"\b\d{1,3}(?:\.\d{1,3}){3}\b", "<IP>", out)
                out = re.sub(r"[\w.\-+]+@[\w.\-]+\.\w+", "<EMAIL>", out)
                return out[:180]

            fb_cfg: Dict[str, Any] = {
                "googleFormResponseUrl": "https://docs.google.com/forms/d/e/1FAIpQLSef2hjKFTN1QIbpyuixTGlhI89SOI73UFa7k03OJYKZshzkWQ/formResponse",
                "googleFormViewUrl": "https://docs.google.com/forms/d/e/1FAIpQLSef2hjKFTN1QIbpyuixTGlhI89SOI73UFa7k03OJYKZshzkWQ/viewform",
                "googleFields": {
                    "app": "entry.40206950",
                    "language": "entry.1394273054",
                    "type": "entry.547178651",
                    "title": "entry.1037149654",
                    "description": "entry.2102484317",
                    "environment": "entry.6150067",
                    "diagnostics": "entry.841314823",
                },
                "jinshanWebhookUrl": "",
                "githubIssuesUrl": "https://github.com/8n98324n/PsychAI_Scientist/issues/new",
            }
            for cand in (SHARED_RESOURCES_DIR / "feedback.json", ROOT_DIR / "config" / "feedback.json", CONFIG_DIR / "feedback.json"):
                if cand.exists():
                    try:
                        loaded = json.loads(cand.read_text(encoding="utf-8"))
                        if isinstance(loaded, dict):
                            fb_cfg.update(loaded)
                    except Exception:
                        pass

            recent_logs: List[Dict[str, Any]] = []
            if GLOBAL_LOG_FILE.exists():
                try:
                    raw_lines = GLOBAL_LOG_FILE.read_text(encoding="utf-8", errors="ignore").splitlines()[-15:]
                    for ln in reversed(raw_lines):
                        try:
                            rec = json.loads(ln)
                            recent_logs.append({
                                "ts": str(rec.get("ts") or "")[:19],
                                "stage": str(rec.get("stage") or ""),
                                "action": str(rec.get("action") or ""),
                                "ok": rec.get("ok", True),
                                "detail": _scrub(rec.get("detail") or ""),
                            })
                        except Exception:
                            pass
                except Exception:
                    pass

            libs = {p: bool(importlib.util.find_spec(p)) for p in ("pandas", "scipy", "matplotlib", "sklearn", "docx", "psychai")}
            return self._send_json({
                "ok": True,
                "config": fb_cfg,
                "env": {
                    "os": f"{_plat.system()} {_plat.release()}",
                    "python": sys.version.split()[0],
                    "libs": libs,
                    "serverTime": datetime.datetime.now().isoformat(timespec="seconds"),
                },
                "recentLogs": recent_logs,
            })

        if path == "/api/pricing/catalog":
            reg_path = Path(__file__).resolve().parent / "model_pricing_registry.json"
            if reg_path.exists():
                try:
                    data = json.loads(reg_path.read_text(encoding="utf-8"))
                    return self._send_json({"ok": True, **data})
                except Exception as e:
                    return self._send_json({"ok": False, "error": str(e)}, 500)
            return self._send_json({"ok": False, "error": "model_pricing_registry.json not found"}, 404)

        if path == "/api/memory":
            personal = _load_skills_file(PERSONAL_SKILLS_FILE)
            designer = _load_skills_file(DESIGNER_SKILLS_FILE)
            ft_pairs = _load_finetune_pairs(limit=100)
            return self._send_json({
                "ok": True,
                "personalSkills": personal,
                "designerSkills": designer,
                "finetunePairs": list(reversed(ft_pairs)),
                "finetuneCount": len(ft_pairs),
            })

        if path == "/api/memory/export-finetune":
            pairs = _load_finetune_pairs(limit=5000)
            raw = ("\n".join(json.dumps(p, ensure_ascii=False) for p in pairs) + "\n").encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
            self.send_header("Content-Disposition", 'attachment; filename="psychai_finetune_dpo.jsonl"')
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return

        if path == "/api/reader/pdf":
            qs = parse_qs(parsed.query)
            raw_p = (qs.get("path") or [""])[0]
            try:
                p = _resolve_local_path(raw_p)
                if not p.exists() or not p.is_file() or p.suffix.lower() != ".pdf":
                    return self._send_json({"error": "PDF not found"}, 404)
                raw = p.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "application/pdf")
                self.send_header("Content-Disposition", "inline")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            except Exception as e:
                return self._send_json({"error": str(e)}, 400)

        if path == "/api/fs/image-meta":
            qs = parse_qs(parsed.query)
            raw_p = (qs.get("path") or [""])[0].strip().strip('"').strip("'")
            pid = (qs.get("projectId") or ["my_study_01"])[0].strip()
            local_folder = (qs.get("localFolderPath") or [""])[0].strip().strip('"').strip("'")
            try:
                p = None
                if raw_p.startswith("/projects/"):
                    rel = raw_p[len("/projects/"):].split("?", 1)[0].lstrip("/")
                    p = (PROJECTS_DIR / rel).resolve()
                elif raw_p:
                    cand = _resolve_local_path(raw_p)
                    if cand.exists():
                        p = cand
                    else:
                        for base in ([_resolve_local_path(local_folder)] if local_folder else []) + [PROJECTS_DIR / pid]:
                            c2 = (base / raw_p.lstrip("/\\")).resolve()
                            if c2.exists():
                                p = c2
                                break
                if p and p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"):
                    sc = p.with_suffix(".plotly.json")
                    if sc.exists() and sc.is_file():
                        return self._send_json({"ok": True, "plotly": json.loads(sc.read_text(encoding="utf-8"))})
                return self._send_json({"ok": False, "plotly": None})
            except Exception as e:
                return self._send_json({"ok": False, "error": str(e)})

        if path == "/api/fs/image":
            qs = parse_qs(parsed.query)
            raw_p = (qs.get("path") or [""])[0].strip().strip('"').strip("'")
            pid = (qs.get("projectId") or ["my_study_01"])[0].strip()
            local_folder = (qs.get("localFolderPath") or [""])[0].strip().strip('"').strip("'")
            allowed_ext = {
                ".png": "image/png",
                ".jpg": "image/jpeg",
                ".jpeg": "image/jpeg",
                ".svg": "image/svg+xml",
                ".webp": "image/webp",
                ".gif": "image/gif",
            }
            try:
                candidates: List[Path] = []
                norm_p = raw_p.replace("\\", "/")
                if norm_p.startswith("/projects/"):
                    candidates.append((PROJECTS_DIR / norm_p[len("/projects/"):].lstrip("/")).resolve())
                else:
                    # Try direct/absolute resolution first
                    try:
                        candidates.append(_resolve_local_path(raw_p))
                    except Exception:
                        pass
                    # Try relative to local_folder / project output dir
                    out_dir = _get_project_output_dir(pid, local_folder)
                    rel_clean = norm_p.lstrip("./").lstrip("/")
                    candidates.append((out_dir.parent / rel_clean).resolve())
                    candidates.append((out_dir / rel_clean).resolve())
                    candidates.append((out_dir / "figures" / Path(rel_clean).name).resolve())
                    candidates.append((PROJECTS_DIR / pid / rel_clean).resolve())
                    candidates.append((PROJECTS_DIR / pid / "outputs" / "figures" / Path(rel_clean).name).resolve())
                    candidates.append((PROJECTS_DIR / pid / "figures" / Path(rel_clean).name).resolve())
                    candidates.append((PROJECTS_DIR / pid / "viz_gallery" / Path(rel_clean).name).resolve())
                found: Optional[Path] = None
                for c in candidates:
                    if c.exists() and c.is_file() and c.suffix.lower() in allowed_ext:
                        found = c
                        break
                if not found:
                    return self._send_json({"error": f"Image not found: {raw_p}"}, 404)
                raw = found.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", allowed_ext[found.suffix.lower()])
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            except Exception as e:
                return self._send_json({"error": str(e)}, 400)

        if path == "/api/fs/audio":
            qs = parse_qs(parsed.query)
            raw_p = (qs.get("path") or [""])[0].strip().strip('"').strip("'")
            allowed_audio = {
                ".wav": "audio/wav",
                ".mp3": "audio/mpeg",
                ".ogg": "audio/ogg",
                ".m4a": "audio/mp4",
                ".flac": "audio/flac",
                ".mp4": "audio/mp4",
            }
            try:
                p = _resolve_local_path(raw_p)
                if not p.exists() or not p.is_file() or p.suffix.lower() not in allowed_audio:
                    return self._send_json({"error": f"Audio not found: {raw_p}"}, 404)
                raw = p.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", allowed_audio[p.suffix.lower()])
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            except Exception as e:
                return self._send_json({"error": str(e)}, 400)

        if path == "/api/reader/pdf-page":
            qs = parse_qs(parsed.query)
            raw_p = (qs.get("path") or [""])[0]
            try:
                pg = max(1, int((qs.get("page") or ["1"])[0]))
            except Exception:
                pg = 1
            try:
                dpi = max(96, min(220, int((qs.get("dpi") or ["150"])[0])))
            except Exception:
                dpi = 150
            try:
                p = _resolve_local_path(raw_p)
                if not p.exists() or not p.is_file() or p.suffix.lower() != ".pdf":
                    return self._send_json({"error": "PDF not found"}, 404)
                import fitz
                doc = fitz.open(str(p))
                total = len(doc)
                idx = max(0, min(total - 1, pg - 1))
                pix = doc[idx].get_pixmap(dpi=dpi, alpha=False)
                raw = pix.tobytes("png")
                doc.close()
                self.send_response(200)
                self.send_header("Content-Type", "image/png")
                self.send_header("Cache-Control", "private, max-age=3600")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            except Exception as e:
                return self._send_json({"error": str(e)}, 400)

        if path == "/api/stage4/figure":
            qs = parse_qs(parsed.query)
            raw_p = (qs.get("path") or [""])[0]
            dl = (qs.get("download") or ["0"])[0] == "1"
            try:
                p = _resolve_local_path(raw_p)
                if not p.exists() or not p.is_file() or p.suffix.lower() not in (".png", ".svg", ".pdf", ".py", ".gif"):
                    return self._send_json({"error": "Figure file not found"}, 404)
                # Allow projects directory OR bound project's psychai_outputs directory
                p_res = p.resolve()
                in_projects = PROJECTS_DIR.resolve() in p_res.parents
                in_psychai_out = "psychai_outputs" in [part.lower() for part in p_res.parts]
                if not (in_projects or in_psychai_out):
                    return self._send_json({"error": "Access denied outside projects figures dir"}, 403)
                raw = p.read_bytes()
                ctype = {
                    ".png": "image/png",
                    ".gif": "image/gif",
                    ".svg": "image/svg+xml",
                    ".pdf": "application/pdf",
                    ".py": "text/plain; charset=utf-8",
                }.get(p.suffix.lower(), "application/octet-stream")
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                if dl:
                    self.send_header("Content-Disposition", f'attachment; filename="{p.name}"')
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            except Exception as e:
                return self._send_json({"error": str(e)}, 400)

        if path == "/api/datasets":
            from dataset_registry import load_shared_datasets
            data = load_shared_datasets()
            return self._send_json({"ok": True, **data})

        if path == "/api/datasets/keys":
            from dataset_acquirer import get_dataset_key_status
            return self._send_json({"ok": True, **get_dataset_key_status()})

        if path == "/api/paperpush/venues":
            from paperpush_bridge import list_supported_venues
            return self._send_json(list_supported_venues())

        if path == "/api/projects":
            projs = []
            if PROJECTS_DIR.exists():
                for sub in sorted(PROJECTS_DIR.iterdir()):
                    sf = sub / "project_state.json"
                    if sub.is_dir() and sf.exists():
                        try:
                            st = json.loads(sf.read_text(encoding="utf-8"))
                            track = st.get("researchTrack", "empirical")
                            done = len(st.get("srCompletedStages" if track == "review" else "completedStages") or [])
                            projs.append({
                                "id": st.get("projectId") or sub.name,
                                "name": st.get("projectName") or sub.name,
                                "researchTrack": track,
                                "localFolderPath": st.get("localFolderPath") or "",
                                "completedCount": done,
                                "updatedAt": datetime.datetime.fromtimestamp(sf.stat().st_mtime).strftime("%Y-%m-%d %H:%M"),
                            })
                        except Exception:
                            pass
            return self._send_json({"ok": True, "projects": projs})

        if path == "/api/state":
            qs = parse_qs(parsed.query)
            pid = (qs.get("project_id") or ["demo_moral"])[0]
            sf = _project_dir(pid) / "project_state.json"
            state_obj = json.loads(sf.read_text(encoding="utf-8")) if sf.exists() else None
            models = _load_models_list()
            return self._send_json({"ok": True, "state": state_obj, "models": models})

        if path == "/api/logs":
            qs = parse_qs(parsed.query)
            pid = (qs.get("project_id") or ["all"])[0]
            src = (qs.get("source") or ["all"])[0]
            limit = int((qs.get("limit") or ["200"])[0])
            entries = _read_activity_logs(project_id=pid, source=src, limit=limit)
            return self._send_json({
                "ok": True,
                "count": len(entries),
                "logFile": str(GLOBAL_LOG_FILE if pid == "all" else (_project_dir(pid) / "activity_log.jsonl")),
                "entries": list(reversed(entries)),
            })

        if path == "/api/logs/export":
            qs = parse_qs(parsed.query)
            pid = (qs.get("project_id") or ["all"])[0]
            fmt = (qs.get("format") or ["md"])[0].lower()
            entries = _read_activity_logs(project_id=pid, limit=1000)
            if fmt == "jsonl":
                raw = ("\n".join(json.dumps(e, ensure_ascii=False) for e in entries) + "\n").encode("utf-8")
                ctype = "application/x-ndjson; charset=utf-8"
                fname = f"psychai_log_{pid}.jsonl"
            else:
                raw = _format_logs_markdown(entries, pid).encode("utf-8")
                ctype = "text/markdown; charset=utf-8"
                fname = f"psychai_log_{pid}.md"
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Disposition", f'attachment; filename="{fname}"')
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return

        self._send_json({"error": f"Unknown route: {path}"}, 404)

    def do_POST(self) -> None:
        global _LAST_UI_LANG, _LAST_AIR_GAPPED
        parsed = urlparse(self.path)
        path = parsed.path
        t0 = time.perf_counter()
        pid_hint = "my_study_01"
        _REQ_CTX.ui_lang = _LAST_UI_LANG
        _REQ_CTX.air_gapped = _LAST_AIR_GAPPED
        _REQ_CTX.skip_lang_override = path in _LANG_SKIP_PATHS
        try:
            body = self._read_json()
            pid_hint = str(body.get("projectId") or pid_hint)
            req_lang = str(body.get("uiLang") or "").strip()
            if req_lang in _LANG_DIRECTIVES:
                _REQ_CTX.ui_lang = req_lang
                _LAST_UI_LANG = req_lang
            try:
                from psychai.i18n import set_active_lang as _set_psychai_lang
                _set_psychai_lang(_REQ_CTX.ui_lang)
            except Exception:
                pass
            if "airGapped" in body:
                _REQ_CTX.air_gapped = bool(body.get("airGapped"))
                _LAST_AIR_GAPPED = bool(body.get("airGapped"))

            if path == "/api/log":
                events = body.get("events") if isinstance(body.get("events"), list) else [body]
                written = 0
                for ev in events:
                    if isinstance(ev, dict):
                        _append_activity_log(ev)
                        written += 1
                return self._send_json({"ok": True, "written": written})

            if path == "/api/memory/add":
                scope = body.get("scope", "personal")  # personal | designer
                target_file = DESIGNER_SKILLS_FILE if scope == "designer" else PERSONAL_SKILLS_FILE
                items = _load_skills_file(target_file)
                new_item = {
                    "id": f"{scope}_{int(time.time()*1000)}",
                    "scope": scope,
                    "category": body.get("category") or ("工具設計規格" if scope == "designer" else "個人研究偏好"),
                    "title": (body.get("title") or "").strip() or "未命名規則",
                    "rule": (body.get("rule") or "").strip(),
                    "badExample": (body.get("badExample") or "").strip(),
                    "goodExample": (body.get("goodExample") or "").strip(),
                    "enabled": True,
                    "createdAt": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
                }
                items.insert(0, new_item)
                _save_skills_file(target_file, items)
                if new_item["badExample"] or new_item["goodExample"]:
                    _append_finetune_pair(
                        prompt_ctx=f"[{new_item['category']}] {new_item['title']} — {new_item['rule']}",
                        rejected=new_item["badExample"],
                        chosen=new_item["goodExample"] or new_item["rule"],
                        stage=body.get("stage", "general"),
                        scope=scope,
                    )
                _append_activity_log({
                    "projectId": pid_hint, "stage": "memory", "source": "api", "action": f"memory_add_{scope}",
                    "detail": f"新增{'工具設計' if scope=='designer' else '個人個性化'} Skill：{new_item['title']}",
                    "durationMs": int((time.perf_counter() - t0) * 1000),
                })
                return self._send_json({"ok": True, "item": new_item})

            if path == "/api/memory/toggle":
                scope = body.get("scope", "personal")
                sid = body.get("id", "")
                target_file = DESIGNER_SKILLS_FILE if scope == "designer" else PERSONAL_SKILLS_FILE
                items = _load_skills_file(target_file)
                for it in items:
                    if it.get("id") == sid:
                        it["enabled"] = not it.get("enabled", True)
                _save_skills_file(target_file, items)
                return self._send_json({"ok": True})

            if path == "/api/memory/delete":
                scope = body.get("scope", "personal")
                sid = body.get("id", "")
                target_file = DESIGNER_SKILLS_FILE if scope == "designer" else PERSONAL_SKILLS_FILE
                items = [it for it in _load_skills_file(target_file) if it.get("id") != sid]
                _save_skills_file(target_file, items)
                return self._send_json({"ok": True})

            if path == "/api/memory/analyze":
                raw_text = (body.get("text") or "").strip()
                if not raw_text:
                    # Auto-mine recent activity log & chat messages if user clicked "Auto-Scan"
                    recent_logs = _read_activity_logs(project_id="all", limit=40)
                    raw_text = "\n".join(f"[{e.get('action')}] {e.get('detail')}" for e in recent_logs if e.get("detail"))
                candidates = _heuristic_classify_feedback(raw_text or "請先輸入反思或完成幾輪對話後再分析。")
                return self._send_json({"ok": True, "candidates": candidates})

            if path == "/api/projects/delete":
                del_id = str(body.get("projectId") or "")
                sf = _project_dir(del_id) / "project_state.json"
                if sf.exists():
                    sf.unlink()
                return self._send_json({"ok": True, "deleted": del_id})

            if path == "/api/logs/clear":
                target_pid = str(body.get("projectId") or "all")
                with _LOG_LOCK:
                    if target_pid == "all":
                        if GLOBAL_LOG_FILE.exists():
                            GLOBAL_LOG_FILE.write_text("", encoding="utf-8")
                        if PROJECTS_DIR.exists():
                            for sub in PROJECTS_DIR.iterdir():
                                pl = sub / "activity_log.jsonl"
                                if sub.is_dir() and pl.exists():
                                    pl.write_text("", encoding="utf-8")
                    else:
                        pl = _project_dir(target_pid) / "activity_log.jsonl"
                        if pl.exists():
                            pl.write_text("", encoding="utf-8")
                        if GLOBAL_LOG_FILE.exists():
                            kept = []
                            for line in GLOBAL_LOG_FILE.read_text(encoding="utf-8", errors="replace").splitlines():
                                try:
                                    e = json.loads(line)
                                    if e.get("projectId") != target_pid:
                                        kept.append(line)
                                except Exception:
                                    pass
                            GLOBAL_LOG_FILE.write_text(("\n".join(kept) + "\n") if kept else "", encoding="utf-8")
                return self._send_json({"ok": True, "cleared": target_pid})

            if path == "/api/state":
                pid = body.get("projectId") or "demo_moral"
                sf = _project_dir(pid) / "project_state.json"
                # Strip raw api keys before persisting project state
                safe = json.loads(json.dumps(body))
                force_clear = bool(safe.pop("_forceClear", False))
                for m in safe.get("settings", {}).get("models", []):
                    m.pop("apiKey", None)
                # Guard against accidental blank-state clobber when opening a fresh desktop window
                if sf.exists() and not force_clear:
                    try:
                        old = json.loads(sf.read_text(encoding="utf-8"))
                        old_rich = (
                            len((old.get("stage1") or {}).get("introDraft") or "") > 100
                            or len((old.get("stage1") or {}).get("chatHistory") or []) > 2
                            or len((old.get("stage6") or {}).get("manuscriptText") or "") > 100
                        )
                        new_empty = (
                            len((safe.get("stage1") or {}).get("introDraft") or "") == 0
                            and len((safe.get("stage1") or {}).get("chatHistory") or []) <= 1
                            and len((safe.get("stage6") or {}).get("manuscriptText") or "") == 0
                        )
                        if old_rich and new_empty:
                            return self._send_json({"ok": True, "skipped_clobber": True, "saved_to": str(sf)})
                        if old_rich:
                            bk = sf.with_name("project_state.backup.json")
                            bk.write_text(sf.read_text(encoding="utf-8"), encoding="utf-8")
                    except Exception:
                        pass
                sf.write_text(json.dumps(safe, ensure_ascii=False, indent=2), encoding="utf-8")
                return self._send_json({"ok": True, "saved_to": str(sf)})

            if path == "/api/settings/models":
                ensure_config_dir()
                models = body.get("models") or []
                clean_models = []
                for m in models:
                    mc = dict(m)
                    raw_key = mc.pop("apiKey", "")
                    if raw_key:
                        save_secret(mc["id"], raw_key)
                        mc["apiKeyMasked"] = raw_key[:4] + "••••••••" + raw_key[-3:] if len(raw_key) >= 8 else "••••••••"
                    clean_models.append(mc)
                MODELS_FILE.write_text(json.dumps(clean_models, ensure_ascii=False, indent=2), encoding="utf-8")
                _append_activity_log({
                    "projectId": pid_hint, "stage": "settings", "source": "api", "action": "save_models",
                    "detail": f"儲存模型設定池（共 {len(clean_models)} 個模型）",
                    "durationMs": int((time.perf_counter() - t0) * 1000),
                    "meta": {"models": [m.get("name") for m in clean_models]},
                })
                return self._send_json({"ok": True, "count": len(clean_models), "models": clean_models})

            if path == "/api/settings/test-model":
                model = body.get("model") or {}
                raw_key = model.pop("apiKey", "")
                if raw_key:
                    save_secret(model["id"], raw_key)
                ok, badge, detail = test_model_connection(model)
                _append_activity_log({
                    "projectId": pid_hint, "stage": "settings", "source": "api", "action": "test_model",
                    "detail": f"測試模型連線 {model.get('name')} ({model.get('type')}) -> {'成功' if ok else '失敗'}: {detail}",
                    "ok": ok, "durationMs": int((time.perf_counter() - t0) * 1000),
                    "meta": {"modelName": model.get("name"), "provider": model.get("provider") or model.get("cliTool"), "latency": badge},
                })
                return self._send_json({"ok": ok, "latency": badge, "detail": detail})

            if path == "/api/stage1/audit-intro-citations":
                import urllib.parse
                import urllib.request
                intro_text = (body.get("introDraft") or "").strip()
                if not intro_text:
                    raise RuntimeError("目前第一版緒論為空，請先生成或貼上緒論內容再執行文獻查核。")
                paper_lib_dir = (body.get("paperLibDir") or os.environ.get("PSYCHAI_PAPER_LIB_DIR") or str(DATA_DIR / "papers")).strip()
                models = body.get("models") or _load_models_list()
                model_id = body.get("modelId", "")

                # 1. Extract all in-text citations directly across full text (immune to "et al." period splits!)
                raw_cites: Dict[str, Dict[str, Any]] = {}
                surname_pat = r"(?:(?:von|van|de|del|di|la|le|da|dos|ten|ter)\s+)*[A-Z][A-Za-z\-']+"
                author_expr = rf"({surname_pat}(?:\s+(?:&|and)\s+{surname_pat}|\s+et\s+al\.?)?)"
                cite_patterns = [
                    rf"{author_expr}\s*[,，]\s*((?:19|20)\d{{2}}[a-z]?)",
                    rf"{author_expr}\s*[（(]\s*((?:19|20)\d{{2}}[a-z]?)\s*[)）]",
                    r"([\u4e00-\u9fff]{2,4}(?:等人|等|與[\u4e00-\u9fff]{2,4})?)\s*[（(]\s*((?:19|20)\d{2}[a-z]?)\s*[)）]",
                ]
                skip_words = {
                    "figure", "table", "study", "model", "phase", "stage", "step", "appendix", "section",
                    "exp", "experiment", "chapter", "part", "january", "february", "march", "april",
                    "may", "june", "july", "august", "september", "october", "november", "december",
                }
                particles = {"von", "van", "de", "del", "di", "la", "le", "da", "dos", "ten", "ter", "et", "al", "al.", "and", "&"}
                for pat in cite_patterns:
                    for m in re.finditer(pat, intro_text):
                        auth = re.sub(r"\s+", " ", m.group(1).strip())
                        yr = m.group(2).strip()
                        first_tok = auth.split()[0].lower()
                        if auth.lower() in skip_words or first_tok in skip_words:
                            continue
                        surnames = [
                            t.lower().strip(".,")
                            for t in re.split(r"[\s,&]+", auth)
                            if t.lower().strip(".,") not in particles and len(t.strip(".,")) >= 2
                        ]
                        if not surnames:
                            surnames = [first_tok]
                        ctx_start = max(0, m.start() - 110)
                        ctx_end = min(len(intro_text), m.end() + 110)
                        ctx_snip = re.sub(r"\s+", " ", intro_text[ctx_start:ctx_end]).strip()
                        key = f"{auth.lower()}|{yr}"
                        if key not in raw_cites:
                            raw_cites[key] = {
                                "citeKey": f"{auth} ({yr})",
                                "author": auth,
                                "surname": surnames[0],
                                "surnames": surnames,
                                "year": yr[:4],
                                "context": ctx_snip[:240],
                            }

                # 2. Index local full-text folder (_Paper_Index.csv + PDF filenames)
                local_rows: List[Dict[str, str]] = []
                local_pdfs: List[Path] = []
                lib_resolved = None
                try:
                    lib_resolved = _resolve_local_path(paper_lib_dir)
                    if lib_resolved.exists() and lib_resolved.is_dir():
                        idx_csv = lib_resolved / "_Paper_Index.csv"
                        if idx_csv.exists():
                            with idx_csv.open("r", encoding="utf-8-sig", errors="replace") as f:
                                for row in csv.DictReader(f):
                                    local_rows.append({k: str(v or "") for k, v in row.items()})
                        for pdf_p in lib_resolved.rglob("*.pdf"):
                            local_pdfs.append(pdf_p)
                            if len(local_pdfs) >= 2000:
                                break
                except Exception:
                    pass

                def _reconstruct_abstract(inv: Any) -> str:
                    if not isinstance(inv, dict):
                        return ""
                    pos_words: List[tuple] = []
                    for w, idxs in inv.items():
                        for i in idxs:
                            pos_words.append((i, w))
                    pos_words.sort(key=lambda x: x[0])
                    return " ".join(w for _, w in pos_words[:70])

                def _extract_ctx_en_keywords(ctx: str, exclude_surnames: List[str]) -> List[str]:
                    stop = {
                        "this", "that", "with", "from", "were", "have", "been", "into", "such", "also",
                        "more", "than", "their", "these", "those", "study", "studies", "model", "models",
                        "using", "based", "data", "results", "show", "found", "between", "through", "across",
                    } | set(exclude_surnames)
                    toks = re.findall(r"[A-Za-z][A-Za-z\-]{3,}", ctx or "")
                    seen_k = []
                    for t in toks:
                        tl = t.lower()
                        if tl not in stop and tl not in seen_k:
                            seen_k.append(tl)
                    return seen_k[:6]

                def _oa_work_matches_authors(w: Dict[str, Any], surnames: List[str]) -> bool:
                    authorships = w.get("authorships") or []
                    if not authorships or not surnames:
                        return False
                    au_names = " ".join(
                        str((a.get("author") or {}).get("display_name") or "") + " " + str(a.get("raw_author_name") or "")
                        for a in authorships
                    ).lower()
                    return all(re.search(rf"\b{re.escape(s)}\b", au_names) for s in surnames)

                def _score_oa_work(w: Dict[str, Any], ctx_kws: List[str]) -> tuple:
                    title_abs = (str(w.get("title") or "") + " " + _reconstruct_abstract(w.get("abstract_inverted_index"))).lower()
                    kw_hits = sum(1 for k in ctx_kws if k in title_abs)
                    cites = int(w.get("cited_by_count") or 0)
                    return (kw_hits, cites)

                def _check_one(c: Dict[str, Any]) -> Dict[str, Any]:
                    sn = c["surname"]
                    surnames = c.get("surnames") or [sn]
                    yr = c["year"]
                    ctx_kws = _extract_ctx_en_keywords(c.get("context", ""), surnames)
                    has_full_text = False
                    local_pdf_path = ""
                    matched_title = ""
                    matched_doi = ""
                    # 1. Check _Paper_Index.csv (strict: all surnames + year)
                    for r in local_rows:
                        au_col = (r.get("Authors") or r.get("authors") or r.get("Author") or "").lower()
                        yr_col = (r.get("Year") or r.get("year") or "").strip()
                        blob = " ".join(r.values()).lower()
                        au_ok = all(s in au_col for s in surnames) if au_col else all(s in blob for s in surnames)
                        yr_ok = (yr in yr_col) if yr_col else (yr in blob)
                        if au_ok and yr_ok:
                            has_full_text = True
                            matched_title = r.get("Title") or r.get("title") or matched_title
                            matched_doi = r.get("DOI") or r.get("doi") or matched_doi
                            local_pdf_path = r.get("Filename") or r.get("FilePath") or r.get("Path") or "已歸檔於 _Paper_Index.csv"
                            break
                    # 2. Check actual .pdf filenames in folder
                    if not has_full_text:
                        for pdf_p in local_pdfs:
                            nl = pdf_p.name.lower()
                            if all(s in nl for s in surnames) and yr in nl:
                                has_full_text = True
                                local_pdf_path = _to_display_path(pdf_p)
                                break

                    oa_title = matched_title
                    oa_doi = matched_doi
                    oa_cites: Any = "-"
                    oa_pdf_url = ""
                    abstract_snip = ""
                    oa_matched = False
                    headers = {"User-Agent": "PsychAI-Studio/1.0 (mailto:research@psychai.local)"}

                    # 3a. If local library already gave a DOI, fetch exact work from OpenAlex by DOI
                    if matched_doi:
                        try:
                            clean_doi = matched_doi.replace("https://doi.org/", "").strip()
                            url = f"https://api.openalex.org/works/https://doi.org/{urllib.parse.quote(clean_doi, safe='/')}"
                            req = urllib.request.Request(url, headers=headers)
                            with urllib.request.urlopen(req, timeout=8) as resp:
                                w = json.loads(resp.read().decode("utf-8", errors="replace"))
                            if isinstance(w, dict) and w.get("title"):
                                oa_title = w.get("title") or oa_title
                                oa_doi = (w.get("doi") or "").replace("https://doi.org/", "") or oa_doi
                                oa_cites = w.get("cited_by_count") or 0
                                oa_pdf_url = (w.get("open_access") or {}).get("oa_url") or ""
                                abstract_snip = _reconstruct_abstract(w.get("abstract_inverted_index"))
                                oa_matched = True
                        except Exception:
                            pass

                    # 3b. OpenAlex author-verified search (NEVER accept a work whose authors don't match surnames!)
                    if not oa_matched:
                        queries = []
                        if matched_title:
                            queries.append(matched_title[:120])
                        if ctx_kws:
                            queries.append(" ".join(surnames + ctx_kws[:4]))
                        queries.append(" ".join(surnames))
                        best_w = None
                        for q_str in queries:
                            try:
                                q_oa = urllib.parse.quote(q_str)
                                url = f"https://api.openalex.org/works?search={q_oa}&filter=publication_year:{yr}&per-page=20"
                                req = urllib.request.Request(url, headers=headers)
                                with urllib.request.urlopen(req, timeout=8) as resp:
                                    data = json.loads(resp.read().decode("utf-8", errors="replace"))
                                works = [w for w in (data.get("results") or []) if _oa_work_matches_authors(w, surnames)]
                                if works:
                                    works.sort(key=lambda w: _score_oa_work(w, ctx_kws), reverse=True)
                                    best_w = works[0]
                                    break
                            except Exception:
                                continue
                        if best_w:
                            oa_title = best_w.get("title") or oa_title
                            oa_doi = (best_w.get("doi") or "").replace("https://doi.org/", "") or oa_doi
                            oa_cites = best_w.get("cited_by_count") or 0
                            oa_pdf_url = (best_w.get("open_access") or {}).get("oa_url") or ""
                            abstract_snip = _reconstruct_abstract(best_w.get("abstract_inverted_index"))
                            oa_matched = True

                    # 3c. Crossref author-verified fallback (for books/chapters/classic papers OpenAlex missed)
                    if not oa_matched:
                        try:
                            q_au = urllib.parse.quote(" ".join(surnames))
                            q_bib = urllib.parse.quote(" ".join(ctx_kws[:4])) if ctx_kws else ""
                            cr_url = f"https://api.crossref.org/works?query.author={q_au}&filter=from-pub-date:{yr}-01-01,until-pub-date:{yr}-12-31&rows=10"
                            if q_bib:
                                cr_url += f"&query.bibliographic={q_bib}"
                            req = urllib.request.Request(cr_url, headers=headers)
                            with urllib.request.urlopen(req, timeout=8) as resp:
                                cr_data = json.loads(resp.read().decode("utf-8", errors="replace"))
                            cr_items = (cr_data.get("message") or {}).get("items") or []
                            for it_cr in cr_items:
                                cr_authors = " ".join(str(a.get("family") or "") for a in (it_cr.get("author") or [])).lower()
                                if all(re.search(rf"\b{re.escape(s)}\b", cr_authors) for s in surnames):
                                    t_arr = it_cr.get("title") or []
                                    oa_title = (t_arr[0] if t_arr else "") or oa_title
                                    oa_doi = it_cr.get("DOI") or oa_doi
                                    oa_cites = it_cr.get("is-referenced-by-count") or oa_cites
                                    oa_matched = True
                                    break
                        except Exception:
                            pass

                    scholar_q = f"{c['author']} {yr} {oa_title[:60]}".strip()
                    scholar_url = f"https://scholar.google.com/scholar?q={urllib.parse.quote(scholar_q)}"
                    return {
                        "authors": c["citeKey"],
                        "title": (oa_title or "（尚未自動精確匹配篇名，請點 Google Scholar 確認）")[:150],
                        "citations": oa_cites,
                        "doi": oa_doi,
                        "oaPdfUrl": oa_pdf_url,
                        "scholarUrl": scholar_url,
                        "hasFullText": has_full_text,
                        "localPdfPath": local_pdf_path,
                        "status": "local_pdf" if has_full_text else ("oa" if oa_pdf_url else "scholar"),
                        "statusLabel": "✅ 已取得全文" if has_full_text else "❌ 尚無全文",
                        "inTextContext": c["context"],
                        "abstractSnippet": abstract_snip[:260],
                        "suitability": "verify",
                        "auditReason": "已核驗作者與年份元數據；請對照引用脈絡確認內容適切性。" if oa_matched else "尚未自動精確匹配該作者之篇名，請點 Google Scholar 人工確認。",
                        "note": c["context"][:90],
                    }

                cite_list = list(raw_cites.values())[:80]
                items: List[Dict[str, Any]] = []
                if cite_list:
                    with concurrent.futures.ThreadPoolExecutor(max_workers=min(6, len(cite_list))) as ex:
                        items = list(ex.map(_check_one, cite_list))

                # 3. Optional batch LLM suitability audit (checks whether paper matches intro's usage & purpose)
                if items:
                    try:
                        model = _find_model(model_id, models)
                        compact = [
                            {
                                "idx": i,
                                "cite": it["authors"],
                                "inTextContext": it["inTextContext"],
                                "verifiedTitle": it["title"],
                                "abstract": it["abstractSnippet"],
                            }
                            for i, it in enumerate(items)
                        ]
                        sys_audit = (
                            f"{TEMPORAL_GUARDRAIL}\n"
                            "你是嚴格的心理學期刊文獻查核員。請逐篇檢核緒論中的「本文引用語境 (inTextContext)」與該文獻的「真實篇名與摘要 (verifiedTitle/abstract)」是否吻合、引用目的是否適切。\n"
                            "請只輸出合法 JSON 陣列：[{\"idx\":0,\"suitability\":\"ok\"|\"mismatch\"|\"verify\",\"reason\":\"30字內繁中說明；若 mismatch 請指出該如何修改緒論或替換文獻\"}]"
                        )
                        raw_audit = invoke_model(model, json.dumps(compact, ensure_ascii=False), system=sys_audit, timeout=120)
                        m_arr = re.search(r"\[.*\]", raw_audit, flags=re.S)
                        if m_arr:
                            for rec in json.loads(m_arr.group(0)):
                                idx = int(rec.get("idx", -1))
                                if 0 <= idx < len(items):
                                    s_val = str(rec.get("suitability") or "verify")
                                    items[idx]["suitability"] = s_val if s_val in ("ok", "mismatch", "verify") else "verify"
                                    items[idx]["auditReason"] = str(rec.get("reason") or items[idx]["auditReason"])
                    except Exception:
                        pass

                n_full = sum(1 for x in items if x["hasFullText"])
                n_mismatch = sum(1 for x in items if x["suitability"] == "mismatch")
                _append_activity_log({
                    "projectId": pid_hint, "stage": "stage1", "source": "api", "action": "stage1_audit_citations",
                    "detail": f"緒論引用文獻一鍵查核完成：共 {len(items)} 篇（已取得全文 {n_full} 篇，不合適／需改緒論 {n_mismatch} 篇）",
                    "durationMs": int((time.perf_counter() - t0) * 1000),
                })
                return self._send_json({
                    "ok": True,
                    "paperLibDir": _to_display_path(lib_resolved) if lib_resolved else paper_lib_dir,
                    "total": len(items),
                    "fullTextCount": n_full,
                    "mismatchCount": n_mismatch,
                    "items": items,
                })

            if path == "/api/stage1/search-lit":
                query = (body.get("query") or "").strip()
                sources = body.get("sources") or ["central_lib", "openalex"]
                paper_lib_dir = (body.get("paperLibDir") or os.environ.get("PSYCHAI_PAPER_LIB_DIR") or str(DATA_DIR / "papers")).strip()
                results: List[Dict[str, Any]] = []
                # 1. Search local central library _Paper_Index.csv (works 100% offline!)
                if "central_lib" in sources and paper_lib_dir:
                    try:
                        idx_csv = _resolve_local_path(paper_lib_dir) / "_Paper_Index.csv"
                        if idx_csv.exists():
                            terms = [t.lower() for t in re.split(r"[\s,，、;；/]+", query) if len(t.strip()) >= 2]
                            with idx_csv.open("r", encoding="utf-8-sig", errors="replace") as f:
                                reader = csv.DictReader(f)
                                scored = []
                                for row in reader:
                                    blob = " ".join(str(v or "") for v in row.values()).lower()
                                    if not terms:
                                        score = 1
                                    else:
                                        score = sum(1 for t in terms if t in blob)
                                    if score > 0:
                                        title = row.get("Title") or row.get("title") or row.get("Filename") or row.get("filename") or "(Untitled)"
                                        authors = row.get("Authors") or row.get("authors") or row.get("FirstAuthor") or ""
                                        year = row.get("Year") or row.get("year") or ""
                                        doi = row.get("DOI") or row.get("doi") or ""
                                        scored.append((score, {
                                            "authors": f"{authors} ({year})" if year else (authors or "本機文獻庫"),
                                            "title": title[:140],
                                            "citations": row.get("Citations") or "-",
                                            "status": "local_pdf",
                                            "statusLabel": "✓ 本機 PDF",
                                            "doi": doi,
                                            "note": f"本機中央文獻庫命中（匹配 {score} 關鍵詞）",
                                        }))
                                scored.sort(key=lambda x: -x[0])
                                results.extend(x[1] for x in scored[:8])
                    except Exception:
                        pass

                # 2. Search OpenAlex live OA API (when online)
                if "openalex" in sources and query:
                    try:
                        import urllib.parse
                        import urllib.request
                        q_enc = urllib.parse.quote(query[:160])
                        url = f"https://api.openalex.org/works?search={q_enc}&per-page=8&sort=cited_by_count:desc"
                        req = urllib.request.Request(url, headers={"User-Agent": "PsychAI-Studio/1.0 (mailto:research@psychai.local)"})
                        with urllib.request.urlopen(req, timeout=12) as resp:
                            data = json.loads(resp.read().decode("utf-8", errors="replace"))
                        for w in (data.get("results") or [])[:8]:
                            auths = [a.get("author", {}).get("display_name", "") for a in (w.get("authorships") or [])[:2]]
                            auth_str = ", ".join(a for a in auths if a) or "Unknown"
                            if len(w.get("authorships") or []) > 2:
                                auth_str += " et al."
                            yr = w.get("publication_year") or ""
                            cites = w.get("cited_by_count") or 0
                            is_oa = bool((w.get("open_access") or {}).get("is_oa"))
                            doi = (w.get("doi") or "").replace("https://doi.org/", "")
                            results.append({
                                "authors": f"{auth_str} ({yr})" if yr else auth_str,
                                "title": (w.get("title") or "(No title)")[:140],
                                "citations": cites,
                                "status": "oa" if is_oa else "scholar",
                                "statusLabel": "⬇ OpenAlex OA" if is_oa else "🔗 Scholar / DOI",
                                "doi": doi,
                                "note": f"OpenAlex 實時檢索（被引 {cites} 次）",
                            })
                    except Exception:
                        pass

                _append_activity_log({
                    "projectId": pid_hint, "stage": "stage1", "source": "api", "action": "stage1_search_lit",
                    "detail": f"文獻檢索「{query[:60]}」：共找到 {len(results)} 篇（來源：{','.join(sources)}）",
                    "durationMs": int((time.perf_counter() - t0) * 1000),
                })
                return self._send_json({"ok": True, "query": query, "items": results})

            if path == "/api/stage1/recommend-journals":
                models = body.get("models") or _load_models_list()
                mids = body.get("modelIds") or []
                if not mids:
                    mids = [m.get("id") for m in models if m.get("enabled")][:3]
                selected = [_find_model(mid, models) for mid in mids]
                hyps = body.get("hypotheses") or []
                goal = (body.get("userGoal") or "").strip()
                intro = (body.get("introDraft") or "").strip()
                profile_prompt = _build_research_profile_prompt(body)

                def _ask_journal_rec(m_obj: Dict[str, Any]) -> Dict[str, Any]:
                    sys_p = (
                        f"{TEMPORAL_GUARDRAIL}\n"
                        "你是心理學、行為科學、管理學與計算社會科學資深投稿顧問。請根據研究構想、緒論與假設，推薦 **3–4 本最適合投稿的真實國際期刊**（不可杜撰假期刊名）。\n"
                        "每本期刊務必提供完整的 **Clarivate JCR 分區（如 SSCI Q1 / SCIE Q1 / ESCI）**、**最新已知 Impact Factor (IF)**、**中科院分區參考（如 1區Top / 2區）**、**預估初審週期** 與 **OA/APC 屬性**。\n"
                        "請回傳嚴格 JSON 陣列（包在 ```json ... ``` 內），每個物件格式：\n"
                        '{"journal": "期刊英文全名", "clarivateQuartile": "SSCI Q1 (Psychology, Experimental)", "impactFactor": "IF ~5.4", "casZone": "中科院1區Top", "reviewSpeed": "初審約 4-8 週", "oaInfo": "Hybrid（可免APC）", "fitScore": 85, "deskAcceptEst": 65, "finalAcceptEst": 30, "reason": "一句繁中推薦理由與投稿定位建議"}'
                        + profile_prompt
                    )
                    usr_p = f"【研究目標】\n{goal[:1200]}\n\n【假設/問題】\n{json.dumps(hyps[:8], ensure_ascii=False)}\n\n【緒論節錄】\n{intro[:3500]}"
                    try:
                        raw_r = invoke_model(m_obj, usr_p, system=sys_p, timeout=120)
                        jm = re.search(r"```json\s*([\s\S]*?)```", raw_r)
                        arr = json.loads(jm.group(1).strip() if jm else raw_r.strip())
                        if isinstance(arr, dict):
                            arr = [arr]
                        return {"modelId": m_obj.get("id"), "modelName": m_obj.get("name"), "ok": True, "recs": arr[:5]}
                    except Exception as ex:
                        return {"modelId": m_obj.get("id"), "modelName": m_obj.get("name"), "ok": False, "error": str(ex)[:160], "recs": []}

                with concurrent.futures.ThreadPoolExecutor(max_workers=min(5, max(1, len(selected)))) as ex:
                    per_model = list(ex.map(_ask_journal_rec, selected))

                # Aggregate unique journals across models
                agg: Dict[str, Dict[str, Any]] = {}
                for pm in per_model:
                    for rec in pm.get("recs") or []:
                        jname = str(rec.get("journal") or "").strip()
                        if not jname:
                            continue
                        k = jname.lower()
                        if k not in agg:
                            agg[k] = {
                                "journal": jname,
                                "clarivateQuartile": str(rec.get("clarivateQuartile") or rec.get("tier") or "SSCI/SCIE Q1"),
                                "impactFactor": str(rec.get("impactFactor") or "IF 待查"),
                                "casZone": str(rec.get("casZone") or ""),
                                "reviewSpeed": str(rec.get("reviewSpeed") or ""),
                                "oaInfo": str(rec.get("oaInfo") or ""),
                                "fitScores": [],
                                "deskEsts": [],
                                "finalEsts": [],
                                "reasons": [],
                                "recommendedBy": [],
                            }
                        if isinstance(rec.get("fitScore"), (int, float)):
                            agg[k]["fitScores"].append(float(rec["fitScore"]))
                        if isinstance(rec.get("deskAcceptEst"), (int, float)):
                            agg[k]["deskEsts"].append(float(rec["deskAcceptEst"]))
                        if isinstance(rec.get("finalAcceptEst"), (int, float)):
                            agg[k]["finalEsts"].append(float(rec["finalAcceptEst"]))
                        if rec.get("reason"):
                            agg[k]["reasons"].append(f"[{pm['modelName']}] {rec['reason']}")
                        if pm["modelName"] not in agg[k]["recommendedBy"]:
                            agg[k]["recommendedBy"].append(pm["modelName"])

                recommendations = []
                for item in agg.values():
                    recommendations.append({
                        "journal": item["journal"],
                        "tier": item["clarivateQuartile"],
                        "clarivateQuartile": item["clarivateQuartile"],
                        "impactFactor": item["impactFactor"],
                        "casZone": item["casZone"],
                        "reviewSpeed": item["reviewSpeed"],
                        "oaInfo": item["oaInfo"],
                        "fitScore": round(sum(item["fitScores"]) / len(item["fitScores"]), 1) if item["fitScores"] else 75.0,
                        "deskAcceptEst": round(sum(item["deskEsts"]) / len(item["deskEsts"]), 1) if item["deskEsts"] else 55.0,
                        "finalAcceptEst": round(sum(item["finalEsts"]) / len(item["finalEsts"]), 1) if item["finalEsts"] else 25.0,
                        "recommendedBy": item["recommendedBy"],
                        "reasons": item["reasons"][:3],
                    })
                recommendations.sort(key=lambda x: (len(x["recommendedBy"]), x["fitScore"]), reverse=True)
                _append_activity_log({
                    "projectId": pid_hint, "stage": "stage1", "source": "api", "action": "stage1_recommend_journals",
                    "detail": f"多模型（{len(selected)} 個）推薦 {len(recommendations)} 本目標期刊",
                    "durationMs": int((time.perf_counter() - t0) * 1000),
                })
                return self._send_json({"ok": True, "recommendations": recommendations[:8], "perModel": per_model})

            if path == "/api/stage1/journal-chat":
                models = body.get("models") or _load_models_list()
                model = _find_model(body.get("modelId", ""), models)
                history = body.get("history") or []
                user_msg = (body.get("message") or "").strip()
                recs = body.get("journalRecs") or []
                hyps = body.get("hypotheses") or []
                goal = (body.get("userGoal") or "").strip()
                intro = (body.get("introDraft") or "").strip()
                profile_prompt = _build_research_profile_prompt(body)
                att_block = _format_chat_attachments(body)
                conv = "\n".join(f"{'研究者' if h.get('role') == 'user' else 'AI投稿顧問'}: {h.get('text', '')}" for h in history[-10:])
                system = (
                    f"{TEMPORAL_GUARDRAIL}\n"
                    "你是心理學、行為科學、管理學與計算社會科學頂刊投稿策略顧問，正在與研究者反覆討論並篩選最合適的**目標投稿期刊**。\n"
                    "請用繁體中文直接回應研究者的考量（如：Clarivate JCR 分區 [SSCI/SCIE Q1–Q4]、Impact Factor [IF]、中科院分區、審稿週期、期刊收稿偏好、方法論/工具論文適配度、OA 費用、或先維持『未定目標期刊』是否合理），"
                    "每次提及具體推薦期刊時，請清楚標註其 **Clarivate JCR 分區、Impact Factor (IF)、中科院分區、審稿週期與 OA/APC 屬性**（嚴禁杜撰假期刊名），並在結尾提醒：「若已達成共識，可於下方輸入或點選期刊名按『💾 儲存並鎖定目標期刊』（或按『📌 定案為未定目標期刊』）進入評分。」回覆請精簡在 380 字內。"
                    + profile_prompt
                )
                prompt = (
                    f"【研究目標】{goal[:800]}\n"
                    f"【假設/問題數】{len(hyps)} 條\n"
                    + (f"【已彙整多模型候選期刊】{json.dumps(recs[:6], ensure_ascii=False)[:1800]}\n" if recs else "")
                    + (f"【緒論節錄】{intro[:2200]}\n" if intro else "")
                    + f"\n【目標期刊討論紀錄】\n{conv}\n"
                    + (f"{att_block}\n" if att_block else "")
                    + f"研究者最新想法：{user_msg}"
                )
                reply = invoke_model(model, prompt, system=system, timeout=150)
                _append_activity_log({
                    "projectId": pid_hint, "stage": "stage1", "source": "api", "action": "stage1_journal_chat",
                    "detail": f"1.4 目標期刊定位討論（{model.get('name')}）：{user_msg[:90]}",
                    "durationMs": int((time.perf_counter() - t0) * 1000),
                })
                return self._send_json({"ok": True, "reply": reply, "model": model.get("name")})

            if path == "/api/stage1/eval-value-mapping":
                models = body.get("models") or _load_models_list()
                mids = body.get("modelIds") or []
                if not mids:
                    mids = [body.get("modelId") or (models[0].get("id") if models else "")]
                selected = [_find_model(mid, models) for mid in mids if mid]
                if not selected:
                    selected = [_find_model("", models)]
                hyps = body.get("hypotheses") or []
                goal = (body.get("userGoal") or "").strip()
                intro = (body.get("introDraft") or "").strip()
                target_journal = (body.get("targetJournal") or "").strip() or "未定目標期刊"
                intro_ver = str(body.get("introVersion") or "v1")
                profile_prompt = _build_research_profile_prompt(body)

                journal_cond = (
                    f"【目標期刊條件】**未定目標期刊**（請以一般國際 SSCI/SCI Q1 領域頂刊的綜合審稿標準進行評分與接收機率估計）。"
                    if target_journal == "未定目標期刊"
                    else f"【目標期刊條件】鎖定投稿 **《{target_journal}》**（請嚴格以該期刊歷年主編收稿偏好、方法論門檻與錄取難度進行評分與接收機率估計）。"
                )

                def _eval_one_model(idx_and_m):
                    idx_m, m_obj = idx_and_m
                    want_matrix = (idx_m == 0)
                    extra_schema = (
                        ', "researchValues": [{"id": "V1", "dimension": "理論貢獻", "title": "精簡價值標題", "desc": "具體說明此價值如何突破現有文獻或解決痛點", "mappedHyps": ["H1"], "strength": "核心支撐"}]'
                        if want_matrix else ""
                    )
                    sys_p = (
                        f"{TEMPORAL_GUARDRAIL}\n"
                        "你是頂刊主編與資深審稿評委。請針對以下研究進行**研究價值評估**與**目標期刊接收率預測（從編輯採納送審 Desk-Accept 到全文最終接收 Final Acceptance）**：\n"
                        f"{journal_cond}\n"
                        + ("並產出 3–5 條預計研究價值（涵蓋理論貢獻、方法／工具創新、實務應用），建立與假設的多對多對應 `mappedHyps`（大部分對應、不強求一一對應）。\n" if want_matrix else "")
                        + "請回傳嚴格 JSON 物件（包在 ```json ... ``` 內）：\n"
                        + '{"valueScore": 82, "deskAcceptPct": 70, "finalAcceptPct": 35, "overallAssessment": "120字內針對該目標期刊之研究價值與投稿勝算總評（含最關鍵1個提分建議）"' + extra_schema + '}'
                        + profile_prompt
                    )
                    usr_p = (
                        f"【目前緒論版本】{intro_ver}\n"
                        f"【研究目標】\n{goal[:1500]}\n\n"
                        f"【目前研究假設／問題清單】\n{json.dumps(hyps, ensure_ascii=False, indent=2)[:4000]}\n\n"
                        f"【緒論節錄】\n{intro[:4500]}"
                    )
                    try:
                        raw_r = invoke_model(m_obj, usr_p, system=sys_p, timeout=150)
                        jm = re.search(r"```json\s*([\s\S]*?)```", raw_r)
                        obj = json.loads(jm.group(1).strip() if jm else raw_r.strip())
                        vs = max(0.0, min(100.0, float(obj.get("valueScore", 70))))
                        da = max(0.0, min(100.0, float(obj.get("deskAcceptPct", 55))))
                        fa = max(0.0, min(100.0, float(obj.get("finalAcceptPct", 25))))
                        return {
                            "ok": True,
                            "modelId": m_obj.get("id"),
                            "modelName": m_obj.get("name"),
                            "valueScore": round(vs, 1),
                            "deskAcceptPct": round(da, 1),
                            "finalAcceptPct": round(fa, 1),
                            "comment": str(obj.get("overallAssessment") or "").strip(),
                            "researchValues": obj.get("researchValues") if isinstance(obj.get("researchValues"), list) else [],
                        }
                    except Exception as ex:
                        return {
                            "ok": False,
                            "modelId": m_obj.get("id"),
                            "modelName": m_obj.get("name"),
                            "valueScore": None,
                            "deskAcceptPct": None,
                            "finalAcceptPct": None,
                            "comment": f"評估失敗：{str(ex)[:150]}",
                            "researchValues": [],
                        }

                with concurrent.futures.ThreadPoolExecutor(max_workers=min(5, max(1, len(selected)))) as ex:
                    eval_results = list(ex.map(_eval_one_model, enumerate(selected)))

                valid = [r for r in eval_results if r.get("ok") and r.get("valueScore") is not None]
                avg_vs = round(sum(r["valueScore"] for r in valid) / len(valid), 1) if valid else 0.0
                avg_da = round(sum(r["deskAcceptPct"] for r in valid) / len(valid), 1) if valid else 0.0
                avg_fa = round(sum(r["finalAcceptPct"] for r in valid) / len(valid), 1) if valid else 0.0
                def _normalize_rvals(raw_list, hyps_list):
                    valid_hids = [str(h.get("id") or "").strip() for h in (hyps_list or []) if isinstance(h, dict) and h.get("id")]
                    out = []
                    if not isinstance(raw_list, list):
                        return out
                    for idx, item in enumerate(raw_list):
                        vid_fb = f"V{idx + 1}"
                        if isinstance(item, str):
                            s = item.strip()
                            if not s:
                                continue
                            dim = "理論貢獻"
                            dm = re.match(r"^[【\[]([^】\]]{2,10})[】\]]\s*", s)
                            body_s = s[dm.end():].strip() if dm else s
                            if dm:
                                dim = dm.group(1)
                            parts = re.split(r"[：:]", body_s, maxsplit=1)
                            title = parts[0].strip() if len(parts) > 1 and len(parts[0]) <= 36 else body_s[:28]
                            desc = parts[1].strip() if len(parts) > 1 and len(parts[0]) <= 36 else body_s
                            mapped = [hid for hid in valid_hids if re.search(rf"\b{re.escape(hid)}\b", s, re.I)]
                            out.append({"id": vid_fb, "dimension": dim, "title": title or f"研究價值 {idx + 1}", "desc": desc, "mappedHyps": mapped, "strength": ""})
                        elif isinstance(item, dict):
                            vid = str(item.get("id") or item.get("vid") or item.get("code") or vid_fb).strip() or vid_fb
                            dim = str(item.get("dimension") or item.get("category") or item.get("type") or item.get("aspect") or "理論貢獻").strip() or "理論貢獻"
                            desc = str(item.get("desc") or item.get("description") or item.get("detail") or item.get("summary") or item.get("content") or item.get("rationale") or "").strip()
                            title_raw = str(item.get("title") or item.get("name") or item.get("label") or item.get("valueTitle") or item.get("value") or "").strip()
                            title = title_raw or (desc[:28] + ("…" if len(desc) > 28 else "") if desc else f"研究價值 {idx + 1}")
                            raw_map = (
                                item.get("mappedHyps") or item.get("mapped_hyps") or item.get("hypotheses")
                                or item.get("relatedHyps") or item.get("related_hypotheses") or item.get("linkedHyps") or []
                            )
                            if isinstance(raw_map, str):
                                raw_map = [x.strip() for x in re.split(r"[,，、;\s]+", raw_map) if x.strip()]
                            mapped = [str(x).strip() for x in raw_map if str(x).strip()] if isinstance(raw_map, list) else []
                            if not mapped and valid_hids:
                                combo = f"{title} {desc}"
                                mapped = [hid for hid in valid_hids if re.search(rf"\b{re.escape(hid)}\b", combo, re.I)]
                            strength = str(item.get("strength") or item.get("level") or "").strip()
                            out.append({"id": vid, "dimension": dim, "title": title, "desc": desc, "mappedHyps": mapped, "strength": strength})
                    return out

                rvals = _normalize_rvals(next((r["researchValues"] for r in eval_results if r.get("researchValues")), []), hyps)
                overall = " ｜ ".join(f"[{r['modelName']}] {r['comment']}" for r in valid if r.get("comment"))[:900]

                model_scores = [
                    {
                        "modelId": r["modelId"],
                        "modelName": r["modelName"],
                        "ok": r["ok"],
                        "valueScore": r["valueScore"],
                        "deskAcceptPct": r["deskAcceptPct"],
                        "finalAcceptPct": r["finalAcceptPct"],
                        "comment": r["comment"],
                    }
                    for r in eval_results
                ]
                _append_activity_log({
                    "projectId": pid_hint, "stage": "stage1", "source": "api", "action": "stage1_eval_value_mapping",
                    "detail": f"多模型（{len(valid)}/{len(selected)}）評估【{target_journal}】{intro_ver}：價值 {avg_vs} 分｜編輯採納 {avg_da}%｜全文接收 {avg_fa}%",
                    "durationMs": int((time.perf_counter() - t0) * 1000),
                })
                return self._send_json({
                    "ok": True,
                    "targetJournal": target_journal,
                    "introVersion": intro_ver,
                    "modelScores": model_scores,
                    "avgValueScore": avg_vs,
                    "avgDeskAcceptPct": avg_da,
                    "avgFinalAcceptPct": avg_fa,
                    "researchValues": rvals,
                    "overallAssessment": overall,
                    "timestamp": datetime.datetime.now().strftime("%m-%d %H:%M"),
                })

            if path == "/api/stage1/eval-hypotheses":
                models = body.get("models") or _load_models_list()
                model = _find_model(body.get("modelId", ""), models)
                hyps = body.get("hypotheses") or []
                goal = (body.get("userGoal") or "").strip()
                if not hyps:
                    raise RuntimeError("目前尚無假設可評估，請先生成第一版緒論或新增假設。")
                system = (
                    "你是心理學 Q1 期刊主編。請依「理論貢獻重要度（核心放 H1）」、「單句單構念可檢驗性」、「零具體數據集／模型名」三大標準，"
                    "為以下研究假設重新排序並給予 Elo 評分（1500–1750）與一句簡評。"
                    "請只輸出合法 JSON 陣列：[{\"id\":\"H1\",\"text\":\"...\",\"elo\":1680,\"note\":\"簡評\",\"noDatasetOk\":true}]"
                    + _get_all_writing_skills_prompt()
                )
                prompt = f"研究目標：{goal}\n\n目前假設：\n{json.dumps(hyps, ensure_ascii=False, indent=2)}"
                raw = invoke_model(model, prompt, system=system, timeout=120)
                m_arr = re.search(r"\[.*\]", raw, flags=re.S)
                ranked = []
                if m_arr:
                    try:
                        parsed = json.loads(m_arr.group(0))
                        for i, h in enumerate(parsed):
                            if isinstance(h, dict) and h.get("text"):
                                ranked.append({
                                    "id": h.get("id") or f"H{i+1}",
                                    "text": str(h.get("text")).strip(),
                                    "elo": int(h.get("elo") or (1680 - i * 30)),
                                    "note": str(h.get("note") or ""),
                                    "locked": True,
                                    "noDatasetOk": bool(h.get("noDatasetOk", True)),
                                })
                    except Exception:
                        pass
                if not ranked:
                    ranked = hyps
                _append_activity_log({
                    "projectId": pid_hint, "stage": "stage1", "source": "api", "action": "stage1_eval_hypotheses",
                    "detail": f"AI 假設重要度排序完成（{model.get('name')}，共 {len(ranked)} 條）",
                    "durationMs": int((time.perf_counter() - t0) * 1000),
                })
                return self._send_json({"ok": True, "hypotheses": ranked, "model": model.get("name")})

            if path == "/api/chat/parse-attachment":
                raw_p = (body.get("filePath") or "").strip()
                fname = (body.get("filename") or "").strip()
                b64 = (body.get("contentBase64") or "").strip()
                tmp_file = None
                try:
                    if raw_p:
                        p = _resolve_local_path(raw_p)
                        if not p.exists() or not p.is_file():
                            return self._send_json({"error": f"找不到附件檔案：{raw_p}"}, 404)
                        fname = p.name
                    elif b64 and fname:
                        import tempfile
                        raw_bytes = base64.b64decode(b64)
                        suf = Path(fname).suffix or ".txt"
                        tf = tempfile.NamedTemporaryFile(delete=False, suffix=suf)
                        tf.write(raw_bytes)
                        tf.close()
                        tmp_file = Path(tf.name)
                        p = tmp_file
                    else:
                        return self._send_json({"error": "請提供檔案路徑或檔案內容"}, 400)

                    ext = p.suffix.lower()
                    kind = "text"
                    extracted = ""
                    if ext == ".docx":
                        kind = "docx"
                        import docx
                        d = docx.Document(str(p))
                        parts = [pr.text.strip() for pr in d.paragraphs if pr.text and pr.text.strip()]
                        for tb in d.tables[:6]:
                            rows_t = [" | ".join(c.text.strip() for c in r.cells) for r in tb.rows[:15]]
                            if rows_t:
                                parts.append("[表格]\n" + "\n".join(rows_t))
                        extracted = "\n".join(parts)[:12000]
                    elif ext == ".pdf":
                        kind = "pdf"
                        import fitz
                        doc = fitz.open(str(p))
                        pages_t = []
                        for i in range(min(12, len(doc))):
                            pt = (doc[i].get_text("text") or "").strip()
                            if pt:
                                pages_t.append(f"[Page {i + 1}]\n{pt}")
                        total_p = len(doc)
                        doc.close()
                        extracted = f"(PDF 共 {total_p} 頁，以下節錄前 {min(12, total_p)} 頁)\n\n" + "\n\n".join(pages_t)
                        extracted = extracted[:12000]
                    elif ext in (".csv", ".tsv", ".xlsx", ".xls"):
                        kind = "table"
                        import pandas as pd
                        if ext == ".csv":
                            df = pd.read_csv(str(p))
                        elif ext == ".tsv":
                            df = pd.read_csv(str(p), sep="\t")
                        else:
                            df = pd.read_excel(str(p))
                        num_df = df.select_dtypes(include="number")
                        extracted = (
                            f"資料表：{fname}（{len(df)} 列 × {len(df.columns)} 欄）\n"
                            f"欄位：{', '.join(f'{c}({df[c].dtype})' for c in df.columns[:40])}\n"
                            f"前 12 列預覽：\n{df.head(12).to_csv(index=False)}\n"
                            + (f"數值摘要：\n{num_df.describe().round(3).to_string()[:1500]}" if not num_df.empty else "")
                        )[:12000]
                    elif ext in (".png", ".jpg", ".jpeg", ".webp", ".gif"):
                        kind = "image"
                        extracted = f"[已附加圖片檔：{fname}，本機路徑：{_to_display_path(p) if raw_p else fname}，檔案大小：{p.stat().st_size // 1024} KB]"
                    else:
                        extracted = p.read_text(encoding="utf-8", errors="ignore")[:12000]

                    return self._send_json({
                        "ok": True,
                        "filename": fname,
                        "filePath": _to_display_path(p) if raw_p else "",
                        "kind": kind,
                        "chars": len(extracted),
                        "extractedText": extracted,
                    })
                finally:
                    if tmp_file and tmp_file.exists():
                        try:
                            tmp_file.unlink()
                        except Exception:
                            pass

            if path == "/api/stage1/import-manuscript":
                raw_p = (body.get("filePath") or "").strip()
                if not raw_p:
                    return self._send_json({"error": "請提供現有稿件檔案路徑（.docx / .md / .txt / .pdf）"}, 400)
                p = _resolve_local_path(raw_p)
                if not p.exists() or not p.is_file():
                    return self._send_json({"error": f"找不到檔案：{raw_p}"}, 404)
                ext = p.suffix.lower()
                full_text = ""
                if ext == ".docx":
                    import docx
                    d = docx.Document(str(p))
                    full_text = "\n".join(para.text for para in d.paragraphs if para.text and para.text.strip())
                elif ext == ".pdf":
                    import fitz
                    doc = fitz.open(str(p))
                    full_text = "\n\n".join((pg.get_text("text") or "").strip() for pg in doc)
                    doc.close()
                else:
                    full_text = p.read_text(encoding="utf-8", errors="ignore")

                full_text = full_text.replace("\r\n", "\n").strip()
                if not full_text:
                    return self._send_json({"error": "檔案內容為空，無法解析"}, 400)

                # 1. Extract Introduction section (heuristic across English & Chinese academic headers)
                intro_draft = ""
                intro_found = False
                m_start = re.search(
                    r"(?:^|\n)\s*(?:#{1,3}\s*)?(?:1\.?\s*Introduction|Introduction|1\.?\s*緒論|一[、.]\s*緒論|緒論|引言|前言)\b[^\n]*\n",
                    full_text, re.I
                )
                m_end = re.search(
                    r"(?:^|\n)\s*(?:#{1,3}\s*)?(?:2\.?\s*Methods?|Methods?|Materials?\s+and\s+Methods?|2\.?\s*研究方法|二[、.]\s*研究方法|方法|Method)\b[^\n]*\n",
                    full_text[m_start.end():] if m_start else full_text, re.I
                )
                if m_start:
                    intro_found = True
                    start_idx = m_start.start()
                    end_idx = (m_start.end() + m_end.start()) if m_end else min(len(full_text), start_idx + 9000)
                    intro_draft = full_text[start_idx:end_idx].strip()
                else:
                    intro_draft = full_text[:min(len(full_text), 7000)].strip()

                # 2. Track 1: Parse References / Bibliography section at the end of manuscript
                ref_items: Dict[str, Dict[str, Any]] = {}
                m_ref_hdr = re.search(
                    r"(?:^|\n)\s*(?:#{1,3}\s*)?(?:References|Bibliography|Works\s+Cited|參考文獻|参考文献)\s*(?:\n|$)",
                    full_text, re.I
                )
                if m_ref_hdr:
                    ref_block = full_text[m_ref_hdr.end():].strip()
                    # Split by lines (each non-empty reference entry >= 25 chars containing a 4-digit year)
                    for raw_ln in ref_block.splitlines():
                        ln = raw_ln.strip(" •-*0123456789[]().\t")
                        if len(ln) < 25:
                            continue
                        ym = re.search(r"\b(19\d{2}|20[0-2]\d)[a-z]?\b", ln)
                        if not ym:
                            continue
                        yr = int(ym.group(1))
                        auth_part = ln[:ym.start()].strip(" (),.;:-")
                        first_surname = re.split(r"[,&\s]+", auth_part)[0].strip() if auth_part else ""
                        after_yr = ln[ym.end():].strip(" ().,:;-")
                        # Heuristic title: text before next period
                        title_guess = after_yr.split(".")[0].strip() if "." in after_yr else after_yr[:140]
                        doi_m = re.search(r"10\.\d{4,9}/[-._;()/:A-Za-z0-9]+", ln)
                        key = f"{first_surname.lower()}_{yr}" if first_surname else f"ref_{len(ref_items)}"
                        if key not in ref_items:
                            ref_items[key] = {
                                "authors": auth_part[:90] or first_surname or "Unknown",
                                "year": yr,
                                "title": title_guess[:180] or ln[:140],
                                "doi": doi_m.group(0) if doi_m else "",
                                "venue": "",
                                "source": "manuscript_ref",
                                "verifyStatus": "unverified",
                                "citedContext": "",
                                "fullTextStatus": "unknown",
                                "scholarUrl": f"https://scholar.google.com/scholar?q={re.sub(r'[^A-Za-z0-9\\u4e00-\\u9fff]+', '+', (title_guess or auth_part)[:100])}",
                            }

                # 3. Track 2: Parse in-text citations (Author, 2023) & capture sentence context
                body_before_refs = full_text[:m_ref_hdr.start()] if m_ref_hdr else full_text
                # Split into sentences for context capture
                sentences = re.split(r"(?<=[。！？.!?])\s+|\n+", body_before_refs)
                cite_pat = re.compile(
                    r"([A-Z][A-Za-z\-]+(?:\s+(?:&|and)\s+[A-Z][A-Za-z\-]+|\s+et\s+al\.?)?)\s*(?:,\s*|\()((?:19|20)\d{2})[a-z]?\b"
                )
                for sent in sentences:
                    if len(sent) < 12:
                        continue
                    for cm in cite_pat.finditer(sent):
                        auth_str = cm.group(1).strip()
                        yr = int(cm.group(2))
                        surname = re.split(r"[\s,&]+", auth_str)[0].lower()
                        key = f"{surname}_{yr}"
                        ctx = sent.strip()[:220]
                        if key in ref_items:
                            if not ref_items[key].get("citedContext"):
                                ref_items[key]["citedContext"] = ctx
                        else:
                            ref_items[key] = {
                                "authors": auth_str,
                                "year": yr,
                                "title": f"（稿件文內引用：{auth_str}, {yr}）",
                                "doi": "",
                                "venue": "",
                                "source": "manuscript_intext",
                                "verifyStatus": "unverified",
                                "citedContext": ctx,
                                "fullTextStatus": "unknown",
                                "scholarUrl": f"https://scholar.google.com/scholar?q={re.sub(r'[^A-Za-z0-9]+', '+', auth_str)}+{yr}",
                            }

                lit_list = list(ref_items.values())[:150]
                _append_activity_log({
                    "projectId": pid_hint, "stage": "stage1", "source": "api", "action": "stage1_import_manuscript",
                    "detail": f"從現有稿件 {p.name} 匯入緒論（{len(intro_draft)} 字）與 {len(lit_list)} 篇參考文獻至階段 1 查核",
                    "durationMs": int((time.perf_counter() - t0) * 1000),
                })
                return self._send_json({
                    "ok": True,
                    "filename": p.name,
                    "filePath": _to_display_path(p),
                    "totalChars": len(full_text),
                    "introFound": intro_found,
                    "introDraft": intro_draft,
                    "refsCount": len(lit_list),
                    "litItems": lit_list,
                })

            if path == "/api/stage1/chat":
                models = body.get("models") or _load_models_list()
                model = _find_model(body.get("modelId", ""), models)
                history = body.get("history") or []
                user_msg = body.get("message", "")
                profile_prompt = _build_research_profile_prompt(body)
                conv = "\n".join(f"{'研究者' if h['role']=='user' else 'AI引導師'}: {h['text']}" for h in history[-8:])
                system = (
                    "你是跨領域資深研究導師（涵蓋心理學、行為科學、計算社會科學、工程方法研發與案例研究）。請用繁體中文進行 Brainstorming 對話引導："
                    "先簡短肯定與提煉使用者的想法，再依本研究類型的側重點提出 1–2 個最關鍵的釐清問題（例如實證研究問核心構念與效度、工程研發問系統痛點與架構創新、案例研究問情境脈絡與關鍵轉折），"
                    "幫助研究者一步步收斂研究目標與架構。回覆請精簡在 250 字內。"
                    + profile_prompt
                    + _get_all_writing_skills_prompt()
                    + _get_personal_style_prompt(body)
                )
                att_block = _format_chat_attachments(body)
                reply = invoke_model(model, f"{conv}\n{att_block}\n研究者: {user_msg}", system=system)
                _append_activity_log({
                    "projectId": pid_hint, "stage": "stage1", "source": "api", "action": "stage1_chat",
                    "detail": f"階段 1 對話（{model.get('name')}）｜使用者：{user_msg[:100]}",
                    "durationMs": int((time.perf_counter() - t0) * 1000),
                    "meta": {"model": model.get("name"), "replyPreview": reply[:180]},
                })
                return self._send_json({"ok": True, "reply": reply, "model": model.get("name")})

            if path == "/api/stage1/intro-chat":
                models = body.get("models") or _load_models_list()
                model = _find_model(body.get("modelId", ""), models)
                current_intro = (body.get("currentIntro") or "").strip()
                intro_history = body.get("introHistory") or []
                user_msg = (body.get("message") or "").strip()
                profile_prompt = _build_research_profile_prompt(body)
                conv = "\n".join(
                    f"{'研究者' if h.get('role') == 'user' else 'AI緒論主筆'}: {h.get('text', '')}"
                    for h in intro_history[-10:]
                )
                system = (
                    f"{TEMPORAL_GUARDRAIL}\n"
                    "你是頂刊共同作者兼緒論主筆，正在「第一版緒論」頁面直接與研究者反覆討論並打磨這份緒論草稿（直到稿件滿意為止）。"
                    "請用繁體中文直接回應研究者的問題、批評或修改想法：具體指出目前草稿哪裡需要加強、提供 1–2 個明確可執行的修改方案並徵詢研究者意見；"
                    "若研究者尚未按下「更新緒論草稿」，請先精簡討論重點（300 字內），並在結尾提示「若同意此方向，可點擊下方『✨ 依目前討論更新緒論草稿』立即套用」。"
                    + profile_prompt
                    + _get_all_writing_skills_prompt()
                    + _get_personal_style_prompt(body)
                )
                att_block = _format_chat_attachments(body)
                prompt = (
                    f"【目前緒論草稿（共 {len(current_intro)} 字）】\n{current_intro[:6000]}\n\n"
                    f"【緒論修稿討論紀錄】\n{conv}\n\n"
                    + (f"{att_block}\n" if att_block else "")
                    + f"研究者最新訊息：{user_msg}"
                )
                reply = invoke_model(model, prompt, system=system, timeout=180)
                _append_activity_log({
                    "projectId": pid_hint, "stage": "stage1", "source": "api", "action": "stage1_intro_chat",
                    "detail": f"緒論專屬討論（{model.get('name')}）｜研究者：{user_msg[:100]}",
                    "durationMs": int((time.perf_counter() - t0) * 1000),
                    "meta": {"model": model.get("name"), "replyPreview": reply[:180]},
                })
                return self._send_json({"ok": True, "reply": reply, "model": model.get("name")})

            if path == "/api/stage1/generate-intro":
                models = body.get("models") or _load_models_list()
                model = _find_model(body.get("modelId", ""), models)
                history = body.get("history") or []
                intro_history = body.get("introHistory") or []
                goal = body.get("userGoal", "")
                current_intro = (body.get("currentIntro") or "").strip()
                rev_feedback = (body.get("revisionFeedback") or "").strip()
                prof = body.get("researchProfile") if isinstance(body.get("researchProfile"), dict) else {}
                en_hyp = prof.get("enableHypotheses", True)
                profile_prompt = _build_research_profile_prompt(body)
                conv = "\n".join(f"{'研究者' if h['role']=='user' else 'AI'}: {h['text']}" for h in history[-10:])
                intro_conv = "\n".join(
                    f"{'研究者' if h.get('role') == 'user' else 'AI緒論主筆'}: {h.get('text', '')}"
                    for h in intro_history[-12:]
                )
                if en_hyp:
                    sec14_rule = (
                        "1. 採用嚴謹漏斗結構：1.1 → 1.2 → 1.3 → 1.4 研究理據與研究假設（拆為 1.4.1、1.4.2、1.4.3 等主題小節），每小節先鋪陳理論與文獻證據，再於該小節末尾立即提出 1–2 條對應假設（獨立成行以「H1：...」「H2：...」「H3：...」呈現）。\n"
                        "2. 假設必依「理論與貢獻重要度」排序，單句、單一構念、自然統計對立假設語氣，研究目的與假設內嚴禁出現任何具體數據集名或模型名。\n"
                    )
                    tail_instr = "（繁體中文、1.1–1.4.x 嵌入式假設、純構念零數據集名，請以「H1：...」「H2：...」「H3：...」獨立成行呈現假設）"
                else:
                    sec14_rule = (
                        "1. 採用符合本研究類型的嚴謹漏斗結構：1.1 領域背景與痛點 → 1.2 現有工具／文獻／實務方案之限制 → 1.3 本研究之核心理念與貢獻定位 → 1.4 研究問題與設計目標（拆為 1.4.1、1.4.2、1.4.3 等主題小節，每小節末尾以「RQ1：...」或「G1：...」獨立成行呈現研究問題／設計目標，**勿強塞 H1–H3 統計假設**）。\n"
                        "2. 依「創新與貢獻重要度」排序核心目標與貢獻，清楚說明本研究對領域的實質價值。\n"
                    )
                    tail_instr = "（繁體中文、1.1–1.4.x 結構、免強制假設，請以「RQ1：...」或「G1：...」獨立成行呈現核心研究問題／設計目標）"

                system = (
                    f"{TEMPORAL_GUARDRAIL}\n"
                    "你是頂刊論文作者。請嚴格遵守本研究類型設定與 PsychAI 學術論文寫作設計規範，以繁體中文撰寫或修訂高品質的第一版緒論：\n"
                    + sec14_rule
                    + "3. 寧長勿短（目標至少 3,000 繁體中文字，深入比較現有文獻並清楚指出缺口），禁止粗體整句句號當段首小標，APA 6 單槽精選引用。"
                    + profile_prompt
                    + _get_all_writing_skills_prompt()
                    + _get_personal_style_prompt(body)
                )
                if current_intro and (intro_conv or rev_feedback):
                    user_prompt = (
                        f"【目前緒論草稿】\n{current_intro}\n\n"
                        f"【緒論專屬討論歷程（請完整落實雙方已討論的修改共識）】\n{intro_conv}\n\n"
                        + (f"【研究者最新補充修改要求】\n{rev_feedback}\n\n" if rev_feedback else "")
                        + f"請保留原稿中研究者滿意的結構，全面依據上述討論共識修訂這份緒論{tail_instr}："
                    )
                else:
                    user_prompt = f"研究目標：{goal}\n\n前期 Brainstorming 對話紀錄：\n{conv}\n\n請產出結構嚴謹、論述深入的第一版緒論草稿{tail_instr}："
                intro = invoke_model(model, user_prompt, system=system, timeout=180)
                hyps = []
                pat = r"(?:^|\n)\s*[•\-\*]?\s*(H\d+[a-z]?)\s*[：:]\s*(.+)" if en_hyp else r"(?:^|\n)\s*[•\-\*]?\s*((?:RQ|G|H)\d+[a-z]?)\s*[：:]\s*(.+)"
                for m_h in re.finditer(pat, intro):
                    hyps.append({"id": m_h.group(1), "text": m_h.group(2).strip(), "elo": 1620 - len(hyps) * 25, "locked": True, "noDatasetOk": True})
                _append_activity_log({
                    "projectId": pid_hint, "stage": "stage1", "source": "api", "action": "stage1_generate_intro",
                    "detail": f"生成／修訂第一版緒論（{model.get('name')}，共 {len(intro)} 字，萃取 {len(hyps)} 條{'假設' if en_hyp else '目標/問題'}）",
                    "durationMs": int((time.perf_counter() - t0) * 1000),
                })
                return self._send_json({"ok": True, "introDraft": intro, "hypotheses": hyps, "model": model.get("name")})

            if path == "/api/stage2/chat":
                models = body.get("models") or _load_models_list()
                model = _find_model(body.get("modelId", ""), models)
                pid = body.get("projectId") or pid_hint or "my_study_01"
                history = body.get("history") or []
                user_msg = (body.get("message") or "").strip()
                hyps = body.get("hypotheses") or []
                rvals = body.get("researchValues") or []
                intro = (body.get("introDraft") or "").strip()
                current_design = (body.get("currentDesign") or "").strip()
                target_j = (body.get("targetJournal") or "").strip()
                params = body.get("params") or {}
                profile_prompt = _build_research_profile_prompt(body)
                att_block = _format_chat_attachments(body)
                conv = "\n".join(f"{'研究者' if h.get('role') == 'user' else 'AI設計顧問'}: {h.get('text', '')}" for h in history[-10:])
                system = (
                    f"{TEMPORAL_GUARDRAIL}\n"
                    "你是跨領域研究方法、實驗設計與系統架構資深顧問，正在階段 2 以對話方式與研究者反覆討論並敲定研究／實驗設計細節（就像階段 1 Brainstorming 一樣，先討論收斂，最後才由使用者點擊生成完整設計方案）。\n"
                    "請用繁體中文精簡具體回應（320 字內）：先承接階段 1 已鎖定的假設／目標與研究價值，回應使用者的設計構想或疑問，並提出 1–2 個最關鍵的釐清問題（例如實驗範式、對照組／消融實驗、樣本量與 Power、測量工具與防混淆、或案例訪談／系統評測協議）。"
                    + profile_prompt
                    + _get_all_writing_skills_prompt()
                    + _get_personal_style_prompt(body)
                )
                prompt = (
                    f"【目標期刊】{target_j or '未定目標期刊'}\n"
                    f"【階段 1 鎖定假設／問題】\n{json.dumps(hyps[:10], ensure_ascii=False)[:2200]}\n"
                    + (f"【階段 1 預計研究價值】\n{json.dumps(rvals[:6], ensure_ascii=False)[:1500]}\n" if rvals else "")
                    + (f"【階段 1 緒論節錄】\n{intro[:2000]}\n" if intro else "")
                    + f"【目前設計參數】{json.dumps(params, ensure_ascii=False)}\n"
                    + (f"【目前設計草稿（前 2500 字）】\n{current_design[:2500]}\n" if current_design else "")
                    + f"\n【階段 2 設計討論紀錄】\n{conv}\n"
                    + (f"{att_block}\n" if att_block else "")
                    + f"研究者最新訊息：{user_msg}"
                )
                reply = invoke_model(model, prompt, system=system, timeout=150)
                _append_activity_log({
                    "projectId": pid, "stage": "stage2", "source": "api", "action": "stage2_chat",
                    "detail": f"階段 2 實驗設計討論（{model.get('name')}）：{user_msg[:90]}",
                    "durationMs": int((time.perf_counter() - t0) * 1000),
                })
                return self._send_json({"ok": True, "reply": reply, "model": model.get("name")})

            if path == "/api/stage2/generate-design":
                models = body.get("models") or _load_models_list()
                model = _find_model(body.get("modelId", ""), models)
                pid = body.get("projectId") or pid_hint or "demo_moral"
                deliverable = (body.get("deliverable") or "method").strip()  # author_guide | method | prereg
                prereg_platform = (body.get("preregPlatform") or "osf").strip()
                hyps = body.get("hypotheses") or []
                rvals = body.get("researchValues") or []
                intro = (body.get("introDraft") or "").strip()
                target_j = (body.get("targetJournal") or "").strip()
                params = body.get("params") or {}
                design_history = body.get("designHistory") or []
                current_design = (body.get("currentDesign") or "").strip()
                profile_prompt = _build_research_profile_prompt(body)
                conv = "\n".join(f"{'研究者' if h.get('role') == 'user' else 'AI設計顧問'}: {h.get('text', '')}" for h in design_history[-14:])

                # Preserve BOTH the beginning (terminology/framing) AND the ending (1.4 hypotheses) of Chapter 1
                if len(intro) > 6500:
                    intro_ctx = intro[:2600] + "\n\n...（中段略）...\n\n" + intro[-3900:]
                else:
                    intro_ctx = intro

                PREREG_TEMPLATES = {
                    "osf": (
                        "OSF Registries (OSF Preregistration Official Form)",
                        "請嚴格依照 OSF Preregistration 官方 6 大標準欄位逐項填寫（中英雙語標題、內容可直接複製貼上至 osf.io）：\n"
                        "1. Study Information (Title, Description, Hypotheses)\n"
                        "2. Design Plan (Study type, Blinding, Study design, Randomization)\n"
                        "3. Sampling Plan (Existing data, Data collection procedures, Sample size & rationale, Stopping rule)\n"
                        "4. Variables (Manipulated variables, Measured variables, Indices)\n"
                        "5. Analysis Plan (Statistical models, Transformations, Inference criteria, Data exclusion, Missing data, Exploratory analysis)\n"
                        "6. Other (Ethics / IRB / Code & Data Sharing Plan)"
                    ),
                    "aspredicted": (
                        "AsPredicted.org (Wharton Credibility Lab — Official 8 Questions)",
                        "請嚴格依照 AsPredicted.org 官方經典 8 題格式逐題精準填寫（可直接貼進 aspredicted.org）：\n"
                        "Q1. Data collection (Have any data been collected for this study already?)\n"
                        "Q2. Hypothesis (What's the main question being asked or hypothesis being tested?)\n"
                        "Q3. Dependent variable (Describe the key dependent variable(s) specifying how they will be measured)\n"
                        "Q4. Conditions (How many and which conditions will participants be assigned to?)\n"
                        "Q5. Analyses (Specify exactly which analyses you will conduct to examine the main question/hypothesis)\n"
                        "Q6. Outliers and Exclusions (Describe exactly how outliers will be defined and handled, and your rule(s) for excluding observations)\n"
                        "Q7. Sample Size (How many observations will be collected or what will determine sample size?)\n"
                        "Q8. Other (Anything else you would like to pre-register, e.g., secondary analyses, variables collected for exploratory purposes)"
                    ),
                    "prospero": (
                        "PROSPERO (International Prospective Register of Systematic Reviews)",
                        "請嚴格依照 PROSPERO 官方欄位逐項填寫：\n"
                        "1. Review title & Anticipated start/completion dates\n"
                        "2. Review question (PICO/PECO)\n"
                        "3. Searches (Databases, search dates, language/publication restrictions, Boolean strategy)\n"
                        "4. Condition or domain being studied & Participants/population\n"
                        "5. Intervention(s)/exposure(s) & Comparator(s)/control\n"
                        "6. Main outcomes & Additional outcomes\n"
                        "7. Data extraction (selection and coding) & Risk of bias (quality) assessment (e.g., RoB 2 / ROBINS-I)\n"
                        "8. Strategy for data synthesis & Analysis of subgroups/subsets"
                    ),
                    "clinicaltrials": (
                        "ClinicalTrials.gov (Protocol Registration and Results System)",
                        "請嚴格依照 ClinicalTrials.gov 官方結構逐項填寫：\n"
                        "1. Study Identification & Brief/Detailed Description\n"
                        "2. Study Design (Allocation, Intervention Model, Masking, Primary Purpose)\n"
                        "3. Arms and Interventions\n"
                        "4. Primary & Secondary Outcome Measures (with exact Time Frames)\n"
                        "5. Eligibility Criteria (Inclusion / Exclusion Criteria, Age, Sex)\n"
                        "6. Statistical Analysis & Data Monitoring Plan"
                    ),
                    "registered_report": (
                        "Registered Reports (Stage 1 Manuscript Protocol + Design Table)",
                        "請嚴格依照頂刊 Registered Reports Stage 1 規範撰寫，**必須包含完整的 Design Table（Markdown 表格）**，欄位依序為：\n"
                        "| Research Question | Hypothesis | Sampling Plan (Power) | Analysis Plan | Rationale for deciding the sensitivity of the test | Interpretation given different outcomes | Theory that could be shown wrong |\n"
                        "並於表格後附上具體資料排除標準、中立結果檢核（Positive Controls / Outcome-Neutral Tests）與開放資料承諾。"
                    ),
                }

                out_dir = _project_dir(pid) / "outputs"
                out_dir.mkdir(parents=True, exist_ok=True)

                if deliverable == "author_guide":
                    system = (
                        f"{TEMPORAL_GUARDRAIL}\n"
                        "你是資深實驗室總監與研究方法架構師。本次產出對象是**研究者本人與執行團隊（不是期刊審稿人）**。\n"
                        "請根據階段 1 的研究目標與階段 2 的設計討論，撰寫一份**極度詳盡、可直接照表操課的《研究設計詳細說明與執行手冊（Author Design Guide & SOP）》**（繁體中文，目標 3,500–5,500 字）：\n"
                        "1. **設計決策總覽與取捨理由**：為什麼選這個範式／對照組／模型／樣本量，以及當初討論過但捨棄的替代方案與理由。\n"
                        "2. **端到端執行 SOP 與實驗／系統操作細則**：包含刺激準備、施測或系統部署步驟、指導語草稿、計時與隨機化流程、資料夾與欄位命名規範。\n"
                        "3. **變數編碼簿（Codebook）與品質控制檢核表**：逐一列出所有自變項、依變項、控制變項、排除標準、異常值處理與資料洩漏防呆清單。\n"
                        "4. **潛在風險與應急預案（Plan B）**：收案不足、評分者一致性偏低、模型收斂或場域干擾時的具體應對方案。\n"
                        "5. **執行時程與檢核里程碑**。"
                        + profile_prompt
                    )
                    tail_cmd = "請直接輸出詳盡的《研究設計詳細說明與執行手冊（給作者與團隊執行用）》（繁體中文，豐富細節與操作檢核表）："
                    out_file = out_dir / "Stage2_Author_Design_Guide.md"
                    log_label = "給作者看的研究設計詳細說明"
                elif deliverable == "prereg":
                    plat_name, plat_spec = PREREG_TEMPLATES.get(prereg_platform, PREREG_TEMPLATES["osf"])
                    system = (
                        f"{TEMPORAL_GUARDRAIL}\n"
                        f"你是頂刊預註冊（Pre-Registration）專家。使用者已選定預註冊平台：**{plat_name}**。\n"
                        f"{plat_spec}\n"
                        "要求：內容必須與階段 1 鎖定假設及階段 2 討論定案的設計細節 100% 一致，所有決策規則（抽樣停止點、排除標準、主分析與探索性分析界線）必須明確無模糊空間，方便研究者直接複製貼上提交預註冊。"
                        + profile_prompt
                    )
                    tail_cmd = f"請依 **{plat_name}** 官方標準欄位，產出完整可直接提交的預註冊內容："
                    out_file = out_dir / f"PREREG_{prereg_platform}.md"
                    log_label = f"預註冊內容（{plat_name}）"
                else:
                    # deliverable == "method" -> Formal Academic Paper Chapter 2 (STRICT continuity, ZERO hypothesis repetition!)
                    system = (
                        f"{TEMPORAL_GUARDRAIL}\n"
                        "你是心理學、行為科學與計算社會科學頂刊（如 Psychological Science, Nature Human Behaviour, Behavior Research Methods）資深論文主筆。\n"
                        "【核心任務：直接撰寫正式學術論文「第二章 研究方法（Method）」全文——嚴格承接第一章緒論，絕不重複第一章已寫內容！】\n"
                        "1. **嚴格承接第一章且零重複（最高鐵律）**：\n"
                        "   - 第一章（1.1–1.4）已經完整交代了研究背景、理論缺口與各條假設（H1、H2、H3...）的完整陳述。\n"
                        "   - **第二章絕對禁止再次把研究假設（H1：...、H2：...）整句重抄或重新列出！也禁止重講研究動機與文獻回顧！**\n"
                        "   - 若方法段落需要回指假設，只能自然簡潔地寫「為檢驗前述 H1 與 H2，本研究採用…」或「針對 H1 所關注之構念，本研究以…操作化測量」。\n"
                        "   - 必須完全沿用第一章使用的專有名詞、構念名稱、英文縮寫與學術語氣，讓讀者從第一章最後一段無縫讀進 `## 2. 研究方法`。\n"
                        "2. **正式學術散文體（Prose-First）**：以連貫嚴謹的頂刊論文段落撰寫，嚴禁寫成條列式計畫書或會議大綱，嚴禁「**粗體整句加句號。**」段首小標。\n"
                        "3. **篇幅深度（寧長勿短）**：目標 **3,500–5,000 繁體中文字**，詳述抽樣與檢定力推導、刺激材料與操作型定義、施測與盲評程序、防混淆／防洩漏控制與統計分析模型。\n"
                        "4. **章節結構**：\n"
                        "   - 實證研究：2.1 研究設計概覽 → 2.2 研究參與者與抽樣檢定力 → 2.3 研究材料、測量工具與變項操作型定義 → 2.4 研究程序與倫理／盲評控制 → 2.5 資料前處理與統計分析策略。\n"
                        "   - 資訊系統／工程案例：2.1 系統架構設計概覽 → 2.2 核心模組與技術實作細節 → 2.3 實作環境與工程防呆機制 → 2.4 評測基準、對照／消融設計或場域部署方案 → 2.5 評估指標與可重現性規範。\n"
                        "   - 心理諮商／商業／教學案例：2.1 研究典範與個案選取 → 2.2 個案場域與背景脈絡 → 2.3 概念化／介入與觀察架構 → 2.4 資料蒐集與三角驗證 → 2.5 質性信實度與倫理保密規範。"
                        + profile_prompt
                        + _get_all_writing_skills_prompt()
                    )
                    tail_cmd = (
                        "請直接從 `## 2. 研究方法` 開始撰寫正式學術論文第二章全文（繁體中文，目標 3,500–5,000 字，正式學術散文體，"
                        "**嚴格承接上方第一章緒論末尾語氣與術語，絕不可重複列出 H1/H2/H3 假設全文或重講緒論背景**，勿加多餘開場白）："
                    )
                    out_file = out_dir / "Stage2_Method_Chapter.md"
                    log_label = "正式論文第二章（研究方法）"

                prompt = (
                    f"【目標期刊】{target_j or '未定目標期刊'}\n"
                    f"【第一章 緒論內容（請嚴格承接其術語、文風與結尾脈絡；若產出方法章節則勿重複其內容）】\n{intro_ctx}\n\n"
                    + (f"【階段 1 鎖定假設編號對照（僅供回指編號，寫方法章節時勿整句重抄）】\n{json.dumps(hyps, ensure_ascii=False, indent=2)[:2200]}\n\n" if hyps else "")
                    + (f"【階段 1 預計研究價值】\n{json.dumps(rvals, ensure_ascii=False, indent=2)[:1500]}\n\n" if rvals else "")
                    + f"【目前設計參數】\n{json.dumps(params, ensure_ascii=False, indent=2)}\n\n"
                    + (f"【本產出上一版草稿（請保留滿意段落並落實最新討論修改）】\n{current_design[:4500]}\n\n" if current_design else "")
                    + (f"【階段 2 設計討論歷程（請完整落實雙方共識）】\n{conv}\n\n" if conv else "")
                    + tail_cmd
                )
                design_text = invoke_model(model, prompt, system=system, timeout=240)
                out_file.write_text(design_text + "\n", encoding="utf-8")
                _append_activity_log({
                    "projectId": pid, "stage": "stage2", "source": "api", "action": f"stage2_generate_{deliverable}",
                    "detail": f"生成階段 2【{log_label}】（{model.get('name')}，共 {len(design_text)} 字）",
                    "durationMs": int((time.perf_counter() - t0) * 1000),
                })
                return self._send_json({
                    "ok": True,
                    "deliverable": deliverable,
                    "preregPlatform": prereg_platform,
                    "designText": design_text,
                    "savedFile": _to_display_path(out_file),
                    "model": model.get("name"),
                })

            if path == "/api/datasets/save":
                from dataset_registry import load_shared_datasets, save_shared_datasets
                data = load_shared_datasets()
                action = (body.get("action") or "add").strip()
                ds_list = data.get("datasets") or []
                if action == "delete":
                    del_id = str(body.get("id") or "")
                    ds_list = [d for d in ds_list if d.get("id") != del_id]
                elif action == "add":
                    item = body.get("dataset") if isinstance(body.get("dataset"), dict) else {}
                    if not item.get("name") or not item.get("path"):
                        return self._send_json({"error": "請填寫資料集名稱與路徑"}, 400)
                    item.setdefault("id", f"ds_custom_{int(time.time())}")
                    item.setdefault("location", "local")
                    item.setdefault("status", "unknown")
                    ds_list.insert(0, item)
                elif action == "replace" and isinstance(body.get("datasets"), list):
                    ds_list = body["datasets"]
                data["datasets"] = ds_list
                save_shared_datasets(data)
                _append_activity_log({
                    "projectId": pid_hint, "stage": "stage3", "source": "api", "action": f"datasets_{action}",
                    "detail": f"更新跨專案共用資料集清單（action={action}，目前共 {len(ds_list)} 組）",
                    "durationMs": int((time.perf_counter() - t0) * 1000),
                })
                return self._send_json({"ok": True, **data})

            if path == "/api/datasets/check-status":
                from dataset_registry import probe_all_datasets
                data = probe_all_datasets()
                online_cnt = sum(1 for d in (data.get("datasets") or []) if d.get("status") == "online")
                total_cnt = len(data.get("datasets") or [])
                _append_activity_log({
                    "projectId": pid_hint, "stage": "stage3", "source": "api", "action": "datasets_check_status",
                    "detail": f"即時檢測跨專案資料集狀態：{online_cnt}/{total_cnt} 組可用（涵蓋本機 / 外接硬碟 / 遠端伺服器）",
                    "durationMs": int((time.perf_counter() - t0) * 1000),
                })
                return self._send_json({"ok": True, **data})

            if path == "/api/stage3/chat":
                from dataset_registry import load_shared_datasets
                models = body.get("models") or _load_models_list()
                model = _find_model(body.get("modelId", ""), models)
                pid = body.get("projectId") or pid_hint or "my_study_01"
                mode = (body.get("mode") or "chat").strip()  # auto_match | chat
                history = body.get("history") or []
                user_msg = (body.get("message") or "").strip()
                hyps = body.get("hypotheses") or []
                method_txt = (body.get("methodText") or "").strip()
                intro_txt = (body.get("introDraft") or "").strip()
                selected_ids = body.get("selectedSharedIds") or []
                shared_data = load_shared_datasets()
                all_ds = shared_data.get("datasets") or []
                profile_prompt = _build_research_profile_prompt(body)
                att_block = _format_chat_attachments(body)

                ds_catalog_str = "\n".join(
                    f"- ID={d.get('id')} | 名稱={d.get('name')} | 位置={d.get('hostLabel') or d.get('location')} | 狀態={d.get('status','unknown')} | 模態={','.join(d.get('modalities') or [])} | 規模={d.get('n','-')} | 說明={d.get('note','')}"
                    for d in all_ds
                )

                if mode == "auto_match":
                    system = (
                        f"{TEMPORAL_GUARDRAIL}\n"
                        "你是心理學與多模態資料工程顧問。請先盤點使用者「跨專案共用資料集總庫」中**已經擁有**的資料集，根據本研究的階段 1 假設／緒論與階段 2 研究方法：\n"
                        "1. 自動挑選出最相關、應該先列入本專案的既有資料集 ID 列表（`recommendedIds`）。\n"
                        "2. 用親切精簡的繁體中文向使用者說明「我已先幫你把哪幾組現有資料庫列入左側清單（並標註它們在 本機 / 外接硬碟 / 遠端伺服器 的狀態）」，接著**主動反問使用者還需要補充什麼資料**（例如：是否還需自收實驗樣本、從 OSF/HuggingFace 補抓新公開集、或插入 U 盤 `F:`）。\n"
                        "請回傳嚴格 JSON 物件（包在 ```json ... ``` 內）：\n"
                        '{"recommendedIds": ["ds_local_01", "ds_remote_01"], "reply": "繁體中文說明與追問"}'
                        + profile_prompt
                    )
                    prompt = (
                        f"【跨專案共用資料集總庫（現有資源）】\n{ds_catalog_str}\n\n"
                        f"【階段 1 假設／問題】\n{json.dumps(hyps[:8], ensure_ascii=False)}\n\n"
                        f"【階段 2 研究方法節錄】\n{method_txt[:2500]}\n\n"
                        f"【階段 1 緒論節錄】\n{intro_txt[:1500]}"
                    )
                    raw = invoke_model(model, prompt, system=system, timeout=150)
                    jm = re.search(r"```json\s*([\s\S]*?)```", raw)
                    jstr = jm.group(1).strip() if jm else raw.strip()
                    try:
                        obj = json.loads(jstr)
                        rec_ids = [x for x in (obj.get("recommendedIds") or []) if any(d.get("id") == x for d in all_ds)]
                        reply = str(obj.get("reply") or "").strip()
                    except Exception:
                        rec_ids = []
                        reply = raw[:1200]
                    _append_activity_log({
                        "projectId": pid, "stage": "stage3", "source": "api", "action": "stage3_auto_match",
                        "detail": f"大模型自動盤點並列入 {len(rec_ids)} 組既有資料集（{model.get('name')}）",
                        "durationMs": int((time.perf_counter() - t0) * 1000),
                    })
                    return self._send_json({"ok": True, "recommendedIds": rec_ids, "reply": reply, "model": model.get("name")})

                conv = "\n".join(f"{'研究者' if h.get('role') == 'user' else 'AI資料顧問'}: {h.get('text', '')}" for h in history[-10:])
                system = (
                    f"{TEMPORAL_GUARDRAIL}\n"
                    "你是心理學與計算社會科學數據收集顧問，正在階段 3 與研究者討論「除了現有共用資料庫之外，還需要補充什麼資料、怎麼取得或收案」。\n"
                    "請用繁體中文精簡具體回覆（320 字內）：優先檢查上方共用總庫避免重複下載；若需新增外部公開集或自收實驗，給出具體建議與防洩漏注意事項。"
                    + profile_prompt
                )
                prompt = (
                    f"【跨專案共用資料集總庫】\n{ds_catalog_str}\n\n"
                    f"【本專案目前已列入 ID】{selected_ids}\n"
                    f"【討論紀錄】\n{conv}\n"
                    + (f"{att_block}\n" if att_block else "")
                    + f"研究者最新訊息：{user_msg}"
                )
                reply = invoke_model(model, prompt, system=system, timeout=150)
                return self._send_json({"ok": True, "reply": reply, "model": model.get("name")})

            if path == "/api/stage3/compare-design-datasets":
                from dataset_registry import load_shared_datasets
                models = body.get("models") or _load_models_list()
                model = _find_model(body.get("modelId", ""), models)
                pid = body.get("projectId") or pid_hint or "my_study_01"
                method_txt = (body.get("methodText") or "").strip()
                guide_txt = (body.get("authorGuideText") or "").strip()
                design_conv = (body.get("designChatText") or "").strip()
                intro_txt = (body.get("introDraft") or "").strip()
                shared_data = load_shared_datasets()
                all_ds = shared_data.get("datasets") or []

                design_corpus = "\n\n".join(x for x in [
                    f"【2.2 論文方法章節】\n{method_txt[:4500]}" if method_txt else "",
                    f"【2.1 作者版設計詳解】\n{guide_txt[:3500]}" if guide_txt else "",
                    f"【2.1 設計討論紀錄】\n{design_conv[:2500]}" if design_conv else "",
                    f"【1.2 緒論節錄】\n{intro_txt[:1500]}" if intro_txt else "",
                ] if x)
                if not design_corpus.strip():
                    return self._send_json({"error": "階段 2 尚無實驗設計討論或方法文稿，請先在階段 2 討論或生成設計後再比對！"}, 400)

                ds_catalog_str = "\n".join(
                    f"- ID={d.get('id')} | 名稱={d.get('name')} | 位置={d.get('hostLabel') or d.get('location')} | 路徑={d.get('path')} | 狀態={d.get('status','unknown')}"
                    for d in all_ds
                )
                system = (
                    f"{TEMPORAL_GUARDRAIL}\n"
                    "你是嚴謹的科研資料工程師。請仔細閱讀使用者在「階段 2 實驗設計（含討論、作者詳解、方法章節）」中**所有提到的公開數據集**（如 MELD, CH-SIMS-v2, MU3D, IEMOCAP, DAIC-WOZ, RAVDESS, CASME3, OSF 資料集等；排除純實驗自收資料），\n"
                    "並逐一與下方「跨專案共用資料集總庫」做精確比對，區分成兩類：\n"
                    "1. `have`: 階段 2 有提到，且**共用總庫中已經有**的資料集（請填對應的 `sharedId`）。\n"
                    "2. `need`: 階段 2 有提到，但**共用總庫中還沒有、需要去尋找或下載**的公開數據集（填 `name`, `purpose`, `suggestedSource`）。\n"
                    "請回傳嚴格 JSON 物件（包在 ```json ... ``` 內）：\n"
                    '{"summary": "一句繁中總結（共從實驗設計抓出 X 個公開數據集：Y 個已有、Z 個需找）", "have": [{"name": "MELD", "sharedId": "ds_remote_01", "purpose": "階段 2 用途簡述"}], "need": [{"name": "IEMOCAP", "purpose": "階段 2 用途簡述", "suggestedSource": "USC SAIL / HuggingFace"}]}'
                )
                prompt = f"【跨專案共用資料集總庫】\n{ds_catalog_str}\n\n【階段 2 實驗設計全文與討論】\n{design_corpus}"
                raw = invoke_model(model, prompt, system=system, timeout=150)
                jm = re.search(r"```json\s*([\s\S]*?)```", raw)
                jstr = jm.group(1).strip() if jm else raw.strip()
                try:
                    obj = json.loads(jstr)
                except Exception:
                    obj = {"summary": raw[:240], "have": [], "need": []}

                ds_by_id = {d.get("id"): d for d in all_ds}
                have_out = []
                for h in (obj.get("have") or []):
                    sid = str(h.get("sharedId") or "")
                    matched = ds_by_id.get(sid)
                    if not matched:
                        # Fallback name match
                        hn = str(h.get("name") or "").lower()
                        matched = next((d for d in all_ds if hn and (hn in str(d.get("name", "")).lower() or hn in str(d.get("path", "")).lower())), None)
                    if matched:
                        have_out.append({
                            "name": h.get("name") or matched.get("name"),
                            "sharedId": matched.get("id"),
                            "hostLabel": matched.get("hostLabel") or matched.get("location"),
                            "path": matched.get("path"),
                            "status": matched.get("status", "unknown"),
                            "purpose": h.get("purpose") or "",
                        })
                    else:
                        obj.setdefault("need", []).append({
                            "name": h.get("name") or "未命名公開數據集",
                            "purpose": h.get("purpose") or "",
                            "suggestedSource": "OSF / HuggingFace",
                        })

                need_out = [
                    {
                        "name": str(n.get("name") or "").strip(),
                        "purpose": str(n.get("purpose") or "").strip(),
                        "suggestedSource": str(n.get("suggestedSource") or "OSF / HuggingFace").strip(),
                    }
                    for n in (obj.get("need") or [])
                    if str(n.get("name") or "").strip()
                ]
                _append_activity_log({
                    "projectId": pid, "stage": "stage3", "source": "api", "action": "stage3_compare_design_datasets",
                    "detail": f"比對階段 2 公開數據集：已有 {len(have_out)} 個、需找 {len(need_out)} 個（{model.get('name')}）",
                    "durationMs": int((time.perf_counter() - t0) * 1000),
                })
                return self._send_json({
                    "ok": True,
                    "summary": obj.get("summary") or f"共從階段 2 實驗設計萃取出 {len(have_out) + len(need_out)} 個公開數據集：{len(have_out)} 個已有、{len(need_out)} 個需要尋找。",
                    "have": have_out,
                    "need": need_out,
                    "model": model.get("name"),
                })

            if path == "/api/datasets/keys":
                from dataset_acquirer import save_dataset_keys
                status = save_dataset_keys(body)
                _append_activity_log({
                    "projectId": pid_hint, "stage": "settings", "source": "api", "action": "datasets_save_keys",
                    "detail": f"更新公開資料集平台 API Keys（HF={status.get('hfTokenSet')}, Kaggle={status.get('kaggleKeySet')}, OSF={status.get('osfTokenSet')}, Zenodo={status.get('zenodoTokenSet')}）",
                    "durationMs": int((time.perf_counter() - t0) * 1000),
                })
                return self._send_json({"ok": True, **status})

            if path == "/api/stage3/acquire-dataset":
                from dataset_acquirer import acquire_public_dataset
                pid = body.get("projectId") or pid_hint or "my_study_01"
                query = (body.get("query") or "").strip()
                auto_dl = bool(body.get("autoDownload", True))
                candidate = body.get("candidate") if isinstance(body.get("candidate"), dict) else None
                res = acquire_public_dataset(query=query, auto_download=auto_dl, candidate=candidate)
                if not res.get("ok"):
                    return self._send_json({"error": res.get("error") or "取得公開數據集失敗"}, 400)
                _append_activity_log({
                    "projectId": pid, "stage": "stage3", "source": "api", "action": "stage3_acquire_dataset",
                    "detail": f"工具自動取得公開數據集「{query or (candidate or {}).get('title', '')}」：downloaded={res.get('downloaded')}（候選 {len(res.get('candidates') or [])} 筆）",
                    "durationMs": int((time.perf_counter() - t0) * 1000),
                })
                return self._send_json(res)

            if path == "/api/stage3/upload":
                pid = body.get("projectId", "demo_moral")
                filename = Path(body.get("filename", "upload.csv")).name
                origin = body.get("origin", "步驟二實驗自收數據")
                content_b64 = body.get("contentBase64", "")
                raw = base64.b64decode(content_b64) if content_b64 else b""
                up_dir = _project_dir(pid) / "uploads"
                up_dir.mkdir(parents=True, exist_ok=True)
                dst = up_dir / filename
                dst.write_bytes(raw)
                ext = dst.suffix.lstrip(".").upper() or "FILE"
                if ext == "CSV" and raw:
                    prof = _profile_csv_bytes(raw, filename)
                    item = {
                        "id": f"U_{int(datetime.datetime.now().timestamp())}",
                        "name": filename,
                        "origin": origin,
                        "format": f"CSV ({prof['n_cols']}欄, 缺失 {prof['missingPct']}%)",
                        "n": prof["n"],
                        "modalities": ["Tabular"],
                        "groupKey": prof["groupKey"],
                        "status": "ready",
                        "savedPath": str(dst),
                        "profile": prof,
                    }
                else:
                    mods = ["Video", "Audio"] if ext in ("MP4", "MOV", "AVI") else ["Audio"] if ext in ("WAV", "MP3") else ["Tabular"]
                    item = {
                        "id": f"U_{int(datetime.datetime.now().timestamp())}",
                        "name": filename,
                        "origin": origin,
                        "format": f"{ext} ({round(len(raw)/1024, 1)} KB)",
                        "n": 1,
                        "modalities": mods,
                        "groupKey": "participant_id",
                        "status": "ready",
                        "savedPath": str(dst),
                    }
                _append_activity_log({
                    "projectId": pid, "stage": "stage3", "source": "api", "action": "stage3_upload",
                    "detail": f"上傳本機檔案：{filename}（{origin}，{item['format']}，N={item['n']}）",
                    "durationMs": int((time.perf_counter() - t0) * 1000),
                    "meta": {"filename": filename, "origin": origin, "n": item["n"], "groupKey": item["groupKey"]},
                })
                return self._send_json({"ok": True, "item": item})

            if path == "/api/stage4/diagnose":
                pid = body.get("projectId", "my_study_01")
                local_folder = (body.get("localFolderPath") or "").strip()
                models = body.get("models") or _load_models_list()
                try:
                    model = _find_model(body.get("modelId", ""), models)
                except Exception:
                    model = None
                datasets = body.get("datasets") or []
                hyps = body.get("hypotheses") or []
                design_text = str(body.get("designText") or "")[:6000]
                intro_excerpt = str(body.get("introDraft") or "")[:3000]

                # Only inspect Stage 3 registered dataset paths (never peek at baseline/reference folders)
                inventory_lines: List[str] = []
                ext_counts: Dict[str, int] = {}
                scan_roots: List[Path] = []
                for ds in datasets:
                    dp = str((ds or {}).get("path") or "").strip()
                    if dp and not dp.startswith("/mnt/usb/") and not dp.startswith("/home/"):
                        try:
                            p = _resolve_local_path(dp)
                            if p.exists():
                                scan_roots.append(p)
                        except Exception:
                            pass
                seen_roots = set()
                for root in scan_roots:
                    rkey = str(root.resolve())
                    if rkey in seen_roots:
                        continue
                    seen_roots.add(rkey)
                    if root.is_file():
                        ext = root.suffix.lower() or "file"
                        ext_counts[ext] = ext_counts.get(ext, 0) + 1
                        inventory_lines.append(f"- [FILE] {root.name}")
                        continue
                    for dirpath, dirnames, filenames in os.walk(root):
                        dirnames[:] = [d for d in sorted(dirnames) if not d.startswith(".") and d not in ("psychai_outputs", "03_Reference_Baseline")]
                        rel_dir = Path(dirpath).relative_to(root).as_posix()
                        by_ext: Dict[str, List[str]] = {}
                        for fn in sorted(filenames):
                            if fn.startswith(".") or fn.startswith("~$"):
                                continue
                            ex = Path(fn).suffix.lower() or "other"
                            ext_counts[ex] = ext_counts.get(ex, 0) + 1
                            by_ext.setdefault(ex, []).append(fn)
                        if by_ext:
                            parts_desc = []
                            for ex, fns in by_ext.items():
                                if len(fns) <= 4:
                                    parts_desc.append(f"{ex}({len(fns)}): {', '.join(fns)}")
                                else:
                                    parts_desc.append(f"{ex}({len(fns)}): {fns[0]}, {fns[1]} ... {fns[-1]}")
                            inventory_lines.append(f"- {root.name}/{rel_dir}/ => " + " ; ".join(parts_desc))
                        if len(inventory_lines) >= 45:
                            break

                has_video = ext_counts.get(".mp4", 0) + ext_counts.get(".mov", 0) + ext_counts.get(".avi", 0) > 0
                has_xlsx_csv = ext_counts.get(".xlsx", 0) + ext_counts.get(".csv", 0) > 0
                inv_summary = "\n".join(inventory_lines) if inventory_lines else "（尚未掃描到本機檔案，請確認階段 3 路徑）"

                TOOLBOX_SCHEMA = {
                    "unimodal": ["facial", "audio", "text", "eye_tracking", "thermal", "pose", "gait", "cardiac", "eda"],
                    "psychometrics": ["irr_alpha", "efa_cfa", "irt", "psych_network"],
                    "stats": ["anova_lmm", "hierarchical_reg", "sem_lavaan", "mediation", "corr_partial", "nonparam_group"],
                    "multimodal": ["early", "late", "stacking", "weighted_attention"],
                    "ml": ["rf_model", "gbdt_model", "svm_model", "mlp_model", "knn_model", "naive_bayes", "decision_tree", "logreg_l2", "ridge_lasso", "kmeans_cluster", "hierarchical_cluster", "dbscan_cluster", "pca_reduce", "q_learning", "multi_armed_bandit"],
                    "llm": ["zero_shot", "cot", "knowledge_inj", "few_shot", "agentic", "lora_sft", "head_ft"],
                }

                # Deterministic fallback plan mapped 1-to-1 to the 6 Manual Toolboxes (可直接執行，亦可手動複現)
                plan: Dict[str, Any] = {
                    "summary": f"實際掃描階段 3 檔案（共 {sum(ext_counts.values())} 檔：{', '.join(f'{k}:{v}' for k,v in sorted(ext_counts.items())) or '無'}）與階段 1 的 {len(hyps)} 條研究假設。以下每一個建議步驟皆直接對應「手動數據分析」的 6 大工具箱項目，可直接點「▶ 執行」或「🧭 帶入手動工具箱」手動複現。",
                    "recommendedStats": ["anova_lmm", "hierarchical_reg", "sem_lavaan"],
                    "recommendedExps": ["zero_shot", "cot", "knowledge_inj", "agentic"],
                    "recommendedMl": ["rf_model", "svm_model", "knn_model", "mlp_model"],
                    "recommendedSafeguards": ["disentangle", "asr_redact", "shuffle_id"],
                    "scannedInventory": inventory_lines[:30],
                    "extCounts": ext_counts,
                    "steps": [
                        {
                            "id": "step1_psychometrics",
                            "title": "步驟 1｜評分者信度 (ICC / α) 與量表因素結構檢核",
                            "toolbox": "psychometrics",
                            "items": ["irr_alpha", "efa_cfa"],
                            "runMode": "full",
                            "goal": "檢驗人類評分者信度（ICC(A,k)）與自評情緒量表構念效度，確立後續建模的測量基準。",
                            "manualPath": "手動複現：切至「🧠 心理測量」→ 勾選 評分者信度 (ICC / α)、探索性因素分析 (EFA / CFA) → 點「🚀 開始執行已選心理測量」。",
                        },
                        {
                            "id": "step2_unimodal",
                            "title": "步驟 2｜單模態行為特徵提取（視覺表情＋語音聲學＋文本）",
                            "toolbox": "unimodal",
                            "items": ["facial", "audio", "text"] if has_video else ["text"],
                            "runMode": "pilot",
                            "goal": "從階段 3 原始影音與逐字稿提取 FACS 面部動作單元、GeMAPS 聲學韻律與文本特徵，並自動建立單變量視覺化。",
                            "manualPath": "手動複現：切至「🎯 單模態分析」→ 勾選 面部表情識別、語音聲學、文本詞典 → 先點「🧪 試跑已選」確認後再點「🚀 完整執行已選」。",
                        },
                        {
                            "id": "step3_stats",
                            "title": "步驟 3｜傳統推論統計（組間 ANOVA ＋ 階層迴歸 ＋ SEM 路徑圖）",
                            "toolbox": "stats",
                            "items": ["anova_lmm", "hierarchical_reg", "sem_lavaan"],
                            "runMode": "full",
                            "goal": "檢驗階段 1 研究假設：組間差異（ANOVA）、多模態特徵對情緒的增量解釋力（ΔR²）與標準化路徑關係。",
                            "manualPath": "手動複現：切至「📊 統計方法」→ 確認前文對應的 IV/M/DV → 勾選 ANOVA、階層迴歸、路徑分析/SEM → 點「🚀 開始執行已選統計分析」。",
                        },
                        {
                            "id": "step4_ml",
                            "title": "步驟 4｜監督式機器學習基準（Group-Disjoint CV ＋ 2D 切割邊界）",
                            "toolbox": "ml",
                            "paradigm": "supervised",
                            "items": ["rf_model", "svm_model", "knn_model", "mlp_model"],
                            "runMode": "pilot",
                            "goal": "以嚴格受試者隔離交叉驗證建立多模態分類基準，檢視 2D PCA 決策切割線、訓練過擬合曲線與 4×4 混淆矩陣。",
                            "manualPath": "手動複現：切至「🤖 機器學習 → 🎯 監督式學習」→ 選定輸出目標 Y（或使用 2×2 連續轉分組）→ 勾選 RF、SVM、KNN、MLP → 執行 3-Fold/5-Fold CV。",
                        },
                        {
                            "id": "step5_llm",
                            "title": "步驟 5｜多模態大模型策略漸進評測（Zero-Shot → CoT → 知識注入 → Agentic）",
                            "toolbox": "llm",
                            "modalities": ["text", "vision", "audio", "thermal"] if has_video else ["text"],
                            "items": ["zero_shot", "cot", "knowledge_inj", "agentic"],
                            "runMode": "pilot",
                            "goal": "以目標大模型進行原生模態＋非原生特徵轉文字推理，比較不同提示與多代理策略的分類準確率與推理透明度。",
                            "manualPath": "手動複現：切至「✨ 大模型分析」→ 選目標大模型與輸入模態 → 勾選 Zero-Shot、CoT、Knowledge Injection、Agentic → 先點「🧪 試跑已選」。",
                        },
                    ],
                }

                if model:
                    diag_sys = (
                        f"{TEMPORAL_GUARDRAIL}\n"
                        "你是心理計量與多模態 AI 方法學專家。請根據使用者「階段 1 假設」、「階段 2 研究方法」與「階段 3 實際檔案」，"
                        "規劃一套 **3–5 步、每一步都嚴格對應本工具「手動數據分析 6 大工具箱」** 的可執行分析計畫（讓使用者可直接執行，也能到手動工具箱完全複現）。\n"
                        "可用 toolbox 與合法 items 代碼（只能從下列代碼挑選，不可自創代碼）：\n"
                        f"{json.dumps(TOOLBOX_SCHEMA, ensure_ascii=False)}\n"
                        "請只輸出合法 JSON 物件：\n"
                        '{"summary": "2-3句繁體中文診斷說明", '
                        '"steps": [{"id": "step1", "title": "步驟標題", "toolbox": "psychometrics|unimodal|stats|multimodal|ml|llm", '
                        '"items": ["合法代碼1", "合法代碼2"], "runMode": "pilot|full", '
                        '"paradigm": "supervised(僅ml時)", "strategy": "late(僅multimodal時)", "modalities": ["text","vision"](僅llm時), '
                        '"goal": "對應階段1/2哪條假設與目的", "manualPath": "手動複現操作路徑說明"}]}'
                    )
                    diag_user = (
                        f"=== 階段 1 假設 ({len(hyps)} 條) ===\n{json.dumps(hyps, ensure_ascii=False)}\n\n"
                        f"=== 階段 1 緒論摘錄 ===\n{intro_excerpt}\n\n"
                        f"=== 階段 2 研究方法 ===\n{design_text}\n\n"
                        f"=== 階段 3 實際掃描到的本機檔案 ===\n{inv_summary}\n\n"
                        f"=== 階段 3 登記資料集 ===\n{json.dumps(datasets, ensure_ascii=False)[:3000]}"
                    )
                    try:
                        raw_diag = invoke_model(model, diag_user, system=diag_sys, timeout=120)
                        m_j = re.search(r"\{[\s\S]*\}", raw_diag or "")
                        if m_j:
                            parsed = json.loads(m_j.group(0))
                            if isinstance(parsed.get("summary"), str) and parsed["summary"].strip():
                                plan["summary"] = parsed["summary"].strip()
                            raw_steps = parsed.get("steps")
                            if isinstance(raw_steps, list) and raw_steps:
                                clean_steps = []
                                for idx_s, sp in enumerate(raw_steps):
                                    if not isinstance(sp, dict):
                                        continue
                                    tb = str(sp.get("toolbox") or "").strip().lower()
                                    if tb == "psych":
                                        tb = "psychometrics"
                                    if tb not in TOOLBOX_SCHEMA:
                                        continue
                                    valid_set = set(TOOLBOX_SCHEMA[tb])
                                    items_clean = [str(x) for x in (sp.get("items") or []) if str(x) in valid_set]
                                    if tb == "multimodal" and not items_clean:
                                        items_clean = [str(sp.get("strategy") or "late")]
                                    if not items_clean:
                                        continue
                                    clean_steps.append({
                                        "id": str(sp.get("id") or f"step_{idx_s + 1}"),
                                        "title": str(sp.get("title") or f"步驟 {idx_s + 1}"),
                                        "toolbox": tb,
                                        "items": items_clean,
                                        "runMode": "pilot" if str(sp.get("runMode") or "").lower() == "pilot" else "full",
                                        "paradigm": str(sp.get("paradigm") or "supervised"),
                                        "strategy": str(sp.get("strategy") or (items_clean[0] if tb == "multimodal" else "late")),
                                        "modalities": sp.get("modalities") if isinstance(sp.get("modalities"), list) else ["text", "vision", "audio"],
                                        "goal": str(sp.get("goal") or ""),
                                        "manualPath": str(sp.get("manualPath") or ""),
                                    })
                                if clean_steps:
                                    plan["steps"] = clean_steps
                            plan["model"] = model.get("name") or "llm"
                    except Exception:
                        plan["model"] = "deterministic_fallback"
                else:
                    plan["model"] = "deterministic_fallback"

                _append_activity_log({
                    "projectId": pid, "stage": "stage4", "source": "api", "action": "stage4_diagnose",
                    "detail": f"依階段 1–3 數據與假設規劃 {len(plan['steps'])} 步分析建議（{plan.get('model')}）",
                    "durationMs": int((time.perf_counter() - t0) * 1000),
                })
                return self._send_json({"ok": True, "plan": plan, "recommendation": plan["summary"], "model": plan.get("model")})

            if path == "/api/stage4/chat":
                pid = body.get("projectId", "my_study_01")
                models = body.get("models") or _load_models_list()
                model = _find_model(body.get("modelId", ""), models)
                history = body.get("history") or []
                user_msg = (body.get("message") or "").strip()
                current_plan = body.get("currentPlan") or {}
                hyps = body.get("hypotheses") or []
                design_text = str(body.get("designText") or "")[:4000]
                datasets = body.get("datasets") or []
                conv = "\n".join(f"{'研究者' if h.get('role') == 'user' else 'AI分析師'}: {h.get('text', '')}" for h in history[-8:])
                chat_sys = (
                    f"{TEMPORAL_GUARDRAIL}\n"
                    "你是心理學與計算社會科學的資深「數據分析與方法學顧問」。\n"
                    "你只知道使用者在階段 1–3 輸入的研究假設、實驗方法與已收集數據，正在與研究者討論階段 4 的分析方案。\n"
                    "請用繁體中文專業、精簡地回應研究者的討論或補充需求；如果研究者要求新增、修改或細化分析步驟，"
                    "請在回覆最後附上一個 ```json ... ``` 區塊，格式為：\n"
                    '{"updatedSteps": [{"id": "step1", "title": "步驟標題", "goal": "本步驟目標", "instruction": "具體給 Python 引擎執行的指令（讀階段 3 原始檔、寫入 psychai_outputs/metrics/master_results.json）"}]}\n'
                    "（若只是純觀念討論不需改動步驟，可不附 JSON 區塊。）"
                )
                chat_user = (
                    f"=== 階段 1 假設 ===\n{json.dumps(hyps, ensure_ascii=False)[:2000]}\n\n"
                    f"=== 階段 2 方法 ===\n{design_text}\n\n"
                    f"=== 階段 3 數據清單 ===\n{json.dumps(datasets, ensure_ascii=False)[:2000]}\n\n"
                    f"=== 目前分析步驟 ===\n{json.dumps(current_plan.get('steps') or [], ensure_ascii=False)[:3000]}\n\n"
                    f"=== 對話紀錄 ===\n{conv}\n\n研究者最新意見：{user_msg}"
                )
                raw_reply = invoke_model(model, chat_user, system=chat_sys, timeout=120)
                updated_steps = None
                display_reply = raw_reply or ""
                m_blk = re.search(r"```json\s*(\{[\s\S]*?\})\s*```", display_reply)
                if m_blk:
                    try:
                        parsed_u = json.loads(m_blk.group(1))
                        if isinstance(parsed_u.get("updatedSteps"), list) and parsed_u["updatedSteps"]:
                            updated_steps = parsed_u["updatedSteps"]
                            display_reply = (display_reply[:m_blk.start()] + display_reply[m_blk.end():]).strip()
                    except Exception:
                        pass
                _append_activity_log({
                    "projectId": pid, "stage": "stage4", "source": "api", "action": "stage4_analysis_chat",
                    "detail": f"階段 4.1 與 AI 討論分析方案（{model.get('name')}）：{user_msg[:80]}",
                    "durationMs": int((time.perf_counter() - t0) * 1000),
                })
                return self._send_json({"ok": True, "reply": display_reply, "updatedSteps": updated_steps, "model": model.get("name")})

            if path == "/api/stage4/master-results":
                pid = body.get("projectId", "my_study_01")
                local_folder = (body.get("localFolderPath") or "").strip()
                out_dir = _get_project_output_dir(pid, local_folder)
                mr_file = out_dir / "metrics" / "master_results.json"
                if mr_file.exists():
                    try:
                        data = json.loads(mr_file.read_text(encoding="utf-8"))
                    except Exception:
                        data = None
                else:
                    data = None
                return self._send_json({"ok": True, "exists": data is not None, "path": _to_display_path(mr_file), "masterResults": data})

            if path == "/api/stage4/unimodal/inspect-scopes":
                import pandas as pd
                pid = body.get("projectId") or pid_hint or "my_study_01"
                local_folder = (body.get("localFolderPath") or "").strip().strip('"').strip("'")
                raw_paths = body.get("dataPaths") or []
                roots: List[Path] = []
                for rp in raw_paths:
                    if isinstance(rp, str) and rp.strip():
                        try:
                            p_res = _resolve_local_path(rp.strip().strip('"').strip("'"))
                            if p_res.exists() and p_res not in roots:
                                roots.append(p_res)
                        except Exception:
                            pass
                if local_folder:
                    try:
                        lf = _resolve_local_path(local_folder)
                        if lf.exists() and lf not in roots:
                            roots.append(lf)
                    except Exception:
                        pass

                skip_dirs = {"psychai_outputs", "03_reference_baseline", "__pycache__", ".git", "node_modules", "_raw_sources"}
                vid_exts = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".flv"}
                aud_exts = {".wav", ".mp3", ".flac", ".m4a", ".ogg"}
                img_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
                txt_exts = {".txt", ".srt", ".vtt", ".md"}
                subfolders: List[Dict[str, Any]] = []
                seen_dirs = set()

                def _inspect_dir(d: Path, base: Path) -> None:
                    rd = str(d.resolve())
                    if rd in seen_dirs:
                        return
                    seen_dirs.add(rd)
                    files = [f for f in d.iterdir() if f.is_file()]
                    if not files:
                        return
                    c_vid = sum(1 for f in files if f.suffix.lower() in vid_exts)
                    c_aud = sum(1 for f in files if f.suffix.lower() in aud_exts)
                    c_img = sum(1 for f in files if f.suffix.lower() in img_exts)
                    c_csv = sum(1 for f in files if f.suffix.lower() in (".csv", ".tsv"))
                    c_txt = sum(1 for f in files if f.suffix.lower() in txt_exts)
                    if (c_vid + c_aud + c_img + c_csv + c_txt) == 0:
                        return
                    rel = d.name if d == base else str(d.relative_to(base)).replace("\\", "/")
                    parts_summary = []
                    if c_vid:
                        parts_summary.append(f"{c_vid} 影片")
                    if c_aud:
                        parts_summary.append(f"{c_aud} 音訊")
                    if c_img:
                        parts_summary.append(f"{c_img} 圖片")
                    if c_csv:
                        parts_summary.append(f"{c_csv} 表格")
                    if c_txt:
                        parts_summary.append(f"{c_txt} 文本")
                    subfolders.append({
                        "path": str(d),
                        "relPath": rel,
                        "label": f"{rel}/（{', '.join(parts_summary)}）",
                        "counts": {"video": c_vid, "audio": c_aud, "image": c_img, "csv": c_csv, "text": c_txt},
                    })

                for r in roots:
                    if r.is_dir():
                        _inspect_dir(r, r)
                        for sub in sorted(r.rglob("*")):
                            if sub.is_dir() and not any(pt.lower() in skip_dirs for pt in sub.parts):
                                _inspect_dir(sub, r)

                # Smart default scope suggestions per modality
                suggested_scopes: Dict[str, str] = {}
                def _pick_scope(keywords: tuple, prefer_key: str) -> str:
                    for sf in subfolders:
                        rl = sf["relPath"].lower()
                        if any(k in rl for k in keywords) and sf["counts"].get(prefer_key, 0) > 0:
                            return sf["path"]
                    for sf in subfolders:
                        if sf["counts"].get(prefer_key, 0) > 0 and not any(k in sf["relPath"].lower() for k in ("gait", "thermal", "stats_bench")):
                            return sf["path"]
                    return ""

                suggested_scopes["facial"] = _pick_scope(("video_audio", "face", "facial", "video", "rgb"), "video")
                suggested_scopes["micro_expression"] = _pick_scope(("micro", "video_audio", "face", "facial", "video", "rgb"), "video")
                suggested_scopes["eye_tracking"] = _pick_scope(("eye", "gaze", "pupil"), "csv") or _pick_scope(("video_audio", "face", "video"), "video")
                suggested_scopes["pose"] = _pick_scope(("pose", "skeleton"), "csv") or _pick_scope(("video_audio", "face", "video"), "video")
                suggested_scopes["audio"] = _pick_scope(("video_audio", "audio", "speech", "wav"), "audio") or _pick_scope(("video_audio", "video"), "video")
                suggested_scopes["text"] = _pick_scope(("transcript", "text", "nlp"), "text")
                suggested_scopes["gait"] = _pick_scope(("gait", "walk", "stride"), "video") or _pick_scope(("gait", "walk"), "csv")
                suggested_scopes["thermal"] = _pick_scope(("thermal", "flir", "infrared", "ir_"), "image") or _pick_scope(("thermal", "flir"), "csv")
                suggested_scopes["cardiac"] = _pick_scope(("cardiac", "hrv", "ppg", "ecg", "heart"), "csv")
                suggested_scopes["eda"] = _pick_scope(("eda", "gsr", "skin"), "csv")

                # Discover multi-participant DV / Questionnaire CSV tables (nUniquePid >= 3)
                id_col_names = {"pid", "participant_id", "subject_id", "sub_id", "id", "participant", "sample_id"}
                dv_tables: List[Dict[str, Any]] = []
                seen_csv = set()
                for r in roots:
                    cfiles = [r] if (r.is_file() and r.suffix.lower() == ".csv") else (sorted(r.rglob("*.csv")) if r.is_dir() else [])
                    for cf in cfiles:
                        if any(pt.lower() in skip_dirs for pt in cf.parts):
                            continue
                        rcf = str(cf.resolve())
                        if rcf in seen_csv:
                            continue
                        seen_csv.add(rcf)
                        try:
                            df = pd.read_csv(cf, nrows=300)
                        except Exception:
                            continue
                        if df.empty or len(df.columns) < 2:
                            continue
                        id_col = next((c for c in df.columns if str(c).strip().lower() in id_col_names), None)
                        if id_col and int(df[id_col].nunique(dropna=True)) < 3:
                            continue
                        cols_info = []
                        for c in df.columns:
                            cl = str(c).strip().lower()
                            if c == id_col or cl.startswith("unnamed") or cl.endswith("_file"):
                                continue
                            ser = df[c].dropna()
                            if len(ser) < 5 or int(ser.nunique()) < 2:
                                continue
                            is_num = pd.api.types.is_numeric_dtype(ser)
                            if is_num and int(ser.nunique()) >= 3:
                                cols_info.append({"name": str(c), "type": "numeric"})
                            elif int(ser.nunique()) <= 10:
                                cols_info.append({"name": str(c), "type": "categorical"})
                        if cols_info:
                            dv_tables.append({
                                "path": str(cf),
                                "fileName": cf.name,
                                "idCol": str(id_col or ""),
                                "nRows": int(len(df)),
                                "columns": cols_info[:40],
                            })
                dv_tables.sort(key=lambda t: (0 if "master" in t["fileName"].lower() else (1 if "quest" in t["fileName"].lower() else 2), t["fileName"]))
                return self._send_json({
                    "ok": True,
                    "subfolders": subfolders,
                    "suggestedScopes": suggested_scopes,
                    "dvTables": dv_tables,
                })

            if path in (
                "/api/stage4/multimodal/facial/step1-demo",
                "/api/stage4/multimodal/facial/step2-features",
                "/api/stage4/multimodal/facial/step3-univariate",
            ):
                from psychai.facial_expression.feature_extractor.mediapipe_extractor import MediaPipeFacialAnalyzer

                pid = body.get("projectId") or pid_hint or "my_study_01"
                local_folder = (body.get("localFolderPath") or "").strip().strip('"').strip("'")
                raw_paths = body.get("dataPaths") or []
                scope_raw = (body.get("scopePath") or "").strip().strip('"').strip("'")
                roots: List[Path] = []
                for rp in raw_paths:
                    if isinstance(rp, str) and rp.strip():
                        try:
                            p_res = _resolve_local_path(rp.strip().strip('"').strip("'"))
                            if p_res.exists():
                                roots.append(p_res)
                        except Exception:
                            pass
                if local_folder:
                    try:
                        lf = _resolve_local_path(local_folder)
                        if lf.exists():
                            roots.append(lf)
                    except Exception:
                        pass
                # Respect explicit per-modality scopePath for Step 1 & Step 2 media discovery
                if scope_raw and not path.endswith("/step3-univariate"):
                    try:
                        sp_res = _resolve_local_path(scope_raw)
                        if sp_res.exists():
                            roots = [sp_res]
                    except Exception:
                        pass
                out_dir = _get_project_output_dir(pid, local_folder)
                analyzer = MediaPipeFacialAnalyzer(project_id=pid, data_roots=roots, output_dir=out_dir)
                if path.endswith("/step1-demo"):
                    res = analyzer.generate_visual_demo(sample_path=body.get("samplePath") or None)
                    act = "stage4_facial_step1_demo"
                elif path.endswith("/step2-features"):
                    max_fr = int(body.get("maxFramesPerVideo") or 10)
                    run_mode = str(body.get("runMode") or "full").strip()
                    max_s = body.get("maxSamples")
                    res = analyzer.extract_all_features(
                        max_frames_per_video=max(4, min(24, max_fr)),
                        run_mode=run_mode,
                        max_samples=int(max_s) if max_s is not None else (3 if run_mode == "pilot" else None),
                    )
                    act = f"stage4_facial_step2_features_{run_mode}"
                else:
                    res = analyzer.analyze_univariate(
                        dv_file=body.get("dvFile") or None,
                        dv_column=body.get("dvColumn") or None,
                    )
                    act = "stage4_facial_step3_univariate"
                _append_activity_log({
                    "projectId": pid, "stage": "stage4", "source": "api", "action": act,
                    "detail": f"呼叫 psychai 函式庫執行面部表情識別（{act}）",
                    "durationMs": int((time.perf_counter() - t0) * 1000),
                })
                return self._send_json(res)

            m_uni = re.match(r"^/api/stage4/unimodal/(micro_expression|audio|text|physio|eye_tracking|thermal|pose|gait|cardiac|eda|eeg)/(step1-demo|step2-features|step3-univariate)$", path)
            if m_uni:
                modality, step_name = m_uni.group(1), m_uni.group(2)
                pid = body.get("projectId") or pid_hint or "my_study_01"
                local_folder = (body.get("localFolderPath") or "").strip().strip('"').strip("'")
                raw_paths = body.get("dataPaths") or []
                roots: List[Path] = []
                for rp in raw_paths:
                    if isinstance(rp, str) and rp.strip():
                        try:
                            p_res = _resolve_local_path(rp.strip().strip('"').strip("'"))
                            if p_res.exists():
                                roots.append(p_res)
                        except Exception:
                            pass
                if local_folder:
                    try:
                        lf = _resolve_local_path(local_folder)
                        if lf.exists():
                            roots.append(lf)
                    except Exception:
                        pass
                scope_raw = (body.get("scopePath") or "").strip().strip('"').strip("'")
                if scope_raw and not path.endswith("/step3-univariate"):
                    try:
                        sp_res = _resolve_local_path(scope_raw)
                        if sp_res.exists():
                            roots = [sp_res]
                    except Exception:
                        pass
                out_dir = _get_project_output_dir(pid, local_folder)
                if modality == "audio":
                    from psychai.speech_acoustics.feature_extractor.opensmile_analyzer import OpenSmileSpeechAnalyzer
                    analyzer = OpenSmileSpeechAnalyzer(project_id=pid, data_roots=roots, output_dir=out_dir)
                elif modality in ("micro_expression", "eye_tracking", "thermal", "pose", "gait", "cardiac", "eda", "eeg"):
                    from psychai.feature.biosignal_analyzers import get_psychai_unimodal_analyzer
                    analyzer = get_psychai_unimodal_analyzer(modality=modality, project_id=pid, data_roots=roots, output_dir=out_dir)
                else:
                    from unimodal_analyzers import get_unimodal_analyzer
                    analyzer = get_unimodal_analyzer(modality=modality, project_id=pid, data_roots=roots, output_dir=out_dir, ui_lang=_get_req_ui_lang())
                if step_name == "step1-demo":
                    res = analyzer.generate_visual_demo(sample_path=body.get("samplePath") or None)
                elif step_name == "step2-features":
                    run_mode = str(body.get("runMode") or "full").strip()
                    max_s = body.get("maxSamples")
                    res = analyzer.extract_all_features(
                        run_mode=run_mode,
                        max_samples=int(max_s) if max_s is not None else (3 if run_mode == "pilot" else None),
                    )
                else:
                    res = analyzer.analyze_univariate(
                        dv_file=body.get("dvFile") or None,
                        dv_column=body.get("dvColumn") or None,
                    )
                _append_activity_log({
                    "projectId": pid, "stage": "stage4", "source": "api", "action": f"stage4_unimodal_{modality}_{step_name}",
                    "detail": f"執行單模態分析 {modality} ({step_name})",
                    "durationMs": int((time.perf_counter() - t0) * 1000),
                })
                return self._send_json(res)

            if path == "/api/stage4/stats/inspect-variables":
                from psychai.statistics.stats_analyzers import inspect_stats_variables

                pid = body.get("projectId") or pid_hint or "my_study_01"
                local_folder = (body.get("localFolderPath") or "").strip().strip('"').strip("'")
                raw_paths = body.get("dataPaths") or []
                roots: List[Path] = []
                for rp in raw_paths:
                    if isinstance(rp, str) and rp.strip():
                        try:
                            p_res = _resolve_local_path(rp.strip().strip('"').strip("'"))
                            if p_res.exists():
                                roots.append(p_res)
                        except Exception:
                            pass
                if local_folder:
                    try:
                        lf = _resolve_local_path(local_folder)
                        if lf.exists():
                            roots.append(lf)
                    except Exception:
                        pass
                scope_raw = (body.get("scopePath") or "").strip().strip('"').strip("'")
                if scope_raw and not path.endswith("/step3-univariate"):
                    try:
                        sp_res = _resolve_local_path(scope_raw)
                        if sp_res.exists():
                            roots = [sp_res]
                    except Exception:
                        pass
                out_dir = _get_project_output_dir(pid, local_folder)
                research_ctx = body.get("researchContext") or {}
                res = inspect_stats_variables(
                    project_id=pid,
                    data_roots=roots,
                    output_dir=out_dir,
                    research_context=research_ctx,
                )
                return self._send_json(res)

            if path == "/api/stage4/stats/run":
                from psychai.statistics.stats_analyzers import get_psychai_stats_analyzer

                method_key = str(body.get("methodKey") or "").strip()
                run_mode = str(body.get("runMode") or "full").strip()
                n_iter = body.get("nIter")
                variable_spec = body.get("variableSpec") or None
                robustness_options = body.get("robustnessOptions") or None
                pid = body.get("projectId") or pid_hint or "my_study_01"
                local_folder = (body.get("localFolderPath") or "").strip().strip('"').strip("'")
                raw_paths = body.get("dataPaths") or []
                roots: List[Path] = []
                for rp in raw_paths:
                    if isinstance(rp, str) and rp.strip():
                        try:
                            p_res = _resolve_local_path(rp.strip().strip('"').strip("'"))
                            if p_res.exists():
                                roots.append(p_res)
                        except Exception:
                            pass
                if local_folder:
                    try:
                        lf = _resolve_local_path(local_folder)
                        if lf.exists():
                            roots.append(lf)
                    except Exception:
                        pass
                scope_raw = (body.get("scopePath") or "").strip().strip('"').strip("'")
                if scope_raw and not path.endswith("/step3-univariate"):
                    try:
                        sp_res = _resolve_local_path(scope_raw)
                        if sp_res.exists():
                            roots = [sp_res]
                    except Exception:
                        pass
                out_dir = _get_project_output_dir(pid, local_folder)
                analyzer = get_psychai_stats_analyzer(method_key=method_key, project_id=pid, data_roots=roots, output_dir=out_dir)
                res = analyzer.run(
                    run_mode=run_mode,
                    n_iter=int(n_iter) if n_iter else None,
                    variable_spec=variable_spec,
                    robustness_options=robustness_options,
                )
                _append_activity_log({
                    "projectId": pid, "stage": "stage4", "source": "api", "action": f"stage4_stats_{method_key}",
                    "detail": f"呼叫 psychai 函式庫執行統計方法 {method_key} ({run_mode})",
                    "durationMs": int((time.perf_counter() - t0) * 1000),
                })
                return self._send_json(res)

            if path == "/api/stage4/preprocess/run":
                from psychai.data.data_preparation.preprocess_analyzers import get_psychai_preprocess_analyzer

                method_key = str(body.get("methodKey") or "").strip()
                pid = body.get("projectId") or pid_hint or "my_study_01"
                local_folder = (body.get("localFolderPath") or "").strip().strip('"').strip("'")
                raw_paths = body.get("dataPaths") or []
                roots: List[Path] = []
                for rp in raw_paths:
                    if isinstance(rp, str) and rp.strip():
                        try:
                            p_res = _resolve_local_path(rp.strip().strip('"').strip("'"))
                            if p_res.exists():
                                roots.append(p_res)
                        except Exception:
                            pass
                if local_folder:
                    try:
                        lf = _resolve_local_path(local_folder)
                        if lf.exists():
                            roots.append(lf)
                    except Exception:
                        pass
                out_dir = _get_project_output_dir(pid, local_folder)
                analyzer = get_psychai_preprocess_analyzer(
                    method_key=method_key, project_id=pid, data_roots=roots, output_dir=out_dir
                )
                var_spec = body.get("variableSpec") if isinstance(body.get("variableSpec"), dict) else None
                params = body.get("params") if isinstance(body.get("params"), dict) else None
                res = analyzer.run(run_mode="full", variable_spec=var_spec, params=params)
                _append_activity_log({
                    "projectId": pid, "stage": "stage4", "source": "api", "action": f"stage4_preprocess_{method_key}",
                    "detail": f"呼叫 psychai 函式庫執行數據預處理 {method_key}",
                    "durationMs": int((time.perf_counter() - t0) * 1000),
                })
                return self._send_json(res)

            if path == "/api/stage4/nlp/run":
                from psychai.nlp.nlp_analyzers import get_psychai_nlp_analyzer

                method_key = str(body.get("methodKey") or "").strip()
                run_mode = str(body.get("runMode") or "full").strip()
                pid = body.get("projectId") or pid_hint or "my_study_01"
                local_folder = (body.get("localFolderPath") or "").strip().strip('"').strip("'")
                raw_paths = body.get("dataPaths") or []
                roots: List[Path] = []
                for rp in raw_paths:
                    if isinstance(rp, str) and rp.strip():
                        try:
                            p_res = _resolve_local_path(rp.strip().strip('"').strip("'"))
                            if p_res.exists():
                                roots.append(p_res)
                        except Exception:
                            pass
                if local_folder:
                    try:
                        lf = _resolve_local_path(local_folder)
                        if lf.exists():
                            roots.append(lf)
                    except Exception:
                        pass
                out_dir = _get_project_output_dir(pid, local_folder)
                analyzer = get_psychai_nlp_analyzer(
                    method_key=method_key, project_id=pid, data_roots=roots, output_dir=out_dir
                )
                var_spec = body.get("variableSpec") if isinstance(body.get("variableSpec"), dict) else None
                params = body.get("params") if isinstance(body.get("params"), dict) else None
                res = analyzer.run(run_mode=run_mode, variable_spec=var_spec, params=params)
                _append_activity_log({
                    "projectId": pid, "stage": "stage4", "source": "api", "action": f"stage4_nlp_{method_key}",
                    "detail": f"Execute psychai.nlp analyzer: {method_key}",
                    "durationMs": int((time.perf_counter() - t0) * 1000),
                })
                return self._send_json(res)

            if path == "/api/stage4/cv/run":
                from psychai.vision.cv_analyzers import get_psychai_cv_analyzer

                method_key = str(body.get("methodKey") or "").strip()
                run_mode = str(body.get("runMode") or "full").strip()
                pid = body.get("projectId") or pid_hint or "my_study_01"
                local_folder = (body.get("localFolderPath") or "").strip().strip('"').strip("'")
                raw_paths = body.get("dataPaths") or []
                roots: List[Path] = []
                for rp in raw_paths:
                    if isinstance(rp, str) and rp.strip():
                        try:
                            p_res = _resolve_local_path(rp.strip().strip('"').strip("'"))
                            if p_res.exists():
                                roots.append(p_res)
                        except Exception:
                            pass
                if local_folder:
                    try:
                        lf = _resolve_local_path(local_folder)
                        if lf.exists():
                            roots.append(lf)
                    except Exception:
                        pass
                out_dir = _get_project_output_dir(pid, local_folder)
                analyzer = get_psychai_cv_analyzer(
                    method_key=method_key, project_id=pid, data_roots=roots, output_dir=out_dir
                )
                var_spec = body.get("variableSpec") if isinstance(body.get("variableSpec"), dict) else None
                params = body.get("params") if isinstance(body.get("params"), dict) else None
                res = analyzer.run(run_mode=run_mode, variable_spec=var_spec, params=params)
                _append_activity_log({
                    "projectId": pid, "stage": "stage4", "source": "api", "action": f"stage4_cv_{method_key}",
                    "detail": f"Execute psychai.vision analyzer: {method_key}",
                    "durationMs": int((time.perf_counter() - t0) * 1000),
                })
                return self._send_json(res)

            if path == "/api/stage4/psychometrics/run":
                from psychai.psychometrics.psych_analyzers import get_psychai_psych_analyzer

                method_key = str(body.get("methodKey") or "").strip()
                pid = body.get("projectId") or pid_hint or "my_study_01"
                local_folder = (body.get("localFolderPath") or "").strip().strip('"').strip("'")
                raw_paths = body.get("dataPaths") or []
                roots: List[Path] = []
                for rp in raw_paths:
                    if isinstance(rp, str) and rp.strip():
                        try:
                            p_res = _resolve_local_path(rp.strip().strip('"').strip("'"))
                            if p_res.exists():
                                roots.append(p_res)
                        except Exception:
                            pass
                if local_folder:
                    try:
                        lf = _resolve_local_path(local_folder)
                        if lf.exists():
                            roots.append(lf)
                    except Exception:
                        pass
                scope_raw = (body.get("scopePath") or "").strip().strip('"').strip("'")
                if scope_raw and not path.endswith("/step3-univariate"):
                    try:
                        sp_res = _resolve_local_path(scope_raw)
                        if sp_res.exists():
                            roots = [sp_res]
                    except Exception:
                        pass
                out_dir = _get_project_output_dir(pid, local_folder)
                analyzer = get_psychai_psych_analyzer(method_key=method_key, project_id=pid, data_roots=roots, output_dir=out_dir)
                var_spec = body.get("variableSpec") if isinstance(body.get("variableSpec"), dict) else None
                res = analyzer.run(run_mode="full", variable_spec=var_spec)
                _append_activity_log({
                    "projectId": pid, "stage": "stage4", "source": "api", "action": f"stage4_psych_{method_key}",
                    "detail": f"呼叫 psychai 函式庫執行心理測量 {method_key}",
                    "durationMs": int((time.perf_counter() - t0) * 1000),
                })
                return self._send_json(res)

            if path == "/api/stage4/ml/create-quadrant-target":
                from psychai.machine_learning.ml_analyzers import create_quadrant_target_column

                pid = body.get("projectId") or pid_hint or "my_study_01"
                local_folder = (body.get("localFolderPath") or "").strip().strip('"').strip("'")
                out_dir = _get_project_output_dir(pid, local_folder)
                res = create_quadrant_target_column(
                    table_path=Path(str(body.get("tablePath") or "")),
                    dim_a=str(body.get("dimA") or ""),
                    dim_b=str(body.get("dimB") or ""),
                    new_col_name=str(body.get("newColName") or "moral_elevation_4class"),
                    split_method=str(body.get("splitMethod") or "median_gt"),
                    labels=body.get("labels") or None,
                    output_dir=out_dir,
                )
                return self._send_json(res)

            if path == "/api/stage4/ml/run":
                from psychai.machine_learning.ml_analyzers import get_psychai_ml_analyzer

                method_key = str(body.get("methodKey") or "").strip()
                run_mode = str(body.get("runMode") or "full").strip()
                ml_spec = body.get("mlSpec") or None
                ml_options = body.get("mlOptions") or None
                ml_params = body.get("params") or None
                pid = body.get("projectId") or pid_hint or "my_study_01"
                local_folder = (body.get("localFolderPath") or "").strip().strip('"').strip("'")
                raw_paths = body.get("dataPaths") or []
                roots: List[Path] = []
                for rp in raw_paths:
                    if isinstance(rp, str) and rp.strip():
                        try:
                            p_res = _resolve_local_path(rp.strip().strip('"').strip("'"))
                            if p_res.exists():
                                roots.append(p_res)
                        except Exception:
                            pass
                if local_folder:
                    try:
                        lf = _resolve_local_path(local_folder)
                        if lf.exists():
                            roots.append(lf)
                    except Exception:
                        pass
                scope_raw = (body.get("scopePath") or "").strip().strip('"').strip("'")
                if scope_raw and not path.endswith("/step3-univariate"):
                    try:
                        sp_res = _resolve_local_path(scope_raw)
                        if sp_res.exists():
                            roots = [sp_res]
                    except Exception:
                        pass
                out_dir = _get_project_output_dir(pid, local_folder)
                analyzer = get_psychai_ml_analyzer(method_key=method_key, project_id=pid, data_roots=roots, output_dir=out_dir)
                res = analyzer.run(run_mode=run_mode, ml_spec=ml_spec, ml_options=ml_options, params=ml_params)
                _append_activity_log({
                    "projectId": pid, "stage": "stage4", "source": "api", "action": f"stage4_ml_{method_key}",
                    "detail": f"呼叫 psychai 函式庫執行機器學習 {method_key} ({run_mode})",
                    "durationMs": int((time.perf_counter() - t0) * 1000),
                })
                return self._send_json(res)

            if path == "/api/stage4/llm/run":
                from psychai.llm.llm_analyzers import get_psychai_llm_analyzer

                strategy_key = str(body.get("strategyKey") or "zero_shot").strip()
                run_mode = str(body.get("runMode") or "pilot").strip()
                pilot_max = int(body.get("pilotMax") or 3)
                model_id = str(body.get("modelId") or "").strip()
                selected_modalities = body.get("modalities") or ["text", "vision"]
                llm_spec = body.get("llmSpec") or None
                research_ctx = body.get("researchContext") or {}
                pid = body.get("projectId") or pid_hint or "my_study_01"
                local_folder = (body.get("localFolderPath") or "").strip().strip('"').strip("'")
                raw_paths = body.get("dataPaths") or []
                roots: List[Path] = []
                for rp in raw_paths:
                    if isinstance(rp, str) and rp.strip():
                        try:
                            p_res = _resolve_local_path(rp.strip().strip('"').strip("'"))
                            if p_res.exists():
                                roots.append(p_res)
                        except Exception:
                            pass
                if local_folder:
                    try:
                        lf = _resolve_local_path(local_folder)
                        if lf.exists():
                            roots.append(lf)
                    except Exception:
                        pass
                scope_raw = (body.get("scopePath") or "").strip().strip('"').strip("'")
                if scope_raw and not path.endswith("/step3-univariate"):
                    try:
                        sp_res = _resolve_local_path(scope_raw)
                        if sp_res.exists():
                            roots = [sp_res]
                    except Exception:
                        pass
                out_dir = _get_project_output_dir(pid, local_folder)
                model_obj = _find_model(model_id, body.get("models"))
                if not model_obj:
                    return self._send_json({"error": f"找不到已啟用的模型：{model_id}，請先於「⚙ 設定」確認模型連線池。"}, 400)

                def _live_llm_caller(prompt_text: str) -> str:
                    return invoke_model(
                        model_obj,
                        prompt_text,
                        system="You are an affective computing and psychology researcher. Return strictly valid JSON.",
                        timeout=90,
                    )

                analyzer = get_psychai_llm_analyzer(strategy_key=strategy_key, project_id=pid, data_roots=roots, output_dir=out_dir)
                res = analyzer.run(
                    model_info=model_obj,
                    selected_modalities=selected_modalities,
                    llm_spec=llm_spec,
                    run_mode=run_mode,
                    pilot_max=pilot_max,
                    llm_caller=_live_llm_caller,
                    research_context=research_ctx,
                )
                _append_activity_log({
                    "projectId": pid, "stage": "stage4", "source": "api", "action": f"stage4_llm_{strategy_key}",
                    "detail": f"呼叫 psychai 函式庫執行大模型分析 {strategy_key} ({model_obj.get('name', model_id)}, {run_mode})",
                    "durationMs": int((time.perf_counter() - t0) * 1000),
                })
                return self._send_json(res)

            if path == "/api/stage4/multimodal/fuse":
                from multimodal_fuser import run_multimodal_fusion

                pid = body.get("projectId") or pid_hint or "my_study_01"
                local_folder = (body.get("localFolderPath") or "").strip().strip('"').strip("'")
                raw_paths = body.get("dataPaths") or []
                roots: List[Path] = []
                for rp in raw_paths:
                    if isinstance(rp, str) and rp.strip():
                        try:
                            p_res = _resolve_local_path(rp.strip().strip('"').strip("'"))
                            if p_res.exists():
                                roots.append(p_res)
                        except Exception:
                            pass
                if local_folder:
                    try:
                        lf = _resolve_local_path(local_folder)
                        if lf.exists():
                            roots.append(lf)
                    except Exception:
                        pass
                scope_raw = (body.get("scopePath") or "").strip().strip('"').strip("'")
                if scope_raw and not path.endswith("/step3-univariate"):
                    try:
                        sp_res = _resolve_local_path(scope_raw)
                        if sp_res.exists():
                            roots = [sp_res]
                    except Exception:
                        pass
                out_dir = _get_project_output_dir(pid, local_folder)
                res = run_multimodal_fusion(
                    project_id=pid,
                    output_dir=out_dir,
                    data_roots=roots,
                    modalities=body.get("modalities") or [],
                    strategy=body.get("strategy") or "late",
                    explicit_csvs=body.get("explicitCsvs") if isinstance(body.get("explicitCsvs"), dict) else None,
                    dv_file=body.get("dvFile") or None,
                    dv_column=body.get("dvColumn") or None,
                    ui_lang=_get_req_ui_lang(),
                )
                _append_activity_log({
                    "projectId": pid, "stage": "stage4", "source": "api", "action": "stage4_multimodal_fuse",
                    "detail": f"基於單模態結果執行多模態融合（strategy={res.get('strategy')}，mods={res.get('modalities')}，score={res.get('fusedScore')}）",
                    "durationMs": int((time.perf_counter() - t0) * 1000),
                })
                return self._send_json(res)

            if path == "/api/stage4/delete-card-outputs":
                pid = body.get("projectId") or pid_hint or "my_study_01"
                local_folder = (body.get("localFolderPath") or "").strip().strip('"').strip("'")
                card_id = (body.get("cardId") or "").strip()
                out_dir = _get_project_output_dir(pid, local_folder).resolve()
                deleted_dirs: List[str] = []
                target_names: List[str] = []
                if card_id == "facial_expression":
                    target_names = ["facial_expression", "unimodal_vision"]
                elif card_id == "multimodal_fusion":
                    target_names = ["multimodal_fusion"]
                elif card_id.startswith("unimodal_"):
                    safe_mod = re.sub(r"[^a-z0-9_]+", "", card_id.lower())
                    if safe_mod:
                        target_names = [safe_mod]
                for tname in target_names:
                    cand = (out_dir / tname).resolve()
                    # Strict guardrail: only delete subdirectories strictly inside out_dir
                    if cand.exists() and cand.is_dir() and str(cand).startswith(str(out_dir) + os.sep):
                        shutil.rmtree(cand, ignore_errors=True)
                        deleted_dirs.append(_to_display_path(cand))
                _append_activity_log({
                    "projectId": pid, "stage": "stage4", "source": "api", "action": "stage4_delete_card_outputs",
                    "detail": f"徹底移除分析卡片 {card_id} 及本機產出目錄：{deleted_dirs or '無殘留檔案'}",
                    "durationMs": int((time.perf_counter() - t0) * 1000),
                })
                return self._send_json({"ok": True, "cardId": card_id, "deletedDirs": deleted_dirs})

            if path == "/api/stage4/execute-step":
                pid = body.get("projectId", "my_study_01")
                local_folder = (body.get("localFolderPath") or "").strip()
                step_title = str(body.get("stepTitle") or "階段 4 實算分析步驟").strip()
                instruction = str(body.get("instruction") or "").strip()
                if not instruction:
                    return self._send_json({"error": "缺少本步驟執行指令"}, 400)
                models = body.get("models") or _load_models_list()
                model = _find_model(body.get("modelId", ""), models)
                if local_folder:
                    ws_path = _resolve_local_path(local_folder)
                    if not ws_path.exists() or not ws_path.is_dir():
                        raise RuntimeError(f"找不到綁定的專案資料夾：{local_folder}")
                else:
                    ws_path = _project_dir(pid)

                hyps = body.get("hypotheses") or []
                design_excerpt = str(body.get("designText") or "")[:3000]
                mr_schema_note = (
                    "\n\n【嚴格輸出規範（必遵守）】\n"
                    "1. 必須讀取工作區內真實檔案並用 run_python 實際計算，嚴禁捏造或寫死任何統計數字。\n"
                    "2. 所有產出的腳本存到 psychai_outputs/scripts/，中間特徵與表格存到 psychai_outputs/data/。\n"
                    "3. 必須更新（合併保留既有欄位）psychai_outputs/metrics/master_results.json，採用以下標準 JSON 結構以便階段 4.1 畫面即時渲染真實結果表：\n"
                    '   {"updatedAt": "YYYY-MM-DD HH:MM:SS", "tables": {\n'
                    '     "stats": [{"item": "檢定項目", "stat": "統計量", "p": "p值", "effect": "效果量/95% CI"}],\n'
                    '     "multimodal": [{"config": "Exp名稱", "acc": 0.69, "kappa": 0.59, "note": "實算說明"}],\n'
                    '     "ml": [{"model": "模型名稱", "acc": 0.40, "auc": 0.64, "ece": 0.14}],\n'
                    '     "psychometrics": [{"item": "心理計量/防線項目", "metric": "核心指標", "verdict": "判讀"}]\n'
                    "   }, \"artifacts\": [\"產出的檔案相對路徑\"], \"notes\": \"實算摘要\"}\n"
                    "   （只填入本步驟確實算出的列，沒算到的分類保留空陣列或既有舊資料即可！）"
                )
                proj_ctx = (
                    f"研究專案：{pid}\n當前步驟：{step_title}\n"
                    f"階段 1 假設：{json.dumps(hyps, ensure_ascii=False)[:2000]}\n"
                    f"階段 2 方法摘錄：{design_excerpt}"
                )
                result = run_agent_task(
                    invoke_fn=invoke_model,
                    model=model,
                    workspace=ws_path,
                    task=instruction + mr_schema_note,
                    mode="full",
                    max_steps=12,
                    skills_prompt=f"\n{TEMPORAL_GUARDRAIL}\n" + _get_all_writing_skills_prompt(),
                    project_context=proj_ctx,
                )
                out_dir = _get_project_output_dir(pid, local_folder)
                mr_file = out_dir / "metrics" / "master_results.json"
                mr_data = None
                if mr_file.exists():
                    try:
                        mr_data = json.loads(mr_file.read_text(encoding="utf-8"))
                    except Exception:
                        mr_data = None
                _append_activity_log({
                    "projectId": pid, "stage": "stage4", "source": "api", "action": "stage4_execute_step",
                    "detail": f"階段 4 實算步驟「{step_title}」（{model.get('name')}｜{len(result.get('steps', []))} 步）",
                    "durationMs": int((time.perf_counter() - t0) * 1000),
                })
                return self._send_json({
                    "ok": bool(result.get("ok", True)),
                    "reply": result.get("reply") or "",
                    "steps": result.get("steps") or [],
                    "masterResults": mr_data,
                    "masterResultsPath": _to_display_path(mr_file),
                    "model": model.get("name"),
                })

            if path == "/api/stage4/run":
                pid = body.get("projectId", "demo_moral")
                res = _run_basic_stats_on_uploads(_project_dir(pid))
                _append_activity_log({
                    "projectId": pid, "stage": "stage4", "source": "api", "action": "stage4_run",
                    "detail": f"執行 Python 實算分析（{len(res['datasets_analyzed'])} 份 CSV，{len(res['summary_rows'])} 變項）",
                    "durationMs": int((time.perf_counter() - t0) * 1000),
                })
                return self._send_json({"ok": True, "results": res})

            if path == "/api/stage4/viz-chat":
                models = body.get("models") or _load_models_list()
                model = _find_model(body.get("modelId", ""), models)
                history = body.get("history") or []
                user_msg = (body.get("message") or "").strip()
                conv = "\n".join(f"{'研究者' if h.get('role') == 'user' else 'AI可視化設計師'}: {h.get('text', '')}" for h in history[-8:])
                active_lang = _get_req_ui_lang()
                viz_lang_rule = get_viz_language_rule(active_lang)
                system = (
                    f"{TEMPORAL_GUARDRAIL}\n"
                    "你是心理學與計算社會科學頂刊的「純 Python 數據可視化專家」（仿 Antigravity 對話式作圖）。\n"
                    "強制規範：所有數據統計圖必須使用純 Python (matplotlib/seaborn) 繪製，嚴禁 AI 生圖；印刷字體清晰粗體、無圖片內建頂部大標題、關鍵數值與 CI/p 值直接標註在圖上、採用 NPG 或 Okabe-Ito 色盤。\n"
                    f"{viz_lang_rule}\n"
                    "請依照當前確認之主語言回覆使用者的作圖需求：簡明說明排版建議，並在回覆中附上可直接執行的精簡 Python matplotlib 程式碼片段。"
                    + _get_all_writing_skills_prompt()
                )
                reply = invoke_model(model, f"{conv}\n研究者需求：{user_msg}", system=system, timeout=120)
                _append_activity_log({
                    "projectId": pid_hint, "stage": "stage4", "source": "api", "action": "stage4_viz_chat",
                    "detail": f"階段 4 可視化對話（{model.get('name')}）：{user_msg[:90]}",
                    "durationMs": int((time.perf_counter() - t0) * 1000),
                })
                return self._send_json({"ok": True, "reply": reply, "model": model.get("name")})

            if path == "/api/stage4/inspect-data":
                raw_p = (body.get("filePath") or "").strip()
                if not raw_p:
                    return self._send_json({"error": "請選擇本地數據檔（.csv / .tsv / .xlsx / .json）"}, 400)
                p = _resolve_local_path(raw_p)
                if not p.exists() or not p.is_file():
                    return self._send_json({"error": f"找不到數據檔：{raw_p}"}, 404)
                ext = p.suffix.lower()
                import pandas as pd
                if ext == ".csv":
                    df = pd.read_csv(str(p))
                elif ext == ".tsv":
                    df = pd.read_csv(str(p), sep="\t")
                elif ext in (".xlsx", ".xls"):
                    df = pd.read_excel(str(p))
                elif ext == ".json":
                    raw_obj = json.loads(p.read_text(encoding="utf-8"))
                    try:
                        df = pd.read_json(str(p))
                    except Exception:
                        # Gracefully handle nested JSON objects (e.g., master_results.json)
                        top_keys = list(raw_obj.keys()) if isinstance(raw_obj, dict) else [f"item_{i}" for i in range(min(20, len(raw_obj)))]
                        cols_info = [{"name": str(k), "dtype": type(raw_obj[k]).__name__ if isinstance(raw_obj, dict) else "object"} for k in top_keys[:40]]
                        json_preview = json.dumps(raw_obj, ensure_ascii=False, indent=2)[:4000]
                        summary = (
                            f"檔案：{p.name}（結構化巢狀 JSON，頂層鍵值 {len(top_keys)} 個）\n"
                            f"頂層鍵：{', '.join(top_keys[:25])}\n"
                            f"內容摘錄：\n{json_preview}"
                        )
                        return self._send_json({
                            "ok": True,
                            "filename": p.name,
                            "filePath": _to_display_path(p),
                            "wslPath": str(p),
                            "rows": int(len(top_keys)),
                            "cols": int(len(cols_info)),
                            "columns": cols_info,
                            "summary": summary,
                        })
                else:
                    return self._send_json({"error": f"不支援的資料格式：{ext}（支援 .csv / .tsv / .xlsx / .json）"}, 400)
                cols_info = [{"name": str(c), "dtype": str(df[c].dtype)} for c in df.columns[:40]]
                head_csv = df.head(5).to_csv(index=False)
                num_desc = ""
                num_df = df.select_dtypes(include="number")
                if not num_df.empty:
                    num_desc = num_df.describe().round(3).to_string()
                summary = (
                    f"檔案：{p.name}（共 {len(df)} 列 × {len(df.columns)} 欄）\n"
                    f"欄位：{', '.join(f'{c['name']}({c['dtype']})' for c in cols_info)}\n"
                    f"前 5 列預覽：\n{head_csv}\n"
                    + (f"數值欄位摘要：\n{num_desc[:1500]}" if num_desc else "")
                )
                return self._send_json({
                    "ok": True,
                    "filename": p.name,
                    "filePath": _to_display_path(p),
                    "wslPath": str(p),
                    "rows": int(len(df)),
                    "cols": int(len(df.columns)),
                    "columns": cols_info,
                    "summary": summary,
                })

            if path == "/api/stage4/viz-execute":
                models = body.get("models") or _load_models_list()
                model = _find_model(body.get("modelId", ""), models)
                pid = body.get("projectId") or pid_hint or "my_study_01"
                user_msg = (body.get("message") or "").strip()
                style_key = (body.get("stylePreset") or "npg").strip()
                variant_mode = (body.get("variantMode") or "single").strip()
                data_path_raw = (body.get("dataPath") or "").strip()
                data_summary = (body.get("dataSummary") or "").strip()
                history = body.get("history") or []
                prev_code = (body.get("prevCode") or "").strip()

                STYLE_SPECS = {
                    "npg": "Nature/NPG 風格：色盤 ['#E64B35','#4DBBD5','#00A087','#3C5488','#F39B7F']，無上/右框線，Arial 粗體超大字體（軸標 14pt、刻度 12pt、數值標註 11pt），白色背景。",
                    "science": "Science/AAAS 風格：色盤 ['#3B4992','#EE0000','#008B45','#631879','#008280']，俐落極簡雙軸線，高對比，Arial 粗體大字體。",
                    "apa7": "APA 7 心理學頂刊風格：沉穩低飽和色盤 ['#2B4C7E','#567EBB','#606D80','#9BA8B4','#D95F02']，簡潔無格線、清楚誤差線 (95% CI) 與顯著性星號標註。",
                    "okabe_ito": "色盲友善 Okabe-Ito 風格：色盤 ['#E69F00','#56B4E9','#009E73','#0072B2','#D55E00','#CC79A7']，同時搭配不同形狀/花紋區分組別。",
                    "bw_print": "黑白印刷友善風格：灰階 ['#111827','#4B5563','#9CA3AF','#D1D5DB'] 搭配不同斜線紋理 (hatch: '///', '...', 'xxx') 與清晰邊框。",
                }
                style_desc = STYLE_SPECS.get(style_key, STYLE_SPECS["npg"])
                data_wsl = ""
                if data_path_raw:
                    try:
                        dp = _resolve_local_path(data_path_raw)
                        if dp.exists():
                            data_wsl = str(dp)
                    except Exception:
                        pass

                fig_dir = _project_dir(pid) / "outputs" / "figures"
                fig_dir.mkdir(parents=True, exist_ok=True)
                ts_tag = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

                n_variants = 3 if variant_mode == "multi3" else 1
                conv = "\n".join(f"{'研究者' if h.get('role') == 'user' else 'AI作圖師'}: {h.get('text', '')[:300]}" for h in history[-6:])

                if n_variants == 3:
                    task_spec = (
                        "請針對同一份資料／需求，設計 **3 種完全不同視角與圖型** 的頂刊等級圖表提案（例如：A. 分組比較／雲雨點圖、B. 效應量森林圖或誤差棒折線圖、C. 熱圖／分面子圖／雷達圖），"
                        "並回傳**嚴格 JSON 陣列**（包在 ```json ... ``` 內），包含 3 個物件，每個物件格式為：\n"
                        '{"title": "簡短繁中標題（如：方案 A · 雲雨分佈對照圖）", "chartType": "Raincloud / Forest / Heatmap 等", "rationale": "一句繁中說明此圖型適合講什麼故事", "code": "完整可獨立執行的 Python 程式碼"}'
                    )
                else:
                    task_spec = (
                        "請設計 1 張頂刊等級的 300-DPI 統計圖表，並回傳**嚴格 JSON 陣列**（包在 ```json ... ``` 內），包含 1 個物件：\n"
                        '{"title": "簡短繁中圖表標題", "chartType": "圖型名稱", "rationale": "簡短繁中設計與排版說明", "code": "完整可獨立執行的 Python 程式碼"}'
                    )

                active_lang = _get_req_ui_lang()
                viz_lang_rule = get_viz_language_rule(active_lang)
                font_preamble = get_matplotlib_font_preamble(active_lang)
                system = (
                    f"{TEMPORAL_GUARDRAIL}\n"
                    "你是心理學與計算社會科學頂刊（Nature / Psychological Science / BRM）純 Python 數據可視化工程師。\n"
                    f"【指定期刊風格】{style_desc}\n"
                    "【程式執行硬規（必須 100% 遵守）】\n"
                    "1. 程式碼開頭必須寫 `import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt`。\n"
                    "2. 禁止呼叫 `plt.show()`！必須將最終圖表同時存檔至程式內建變數 `OUT_PNG`（300 DPI：`plt.savefig(OUT_PNG, dpi=300, bbox_inches='tight')`）與 `OUT_SVG`（`plt.savefig(OUT_SVG, bbox_inches='tight')`），並呼叫 `plt.close('all')`。\n"
                    f"3. {viz_lang_rule} 無頂部大標題（期刊 Caption 放圖下），關鍵數值與 95% CI / p 值直接標在圖上，零重疊。\n"
                    + (f"4. 必須從本地真實檔案路徑 `DATA_PATH`（目前為 `{data_wsl}`）讀取資料繪圖，嚴禁捏造假數據！\n" if data_wsl else "4. 若未綁定外部檔案，請使用使用者描述或對話中的數據繪製清楚示範圖。\n")
                    + task_spec
                )
                att_block = _format_chat_attachments(body)
                user_prompt = (
                    (f"【已綁定本地資料摘要】\n{data_summary[:2500]}\n\n" if data_summary else "")
                    + (f"【上一版程式碼（若使用者要求局部微調請在此基礎上修改）】\n```python\n{prev_code[:3500]}\n```\n\n" if prev_code and n_variants == 1 else "")
                    + (f"【近期作圖對話】\n{conv}\n\n" if conv else "")
                    + (f"{att_block}\n" if att_block else "")
                    + f"【研究者本次需求】\n{user_msg}"
                )
                raw_reply = invoke_model(model, user_prompt, system=system, timeout=180)

                # Extract JSON array from LLM reply
                jm = re.search(r"```json\s*([\s\S]*?)```", raw_reply)
                json_str = jm.group(1).strip() if jm else raw_reply.strip()
                try:
                    specs = json.loads(json_str)
                    if isinstance(specs, dict):
                        specs = [specs]
                except Exception:
                    # Fallback: extract raw python code block
                    pm = re.search(r"```python\s*([\s\S]*?)```", raw_reply)
                    if not pm:
                        raise RuntimeError(f"模型未回傳可執行的繪圖程式碼：{raw_reply[:300]}")
                    specs = [{"title": "對話生成圖表", "chartType": "Matplotlib", "rationale": "已依需求產生並執行 Python 繪圖程式碼。", "code": pm.group(1).strip()}]

                built_figures = []
                for idx, sp in enumerate(specs[:3]):
                    code_body = (sp.get("code") or "").strip()
                    if not code_body:
                        continue
                    stem = f"fig_{ts_tag}_{idx + 1}"
                    png_p = fig_dir / f"{stem}.png"
                    svg_p = fig_dir / f"{stem}.svg"
                    py_p = fig_dir / f"{stem}.py"

                    def _run_fig_code(code_txt: str):
                        header = (
                            "import os, matplotlib\n"
                            "matplotlib.use('Agg')\n"
                            f"{font_preamble}"
                            f"OUT_PNG = r'''{str(png_p)}'''\n"
                            f"OUT_SVG = r'''{str(svg_p)}'''\n"
                            f"DATA_PATH = r'''{data_wsl}'''\n"
                        )
                        full_py = header + "\n" + code_txt + "\n"
                        py_p.write_text(full_py, encoding="utf-8")
                        return subprocess.run(
                            [sys.executable, str(py_p)],
                            capture_output=True, text=True, timeout=45,
                        )

                    proc = _run_fig_code(code_body)
                    if proc.returncode != 0 or not png_p.exists():
                        # 1-shot automatic self-repair using traceback
                        err_tb = (proc.stderr or proc.stdout or "Unknown error")[-1200:]
                        fix_prompt = (
                            f"以下繪圖 Python 程式碼執行失敗，請修復並只回傳純 ```python ... ``` 程式碼（保留 OUT_PNG / OUT_SVG / DATA_PATH 變數）：\n"
                            f"錯誤訊息：\n{err_tb}\n\n原程式碼：\n```python\n{code_body}\n```"
                        )
                        fixed_raw = invoke_model(model, fix_prompt, system="你是 Python matplotlib 除錯專家，只輸出可直接執行的 ```python``` 程式碼。", timeout=90)
                        fm = re.search(r"```python\s*([\s\S]*?)```", fixed_raw)
                        if fm:
                            code_body = fm.group(1).strip()
                            proc = _run_fig_code(code_body)

                    if png_p.exists():
                        from urllib.parse import quote as _url_quote
                        png_disp = _to_display_path(png_p)
                        svg_disp = _to_display_path(svg_p) if svg_p.exists() else ""
                        py_disp = _to_display_path(py_p)
                        q_png = _url_quote(png_disp, safe="")
                        q_svg = _url_quote(svg_disp, safe="") if svg_disp else ""
                        built_figures.append({
                            "id": stem,
                            "title": sp.get("title") or f"圖表方案 {idx + 1}",
                            "chartType": sp.get("chartType") or "Matplotlib",
                            "rationale": sp.get("rationale") or "",
                            "stylePreset": style_key,
                            "pngPath": png_disp,
                            "svgPath": svg_disp,
                            "pyPath": py_disp,
                            "pngUrl": f"/api/stage4/figure?path={q_png}&t={int(time.time())}",
                            "svgUrl": f"/api/stage4/figure?path={q_svg}&download=1" if q_svg else "",
                            "pngDownloadUrl": f"/api/stage4/figure?path={q_png}&download=1",
                            "code": code_body,
                            "createdAt": datetime.datetime.now().strftime("%H:%M:%S"),
                        })

                if not built_figures:
                    raise RuntimeError("Python 繪圖執行失敗，未產出 PNG 檔案（請確認資料欄位或簡化圖表指令後重試）。")

                summary_lines = [f"✅ 已即時執行 Python 並產出 **{len(built_figures)} 張 300-DPI 圖表**（風格：`{style_key.upper()}`）："]
                for bf in built_figures:
                    summary_lines.append(f"- **{bf['title']}**（`{bf['chartType']}`）：{bf['rationale']}")
                summary_lines.append("\n左側畫廊可直接切換檢視、並排比較、下載 300-DPI PNG / 向量 SVG，或繼續用對話微調細節！")

                _append_activity_log({
                    "projectId": pid, "stage": "stage4", "source": "api", "action": "stage4_viz_execute",
                    "detail": f"即時執行 Python 繪圖（{len(built_figures)} 張，風格 {style_key}，{model.get('name')}）",
                    "durationMs": int((time.perf_counter() - t0) * 1000),
                })
                return self._send_json({
                    "ok": True,
                    "reply": "\n".join(summary_lines),
                    "figures": built_figures,
                    "model": model.get("name"),
                })

            if path == "/api/stage5/chat":
                models = body.get("models") or _load_models_list()
                model = _find_model(body.get("modelId", ""), models)
                manuscript = (body.get("manuscriptText") or "").strip()
                history = body.get("history") or []
                journal_ctx = (body.get("journalContext") or "").strip()
                user_msg = (body.get("message") or "").strip()
                conv = "\n".join(f"{'研究者' if h.get('role') == 'user' else 'AI論文主筆'}: {h.get('text', '')}" for h in history[-10:])
                system = (
                    f"{TEMPORAL_GUARDRAIL}\n"
                    "你是心理學與社會科學 Q1 期刊資深論文主筆，正在「論文撰寫」頁面以對話方式與研究者反覆討論與修改論文稿件。\n"
                    + (f"【目標期刊定位】{journal_ctx}\n" if journal_ctx else "")
                    + "請用繁體中文直接回應研究者的問題或修改意見，指出具體段落改法並徵詢確認（精簡在 350 字內；若同意方向可提醒點擊「✨ 依討論更新論文草稿」）。"
                    + _get_all_writing_skills_prompt()
                    + _get_personal_style_prompt(body)
                )
                att_block = _format_chat_attachments(body)
                prompt = f"【目前論文草稿（共 {len(manuscript)} 字，節錄前 7000 字）】\n{manuscript[:7000]}\n\n【修稿討論紀錄】\n{conv}\n\n{att_block}\n研究者最新訊息：{user_msg}"
                reply = invoke_model(model, prompt, system=system, timeout=180)
                _append_activity_log({
                    "projectId": pid_hint, "stage": "stage5", "source": "api", "action": "stage5_chat",
                    "detail": f"階段 5 論文撰寫對話（{model.get('name')}）：{user_msg[:90]}",
                    "durationMs": int((time.perf_counter() - t0) * 1000),
                })
                return self._send_json({"ok": True, "reply": reply, "model": model.get("name")})

            if path == "/api/stage5/revise":
                models = body.get("models") or _load_models_list()
                model = _find_model(body.get("modelId", ""), models)
                manuscript = (body.get("manuscriptText") or "").strip()
                history = body.get("history") or []
                journal_ctx = (body.get("journalContext") or "").strip()
                extra_fb = (body.get("revisionFeedback") or "").strip()
                conv = "\n".join(f"{'研究者' if h.get('role') == 'user' else 'AI論文主筆'}: {h.get('text', '')}" for h in history[-12:])
                system = (
                    f"{TEMPORAL_GUARDRAIL}\n"
                    "你是心理學與社會科學頂刊論文主筆。請嚴格依據雙方討論共識與目標期刊定位修訂論文稿件（繁體中文初稿或維持原稿語言，嚴格遵守所有學術論文寫作設計 Skill）。\n"
                    "【絕對禁止偷懶壓縮】嚴禁輸出「此處略」「承接既有方法章節」「同前略」「[Insert Figure X]」等任何佔位符或省略段落；必須保留或完整輸出所有章節正文。\n"
                    "【全文禁用粗體】論文全文（包含緒論、方法、結果、討論、結論與圖說）一律嚴禁使用任何 Markdown 粗體（**...** 或 __...__）。"
                    + (f"\n【目標期刊定位】{journal_ctx}\n" if journal_ctx else "")
                    + _get_all_writing_skills_prompt()
                    + _get_personal_style_prompt(body)
                )
                prompt = (
                    f"【目前論文草稿】\n{manuscript[:28000]}\n\n"
                    f"【修稿討論共識】\n{conv}\n\n"
                    + (f"【最新修改指令】\n{extra_fb}\n\n" if extra_fb else "")
                    + "請輸出修訂後的完整無刪節論文草稿（全文禁止任何 **粗體**）："
                )
                revised = invoke_model(model, prompt, system=system, timeout=240)
                revised = re.sub(r"\*\*(.+?)\*\*", r"\1", revised)
                revised = re.sub(r"__(.+?)__", r"\1", revised)
                _append_activity_log({
                    "projectId": pid_hint, "stage": "stage5", "source": "api", "action": "stage5_revise",
                    "detail": f"階段 5 依討論更新論文草稿（{model.get('name')}，共 {len(revised)} 字）",
                    "durationMs": int((time.perf_counter() - t0) * 1000),
                })
                return self._send_json({"ok": True, "manuscriptText": revised, "model": model.get("name")})

            if path == "/api/stage5/submission-templates/save":
                tpl = body.get("template")
                if not isinstance(tpl, dict) or not str(tpl.get("id") or "").strip():
                    return self._send_json({"ok": False, "error": "Invalid template payload (missing id)."}, 400)
                ensure_config_dir()
                local_tpl_path = CONFIG_DIR / "journal_submission_templates.local.json"
                existing_list: List[Dict[str, Any]] = []
                if local_tpl_path.exists():
                    try:
                        raw_l = json.loads(local_tpl_path.read_text(encoding="utf-8"))
                        existing_list = [x for x in (raw_l.get("templates") or []) if isinstance(x, dict)]
                    except Exception:
                        existing_list = []
                tid = str(tpl["id"]).strip()
                tpl["updatedAt"] = datetime.date.today().isoformat()
                tpl["source"] = "custom"
                existing_list = [x for x in existing_list if x.get("id") != tid]
                existing_list.append(tpl)
                local_tpl_path.write_text(
                    json.dumps({"updatedAt": datetime.date.today().isoformat(), "templates": existing_list}, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
                return self._send_json({"ok": True, "template": tpl, "savedPath": str(local_tpl_path)})

            if path == "/api/stage5/submission-kit/generate":
                pid = body.get("projectId") or pid_hint or "my_study_01"
                template = body.get("template") or {}
                fields_def = template.get("fields") or []
                target_journal = str(body.get("targetJournal") or (template.get("journals") or ["Target Journal"])[0]).strip()
                publisher_name = str(template.get("publisher") or "Academic Publisher").strip()
                repo_platform = str(body.get("repoPlatform") or "osf_blind").strip()
                repo_url = str(body.get("repoUrl") or "").strip()
                out_lang = str(body.get("outputLang") or "en").strip()
                manuscript = str(body.get("manuscriptText") or "").strip()
                title_hint = str(body.get("projectName") or "Untitled Empirical Study").strip()
                hypotheses = body.get("hypotheses") or []
                hyp_txt = "\n".join(f"- {h}" for h in hypotheses[:6]) if isinstance(hypotheses, list) else str(hypotheses or "")
                stage4_summary = str(body.get("stage4Summary") or "").strip()

                platform_labels = {
                    "osf_blind": "OSF (Open Science Framework — Double-Blind Anonymous View-Only Link)",
                    "github_zenodo": "GitHub Repository + Zenodo Archival DOI",
                    "dataverse": "Harvard Dataverse",
                    "osf_github": "OSF Preregistration + Public GitHub Repository",
                }
                plat_label = platform_labels.get(repo_platform, repo_platform)
                repo_display = repo_url or (
                    "https://osf.io/XXXXX/?view_only=ANONYMIZED_REVIEW_TOKEN"
                    if "osf" in repo_platform
                    else "https://github.com/anonymous-review/reproducibility-package"
                )

                generated_fields: Dict[str, str] = {}
                model_used = "Structured Template Engine"
                models = body.get("models") or _load_models_list()
                enabled = [m for m in models if m.get("enabled")]
                model_id = str(body.get("modelId") or "").strip()
                chosen_model = None
                if model_id:
                    try:
                        chosen_model = _find_model(model_id, models)
                    except Exception:
                        chosen_model = enabled[0] if enabled else None
                elif enabled:
                    chosen_model = enabled[0]

                if chosen_model and manuscript:
                    field_spec_lines = "\n".join(
                        f'- "{f.get("key")}": {f.get("label")} ({f.get("hint", "")})'
                        for f in fields_def
                    )
                    lang_instr = (
                        "Write all journal submission fields in publication-ready academic English."
                        if out_lang == "en"
                        else ("请使用标准学术简体中文撰写投稿栏位内容。" if out_lang == "zh-CN" else "請使用標準學術繁體中文撰寫投稿欄位內容。")
                    )
                    sys_prompt = (
                        f"{TEMPORAL_GUARDRAIL}\n"
                        "You are a senior journal submission specialist preparing a complete, copy-paste-ready submission package "
                        f"for {publisher_name} / {target_journal}. {lang_instr}\n"
                        "Return STRICTLY a valid JSON object mapping each requested field key to its ready-to-paste text string. "
                        "For 'highlights', output 4 bullet lines each strictly <= 85 characters. "
                        "Do not wrap JSON in markdown prose outside the JSON object."
                    )
                    user_prompt = (
                        f"Target Journal: {target_journal}\nPublisher: {publisher_name}\n"
                        f"Double-Blind Review: {bool(template.get('doubleBlind', True))}\n"
                        f"Code/Data Platform: {plat_label} ({repo_display})\n"
                        f"Project Title Hint: {title_hint}\n"
                        f"Hypotheses:\n{hyp_txt[:1500]}\n"
                        f"Stage 4 Analysis Summary:\n{stage4_summary[:1800]}\n"
                        f"Manuscript Excerpt:\n{manuscript[:9000]}\n\n"
                        f"Required JSON keys:\n{field_spec_lines}\n"
                        "Output valid JSON object now:"
                    )
                    try:
                        raw_out = invoke_model(chosen_model, user_prompt, system=sys_prompt, timeout=180)
                        m_json = re.search(r"\{[\s\S]*\}", raw_out)
                        if m_json:
                            parsed = json.loads(m_json.group(0))
                            if isinstance(parsed, dict):
                                for f in fields_def:
                                    k = str(f.get("key") or "")
                                    if k in parsed and str(parsed[k]).strip():
                                        generated_fields[k] = str(parsed[k]).strip()
                                model_used = chosen_model.get("name") or "LLM"
                    except Exception:
                        pass

                # Fill any missing fields with clean, publisher-compliant structured defaults
                for f in fields_def:
                    k = str(f.get("key") or "")
                    if generated_fields.get(k):
                        continue
                    if k == "cover_letter":
                        generated_fields[k] = (
                            f"Dear Editor-in-Chief of {target_journal},\n\n"
                            f"We are pleased to submit our original manuscript entitled \"{title_hint}\" for consideration in {target_journal}. "
                            "This work integrates rigorous empirical methodology with reproducible computational analysis aligned with the journal's scope.\n\n"
                            f"All analysis scripts, processed reproducibility materials, and documentation have been prepared for {plat_label} ({repo_display}). "
                            "We confirm that this manuscript is original, has not been published previously, and is not under consideration elsewhere. "
                            "All authors have approved the manuscript and declare no competing interests.\n\n"
                            "Thank you for your time and consideration.\n\nSincerely,\n[Corresponding Author Name]\n[Affiliation & Email]"
                        )
                    elif k == "title":
                        generated_fields[k] = title_hint
                    elif k == "short_title":
                        generated_fields[k] = title_hint[:50].upper()
                    elif k == "abstract":
                        generated_fields[k] = (manuscript[:900].strip() if manuscript else f"Abstract for {title_hint}. [Please finalize after Stage 5.2 manuscript drafting.]")
                    elif k == "highlights":
                        generated_fields[k] = (
                            "- Evaluates core empirical hypotheses using reproducible analysis pipelines.\n"
                            "- Integrates multi-stage statistical, psychometric, and ML/NLP validation.\n"
                            "- Provides open-science code and anonymized materials for peer review.\n"
                            "- Establishes methodological benchmarks for future psychological research."
                        )
                    elif k == "keywords":
                        generated_fields[k] = "computational psychology; multimodal analysis; open science; reproducibility; machine learning"
                    elif k == "public_significance":
                        generated_fields[k] = (
                            f"This study ({title_hint}) demonstrates how transparent, reproducible computational methods improve the measurement and interpretation of psychological phenomena."
                        )
                    elif k == "credit":
                        generated_fields[k] = (
                            "[Author 1]: Conceptualization, Methodology, Software, Formal analysis, Writing - original draft.\n"
                            "[Author 2]: Supervision, Validation, Writing - review & editing."
                        )
                    elif k == "coi":
                        generated_fields[k] = "The authors declare that they have no known competing financial interests or personal relationships that could have appeared to influence the work reported in this paper."
                    elif k == "funding":
                        generated_fields[k] = "This research did not receive any specific grant from funding agencies in the public, commercial, or not-for-profit sectors. [Update if funded]"
                    elif k == "data_code":
                        generated_fields[k] = (
                            f"All analysis code, reproducible scripts, and anonymized study materials are available via {plat_label} at {repo_display}. "
                            "De-identified data will be archived with a permanent DOI upon acceptance."
                        )
                    elif k == "ai_disclosure":
                        generated_fields[k] = (
                            "During the preparation of this work, the authors used AI-assisted research software (PsychAI Scientist) to assist with code scaffolding and language editing. "
                            "After using this tool, the authors thoroughly verified all statistical outputs, reviewed and edited the content as needed, and take full responsibility for the content of the publication."
                        )
                    elif k == "ethics":
                        generated_fields[k] = "All procedures performed in studies involving human participants were approved by the Institutional Review Board (IRB Protocol #[XXXX]) and conducted in accordance with the Declaration of Helsinki. Informed consent was obtained from all participants."
                    elif k == "suggested_reviewers":
                        generated_fields[k] = (
                            "1. [Reviewer Name 1], [University / Affiliation], [Email] — Expertise: [Domain fit; no conflict of interest]\n"
                            "2. [Reviewer Name 2], [University / Affiliation], [Email] — Expertise: [Methodological fit; no conflict of interest]\n"
                            "3. [Reviewer Name 3], [University / Affiliation], [Email] — Expertise: [Computational/empirical fit; no conflict of interest]"
                        )
                    else:
                        generated_fields[k] = f"[{f.get('label', k)} — please review and customize]"

                # Build Open-Science Code & Registration Platform files
                readme_md = (
                    f"# Reproducibility Package — {title_hint}\n\n"
                    f"- **Target Journal**: {target_journal} ({publisher_name})\n"
                    f"- **Registration / Code Platform**: {plat_label}\n"
                    f"- **Repository URL**: `{repo_display}`\n"
                    f"- **Double-Blind Anonymized**: {'Yes' if template.get('doubleBlind') else 'No'}\n\n"
                    "## 1. Folder Structure\n"
                    "```text\n"
                    "reproducibility_package/\n"
                    "├── README.md\n"
                    "├── requirements.txt\n"
                    "├── data/                  # De-identified / synthetic schema & processed tables\n"
                    "├── scripts/               # Stage 4 preprocessing, statistics, ML, psychometrics, NLP scripts\n"
                    "├── figures/               # High-DPI (300 DPI) manuscript figures\n"
                    "└── submission_kit/        # Publisher portal copy-paste documents\n"
                    "```\n\n"
                    "## 2. Environment Setup\n"
                    "```bash\n"
                    "pip install -r requirements.txt\n"
                    "```\n\n"
                    "## 3. Reproducing Analysis Results\n"
                    + (f"{stage4_summary[:1200]}\n\n" if stage4_summary else "Run the scripts in `scripts/` in numerical order to reproduce all tables and figures.\n\n")
                    + "## 4. License & Citation\n"
                    "Code is released under GNU AGPL-3.0 / MIT (as applicable). Please cite the accompanying manuscript upon publication.\n"
                )
                double_blind_md = (
                    f"# Double-Blind & Open-Science Upload Checklist ({plat_label})\n\n"
                    "- [ ] Remove all author names, affiliations, emails, and ORCIDs from manuscript body & headers\n"
                    "- [ ] Strip personal file paths (e.g. `C:\\Users\\...`, `/home/...`) from all scripts and notebooks\n"
                    "- [ ] Remove API keys, tokens, and `.env` files before uploading code\n"
                    "- [ ] Replace public GitHub links with an anonymized view-only OSF link (or Anonymous GitHub) if double-blind\n"
                    "- [ ] Verify all figures are 300 DPI and match manuscript numbering\n"
                    "- [ ] Include `README.md` + `requirements.txt` + data dictionary in the uploaded archive\n"
                    "- [ ] Confirm IRB protocol number (masked if required) & COI/AI disclosure statements\n"
                )

                _append_activity_log({
                    "projectId": pid, "stage": "stage5", "source": "api", "action": "stage5_submission_kit_generate",
                    "detail": f"Generated 5.6 Submission Kit for {target_journal} ({publisher_name}) via {model_used}",
                    "durationMs": int((time.perf_counter() - t0) * 1000),
                })
                return self._send_json({
                    "ok": True,
                    "model": model_used,
                    "generatedAt": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
                    "fields": generated_fields,
                    "repoFiles": {
                        "README.md": readme_md,
                        "DOUBLE_BLIND_CHECKLIST.md": double_blind_md,
                        "CODE_AND_DATA_AVAILABILITY.md": generated_fields.get("data_code", ""),
                    },
                })

            if path == "/api/stage5/submission-kit/export":
                pid = body.get("projectId") or pid_hint or "my_study_01"
                local_folder = str(body.get("localFolderPath") or "").strip().strip('"').strip("'")
                tpl_id = re.sub(r"[^A-Za-z0-9_\-]+", "_", str(body.get("templateId") or "submission")).strip("_") or "submission"
                target_journal = str(body.get("targetJournal") or tpl_id).strip()
                fields_map = body.get("fields") or {}
                fields_meta = body.get("fieldsMeta") or []
                repo_files = body.get("repoFiles") or {}

                out_dir = _get_project_output_dir(pid, local_folder) / "submission_kit" / tpl_id
                out_dir.mkdir(parents=True, exist_ok=True)
                written: List[str] = []

                all_md_lines = [
                    f"# Journal Submission Copy-Paste Pack — {target_journal}",
                    f"Generated: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M')}",
                    "",
                ]
                for idx, fm in enumerate(fields_meta, start=1):
                    k = str(fm.get("key") or f"field_{idx}")
                    lbl = str(fm.get("label") or k)
                    val = str(fields_map.get(k) or "").strip()
                    fname = f"{idx:02d}_{re.sub(r'[^a-z0-9_]+', '_', k.lower())}.txt"
                    (out_dir / fname).write_text(val + "\n", encoding="utf-8")
                    written.append(fname)
                    all_md_lines.extend([f"## {idx}. {lbl}", "", val, "", "---", ""])

                (out_dir / "ALL_PORTAL_FIELDS_COPY_PASTE.md").write_text("\n".join(all_md_lines), encoding="utf-8")
                written.append("ALL_PORTAL_FIELDS_COPY_PASTE.md")

                for rf_name, rf_body in repo_files.items():
                    safe_n = re.sub(r"[^A-Za-z0-9._\-]+", "_", str(rf_name))
                    if safe_n:
                        (out_dir / safe_n).write_text(str(rf_body or ""), encoding="utf-8")
                        written.append(safe_n)

                return self._send_json({
                    "ok": True,
                    "exportDir": str(out_dir),
                    "files": written,
                })

            if path == "/api/stage5/draft-section":
                models = body.get("models") or _load_models_list()
                model = _find_model(body.get("modelId", ""), models)
                pid = body.get("projectId") or pid_hint or "my_study_01"
                local_folder = (body.get("localFolderPath") or "").strip()
                section_mode = (body.get("sectionMode") or "assemble_full").strip()  # assemble_full | results | discussion
                cur_ms = (body.get("manuscriptText") or "").strip()
                intro_draft = (body.get("introDraft") or "").strip()
                design_text = (body.get("designText") or "").strip()
                hyps = body.get("hypotheses") or []
                lit_items = body.get("litItems") or []
                viz_figs = body.get("vizFigures") or []
                journal_ctx = (body.get("journalContext") or "").strip()
                extra_instr = (body.get("extraInstruction") or "").strip()

                # Load real master_results.json and real figure paths from disk
                out_dir = _get_project_output_dir(pid, local_folder)
                mr_file = out_dir / "metrics" / "master_results.json"
                mr_text = ""
                if mr_file.exists():
                    try:
                        mr_text = mr_file.read_text(encoding="utf-8")[:16000]
                    except Exception:
                        mr_text = ""

                # Collect real figure URLs/paths for genuine Markdown embedding (deduplicated & normalized)
                fig_catalog: List[Dict[str, str]] = []
                seen_fig_names = set()
                proj_fig_dir = PROJECTS_DIR / pid / "outputs" / "figures"
                for idx_f, vf in enumerate(viz_figs[:12], 1):
                    if isinstance(vf, dict) and vf.get("pngUrl"):
                        u = str(vf.get("pngUrl")).strip()
                        # Normalize /api/stage4/figure?path=... to clean short /projects/{pid}/outputs/figures/{fname}
                        clean_u = u
                        if "/api/stage4/figure" in u:
                            q_path = (parse_qs(urlparse(u).query).get("path") or [""])[0]
                            q_name = Path(q_path.replace("\\", "/")).name if q_path else ""
                            if q_name and (proj_fig_dir / q_name).exists():
                                clean_u = f"/projects/{pid}/outputs/figures/{q_name}"
                        fname = Path(clean_u.split("?")[0]).name.lower()
                        if fname and fname in seen_fig_names:
                            continue
                        if fname:
                            seen_fig_names.add(fname)
                        fig_catalog.append({
                            "label": f"Figure {len(fig_catalog) + 1}",
                            "title": str(vf.get("title") or f"Figure {len(fig_catalog) + 1}"),
                            "url": clean_u,
                            "fname": fname,
                        })
                fig_disk_dir = out_dir / "figures"
                if fig_disk_dir.exists():
                    for fp in sorted(fig_disk_dir.glob("*.png"))[:12]:
                        if fp.name.lower() in seen_fig_names:
                            continue
                        seen_fig_names.add(fp.name.lower())
                        fig_catalog.append({
                            "label": f"Figure {len(fig_catalog) + 1}",
                            "title": fp.stem,
                            "url": f"psychai_outputs/figures/{fp.name}",
                            "fname": fp.name.lower(),
                        })
                fig_list_str = "\n".join(f"- {f['label']} ({f['title']}): `![{f['label']}]({f['url']})`" for f in fig_catalog) or "（尚無已存圖檔）"
                valid_fig_urls = {f["url"] for f in fig_catalog}

                # Format verified reference list for Discussion grounding
                ref_lines = []
                for it in lit_items[:60]:
                    if isinstance(it, dict):
                        au = str(it.get("authors") or "").strip()
                        ti = str(it.get("title") or "").strip()
                        doi = str(it.get("doi") or "").strip()
                        if au or ti:
                            ref_lines.append(f"- {au}: {ti}" + (f" (DOI: {doi})" if doi else ""))
                ref_block = "\n".join(ref_lines) if ref_lines else "（目前文獻清單為空，可引用緒論原文中已出現之文獻，嚴禁捏造不存在之作者或年份）"

                def _pick_real_fig(hint_text: str, fig_num: int) -> Optional[Dict[str, str]]:
                    if not fig_catalog:
                        return None
                    h = (hint_text or "").lower()
                    kw_rules = [
                        (("confusion", "混淆"), ("混淆", "confusion")),
                        (("arch", "flow", "framework", "架構", "流程"), ("架構", "流程", "arch", "flow")),
                        (("forest", "cross_dataset", "跨資料集", "泛化"), ("forest", "跨資料集", "泛化")),
                        (("asr", "redaction", "ml", "防捷徑"), ("asr", "ml", "防捷徑")),
                        (("icc", "rater", "validity", "信度", "效度"), ("信度", "效度", "icc")),
                        (("modality", "strategy", "漸進", "策略"), ("漸進", "策略", "modality")),
                    ]
                    for h_keys, t_keys in kw_rules:
                        if any(k in h for k in h_keys):
                            for f in fig_catalog:
                                ft = (f["title"] + " " + f["fname"]).lower()
                                if any(tk in ft for tk in t_keys):
                                    return f
                    idx = max(0, min(len(fig_catalog) - 1, fig_num - 1))
                    return fig_catalog[idx]

                def _replace_fig_placeholders(txt: str) -> str:
                    def _sub_ph(m):
                        num = int(m.group(1)) if m.group(1).isdigit() else 1
                        f = _pick_real_fig(m.group(0), num)
                        return f"![{f['label']}]({f['url']})" if f else m.group(0)
                    out_t = re.sub(r">?\s*\[Insert\s+Figure\s+(\d+)[^\]]*\]", _sub_ph, txt, flags=re.I)

                    # Validate every ![alt](url): if LLM hallucinated a non-existent filename, repair it to a real fig_catalog URL
                    seen_img_idx = [0]
                    def _sub_img(m):
                        alt, url = m.group(1), m.group(2).strip()
                        seen_img_idx[0] += 1
                        if url in valid_fig_urls:
                            return m.group(0)
                        num_m = re.search(r"(\d+)", alt) or re.search(r"fig(?:ure)?[_\s-]*(\d+)", url, flags=re.I)
                        fnum = int(num_m.group(1)) if num_m else seen_img_idx[0]
                        f = _pick_real_fig(alt + " " + url, fnum)
                        return f"![{alt or f['label']}]({f['url']})" if f else m.group(0)
                    if fig_catalog:
                        out_t = re.sub(r"!\[([^\]]*)\]\(([^)]+)\)", _sub_img, out_t)

                    # If model still omitted all markdown images despite fig_catalog existing, inject them cleanly
                    if fig_catalog and not re.search(r"!\[[^\]]*\]\([^)]+\)", out_t):
                        fig_md_block = "\n\n".join(f"![{f['label']} — {f['title']}]({f['url']})\n\n*{f['label']}.* {f['title']}." for f in fig_catalog)
                        out_t = out_t.rstrip() + "\n\n" + fig_md_block
                    return out_t

                def _strip_bold(txt: str) -> str:
                    t = re.sub(r"\*\*(.+?)\*\*", r"\1", txt)
                    t = re.sub(r"__(.+?)__", r"\1", t)
                    return t

                def _has_lazy_omission(txt: str) -> bool:
                    return any(k in txt for k in ("此處略", "承接既有方法章節", "同前略", "（略）", "(略)"))

                base_sys = (
                    f"{TEMPORAL_GUARDRAIL}\n"
                    "你是心理學與計算社會科學頂刊論文主筆。本系統採用「分章獨立精寫引擎」，你只負責把指派的那一章寫到頂刊發表水準，絕不壓縮、絕不使用任何省略佔位符。\n"
                    "【絕對硬規】\n"
                    "1. 嚴禁寫出「此處略」「承接既有方法章節」「同前略」「[Insert Figure X here]」等佔位符。\n"
                    "2. 所有統計數值必須 100% 來自下方提供的真實 master_results.json，嚴禁杜撰數字。\n"
                    "3. 插入圖片時必須使用下方提供的真實 Markdown 圖片語法 `![Figure X](...)`，並在下方附完整英文圖說。\n"
                    "4. 全文禁用粗體：嚴禁在任何段落、關鍵詞、假設編號、統計數字或圖說中使用 **...** 或 __...__ 粗體語法。\n"
                    + (f"【目標期刊定位】{journal_ctx}\n" if journal_ctx else "")
                    + _get_all_writing_skills_prompt()
                    + _get_personal_style_prompt(body)
                )

                def _gen_results() -> str:
                    r_prompt = (
                        f"=== 研究假設 ===\n{json.dumps(hyps, ensure_ascii=False)[:2500]}\n\n"
                        f"=== 真實實算結果 (master_results.json) ===\n{mr_text or '（請依現有草稿數據撰寫）'}\n\n"
                        f"=== 可直接嵌入的真實圖檔 ===\n{fig_list_str}\n\n"
                        + (f"=== 研究者補充指示 ===\n{extra_instr}\n\n" if extra_instr else "")
                        + "請以繁體中文獨立撰寫完整的 **「## 3. 結果（Results）」** 章節（建議 2,000–3,500 字）：\n"
                          "- 結構清晰對應 Study 1（人類基準 ICC → 傳統 ML 與三大效度防線 → MLLM 模態漸進與策略層級）、Study 2（開源模型復現與生理口語化增益）、Study 3（跨資料集泛化與邊界條件）。\n"
                          "- 每個關鍵發現直接對齊 H1–Hn，圖中已呈現的細節不重複堆砌，並實際嵌入上述真實圖片 Markdown 語法＋英文圖說。"
                    )
                    out = invoke_model(model, r_prompt, system=base_sys, timeout=240)
                    out = _replace_fig_placeholders(out)
                    if _has_lazy_omission(out):
                        out = invoke_model(model, r_prompt + "\n\n【系統攔截重寫】上一次輸出包含省略佔位符，請補寫完整無刪節的第 3 章結果！", system=base_sys, timeout=240)
                        out = _replace_fig_placeholders(out)
                    return out.strip()

                def _gen_discussion(results_ctx: str) -> str:
                    d_prompt = (
                        f"=== 研究假設 ===\n{json.dumps(hyps, ensure_ascii=False)[:2500]}\n\n"
                        f"=== 第 1 章緒論參考脈絡（含已引文獻） ===\n{intro_draft[:6000]}\n\n"
                        f"=== 第 3 章實算結果摘要 ===\n{results_ctx[:6000]}\n\n"
                        f"=== 已驗證參考文獻清單（討論務必與前人研究深度對話） ===\n{ref_block}\n\n"
                        + (f"=== 研究者補充指示 ===\n{extra_instr}\n\n" if extra_instr else "")
                        + "請以繁體中文獨立撰寫完整的 **「## 4. 討論（Discussion）」** 章節（務必充實達 2,800–4,000 字）：\n"
                          "- 4.1 主要發現總覽（對應 H1–Hn 逐條裁決）\n"
                          "- 4.2 逐條假設與前人實證文獻深度對話（**必須大量引用上述已驗證清單或緒論中既有真實文獻，嚴禁零引用空談，亦嚴禁捏造假文獻**）\n"
                          "- 4.3 理論與方法論貢獻（心理學小樣本學習 Psych-SSL、口語化生理融合、測量效度防線與跨架構邊界條件）\n"
                          "- 4.4 研究限制與未來方向\n"
                          "- 4.5 結論"
                    )
                    out = invoke_model(model, d_prompt, system=base_sys, timeout=240)
                    if _has_lazy_omission(out):
                        out = invoke_model(model, d_prompt + "\n\n【系統攔截重寫】上一次輸出包含省略佔位符，請輸出完整無刪節且含真實文獻對話的第 4 章討論！", system=base_sys, timeout=240)
                    return out.strip()

                def _replace_or_append_chapter(full_txt: str, ch_num: int, ch_pat: str, new_body: str) -> str:
                    m_start = re.search(ch_pat, full_txt, flags=re.I | re.M)
                    if not m_start:
                        return (full_txt.rstrip() + "\n\n---\n\n" + new_body).strip()
                    next_pat = rf"(?im)^#{{1,3}}\s*(?:{ch_num + 1}\.|References|參考文獻|附錄)"
                    m_end = re.search(next_pat, full_txt[m_start.end():])
                    end_pos = (m_start.end() + m_end.start()) if m_end else len(full_txt)
                    return (full_txt[:m_start.start()].rstrip() + "\n\n" + new_body + "\n\n" + full_txt[end_pos:].lstrip()).strip()

                if section_mode == "results":
                    sec_res = _gen_results()
                    final_ms = _replace_or_append_chapter(cur_ms, 3, r"^#{1,3}\s*(?:3\.?\s*)?(?:結果|Results?)\b", sec_res)
                    note = f"獨立精寫第 3 章結果（{len(sec_res)} 字），其他章節 100% 原封保留"
                elif section_mode == "discussion":
                    sec_disc = _gen_discussion(cur_ms)
                    final_ms = _replace_or_append_chapter(cur_ms, 4, r"^#{1,3}\s*(?:4\.?\s*)?(?:討論|Discussion)\b", sec_disc)
                    note = f"獨立深寫第 4 章討論含文獻對話（{len(sec_disc)} 字），其他章節 100% 原封保留"
                else:
                    # assemble_full: verbatim Ch1 + verbatim Ch2 + dedicated Ch3 + dedicated Ch4
                    ch1 = intro_draft or "## 1. 緒論（Introduction）\n（請先於階段 1 補齊緒論）"
                    if not re.match(r"^\s*#", ch1):
                        ch1 = "## 1. 緒論（Introduction）\n\n" + ch1
                    ch2 = design_text or "## 2. 研究方法（Method）\n（請先於階段 2 補齊研究方法）"
                    if not re.match(r"^\s*#", ch2):
                        ch2 = "## 2. 研究方法（Method）\n\n" + ch2
                    ch3 = _gen_results()
                    ch4 = _gen_discussion(ch3)
                    final_ms = f"{ch1}\n\n---\n\n{ch2}\n\n---\n\n{ch3}\n\n---\n\n{ch4}".strip()
                    note = f"逐章組裝無刪節全文完成（第1章 {len(ch1)}字 + 第2章 {len(ch2)}字 + 第3章 {len(ch3)}字 + 第4章 {len(ch4)}字）"

                final_ms = _strip_bold(final_ms)
                _append_activity_log({
                    "projectId": pid, "stage": "stage5", "source": "api", "action": f"stage5_draft_{section_mode}",
                    "detail": f"{note}（模型：{model.get('name')}）",
                    "durationMs": int((time.perf_counter() - t0) * 1000),
                })
                return self._send_json({"ok": True, "manuscriptText": final_ms, "note": note, "model": model.get("name")})

            if path == "/api/stage5/translate-en":
                models = body.get("models") or _load_models_list()
                model = _find_model(body.get("modelId", ""), models)
                pid = body.get("projectId") or pid_hint or "my_study_01"
                src_text = (body.get("manuscriptText") or "").strip()
                journal_ctx = (body.get("journalContext") or "").strip()
                if not src_text:
                    return self._send_json({"error": "目前論文稿件為空，請先載入或撰寫中文稿件。"}, 400)

                # Split long manuscripts into clean paragraph chunks (~3,200 chars each) so nothing is truncated
                paras = [p for p in src_text.split("\n\n") if p.strip()]
                chunks: List[str] = []
                buf = ""
                for pr in paras:
                    if len(buf) + len(pr) + 2 > 3200 and buf:
                        chunks.append(buf)
                        buf = pr
                    else:
                        buf = (buf + "\n\n" + pr) if buf else pr
                if buf:
                    chunks.append(buf)
                if not chunks:
                    chunks = [src_text[:3500]]

                system = (
                    f"{TEMPORAL_GUARDRAIL}\n"
                    "You are a native English-speaking senior editor for top-tier Q1 psychology, behavioral science, and computational social science journals (e.g., Psychological Science, Nature Human Behaviour, Behavior Research Methods).\n"
                    + (f"Target journal positioning: {journal_ctx}\n" if journal_ctx else "")
                    + "Translate the following Chinese academic manuscript section into publication-ready, idiomatic **APA 7 academic English**:\n"
                    "1. Preserve ALL section numbering, Markdown headings, tables, statistical notations (p, r, d, CI, SD, β, F, t, ±), and in-text citations (e.g., Haidt, 2003) verbatim.\n"
                    "2. Use crisp, natural, active scholarly prose; strictly AVOID overused AI clichés ('delve', 'tapestry', 'pivotal', 'paramount', 'underscore', 'testament', 'multifaceted', 'in conclusion').\n"
                    "3. Do NOT omit any arguments, citations, or empirical numbers. Output ONLY the translated English text with no preamble."
                )
                en_parts: List[str] = []
                for idx_c, ch in enumerate(chunks[:12]):
                    part_en = invoke_model(model, ch, system=system, timeout=180)
                    en_parts.append(part_en.strip())
                en_full = "\n\n".join(en_parts)

                out_dir = _project_dir(pid) / "outputs"
                out_dir.mkdir(parents=True, exist_ok=True)
                out_file = out_dir / "manuscript_en.md"
                out_file.write_text(en_full + "\n", encoding="utf-8")
                _append_activity_log({
                    "projectId": pid, "stage": "stage5", "source": "api", "action": "stage5_translate_en",
                    "detail": f"中文稿件翻譯為頂刊英文（{model.get('name')}，共 {len(chunks)} 段，產出 {len(en_full)} 字元）",
                    "durationMs": int((time.perf_counter() - t0) * 1000),
                })
                return self._send_json({
                    "ok": True,
                    "englishText": en_full,
                    "chunks": len(chunks),
                    "savedPath": _to_display_path(out_file),
                    "model": model.get("name"),
                })

            if path == "/api/rebuttal/action":
                models = body.get("models") or _load_models_list()
                model = _find_model(body.get("modelId", ""), models)
                pid = body.get("projectId") or pid_hint or "my_study_01"
                action = (body.get("action") or "chat").strip()
                decision_letter = (body.get("decisionLetter") or "").strip()
                manuscript = (body.get("manuscriptText") or "").strip()
                items = body.get("items") or []
                response_draft = (body.get("responseDraft") or "").strip()
                history = body.get("history") or []
                user_msg = (body.get("message") or "").strip()

                if action == "parse_comments":
                    if not decision_letter:
                        return self._send_json({"error": "請先貼上期刊編輯與審稿人（Reviewer 1/2/3）的審稿意見信！"}, 400)
                    system = (
                        f"{TEMPORAL_GUARDRAIL}\n"
                        "你是頂刊資深審稿回覆策略專家。請將使用者提供的期刊決定信（Decision Letter）拆解為結構化、逐條對應的審稿意見清單。\n"
                        "請回傳嚴格 JSON 陣列（包在 ```json ... ``` 內），每個物件包含：\n"
                        '{"id": "E1 / R1-1 / R2-1", "reviewer": "Editor / Reviewer 1 / Reviewer 2", "severity": "Major / Minor", "comment": "原文重點摘要（繁中＋保留英文關鍵詞）", "strategy": "具體建議修稿與回覆策略（繁中）", "needExtraExp": false, "status": "todo"}'
                    )
                    raw = invoke_model(model, f"【審稿決定信全文】\n{decision_letter[:14000]}", system=system, timeout=180)
                    jm = re.search(r"```json\s*([\s\S]*?)```", raw)
                    jstr = jm.group(1).strip() if jm else raw.strip()
                    try:
                        parsed_items = json.loads(jstr)
                        if isinstance(parsed_items, dict):
                            parsed_items = [parsed_items]
                    except Exception:
                        parsed_items = [{"id": "R1-1", "reviewer": "Reviewer 1", "severity": "Major", "comment": decision_letter[:300], "strategy": raw[:400], "needExtraExp": False, "status": "todo"}]
                    _append_activity_log({
                        "projectId": pid, "stage": "rebuttal", "source": "api", "action": "rebuttal_parse",
                        "detail": f"拆解審稿意見為 {len(parsed_items)} 條 Major/Minor 任務（{model.get('name')}）",
                        "durationMs": int((time.perf_counter() - t0) * 1000),
                    })
                    return self._send_json({"ok": True, "items": parsed_items, "model": model.get("name")})

                if action == "draft_response":
                    lang = body.get("lang") or "en"
                    lang_note = "請使用**頂刊母語級英文**撰寫正式 Point-by-Point Response Letter（禮貌、堅定、具體引用修訂後的頁碼／段落與 Original → Revised 對照）。" if lang == "en" else "請使用**繁體中文**撰寫逐點審稿回覆草稿（含禮貌致謝、逐點回覆、Original → Revised 修改對照）。"
                    system = (
                        f"{TEMPORAL_GUARDRAIL}\n"
                        "你是心理學與行為科學頂刊資深作者，擅長撰寫高說服力的 Major Revision 逐點審稿回覆信（Point-by-Point Response to Reviewers）。\n"
                        f"{lang_note}\n"
                        "結構要求：\n"
                        "1. 開頭致編輯感謝信（Dear Editor, ... 摘要核心修訂亮點）。\n"
                        "2. 依 Editor → Reviewer 1 → Reviewer 2 逐條回覆：每條包含 `> Comment`、`Response` 與 `Action Taken (Original → Revised)`。\n"
                        "3. 嚴禁敷衍或防禦性語氣，對於無法新增的實驗要提出方法學理據與 Limitations 補述。"
                    )
                    prompt = (
                        f"【拆解後的審稿意見與回覆策略】\n{json.dumps(items, ensure_ascii=False, indent=2)[:8000]}\n\n"
                        + (f"【原稿節錄】\n{manuscript[:4000]}\n\n" if manuscript else "")
                        + (f"【補充要求】\n{user_msg}" if user_msg else "請產出完整、可直接提交的逐點審稿回覆信：")
                    )
                    draft = invoke_model(model, prompt, system=system, timeout=180)
                    out_dir = _project_dir(pid) / "outputs"
                    out_dir.mkdir(parents=True, exist_ok=True)
                    out_f = out_dir / f"Response_to_Reviewers_{lang}.md"
                    out_f.write_text(draft + "\n", encoding="utf-8")
                    _append_activity_log({
                        "projectId": pid, "stage": "rebuttal", "source": "api", "action": "rebuttal_draft",
                        "detail": f"撰寫逐點審稿回覆信（{lang}，{len(draft)} 字，{model.get('name')}）",
                        "durationMs": int((time.perf_counter() - t0) * 1000),
                    })
                    return self._send_json({"ok": True, "responseDraft": draft, "savedPath": _to_display_path(out_f), "model": model.get("name")})

                # Interactive rebuttal chat
                conv = "\n".join(f"{'作者' if h.get('role') == 'user' else 'AI審稿回覆顧問'}: {h.get('text', '')}" for h in history[-8:])
                system = (
                    f"{TEMPORAL_GUARDRAIL}\n"
                    "你是頂刊審稿回覆顧問，協助作者打磨每一條審稿意見的應對策略、語氣與稿件修改段落。請用繁體中文精簡具體回覆（350 字內），必要時提供可直接貼進英文回覆信的範例句。"
                )
                att_block = _format_chat_attachments(body)
                prompt = (
                    f"【審稿條目摘要】\n{json.dumps(items[:15], ensure_ascii=False)[:3500]}\n\n"
                    + (f"【目前回覆信草稿（前 3000 字）】\n{response_draft[:3000]}\n\n" if response_draft else "")
                    + f"【討論紀錄】\n{conv}\n\n"
                    + (f"{att_block}\n" if att_block else "")
                    + f"作者最新提問：{user_msg}"
                )
                reply = invoke_model(model, prompt, system=system, timeout=150)
                return self._send_json({"ok": True, "reply": reply, "model": model.get("name")})

            if path == "/api/stage5/render":
                pid = body.get("projectId", "demo_moral")
                url = _try_render_figure_png(_project_dir(pid))
                _append_activity_log({
                    "projectId": pid, "stage": "stage5", "source": "api", "action": "stage5_render",
                    "detail": f"繪製 300-DPI 圖表（hasMatplotlib={url is not None}）",
                    "durationMs": int((time.perf_counter() - t0) * 1000),
                })
                return self._send_json({"ok": True, "pngUrl": url, "hasMatplotlib": url is not None})

            if path == "/api/stage5/upload-manuscript":
                import zipfile
                import xml.etree.ElementTree as ET
                pid = body.get("projectId", "my_study_01")
                filename = Path(body.get("filename", "manuscript.docx")).name
                raw = base64.b64decode(body.get("contentBase64", ""))
                ms_dir = _project_dir(pid) / "manuscripts"
                ms_dir.mkdir(parents=True, exist_ok=True)
                dst = ms_dir / filename
                dst.write_bytes(raw)
                ext = dst.suffix.lower()
                if ext == ".docx":
                    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
                        xml_bytes = zf.read("word/document.xml")
                    root = ET.fromstring(xml_bytes)
                    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
                    paras = []
                    for p in root.findall(".//w:p", ns):
                        txt = "".join(t.text or "" for t in p.findall(".//w:t", ns)).strip()
                        if txt:
                            paras.append(txt)
                    extracted = "\n\n".join(paras)
                else:
                    extracted = raw.decode("utf-8-sig", errors="replace")
                preview_html = ""
                if ext == ".docx":
                    try:
                        preview_html = _extract_docx_rich_html(raw)
                    except Exception:
                        preview_html = ""
                _append_activity_log({
                    "projectId": pid, "stage": "stage5", "source": "api", "action": "stage5_upload_manuscript",
                    "detail": f"上傳現有稿件：{filename}（共 {len(extracted)} 字）",
                    "durationMs": int((time.perf_counter() - t0) * 1000),
                })
                return self._send_json({"ok": True, "filename": filename, "text": extracted, "previewHtml": preview_html, "chars": len(extracted), "savedPath": str(dst)})

            if path == "/api/stage6/review":
                models = body.get("models") or _load_models_list()
                reviewer_ids = body.get("reviewerIds") or []
                text = body.get("manuscriptText") or ""
                target_models = [
                    m for m in models
                    if m.get("id") in reviewer_ids and m.get("enabled")
                    and (m.get("type") in ("api", "cli") or (m.get("type") == "ssh" and m.get("llamaBin")))
                ]
                if not target_models:
                    raise RuntimeError("所選聯審模型中沒有已啟用的可執行模型。")

                system = (
                    f"{TEMPORAL_GUARDRAIL}\n"
                    "你是心理學 Q1 期刊嚴格審稿人。請對以下稿件提供獨立審稿意見（繁體中文），包含："
                    "1) 裁決（Accept / Minor Revision / Major Revision / Reject）"
                    "2) 2–3 項核心優點與 P0/P1 必改缺陷（若指出 P0 缺陷，不得給 Accept）。精簡在 260 字內。"
                    + _get_all_writing_skills_prompt()
                )

                def _one(m: Dict[str, Any]) -> Dict[str, Any]:
                    try:
                        out = invoke_model(m, text[:8000], system=system, timeout=180)
                        verdict = "Major Revision" if "Major" in out else "Minor Revision" if "Minor" in out else "Reject" if "Reject" in out else "Review Done"
                        return {"name": m.get("name"), "ok": True, "verdict": verdict, "comment": out}
                    except Exception as e:
                        return {"name": m.get("name"), "ok": False, "verdict": "Error", "comment": str(e)}

                with concurrent.futures.ThreadPoolExecutor(max_workers=min(5, len(target_models))) as ex:
                    reviews = list(ex.map(_one, target_models))
                _append_activity_log({
                    "projectId": pid_hint, "stage": "stage5", "source": "api", "action": "stage5_review",
                    "detail": f"五模型獨立聯審完成（{len(reviews)} 位評委）",
                    "durationMs": int((time.perf_counter() - t0) * 1000),
                    "meta": {"verdicts": [{r["name"]: r["verdict"]} for r in reviews]},
                })
                return self._send_json({"ok": True, "reviews": reviews})

            if path == "/api/agent/run":
                models = body.get("models") or _load_models_list()
                model = _find_model(body.get("modelId", ""), models)
                pid = body.get("projectId", "my_study_01")
                task_text = (body.get("task") or "").strip()
                if not task_text:
                    raise RuntimeError("請輸入要交給本機研究 Agent 執行的任務內容。")
                mode = body.get("mode", "read_only")
                max_steps = int(body.get("maxSteps") or 6)
                local_folder = (body.get("localFolderPath") or "").strip()
                project_ctx = (body.get("projectContext") or "").strip()
                if local_folder:
                    ws_path = _resolve_local_path(local_folder)
                    if not ws_path.exists() or not ws_path.is_dir():
                        raise RuntimeError(f"找不到綁定的專案資料夾：{local_folder}")
                else:
                    ws_path = _project_dir(pid)
                result = run_agent_task(
                    invoke_fn=invoke_model,
                    model=model,
                    workspace=ws_path,
                    task=task_text,
                    mode=mode,
                    max_steps=max_steps,
                    skills_prompt=f"\n{TEMPORAL_GUARDRAIL}\n" + _get_all_writing_skills_prompt(),
                    project_context=project_ctx,
                )
                _append_activity_log({
                    "projectId": pid, "stage": "agent", "source": "api", "action": "local_agent_run",
                    "detail": f"本機研究 Agent（{model.get('name')}｜{mode}｜{len(result.get('steps', []))} 步）：{task_text[:90]}",
                    "durationMs": int((time.perf_counter() - t0) * 1000),
                    "meta": {"workspace": result.get("workspace"), "steps": len(result.get("steps", []))},
                })
                return self._send_json(result)

            if path == "/api/reader/list-pdfs":
                paper_lib_dir = (body.get("paperLibDir") or os.environ.get("PSYCHAI_PAPER_LIB_DIR") or str(DATA_DIR / "papers")).strip()
                q = (body.get("query") or "").strip().lower()
                root_p = _resolve_local_path(paper_lib_dir)
                if not root_p.exists() or not root_p.is_dir():
                    raise RuntimeError(f"找不到設定的 PDF 資料夾：{paper_lib_dir}（請至 ⚙ 設定 → 3. 路徑與資料治理 確認）")
                pdfs = []
                # Fast bounded walk (never stat thousands of files over /mnt/c 9P!)
                for dirpath, dirnames, filenames in os.walk(str(root_p)):
                    dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
                    dp = Path(dirpath)
                    for fn in sorted(filenames):
                        if not fn.lower().endswith(".pdf") or fn.startswith(".") or fn.startswith("~$"):
                            continue
                        p = dp / fn
                        rel = p.relative_to(root_p).as_posix()
                        if q and q not in fn.lower() and q not in rel.lower():
                            continue
                        dual_cand_1 = dp / "translated" / f"{p.stem}-dual.pdf"
                        dual_cand_2 = dp / f"{p.stem}-dual.pdf"
                        dual_p = dual_cand_1 if dual_cand_1.exists() else (dual_cand_2 if dual_cand_2.exists() else None)
                        pdfs.append({
                            "name": fn,
                            "relPath": rel,
                            "path": _to_display_path(p),
                            "sizeKb": 0,
                            "mtime": "",
                            "isDual": p.stem.endswith("-dual") or p.stem.endswith(".dual"),
                            "hasDualPdf": dual_p is not None,
                            "dualPdfPath": _to_display_path(dual_p) if dual_p else "",
                        })
                        if len(pdfs) >= 200:
                            break
                    if len(pdfs) >= 200:
                        break
                _append_activity_log({
                    "projectId": pid_hint, "stage": "reader", "source": "api", "action": "reader_list_pdfs",
                    "detail": f"掃描唯一 PDF 資料夾：{len(pdfs)} 份（關鍵字：{q or '全部'}）",
                    "durationMs": int((time.perf_counter() - t0) * 1000),
                })
                return self._send_json({"ok": True, "paperLibDir": _to_display_path(root_p), "items": pdfs})

            if path == "/api/reader/page-info":
                import fitz  # PyMuPDF
                raw_p = (body.get("filePath") or "").strip()
                page_num = max(1, int(body.get("pageNum") or 1))
                p = _resolve_local_path(raw_p)
                if not p.exists() or not p.is_file():
                    raise RuntimeError(f"找不到 PDF 檔案：{raw_p}")
                doc = fitz.open(str(p))
                total = len(doc)
                page_num = min(page_num, max(1, total))
                txt = doc[page_num - 1].get_text("text") if total > 0 else ""
                doc.close()
                notes_file = p.parent / "translated" / f"{p.stem}_psychai_notes.json"
                saved_notes = None
                if notes_file.exists():
                    try:
                        saved_notes = json.loads(notes_file.read_text(encoding="utf-8"))
                    except Exception:
                        saved_notes = None
                # Merge with GlobalTranslationCache (SHA-256 content-addressed across all folders & modules)
                global_cache_hit = False
                try:
                    from translation_cache import GlobalTranslationCache
                    g_entry = GlobalTranslationCache(CONFIG_DIR / "translation_cache").get_pdf_entry(p)
                    if g_entry and isinstance(g_entry.get("pages"), dict) and g_entry["pages"]:
                        global_cache_hit = True
                        if saved_notes is None:
                            saved_notes = dict(g_entry)
                        else:
                            merged_pages = dict(g_entry.get("pages") or {})
                            if isinstance(saved_notes.get("pages"), dict):
                                merged_pages.update(saved_notes["pages"])
                            saved_notes["pages"] = merged_pages
                            if not saved_notes.get("translatedText") and g_entry.get("translatedText"):
                                saved_notes["translatedText"] = g_entry["translatedText"]
                                saved_notes["translatedPagesLabel"] = g_entry.get("translatedPagesLabel", "")
                except Exception:
                    pass
                dual_files = sorted((p.parent / "translated").glob(f"{p.stem}*dual*.pdf"), key=lambda x: x.stat().st_mtime, reverse=True) if (p.parent / "translated").exists() else []
                return self._send_json({
                    "ok": True,
                    "pageCount": total,
                    "pageNum": page_num,
                    "text": txt,
                    "savedNotes": saved_notes,
                    "globalCacheHit": global_cache_hit,
                    "dualPdfPath": _to_display_path(dual_files[0]) if dual_files else "",
                })

            if path == "/api/reader/save-notes":
                raw_p = (body.get("filePath") or "").strip()
                p = _resolve_local_path(raw_p)
                out_dir = p.parent / "translated"
                out_dir.mkdir(parents=True, exist_ok=True)
                notes_file = out_dir / f"{p.stem}_psychai_notes.json"
                existing = {}
                if notes_file.exists():
                    try:
                        existing = json.loads(notes_file.read_text(encoding="utf-8"))
                    except Exception:
                        existing = {}
                pages_map = existing.get("pages") if isinstance(existing.get("pages"), dict) else {}
                if isinstance(body.get("pages"), dict):
                    pages_map.update(body.get("pages"))
                ps = int(body.get("pageStart") or 1)
                pe = int(body.get("pageEnd") or ps)
                if body.get("translatedText") and ps == pe:
                    pages_map[str(ps)] = {
                        "text": body.get("translatedText"),
                        "label": body.get("translatedPagesLabel") or f"第 {ps} 頁",
                        "updatedAt": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    }
                payload = {
                    "pdfPath": _to_display_path(p),
                    "translatedText": body.get("translatedText") or existing.get("translatedText") or "",
                    "translatedPagesLabel": body.get("translatedPagesLabel") or existing.get("translatedPagesLabel") or "",
                    "pageStart": ps,
                    "pageEnd": pe,
                    "pages": pages_map,
                    "chatHistory": body.get("chatHistory") or existing.get("chatHistory") or [],
                    "updatedAt": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                }
                notes_file.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
                return self._send_json({"ok": True, "savedPath": _to_display_path(notes_file)})

            if path == "/api/reader/translate":
                import fitz
                raw_p = (body.get("filePath") or "").strip()
                mode = body.get("mode", "side_panel")  # side_panel | dual_pdf
                page_start = max(1, int(body.get("pageStart") or 1))
                page_end = max(page_start, int(body.get("pageEnd") or page_start))
                models = body.get("models") or _load_models_list()
                model = _find_model(body.get("modelId", ""), models)
                p = _resolve_local_path(raw_p)
                if not p.exists() or not p.is_file():
                    raise RuntimeError(f"找不到 PDF 檔案：{raw_p}")

                if mode == "dual_pdf":
                    pdf2zh_bin = Path(os.environ.get("PDF2ZH_BIN") or shutil.which("pdf2zh_next") or "")
                    if not pdf2zh_bin.exists():
                        raise RuntimeError("找不到 pdf2zh_next 執行檔（請先安裝 pdf2zh_next 或設定環境變數 PDF2ZH_BIN）。")
                    out_dir = p.parent / "translated"
                    out_dir.mkdir(parents=True, exist_ok=True)
                    env = os.environ.copy()
                    # Use DeepSeek or OpenAI key from PsychAI secrets.env or pdf-translate-watch
                    from llm_router import get_secret
                    ds_key = get_secret("m_deepseek_api", "deepseek")
                    oai_key = get_secret("m_openai_api", "openai")
                    use_oai = (model.get("provider") == "openai") and bool(oai_key)
                    cmd = [str(pdf2zh_bin), str(p), "--output", str(out_dir), "--lang-in", "en", "--lang-out", "zh-TW", "--qps", "8"]
                    if use_oai:
                        env["OPENAI_API_KEY"] = oai_key
                        cmd.extend(["--openai", "--openai-model", model.get("modelId") or "gpt-4.1-mini", "--openai-api-key", oai_key])
                    elif ds_key:
                        env["DEEPSEEK_API_KEY"] = ds_key
                        cmd.extend(["--deepseek", "--deepseek-model", "deepseek-chat", "--deepseek-api-key", ds_key])
                    else:
                        raise RuntimeError("輸出雙語對照 PDF 需要 DeepSeek 或 OpenAI API Key（請至 ⚙ 設定確認）。")
                    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600, env=env)
                    # Find generated dual pdf
                    dual_files = sorted(out_dir.glob(f"{p.stem}*dual*.pdf"), key=lambda x: x.stat().st_mtime, reverse=True)
                    if not dual_files:
                        raise RuntimeError(f"雙語 PDF 翻譯未產生輸出檔（exit={proc.returncode}）：{(proc.stderr or proc.stdout)[-400:]}")
                    dual_disp = _to_display_path(dual_files[0])
                    _append_activity_log({
                        "projectId": pid_hint, "stage": "reader", "source": "api", "action": "reader_translate_dual_pdf",
                        "detail": f"輸出左右雙語對照 PDF：{dual_disp}",
                        "durationMs": int((time.perf_counter() - t0) * 1000),
                    })
                    return self._send_json({"ok": True, "mode": "dual_pdf", "dualPdfPath": dual_disp, "filename": dual_files[0].name})

                # Fast side-panel translation (pages page_start..page_end)
                # 0. Check GlobalTranslationCache first (SHA-256 content-addressed across Reader & Full-Text Screening)
                force_retrans = bool(body.get("force", False))
                target_lang = str(body.get("targetLang") or "zh-TW").strip()
                doc = fitz.open(str(p))
                total = len(doc)
                ps = min(page_start, max(1, total))
                pe = min(page_end, max(1, total))
                if not force_retrans:
                    try:
                        from translation_cache import GlobalTranslationCache
                        g_hit = GlobalTranslationCache(CONFIG_DIR / "translation_cache").get_pdf_pages(p, ps, pe, target_lang)
                        if g_hit and g_hit.get("text"):
                            doc.close()
                            return self._send_json({
                                "ok": True,
                                "mode": "side_panel",
                                "translatedText": g_hit["text"],
                                "translatedPagesLabel": f"{g_hit.get('label', f'第 {ps}–{pe} 頁')} · ⚡ 全域快取命中",
                                "pageStart": ps,
                                "pageEnd": pe,
                                "pageCount": total,
                                "cached": True,
                            })
                    except Exception:
                        pass
                # Primary strategy: reuse BabelDOC DocLayout-YOLO (same engine as pdf2zh_next dual-PDF)
                # Fallback strategy: PyMuPDF 2-column & diagram-noise heuristic
                layout_engine = "PyMuPDF 雙欄濾噪"
                babeldoc_pages: Dict[str, str] = {}
                try:
                    extractor_py = Path(__file__).resolve().parent / "pdf_layout_extractor.py"
                    babel_py = Path(os.environ.get("PDF2ZH_PYTHON") or sys.executable)
                    if extractor_py.exists() and babel_py.exists():
                        proc = subprocess.run(
                            [str(babel_py), str(extractor_py), str(p), str(ps), str(pe)],
                            capture_output=True, text=True, timeout=60,
                        )
                        if proc.returncode == 0 and proc.stdout.strip():
                            parsed_out = json.loads(proc.stdout.strip().splitlines()[-1])
                            if parsed_out.get("ok") and isinstance(parsed_out.get("pages"), dict):
                                babeldoc_pages = parsed_out["pages"]
                                layout_engine = "BabelDOC DocLayout-YOLO"
                except Exception:
                    babeldoc_pages = {}

                chunks = []
                for pg in range(ps, pe + 1):
                    t_pg = (babeldoc_pages.get(str(pg)) or "").strip()
                    if not t_pg:
                        t_pg = _extract_clean_pdf_page_text(doc[pg - 1])
                    if not t_pg:
                        t_pg = (doc[pg - 1].get_text("text") or "").strip()
                    if t_pg:
                        chunks.append(f"--- Page {pg} ---\n{t_pg}")
                doc.close()
                orig_text = "\n\n".join(chunks)
                if not orig_text.strip():
                    raise RuntimeError(f"第 {ps}–{pe} 頁無法擷取文字（可能是掃描圖片型 PDF）。")
                req_model_id = str(body.get("modelId") or "").strip()
                from translation_cache import FreeMachineTranslator
                if FreeMachineTranslator.is_free_engine(req_model_id):
                    translated, model_display_name = FreeMachineTranslator.translate(
                        orig_text[:12000], engine_id=req_model_id, target_lang=target_lang
                    )
                else:
                    system = (
                        "你是心理學與計算社會科學頂刊專業學術譯者。請將以下經 BabelDOC 版面辨識擷取的英文論文頁面精準翻譯為自然流暢的**繁體中文**：\n"
                        "1. 保留完整段落、標題（`##`）與圖表說明（`>`），重要專有名詞首次出現可附英文原詞。\n"
                        "2. 統計符號（p, r, d, CI, SD, β, F, t, ±）與文內引用（如 Haidt, 2003）保持原樣不亂改。\n"
                        "3. 若原文跨欄或被圖表隔開導致語句不連續，請自然銜接成通順的學術段落；若仍有零碎圖表標籤則忽略不翻。\n"
                        "4. 只輸出翻譯結果，不加多餘開場白。"
                    )
                    translated = invoke_model(model, orig_text[:12000], system=system, timeout=180)
                    model_display_name = model.get("name") or req_model_id
                # Persist translation permanently alongside the PDF in translated/<stem>_psychai_notes.json
                notes_dir = p.parent / "translated"
                notes_dir.mkdir(parents=True, exist_ok=True)
                notes_file = notes_dir / f"{p.stem}_psychai_notes.json"
                existing_notes = {}
                if notes_file.exists():
                    try:
                        existing_notes = json.loads(notes_file.read_text(encoding="utf-8"))
                    except Exception:
                        existing_notes = {}
                pages_label = f"第 {ps}–{pe} 頁 / 共 {total} 頁 · {model_display_name} · {layout_engine}"
                pages_map = existing_notes.get("pages") if isinstance(existing_notes.get("pages"), dict) else {}
                now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                if ps == pe:
                    pages_map[str(ps)] = {"text": translated, "label": pages_label, "updatedAt": now_str}
                else:
                    # Store range under each covered page if single-page not already present, plus range key
                    for pg_i in range(ps, pe + 1):
                        pages_map[str(pg_i)] = {"text": translated, "label": pages_label, "updatedAt": now_str}
                existing_notes.update({
                    "pdfPath": _to_display_path(p),
                    "translatedText": translated,
                    "translatedPagesLabel": pages_label,
                    "pageStart": ps,
                    "pageEnd": pe,
                    "pages": pages_map,
                    "updatedAt": now_str,
                })
                notes_file.write_text(json.dumps(existing_notes, ensure_ascii=False, indent=2), encoding="utf-8")
                try:
                    from translation_cache import GlobalTranslationCache
                    GlobalTranslationCache(CONFIG_DIR / "translation_cache").put_pdf_pages(
                        p, ps, pe, translated, pages_label, target_lang=target_lang
                    )
                except Exception:
                    pass
                _append_activity_log({
                    "projectId": pid_hint, "stage": "reader", "source": "api", "action": "reader_translate_side",
                    "detail": f"右側即時翻譯 {p.name}（第 {ps}–{pe} 頁，{model.get('name')}）並永久存檔至 {notes_file.name}",
                    "durationMs": int((time.perf_counter() - t0) * 1000),
                })
                return self._send_json({
                    "ok": True,
                    "mode": "side_panel",
                    "pageStart": ps,
                    "pageEnd": pe,
                    "pageCount": total,
                    "originalText": orig_text,
                    "translatedText": translated,
                    "pages": pages_map,
                    "savedNotesPath": _to_display_path(notes_file),
                    "model": model.get("name"),
                })

            if path == "/api/reader/chat":
                import fitz
                raw_p = (body.get("filePath") or "").strip()
                page_num = max(1, int(body.get("pageNum") or 1))
                history = body.get("history") or []
                user_msg = (body.get("message") or "").strip()
                models = body.get("models") or _load_models_list()
                model = _find_model(body.get("modelId", ""), models)
                p = _resolve_local_path(raw_p)
                if not p.exists() or not p.is_file():
                    raise RuntimeError(f"找不到 PDF 檔案：{raw_p}")
                doc = fitz.open(str(p))
                total = len(doc)
                p1_txt = (doc[0].get_text("text") or "")[:2500] if total > 0 else ""
                cur_txt = (doc[min(page_num, total) - 1].get_text("text") or "")[:5000] if total > 0 else ""
                doc.close()
                conv = "\n".join(f"{'研究者' if h.get('role') == 'user' else 'AI閱讀導師'}: {h.get('text', '')}" for h in history[-8:])
                system = (
                    f"{TEMPORAL_GUARDRAIL}\n"
                    "你是心理學與計算社會科學論文深度閱讀導師。請嚴格根據以下 PDF 原文（第 1 頁摘要與目前閱讀頁），用**繁體中文**精準回答使用者的閱讀提問（拆解研究問題、方法設計、統計推論、局限或對使用者研究的啟發；原文沒寫的請明講，嚴禁腦補）。"
                )
                att_block = _format_chat_attachments(body)
                prompt = f"【論文檔名】{p.name}（共 {total} 頁，目前第 {page_num} 頁）\n\n【第 1 頁節錄】\n{p1_txt}\n\n【第 {page_num} 頁全文】\n{cur_txt}\n\n【先前閱讀討論】\n{conv}\n\n{att_block}\n研究者提問：{user_msg}"
                reply = invoke_model(model, prompt, system=system, timeout=180)
                _append_activity_log({
                    "projectId": pid_hint, "stage": "reader", "source": "api", "action": "reader_chat",
                    "detail": f"文獻閱讀輔助問答 {p.name} P.{page_num}（{model.get('name')}）：{user_msg[:80]}",
                    "durationMs": int((time.perf_counter() - t0) * 1000),
                })
                return self._send_json({"ok": True, "reply": reply, "model": model.get("name")})

            if path == "/api/fs/pick-file":
                picked = _win_native_pick("file")
                return self._send_json({"ok": True, "path": picked, "cancelled": not bool(picked)})

            if path == "/api/fs/pick-folder":
                picked = _win_native_pick("folder")
                return self._send_json({"ok": True, "path": picked, "cancelled": not bool(picked)})

            if path == "/api/fs/list-folder":
                raw_folder = (body.get("folderPath") or "").strip()
                exts = [e.lower() for e in (body.get("extensions") or [".docx", ".md", ".txt", ".csv", ".pdf"])]
                p = _resolve_local_path(raw_folder)
                if not p.exists() or not p.is_dir():
                    raise RuntimeError(f"找不到本機資料夾：{raw_folder}（解析為 {p}）")
                files = []
                folders = []
                for child in sorted(p.iterdir(), key=lambda x: (not x.is_dir(), x.name.lower())):
                    if child.name.startswith(".") or child.name.startswith("~$"):
                        continue
                    if child.is_dir():
                        folders.append({"name": child.name, "path": _to_display_path(child)})
                    elif not exts or child.suffix.lower() in exts:
                        st_stat = child.stat()
                        files.append({
                            "name": child.name,
                            "ext": child.suffix.lower(),
                            "path": _to_display_path(child),
                            "sizeKb": round(st_stat.st_size / 1024.0, 1),
                            "mtime": datetime.datetime.fromtimestamp(st_stat.st_mtime).strftime("%Y-%m-%d %H:%M"),
                        })
                return self._send_json({
                    "ok": True,
                    "folderPath": _to_display_path(p),
                    "files": files[:120],
                    "folders": folders[:60],
                })

            if path == "/api/project/hydrate-prior-stages":
                pid = body.get("projectId", "my_study_01")
                start_stage = int(body.get("startStage") or 2)
                raw_text = (body.get("rawText") or "").strip()
                file_paths = body.get("filePaths") or []
                if isinstance(file_paths, str):
                    file_paths = [file_paths]
                uploaded_files = body.get("uploadedFiles") or []
                parts: List[str] = []
                loaded_files: List[str] = []
                for fp in file_paths:
                    s_fp = str(fp or "").strip()
                    if not s_fp:
                        continue
                    p = _resolve_local_path(s_fp)
                    if not p.exists() or not p.is_file():
                        raise RuntimeError(f"找不到前置材料檔案：{s_fp}")
                    extracted = _extract_manuscript_text_from_bytes(p.read_bytes(), p.suffix)
                    parts.append(f"=== FILE: {p.name} ===\n{extracted}")
                    loaded_files.append(_to_display_path(p))
                for uf in uploaded_files:
                    if not isinstance(uf, dict):
                        continue
                    uname = str(uf.get("name") or "uploaded.txt")
                    b64 = str(uf.get("contentBase64") or "")
                    if not b64:
                        continue
                    raw_bytes = base64.b64decode(b64)
                    ext = Path(uname).suffix or ".txt"
                    extracted = _extract_manuscript_text_from_bytes(raw_bytes, ext)
                    parts.append(f"=== UPLOADED FILE: {uname} ===\n{extracted}")
                    loaded_files.append(uname)
                if raw_text:
                    parts.append(f"=== PASTED MATERIAL ===\n{raw_text}")
                combined = "\n\n".join(parts).strip()
                if not combined:
                    raise RuntimeError("請至少選擇一個本機檔案或貼上前置階段文字材料")

                # Preserve 100% VERBATIM original text for Introduction & Methods
                clean_combined = re.sub(r"^=== (?:FILE|UPLOADED FILE|PASTED MATERIAL):.*?===\n?", "", combined, flags=re.M).strip()

                # Deterministic baseline hypothesis extraction
                det_hyps: List[Dict[str, Any]] = []
                seen_h = set()
                for m in re.finditer(r"(?im)^\s*(?:[-*•]\s*)?(?:\*\*)?(H\d+[a-z]?)\s*(?:\([^)]+\))?\s*[:：\-–—]\s*(.+?)(?:\*\*)?$", clean_combined):
                    hid = m.group(1).upper()
                    htxt = m.group(2).strip().strip("*").strip()
                    if hid not in seen_h and len(htxt) >= 8:
                        seen_h.add(hid)
                        det_hyps.append({"id": hid, "text": htxt, "elo": 1600, "locked": True, "noDatasetOk": True})

                # Verbatim section split: Introduction vs Methods/Design (never summarize or truncate)
                method_match = re.search(
                    r"(?im)^(?:#{1,3}\s*)?(?:(?:2|II|二)[\.、\s]+)?(?:Materials?\s+and\s+Methods?|Methods?|Methodology|Research\s+Design|Experimental\s+Design|Study\s+Design|研究方法|實驗設計|方法)\s*$",
                    clean_combined,
                )
                if not method_match:
                    method_match = re.search(
                        r"(?im)^(?:#{1,3}\s*|\d+\.?\s+)(?:Materials?\s+and\s+Methods?|Methods?|Methodology|Research\s+Design|Experimental\s+Design|研究方法|實驗設計|方法)\b",
                        clean_combined,
                    )
                result_match = None
                if method_match:
                    result_match = re.search(
                        r"(?im)^(?:#{1,3}\s*)?(?:(?:3|III|三)[\.、\s]+)?(?:Results?|Findings?|Empirical\s+Results?|實驗結果|研究結果|結果)\b",
                        clean_combined[method_match.end():],
                    )
                if method_match:
                    det_intro = clean_combined[:method_match.start()].strip()
                    end_m = (method_match.end() + result_match.start()) if result_match else len(clean_combined)
                    det_design = clean_combined[method_match.start():end_m].strip()
                else:
                    det_intro = clean_combined
                    det_design = clean_combined if start_stage >= 3 else ""

                def _is_predominantly_english(txt: str) -> bool:
                    if not txt:
                        return False
                    en_cnt = sum(1 for c in txt if ("a" <= c.lower() <= "z"))
                    zh_cnt = sum(1 for c in txt if "\u4e00" <= c <= "\u9fff")
                    return en_cnt > 120 and en_cnt > zh_cnt * 2

                def _bilingual_paragraph_translate(txt: str, mdl: Optional[Dict[str, Any]]) -> Tuple[str, bool]:
                    if not txt or not mdl or not _is_predominantly_english(txt):
                        return txt, False
                    paras = [p.strip() for p in re.split(r"\n\s*\n", txt) if p.strip()]
                    if not paras:
                        return txt, False
                    out_blocks: List[str] = []
                    batch_size = 6
                    did_translate = False
                    for b_start in range(0, len(paras), batch_size):
                        batch = paras[b_start:b_start + batch_size]
                        numbered = "\n\n".join(f"[P{i+1}]\n{p}" for i, p in enumerate(batch))
                        tr_sys = (
                            "你是專業心理學與計算社會科學學術翻譯專家。"
                            "請將使用者提供的每一個英文段落逐段精準翻譯成繁體中文。"
                            "嚴格規則：1. 絕對不可摘要、不可刪減、不可合併段落；2. 專有名詞與數據統計值須與原文完全一致；"
                            "3. 請只輸出一個合法 JSON 陣列（長度必須與輸入段落數完全相同），例如 [\"段落1翻譯\", \"段落2翻譯\"]。"
                        )
                        tr_list: List[str] = []
                        try:
                            raw_tr = invoke_model(mdl, f"共 {len(batch)} 段，請逐段翻譯：\n\n{numbered}", system=tr_sys, timeout=120)
                            m_arr = re.search(r"\[[\s\S]*\]", raw_tr or "")
                            if m_arr:
                                parsed_arr = json.loads(m_arr.group(0))
                                if isinstance(parsed_arr, list) and len(parsed_arr) == len(batch):
                                    tr_list = [str(x or "").strip() for x in parsed_arr]
                                    did_translate = True
                        except Exception:
                            tr_list = []
                        for i, orig_p in enumerate(batch):
                            if i < len(tr_list) and tr_list[i]:
                                out_blocks.append(tr_list[i])
                            else:
                                out_blocks.append(orig_p)
                    return "\n\n".join(out_blocks), did_translate

                models = body.get("models") or _load_models_list()
                try:
                    model = _find_model(body.get("modelId", ""), models)
                except Exception:
                    model = None

                # Keep 100% verbatim original text; if English, interleave paragraph-by-paragraph Chinese translation
                final_intro, intro_tr = _bilingual_paragraph_translate(det_intro, model) if start_stage >= 2 else ("", False)
                final_design, design_tr = _bilingual_paragraph_translate(det_design, model) if start_stage >= 3 else ("", False)

                # Extract hypotheses via LLM only if regex found none, while preserving original wording
                final_hyps = det_hyps
                if model and not final_hyps and det_intro:
                    try:
                        h_sys = (
                            "請從以下論文緒論原文中忠實擷取所有研究假設（H1, H2, ...），保留原文表述（若為英文可於後方括號附簡明繁中翻譯），"
                            "不可憑空杜撰。請只輸出 JSON 陣列：[{\"id\": \"H1\", \"text\": \"...\"}]。"
                        )
                        raw_h = invoke_model(model, det_intro[:18000], system=h_sys, timeout=90)
                        m_h = re.search(r"\[[\s\S]*\]", raw_h or "")
                        if m_h:
                            arr_h = json.loads(m_h.group(0))
                            if isinstance(arr_h, list):
                                clean_h = []
                                for idx_h, h in enumerate(arr_h, 1):
                                    if isinstance(h, dict) and str(h.get("text") or "").strip():
                                        clean_h.append({
                                            "id": str(h.get("id") or f"H{idx_h}").strip(),
                                            "text": str(h.get("text")).strip(),
                                            "elo": 1600,
                                            "locked": True,
                                            "noDatasetOk": True,
                                        })
                                if clean_h:
                                    final_hyps = clean_h
                    except Exception:
                        pass

                mode_note = "逐段完整英翻中（不摘要、不刪減）" if (intro_tr or design_tr) else "100% 中文原文完整保留"
                hydrated: Dict[str, Any] = {
                    "introDraft": final_intro,
                    "hypotheses": final_hyps,
                    "designText": final_design,
                    "dataSummary": "",
                    "analysisSummary": "",
                    "briefSummary": f"已從 {len(loaded_files) or 1} 份材料回填（{mode_note}；緒論 {len(final_intro)} 字、方法 {len(final_design)} 字、假設 {len(final_hyps)} 條）。",
                    "sourceFiles": loaded_files,
                    "extractedBy": f"{model.get('name')} (en2zh-para)" if (model and (intro_tr or design_tr)) else "verbatim",
                }

                _append_activity_log({
                    "projectId": pid, "stage": f"stage{start_stage}", "source": "api",
                    "action": "hydrate_prior_stages",
                    "detail": f"補齊階段 1–{start_stage - 1} 前置材料（來源：{len(loaded_files)} 檔，引擎：{hydrated['extractedBy']}，假設 {len(hydrated['hypotheses'])} 條）",
                    "durationMs": int((time.perf_counter() - t0) * 1000),
                })
                return self._send_json({"ok": True, "hydrated": hydrated})

            if path == "/api/stage5/link-local-manuscript":
                pid = body.get("projectId", "my_study_01")
                raw_path = (body.get("filePath") or "").strip()
                p = _resolve_local_path(raw_path)
                if not p.exists() or not p.is_file():
                    raise RuntimeError(f"找不到本機稿件檔案：{raw_path}（解析為 {p}）")
                raw = p.read_bytes()
                extracted = _extract_manuscript_text_from_bytes(raw, p.suffix)
                preview_html = ""
                if p.suffix.lower() == ".docx":
                    try:
                        preview_html = _extract_docx_rich_html(raw)
                    except Exception:
                        preview_html = ""
                disp = _to_display_path(p)
                mtime = datetime.datetime.fromtimestamp(p.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")
                _append_activity_log({
                    "projectId": pid, "stage": "stage5", "source": "api", "action": "stage5_link_local_manuscript",
                    "detail": f"直接連結本機稿件（零複製）：{disp}（共 {len(extracted)} 字）",
                    "durationMs": int((time.perf_counter() - t0) * 1000),
                })
                return self._send_json({
                    "ok": True,
                    "filename": p.name,
                    "filePath": disp,
                    "folderPath": _to_display_path(p.parent),
                    "ext": p.suffix.lower(),
                    "text": extracted,
                    "previewHtml": preview_html,
                    "chars": len(extracted),
                    "mtime": mtime,
                })

            if path == "/api/stage5/save-local-manuscript":
                pid = body.get("projectId", "my_study_01")
                raw_path = (body.get("filePath") or "").strip()
                text_content = body.get("text") or ""
                p = _resolve_local_path(raw_path)
                if p.suffix.lower() in (".md", ".txt"):
                    target = p
                else:
                    target = p.with_name(f"{p.stem}_psychai_edited.md")
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(text_content, encoding="utf-8")
                disp = _to_display_path(target)
                _append_activity_log({
                    "projectId": pid, "stage": "stage5", "source": "api", "action": "stage5_save_local_manuscript",
                    "detail": f"直接寫回本機檔案：{disp}（共 {len(text_content)} 字）",
                    "durationMs": int((time.perf_counter() - t0) * 1000),
                })
                return self._send_json({"ok": True, "savedPath": disp, "chars": len(text_content)})

            if path == "/api/stage6/export":
                pid = body.get("projectId", "demo_moral")
                local_folder = (body.get("localFolderPath") or "").strip()
                rel_dir = _get_project_output_dir(pid, local_folder) / "release"
                rel_dir.mkdir(parents=True, exist_ok=True)
                md_text = body.get("manuscriptMd") or "# PsychAI Manuscript Draft\n"
                md_path = rel_dir / f"{pid}_manuscript.md"
                md_path.write_text(md_text, encoding="utf-8")
                disp = _to_display_path(md_path)
                _append_activity_log({
                    "projectId": pid, "stage": "stage6", "source": "api", "action": "stage6_export",
                    "detail": f"匯出論文稿件：{disp}",
                    "durationMs": int((time.perf_counter() - t0) * 1000),
                })
                return self._send_json({"ok": True, "exportedPath": disp})

            if path == "/api/stage4/falsify":
                from scientific_rigor import run_negative_control_experiment, synthesize_knowledge_state
                pid = body.get("projectId") or pid_hint or "my_study_01"
                local_folder = (body.get("localFolderPath") or "").strip()
                out_dir = _get_project_output_dir(pid, local_folder)
                data_path_raw = (body.get("dataPath") or "").strip()
                target_col = (body.get("targetCol") or "").strip()
                feature_cols = body.get("featureCols") if isinstance(body.get("featureCols"), list) else None
                group_col = (body.get("groupCol") or "").strip()
                n_perm = int(body.get("nPermutations") or 80)
                hypotheses = body.get("hypotheses") or []
                analysis_notes = (body.get("analysisNotes") or "").strip()
                run_llm = bool(body.get("runLlmSynthesis", True))

                neg_ctrl = None
                neg_err = ""
                if data_path_raw:
                    try:
                        dp = _resolve_local_path(data_path_raw)
                        neg_ctrl = run_negative_control_experiment(
                            dp, target_col=target_col, feature_cols=feature_cols,
                            group_col=group_col, n_permutations=n_perm,
                        )
                    except Exception as ne:
                        neg_err = str(ne)

                mr_file = out_dir / "metrics" / "master_results.json"
                mr_data = None
                if mr_file.exists():
                    try:
                        mr_data = json.loads(mr_file.read_text(encoding="utf-8"))
                    except Exception:
                        pass

                knowledge_state = None
                if run_llm:
                    models = body.get("models") or _load_models_list()
                    model = _find_model(body.get("modelId", ""), models)
                    profile_prompt = _build_research_profile_prompt(body)
                    knowledge_state = synthesize_knowledge_state(
                        invoke_fn=invoke_model,
                        model=model,
                        hypotheses=hypotheses,
                        neg_ctrl=neg_ctrl,
                        master_results=mr_data,
                        analysis_notes=analysis_notes,
                        profile_prompt=profile_prompt,
                    )

                report_obj = {
                    "ok": True,
                    "negativeControl": neg_ctrl,
                    "negativeControlError": neg_err,
                    "knowledgeState": knowledge_state,
                }
                m_dir = out_dir / "metrics"
                m_dir.mkdir(parents=True, exist_ok=True)
                rep_file = m_dir / "falsification_report.json"
                rep_file.write_text(json.dumps(report_obj, ensure_ascii=False, indent=2), encoding="utf-8")
                report_obj["savedFile"] = _to_display_path(rep_file)
                _append_activity_log({
                    "projectId": pid, "stage": "stage4", "source": "api", "action": "stage4_falsify_openscientist",
                    "detail": f"OpenScientist 陰性對照與假設證偽檢驗（p_perm={(neg_ctrl or {}).get('pPerm', 'N/A')}，verdict={(knowledge_state or {}).get('stoppingVerdict', 'N/A')}）",
                    "durationMs": int((time.perf_counter() - t0) * 1000),
                })
                return self._send_json(report_obj)

            if path == "/api/paperpush/autofill":
                from paperpush_bridge import autofill_sub_metadata, write_sub_file
                pid = body.get("projectId") or pid_hint or "my_study_01"
                local_folder = (body.get("localFolderPath") or "").strip()
                out_dir = _get_project_output_dir(pid, local_folder)
                sub_meta = autofill_sub_metadata(
                    manuscript_text=body.get("manuscriptText") or "",
                    project_name=body.get("projectName") or "",
                    target_journal=body.get("targetJournal") or "",
                    existing_sub=body.get("existingSub") if isinstance(body.get("existingSub"), dict) else None,
                )
                sub_file = write_sub_file(out_dir, sub_meta)
                return self._send_json({"ok": True, "subData": sub_meta, "subFile": _to_display_path(sub_file)})

            if path == "/api/paperpush/save-sub":
                from paperpush_bridge import write_sub_file
                pid = body.get("projectId") or pid_hint or "my_study_01"
                local_folder = (body.get("localFolderPath") or "").strip()
                out_dir = _get_project_output_dir(pid, local_folder)
                sub_data = body.get("subData") if isinstance(body.get("subData"), dict) else {}
                sub_file = write_sub_file(out_dir, sub_data)
                return self._send_json({"ok": True, "subFile": _to_display_path(sub_file)})

            if path == "/api/paperpush/validate":
                from paperpush_bridge import run_presubmission_audit
                pid = body.get("projectId") or pid_hint or "my_study_01"
                local_folder = (body.get("localFolderPath") or "").strip()
                out_dir = _get_project_output_dir(pid, local_folder)
                local_ms = None
                if (body.get("localManuscriptPath") or "").strip():
                    try:
                        local_ms = _resolve_local_path(body.get("localManuscriptPath"))
                    except Exception:
                        local_ms = None
                res = run_presubmission_audit(
                    project_dir=out_dir,
                    manuscript_text=body.get("manuscriptText") or "",
                    venue_id=body.get("venueId") or "chb",
                    double_blind=bool(body.get("doubleBlind", True)),
                    sub_data=body.get("subData") if isinstance(body.get("subData"), dict) else None,
                    figure_dir=out_dir / "figures",
                    local_manuscript_path=local_ms,
                )
                _append_activity_log({
                    "projectId": pid, "stage": "stage5", "source": "api", "action": "paperpush_validate",
                    "detail": f"PaperPush 投稿前體檢（venue={res.get('venueId')}，pass={res['summary']['pass']} / warn={res['summary']['warn']} / fail={res['summary']['fail']}）",
                    "durationMs": int((time.perf_counter() - t0) * 1000),
                })
                return self._send_json(res)

            if path == "/api/paperpush/find-reviewers":
                if _is_air_gapped():
                    return self._send_json({"error": "🔒 氣隙離線隱私模式已開啟：已阻斷外連 OpenAlex 查詢推薦審稿人。"}, 400)
                from paperpush_bridge import find_reviewers_via_paperpush
                res = find_reviewers_via_paperpush(
                    title=body.get("title") or "",
                    abstract=body.get("abstract") or "",
                    exclude_authors=body.get("authors") or "",
                )
                if not res.get("ok"):
                    return self._send_json({"error": res.get("error") or "查詢審稿人失敗"}, 400)
                return self._send_json(res)

            if path == "/api/stage4/toolbox-chat":
                models = body.get("models") or _load_models_list()
                model = _find_model(body.get("modelId", ""), models)
                user_msg = (body.get("message") or "").strip()
                if not user_msg:
                    return self._send_json({"ok": False, "error": "請輸入你想透過工具箱執行的分析需求。"}, 400)
                history = body.get("history") or []
                mounted_tables = body.get("mountedTables") or []
                completed_methods = body.get("completedMethods") or []
                res_tc = ControlledToolboxChatOrchestrator.run_chat(
                    message=user_msg,
                    history=history,
                    mounted_tables=mounted_tables,
                    completed_methods=completed_methods,
                    invoke_fn=invoke_model,
                    model=model,
                )
                _append_activity_log({
                    "projectId": pid_hint, "stage": "stage4", "source": "api", "action": "stage4_toolbox_chat",
                    "detail": f"受控工具箱對話（{model.get('name')}，規劃 {len(res_tc.get('actions') or [])} 項工具，outOfScope={res_tc.get('outOfScope')}）",
                    "durationMs": int((time.perf_counter() - t0) * 1000),
                })
                return self._send_json({"ok": True, **res_tc})

            if path == "/api/writing-style/upload":
                fname = (body.get("filename") or "").strip()
                b64 = (body.get("contentBase64") or "").strip()
                raw_path = (body.get("filePath") or "").strip()
                if b64 and fname:
                    raw_bytes = base64.b64decode(b64)
                elif raw_path:
                    p = _resolve_local_path(raw_path)
                    if not p.exists() or not p.is_file():
                        return self._send_json({"ok": False, "error": f"找不到檔案：{raw_path}"}, 404)
                    fname = p.name
                    raw_bytes = p.read_bytes()
                else:
                    return self._send_json({"ok": False, "error": "請選擇要上傳的個人歷史文章檔案（PDF / DOCX / MD / TXT）。"}, 400)
                res_ws = WRITING_STYLE_MGR.add_sample(fname, raw_bytes, _extract_manuscript_text_from_bytes)
                _append_activity_log({
                    "projectId": pid_hint, "stage": "settings", "source": "api", "action": "writing_style_upload",
                    "detail": f"上傳個人寫作範文：{fname}（{res_ws['sample']['chars']} 字元）",
                    "durationMs": int((time.perf_counter() - t0) * 1000),
                })
                return self._send_json({"ok": True, **res_ws})

            if path == "/api/writing-style/delete-sample":
                sid = (body.get("sampleId") or "").strip()
                prof = WRITING_STYLE_MGR.delete_sample(sid)
                return self._send_json({"ok": True, "profile": prof})

            if path == "/api/writing-style/chat":
                models = body.get("models") or _load_models_list()
                model = _find_model(body.get("modelId", ""), models)
                msg = (body.get("message") or "").strip()
                if not msg:
                    return self._send_json({"ok": False, "error": "請輸入想與寫作風格架構師討論的內容。"}, 400)
                res_ws = WRITING_STYLE_MGR.interview_chat(msg, invoke_model, model)
                return self._send_json({"ok": True, **res_ws})

            if path == "/api/writing-style/synthesize":
                models = body.get("models") or _load_models_list()
                model = _find_model(body.get("modelId", ""), models)
                res_ws = WRITING_STYLE_MGR.synthesize_skill(invoke_model, model)
                _append_activity_log({
                    "projectId": pid_hint, "stage": "settings", "source": "api", "action": "writing_style_synthesize",
                    "detail": f"提煉並生成個人化寫作風格 Skill（{len(res_ws['skillMarkdown'])} 字元，模型：{res_ws['model']}）",
                    "durationMs": int((time.perf_counter() - t0) * 1000),
                })
                return self._send_json({"ok": True, **res_ws})

            if path == "/api/writing-style/save-skill":
                skill_md = body.get("skillMarkdown") or ""
                enabled_arg = body.get("enabled") if "enabled" in body else None
                prof = WRITING_STYLE_MGR.save_skill(skill_md, enabled=enabled_arg)
                return self._send_json({"ok": True, "profile": prof})

            if path == "/api/writing-style/reset-chat":
                prof = WRITING_STYLE_MGR.reset_chat()
                return self._send_json({"ok": True, "profile": prof})

            # ── Systematic Review (PRISMA 2020) Real Search, Citation Import & Dual-AI Screening ──
            if path == "/api/sr/search":
                from sr_engine import SRDatabaseSearcher, SRDeduplicator, SRQueryTranslator

                pid = body.get("projectId") or "my_sr_01"
                pico = body.get("pico") or {}
                custom_query = str(body.get("customQuery") or "").strip()
                databases = body.get("databases") or ["pubmed", "openalex"]
                max_per_db = max(1, min(int(body.get("maxPerDb") or 50), 5000))
                existing = body.get("existingRecords") or []
                paper_lib = body.get("paperLib") or ""

                queries = SRQueryTranslator.translate_all(pico, custom_query)
                searcher = SRDatabaseSearcher()
                fetched: List[Dict[str, Any]] = []
                errors: Dict[str, str] = {}

                for db_key in databases:
                    try:
                        if db_key == "pubmed":
                            recs = searcher.search_pubmed(queries["pubmed"], max_results=max_per_db)
                            fetched.extend(r.to_dict() for r in recs)
                        elif db_key == "openalex":
                            recs = searcher.search_openalex(queries["openalex"], max_results=max_per_db)
                            fetched.extend(r.to_dict() for r in recs)
                        elif db_key == "crossref":
                            recs = searcher.search_crossref(queries.get("crossref", queries["openalex"]), max_results=max_per_db)
                            fetched.extend(r.to_dict() for r in recs)
                        elif db_key == "central_lib":
                            recs = searcher.search_central_library(paper_lib, queries.get("crossref", queries["openalex"]), max_results=max_per_db)
                            fetched.extend(r.to_dict() for r in recs)
                    except Exception as db_err:
                        errors[db_key] = str(db_err)

                merged = SRDeduplicator.merge_and_deduplicate(list(existing) + fetched)
                pdir = _project_dir(pid)
                (pdir / "sr_records.json").write_text(
                    json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8"
                )
                _append_activity_log({
                    "projectId": pid, "stage": "sr_stage2", "source": "api", "action": "sr_search",
                    "detail": f"公開庫檢索 {len(fetched)} 筆，去重後共 {merged['uniqueCount']} 筆",
                    "durationMs": int((time.perf_counter() - t0) * 1000),
                })
                return self._send_json({"ok": True, "queries": queries, "fetchedNow": len(fetched), "errors": errors, **merged})

            if path == "/api/sr/import":
                from sr_engine import SRCitationImporter, SRDeduplicator, decode_base64_payload

                pid = body.get("projectId") or "my_sr_01"
                existing = body.get("existingRecords") or []
                files = body.get("files") or []  # [{name, contentBase64, sourceLabel?}]
                local_paths = body.get("localPaths") or []

                imported: List[Dict[str, Any]] = []
                file_summary: List[Dict[str, Any]] = []

                for fobj in files:
                    fname = str(fobj.get("name") or "upload.ris")
                    src_lbl = str(fobj.get("sourceLabel") or f"上傳:{Path(fname).name}")
                    raw_bytes = decode_base64_payload(fobj.get("contentBase64") or "")
                    recs = SRCitationImporter.parse_bytes(fname, raw_bytes, source_label=src_lbl)
                    imported.extend(r.to_dict() for r in recs)
                    file_summary.append({"name": fname, "source": src_lbl, "count": len(recs)})

                for lp in local_paths:
                    p = Path(str(lp).strip().strip('"').strip("'")).expanduser()
                    if not p.is_file():
                        continue
                    src_lbl = f"本機:{p.name}"
                    recs = SRCitationImporter.parse_bytes(p.name, p.read_bytes(), source_label=src_lbl)
                    imported.extend(r.to_dict() for r in recs)
                    file_summary.append({"name": p.name, "source": src_lbl, "count": len(recs)})

                merged = SRDeduplicator.merge_and_deduplicate(list(existing) + imported)
                pdir = _project_dir(pid)
                (pdir / "sr_records.json").write_text(
                    json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8"
                )
                _append_activity_log({
                    "projectId": pid, "stage": "sr_stage2", "source": "api", "action": "sr_import",
                    "detail": f"匯入 {len(file_summary)} 檔共 {len(imported)} 筆，合併去重後 {merged['uniqueCount']} 筆",
                    "durationMs": int((time.perf_counter() - t0) * 1000),
                })
                return self._send_json({"ok": True, "importedNow": len(imported), "fileSummary": file_summary, **merged})

            if path == "/api/sr/screen-ai":
                from sr_engine import SRDualAIScreener

                pid = body.get("projectId") or "my_sr_01"
                pico = body.get("pico") or {}
                records = body.get("records") or []
                models = body.get("models") or _load_models_list()
                m_a = _find_model(body.get("modelAId") or "", models)
                m_b = _find_model(body.get("modelBId") or "", models) or m_a
                if not m_a:
                    raise RuntimeError("請先於「⚙ 設定 → 模型連線池」啟用至少一個模型再執行 AI 雙評初篩。")
                limit = max(1, min(int(body.get("limit") or 15), 60))
                res = SRDualAIScreener.screen_batch(records, pico, m_a, m_b, invoke_model, limit=limit)
                pdir = _project_dir(pid)
                (pdir / "sr_records.json").write_text(
                    json.dumps({"records": res["records"]}, ensure_ascii=False, indent=2), encoding="utf-8"
                )
                _append_activity_log({
                    "projectId": pid, "stage": "sr_stage3", "source": "api", "action": "sr_screen_ai",
                    "detail": f"AI 雙評初篩 {res['screenedNow']} 篇（一致率 {res['agreementPct']}%，κ={res['kappa']}，衝突 {res['conflicts']} 篇）",
                    "durationMs": int((time.perf_counter() - t0) * 1000),
                })
                return self._send_json({"ok": True, **res})

            if path == "/api/sr/asreview-rank":
                from sr_engine import ASReviewActiveScreener

                pid = body.get("projectId") or "my_sr_01"
                records = body.get("records") or []
                model_key = str(body.get("model") or "nb").strip().lower()
                use_ai_priors = bool(body.get("useAiPriors", False))
                screening_history = body.get("screeningHistory") or []
                stopping_target = body.get("stoppingTarget")
                res = ASReviewActiveScreener.rank_records(
                    records=records,
                    model=model_key,
                    use_ai_priors=use_ai_priors,
                    screening_history=screening_history,
                    stopping_target=int(stopping_target) if stopping_target else None,
                )
                _append_activity_log({
                    "projectId": pid, "stage": "sr_stage3", "source": "api", "action": "sr_asreview_rank",
                    "detail": (
                        f"ASReview ({res['model']}) ranked {res['rankedCount']} pending records "
                        f"(consecExcl={res['consecutiveExcludes']}/{res['stoppingTarget']})"
                    ),
                    "durationMs": int((time.perf_counter() - t0) * 1000),
                })
                return self._send_json({"ok": True, **res})

            if path == "/api/sr/translate-record":
                from translation_cache import GlobalTranslationCache, FreeMachineTranslator

                pid = body.get("projectId") or "my_sr_01"
                doi_src = str(body.get("doi") or "").strip()
                title_src = str(body.get("title") or "").strip()
                abs_src = str(body.get("abstract") or "").strip()
                target_lang = str(body.get("targetLang") or "zh-CN").strip()
                force_retrans = bool(body.get("force", False))
                req_model_id = str(body.get("modelId") or "").strip()
                g_cache = GlobalTranslationCache(CONFIG_DIR / "translation_cache")
                if not force_retrans:
                    hit = g_cache.get_abstract(doi=doi_src, title=title_src, target_lang=target_lang)
                    if hit:
                        return self._send_json({
                            "ok": True,
                            "zhTitle": hit.get("zhTitle", ""),
                            "zhAbstract": hit.get("zhAbstract", ""),
                            "targetLang": target_lang,
                            "modelUsed": f"{hit.get('modelUsed', '')} (全域快取)".strip(),
                            "cached": True,
                        })
                if FreeMachineTranslator.is_free_engine(req_model_id):
                    zh_title, model_used_lbl = FreeMachineTranslator.translate(title_src, engine_id=req_model_id, target_lang=target_lang) if title_src else ("", FreeMachineTranslator.FREE_ENGINE_IDS.get(req_model_id, "🆓 免費翻譯"))
                    zh_abs, model_used_lbl = FreeMachineTranslator.translate(abs_src, engine_id=req_model_id, target_lang=target_lang) if abs_src else ("", model_used_lbl)
                    g_cache.put_abstract(
                        doi=doi_src, title=title_src, target_lang=target_lang,
                        zh_title=zh_title, zh_abstract=zh_abs, model_used=model_used_lbl,
                    )
                    _append_activity_log({
                        "projectId": pid, "stage": "sr_stage3", "source": "api", "action": "sr_translate_record",
                        "detail": f"Translated SR abstract ({target_lang}) via {model_used_lbl}",
                        "durationMs": int((time.perf_counter() - t0) * 1000),
                    })
                    return self._send_json({
                        "ok": True,
                        "zhTitle": zh_title,
                        "zhAbstract": zh_abs,
                        "targetLang": target_lang,
                        "modelUsed": model_used_lbl,
                        "cached": False,
                    })
                lang_label = "繁體中文" if target_lang == "zh-TW" else "简体中文"
                models = body.get("models") or _load_models_list()
                model_cfg = _find_model(body.get("modelId") or "", models)
                if not model_cfg:
                    enabled = [m for m in models if m.get("enabled")]
                    model_cfg = enabled[0] if enabled else None
                if not model_cfg:
                    raise RuntimeError("請先於「⚙ 設定 → 模型連線池」啟用至少一個模型以提供翻譯對照。")
                prompt = (
                    f"You are an expert academic psychology translator. Translate the following paper title and abstract "
                    f"into accurate, fluent academic {lang_label}. Preserve technical statistical terms and acronyms in parentheses where helpful.\n"
                    f"Return STRICT JSON only with keys \"zhTitle\" and \"zhAbstract\".\n\n"
                    f"Title: {title_src}\n\nAbstract: {abs_src or '(No abstract provided)'}"
                )
                raw_out = invoke_model(model_cfg, prompt, timeout=45)
                zh_title, zh_abs = "", ""
                try:
                    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", str(raw_out).strip(), flags=re.I)
                    m_obj = re.search(r"\{[\s\S]*\}", cleaned)
                    parsed = json.loads(m_obj.group(0) if m_obj else cleaned)
                    zh_title = str(parsed.get("zhTitle") or "").strip()
                    zh_abs = str(parsed.get("zhAbstract") or "").strip()
                except Exception:
                    lines = [ln.strip() for ln in str(raw_out).splitlines() if ln.strip()]
                    zh_title = lines[0] if lines else ""
                    zh_abs = "\n".join(lines[1:]) if len(lines) > 1 else str(raw_out).strip()
                model_used_lbl = model_cfg.get("name") or model_cfg.get("id") or ""
                g_cache.put_abstract(
                    doi=doi_src,
                    title=title_src,
                    target_lang=target_lang,
                    zh_title=zh_title,
                    zh_abstract=zh_abs,
                    model_used=model_used_lbl,
                )
                _append_activity_log({
                    "projectId": pid, "stage": "sr_stage3", "source": "api", "action": "sr_translate_record",
                    "detail": f"Translated SR abstract ({lang_label}) via {model_used_lbl}",
                    "durationMs": int((time.perf_counter() - t0) * 1000),
                })
                return self._send_json({
                    "ok": True,
                    "zhTitle": zh_title,
                    "zhAbstract": zh_abs,
                    "targetLang": target_lang,
                    "modelUsed": model_used_lbl,
                    "cached": False,
                })

            if path == "/api/sr/ai-advise":
                from sr_engine import SRDualAIScreener

                pid = body.get("projectId") or "my_sr_01"
                rec = body.get("record") or {}
                pico = body.get("pico") or {}
                target_lang = str(body.get("targetLang") or "zh-CN").strip()
                lang_label = "繁體中文" if target_lang == "zh-TW" else "简体中文"
                models = body.get("models") or _load_models_list()
                model_cfg = _find_model(body.get("modelId") or "", models)
                if not model_cfg:
                    enabled = [m for m in models if m.get("enabled")]
                    model_cfg = enabled[0] if enabled else None
                if not model_cfg:
                    raise RuntimeError("請先於「⚙ 設定 → 模型連線池」啟用至少一個模型以開啟 AI 輔助建議。")
                pico_lines = (
                    f"Framework: {pico.get('framework') or 'PICO'}\n"
                    f"P: {pico.get('P') or '(not specified)'}\n"
                    f"I: {pico.get('I') or '(not specified)'}\n"
                    f"C: {pico.get('C') or '(not specified)'}\n"
                    f"O: {pico.get('O') or '(not specified)'}"
                )
                prompt = (
                    f"You are an expert systematic review methodologist assisting a human screener.\n"
                    f"Evaluate the paper below against the review criteria and give a concise screening suggestion in {lang_label}.\n"
                    f"Return STRICT JSON only with keys: "
                    f"\"decision\" (\"include\" | \"exclude\" | \"maybe\"), "
                    f"\"confidence\" (integer 0-100), "
                    f"\"reason\" (1-2 concise sentences in {lang_label} explaining why), "
                    f"\"picoNote\" (brief PICO match/mismatch note in {lang_label}).\n\n"
                    f"{pico_lines}\n\n"
                    f"Title: {rec.get('title') or ''}\n"
                    f"Abstract: {rec.get('abstract') or rec.get('abs') or '(No abstract)'}"
                )
                raw_out = invoke_model(model_cfg, prompt, timeout=45)
                dec, conf, reason, pico_note = "maybe", 70, "", ""
                try:
                    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", str(raw_out).strip(), flags=re.I)
                    m_obj = re.search(r"\{[\s\S]*\}", cleaned)
                    parsed = json.loads(m_obj.group(0) if m_obj else cleaned)
                    d_raw = str(parsed.get("decision") or "maybe").strip().lower()
                    dec = d_raw if d_raw in ("include", "exclude", "maybe") else "maybe"
                    conf = max(0, min(100, int(parsed.get("confidence") or 70)))
                    reason = str(parsed.get("reason") or "").strip()
                    pico_note = str(parsed.get("picoNote") or "").strip()
                except Exception:
                    dec, reason = SRDualAIScreener._parse_decision(str(raw_out))
                _append_activity_log({
                    "projectId": pid, "stage": "sr_stage3", "source": "api", "action": "sr_ai_advise",
                    "detail": f"AI screening advice ({dec}, {conf}%) via {model_cfg.get('name') or model_cfg.get('id')}",
                    "durationMs": int((time.perf_counter() - t0) * 1000),
                })
                return self._send_json({
                    "ok": True,
                    "advice": {
                        "decision": dec,
                        "confidence": conf,
                        "reason": reason,
                        "picoNote": pico_note,
                        "modelUsed": model_cfg.get("name") or model_cfg.get("id") or "",
                    },
                })

            if path == "/api/sr/ai-direct-screen":
                from sr_engine import SRDualAIScreener

                pid = body.get("projectId") or "my_sr_01"
                pico = body.get("pico") or {}
                records = body.get("records") or []
                models = body.get("models") or _load_models_list()
                model_cfg = _find_model(body.get("modelId") or "", models)
                if not model_cfg:
                    enabled = [m for m in models if m.get("enabled")]
                    model_cfg = enabled[0] if enabled else None
                if not model_cfg:
                    raise RuntimeError("請先於「⚙ 設定 → 模型連線池」啟用至少一個模型以執行 AI 直接篩選。")
                limit = max(1, min(int(body.get("limit") or 20), 80))
                screened_now = 0
                for rec in records:
                    if screened_now >= limit:
                        break
                    if rec.get("aiDirect") in ("include", "exclude", "maybe"):
                        continue
                    out_txt = invoke_model(model_cfg, SRDualAIScreener._build_prompt(rec, pico, "AI-Direct"), timeout=60)
                    dec, rsn = SRDualAIScreener._parse_decision(out_txt)
                    rec["aiDirect"] = dec
                    rec["aiDirectReason"] = rsn
                    rec["aiDirectModel"] = model_cfg.get("name") or model_cfg.get("id") or ""
                    screened_now += 1

                # Compute Human vs. AI comparison without touching human decisions
                pairs: List[Tuple[str, str]] = []
                conf = {"hi_ai": 0, "he_ae": 0, "hi_ae": 0, "he_ai": 0}
                for rec in records:
                    hd = str(rec.get("decision") or "").strip().lower()
                    ad = str(rec.get("aiDirect") or "").strip().lower()
                    if hd in ("include", "exclude") and ad in ("include", "exclude"):
                        pairs.append((hd, ad))
                        if hd == "include" and ad == "include":
                            conf["hi_ai"] += 1
                        elif hd == "exclude" and ad == "exclude":
                            conf["he_ae"] += 1
                        elif hd == "include" and ad == "exclude":
                            conf["hi_ae"] += 1
                        else:
                            conf["he_ai"] += 1
                agree = conf["hi_ai"] + conf["he_ae"]
                agree_pct = round(100.0 * agree / len(pairs), 1) if pairs else None
                kappa_ha = SRDualAIScreener.compute_kappa(pairs) if pairs else None

                pdir = _project_dir(pid)
                (pdir / "sr_records.json").write_text(
                    json.dumps({"records": records}, ensure_ascii=False, indent=2), encoding="utf-8"
                )
                _append_activity_log({
                    "projectId": pid, "stage": "sr_stage3", "source": "api", "action": "sr_ai_direct_screen",
                    "detail": f"AI direct screened {screened_now} records (Human-vs-AI pairs={len(pairs)}, agree={agree_pct}%, kappa={kappa_ha})",
                    "durationMs": int((time.perf_counter() - t0) * 1000),
                })
                return self._send_json({
                    "ok": True,
                    "screenedNow": screened_now,
                    "comparison": {
                        "pairedCount": len(pairs),
                        "agreementPct": agree_pct,
                        "kappa": kappa_ha,
                        "disagreements": conf["hi_ae"] + conf["he_ai"],
                        "confusion": conf,
                    },
                    "records": records,
                })

            if path == "/api/sr/export-csv":
                pid = body.get("projectId") or "my_sr_01"
                records = body.get("records") or []
                buf = io.StringIO()
                writer = csv.writer(buf)
                writer.writerow(["ID", "Title", "Authors", "Year", "Journal", "DOI", "Source", "Decision", "DecisionReason", "ReviewerNotes", "FullTextDecision", "FullTextReason", "FullTextNotes", "PdfPath", "AI_Direct", "AI_Direct_Reason", "AI_Reviewer_A", "AI_A_Reason", "AI_Reviewer_B", "AI_B_Reason", "Abstract"])
                for r in records:
                    writer.writerow([
                        r.get("id", ""), r.get("title", ""), r.get("authors", ""), r.get("year", ""),
                        r.get("journal", ""), r.get("doi", ""), r.get("source", ""),
                        r.get("decision", ""), r.get("reason", ""), r.get("notes", ""),
                        r.get("ftDecision", ""), r.get("ftReason", ""), r.get("ftNotes", ""), r.get("pdfPath", ""),
                        r.get("aiDirect", ""), r.get("aiDirectReason", ""),
                        r.get("aiA", ""), r.get("aiA_reason", ""),
                        r.get("aiB", ""), r.get("aiB_reason", ""),
                        r.get("abstract") or r.get("abs") or "",
                    ])
                csv_text = buf.getvalue()
                pdir = _project_dir(pid)
                out_path = pdir / "sr_screening_results.csv"
                out_path.write_text("\ufeff" + csv_text, encoding="utf-8")
                return self._send_json({"ok": True, "csv": csv_text, "savedPath": str(out_path), "count": len(records)})

            if path == "/api/feedback/submit":
                import urllib.parse as _up
                import urllib.request as _ur

                if _is_air_gapped():
                    raise RuntimeError("目前處於氣隙離線隱私模式，已阻斷外部連線；您可點擊「匯出診斷檔 (.md)」離線保存。")

                def _scrub_fb(s: str, max_len: int = 8000) -> str:
                    out = str(s or "")
                    out = re.sub(r"(?:sk-|AIza|hf_|ghp_|gho_)[A-Za-z0-9_\-]{10,}", "<REDACTED_KEY>", out)
                    out = re.sub(r"[A-Za-z]:\\Users\\[^\\\s\"']+", r"<USER_DIR>", out, flags=re.I)
                    out = re.sub(r"/home/[^/\s\"']+", "/home/<USER>", out)
                    out = re.sub(r"/mnt/[a-z]/[^\s\"']{1,120}", "<LOCAL_PATH>", out)
                    out = re.sub(r"[A-Za-z]:\\[^\s\"']{1,120}", "<LOCAL_PATH>", out)
                    out = re.sub(r"\b\d{1,3}(?:\.\d{1,3}){3}\b", "<IP>", out)
                    out = re.sub(r"[\w.\-+]+@[\w.\-]+\.\w+", "<EMAIL>", out)
                    return out[:max_len]

                fb_cfg: Dict[str, Any] = {
                    "googleFormResponseUrl": "https://docs.google.com/forms/d/e/1FAIpQLSef2hjKFTN1QIbpyuixTGlhI89SOI73UFa7k03OJYKZshzkWQ/formResponse",
                    "googleFields": {
                        "app": "entry.40206950",
                        "language": "entry.1394273054",
                        "type": "entry.547178651",
                        "title": "entry.1037149654",
                        "description": "entry.2102484317",
                        "environment": "entry.6150067",
                        "diagnostics": "entry.841314823",
                    },
                    "jinshanWebhookUrl": "",
                }
                for cand in (SHARED_RESOURCES_DIR / "feedback.json", ROOT_DIR / "config" / "feedback.json", CONFIG_DIR / "feedback.json"):
                    if cand.exists():
                        try:
                            loaded = json.loads(cand.read_text(encoding="utf-8"))
                            if isinstance(loaded, dict):
                                fb_cfg.update(loaded)
                        except Exception:
                            pass

                app_name = _scrub_fb(body.get("appName") or _load_active_app_profile().get("appName") or "PsychAI Scientist", 120)
                lang = str(body.get("language") or _get_req_ui_lang() or "zh-TW").strip()
                fb_type = _scrub_fb(body.get("type") or "Bug", 60)
                title_txt = _scrub_fb(body.get("title") or "(No title)", 300).strip() or "(No title)"
                desc_txt = _scrub_fb(body.get("description") or "", 4000)
                env_txt = _scrub_fb(body.get("environment") or "", 500)
                diag_txt = _scrub_fb(body.get("diagnostics") or "", 8000)

                jinshan_url = str(fb_cfg.get("jinshanWebhookUrl") or "").strip()
                google_url = str(fb_cfg.get("googleFormResponseUrl") or "").strip()

                # Language routing: zh-CN -> Jinshan (if configured); en / zh-TW (or fallback) -> Google Forms (Write-Only)
                use_jinshan = (lang == "zh-CN") and bool(jinshan_url)
                if use_jinshan:
                    payload = json.dumps({
                        "app": app_name,
                        "language": lang,
                        "type": fb_type,
                        "title": title_txt,
                        "description": desc_txt,
                        "environment": env_txt,
                        "diagnostics": diag_txt,
                    }, ensure_ascii=False).encode("utf-8")
                    req = _ur.Request(jinshan_url, data=payload, headers={"Content-Type": "application/json; charset=utf-8"}, method="POST")
                    with _ur.urlopen(req, timeout=15) as resp:
                        code = getattr(resp, "status", 200)
                    channel_used = "jinshan"
                else:
                    if not google_url:
                        raise RuntimeError("尚未設定回報表單端點。")
                    gfields = fb_cfg.get("googleFields") or {}
                    form_data = {
                        gfields.get("app", "entry.40206950"): app_name,
                        gfields.get("language", "entry.1394273054"): lang,
                        gfields.get("type", "entry.547178651"): fb_type,
                        gfields.get("title", "entry.1037149654"): title_txt,
                        gfields.get("description", "entry.2102484317"): desc_txt,
                        gfields.get("environment", "entry.6150067"): env_txt,
                        gfields.get("diagnostics", "entry.841314823"): diag_txt,
                    }
                    encoded = _up.urlencode(form_data).encode("utf-8")
                    req = _ur.Request(
                        google_url,
                        data=encoded,
                        headers={
                            "Content-Type": "application/x-www-form-urlencoded; charset=utf-8",
                            "User-Agent": "PsychAI-Feedback-Client/1.0",
                        },
                        method="POST",
                    )
                    with _ur.urlopen(req, timeout=15) as resp:
                        code = getattr(resp, "status", 200)
                    channel_used = "google"

                _append_activity_log({
                    "projectId": pid_hint, "stage": "feedback", "source": "api", "action": f"feedback_submit:{channel_used}",
                    "detail": f"Submitted sanitized feedback ({fb_type}) to {channel_used} (HTTP {code})",
                    "durationMs": int((time.perf_counter() - t0) * 1000),
                })
                return self._send_json({"ok": True, "channel": channel_used, "status": code})

            self._send_json({"error": f"Unknown POST route: {path}"}, 404)
        except Exception as e:
            traceback.print_exc()
            _append_activity_log({
                "projectId": pid_hint, "stage": path, "source": "error", "action": f"api_error:{path}",
                "detail": str(e), "ok": False, "durationMs": int((time.perf_counter() - t0) * 1000),
            })
            self._send_json({"ok": False, "error": str(e)}, 400)
        finally:
            _REQ_CTX.skip_lang_override = False


def _collect_watched_py_files() -> Dict[Path, float]:
    """Snapshot modification times for backend/*.py and installed psychai/*.py."""
    mtimes: Dict[Path, float] = {}
    watch_dirs = [BACKEND_DIR]
    try:
        import psychai as _psychai_pkg
        if getattr(_psychai_pkg, "__file__", None):
            watch_dirs.append(Path(_psychai_pkg.__file__).resolve().parent)
    except Exception:
        pass
    for wd in watch_dirs:
        if not wd.exists():
            continue
        for fp in wd.rglob("*.py"):
            if "__pycache__" in fp.parts:
                continue
            try:
                mtimes[fp] = fp.stat().st_mtime
            except OSError:
                pass
    return mtimes


def _start_auto_reload_watcher(
    server: ThreadingHTTPServer,
    reload_event: threading.Event,
    poll_sec: float = 2.0,
) -> None:
    """Background daemon that signals the main thread to cleanly reload when any watched .py file changes."""
    if os.environ.get("PSYCHAI_AUTO_RELOAD", "1") == "0":
        return

    baseline = _collect_watched_py_files()

    def _watch_loop() -> None:
        import py_compile
        nonlocal baseline
        while not reload_event.is_set():
            time.sleep(poll_sec)
            current = _collect_watched_py_files()
            changed = [p for p, mt in current.items() if baseline.get(p) != mt]
            if not changed:
                continue
            # Validate syntax before restarting so a partial edit never crashes the server
            syntax_ok = True
            for p in changed:
                try:
                    py_compile.compile(str(p), doraise=True)
                except Exception as exc:
                    print(f"[PsychAI Auto-Reload] Skipping reload due to syntax error in {p.name}: {exc}", flush=True)
                    syntax_ok = False
                    break
            baseline = current
            if not syntax_ok:
                continue
            names = ", ".join(p.name for p in changed[:4])
            print(f"\n[PsychAI Auto-Reload] Detected change in {names} — reloading server...", flush=True)
            # Signal main thread first; never exec/spawn from a daemon thread (which dies when serve_forever exits)
            reload_event.set()
            try:
                server.shutdown()
            except Exception:
                pass
            return

    t = threading.Thread(target=_watch_loop, name="psychai-auto-reload", daemon=True)
    t.start()


class ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True


def main(app_name: Optional[str] = None) -> None:
    ensure_config_dir()
    PROJECTS_DIR.mkdir(parents=True, exist_ok=True)
    host = os.environ.get("PSYCHAI_HOST", HOST)
    port = int(os.environ.get("PSYCHAI_PORT", str(PORT)))
    prof = _load_active_app_profile()
    banner = app_name or prof.get("appName") or "PsychAI Workbench"
    reload_event = threading.Event()
    server = ReusableThreadingHTTPServer((host, port), PsychAIHandler)
    _start_auto_reload_watcher(server, reload_event)
    print("============================================================")
    print(f"  {banner} Local Server Running (Core: psychai.workbench)")
    print(f"  URL: http://{host}:{port}")
    if APP_UI_DIR is not None:
        print(f"  App UI : {APP_UI_DIR}")
    print(f"  Core UI: {SHARED_UI_DIR}")
    print(f"  Python : {sys.version.split()[0]} (Auto-Reload: ON)")
    print("============================================================", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print(f"\n[{banner}] Server stopped.")
    finally:
        try:
            server.server_close()
        except Exception:
            pass

    if reload_event.is_set():
        # Wait briefly so the OS fully releases the listening socket before spawning replacement
        time.sleep(0.35)
        cmd = [sys.executable] + sys.argv
        if os.name == "nt":
            # Windows os.execv breaks on spaces in paths; Popen preserves exact argv quoting
            subprocess.Popen(cmd, close_fds=True)
            sys.exit(0)
        else:
            os.execv(sys.executable, cmd)


if __name__ == "__main__":
    main()
