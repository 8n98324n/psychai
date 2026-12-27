"""PsychAI Scientist Local Research Agent Engine (ReAct Tool-Use Loop).

Provides a scoped, auditable local-tool execution engine so any configured LLM
(cloud API, CLI agent, local GPU, or remote SSH GPU server) can act as
an autonomous Windows/WSL research agent inside the bound project workspace.
"""
from __future__ import annotations

import datetime
import io
import json
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple


READ_ONLY_TOOLS = {"list_files", "read_file", "search_text"}
ALL_TOOLS = {"list_files", "read_file", "search_text", "write_file", "run_python"}


def _to_display_win_path(p: Path) -> str:
    s = str(p)
    if s.startswith("/mnt/") and len(s) >= 7 and s[6] == "/":
        drive = s[5].upper()
        rest = s[7:].replace("/", "\\")
        return f"{drive}:\\{rest}"
    return s


def _safe_resolve(workspace: Path, rel_path: str) -> Path:
    ws = workspace.resolve()
    rel = (rel_path or "").strip().replace("\\", "/").lstrip("/")
    if not rel or rel == ".":
        return ws
    # Reject absolute drive paths or traversal outside workspace
    if ":" in rel.split("/")[0]:
        raise ValueError(f"安全攔截：工具僅能在專案資料夾內操作（請使用相對路徑，收到：{rel_path}）")
    target = (ws / rel).resolve()
    if target != ws and ws not in target.parents:
        raise ValueError(f"安全攔截：禁止存取專案資料夾以外的路徑 ({rel_path})")
    return target


def _extract_docx_text(path: Path) -> str:
    with zipfile.ZipFile(path) as zf:
        xml_bytes = zf.read("word/document.xml")
    root = ET.fromstring(xml_bytes)
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    paras = []
    for p in root.findall(".//w:p", ns):
        txt = "".join(t.text or "" for t in p.findall(".//w:t", ns)).strip()
        if txt:
            paras.append(txt)
    return "\n\n".join(paras)


def _tool_list_files(workspace: Path, args: Dict[str, Any]) -> str:
    subpath = str(args.get("subpath") or "")
    ext_filter = str(args.get("ext_filter") or "").strip().lower()
    target = _safe_resolve(workspace, subpath)
    if not target.exists() or not target.is_dir():
        return f"錯誤：找不到資料夾 {subpath or '.'}"
    rows = []
    for child in sorted(target.iterdir(), key=lambda x: (not x.is_dir(), x.name.lower())):
        if child.name.startswith(".") or child.name.startswith("~$"):
            continue
        rel = child.relative_to(workspace.resolve()).as_posix()
        if child.is_dir():
            rows.append(f"[DIR]  {rel}/")
        else:
            if ext_filter and not child.name.lower().endswith(ext_filter):
                continue
            st = child.stat()
            kb = round(st.st_size / 1024.0, 1)
            mt = datetime.datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d %H:%M")
            rows.append(f"[FILE] {rel} ({kb} KB, {mt})")
        if len(rows) >= 80:
            rows.append("...（僅顯示前 80 項）")
            break
    return "\n".join(rows) if rows else "（資料夾內沒有符合條件的檔案）"


def _tool_read_file(workspace: Path, args: Dict[str, Any]) -> str:
    rel = str(args.get("path") or "")
    max_chars = int(args.get("max_chars") or 7000)
    max_chars = max(500, min(max_chars, 20000))
    target = _safe_resolve(workspace, rel)
    if not target.exists() or not target.is_file():
        return f"錯誤：找不到檔案 {rel}"
    ext = target.suffix.lower()
    if ext == ".docx":
        text = _extract_docx_text(target)
    else:
        text = target.read_text(encoding="utf-8-sig", errors="replace")
    total = len(text)
    if total > max_chars:
        return f"【檔案：{rel}｜總字數 {total}，顯示前 {max_chars} 字】\n{text[:max_chars]}\n...[已截斷]"
    return f"【檔案：{rel}｜總字數 {total}】\n{text}"


def _tool_search_text(workspace: Path, args: Dict[str, Any]) -> str:
    query = str(args.get("query") or "").strip()
    if not query:
        return "錯誤：請提供要搜尋的關鍵字 query"
    ext_filter = str(args.get("ext_filter") or "").strip().lower()
    q_low = query.lower()
    hits = []
    allowed_exts = {".md", ".txt", ".py", ".json", ".csv", ".docx"}
    for p in sorted(workspace.resolve().rglob("*")):
        if len(hits) >= 25:
            break
        if not p.is_file() or any(part.startswith(".") for part in p.relative_to(workspace.resolve()).parts):
            continue
        if p.name.startswith("~$") or p.suffix.lower() not in allowed_exts:
            continue
        if ext_filter and p.suffix.lower() != ext_filter:
            continue
        try:
            text = _extract_docx_text(p) if p.suffix.lower() == ".docx" else p.read_text(encoding="utf-8-sig", errors="replace")
        except Exception:
            continue
        idx = text.lower().find(q_low)
        if idx >= 0:
            start = max(0, idx - 60)
            end = min(len(text), idx + len(query) + 100)
            snippet = text[start:end].replace("\n", " ")
            rel = p.relative_to(workspace.resolve()).as_posix()
            hits.append(f"- {rel}: ...{snippet}...")
    return "\n".join(hits) if hits else f"在專案資料夾中未找到包含「{query}」的內容。"


def _tool_write_file(workspace: Path, args: Dict[str, Any]) -> str:
    rel = str(args.get("path") or "").strip()
    content = str(args.get("content") or "")
    if not rel:
        return "錯誤：請提供寫入路徑 path"
    target = _safe_resolve(workspace, rel)
    if target.suffix.lower() == ".docx":
        # Protect binary Word XML from plain-text corruption
        target = target.with_name(f"{target.stem}_agent_draft.md")
    backup_note = ""
    if target.exists() and target.is_file():
        bk_dir = workspace.resolve() / ".psychai_backups"
        bk_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        bk_path = bk_dir / f"{target.stem}_{ts}{target.suffix}"
        shutil.copy2(target, bk_path)
        backup_note = f"（已自動備份原檔至 .psychai_backups/{bk_path.name}）"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    rel_out = target.relative_to(workspace.resolve()).as_posix()
    return f"✓ 已成功寫入檔案：{rel_out}（共 {len(content)} 字）{backup_note}"


def _tool_run_python(workspace: Path, args: Dict[str, Any]) -> str:
    code = str(args.get("code") or "").strip()
    script_path = str(args.get("script_path") or "").strip()
    timeout = max(5, min(int(args.get("timeout") or 60), 120))
    ws = workspace.resolve()
    if script_path:
        target = _safe_resolve(ws, script_path)
        if not target.exists():
            return f"錯誤：找不到腳本 {script_path}"
        cmd = [sys.executable, str(target)]
    elif code:
        # Save ephemeral script inside psychai_outputs/agent_scripts for full reproducibility
        sc_dir = ws / "psychai_outputs" / "agent_scripts"
        sc_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        sc_file = sc_dir / f"agent_run_{ts}.py"
        sc_file.write_text(code, encoding="utf-8")
        cmd = [sys.executable, str(sc_file)]
    else:
        return "錯誤：請提供 code 或 script_path"

    before_files = set()
    try:
        for p in ws.rglob("*"):
            if p.is_file() and ".psychai_backups" not in p.parts:
                before_files.add(p)
    except Exception:
        pass

    env = os.environ.copy()
    env["MPLBACKEND"] = "Agg"
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(ws),
            capture_output=True,
            text=True,
            timeout=timeout,
            env=env,
        )
    except subprocess.TimeoutExpired:
        return f"錯誤：Python 腳本執行超過 {timeout} 秒已逾時中止。"

    created = []
    try:
        for p in ws.rglob("*"):
            if p.is_file() and p not in before_files and ".psychai_backups" not in p.parts:
                created.append(p.relative_to(ws).as_posix())
    except Exception:
        pass

    stdout = (proc.stdout or "").strip()
    stderr = (proc.stderr or "").strip()
    out_parts = [f"Exit Code: {proc.returncode}"]
    if stdout:
        out_parts.append(f"STDOUT:\n{stdout[:3000]}")
    if stderr:
        out_parts.append(f"STDERR:\n{stderr[:1500]}")
    if created:
        out_parts.append("新產生檔案：" + ", ".join(created[:15]))
    return "\n".join(out_parts)


def _parse_agent_json(raw_text: str) -> Dict[str, Any]:
    text = (raw_text or "").strip()
    # Try fenced json block first
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.S)
    candidates = [m.group(1)] if m else []
    # Also try outermost braces
    first_b = text.find("{")
    last_b = text.rfind("}")
    if first_b >= 0 and last_b > first_b:
        candidates.append(text[first_b : last_b + 1])
    for cand in candidates:
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict) and ("action" in obj or "final_answer" in obj):
                return obj
        except Exception:
            continue
    return {"thought": "模型以純文字回覆", "action": "finish", "final_answer": text}


def run_agent_task(
    invoke_fn: Callable[..., str],
    model: Dict[str, Any],
    workspace: Path,
    task: str,
    mode: str = "read_only",
    max_steps: int = 6,
    skills_prompt: str = "",
    project_context: str = "",
) -> Dict[str, Any]:
    """Execute a multi-step local ReAct research agent loop."""
    ws = workspace.resolve()
    ws.mkdir(parents=True, exist_ok=True)
    allowed = ALL_TOOLS if mode == "full" else READ_ONLY_TOOLS
    max_steps = max(1, min(int(max_steps or 6), 10))

    tool_desc = [
        '- `list_files`: 列出專案資料夾內檔案與子資料夾。args: `{"subpath": "", "ext_filter": ""}`',
        '- `read_file`: 讀取本機檔案（支援 .docx / .md / .txt / .csv / .py / .json）。args: `{"path": "相對路徑", "max_chars": 7000}`',
        '- `search_text`: 在專案資料夾內搜尋關鍵字。args: `{"query": "關鍵字", "ext_filter": ""}`',
    ]
    if mode == "full":
        tool_desc.extend([
            '- `write_file`: 在專案資料夾內建立或更新檔案（自動備份原檔；不會破壞 .docx）。args: `{"path": "psychai_outputs/xxx.md", "content": "..."}`',
            '- `run_python`: 在專案資料夾內執行 Python 程式碼（已安裝 pandas/scipy/matplotlib，可做統計或繪製 300-DPI 圖存到 psychai_outputs/）。args: `{"code": "import pandas as pd...", "timeout": 60}`',
        ])

    system_prompt = (
        "你是 PsychAI Scientist 的「Windows 本機研究 Agent」，正在使用者的本機專案資料夾內自主執行任務。\n"
        f"工作目錄（僅限此範圍內操作）：{_to_display_win_path(ws)}\n"
        f"目前權限模式：{'完整讀寫＋執行 Python 模式' if mode == 'full' else '只讀分析模式（不可寫檔或執行程式碼）'}\n\n"
        "【可用本機工具】\n" + "\n".join(tool_desc) + "\n"
        '- `finish`: 任務完成並向使用者回報繁體中文最終結論。args: `{}`，並於頂層填寫 `"final_answer"`。\n\n'
        "【嚴格輸出格式】\n"
        "每一輪你「必須且只能」輸出一個合法 JSON 物件，不要加其他多餘文字：\n"
        '呼叫工具時：{"thought": "你的簡短思考", "action": "工具名稱", "args": {...}}\n'
        '完成任務時：{"thought": "總結思考", "action": "finish", "final_answer": "完整的繁體中文最終回報（清楚列出結果與產出檔案）"}\n'
        "請用最少的必要步驟完成任務，切勿重複呼叫相同參數的工具。"
        + (f"\n\n【目前專案背景】\n{project_context}" if project_context else "")
        + skills_prompt
    )

    steps: List[Dict[str, Any]] = []
    transcript_parts = [f"使用者指派任務：{task}"]
    final_answer = ""

    for step_idx in range(1, max_steps + 1):
        t0 = time.perf_counter()
        prompt = "\n\n".join(transcript_parts) + f"\n\n（第 {step_idx}/{max_steps} 步，請輸出下一步 JSON 指令；若資訊已足夠請立即用 action=finish 回報）"
        raw_reply = invoke_fn(model, prompt, system=system_prompt, timeout=180)
        parsed = _parse_agent_json(raw_reply)
        thought = str(parsed.get("thought") or "").strip()
        action = str(parsed.get("action") or "finish").strip()
        args = parsed.get("args") if isinstance(parsed.get("args"), dict) else {}

        if action == "finish" or "final_answer" in parsed and action not in ALL_TOOLS:
            final_answer = str(parsed.get("final_answer") or raw_reply).strip()
            steps.append({
                "step": step_idx,
                "thought": thought,
                "action": "finish",
                "args": {},
                "observation": "任務完成",
                "ok": True,
                "durationMs": int((time.perf_counter() - t0) * 1000),
            })
            break

        if action not in allowed:
            obs = f"權限或工具錯誤：目前模式不允許呼叫 `{action}`（可用：{sorted(allowed)}）"
            ok = False
        else:
            try:
                if action == "list_files":
                    obs = _tool_list_files(ws, args)
                elif action == "read_file":
                    obs = _tool_read_file(ws, args)
                elif action == "search_text":
                    obs = _tool_search_text(ws, args)
                elif action == "write_file":
                    obs = _tool_write_file(ws, args)
                elif action == "run_python":
                    obs = _tool_run_python(ws, args)
                else:
                    obs = f"未知工具：{action}"
                ok = not obs.startswith("錯誤：") and not obs.startswith("安全攔截：")
            except Exception as exc:
                obs = f"執行失敗：{exc}"
                ok = False

        steps.append({
            "step": step_idx,
            "thought": thought,
            "action": action,
            "args": args,
            "observation": obs[:4000],
            "ok": ok,
            "durationMs": int((time.perf_counter() - t0) * 1000),
        })
        transcript_parts.append(
            f"第 {step_idx} 步思考：{thought}\n呼叫工具：{action}({json.dumps(args, ensure_ascii=False)})\n工具回傳結果：\n{obs[:4500]}"
        )

    if not final_answer:
        # Force a concise wrap-up if max_steps hit
        final_answer = f"已執行完 {len(steps)} 步本機工具操作（達上限 {max_steps} 步）。請檢視上方各步驟執行紀錄，或提高步數上限繼續執行。"

    return {
        "ok": True,
        "workspace": _to_display_win_path(ws),
        "mode": mode,
        "model": model.get("name"),
        "steps": steps,
        "finalAnswer": final_answer,
    }
