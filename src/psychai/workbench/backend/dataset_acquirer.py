r"""Autonomous Public Dataset Search & Downloader for PsychAI Scientist.

Searches real public repositories (HuggingFace Hub, Zenodo, OSF, Kaggle)
and attempts to automatically download open-access datasets to a local folder,
using optional API keys stored securely in config/secrets.env.
"""
from __future__ import annotations

import base64
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from dataset_registry import load_shared_datasets, save_shared_datasets
from llm_router import CONFIG_DIR, SECRETS_FILE, ensure_config_dir, load_secrets


def _to_display_path(p: Path) -> str:
    s = str(p)
    m = re.match(r"^/mnt/([a-zA-Z])/(.*)$", s)
    if m:
        return f"{m.group(1).upper()}:\\{m.group(2).replace('/', chr(92))}"
    return s

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("PSYCHAI_DATA_DIR", str(ROOT_DIR))).expanduser().resolve()
DEFAULT_DOWNLOAD_DIR = DATA_DIR / "datasets_downloads"
MAX_AUTO_DOWNLOAD_BYTES = 180 * 1024 * 1024  # 180 MB safety cap per auto-download
USER_AGENT = "PsychAI-Studio/1.0 (Academic Research Dataset Acquirer)"

KEY_FIELDS = {
    "hfToken": "DS_HF_TOKEN",
    "kaggleUsername": "DS_KAGGLE_USERNAME",
    "kaggleKey": "DS_KAGGLE_KEY",
    "osfToken": "DS_OSF_TOKEN",
    "zenodoToken": "DS_ZENODO_TOKEN",
}


def get_dataset_key_status() -> Dict[str, Any]:
    """Return masked status of dataset platform keys + default download directory."""
    secrets = load_secrets()
    data = load_shared_datasets()
    dl_dir = str(data.get("downloadDir") or "").strip() or _to_display_path(DEFAULT_DOWNLOAD_DIR)
    return {
        "hfTokenSet": bool(secrets.get("DS_HF_TOKEN") or os.environ.get("HF_TOKEN")),
        "kaggleUsername": secrets.get("DS_KAGGLE_USERNAME") or os.environ.get("KAGGLE_USERNAME") or "",
        "kaggleKeySet": bool(secrets.get("DS_KAGGLE_KEY") or os.environ.get("KAGGLE_KEY")),
        "osfTokenSet": bool(secrets.get("DS_OSF_TOKEN") or os.environ.get("OSF_TOKEN")),
        "zenodoTokenSet": bool(secrets.get("DS_ZENODO_TOKEN") or os.environ.get("ZENODO_TOKEN")),
        "downloadDir": dl_dir,
    }


def save_dataset_keys(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Save dataset platform tokens to config/secrets.env and downloadDir to datasets.local.json."""
    ensure_config_dir()
    secrets = load_secrets()
    changed = False
    for field, env_key in KEY_FIELDS.items():
        if field in payload:
            val = str(payload.get(field) or "").strip()
            if val == "__CLEAR__":
                if env_key in secrets:
                    del secrets[env_key]
                    changed = True
            elif val and "••••" not in val:
                secrets[env_key] = val
                changed = True
    if changed:
        lines = ["# PsychAI Scientist Local Secrets (Auto-gitignored — DO NOT SHARE)"]
        for k, v in sorted(secrets.items()):
            lines.append(f'{k}="{v}"')
        SECRETS_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")

    dl_dir = str(payload.get("downloadDir") or "").strip()
    if dl_dir:
        data = load_shared_datasets()
        data["downloadDir"] = dl_dir
        save_shared_datasets(data)

    return get_dataset_key_status()


def _get_tokens() -> Dict[str, str]:
    secrets = load_secrets()
    return {
        "hf": secrets.get("DS_HF_TOKEN") or os.environ.get("HF_TOKEN") or "",
        "kaggle_user": secrets.get("DS_KAGGLE_USERNAME") or os.environ.get("KAGGLE_USERNAME") or "",
        "kaggle_key": secrets.get("DS_KAGGLE_KEY") or os.environ.get("KAGGLE_KEY") or "",
        "osf": secrets.get("DS_OSF_TOKEN") or os.environ.get("OSF_TOKEN") or "",
        "zenodo": secrets.get("DS_ZENODO_TOKEN") or os.environ.get("ZENODO_TOKEN") or "",
    }


def _resolve_download_root() -> Path:
    data = load_shared_datasets()
    raw = str(data.get("downloadDir") or "").strip()
    if not raw:
        DEFAULT_DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)
        return DEFAULT_DOWNLOAD_DIR
    # Convert Windows path to WSL /mnt/<drive>/... when running under Linux/WSL
    m = re.match(r"^([A-Za-z]):[\\/](.*)$", raw)
    if m and os.name != "nt":
        p = Path(f"/mnt/{m.group(1).lower()}/{m.group(2).replace(chr(92), '/')}")
    else:
        p = Path(raw)
    p.mkdir(parents=True, exist_ok=True)
    return p


def _http_get_json(url: str, headers: Optional[Dict[str, str]] = None, timeout: int = 18) -> Any:
    hdrs = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(url, headers=hdrs, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


def _download_file(
    url: str,
    dest_path: Path,
    headers: Optional[Dict[str, str]] = None,
    max_bytes: int = MAX_AUTO_DOWNLOAD_BYTES,
    timeout: int = 45,
) -> Tuple[bool, int, str]:
    """Stream-download a URL to dest_path safely with size limit."""
    hdrs = {"User-Agent": USER_AGENT}
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(url, headers=hdrs, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            cl = resp.headers.get("Content-Length")
            if cl and cl.isdigit() and int(cl) > max_bytes:
                mb = int(cl) / (1024 * 1024)
                return False, 0, f"檔案過大（{mb:.1f} MB，超過自動下載上限 {max_bytes // (1024 * 1024)} MB），請改用終端機或伺服器下載"
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            total = 0
            with open(dest_path, "wb") as f:
                while True:
                    chunk = resp.read(65536)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > max_bytes:
                        f.close()
                        dest_path.unlink(missing_ok=True)
                        return False, 0, f"下載超過自動安全上限（{max_bytes // (1024 * 1024)} MB）"
                    f.write(chunk)
            return True, total, ""
    except urllib.error.HTTPError as e:
        return False, 0, f"HTTP {e.code} ({e.reason})"
    except Exception as e:
        return False, 0, str(e)


def _search_huggingface(query: str, tokens: Dict[str, str]) -> List[Dict[str, Any]]:
    url = f"https://huggingface.co/api/datasets?search={urllib.parse.quote(query)}&sort=downloads&direction=-1&limit=5"
    hdrs = {"Authorization": f"Bearer {tokens['hf']}"} if tokens.get("hf") else {}
    try:
        items = _http_get_json(url, headers=hdrs, timeout=15)
        out = []
        for it in (items or [])[:5]:
            rid = it.get("id") or ""
            if not rid:
                continue
            out.append({
                "source": "huggingface",
                "sourceLabel": "🤗 HuggingFace",
                "id": rid,
                "title": rid,
                "url": f"https://huggingface.co/datasets/{rid}",
                "downloads": it.get("downloads") or 0,
                "gated": bool(it.get("gated")),
                "description": (it.get("description") or "")[:180],
            })
        return out
    except Exception:
        return []


def _search_zenodo(query: str, tokens: Dict[str, str]) -> List[Dict[str, Any]]:
    url = f"https://zenodo.org/api/records?q={urllib.parse.quote(query)}&type=dataset&size=5"
    hdrs = {"Authorization": f"Bearer {tokens['zenodo']}"} if tokens.get("zenodo") else {}
    try:
        data = _http_get_json(url, headers=hdrs, timeout=15)
        hits = (data.get("hits") or {}).get("hits") or []
        out = []
        for h in hits[:5]:
            meta = h.get("metadata") or {}
            files = h.get("files") or []
            total_sz = sum(int(f.get("size") or 0) for f in files)
            out.append({
                "source": "zenodo",
                "sourceLabel": "🏛 Zenodo",
                "id": str(h.get("id") or ""),
                "title": meta.get("title") or f"Zenodo #{h.get('id')}",
                "url": (h.get("links") or {}).get("self_html") or f"https://zenodo.org/records/{h.get('id')}",
                "downloads": int((h.get("stats") or {}).get("downloads") or 0),
                "gated": meta.get("access_right") not in ("open", None),
                "fileCount": len(files),
                "totalBytes": total_sz,
                "files": [
                    {"name": f.get("key") or "file", "url": (f.get("links") or {}).get("self") or "", "size": int(f.get("size") or 0)}
                    for f in files[:12]
                ],
                "description": re.sub(r"<[^>]+>", "", str(meta.get("description") or ""))[:180],
            })
        return out
    except Exception:
        return []


def _search_osf(query: str, tokens: Dict[str, str]) -> List[Dict[str, Any]]:
    url = f"https://api.osf.io/v2/nodes/?filter[title]={urllib.parse.quote(query)}&page[size]=5"
    hdrs = {"Authorization": f"Bearer {tokens['osf']}"} if tokens.get("osf") else {}
    try:
        data = _http_get_json(url, headers=hdrs, timeout=15)
        out = []
        for n in (data.get("data") or [])[:5]:
            attr = n.get("attributes") or {}
            nid = n.get("id") or ""
            if not nid:
                continue
            out.append({
                "source": "osf",
                "sourceLabel": "🔬 OSF",
                "id": nid,
                "title": attr.get("title") or f"OSF {nid}",
                "url": (n.get("links") or {}).get("html") or f"https://osf.io/{nid}/",
                "downloads": 0,
                "gated": not bool(attr.get("public", True)),
                "description": str(attr.get("description") or "")[:180],
            })
        return out
    except Exception:
        return []


def _search_kaggle(query: str, tokens: Dict[str, str]) -> Tuple[List[Dict[str, Any]], bool]:
    """Returns (candidates, has_key)."""
    u, k = tokens.get("kaggle_user", ""), tokens.get("kaggle_key", "")
    if not u or not k:
        return [], False
    auth = base64.b64encode(f"{u}:{k}".encode("utf-8")).decode("ascii")
    url = f"https://www.kaggle.com/api/v1/datasets/list?search={urllib.parse.quote(query)}&page=1"
    try:
        items = _http_get_json(url, headers={"Authorization": f"Basic {auth}"}, timeout=15)
        out = []
        for it in (items or [])[:5]:
            ref = it.get("ref") or ""
            if not ref:
                continue
            out.append({
                "source": "kaggle",
                "sourceLabel": "📊 Kaggle",
                "id": ref,
                "title": it.get("title") or ref,
                "url": it.get("url") or f"https://www.kaggle.com/datasets/{ref}",
                "downloads": int(it.get("downloadCount") or 0),
                "totalBytes": int(it.get("totalBytes") or 0),
                "gated": False,
                "description": str(it.get("subtitle") or "")[:180],
            })
        return out, True
    except Exception:
        return [], True


def search_public_datasets(query: str) -> Dict[str, Any]:
    """Search HuggingFace, Zenodo, OSF, and Kaggle in parallel."""
    tokens = _get_tokens()
    q = query.strip()
    steps: List[str] = []
    candidates: List[Dict[str, Any]] = []

    # Direct URL shortcut
    if re.match(r"^https?://", q, re.IGNORECASE):
        steps.append(f"偵測到直接網址，準備直接嘗試下載：{q}")
        candidates.append({
            "source": "direct_url",
            "sourceLabel": "🔗 直接網址",
            "id": q,
            "title": Path(urllib.parse.urlparse(q).path).name or "direct_dataset",
            "url": q,
            "downloads": 0,
            "gated": False,
            "description": "使用者提供的直接下載連結",
        })
        return {"candidates": candidates, "steps": steps, "missingKeys": []}

    missing_keys: List[str] = []
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = {
            ex.submit(_search_huggingface, q, tokens): "huggingface",
            ex.submit(_search_zenodo, q, tokens): "zenodo",
            ex.submit(_search_osf, q, tokens): "osf",
            ex.submit(_search_kaggle, q, tokens): "kaggle",
        }
        for fut in as_completed(futs):
            src = futs[fut]
            try:
                res = fut.result()
                if src == "kaggle":
                    cands, has_k = res
                    if not has_k:
                        missing_keys.append("Kaggle (KAGGLE_USERNAME + KAGGLE_KEY)")
                        steps.append("⏭ Kaggle：尚未在設定填入 Kaggle Key（跳過）")
                    else:
                        candidates.extend(cands)
                        steps.append(f"📊 Kaggle：找到 {len(cands)} 筆候選")
                else:
                    candidates.extend(res)
                    lbl = {"huggingface": "🤗 HuggingFace", "zenodo": "🏛 Zenodo", "osf": "🔬 OSF"}[src]
                    steps.append(f"{lbl}：找到 {len(res)} 筆候選")
            except Exception as e:
                steps.append(f"⚠️ {src} 查詢例外：{e}")

    # Score candidates: exact/substring name match + open + downloads
    q_low = q.lower()
    def _rank(c: Dict[str, Any]) -> Tuple[int, int, int]:
        title_low = (c.get("title") or "").lower()
        exact = 2 if q_low in title_low else 0
        open_bonus = 0 if c.get("gated") else 1
        return (exact, open_bonus, int(c.get("downloads") or 0))

    candidates.sort(key=_rank, reverse=True)
    return {"candidates": candidates, "steps": steps, "missingKeys": missing_keys}


def _safe_folder_name(name: str) -> str:
    s = re.sub(r"[^A-Za-z0-9_\-\u4e00-\u9fff]+", "_", name).strip("_")
    return (s[:60] or f"dataset_{int(time.time())}")


def _download_candidate(cand: Dict[str, Any], target_dir: Path, tokens: Dict[str, str]) -> Dict[str, Any]:
    """Attempt real file download for a chosen candidate."""
    src = cand.get("source")
    cid = cand.get("id") or ""
    saved_files: List[Dict[str, Any]] = []
    errors: List[str] = []
    needs_key = ""

    if src == "direct_url":
        fname = Path(urllib.parse.urlparse(cid).path).name or "downloaded_file.dat"
        dest = target_dir / fname
        ok, sz, err = _download_file(cid, dest)
        if ok:
            saved_files.append({"name": fname, "bytes": sz})
        else:
            errors.append(err)

    elif src == "huggingface":
        hdrs = {"Authorization": f"Bearer {tokens['hf']}"} if tokens.get("hf") else {}
        if cand.get("gated") and not tokens.get("hf"):
            return {
                "ok": False,
                "savedFiles": [],
                "errors": [f"HuggingFace 資料集 `{cid}` 為受限 (gated) 資料集，請先至 ⚙ 設定 → 4. 共用資料集總庫 填入 HuggingFace Token (HF_TOKEN)，並於官網點選同意授權條款。"],
                "needsKey": "HF_TOKEN",
            }
        tree_url = f"https://huggingface.co/api/datasets/{cid}/tree/main"
        try:
            tree = _http_get_json(tree_url, headers=hdrs, timeout=20)
        except urllib.error.HTTPError as e:
            if e.code in (401, 403):
                return {
                    "ok": False,
                    "savedFiles": [],
                    "errors": [f"HuggingFace 回傳 HTTP {e.code}（需要 HF_TOKEN 或需在官網同意授權條款）：{cand.get('url')}"],
                    "needsKey": "HF_TOKEN",
                }
            return {"ok": False, "savedFiles": [], "errors": [f"無法讀取 HuggingFace 檔案清單：HTTP {e.code}"], "needsKey": ""}
        except Exception as e:
            return {"ok": False, "savedFiles": [], "errors": [f"HuggingFace 連線失敗：{e}"], "needsKey": ""}

        # Prioritize tabular/text/parquet/json/zip data files + README
        files = [f for f in (tree or []) if f.get("type") == "file"]
        # Sort smaller files first so we grab metadata + actual data within cap
        files.sort(key=lambda x: (0 if str(x.get("path", "")).lower().endswith((".csv", ".tsv", ".jsonl", ".json", ".parquet", ".xlsx")) else 1, int(x.get("size") or 0)))
        budget = MAX_AUTO_DOWNLOAD_BYTES
        for f in files[:15]:
            fpath = f.get("path") or ""
            fsize = int(f.get("size") or 0)
            if not fpath or fpath.startswith(".git"):
                continue
            if fsize > budget:
                errors.append(f"略過大檔 `{fpath}` ({fsize / (1024*1024):.1f} MB)")
                continue
            dl_url = f"https://huggingface.co/datasets/{cid}/resolve/main/{urllib.parse.quote(fpath)}"
            ok, sz, err = _download_file(dl_url, target_dir / fpath, headers=hdrs, max_bytes=budget)
            if ok:
                saved_files.append({"name": fpath, "bytes": sz})
                budget -= sz
                if budget < 1024 * 1024:
                    break
            else:
                errors.append(f"{fpath}: {err}")
                if "401" in err or "403" in err:
                    needs_key = "HF_TOKEN"
                    break

    elif src == "zenodo":
        hdrs = {"Authorization": f"Bearer {tokens['zenodo']}"} if tokens.get("zenodo") else {}
        files = cand.get("files") or []
        if not files and cid:
            try:
                rec = _http_get_json(f"https://zenodo.org/api/records/{cid}", headers=hdrs, timeout=15)
                files = [
                    {"name": f.get("key") or "file", "url": (f.get("links") or {}).get("self") or "", "size": int(f.get("size") or 0)}
                    for f in (rec.get("files") or [])[:12]
                ]
            except Exception as e:
                errors.append(f"讀取 Zenodo 檔案清單失敗：{e}")
        budget = MAX_AUTO_DOWNLOAD_BYTES
        for f in sorted(files, key=lambda x: int(x.get("size") or 0))[:10]:
            furl = f.get("url") or ""
            fname = Path(f.get("name") or "file").name
            if not furl:
                continue
            ok, sz, err = _download_file(furl, target_dir / fname, headers=hdrs, max_bytes=budget)
            if ok:
                saved_files.append({"name": fname, "bytes": sz})
                budget -= sz
            else:
                errors.append(f"{fname}: {err}")

    elif src == "osf":
        hdrs = {"Authorization": f"Bearer {tokens['osf']}"} if tokens.get("osf") else {}
        try:
            fres = _http_get_json(f"https://api.osf.io/v2/nodes/{cid}/files/osfstorage/", headers=hdrs, timeout=18)
            items = fres.get("data") or []
        except Exception as e:
            return {"ok": False, "savedFiles": [], "errors": [f"讀取 OSF 檔案清單失敗：{e}"], "needsKey": "OSF_TOKEN" if not tokens.get("osf") else ""}
        budget = MAX_AUTO_DOWNLOAD_BYTES
        for it in items[:10]:
            attr = it.get("attributes") or {}
            if attr.get("kind") != "file":
                continue
            fname = attr.get("name") or "osf_file"
            dl_url = (it.get("links") or {}).get("download") or ""
            if not dl_url:
                continue
            ok, sz, err = _download_file(dl_url, target_dir / fname, headers=hdrs, max_bytes=budget)
            if ok:
                saved_files.append({"name": fname, "bytes": sz})
                budget -= sz
            else:
                errors.append(f"{fname}: {err}")

    elif src == "kaggle":
        u, k = tokens.get("kaggle_user", ""), tokens.get("kaggle_key", "")
        if not u or not k:
            return {
                "ok": False,
                "savedFiles": [],
                "errors": ["尚未設定 Kaggle API Key，請至 ⚙ 設定 → 4. 共用資料集總庫 填入 Kaggle Username 與 Key。"],
                "needsKey": "KAGGLE",
            }
        auth = base64.b64encode(f"{u}:{k}".encode("utf-8")).decode("ascii")
        dl_url = f"https://www.kaggle.com/api/v1/datasets/download/{cid}"
        zip_path = target_dir / f"{_safe_folder_name(cid)}.zip"
        ok, sz, err = _download_file(dl_url, zip_path, headers={"Authorization": f"Basic {auth}"})
        if ok:
            try:
                with zipfile.ZipFile(zip_path, "r") as zf:
                    zf.extractall(target_dir)
                    for name in zf.namelist()[:20]:
                        p = target_dir / name
                        if p.is_file():
                            saved_files.append({"name": name, "bytes": p.stat().st_size})
                zip_path.unlink(missing_ok=True)
            except Exception:
                saved_files.append({"name": zip_path.name, "bytes": sz})
        else:
            errors.append(f"Kaggle 下載失敗：{err}")

    return {
        "ok": len(saved_files) > 0,
        "savedFiles": saved_files,
        "errors": errors,
        "needsKey": needs_key,
    }


def acquire_public_dataset(
    query: str,
    auto_download: bool = True,
    candidate: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Full autonomous pipeline: search public repos -> attempt download -> auto-register to shared registry."""
    tokens = _get_tokens()
    q = (query or "").strip()
    if not q and not candidate:
        return {"ok": False, "error": "請輸入想取得的公開數據集名稱或下載網址"}

    steps: List[str] = []
    candidates: List[Dict[str, Any]] = []
    missing_keys: List[str] = []

    if candidate and isinstance(candidate, dict) and candidate.get("source"):
        chosen = candidate
        candidates = [candidate]
        steps.append(f"直接針對選定來源執行下載：{chosen.get('sourceLabel') or chosen.get('source')} / {chosen.get('title') or chosen.get('id')}")
    else:
        sres = search_public_datasets(q)
        candidates = sres["candidates"]
        steps.extend(sres["steps"])
        missing_keys = sres["missingKeys"]
        chosen = candidates[0] if candidates else None

    if not chosen:
        return {
            "ok": True,
            "downloaded": False,
            "query": q,
            "steps": steps,
            "candidates": [],
            "missingKeys": missing_keys,
            "message": f"在 HuggingFace / Zenodo / OSF / Kaggle 皆未找到「{q}」的公開直連載點（可能為官網人工申請制或需簽署 EULA 授權協議）。",
        }

    if not auto_download:
        return {
            "ok": True,
            "downloaded": False,
            "query": q,
            "steps": steps,
            "candidates": candidates[:8],
            "missingKeys": missing_keys,
            "message": f"已搜尋到 {len(candidates)} 個候選來源，請點選任一來源進行自動下載。",
        }

    dl_root = _resolve_download_root()
    folder_name = _safe_folder_name(q or chosen.get("title") or chosen.get("id") or "public_dataset")
    target_dir = dl_root / folder_name
    steps.append(f"嘗試自動下載：{chosen.get('sourceLabel') or chosen.get('source')} → {chosen.get('title')}")
    dl_res = _download_candidate(chosen, target_dir, tokens)

    if dl_res["ok"]:
        total_bytes = sum(f["bytes"] for f in dl_res["savedFiles"])
        size_str = f"{total_bytes / (1024 * 1024):.2f} MB" if total_bytes >= 1024 * 1024 else f"{total_bytes / 1024:.1f} KB"
        disp_path = _to_display_path(target_dir)
        # Auto-register into shared datasets registry
        data = load_shared_datasets()
        ds_list = data.get("datasets") or []
        ds_id = f"ds_auto_{int(time.time())}"
        new_item = {
            "id": ds_id,
            "name": q or chosen.get("title") or folder_name,
            "location": "local",
            "hostLabel": f"本機自動下載 ({chosen.get('sourceLabel') or chosen.get('source')})",
            "path": disp_path,
            "modalities": ["Public"],
            "size": size_str,
            "n": f"{len(dl_res['savedFiles'])} files",
            "groupKey": "participant_id",
            "note": f"來源：{chosen.get('url') or chosen.get('id')}",
            "status": "online",
            "lastChecked": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        ds_list.insert(0, new_item)
        data["datasets"] = ds_list
        save_shared_datasets(data)
        steps.append(f"✅ 成功下載 {len(dl_res['savedFiles'])} 個檔案（{size_str}）至 {disp_path}，並已自動加入共用資料集總庫！")
        return {
            "ok": True,
            "downloaded": True,
            "query": q,
            "chosen": chosen,
            "savedPath": disp_path,
            "savedFiles": dl_res["savedFiles"],
            "sizeStr": size_str,
            "registeredDataset": new_item,
            "datasets": ds_list,
            "steps": steps,
            "candidates": candidates[:8],
            "errors": dl_res["errors"],
            "missingKeys": missing_keys,
            "message": f"✅ 已自動下載「{new_item['name']}」（共 {len(dl_res['savedFiles'])} 個檔案，{size_str}）並登記至共用總庫！",
        }

    # Download did not succeed -> report exact reason + candidates + missing key hint
    steps.extend([f"⚠️ {e}" for e in dl_res["errors"]])
    return {
        "ok": True,
        "downloaded": False,
        "query": q,
        "chosen": chosen,
        "steps": steps,
        "candidates": candidates[:8],
        "errors": dl_res["errors"],
        "needsKey": dl_res.get("needsKey") or "",
        "missingKeys": missing_keys,
        "message": dl_res["errors"][0] if dl_res["errors"] else f"找到候選來源，但無法自動直接下載（可能需要授權 Key 或手動下載）。",
    }
