r"""
PsychAI Scientist — Global Shared Dataset Registry & Live Status Prober
================================================================================
Manages `config/datasets.local.json` (shared across ALL projects, mirroring
`config/models.local.json`) and performs fast parallel reachability & mount
checks across Local disk, USB external drives, and user-configured remote SSH
storage / compute nodes.
"""

from __future__ import annotations

import concurrent.futures
import datetime
import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("PSYCHAI_DATA_DIR", str(ROOT_DIR))).expanduser().resolve()
CONFIG_DIR = DATA_DIR / "config"
DATASETS_FILE = CONFIG_DIR / "datasets.local.json"


DEFAULT_SHARED_DATASETS: List[Dict[str, Any]] = []  # Populated locally via Settings -> Shared Datasets


def _win_to_wsl_path(raw_path: str) -> str:
    s = (raw_path or "").strip()
    m = re.match(r"^([A-Za-z]):[\\/](.*)$", s)
    if m:
        drv = m.group(1).lower()
        rest = m.group(2).replace("\\", "/")
        return f"/mnt/{drv}/{rest}"
    m2 = re.match(r"^([A-Za-z]):$", s)
    if m2:
        return f"/mnt/{m2.group(1).lower()}"
    return s


def load_shared_datasets() -> Dict[str, Any]:
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    if DATASETS_FILE.exists():
        try:
            data = json.loads(DATASETS_FILE.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("datasets"), list):
                return data
        except Exception:
            pass
    init_data = {
        "datasets": [dict(x) for x in DEFAULT_SHARED_DATASETS],
        "sshNodes": {},
        "nodeStatus": {},
        "lastChecked": "",
    }
    save_shared_datasets(init_data)
    return init_data


def save_shared_datasets(data: Dict[str, Any]) -> None:
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    DATASETS_FILE.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _probe_ssh_route(candidates: List[Tuple[str, str, int]]) -> Tuple[str, str, str]:
    """Try candidate (route_label, ssh_host, connect_timeout) triples in order.
    Returns (route_label, ssh_host, reason).
    """
    last_reason = "離線 / 未連線"
    for label, host, cto in candidates:
        try:
            r = subprocess.run(
                ["ssh", "-o", "BatchMode=yes", "-o", f"ConnectTimeout={cto}", host, "echo OK"],
                capture_output=True, text=True, timeout=cto + 8,
            )
            if r.returncode == 0 and "OK" in (r.stdout or ""):
                return label, host, "OK"
            err = (r.stderr or "").strip()
            if "Connection refused" in err:
                last_reason = f"{label}：通道未開啟 (Connection refused)"
            elif "timed out" in err.lower():
                last_reason = f"{label}：連線逾時"
            elif err:
                last_reason = f"{label}：{err.splitlines()[0][:60]}"
        except subprocess.TimeoutExpired:
            last_reason = f"{label}：連線逾時"
            continue
        except Exception:
            continue
    return "offline", "", last_reason


def _batch_check_remote_paths(ssh_host: str, paths: List[str]) -> Dict[str, bool]:
    if not ssh_host or not paths:
        return {}
    # Safe single-quoted batch check over ONE ssh round-trip
    cmds = []
    for idx, p in enumerate(paths):
        safe_p = p.replace("'", "'\"'\"'")
        cmds.append(f"[ -e '{safe_p}' ] && echo '{idx}:1' || echo '{idx}:0'")
    remote_cmd = "; ".join(cmds)
    out_map: Dict[str, bool] = {}
    try:
        r = subprocess.run(
            ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", ssh_host, remote_cmd],
            capture_output=True, text=True, timeout=28,
        )
        for ln in (r.stdout or "").splitlines():
            if ":" in ln:
                k, v = ln.strip().split(":", 1)
                if k.isdigit():
                    out_map[paths[int(k)]] = (v.strip() == "1")
    except Exception:
        pass
    return out_map


def _parse_ssh_nodes(data: Dict[str, Any], datasets: List[Dict[str, Any]]) -> Dict[str, List[Tuple[str, str, int]]]:
    """Read user-configured SSH node routes from datasets.local.json without hardcoded hosts."""
    routes: Dict[str, List[Tuple[str, str, int]]] = {}
    raw_nodes = data.get("sshNodes") or {}
    if isinstance(raw_nodes, dict):
        for key, cand_list in raw_nodes.items():
            parsed: List[Tuple[str, str, int]] = []
            if isinstance(cand_list, list):
                for item in cand_list:
                    if isinstance(item, (list, tuple)) and len(item) >= 2:
                        lbl = str(item[0])
                        host = str(item[1])
                        cto = int(item[2]) if len(item) >= 3 else 10
                        if host:
                            parsed.append((lbl, host, cto))
                    elif isinstance(item, dict) and item.get("host"):
                        parsed.append((str(item.get("label") or item["host"]), str(item["host"]), int(item.get("timeout") or 10)))
            if parsed:
                routes[str(key)] = parsed

    # Also honor per-dataset sshHost overrides if defined
    for d in datasets:
        loc = str(d.get("location") or "")
        ssh_host = str(d.get("sshHost") or "").strip()
        if loc.startswith("ssh_") and ssh_host and loc not in routes:
            routes[loc] = [(ssh_host, ssh_host, 10)]
    return routes


def probe_all_datasets() -> Dict[str, Any]:
    data = load_shared_datasets()
    datasets = data.get("datasets") or []

    # 1. Parallel probe of any user-configured remote SSH nodes
    node_routes_spec = _parse_ssh_nodes(data, datasets)
    node_status: Dict[str, Dict[str, Any]] = {
        "local": {"online": True, "route": "本機磁碟"},
        "usb": {"online": False, "route": "偵測中"},
    }

    def _probe_node(item):
        key, cands = item
        route_lbl, host, reason = _probe_ssh_route(cands)
        return key, route_lbl, host, reason

    active_hosts: Dict[str, str] = {}
    if node_routes_spec:
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(4, len(node_routes_spec))) as ex:
            res_nodes = list(ex.map(_probe_node, node_routes_spec.items()))
        for key, route_lbl, host, reason in res_nodes:
            if host:
                active_hosts[key] = host
                node_status[key] = {"online": True, "route": route_lbl}
            else:
                node_status[key] = {"online": False, "route": reason}

    # 2. Batch-check remote dataset paths on each online node in parallel
    remote_path_checks: Dict[str, Dict[str, bool]] = {}

    def _check_node_paths(key_host):
        k, h = key_host
        ps = [d.get("path", "") for d in datasets if d.get("location") == k and d.get("path")]
        return k, _batch_check_remote_paths(h, ps)

    if active_hosts:
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(4, len(active_hosts))) as ex:
            for k, pmap in ex.map(_check_node_paths, active_hosts.items()):
                remote_path_checks[k] = pmap

    # 3. Check local & USB paths + compute USB overall mount status
    usb_any_mounted = False
    for drv in ("d", "e", "f", "g", "h"):
        mp = Path(f"/mnt/{drv}")
        try:
            if mp.exists() and any(mp.iterdir()):
                usb_any_mounted = True
        except Exception:
            pass
    node_status["usb"] = {
        "online": usb_any_mounted,
        "route": "已偵測外接磁碟" if usb_any_mounted else "未偵測到 U 盤 / 外接硬碟",
    }

    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    for d in datasets:
        loc = d.get("location") or "local"
        raw_p = (d.get("path") or "").strip()
        if loc in ("local", "usb"):
            wsl_p = _win_to_wsl_path(raw_p)
            drv_m = re.match(r"^/mnt/([a-z])(?:/|$)", wsl_p)
            if loc == "usb" and drv_m:
                drv_root = Path(f"/mnt/{drv_m.group(1)}")
                try:
                    drv_mounted = drv_root.exists() and any(drv_root.iterdir())
                except Exception:
                    drv_mounted = False
                if not drv_mounted:
                    d["status"] = "unplugged"
                    d["statusDetail"] = f"外接磁碟 {drv_m.group(1).upper()}: 目前未插入"
                    d["lastChecked"] = now_str
                    continue
            exists = os.path.exists(wsl_p)
            d["status"] = "online" if exists else "not_found"
            d["statusDetail"] = "本機路徑已就緒" if exists else "磁碟已掛載，但找不到此路徑"
            d["lastChecked"] = now_str
        elif loc.startswith("ssh_"):
            if loc not in active_hosts:
                d["status"] = "host_offline"
                d["statusDetail"] = node_status.get(loc, {}).get("route") or "尚未設定 SSH 節點路由 (sshNodes)"
            else:
                ok_p = remote_path_checks.get(loc, {}).get(raw_p, False)
                d["status"] = "online" if ok_p else "not_found"
                d["statusDetail"] = (
                    f"已連線 ({node_status[loc]['route']})"
                    if ok_p
                    else f"主機在線，但路徑不存在 ({node_status[loc]['route']})"
                )
            d["lastChecked"] = now_str

    data["datasets"] = datasets
    data["nodeStatus"] = node_status
    data["lastChecked"] = now_str
    save_shared_datasets(data)
    return data
