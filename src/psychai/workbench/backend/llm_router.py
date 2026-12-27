"""Unified Model Router for PsychAI Scientist (Zero Third-Party Dependencies).

Supports:
  1. HTTP APIs: Google Gemini, OpenAI, Anthropic, and all OpenAI-Compatible APIs
     (DeepSeek, DashScope/Qwen, Moonshot/Kimi, Zhipu/GLM, Volcengine/Doubao,
      SiliconFlow, MiniMax, ModelScope, Ollama/vLLM).
  2. Coding CLI Agents (Local or SSH): Claude Code (never passes --bare),
     Codex CLI, OpenCode, Qwen Code, Kimi CLI, ZCode, CodeBuddy, custom CLI.
  3. SSH Remote Open-Weight / GPU Nodes: health probe + command dispatch.
"""
from __future__ import annotations

import json
import os
import shlex
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("PSYCHAI_DATA_DIR", str(ROOT_DIR))).expanduser().resolve()
CONFIG_DIR = DATA_DIR / "config"
SECRETS_FILE = CONFIG_DIR / "secrets.env"
MODELS_FILE = CONFIG_DIR / "models.local.json"


def ensure_config_dir() -> None:
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)


def load_secrets() -> Dict[str, str]:
    secrets: Dict[str, str] = {}
    if not SECRETS_FILE.exists():
        return secrets
    for line in SECRETS_FILE.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        secrets[k.strip()] = v.strip().strip('"').strip("'")
    return secrets


def save_secret(model_id: str, api_key: str) -> None:
    if not api_key or "••••" in api_key or api_key.startswith("["):
        return
    ensure_config_dir()
    secrets = load_secrets()
    secrets[f"KEY_{model_id}"] = api_key.strip()
    lines = ["# PsychAI Scientist Local Secrets (Auto-gitignored — DO NOT SHARE)"]
    for k, v in sorted(secrets.items()):
        lines.append(f'{k}="{v}"')
    SECRETS_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")


def get_secret(model_id: str, provider: str = "") -> str:
    secrets = load_secrets()
    if f"KEY_{model_id}" in secrets:
        return secrets[f"KEY_{model_id}"]
    # Optional environment variable fallback
    env_map = {
        "gemini": "GEMINI_API_KEY",
        "openai": "OPENAI_API_KEY",
        "anthropic": "ANTHROPIC_API_KEY",
        "deepseek": "DEEPSEEK_API_KEY",
        "dashscope": "DASHSCOPE_API_KEY",
        "moonshot": "MOONSHOT_API_KEY",
        "zhipu": "ZHIPUAI_API_KEY",
    }
    env_var = env_map.get(provider, "")
    return os.environ.get(env_var, "") if env_var else ""


def _http_post_json(url: str, payload: Dict[str, Any], headers: Dict[str, str], timeout: int = 90) -> Dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")[:500]
        raise RuntimeError(f"HTTP {e.code}: {body}") from e
    except Exception as e:
        raise RuntimeError(f"連線失敗: {e}") from e


def call_api_model(model: Dict[str, Any], prompt: str, system: str = "", timeout: int = 90) -> str:
    provider = model.get("provider", "openai")
    model_id = model.get("modelId", "gpt-4.1")
    base_url = (model.get("baseUrl") or "").rstrip("/")
    api_key = get_secret(model["id"], provider)

    is_local = provider in ("custom_oai", "ollama", "vllm") or "127.0.0.1" in base_url or "localhost" in base_url
    if not is_local and not api_key:
        raise RuntimeError(f"模型「{model.get('name')}」尚未設定 API Key，請先至 ⚙ 設定填入。")

    if provider == "gemini":
        url = f"{base_url or 'https://generativelanguage.googleapis.com/v1beta'}/models/{model_id}:generateContent?key={api_key}"
        payload: Dict[str, Any] = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        }
        if system:
            payload["systemInstruction"] = {"parts": [{"text": system}]}
        resp = _http_post_json(url, payload, {"Content-Type": "application/json"}, timeout=timeout)
        cands = resp.get("candidates") or []
        if not cands:
            raise RuntimeError(f"Gemini 無回傳內容: {str(resp)[:250]}")
        parts = cands[0].get("content", {}).get("parts", [])
        return "".join(p.get("text", "") for p in parts).strip()

    if provider == "anthropic":
        url = f"{base_url or 'https://api.anthropic.com/v1'}/messages"
        payload = {
            "model": model_id,
            "max_tokens": 2048,
            "messages": [{"role": "user", "content": prompt}],
        }
        if system:
            payload["system"] = system
        headers = {
            "Content-Type": "application/json",
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
        }
        resp = _http_post_json(url, payload, headers, timeout=timeout)
        blocks = resp.get("content") or []
        return "".join(b.get("text", "") for b in blocks if b.get("type") == "text").strip()

    # OpenAI & all OpenAI-Compatible APIs (DeepSeek, DashScope/Qwen, Kimi, Zhipu, Volcengine, SiliconFlow, MiniMax, ModelScope, Ollama)
    url = f"{base_url or 'https://api.openai.com/v1'}/chat/completions"
    messages: List[Dict[str, str]] = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    payload = {"model": model_id, "messages": messages, "temperature": 0.4}
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    resp = _http_post_json(url, payload, headers, timeout=timeout)
    choices = resp.get("choices") or []
    if not choices:
        raise RuntimeError(f"API 無回傳 choices: {str(resp)[:250]}")
    return (choices[0].get("message", {}).get("content") or "").strip()


def _build_ssh_prefix(model: Dict[str, Any], timeout: int = 8, override_host: str = "") -> List[str]:
    host = (override_host or model.get("host") or "").strip()
    if not host:
        raise RuntimeError("尚未填寫 SSH Host / IP 或別名")
    cmd = ["ssh", "-o", "BatchMode=yes", "-o", f"ConnectTimeout={timeout}"]
    port = model.get("port")
    if port and str(port) != "22" and not override_host:
        cmd += ["-p", str(port)]
    key_path = (model.get("keyPath") or "").strip()
    if key_path:
        cmd += ["-i", os.path.expanduser(key_path)]
    user = (model.get("user") or "").strip()
    target = f"{user}@{host}" if (user and "@" not in host and "." in host) else host
    cmd.append(target)
    return cmd


def _pick_reachable_ssh_host(model: Dict[str, Any]) -> str:
    primary = (model.get("host") or "").strip()
    fallback = (model.get("fallbackHost") or "").strip()
    if not fallback:
        return primary
    for h in (primary, fallback):
        if not h:
            continue
        r = subprocess.run(_build_ssh_prefix(model, timeout=4, override_host=h) + ["true"], capture_output=True, text=True)
        if r.returncode == 0:
            return h
    return primary


def call_cli_model(model: Dict[str, Any], prompt: str, system: str = "", timeout: int = 180) -> str:
    cli_tool = model.get("cliTool", "claude_code")
    model_id = (model.get("modelId") or "").strip()
    mode = model.get("mode", "local")
    full_prompt = f"{system}\n\n{prompt}".strip() if system else prompt

    # Build underlying CLI command (CRITICAL: never pass --bare to claude!)
    use_stdin = False
    if cli_tool == "antigravity":
        agy_bin = os.path.expanduser("~/.local/bin/agy")
        if not os.path.exists(agy_bin):
            agy_bin = "agy"
        inner = [agy_bin, "-p", full_prompt, "--output-format", "text", "--effort", "low"]
        if model_id and model_id != "default":
            inner += ["--model", model_id]
    elif cli_tool == "claude_code":
        inner = ["claude", "-p"]
        if model_id and model_id != "default":
            inner += ["--model", model_id]
        use_stdin = True
    elif cli_tool == "codex":
        inner = ["codex", "exec", "--skip-git-repo-check", "--sandbox", "read-only", "-c", "model_reasoning_effort=low", "-c", 'web_search="disabled"']
        if model_id and model_id != "default":
            inner += ["--model", model_id]
        inner.append("-")
        use_stdin = True
        full_prompt = "【重要：請直接以純文字回覆，不要執行任何終端機指令、不要讀取任何檔案。】\n\n" + full_prompt
    elif cli_tool == "qwen_code":
        inner = ["qwen", "-p", full_prompt]
    elif cli_tool == "kimi_cli":
        inner = ["kimi", "-p", full_prompt]
    elif cli_tool == "zcode":
        inner = ["zcode", "run", full_prompt]
    elif cli_tool == "codebuddy":
        inner = ["codebuddy", "-p", full_prompt]
    elif cli_tool == "opencode":
        inner = ["opencode", "run", full_prompt]
    else:
        inner = [cli_tool, full_prompt]

    if mode == "ssh":
        chosen_host = _pick_reachable_ssh_host(model)
        ssh_cmd = _build_ssh_prefix(model, timeout=10, override_host=chosen_host)
        remote_env = 'cd /tmp && export PATH="$HOME/.nvm/versions/node/v24.21.0/bin:$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin:$PATH" OMP_NUM_THREADS=2; '
        remote_shell = remote_env + " ".join(shlex.quote(x) for x in inner)
        cmd = ssh_cmd + [remote_shell]
    else:
        cmd = inner

    proc = subprocess.run(
        cmd,
        input=full_prompt if use_stdin else None,
        capture_output=True,
        text=True,
        timeout=timeout,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip()[:400]
        raise RuntimeError(f"CLI 執行失敗 (code {proc.returncode}): {err}")
    return (proc.stdout or "").strip()


def test_model_connection(model: Dict[str, Any]) -> Tuple[bool, str, str]:
    """Return (ok, latency_or_badge, detail_message)."""
    t0 = time.time()
    mtype = model.get("type", "api")
    try:
        if mtype == "api":
            reply = call_api_model(model, "Reply with exactly: OK", timeout=25)
            ms = int((time.time() - t0) * 1000)
            return True, f"{ms}ms", f"API 回應正常：{reply[:40]}"
        elif mtype == "cli":
            tool_bin = {
                "antigravity": os.path.expanduser("~/.local/bin/agy") if os.path.exists(os.path.expanduser("~/.local/bin/agy")) else "agy",
                "claude_code": "claude",
                "codex": "codex",
                "opencode": "opencode",
                "qwen_code": "qwen",
                "kimi_cli": "kimi",
                "zcode": "zcode",
                "codebuddy": "codebuddy",
            }.get(model.get("cliTool", ""), model.get("cliTool", "claude"))
            if model.get("mode") == "ssh":
                remote_env = 'export PATH="$HOME/.nvm/versions/node/v24.21.0/bin:$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin:$PATH"; '
                cmd = _build_ssh_prefix(model, timeout=6) + [f"{remote_env}{tool_bin} --version"]
            else:
                cmd = [tool_bin, "--version"]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=12, encoding="utf-8", errors="replace")
            if proc.returncode == 0:
                ver = (proc.stdout or proc.stderr).strip().splitlines()[0][:50]
                return True, "CLI Ready", f"版本：{ver}"
            return False, "Error", (proc.stderr or proc.stdout or "找不到 CLI 指令").strip()[:160]
        else:  # ssh node
            chosen_host = _pick_reachable_ssh_host(model)
            cmd = _build_ssh_prefix(model, timeout=6, override_host=chosen_host) + [
                "echo HOST=$(hostname); nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo GPU=UNIFIED_OR_CPU"
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=14, encoding="utf-8", errors="replace")
            if proc.returncode == 0:
                out = " | ".join(l.strip() for l in proc.stdout.splitlines() if l.strip())
                badge = f"SSH OK ({chosen_host})"
                return True, badge, out[:180]
            return False, "SSH Fail", (proc.stderr or "SSH 無法連線").strip()[:160]
    except Exception as e:
        return False, "Error", str(e)[:180]


def call_ssh_llama_model(model: Dict[str, Any], prompt: str, system: str = "", timeout: int = 180) -> str:
    llama_bin = (model.get("llamaBin") or "").strip()
    model_path = (model.get("modelPath") or "").strip()
    ld_path = (model.get("ldLibraryPath") or "").strip()
    if not llama_bin or not model_path:
        raise RuntimeError(f"SSH 模型「{model.get('name')}」缺少 llamaBin 或 modelPath 設定。")
    chosen_host = _pick_reachable_ssh_host(model)
    ssh_cmd = _build_ssh_prefix(model, timeout=10, override_host=chosen_host)
    full_prompt = f"{system}\n\n{prompt}".strip() if system else prompt
    env_part = f"LD_LIBRARY_PATH={shlex.quote(ld_path)} " if ld_path else ""
    remote_cmd = (
        f"TMPF=$(mktemp /tmp/psychai_p_XXXXXX.txt); cat > \"$TMPF\"; "
        f"{env_part}{shlex.quote(llama_bin)} -m {shlex.quote(model_path)} "
        f"-f \"$TMPF\" -n 768 -c 8192 --temp 0.4 --no-display-prompt 2>/dev/null; "
        f"RC=$?; rm -f \"$TMPF\"; exit $RC"
    )
    proc = subprocess.run(
        ssh_cmd + [remote_cmd],
        input=full_prompt,
        capture_output=True,
        text=True,
        timeout=timeout,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip()[:350]
        raise RuntimeError(f"SSH llama-cli 執行失敗 ({chosen_host}, code {proc.returncode}): {err}")
    return (proc.stdout or "").strip()


def invoke_model(model: Dict[str, Any], prompt: str, system: str = "", timeout: int = 180) -> str:
    mtype = model.get("type", "api")
    if mtype == "api":
        return call_api_model(model, prompt, system=system, timeout=timeout)
    if mtype == "cli":
        return call_cli_model(model, prompt, system=system, timeout=timeout)
    if mtype == "ssh" and model.get("llamaBin"):
        return call_ssh_llama_model(model, prompt, system=system, timeout=timeout)
    raise RuntimeError(f"模型類型 {mtype} 尚未配置可執行推論命令。")
