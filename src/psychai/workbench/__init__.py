# Copyright (c) 2026 Ivan Liu.
# Licensed under the GNU Affero General Public License v3.0 (AGPL-3.0).
"""Shared PsychAI Workbench Core & UI Component Library (`psychai.workbench`).

Both `PsychAI Scientist` and `PsychAI RA` (and any future PsychAI desktop/web
applications) import `PsychAIWorkbenchApp` and `WorkbenchConfig` from this
shared package, supplying their own UI shell (`ui/index.html`, custom CSS) and
modular stage `profile.json` with zero code duplication.
"""

from __future__ import annotations

import os
import threading
import time
import webbrowser
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


def get_shared_ui_dir() -> Path:
    """Return the absolute path to the shared UI component library."""
    return (Path(__file__).resolve().parent / "ui").resolve()


def get_shared_resources_dir() -> Path:
    """Return the absolute path to shared workbench resources."""
    return (Path(__file__).resolve().parent / "resources").resolve()


@dataclass
class WorkbenchConfig:
    """Configuration for booting any PsychAI application on the shared core."""

    app_name: str = "PsychAI Scientist"
    profile_id: str = "psychai_scientist"
    profile_file: Optional[Path] = None
    app_root: Optional[Path] = None
    app_ui_dir: Optional[Path] = None
    data_dir: Optional[Path] = None
    host: str = "127.0.0.1"
    port: int = 8767
    auto_reload: bool = True


class PsychAIWorkbenchApp:
    """Object-oriented shared workbench server imported by PsychAI Scientist & PsychAI RA."""

    def __init__(self, config: WorkbenchConfig) -> None:
        self.config = config

    def _apply_env(self) -> None:
        cfg = self.config
        os.environ.setdefault("PSYCHAI_HOST", cfg.host)
        os.environ.setdefault("PSYCHAI_PORT", str(cfg.port))
        os.environ["PSYCHAI_APP_PROFILE"] = cfg.profile_id
        if cfg.profile_file is not None:
            os.environ["PSYCHAI_PROFILE_FILE"] = str(Path(cfg.profile_file).expanduser().resolve())
        if cfg.app_root is not None:
            os.environ["PSYCHAI_APP_ROOT"] = str(Path(cfg.app_root).expanduser().resolve())
        if cfg.app_ui_dir is not None:
            os.environ["PSYCHAI_APP_UI_DIR"] = str(Path(cfg.app_ui_dir).expanduser().resolve())
        if cfg.data_dir is not None:
            os.environ.setdefault("PSYCHAI_DATA_DIR", str(Path(cfg.data_dir).expanduser().resolve()))
        if not cfg.auto_reload:
            os.environ["PSYCHAI_AUTO_RELOAD"] = "0"

    def run(self, open_browser: bool = False, url_query: str = "") -> None:
        """Apply configuration, import the shared server core, and serve forever."""
        self._apply_env()
        host = os.environ.get("PSYCHAI_HOST", self.config.host)
        port = int(os.environ.get("PSYCHAI_PORT", str(self.config.port)))
        if open_browser:
            url = f"http://{host}:{port}/{url_query}"

            def _open() -> None:
                time.sleep(1.5)
                webbrowser.open(url)

            threading.Thread(target=_open, daemon=True).start()

        from psychai.workbench.backend import server as _wb_server

        _wb_server.main(app_name=self.config.app_name)


__all__ = [
    "WorkbenchConfig",
    "PsychAIWorkbenchApp",
    "get_shared_ui_dir",
    "get_shared_resources_dir",
]
