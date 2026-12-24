# Copyright (c) 2026 Ivan Liu.
# Licensed under the GNU Affero General Public License v3.0 (AGPL-3.0).
"""Centralized model weight cache and path resolver for vision and biosignal analyzers."""

from __future__ import annotations

import os
import urllib.request
from pathlib import Path
from typing import List, Optional


class ModelCacheManager:
    """Resolve and optionally download external model weights outside version control.

    Search order:
        1. ``PSYCHAI_MODELS_DIR`` environment variable (if set).
        2. Repository-local ``<repo_root>/models/`` directory (gitignored).
        3. User cache directory ``~/.cache/psychai/models/``.
    """

    ENV_VAR = "PSYCHAI_MODELS_DIR"

    @classmethod
    def get_search_dirs(cls, subdir: Optional[str] = None) -> List[Path]:
        """Return candidate model cache directories in priority order."""
        candidates: List[Path] = []
        env_dir = os.environ.get(cls.ENV_VAR, "").strip()
        if env_dir:
            candidates.append(Path(env_dir))

        # src/psychai/utils/model_cache.py -> repo_root/models
        repo_models = Path(__file__).resolve().parents[3] / "models"
        candidates.append(repo_models)

        user_cache = Path.home() / ".cache" / "psychai" / "models"
        candidates.append(user_cache)

        if subdir:
            return [base / subdir for base in candidates]
        return candidates

    @classmethod
    def find_file(cls, filename: str, subdir: Optional[str] = None) -> Optional[Path]:
        """Locate an existing model file across candidate cache directories."""
        for directory in cls.get_search_dirs(subdir=subdir):
            candidate = directory / filename
            if candidate.is_file():
                return candidate
        return None

    @classmethod
    def ensure_file(
        cls,
        filename: str,
        download_url: Optional[str] = None,
        subdir: Optional[str] = None,
    ) -> Path:
        """Return an existing model file path or download it into the preferred cache directory."""
        existing = cls.find_file(filename, subdir=subdir)
        if existing is not None:
            return existing

        target_dirs = cls.get_search_dirs(subdir=subdir)
        # Prefer repo-local models/ if repo root exists, otherwise ~/.cache/psychai/models
        target_dir = target_dirs[0]
        target_dir.mkdir(parents=True, exist_ok=True)
        target_path = target_dir / filename

        if download_url:
            urllib.request.urlretrieve(download_url, str(target_path))
            return target_path

        raise FileNotFoundError(
            f"Model file '{filename}' not found in {[str(d) for d in target_dirs]}. "
            f"Set {cls.ENV_VAR} or place the model file under {target_dir}."
        )


__all__ = ["ModelCacheManager"]
