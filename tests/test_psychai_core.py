# Copyright (c) 2026 Ivan Liu.
# Licensed under the GNU Affero General Public License v3.0 (AGPL-3.0).
"""Core smoke and unit tests for the reorganized psychai library."""

from __future__ import annotations

import importlib
from pathlib import Path

import pytest


CORE_MODULES = [
    "psychai",
    "psychai.i18n",
    "psychai.utils.model_cache",
    "psychai.data.data_loader",
    "psychai.data.df_helper",
    "psychai.data.exp_data_loader",
    "psychai.data.exp_df_helper",
    "psychai.data.data_preparation.data_preparation_helper",
    "psychai.data.data_preparation.preprocessing",
    "psychai.data.data_preparation.preprocess_analyzers",
    "psychai.document",
    "psychai.document.pdf_layout_extractor",
    "psychai.feature.feature_extractor.feature_extractor",
    "psychai.feature.feature_engineering.feature_engineering_helper",
    "psychai.feature.feature_interpreter.feature_interpreter",
    "psychai.feature.modality_analyzer",
    "psychai.feature.biosignal_analyzers",
    "psychai.llm",
    "psychai.llm.llm_analyzers",
    "psychai.llm.client.llm_model",
    "psychai.machine_learning.ml_analyzers",
    "psychai.machine_learning.classification.classifier",
    "psychai.machine_learning.classification.classification_supervise_learning",
    "psychai.machine_learning.regression.regression_supervise_learning",
    "psychai.multimodal",
    "psychai.multimodal.fuser",
    "psychai.psychometrics",
    "psychai.psychometrics.psych_analyzers",
    "psychai.publishing",
    "psychai.publishing.presubmission",
    "psychai.rigor",
    "psychai.rigor.falsification",
    "psychai.statistics.stats_analyzers",
    "psychai.unimodal",
    "psychai.unimodal.analyzers",
    "psychai.visualization.figure_engine",
]


@pytest.mark.parametrize("module_name", CORE_MODULES)
def test_core_module_imports(module_name: str) -> None:
    """Every core module must import cleanly without optional GPU/cloud dependencies."""
    mod = importlib.import_module(module_name)
    assert mod is not None


def test_package_version_and_oop_facades() -> None:
    """Verify package version and new strict-OOP facade classes."""
    import psychai
    from psychai.document import PdfLayoutExtractor
    from psychai.i18n import LocalizationManager
    from psychai.multimodal import MultimodalFuser
    from psychai.publishing import PresubmissionAuditor
    from psychai.rigor import ScientificRigorEvaluator
    from psychai.utils import ModelCacheManager

    assert psychai.__version__ == "0.2.0"
    assert LocalizationManager.normalize("zh-cn") == "zh-CN"
    assert LocalizationManager.normalize("zh-tw") == "zh-TW"
    assert LocalizationManager.normalize("en") == "en"
    assert MultimodalFuser(lang="en").lang == "en"
    assert PdfLayoutExtractor().lang == "zh-TW"
    venues_info = PresubmissionAuditor.list_venues()
    assert isinstance(venues_info, dict) and venues_info.get("ok") is True
    assert hasattr(ScientificRigorEvaluator, "run_negative_control")
    assert len(ModelCacheManager.get_search_dirs()) >= 2


def test_interpreter_builder_bugfix() -> None:
    """Verify InterpreterBuilder.build_interpreter_from_criteria_list works (used by llm_pet_therapy)."""
    from psychai.feature.feature_interpreter.feature_interpreter import InterpreterBuilder

    interp = InterpreterBuilder.build_interpreter_from_criteria_list(
        [("hrv_rmssd", ">", 40.0, "High parasympathetic activity")],
        class_name="HrvInterpreter",
    )
    interp.feature_upload({"hrv_rmssd": 55.0})
    out = interp.get_text_output()
    assert isinstance(out, str)
    assert "High parasympathetic activity" in out


def test_model_cache_finds_local_weights_if_present() -> None:
    """Verify ModelCacheManager resolves repo-local gitignored models/ directory."""
    from psychai.utils.model_cache import ModelCacheManager

    dirs = ModelCacheManager.get_search_dirs()
    assert any(d.name == "models" for d in dirs)
    repo_models = Path(__file__).resolve().parents[1] / "models"
    if (repo_models / "face_landmarker.task").exists():
        found = ModelCacheManager.find_file("face_landmarker.task")
        assert found is not None and found.name == "face_landmarker.task"


def test_unimodal_text_popl_lexicon() -> None:
    """Verify synced TextSemanticAnalyzer includes the 10-dimension POPL-v1 lexicon."""
    from psychai.unimodal import TextSemanticAnalyzer

    assert hasattr(TextSemanticAnalyzer, "POPL_LEXICON")
    assert len(TextSemanticAnalyzer.POPL_LEXICON) == 10
