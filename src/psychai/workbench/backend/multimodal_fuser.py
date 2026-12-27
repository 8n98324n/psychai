"""Thin re-export shim delegating multimodal fusion to `psychai.multimodal.fuser`."""

from psychai.multimodal.fuser import (
    MODALITY_LABELS,
    STRATEGY_LABELS,
    MultimodalFuser,
    run_multimodal_fusion,
)

__all__ = ["MODALITY_LABELS", "STRATEGY_LABELS", "MultimodalFuser", "run_multimodal_fusion"]
