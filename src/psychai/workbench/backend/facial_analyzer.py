"""Thin compatibility shim: all reusable facial analysis code lives in the `psychai` library."""
from psychai.feature.modality_analyzer import BaseModalityAnalyzer
from psychai.facial_expression.feature_extractor.mediapipe_extractor import (
    MediaPipeFacialAnalyzer as FacialExpressionAnalyzer,
)

__all__ = ["BaseModalityAnalyzer", "FacialExpressionAnalyzer"]
