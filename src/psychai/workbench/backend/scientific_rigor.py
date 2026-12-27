"""Thin re-export shim delegating rigor & falsification to `psychai.rigor.falsification`."""

from psychai.rigor.falsification import (
    ScientificRigorEvaluator,
    run_negative_control_experiment,
    synthesize_knowledge_state,
)

__all__ = ["ScientificRigorEvaluator", "run_negative_control_experiment", "synthesize_knowledge_state"]
