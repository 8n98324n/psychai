# Copyright (c) 2026 Ivan Liu.
# Licensed under the GNU Affero General Public License v3.0 (AGPL-3.0).
"""Scientific rigor, permutation negative controls, and knowledge-state synthesis."""

from psychai.rigor.falsification import (
    ScientificRigorEvaluator,
    run_negative_control_experiment,
    synthesize_knowledge_state,
)

__all__ = [
    "ScientificRigorEvaluator",
    "run_negative_control_experiment",
    "synthesize_knowledge_state",
]
