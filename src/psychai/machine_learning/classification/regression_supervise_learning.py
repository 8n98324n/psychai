# Copyright (c) 2026 Ivan Liu.
# Licensed under the GNU Affero General Public License v3.0 (AGPL-3.0).
"""Backward-compatible re-export; moved to psychai.machine_learning.regression."""

from psychai.machine_learning.regression.regression_supervise_learning import (
    RegressionSupervisedLearning,
    regression_supervised_learning,
)

__all__ = ["RegressionSupervisedLearning", "regression_supervised_learning"]
