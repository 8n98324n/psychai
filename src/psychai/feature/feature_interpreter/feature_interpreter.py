# Copyright (c) 2026 Ivan Liu.
# Licensed under the GNU Affero General Public License v3.0 (AGPL-3.0).
"""Feature interpreters that turn numeric features into text descriptions, plus a builder that
constructs interpreter classes from threshold criteria.
"""
from abc import ABC, abstractmethod
from typing import List, Tuple, Any, Callable, Type, Optional
import operator
import math
import numpy as np


class IFeatureInterpreter(ABC):
    """Interface for turning a dictionary of numeric features into a text description.

    Implementations receive features through feature_upload() and return the
    rendered description from get_text_output().
    """

    @abstractmethod
    def feature_upload(self, features: dict) -> None:
        """Accept the feature dictionary to be interpreted."""
        pass

    @abstractmethod
    def get_text_output(self) -> str:
        """Return the text description of the most recently uploaded features."""
        pass


_COMPARATORS = {
    ">": operator.gt,
    "<": operator.lt,
    ">=": operator.ge,
    "<=": operator.le,
    "==": operator.eq,
    "!=": operator.ne,
    # Member operation: Note that the parameter order for lambda is (a, b) -> a in b
    "in": lambda a, b: a in b,
    "not in": lambda a, b: a not in b,
}


def _safe_is_number(x: Any) -> bool:
    """
    Determine whether x is a numeric value usable for numeric comparison (excluding None and NaN).
    Returning True means it can be safely converted to float for numeric comparison.
    """
    try:
        if x is None:
            return False
        val = float(x)
        return not math.isnan(val)
    except Exception:
        return False


def _find_feature_value(features: dict, feature_name: str) -> Optional[Any]:
    """
    Look up the value corresponding to feature_name in the features dict:
    - Prefer an exact key match
    - If there is no exact match, find the first key containing feature_name as a substring:
        * Prefer a suffix match (key.endswith(feature_name))
        * If there are still multiple matches, choose by ascending key length (shorter is preferred)
    Return None if not found.
    """
    # Exact match
    if feature_name in features:
        return features[feature_name]

    # Substring matching: filter out all keys containing feature_name
    candidates = [k for k in features.keys() if feature_name and feature_name in k]
    if not candidates:
        return None

    candidates.sort(key=lambda k: (not k.endswith(feature_name), len(k)))
    return features[candidates[0]]


class InterpreterBuilder:
    """
    Factory for dynamically building the Interpreter class.
    """

    @staticmethod
    def build_interpreter_from_criteria_list(
        criteria_list: List[Tuple[str, str, Any, str]], class_name: str = "DynamicInterpreter"
    ) -> IFeatureInterpreter:
        """
        Dynamically build and return a new Interpreter instance based on criteria_list.

        Parameters:
          - criteria_list: each item is (feature_name, comparator, threshold, interpretation)
          - class_name: name of the generated class (optional)

        Returns:
          - a new Interpreter instance
        """
        cls = InterpreterBuilder().build_interpreter_class(criteria_list, class_name=class_name)
        return cls()

    def build_interpreter_class(
        self, criteria_list: List[Tuple[str, str, Any, str]], class_name: str = "DynamicInterpreter", df=None
    ) -> Type[IFeatureInterpreter]:
        """
        Dynamically build the Interpreter class (inheriting from IFeatureInterpreter).

        threshold supports three forms:
        1) numeric (int / float / np.number) → used directly (original behavior)
        2) quantile string: "q1" / "median" / "q3" → computed from df[feature]
        3) any other object (string, list, set, etc.) → passed through as-is (e.g. in / not in)

        Parameters:
        - criteria_list: (feature_name, comparator, threshold, interpretation)
        - class_name: name of the generated class
        - df: pandas DataFrame (only needed when using q1/median/q3)

        Returns:
        - the Interpreter class (not instantiated)
        """

        QUANTILE_MAP = {
            "q1": 0.25,
            "median": 0.50,
            "q3": 0.75,
        }

        # Compile criteria (parsing threshold)
        compiled_criteria: List[Tuple[str, str, Callable[[Any, Any], bool], Any, str]] = []

        for feat, comp, thr, interp in criteria_list:
            if comp not in _COMPARATORS:
                raise ValueError(f"Unsupported comparator: {comp}")

            comp_fn = _COMPARATORS[comp]

            # Case 1: Numeric threshold (keep as is)
            if _safe_is_number(thr):
                resolved_thr = thr

            # Case 2: Quantile strings
            elif isinstance(thr, str) and thr.lower() in QUANTILE_MAP:
                if df is None:
                    raise ValueError(f"Threshold '{thr}' requires df, but df is None (feature='{feat}').")
                if feat not in df.columns:
                    raise ValueError(f"Feature '{feat}' not found in df; cannot compute '{thr}'.")

                series = df[feat]
                if not np.issubdtype(series.dtype, np.number):
                    raise ValueError(f"Feature '{feat}' must be numeric to use threshold '{thr}'.")

                q = QUANTILE_MAP[thr.lower()]
                resolved_thr = float(series.quantile(q))

            # Case 3: Other thresholds (string / list / set / object)
            else:
                resolved_thr = thr

            compiled_criteria.append((feat, comp, comp_fn, resolved_thr, interp))

        # Dynamic class definition
        class_attrs = {}

        def __init__(self) -> None:
            self.features: Optional[dict] = None

        def feature_upload(self, features: dict) -> None:
            self.features = features

        def get_text_output(self) -> str:
            if not isinstance(self.features, dict):
                return "No useful feature."

            results: List[str] = []

            for feat_name, comp_str, comp_fn, thr, interp_text in compiled_criteria:
                val = _find_feature_value(self.features, feat_name)
                if val is None:
                    continue

                try:
                    if comp_str in ("in", "not in"):
                        matched = comp_fn(val, thr)
                    else:
                        if _safe_is_number(val) and _safe_is_number(thr):
                            matched = comp_fn(float(val), float(thr))
                        else:
                            matched = comp_fn(val, thr)

                    if matched:
                        results.append(interp_text)

                except Exception:
                    continue

            if not results:
                return "No useful feature."

            return "；".join(results)

        def upload_and_get_text_output(self, features: dict) -> str:
            self.feature_upload(features)
            return self.get_text_output()

        class_attrs["__init__"] = __init__
        class_attrs["feature_upload"] = feature_upload
        class_attrs["get_text_output"] = get_text_output
        class_attrs["upload_and_get_text_output"] = upload_and_get_text_output

        DynamicClass = type(class_name, (IFeatureInterpreter,), class_attrs)
        return DynamicClass

    # Dynamic class attribute dictionary
