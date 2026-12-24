# Copyright (c) 2026 Ivan Liu.
# Licensed under the GNU Affero General Public License v3.0 (AGPL-3.0).
"""Feature-extractor interface: implementations provide set_configs() and get_features()."""
from abc import ABC


class IFeatureExtractor(ABC):
    """Interface for modality-specific feature extractors.

    Subclasses override set_configs() to receive their configuration and
    get_features() to return the extracted features. The methods are declared
    here without behaviour; they are not marked abstract, so a subclass that
    omits one inherits a no-op.
    """

    def __init__(self):
        pass

    def set_configs(self, settings: dict):
        """Apply extraction settings from a dictionary."""
        pass

    def get_features(self):
        """Return the extracted features."""
        pass
