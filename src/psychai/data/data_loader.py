# Copyright (c) 2026 Ivan Liu.
# Licensed under the GNU Affero General Public License v3.0 (AGPL-3.0).
"""Minimal pickle-backed cache for loading and saving intermediate data objects."""

import pickle


class DataLoader:
    """Serialize data to and from pickle cache files."""

    def save_to_cache(self, data, cache_file):
        """Save data to a pickle cache file."""
        with open(cache_file, "wb") as f:
            pickle.dump(data, f)

    def load_from_cache(self, cache_file):
        """Load data from a pickle cache file."""
        with open(cache_file, "rb") as f:
            return pickle.load(f)
