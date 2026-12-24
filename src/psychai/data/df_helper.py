# Copyright (c) 2026 Ivan Liu.
# Licensed under the GNU Affero General Public License v3.0 (AGPL-3.0).
"""DataFrame helper for concatenating tables on shared key columns."""
import pandas as pd
from typing import Sequence, Optional, List


class DataFrameHelper:
    """Merge multiple dataframes into a single wide dataframe by matching on specified key columns, collapsing duplicate key rows to their first occurrence and handling column name conflicts with incremental suffixes."""

    def __init__(self):
        pass

    @staticmethod
    def concat_dataframes_by_keys(
        dfs: List[pd.DataFrame],
        keys: Sequence[str] = ("user_id", "Group"),
        how: str = "outer",
        collapse_duplicates: bool = True,
    ) -> pd.DataFrame:
        """
        Merge a list of dataframes into one wide dataframe by matching on `keys`.
        - Uses iterative pd.merge with an incremental suffix for conflicting non-key columns.
        - If a dataframe has multiple rows per key, it will be reduced to the first row
        for that key (can be changed to other aggregation logic if desired).
        """
        if not isinstance(dfs, (list, tuple)):
            raise ValueError("dfs must be a list of pandas DataFrame objects")

        base: Optional[pd.DataFrame] = None

        for i, df in enumerate(dfs):
            if not isinstance(df, pd.DataFrame):
                df = pd.DataFrame(df)

            df_copy = df.copy()

            # Ensure the merge keys exist (try tolerant name matching)
            missing_keys = [k for k in keys if k not in df_copy.columns]
            if missing_keys:
                for k in missing_keys:
                    low_k = k.lower()
                    if low_k in df_copy.columns:
                        df_copy = df_copy.rename(columns={low_k: k})
                missing_keys = [k for k in keys if k not in df_copy.columns]

            if missing_keys:
                raise KeyError(f"DataFrame #{i} is missing keys: {missing_keys}")

            # If there are multiple rows per key, collapse to first appearance
            if collapse_duplicates:
                df_copy = df_copy.groupby(list(keys), dropna=False, as_index=False).first()

            # First dataframe becomes the base
            if base is None:
                base = df_copy
            else:
                # use a suffix for the incoming df to avoid overwriting columns
                suffix = f"_df{i}"
                base = base.merge(df_copy, on=list(keys), how=how, suffixes=("", suffix))

        if base is None:
            return pd.DataFrame()  # no input

        key_list = [c for c in keys if c in base.columns]
        other_cols = [c for c in base.columns if c not in key_list]
        base = base[key_list + other_cols]

        return base
