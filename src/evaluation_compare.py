"""Compare benchmark results by values, not SQL aliases or row order."""
import numpy as np
import pandas as pd


def compare_results(actual, expected):
    if actual.shape != expected.shape or expected.shape[1] not in (1, 2):
        return False
    # The suite contains one metric and, optionally, one grouping key.
    # Try either projection order for grouped results, without accepting extra columns.
    for positions in ([0],) if expected.shape[1] == 1 else ([0, 1], [1, 0]):
        candidate = actual.iloc[:, positions].copy()
        candidate.columns = expected.columns
        reference = expected.copy()
        if expected.shape[1] == 2:
            key = expected.columns[0]
            if candidate[key].duplicated().any() or reference[key].duplicated().any():
                continue
            candidate = candidate.sort_values(key, key=lambda s: s.astype('string'), na_position='last')
            reference = reference.sort_values(key, key=lambda s: s.astype('string'), na_position='last')
            a = candidate[key].astype('string').reset_index(drop=True)
            b = reference[key].astype('string').reset_index(drop=True)
            if not a.equals(b):
                continue
        try:
            a = pd.to_numeric(candidate['value'], errors='raise').to_numpy(dtype=float, na_value=np.nan)
            b = pd.to_numeric(reference['value'], errors='raise').to_numpy(dtype=float, na_value=np.nan)
        except (TypeError, ValueError, OverflowError):
            continue
        if np.allclose(a, b, rtol=1e-8, atol=1e-6, equal_nan=True):
            return True
    return False
