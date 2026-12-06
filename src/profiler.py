from __future__ import annotations

import numpy as np
import pandas as pd


def table_profile(df: pd.DataFrame) -> dict[str, float | int]:
    rows, columns = df.shape
    cells = rows * columns
    missing = int(df.isna().sum().sum())
    duplicates = int(df.duplicated().sum()) if rows else 0

    return {
        "rows": int(rows),
        "columns": int(columns),
        "missing_cells": missing,
        "missing_pct": round(missing / cells * 100, 4) if cells else 0.0,
        "duplicate_rows": duplicates,
        "duplicate_pct": round(duplicates / rows * 100, 4) if rows else 0.0,
    }


def _is_continuous_numeric(series: pd.Series) -> bool:
    """
    Return True only for numeric columns that are suitable for IQR analysis.

    Boolean columns are intentionally excluded because True/False quartiles
    are not meaningful for an IQR outlier calculation.
    """
    return (
        pd.api.types.is_numeric_dtype(series)
        and not pd.api.types.is_bool_dtype(series)
    )


def _iqr_outlier_pct(series: pd.Series) -> float:
    """
    Percentage of non-null numeric values outside the standard 1.5×IQR fences.
    """
    if pd.api.types.is_bool_dtype(series):
        return 0.0

    values = pd.to_numeric(series, errors="coerce").dropna()

    if len(values) < 4:
        return 0.0

    # Explicit float conversion prevents dtype-specific arithmetic problems.
    values = values.astype(float)

    q1, q3 = values.quantile([0.25, 0.75])
    iqr = float(q3 - q1)

    if not np.isfinite(iqr) or iqr == 0:
        return 0.0

    low = float(q1 - 1.5 * iqr)
    high = float(q3 + 1.5 * iqr)

    return float(((values < low) | (values > high)).mean() * 100)


def column_profile(df: pd.DataFrame) -> pd.DataFrame:
    records = []
    denominator = max(len(df), 1)

    for column in df.columns:
        series = df[column]
        continuous_numeric = _is_continuous_numeric(series)
        non_null = series.dropna()

        records.append(
            {
                "column": column,
                "dtype": str(series.dtype),
                "non_null": int(series.notna().sum()),
                "missing": int(series.isna().sum()),
                "missing_pct": round(float(series.isna().mean() * 100), 4),
                "cardinality": int(series.nunique(dropna=True)),
                "unique_pct": round(
                    float(series.nunique(dropna=True) / denominator * 100),
                    4,
                ),
                "iqr_outlier_pct": (
                    round(_iqr_outlier_pct(series), 4)
                    if continuous_numeric
                    else None
                ),
                "sample_values": " | ".join(
                    str(value)[:60]
                    for value in non_null.head(3).tolist()
                ),
            }
        )

    return pd.DataFrame(records)


def build_schema_catalog(
    tables: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    records = []

    for table, frame in tables.items():
        for row in column_profile(frame).to_dict("records"):
            row["table"] = table
            records.append(row)

    if not records:
        return pd.DataFrame(
            columns=[
                "table",
                "column",
                "dtype",
                "missing_pct",
                "cardinality",
                "sample_values",
            ]
        )

    result = pd.DataFrame(records)

    return result[
        [
            "table",
            "column",
            "dtype",
            "non_null",
            "missing",
            "missing_pct",
            "cardinality",
            "unique_pct",
            "iqr_outlier_pct",
            "sample_values",
        ]
    ]


