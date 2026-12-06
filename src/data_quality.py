from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class DataQualityReport:
    score: float
    completeness: float
    duplicate_row_pct: float
    constant_column_pct: float
    formula: str


def data_health_score(df: pd.DataFrame) -> DataQualityReport:
    """
    Project-specific transparent score.

    score = 0.60 * completeness
          + 0.25 * (100 - duplicate_row_pct)
          + 0.15 * (100 - constant_column_pct)

    It is a portfolio heuristic, not an industry standard.
    """
    rows, columns = df.shape
    cells = rows * columns
    missing_pct = float(df.isna().sum().sum() / cells * 100) if cells else 0.0
    completeness = 100.0 - missing_pct
    duplicate_pct = float(df.duplicated().mean() * 100) if rows else 0.0
    constant_pct = (
        sum(df[column].nunique(dropna=True) <= 1 for column in df.columns) / columns * 100
        if columns else 0.0
    )
    score = 0.60 * completeness + 0.25 * (100 - duplicate_pct) + 0.15 * (100 - constant_pct)
    return DataQualityReport(
        score=round(max(0.0, min(100.0, score)), 2),
        completeness=round(completeness, 2),
        duplicate_row_pct=round(duplicate_pct, 2),
        constant_column_pct=round(constant_pct, 2),
        formula="0.60×completeness + 0.25×(100-duplicate%) + 0.15×(100-constant-column%)",
    )
