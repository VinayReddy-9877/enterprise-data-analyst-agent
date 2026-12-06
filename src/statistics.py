from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def correlation_matrix(df: pd.DataFrame, method: str = "pearson") -> pd.DataFrame:
    numeric = df.select_dtypes(include=np.number)
    if numeric.shape[1] < 2:
        raise ValueError("At least two numeric columns are required.")
    if method not in {"pearson", "spearman", "kendall"}:
        raise ValueError("method must be pearson, spearman or kendall.")
    return numeric.corr(method=method)


def welch_ttest(group_a, group_b, confidence: float = 0.95) -> dict[str, float | int]:
    a = pd.Series(group_a).dropna().astype(float).to_numpy()
    b = pd.Series(group_b).dropna().astype(float).to_numpy()
    if len(a) < 2 or len(b) < 2:
        raise ValueError("Each group needs at least two non-null observations.")

    t_stat, p_value = stats.ttest_ind(a, b, equal_var=False)
    mean_a, mean_b = float(a.mean()), float(b.mean())
    mean_diff = mean_a - mean_b
    variance_a, variance_b = float(a.var(ddof=1)), float(b.var(ddof=1))
    se = float(np.sqrt(variance_a / len(a) + variance_b / len(b)))
    numerator = (variance_a / len(a) + variance_b / len(b)) ** 2
    denominator = (
        (variance_a / len(a)) ** 2 / (len(a) - 1)
        + (variance_b / len(b)) ** 2 / (len(b) - 1)
    )
    dof = float(numerator / denominator) if denominator else float("inf")
    alpha = 1 - confidence
    critical = float(stats.t.ppf(1 - alpha / 2, dof))
    ci_low, ci_high = mean_diff - critical * se, mean_diff + critical * se

    pooled_sd_den = len(a) + len(b) - 2
    pooled_sd = np.sqrt(((len(a)-1)*variance_a + (len(b)-1)*variance_b) / pooled_sd_den)
    cohens_d = float(mean_diff / pooled_sd) if pooled_sd else 0.0

    return {
        "n_a": int(len(a)), "n_b": int(len(b)),
        "mean_a": mean_a, "mean_b": mean_b, "mean_diff": float(mean_diff),
        "t_stat": float(t_stat), "p_value": float(p_value),
        "ci_low": float(ci_low), "ci_high": float(ci_high),
        "dof": dof, "cohens_d": cohens_d,
    }
