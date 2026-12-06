from __future__ import annotations

import math
from scipy.stats import norm


def two_proportion_ztest(successes_a: int, n_a: int, successes_b: int, n_b: int, confidence: float = 0.95) -> dict[str, float]:
    """
    Two-sided two-proportion z-test.

    The test statistic uses pooled SE under H0. The confidence interval uses
    the unpooled SE for the observed difference.
    """
    if min(n_a, n_b) <= 0:
        raise ValueError("Group sizes must be positive.")
    if not (0 <= successes_a <= n_a and 0 <= successes_b <= n_b):
        raise ValueError("Successes must be between 0 and n for each group.")

    p_a, p_b = successes_a / n_a, successes_b / n_b
    diff = p_b - p_a
    pooled = (successes_a + successes_b) / (n_a + n_b)
    pooled_se = math.sqrt(pooled * (1 - pooled) * (1 / n_a + 1 / n_b))
    z_stat = diff / pooled_se if pooled_se else 0.0
    p_value = 2 * norm.sf(abs(z_stat)) if pooled_se else 1.0

    unpooled_se = math.sqrt(p_a * (1-p_a) / n_a + p_b * (1-p_b) / n_b)
    z_critical = float(norm.ppf(0.5 + confidence / 2))
    ci_low, ci_high = diff - z_critical * unpooled_se, diff + z_critical * unpooled_se

    return {
        "rate_a": float(p_a), "rate_b": float(p_b),
        "absolute_lift": float(diff),
        "relative_lift": float(diff / p_a) if p_a else float("nan"),
        "pooled_se": float(pooled_se), "unpooled_se": float(unpooled_se),
        "z_stat": float(z_stat), "p_value": float(p_value),
        "ci_low": float(ci_low), "ci_high": float(ci_high),
    }
