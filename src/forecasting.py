from __future__ import annotations

import pandas as pd
from scipy.stats import norm
from statsmodels.tsa.holtwinters import ExponentialSmoothing


def holt_winters_forecast(
    series: pd.Series,
    periods: int = 6,
    seasonal_periods: int | None = None,
    confidence: float = 0.95,
) -> pd.DataFrame:
    """Holt-Winters forecast with an explicitly approximate residual-standard-deviation band."""
    if periods <= 0:
        raise ValueError("periods must be positive.")
    values = pd.Series(series).dropna().astype(float)
    minimum = max(8, 2 * seasonal_periods if seasonal_periods else 8)
    if len(values) < minimum:
        raise ValueError(f"Need at least {minimum} observations; received {len(values)}.")

    seasonal = seasonal_periods is not None and seasonal_periods >= 2
    fit = ExponentialSmoothing(
        values,
        trend="add",
        seasonal="add" if seasonal else None,
        seasonal_periods=seasonal_periods if seasonal else None,
        initialization_method="estimated",
    ).fit(optimized=True)

    forecast = fit.forecast(periods).astype(float)
    residual_std = float((values - fit.fittedvalues).std(ddof=1))
    z = float(norm.ppf(0.5 + confidence / 2))
    return pd.DataFrame({
        "forecast": forecast,
        "lower": forecast - z * residual_std,
        "upper": forecast + z * residual_std,
    })
