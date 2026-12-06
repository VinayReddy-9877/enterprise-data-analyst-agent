import numpy as np
import pandas as pd
import pytest
from src.forecasting import holt_winters_forecast


def test_forecast_has_requested_periods():
    result = holt_winters_forecast(pd.Series(np.arange(1,25,dtype=float)), periods=4)
    assert len(result) == 4


def test_forecast_interval_contains_point_forecast():
    result = holt_winters_forecast(pd.Series(np.arange(1,25,dtype=float)), periods=3)
    assert (result["lower"] <= result["forecast"]).all() and (result["forecast"] <= result["upper"]).all()


def test_short_history_is_rejected():
    with pytest.raises(ValueError):
        holt_winters_forecast(pd.Series([1,2,3]), periods=2)


def test_seasonal_history_requires_two_cycles():
    with pytest.raises(ValueError):
        holt_winters_forecast(pd.Series(np.arange(20,dtype=float)), periods=2, seasonal_periods=12)
