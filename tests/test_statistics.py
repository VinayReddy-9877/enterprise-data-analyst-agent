import math
import pandas as pd
import pytest
from src.statistics import correlation_matrix, welch_ttest


def test_pearson_perfect_positive():
    df = pd.DataFrame({"x": [1,2,3], "y": [2,4,6]})
    assert math.isclose(correlation_matrix(df).loc["x","y"], 1.0, rel_tol=1e-9)


def test_correlation_requires_two_numeric_columns():
    with pytest.raises(ValueError):
        correlation_matrix(pd.DataFrame({"x": [1,2], "label": ["a","b"]}))


def test_invalid_correlation_method():
    with pytest.raises(ValueError):
        correlation_matrix(pd.DataFrame({"x": [1,2], "y": [2,3]}), "bad")


def test_welch_detects_large_difference():
    result = welch_ttest([1,1,2,2,1], [8,9,10,9,8])
    assert result["p_value"] < 0.01 and result["mean_diff"] < 0


def test_welch_ci_contains_difference():
    result = welch_ttest([1,2,3,4], [2,3,4,5])
    assert result["ci_low"] < result["mean_diff"] < result["ci_high"]


def test_welch_requires_two_per_group():
    with pytest.raises(ValueError):
        welch_ttest([1], [1,2])
