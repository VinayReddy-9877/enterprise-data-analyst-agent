import math
import pytest
from src.experiment_analysis import two_proportion_ztest


def test_lift_direction():
    result = two_proportion_ztest(100, 1000, 130, 1000)
    assert math.isclose(result["absolute_lift"], 0.03, abs_tol=1e-12)


def test_positive_lift_positive_z():
    assert two_proportion_ztest(100,1000,130,1000)["z_stat"] > 0


def test_probability_range():
    p = two_proportion_ztest(100,1000,130,1000)["p_value"]
    assert 0 <= p <= 1


def test_ci_contains_observed_difference():
    result = two_proportion_ztest(100,1000,130,1000)
    assert result["ci_low"] < result["absolute_lift"] < result["ci_high"]


def test_invalid_success_count_raises():
    with pytest.raises(ValueError):
        two_proportion_ztest(101,100,10,100)


def test_invalid_group_size_raises():
    with pytest.raises(ValueError):
        two_proportion_ztest(0,0,10,100)
