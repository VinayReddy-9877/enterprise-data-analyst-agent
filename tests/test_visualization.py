import pandas as pd
import pytest
from src.visualization import auto_chart


def test_auto_chart_category_numeric():
    fig = auto_chart(pd.DataFrame({"region": ["S","N"], "revenue": [10,20]}))
    assert fig is not None


def test_auto_chart_two_numeric():
    fig = auto_chart(pd.DataFrame({"x": [1,2], "y": [3,4]}))
    assert fig is not None


def test_auto_chart_empty_raises():
    with pytest.raises(ValueError):
        auto_chart(pd.DataFrame())
