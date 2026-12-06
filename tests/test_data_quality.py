import pandas as pd
from src.data_quality import data_health_score


def test_complete_unique_variable_data_scores_100():
    df = pd.DataFrame({"a": [1,2,3], "b": ["x","y","z"]})
    assert data_health_score(df).score == 100.0


def test_missing_values_reduce_score():
    clean = pd.DataFrame({"a": [1,2], "b": [3,4]})
    dirty = pd.DataFrame({"a": [1,None], "b": [3,4]})
    assert data_health_score(dirty).score < data_health_score(clean).score


def test_duplicates_reduce_score():
    df = pd.DataFrame({"a": [1,1,2], "b": ["x","x","y"]})
    assert data_health_score(df).duplicate_row_pct > 0


def test_constant_columns_are_reported():
    df = pd.DataFrame({"constant": [1,1,1], "variable": [1,2,3]})
    assert data_health_score(df).constant_column_pct == 50.0
