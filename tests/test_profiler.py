import pandas as pd
from src.profiler import table_profile, column_profile, build_schema_catalog


def test_table_profile_counts_rows_and_columns():
    result = table_profile(pd.DataFrame({"a": [1,2], "b": [3,4]}))
    assert result["rows"] == 2 and result["columns"] == 2


def test_table_profile_missing_pct():
    result = table_profile(pd.DataFrame({"a": [1,None]}))
    assert result["missing_pct"] == 50.0


def test_column_profile_cardinality():
    result = column_profile(pd.DataFrame({"x": [1,1,2]}))
    assert result.loc[0, "cardinality"] == 2


def test_schema_catalog_adds_table_name():
    result = build_schema_catalog({"sales": pd.DataFrame({"revenue": [1,2]})})
    assert result.loc[0, "table"] == "sales"
