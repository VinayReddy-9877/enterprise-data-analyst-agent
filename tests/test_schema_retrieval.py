import pandas as pd
from src.profiler import build_schema_catalog
from src.schema_retrieval import retrieve_schema_context, tokenize


def test_tokenize_lowercases():
    assert "revenue" in tokenize("Total Revenue")


def test_retrieval_finds_revenue_and_region():
    catalog = build_schema_catalog({"orders": pd.DataFrame({"revenue": [10,20], "region": ["S","N"], "id": [1,2]})})
    result = retrieve_schema_context("total revenue by region", catalog)
    assert {"revenue", "region"}.issubset(set(result["column"]))


def test_retrieval_falls_back_when_no_overlap():
    catalog = build_schema_catalog({"orders": pd.DataFrame({"x": [1], "y": [2]})})
    assert not retrieve_schema_context("banana", catalog).empty
