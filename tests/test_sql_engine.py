import pytest
pytest.importorskip("duckdb")
pytest.importorskip("sqlglot")
import pandas as pd
from src.sql_engine import DuckDBEngine, UnsafeSQLError, validate_read_only_sql

@pytest.fixture
def engine():
    value = DuckDBEngine()
    value.register_tables({"sales": pd.DataFrame({"region": ["S","N"], "revenue": [10,20]})})
    yield value
    value.close()

@pytest.mark.parametrize("sql", [
    "DROP TABLE sales",
    "DELETE FROM sales",
    "UPDATE sales SET revenue=0",
    "CREATE TABLE x AS SELECT * FROM sales",
    "COPY sales TO 'out.csv'",
    "ATTACH 'other.db' AS other",
    "SELECT * FROM read_csv_auto('/tmp/x.csv')",
    "SELECT * FROM read_parquet('/tmp/x.parquet')",
    "SELECT 1; SELECT 2",
])
def test_blocked_sql(sql):
    with pytest.raises(UnsafeSQLError):
        validate_read_only_sql(sql, {"sales"})


def test_unknown_table_blocked():
    with pytest.raises(UnsafeSQLError):
        validate_read_only_sql("SELECT * FROM secret", {"sales"})


def test_select_executes(engine):
    result = engine.execute("SELECT SUM(revenue) AS total FROM sales")
    assert result.loc[0, "total"] == 30


def test_cte_executes(engine):
    result = engine.execute("WITH x AS (SELECT region, SUM(revenue) revenue FROM sales GROUP BY 1) SELECT * FROM x ORDER BY revenue DESC")
    assert result.iloc[0]["revenue"] == 20
