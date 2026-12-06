from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping
from threading import Timer

import duckdb
import pandas as pd
import sqlglot
from sqlglot import exp
from sqlglot.optimizer.scope import traverse_scope


class UnsafeSQLError(ValueError):
    """Raised when a query violates the application's read-only policy."""


BLOCKED_NODE_KEYS = {
    "alter", "attach", "command", "commit", "copy", "create", "delete", "detach",
    "drop", "grant", "insert", "load", "merge", "pragma", "revoke", "rollback",
    "set", "transaction", "truncate", "update", "use", "into", "lock",
}

BLOCKED_FUNCTIONS = {
    "csv_scan", "glob", "httpfs", "iceberg_scan", "json_scan", "mysql_scan",
    "parquet_scan", "postgres_scan", "read_blob", "read_csv", "read_csv_auto",
    "read_json", "read_json_auto", "read_ndjson", "read_parquet", "sqlite_scan",
}


@dataclass(frozen=True)
class ValidationResult:
    normalized_sql: str
    referenced_tables: tuple[str, ...]


def _node_key(node: exp.Expression) -> str:
    return str(getattr(node, "key", node.__class__.__name__)).lower()


ANALYTIC_FUNCTIONS = {
    "count", "sum", "avg", "min", "max", "round", "coalesce", "nullif",
    "abs", "cast", "date_trunc", "extract", "lower", "upper", "length",
    "substring", "trim", "ceil", "ceiling", "floor", "stddev", "stddev_pop",
    "stddev_samp", "variance", "var_pop", "var_samp", "row_number", "rank",
    "dense_rank", "lag", "lead", "first_value", "last_value", "case", "if",
    "and", "or", "not", "between", "exists", "greatest", "least", "concat",
}


def validate_read_only_sql(sql: str, allowed_tables: set[str] | None = None,
                           dialect: str = "duckdb", restricted_functions: bool = False) -> ValidationResult:
    """Parse and enforce a single-statement, read-only, registered-table SQL policy."""
    if not sql or not sql.strip():
        raise UnsafeSQLError("SQL cannot be empty.")

    try:
        statements = sqlglot.parse(sql, read=dialect)
    except Exception as exc:
        raise UnsafeSQLError(f"SQL could not be parsed safely: {exc}") from exc

    if len(statements) != 1:
        raise UnsafeSQLError("Only one SQL statement is allowed per execution.")

    tree = statements[0]
    if not isinstance(tree, exp.Query):
        raise UnsafeSQLError("Only SELECT queries and read-only CTEs are allowed.")

    for table in tree.find_all(exp.Table):
        if not isinstance(table.this, exp.Identifier) or table.db or table.catalog:
            raise UnsafeSQLError("Only unqualified registered tables are allowed.")
    for node in tree.walk():
        key = _node_key(node)
        if key in BLOCKED_NODE_KEYS:
            raise UnsafeSQLError(f"Blocked SQL operation: {key.upper()}.")

        if restricted_functions and isinstance(node, exp.Func):
            name = (node.name if isinstance(node, exp.Anonymous) else node.sql_name()).lower()
            if name not in ANALYTIC_FUNCTIONS:
                raise UnsafeSQLError(f"Function is not permitted: {name}().")

        if restricted_functions and isinstance(node, exp.Dot):
            raise UnsafeSQLError("Qualified expressions are not permitted.")

        if isinstance(node, exp.Func):
            try:
                function_name = node.sql_name().lower()
            except Exception:
                function_name = ""
            if function_name in BLOCKED_FUNCTIONS or function_name.startswith(("read_", "duckdb_", "pragma_")) or function_name.endswith("_scan"):
                raise UnsafeSQLError(f"External data access is blocked: {function_name}().")

        if isinstance(node, exp.Anonymous):
            function_name = str(node.name).lower()
            if function_name in BLOCKED_FUNCTIONS or function_name.startswith(("read_", "duckdb_", "pragma_")) or function_name.endswith("_scan"):
                raise UnsafeSQLError(f"External data access is blocked: {function_name}().")

    cte_names = {
        cte.alias_or_name.lower()
        for cte in tree.find_all(exp.CTE)
        if cte.alias_or_name
    }
    referenced_tables = {
        table.name.lower()
        for table in tree.find_all(exp.Table)
        if table.name and table.name.lower() not in cte_names
    }

    if restricted_functions:
        # Resolve CTEs in their actual scope instead of treating all aliases as global.
        try:
            referenced_tables = {
                source.name.lower()
                for scope in traverse_scope(tree)
                for _, source in scope.selected_sources.values()
                if isinstance(source, exp.Table)
            }
        except Exception as exc:
            raise UnsafeSQLError("Could not resolve query sources safely.") from exc

    if allowed_tables is not None:
        allowed = {name.lower() for name in allowed_tables}
        unknown = referenced_tables - allowed
        if unknown:
            raise UnsafeSQLError(
                "Query references unregistered table(s): " + ", ".join(sorted(unknown))
            )

    return ValidationResult(
        normalized_sql=tree.sql(dialect=dialect),
        referenced_tables=tuple(sorted(referenced_tables)),
    )


class DuckDBEngine:
    """In-memory analytical SQL engine over uploaded pandas DataFrames."""

    def __init__(self) -> None:
        self.connection = duckdb.connect(database=":memory:", config={"enable_external_access": "false", "memory_limit": "512MB", "threads": "2"})
        self._tables: dict[str, pd.DataFrame] = {}

    @property
    def table_names(self) -> set[str]:
        return set(self._tables)

    def register_tables(self, tables: Mapping[str, pd.DataFrame]) -> None:
        for name, frame in tables.items():
            safe_name = str(name).lower()
            if safe_name in self._tables:
                try:
                    self.connection.unregister(safe_name)
                except Exception:
                    pass
            self.connection.register(safe_name, frame)
            self._tables[safe_name] = frame

    def execute(self, sql: str, max_rows: int = 10_000) -> pd.DataFrame:
        validation = validate_read_only_sql(sql, allowed_tables=self.table_names)
        if not 1 <= max_rows <= 10000:
            raise ValueError("max_rows must be between 1 and 10000")
        timer = Timer(15, self.connection.interrupt)
        timer.daemon = True
        timer.start()
        try:
            query = f"SELECT * FROM ({validation.normalized_sql}) AS result_limit LIMIT {max_rows + 1}"
            result = self.connection.execute(query).fetchdf()
            if len(result) > max_rows:
                raise ValueError("Result exceeds row limit; aggregate or narrow the question.")
            return result
        finally:
            timer.cancel()

    def schema_text(self) -> str:
        blocks = []
        for table, frame in self._tables.items():
            columns = ", ".join(f"{column} {dtype}" for column, dtype in frame.dtypes.items())
            blocks.append(f"TABLE {table} ({columns})")
        return "\n".join(blocks)

    def close(self) -> None:
        self.connection.close()
