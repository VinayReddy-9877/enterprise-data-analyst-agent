import pandas as pd
from src.orchestrator import build_plan


def test_plan_contains_route_and_schema():
    plan = build_plan("revenue by region", {"orders": pd.DataFrame({"revenue": [1,2], "region": ["S","N"]})})
    assert plan.route == "sql" and "orders.revenue" in plan.schema_context


def test_forecast_plan_routes_without_gemini():
    plan = build_plan("forecast next 6 months", {"orders": pd.DataFrame({"revenue": [1,2]})})
    assert plan.route == "forecasting"
