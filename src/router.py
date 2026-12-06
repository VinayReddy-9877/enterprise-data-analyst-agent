from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RouteDecision:
    route: str
    reason: str


def route_question(question: str) -> RouteDecision:
    q = (question or "").lower()
    experiment_terms = {"a/b", "ab test", "experiment", "conversion lift", "variant", "control group"}
    forecast_terms = {"forecast", "future", "next month", "next quarter", "predict next", "holt"}
    stats_terms = {"correlation", "statistically", "significant", "t-test", "ttest", "relationship", "association"}
    visual_terms = {"plot", "chart", "visualize", "visualise", "graph"}

    if any(term in q for term in experiment_terms):
        return RouteDecision("experiment", "Experiment/comparison language detected.")
    if any(term in q for term in forecast_terms):
        return RouteDecision("forecasting", "Future/forecast language detected.")
    if any(term in q for term in stats_terms):
        return RouteDecision("statistics", "Statistical-analysis language detected.")
    if any(term in q for term in visual_terms):
        return RouteDecision("visualization", "Visualization language detected.")
    return RouteDecision("sql", "Default route for filtering, grouping and business aggregation.")
