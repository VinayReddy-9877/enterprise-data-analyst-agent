from __future__ import annotations

from dataclasses import dataclass
import pandas as pd

from src.profiler import build_schema_catalog
from src.router import route_question
from src.schema_retrieval import context_to_text, retrieve_schema_context, join_context
from src.semantic_layer import SemanticLayer


@dataclass(frozen=True)
class AnalysisPlan:
    route: str
    reason: str
    schema_context: str
    semantic_context: str


def build_plan(question: str, tables: dict[str, pd.DataFrame], semantic_layer: SemanticLayer | None = None, top_k_schema: int = 14) -> AnalysisPlan:
    decision = route_question(question)
    catalog = build_schema_catalog(tables)
    context = retrieve_schema_context(question, catalog, top_k=top_k_schema)
    semantics = semantic_layer or SemanticLayer()
    return AnalysisPlan(
        route=decision.route,
        reason=decision.reason,
        schema_context=context_to_text(context) + "\n" + join_context(catalog, context),
        semantic_context=semantics.prompt_text(question),
    )
