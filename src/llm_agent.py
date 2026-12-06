from __future__ import annotations

import json
import os
from typing import Any

import pandas as pd
from pydantic import BaseModel, Field
from dotenv import load_dotenv

load_dotenv()


class GeminiNotConfiguredError(RuntimeError):
    pass


class SQLGeneration(BaseModel):
    can_answer: bool = Field(description="Whether the supplied schema is sufficient to answer the question.")
    sql: str = Field(description="Exactly one DuckDB SELECT/CTE query, or an empty string when can_answer is false.")
    explanation: str = Field(description="Short explanation of what the query calculates.")
    assumptions: list[str] = Field(description="Assumptions made. Return an empty list when none are needed.")


class ResultNarrative(BaseModel):
    answer: str = Field(description="Direct plain-English answer grounded only in the SQL result.")
    evidence: list[str] = Field(description="Important numeric facts visible in the result.")
    caveat: str = Field(description="A limitation or empty string when none is material.")
    next_step: str = Field(description="A reasonable analytical next step, not an invented fact.")


def _client():
    if not os.getenv("GEMINI_API_KEY") and not os.getenv("GOOGLE_API_KEY"):
        raise GeminiNotConfiguredError(
            "Gemini API key is not configured. Set GEMINI_API_KEY. Manual SQL and deterministic analytics still work."
        )
    try:
        from google import genai
    except ImportError as exc:
        raise GeminiNotConfiguredError("Install the google-genai package to use Gemini features.") from exc
    return genai.Client()


def configured_model() -> str:
    return os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite")


def build_sql_prompt(question: str, schema_context: str, semantic_context: str) -> str:
    return f"""
BUSINESS QUESTION
{question}

RELEVANT SCHEMA
{schema_context}

SEMANTIC METRICS
{semantic_context or 'No predefined metric matched this question.'}
""".strip()


def generate_sql(question: str, schema_context: str, semantic_context: str = "", usage: list | None = None) -> SQLGeneration:
    """Generate one structured DuckDB query with Gemini."""
    client = _client()
    system_instruction = """
You are the SQL planning component of an auditable data-analysis application.
Generate DuckDB SQL only from the supplied schema and metric definitions.

Rules:
1. Use only tables and columns present in the supplied schema.
2. Return exactly one read-only SELECT query or read-only CTE query.
3. Never use INSERT, UPDATE, DELETE, DROP, ALTER, CREATE, COPY, ATTACH, DETACH,
   PRAGMA, INSTALL, LOAD, filesystem/network reads, extensions, or external scan functions.
4. Never invent joins, dates, units, fields, filters, or business definitions.
5. Prefer a supplied semantic metric when it exactly matches the question.
6. Protect division with NULLIF when a denominator can be zero.
7. If the question cannot be answered from the supplied schema, set can_answer=false and sql="".
8. Keep the SQL readable with explicit aliases.
A separate SQLGlot validator will independently check the query before execution.
""".strip()

    response = client.models.generate_content(
        model=configured_model(),
        contents=build_sql_prompt(question, schema_context, semantic_context),
        config={
            "system_instruction": system_instruction,
            "response_mime_type": "application/json",
            "response_json_schema": SQLGeneration.model_json_schema(),
        },
    )
    if usage is not None:
        metadata = getattr(response, "usage_metadata", None)
        usage.append({"input_tokens": getattr(metadata, "prompt_token_count", None),
                      "output_tokens": getattr(metadata, "candidates_token_count", None),
                      "total_tokens": getattr(metadata, "total_token_count", None)})
    if not response.text:
        raise RuntimeError("Gemini returned an empty SQL-planning response.")
    return SQLGeneration.model_validate_json(response.text)


def _result_payload(result: pd.DataFrame, preview_rows: int = 50) -> dict[str, Any]:
    preview = result.head(preview_rows).copy()
    preview = preview.astype(object).where(pd.notna(preview), None)
    return {
        "columns": list(preview.columns),
        "rows_returned": int(len(result)),
        "preview_rows": preview.to_dict("records"),
    }


def summarize_result(question: str, sql: str, result: pd.DataFrame) -> ResultNarrative:
    """Ask Gemini for a structured narrative constrained to the executed result."""
    client = _client()
    system_instruction = """
You summarize an executed analytics result.
Use only facts explicitly visible in RESULT_JSON.
Do not invent causes, benchmarks, trends, significance, currency, units or recommendations that require unseen data.
Separate observation from the suggested next analytical step.
If the result is insufficient, say so in the caveat.
""".strip()
    contents = (
        f"QUESTION\n{question}\n\nEXECUTED SQL\n{sql}\n\nRESULT_JSON\n"
        + json.dumps(_result_payload(result), default=str)
    )
    response = client.models.generate_content(
        model=configured_model(),
        contents=contents,
        config={
            "system_instruction": system_instruction,
            "response_mime_type": "application/json",
            "response_json_schema": ResultNarrative.model_json_schema(),
        },
    )
    if not response.text:
        raise RuntimeError("Gemini returned an empty result summary.")
    return ResultNarrative.model_validate_json(response.text)


def suggest_metric_question(question, metrics):
    """Offer an interpretation, never execute it until the user accepts it."""
    from src.business import interpret
    response = _client().models.generate_content(
        model=configured_model(),
        contents=question,
        config={"system_instruction": (
            "Translate the user question to exactly one supported metric question. "
            "Metrics: " + ", ".join(metrics) + ". Format: metric [by state|region|month] "
            "[in two-letter Brazilian state] [during YYYY-MM]. If ambiguous, unsupported, "
            "causal, or if scope cannot be preserved, return UNSUPPORTED. No SQL or explanation."
        )},
    )
    suggestion = (response.text or '').strip()
    if interpret(suggestion) is None:
        return 'No supported interpretation found. Specify the metric, dates and scope.'
    return suggestion
