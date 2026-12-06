import os
import pandas as pd
import pytest
from pydantic import ValidationError
from src.llm_agent import SQLGeneration, ResultNarrative, build_sql_prompt, _result_payload, configured_model


def test_sql_generation_model_parses():
    value = SQLGeneration.model_validate({"can_answer": True, "sql": "SELECT 1", "explanation": "test", "assumptions": []})
    assert value.can_answer


def test_sql_generation_requires_fields():
    with pytest.raises(ValidationError):
        SQLGeneration.model_validate({"sql": "SELECT 1"})


def test_prompt_contains_question_and_schema():
    prompt = build_sql_prompt("revenue?", "orders.revenue", "SUM(revenue)")
    assert "revenue?" in prompt and "orders.revenue" in prompt


def test_result_payload_replaces_nan():
    payload = _result_payload(pd.DataFrame({"x": [1, None]}))
    assert payload["preview_rows"][1]["x"] is None


def test_model_env_override(monkeypatch):
    monkeypatch.setenv("GEMINI_MODEL", "gemini-test")
    assert configured_model() == "gemini-test"
