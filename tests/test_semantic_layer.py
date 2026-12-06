from pathlib import Path
import pytest
from src.semantic_layer import SemanticLayer


def test_load_metric_yaml(tmp_path):
    path = tmp_path / "metrics.yml"
    path.write_text("metrics:\n  revenue:\n    expression: SUM(revenue)\n    description: total revenue\n", encoding="utf-8")
    layer = SemanticLayer.from_yaml(path)
    assert layer.metrics["revenue"].expression == "SUM(revenue)"


def test_relevant_metric_matches_name(tmp_path):
    path = tmp_path / "metrics.yml"
    path.write_text("metrics:\n  revenue:\n    expression: SUM(revenue)\n    description: total revenue\n", encoding="utf-8")
    layer = SemanticLayer.from_yaml(path)
    assert layer.relevant_metrics("show revenue")


def test_semicolon_in_metric_is_rejected(tmp_path):
    path = tmp_path / "metrics.yml"
    path.write_text("metrics:\n  bad:\n    expression: SUM(x); DROP TABLE x\n    description: bad\n", encoding="utf-8")
    with pytest.raises(ValueError):
        SemanticLayer.from_yaml(path)
