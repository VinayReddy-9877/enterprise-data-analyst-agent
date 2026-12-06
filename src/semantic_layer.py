from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

import yaml


@dataclass(frozen=True)
class Metric:
    name: str
    expression: str
    description: str
    table: str | None = None


SAFE_EXPRESSION = re.compile(r"^[A-Za-z0-9_(),.*+\-/\s'\"=<>]+$")


class SemanticLayer:
    def __init__(self, metrics: dict[str, Metric] | None = None) -> None:
        self.metrics = metrics or {}

    @classmethod
    def from_yaml(cls, path: str | Path) -> "SemanticLayer":
        path = Path(path)
        if not path.exists():
            return cls()
        payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        metrics: dict[str, Metric] = {}
        for name, item in (payload.get("metrics") or {}).items():
            expression = str(item["expression"]).strip()
            if ";" in expression or not SAFE_EXPRESSION.fullmatch(expression):
                raise ValueError(f"Unsafe semantic metric expression: {name}")
            metrics[name] = Metric(
                name=name,
                expression=expression,
                description=str(item.get("description", "")),
                table=item.get("table"),
            )
        return cls(metrics)

    def relevant_metrics(self, question: str) -> list[Metric]:
        query = question.lower()
        query_tokens = set(re.findall(r"[a-z0-9_]+", query))
        output = []
        for metric in self.metrics.values():
            name_tokens = set(re.findall(r"[a-z0-9_]+", metric.name.lower()))
            description_tokens = set(re.findall(r"[a-z0-9_]+", metric.description.lower()))
            if metric.name.lower() in query or query_tokens & name_tokens or len(query_tokens & description_tokens) >= 2:
                output.append(metric)
        return output

    def prompt_text(self, question: str) -> str:
        metrics = self.relevant_metrics(question)
        if not metrics:
            return "No predefined metric matched this question."
        return "\n".join(
            f"- {metric.name}: {metric.expression} — {metric.description}"
            + (f" [table={metric.table}]" if metric.table else "")
            for metric in metrics
        )
