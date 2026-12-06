from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path


@dataclass(frozen=True)
class AuditEvent:
    timestamp_utc: str
    question: str
    route: str
    sql: str
    row_count: int
    status: str
    query_hash: str


def make_audit_event(question: str, route: str, sql: str, row_count: int, status: str) -> AuditEvent:
    digest = hashlib.sha256(sql.encode("utf-8")).hexdigest()[:12] if sql else "no-sql"
    return AuditEvent(
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
        question=question,
        route=route,
        sql=sql,
        row_count=int(row_count),
        status=status,
        query_hash=digest,
    )


def append_jsonl(path: str | Path, event: AuditEvent) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(asdict(event), ensure_ascii=False) + "\n")
