import json
from src.audit import append_jsonl, make_audit_event


def test_query_hash_is_stable():
    a = make_audit_event("q", "sql", "SELECT 1", 1, "success")
    b = make_audit_event("q", "sql", "SELECT 1", 1, "success")
    assert a.query_hash == b.query_hash


def test_append_jsonl(tmp_path):
    path = tmp_path / "audit.jsonl"
    event = make_audit_event("q", "sql", "SELECT 1", 1, "success")
    append_jsonl(path, event)
    row = json.loads(path.read_text().strip())
    assert row["status"] == "success"
