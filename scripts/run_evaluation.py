from __future__ import annotations

from pathlib import Path
import json
import sys
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.router import route_question


def main() -> int:
    payload = yaml.safe_load((ROOT / "evaluation" / "questions.yml").read_text(encoding="utf-8"))
    questions = payload["questions"]
    passed = 0
    for item in questions:
        decision = route_question(item["question"])
        ok = decision.route == item["expected_route"]
        passed += int(ok)
        print(
            f"{item['id']}: {'PASS' if ok else 'FAIL'} — "
            f"got {decision.route}, expected {item['expected_route']}"
        )
    rate = passed / len(questions) * 100 if questions else 0.0
    print(f"\nRouting pass rate: {rate:.1f}% ({passed}/{len(questions)})")
    artifacts = ROOT / "artifacts"
    artifacts.mkdir(exist_ok=True)
    (artifacts / "routing_evaluation.json").write_text(
        json.dumps({"passed": passed, "total": len(questions), "pass_rate_pct": rate}, indent=2),
        encoding="utf-8",
    )
    return 0 if passed == len(questions) else 1


if __name__ == "__main__":
    raise SystemExit(main())
