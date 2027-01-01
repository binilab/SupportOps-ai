"""저장해 둔 라우터 출력으로 주문 질문을 다시 판단한다. 모델은 부르지 않는다.

규칙만 바꿨을 때 예전에 맞던 답이 틀려지지 않는지 확인하는 데 쓴다. 라우터나 프롬프트를 바꿨으면
출력이 달라지므로 evaluate_holdout.py와 evaluate_agent.py로 다시 재야 한다.

실행: python3 scripts/replay_orders.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from evaluate_complaints import ORDER_REPORTS  # noqa: E402
from evaluate_holdout import EVAL_DATE, result_of  # noqa: E402

from supportops.agent import SupportAgent, ToolRequest  # noqa: E402
from supportops.lexical import load_policy_chunks  # noqa: E402
from supportops.structured import StructuredStore  # noqa: E402


class RecordedRouter:
    """실제 라우터가 냈던 도구 호출을 질문마다 그대로 돌려준다."""

    def __init__(self, cases: list[dict]) -> None:
        self.requests = {case["question"]: case["router_request"] for case in cases}

    def choose(self, question: str) -> ToolRequest | None:
        request = self.requests[question]
        return ToolRequest(**request) if request else None


def is_correct(case: dict, outcome: str, result: str, policies: set[str]) -> bool:
    """보고서를 만들 때와 같은 기준으로 채점한다. 11문항은 결과 코드로, 나머지는 결과와 근거 정책으로 본다."""
    if "expected_outcome" in case:
        return outcome == case["expected_outcome"]
    needs_policy = result != "hold" and case["expected_policy_ids"]
    return result in case["expected_result"] and (not needs_policy or set(case["expected_policy_ids"]) <= policies)


def replay(cases: list[dict]) -> dict:
    """지금 규칙으로 다시 판단하고, 저장된 결과와 달라진 질문만 적는다."""
    store = StructuredStore(ROOT / "data/raw/structured/orders.csv", ROOT / "data/raw/structured/products.csv")
    agent = SupportAgent(store, RecordedRouter(cases), load_policy_chunks(ROOT / "data/raw/policies", ROOT))
    passed_before = passed_after = wrong_allowed = 0
    changed = []
    for case in cases:
        now = agent.run(case["question"], EVAL_DATE)
        result = result_of(now)
        passed = is_correct(case, now.outcome, result, {item.policy_id for item in now.citations})
        passed_before += is_correct(
            case, case["outcome"], case.get("actual_result", ""), {item["policy_id"] for item in case["citations"]}
        )
        passed_after += passed
        wrong_allowed += result == "allowed" and "allowed" not in case.get("expected_result", ["allowed"])
        if now.outcome != case["outcome"]:
            changed.append({
                "id": case["id"], "question": case["question"], "expected": case.get("expected_result") or case["expected_outcome"],
                "before": case["outcome"], "after": now.outcome, "passed": passed,
            })
    return {
        "case_count": len(cases), "passed_before": passed_before, "passed_after": passed_after,
        "wrong_allowed_after": wrong_allowed, "changed": changed,
    }


def main() -> int:
    report = {}
    for name in ORDER_REPORTS:
        saved = json.loads((ROOT / f"reports/{name}.json").read_text(encoding="utf-8"))
        report[name] = replay(saved["cases"])
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
