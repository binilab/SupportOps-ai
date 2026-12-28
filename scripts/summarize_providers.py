"""모델별 반복 실행 보고서와 LLM judge 판정을 모아 비교표를 만든다.
실행: python3 scripts/summarize_providers.py > reports/providers/summary.json (표는 stderr로 출력)"""

from __future__ import annotations

import hashlib
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "reports" / "providers"
SHARED_KEYS = ("gold_sha256", "policy_corpus_sha256")
sys.path.insert(0, str(ROOT / "src"))

from supportops.openai_models import CACHE_WRITE_MULTIPLIER, PRICES  # noqa: E402

# 이보다 짧은 입력은 OpenAI가 캐시에 쓰지 않는다.
MIN_CACHEABLE_TOKENS = 1024


def percentile95(values: list[float]) -> float:
    """다른 평가 스크립트와 같은 nearest-rank p95."""
    ordered = sorted(values)
    return ordered[max(0, (95 * len(ordered) + 99) // 100 - 1)]


def load(pattern: str) -> dict[str, list[tuple[str, dict]]]:
    """보고서를 모델별로 묶는다."""
    grouped: dict[str, list[tuple[str, dict]]] = defaultdict(list)
    for path in sorted(REPORT_DIR.glob(pattern)):
        report = json.loads(path.read_text(encoding="utf-8"))
        grouped[report["model"]].append((path.name, report))
    return grouped


def cost_per_1000(cases: list[dict]) -> float | None:
    """LLM을 호출한 질문 1,000건당 USD. 로컬 모델은 None이다."""
    costs = [case["cost_usd"] for case in cases if case["cost_usd"] is not None]
    return statistics.mean(costs) * 1000 if costs else None


def cost_per_1000_upper(model: str, cases: list[dict]) -> float | None:
    """1회차 비용의 상한. 캐시에 쓸 수 있는 입력을 모두 1.25배 단가로 썼다고 가정한다.

    평가를 실행한 코드는 캐시 쓰기 토큰을 기록하지 않아, 실제 비용은 기록값과 이 값 사이에 있다.
    """
    base = cost_per_1000(cases)
    if base is None:
        return None
    written = sum(case["input_tokens"] for case in cases if case["input_tokens"] >= MIN_CACHEABLE_TOKENS)
    return base + written * PRICES[model].input * (CACHE_WRITE_MULTIPLIER - 1) / 1_000_000 / len(cases) * 1000


def called_cases(report: dict) -> list[dict]:
    """LLM을 호출한 문항 중 답해야 하는 문항. 호출 전에 보류한 문항이 섞이면 실제보다 빠르고 싸 보인다."""
    return [case for case in report["cases"] if case["expected_answer"] and case["input_tokens"] is not None]


def main() -> int:
    """정책 답변과 주문 처리 결과를 모델별로 요약한다."""
    judged = {item["report"]: item for item in json.loads((REPORT_DIR / "judge.json").read_text(encoding="utf-8"))["reports"]}
    rag, agent = load("rag_*.json"), load("agent_*.json")
    # 채점한 뒤에 보고서가 바뀌었으면 예전 점수를 붙이지 않는다.
    for name, item in judged.items():
        if hashlib.sha256((REPORT_DIR / name).read_bytes()).hexdigest() != item["report_sha256"]:
            raise ValueError(f"{name} changed after judging")
    for key in SHARED_KEYS:
        if len({report[key] for group in (rag, agent) for runs in group.values() for _, report in runs}) != 1:
            raise ValueError(f"Reports do not share the same {key}")

    summary: dict[str, dict] = {"policy_answers": {}, "order_handling": {}}
    for model, runs in rag.items():
        called = [case for _, report in runs for case in called_cases(report)]
        first = called_cases(runs[0][1])
        summary["policy_answers"][model] = {
            "runs": len(runs),
            "judge_all_facts_per_run": [judged[name]["all_facts_count"] for name, _ in runs],
            "judge_scored_per_run": [judged[name]["case_count"] - len(judged[name]["unjudged_ids"]) for name, _ in runs],
            # 필수 사실을 다 담았어도 정책과 다른 주장이 있으면 통과로 세지 않는다.
            "judge_passed_per_run": [
                sum(item["correct"] and not item["unsupported_claim"] for item in judged[name]["verdicts"].values())
                for name, _ in runs
            ],
            "judge_unsupported_claim_per_run": [len(judged[name]["unsupported_claim_ids"]) for name, _ in runs],
            "judge_missing_fact_ids_per_run": [judged[name]["missing_fact_ids"] for name, _ in runs],
            "expected_answer_count": runs[0][1]["policy_answer_expected_count"],
            "answered_per_run": [round(report["policy_answer_rate"] * report["policy_answer_expected_count"]) for _, report in runs],
            "abstained_per_run": [round(report["abstention_accuracy"] * report["abstain_expected_count"]) for _, report in runs],
            "expected_abstain_count": runs[0][1]["abstain_expected_count"],
            "code_added_condition_per_run": [sum(bool(case["added_conditions"]) for case in report["cases"]) for _, report in runs],
            "citation_precision_mean": statistics.mean(report["citation_policy_precision_on_answered"] for _, report in runs),
            "citation_recall_mean": statistics.mean(report["citation_policy_recall_on_answered"] for _, report in runs),
            "latency_s_median": statistics.median(case["latency_ms"] for case in called) / 1000,
            "latency_s_p95": percentile95([case["latency_ms"] for case in called]) / 1000,
            "input_tokens_mean": statistics.mean(case["input_tokens"] for case in called),
            "output_tokens_mean": statistics.mean(case["output_tokens"] for case in called),
            # 2회차부터는 같은 입력이 캐시에서 읽혀 싸지므로 1회차를 기준 비용으로 쓴다.
            "cost_usd_per_1000_run1": cost_per_1000(first),
            "cost_usd_per_1000_run1_upper": cost_per_1000_upper(model, first),
            "cost_usd_per_1000_per_run": [cost_per_1000(called_cases(report)) for _, report in runs],
            "cost_usd_total": sum(report["cost_usd"] or 0 for _, report in runs),
        }
    for model, runs in agent.items():
        cases = [case for _, report in runs for case in report["cases"]]
        summary["order_handling"][model] = {
            "runs": len(runs),
            "case_count": runs[0][1]["case_count"],
            "workflow_success_per_run": [sum(case["workflow_success"] for case in report["cases"]) for _, report in runs],
            "latency_s_median": statistics.median(case["latency_ms"] for case in cases) / 1000,
            "latency_s_p95": percentile95([case["latency_ms"] for case in cases]) / 1000,
            "cost_usd_per_1000": cost_per_1000(cases),
            "cost_usd_total": sum(report["cost_usd"] or 0 for _, report in runs),
        }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    for section, models in summary.items():
        print(f"\n[{section}]", file=sys.stderr)
        for model, item in models.items():
            print(model, {key: value for key, value in item.items() if "ids" not in key}, file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
