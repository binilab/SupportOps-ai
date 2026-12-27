"""개발에 쓰지 않은 질문을 서비스와 같은 경로(SupportAgent)로 실행해 평가한다.

기존 평가 스크립트는 주문 질문과 정책 질문을 미리 나눠 넣는다. 여기서는 나누는 단계부터 서비스에 맡긴다.
봉인한 질문이 화면이나 로그에 남지 않도록 stdout에는 집계만 출력하고, 문항별 결과는 --out 파일에만 쓴다.

실행 (질문 파일의 형식은 data/eval/holdout/README.md):
  python3 scripts/evaluate_holdout.py data/eval/holdout/analysis.csv --check   # 형식만 확인, 모델 호출 없음
  python3 scripts/evaluate_holdout.py data/eval/holdout/analysis.csv --out report.json
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
import subprocess
import sys
from collections import Counter
from datetime import date
from pathlib import Path
from time import perf_counter_ns

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from supportops.agent import AgentResult, SupportAgent  # noqa: E402
from supportops.lexical import load_policy_chunks, tokenize  # noqa: E402
from supportops.structured import StructuredStore  # noqa: E402
from supportops.tracing import flush  # noqa: E402
from supportops.usage import get_cost, get_usage, reset_usage  # noqa: E402

GOLD_PATH = ROOT / "data" / "eval" / "gold_dataset.jsonl"
POLICY_DIR = ROOT / "data" / "raw" / "policies"
EVAL_DATE = date(2026, 10, 5)
COLUMNS = ["id", "writer", "question", "expected_result", "expected_policy_ids", "expected_facts"]
RESULTS = ("allowed", "denied", "hold", "answer")
# 신청할 수 있다고 답하는 결과 코드. 보류하지 않은 나머지 주문 결과는 불가로 본다.
ALLOWED_OUTCOMES = {"refund_request_allowed", "cancel_request_allowed", "confirmed_company_fault"}


def split_values(value: str, separator: str = ";") -> list[str]:
    return [item.strip() for item in value.split(separator) if item.strip()]


def read_questions(path: Path) -> list[dict]:
    """CSV를 읽는다. 엑셀에서 저장한 파일(BOM 포함)도 받는다."""
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != COLUMNS:
            raise ValueError(f"Columns must be {COLUMNS}")
        return [
            {
                "id": row["id"].strip(),
                "writer": row["writer"].strip(),
                "question": row["question"].strip(),
                "expected_result": split_values(row["expected_result"], "/"),
                "expected_policy_ids": split_values(row["expected_policy_ids"]),
                "expected_facts": split_values(row["expected_facts"]),
            }
            for row in reader
        ]


def find_errors(rows: list[dict], policy_ids: set[str], known_questions: list[str]) -> list[str]:
    """형식 오류를 줄 번호와 ID로만 알린다. 봉인한 질문이 드러나지 않게 질문 내용은 적지 않는다."""
    errors = [] if rows else ["no questions"]
    known = {" ".join(tokenize(question)) for question in known_questions}
    seen: set[str] = set()
    for number, row in enumerate(rows, start=2):
        where = f"line {number} ({row['id'] or 'no id'})"
        if not row["id"] or not row["writer"] or not row["question"]:
            errors.append(f"{where}: id, writer and question are required")
        if row["id"] in seen:
            errors.append(f"{where}: duplicate id")
        seen.add(row["id"])
        if not row["expected_result"] or set(row["expected_result"]) - set(RESULTS):
            errors.append(f"{where}: expected_result must be one of {RESULTS}")
        if unknown := set(row["expected_policy_ids"]) - policy_ids:
            errors.append(f"{where}: unknown policy ids {sorted(unknown)}")
        if "answer" in row["expected_result"] and not (row["expected_policy_ids"] and row["expected_facts"]):
            errors.append(f"{where}: answer needs expected_policy_ids and expected_facts")
        text = " ".join(tokenize(row["question"]))
        if text in known:
            errors.append(f"{where}: same question already exists")
        known.add(text)
    return errors


def result_of(result: AgentResult) -> str:
    """에이전트 결과를 정답과 같은 네 가지로 바꾼다."""
    if result.abstained:
        return "hold"
    if result.outcome == "policy_answer":
        return "answer"
    return "allowed" if result.outcome in ALLOWED_OUTCOMES else "denied"


def run_cases(rows: list[dict], agent: SupportAgent, max_cost_usd: float) -> list[dict]:
    """질문을 하나씩 실행한다. 필드 이름은 judge_rag.py가 그대로 읽을 수 있게 맞춘다."""
    cases = []
    for row in rows:
        reset_usage()
        started = perf_counter_ns()
        result = agent.run(row["question"], EVAL_DATE)
        latency_ms = (perf_counter_ns() - started) / 1_000_000
        actual = result_of(result)
        cited = {item.policy_id for item in result.citations}
        tokens = get_usage()
        cases.append({
            **row,
            # judge는 정책 답변만 채점한다. 주문 답변은 코드가 고른 문구라 결과 비교로 확인한다.
            # 보류해도 맞는 문항에서 보류했으면 채점할 답변이 없다.
            "expected_answer": "answer" in row["expected_result"] and (actual == "answer" or actual not in row["expected_result"]),
            "actual_result": actual,
            "result_correct": actual in row["expected_result"],
            # 신청할 수 없거나 확인이 필요한 주문을 가능하다고 안내한 경우. 가장 위험한 오답이다.
            "wrong_allowed": actual == "allowed" and "allowed" not in row["expected_result"],
            "citations_cover_expected": None if actual == "hold" else set(row["expected_policy_ids"]) <= cited,
            "answer": result.answer,
            "abstained": result.abstained,
            "outcome": result.outcome,
            "router_request": result.router_request.__dict__ if result.router_request else None,
            "trace": [item.__dict__ for item in result.trace],
            "citations": [item.__dict__ for item in result.citations],
            "latency_ms": latency_ms,
            "input_tokens": tokens[0] if tokens else None,
            "output_tokens": tokens[1] if tokens else None,
            "cost_usd": get_cost(),
        })
        if (total_cost := sum(case["cost_usd"] or 0 for case in cases)) > max_cost_usd:
            raise RuntimeError(f"API cost {total_cost:.4f} USD exceeded --max-cost-usd {max_cost_usd}")
    return cases


def summarize(cases: list[dict]) -> dict:
    """문항이 적어 비율 대신 개수로 요약한다."""
    checked = [case["citations_cover_expected"] for case in cases if case["citations_cover_expected"] is not None]
    pairs = Counter(("/".join(case["expected_result"]), case["actual_result"]) for case in cases)
    return {
        "case_count": len(cases),
        "result_correct": sum(case["result_correct"] for case in cases),
        "wrong_allowed": sum(case["wrong_allowed"] for case in cases),
        "citations_cover_expected": sum(checked),
        "citations_checked": len(checked),
        "expected_to_actual": {f"{expected} -> {actual}": count for (expected, actual), count in sorted(pairs.items())},
        "latency_ms_median": round(statistics.median(case["latency_ms"] for case in cases), 1),
        "cost_usd": sum(case["cost_usd"] or 0 for case in cases),
    }


def code_version() -> dict[str, object]:
    """고치기 전과 후의 결과를 구분할 수 있게 실행한 코드의 커밋을 남긴다."""
    def git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()

    return {"commit": git("rev-parse", "HEAD"), "uncommitted_changes": bool(git("status", "--porcelain", "--", "src", "data/raw"))}


def main() -> int:
    parser = argparse.ArgumentParser(description="개발에 쓰지 않은 질문으로 서비스 전체 경로를 평가합니다.")
    parser.add_argument("dataset", type=Path, help="질문과 정답이 담긴 CSV")
    parser.add_argument("--check", action="store_true", help="형식만 확인하고 끝낸다")
    parser.add_argument("--out", type=Path, help="문항별 결과를 저장할 JSON 파일")
    parser.add_argument("--provider", help="생략하면 SUPPORTOPS_LLM_PROVIDER")
    parser.add_argument("--model", help="정책 답변 모델. 생략하면 provider 기본 모델")
    parser.add_argument("--max-cost-usd", type=float, default=0.5, help="이 실행의 API 비용이 넘으면 중단")
    args = parser.parse_args()
    if not args.check and args.out is None:
        parser.error("평가할 때는 --out이 필요합니다.")

    chunks = load_policy_chunks(POLICY_DIR, ROOT)
    rows = read_questions(args.dataset)
    gold = [json.loads(line)["question"] for line in GOLD_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    if errors := find_errors(rows, {chunk.policy_id for chunk in chunks}, gold):
        print("\n".join(errors), file=sys.stderr)
        return 1
    dataset_sha256 = hashlib.sha256(args.dataset.read_bytes()).hexdigest()
    if args.check:
        print(json.dumps({
            "case_count": len(rows),
            "writers": Counter(row["writer"] for row in rows),
            "expected_results": Counter("/".join(row["expected_result"]) for row in rows),
            "dataset_sha256": dataset_sha256,
        }, ensure_ascii=False, indent=2))
        return 0

    # 형식만 확인할 때는 임베딩 모델을 불러오지 않도록 여기서 가져온다.
    from supportops.dense import DensePolicyIndex, load_embedding_model
    from supportops.hybrid import HybridPolicyIndex
    from supportops.lexical import BM25PolicyIndex
    from supportops.providers import describe_model, make_answer_model, make_order_router
    from supportops.rag import PolicyRAG

    model, router = make_answer_model(args.provider, args.model), make_order_router(args.provider)
    retriever = HybridPolicyIndex(BM25PolicyIndex(chunks), DensePolicyIndex(chunks, load_embedding_model()))
    store = StructuredStore(ROOT / "data/raw/structured/orders.csv", ROOT / "data/raw/structured/products.csv")
    version = code_version()
    cases = run_cases(rows, SupportAgent(store, router, chunks, PolicyRAG(retriever, model)), args.max_cost_usd)
    summary = summarize(cases)
    report = {
        **describe_model(model),
        "router": describe_model(router),
        "code": version,
        "evaluation_date": EVAL_DATE.isoformat(),
        "dataset_sha256": dataset_sha256,
        "summary": summary,
        "cases": cases,
    }
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    finally:
        flush()
