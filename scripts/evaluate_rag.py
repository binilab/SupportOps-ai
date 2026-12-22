"""정책 RAG의 답변/보류 판단과 출처 인용을 Gold 데이터로 평가한다.
실행: python3 scripts/evaluate_rag.py > report.json (로컬 Ollama 필요)
상용 API: python3 scripts/evaluate_rag.py --provider anthropic --model claude-haiku-5-5 > report.json"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
from pathlib import Path
from time import perf_counter_ns

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from supportops.dense import DensePolicyIndex, load_embedding_model  # noqa: E402
from supportops.hybrid import HybridPolicyIndex  # noqa: E402
from supportops.lexical import BM25PolicyIndex, load_policy_chunks  # noqa: E402
from supportops.providers import PROVIDERS, describe_model, make_answer_model  # noqa: E402
from supportops.rag import PolicyRAG, RETRIEVAL_K, SYSTEM_PROMPT  # noqa: E402
from supportops.usage import get_cost, get_usage, reset_usage  # noqa: E402
from supportops.tracing import flush  # noqa: E402

GOLD_PATH = ROOT / "data" / "eval" / "gold_dataset.jsonl"
POLICY_DIR = ROOT / "data" / "raw" / "policies"


def main() -> int:
    """Gold 전체 문항에 RAG를 실행하고 답변율, 보류 정확도, 인용 정밀도/재현율을 담은 보고서를 출력한다."""
    parser = argparse.ArgumentParser(description="정책 답변과 인용을 평가합니다.")
    parser.add_argument("--dataset", type=Path, default=GOLD_PATH, help="평가 문항이 담긴 JSONL 파일")
    parser.add_argument("--provider", choices=PROVIDERS, help="생략하면 SUPPORTOPS_LLM_PROVIDER")
    parser.add_argument("--model", help="생략하면 provider 기본 모델")
    parser.add_argument("--max-cost-usd", type=float, default=1.0, help="이 실행의 API 비용이 넘으면 중단")
    args = parser.parse_args()
    dataset = args.dataset.read_bytes()
    rows = [json.loads(line) for line in dataset.decode("utf-8").splitlines() if line.strip()]
    if not rows:
        parser.error("평가 파일에 질문이 없습니다.")
    chunks = load_policy_chunks(POLICY_DIR, ROOT)
    model = make_answer_model(args.provider, args.model)
    model_info = describe_model(model)
    rag = PolicyRAG(HybridPolicyIndex(BM25PolicyIndex(chunks), DensePolicyIndex(chunks, load_embedding_model())), model)
    rag.retriever.search("배송비", RETRIEVAL_K)  # 임베딩 첫 실행 시간이 첫 문항에 섞이지 않게 미리 한 번 검색한다.
    cases = []
    for row in rows:
        reset_usage()
        start = perf_counter_ns()
        answer = rag.answer(row["question"])
        latency_ms = (perf_counter_ns() - start) / 1_000_000
        tokens = get_usage()
        cases.append({
            "id": row["id"],
            "category": row["category"],
            "question": row["question"],
            # 주문 도구가 필요한 문항은 정책 RAG가 답하면 안 되므로 보류가 정답이다.
            "expected_answer": row["answerable"] and not row["needs_tool"],
            "expected_policy_ids": row["expected_policy_ids"],
            "expected_facts": row["expected_facts"],
            "answer": answer.answer,
            "abstained": answer.abstained,
            "reason": answer.reason,
            "citations": [citation.__dict__ for citation in answer.citations],
            "added_conditions": [item.__dict__ for item in answer.added_conditions],
            "latency_ms": latency_ms,
            # 모델을 부르기 전에 보류한 문항은 토큰 수가 None이다.
            "input_tokens": tokens[0] if tokens else None,
            "output_tokens": tokens[1] if tokens else None,
            "cost_usd": get_cost(),
        })
        if (total_cost := sum(case["cost_usd"] or 0 for case in cases)) > args.max_cost_usd:
            raise RuntimeError(f"API cost {total_cost:.4f} USD exceeded --max-cost-usd {args.max_cost_usd}")

    positive = [case for case in cases if case["expected_answer"]]
    negative = [case for case in cases if not case["expected_answer"]]
    # 인용 지표는 답변이 기대되고 실제로 답한 문항에서만 계산한다.
    answered = [case for case in positive if not case["abstained"]]
    citation_scores = []
    for case in answered:
        cited = {citation["policy_id"] for citation in case["citations"]}
        expected = set(case["expected_policy_ids"])
        citation_scores.append({
            "id": case["id"],
            "precision": len(cited & expected) / len(cited),
            "recall": len(cited & expected) / len(expected),
        })
    latencies = sorted(case["latency_ms"] for case in cases)
    policy_digest = hashlib.sha256()
    for path in sorted(POLICY_DIR.glob("*.md")):
        policy_digest.update(path.name.encode("utf-8"))
        policy_digest.update(b"\0")
        policy_digest.update(path.read_bytes())
        policy_digest.update(b"\0")

    report = {
        **model_info,
        "retrieval_k": RETRIEVAL_K,
        "gold_sha256": hashlib.sha256(dataset).hexdigest(),
        "system_prompt_sha256": hashlib.sha256(SYSTEM_PROMPT.encode("utf-8")).hexdigest(),
        "policy_corpus_sha256": policy_digest.hexdigest(),
        "case_count": len(cases),
        "policy_answer_expected_count": len(positive),
        "abstain_expected_count": len(negative),
        "policy_answer_rate": len(answered) / len(positive) if positive else None,
        "abstention_accuracy": sum(case["abstained"] for case in negative) / len(negative) if negative else None,
        # 보류 여부가 기대와 반대인 경우를 정답으로 센다(답해야 하면 보류 아님, 답하면 안 되면 보류).
        "decision_accuracy": sum(case["abstained"] != case["expected_answer"] for case in cases) / len(cases),
        "citation_policy_precision_on_answered": statistics.mean(item["precision"] for item in citation_scores) if citation_scores else 0,
        "citation_policy_recall_on_answered": statistics.mean(item["recall"] for item in citation_scores) if citation_scores else 0,
        "model_call_count": sum(case["input_tokens"] is not None for case in cases),
        "input_tokens": sum(case["input_tokens"] or 0 for case in cases),
        "output_tokens": sum(case["output_tokens"] or 0 for case in cases),
        "cost_usd": sum(case["cost_usd"] or 0 for case in cases) if model_info["provider"] != "ollama" else None,
        "latency_ms_median": statistics.median(latencies),
        "latency_ms_p95": latencies[max(0, (95 * len(latencies) + 99) // 100 - 1)],
        "cases": cases,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    finally:
        flush()
