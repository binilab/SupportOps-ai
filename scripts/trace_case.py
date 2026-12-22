"""평가 문항 하나를 Langfuse 트레이스로 남겨 실패 원인을 본다.

세 가지를 같은 세션으로 기록한다.
1. service: 서비스와 같은 경로(SupportAgent). 주문 ID가 있으면 검색 없이 주문 처리로 간다.
2. retrieval: 같은 질문으로 정책 검색만 실행한다. 검색 평가(Recall@5)가 재는 경로다.
3. --rewrite로 바꾼 질문의 정책 검색 (예: 오타를 고친 질문). 원인을 확인하는 대조군이다.

실행: SUPPORTOPS_TRACE_CONTENT=true python3 scripts/trace_case.py eval_0033 --rewrite "야, ORD-1008 취소 되냐?? 빨리 알려줘!"
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from langfuse import propagate_attributes  # noqa: E402

from supportops.agent import SupportAgent  # noqa: E402
from supportops.dense import DensePolicyIndex, load_embedding_model  # noqa: E402
from supportops.hybrid import HybridPolicyIndex  # noqa: E402
from supportops.lexical import BM25PolicyIndex, load_policy_chunks, tokenize  # noqa: E402
from supportops.providers import PROVIDERS, describe_model, make_order_router  # noqa: E402
from supportops.structured import StructuredStore  # noqa: E402
from supportops.tracing import flush, get_client, observe  # noqa: E402

GOLD_PATH = ROOT / "data" / "eval" / "gold_dataset.jsonl"
EVAL_DATE = date(2026, 10, 5)


def ranks(index: object, query: str) -> list[str]:
    return [hit.policy_id for hit in index.search(query, 8)]


def main() -> int:
    """문항 하나를 세 경로로 실행하고, 트레이스 ID와 순위를 JSON으로 출력한다."""
    parser = argparse.ArgumentParser()
    parser.add_argument("case_id")
    parser.add_argument("--rewrite", help="원인 확인용으로 바꿔 볼 질문")
    parser.add_argument("--provider", choices=PROVIDERS, default="openai")
    args = parser.parse_args()
    if get_client() is None:
        parser.error("LANGFUSE_PUBLIC_KEY와 LANGFUSE_SECRET_KEY가 필요합니다.")
    row = next(json.loads(line) for line in GOLD_PATH.read_text(encoding="utf-8").splitlines() if args.case_id in line)
    chunks = load_policy_chunks(ROOT / "data/raw/policies", ROOT)
    bm25 = BM25PolicyIndex(chunks)
    dense = DensePolicyIndex(chunks, load_embedding_model())
    hybrid = HybridPolicyIndex(bm25, dense)
    store = StructuredStore(ROOT / "data/raw/structured/orders.csv", ROOT / "data/raw/structured/products.csv")
    router = make_order_router(args.provider)
    output: dict = {"case_id": row["id"], "question": row["question"], "expected_policy_ids": row["expected_policy_ids"],
                    "router": describe_model(router), "runs": {}}
    queries = {"service": row["question"], "retrieval": row["question"]}
    if args.rewrite:
        queries["retrieval_rewritten"] = args.rewrite
    for label, query in queries.items():
        with propagate_attributes(session_id=f"{row['id']}-analysis", trace_name=f"{row['id']}-{label}", tags=[row["id"], label]):
            with observe(f"analyze-{label}", "span", input=query, metadata={"case_id": row["id"]}) as step:
                if label == "service":
                    result = SupportAgent(store, router, chunks).run(query, EVAL_DATE)
                    run = {"outcome": result.outcome, "answer": result.answer, "cited_chunk_ids": [c.chunk_id for c in result.citations]}
                else:
                    run = {
                        "tokens_in_policy_vocabulary": {token: token in bm25.model.idf for token in tokenize(query)},
                        "bm25_ranking": ranks(bm25, query),
                        "embedding_ranking": ranks(dense, query),
                        "hybrid_top5": [hit.policy_id for hit in hybrid.search(query, 5)],
                    }
                    expected = row["expected_policy_ids"][0]
                    run["expected_rank"] = {
                        name: (run[key].index(expected) + 1 if expected in run[key] else None)
                        for name, key in (("bm25", "bm25_ranking"), ("embedding", "embedding_ranking"), ("hybrid", "hybrid_top5"))
                    }
                step.update(output=run)
                run["trace_id"] = step.trace_id
        output["runs"][label] = run
    print(json.dumps(output, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    finally:
        flush()
