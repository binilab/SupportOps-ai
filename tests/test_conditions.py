"""인용 조항의 필수 조건(동일 옵션 재고)이 답변에서 빠졌을 때 코드가 덧붙이는지 테스트한다."""

from __future__ import annotations

from pathlib import Path

from supportops.agent import SupportAgent
from supportops.conditions import add_missing_conditions
from supportops.lexical import PolicyHit, load_policy_chunks
from supportops.rag import PolicyRAG
from supportops.structured import StructuredStore

ROOT = Path(__file__).resolve().parents[1]
CHUNKS = {chunk.chunk_id: chunk for chunk in load_policy_chunks(ROOT / "data/raw/policies", ROOT)}
EXCHANGE = CHUNKS["policy_exchange_v1::03"]
REFUND = CHUNKS["policy_refund_v1::03"]
# gemma4:12b MLX 빌드가 eval_0038 질문에 실제로 낸 답변 (2026-12-03, 재고 조건 누락)
MLX_ANSWER = "회사 귀책으로 확인된 오배송의 경우 환불과 교환이 모두 가능합니다. 환불과 교환 시 발생하는 배송비는 MoaShop이 부담합니다."


def test_missing_stock_condition_is_added_from_cited_clause() -> None:
    """재고 조건이 있는 조항을 인용했는데 답변에 재고가 없으면 조건 문장을 덧붙인다."""
    text, added = add_missing_conditions(MLX_ANSWER, [EXCHANGE, REFUND])

    assert text == MLX_ANSWER + " 다만 교환은 동일 옵션의 재고가 있을 때만 가능합니다."
    assert [(item.name, item.chunk_id) for item in added] == [("exchange_same_option_stock", "policy_exchange_v1::03")]


def test_answer_that_already_states_condition_is_unchanged() -> None:
    """답변에 이미 재고 조건이 있으면 그대로 둔다."""
    answer = "회사 귀책 오배송이면 환불할 수 있고, 동일 옵션 재고가 있으면 교환할 수 있습니다."
    assert add_missing_conditions(answer, [EXCHANGE, REFUND]) == (answer, ())


def test_condition_needs_both_topic_and_cited_clause() -> None:
    """교환을 다루지 않는 답변이나 재고 조항을 인용하지 않은 답변에는 덧붙이지 않는다."""
    refund_only = "회사 귀책으로 확인되면 환불할 수 있으며 반품 배송비는 MoaShop이 부담합니다."
    assert add_missing_conditions(refund_only, [EXCHANGE, REFUND]) == (refund_only, ())
    assert add_missing_conditions(MLX_ANSWER, [REFUND]) == (MLX_ANSWER, ())


class ExchangeRetriever:
    """오배송 질문에 교환·환불 조항을 돌려주는 가짜 검색기."""

    chunks = [EXCHANGE, REFUND]

    def search(self, query: str, k: int = 5) -> list[PolicyHit]:
        return [PolicyHit(c.policy_id, c.chunk_id, c.source_path, 1.0) for c in self.chunks]


class NoRouter:
    """정책 질문이라 주문 도구를 고르지 않는 가짜 라우터."""

    def choose(self, question: str) -> None:
        return None


class MlxLikeModel:
    """재고 조건을 빠뜨린 실제 답변을 그대로 돌려주는 가짜 모델."""

    def generate(self, question: str, evidence: list) -> dict:
        return {"answer": MLX_ANSWER, "abstain": False, "evidence_ids": [EXCHANGE.chunk_id, REFUND.chunk_id]}


def test_rag_and_agent_report_added_condition() -> None:
    """RAG 답변에 조건이 붙고, 에이전트 실행 내역에 무엇을 덧붙였는지 남는다."""
    rag = PolicyRAG(ExchangeRetriever(), MlxLikeModel())
    question = "사진 확인 결과 회사 오배송으로 판정됐어. 환불이나 교환이 가능하고 배송비는 누가 내?"
    answer = rag.answer(question)

    assert not answer.abstained
    assert answer.answer.endswith("다만 교환은 동일 옵션의 재고가 있을 때만 가능합니다.")
    assert [c.chunk_id for c in answer.citations] == [EXCHANGE.chunk_id, REFUND.chunk_id]

    store = StructuredStore(ROOT / "data/raw/structured/orders.csv", ROOT / "data/raw/structured/products.csv")
    result = SupportAgent(store, NoRouter(), list(CHUNKS.values()), rag).run(question)
    assert result.outcome == "policy_answer" and result.answer == answer.answer
    assert [(t.name, t.arguments, t.result) for t in result.trace] == [
        ("check_required_conditions", {"chunk_id": EXCHANGE.chunk_id}, "added_condition=exchange_same_option_stock")
    ]
