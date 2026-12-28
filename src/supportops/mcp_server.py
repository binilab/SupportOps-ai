"""상담 에이전트가 쓰는 읽기 전용 도구를 MCP 서버로 제공한다.

에이전트 안에서 쓰던 정책 검색, 주문 조회, 환불·취소 규칙 판단을 그대로 묶었다.
다른 LLM 클라이언트가 이 서버에 붙어도 에이전트와 같은 규칙으로 판단하게 하려는 것이다.
모든 도구는 조회와 판단만 하고 주문 상태를 바꾸지 않는다.

실행 (stdio): python -m supportops.mcp_server
검색 방식: 기본은 BM25다. SUPPORTOPS_MCP_RETRIEVER=hybrid이면 서비스와 같은 하이브리드 검색을 쓴다
(임베딩 모델을 처음 불러올 때 시간이 걸린다).
"""

from __future__ import annotations

import os
import re
from datetime import date
from functools import lru_cache
from pathlib import Path

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
# Python 3.11에서는 pydantic이 typing.TypedDict를 도구 출력 스키마로 읽지 못한다.
from typing_extensions import TypedDict

from supportops.eligibility import Assessment, check_cancel_eligibility, check_refund_eligibility
from supportops.lexical import BM25PolicyIndex, PolicyChunk, load_policy_chunks
from supportops.structured import Order, StructuredStore

ROOT = Path(__file__).resolve().parents[2]
ORDER_ID = re.compile(r"ORD-\d{4}")
MAX_RESULTS = 5
# 조회만 하고 바깥 상태를 바꾸지 않는다는 표시. 클라이언트가 실행 전 확인 여부를 정할 때 참고한다.
READ_ONLY = ToolAnnotations(read_only_hint=True, destructive_hint=False, idempotent_hint=True, open_world_hint=False)


class PolicySection(TypedDict):
    chunk_id: str
    policy_id: str
    title: str
    heading: str
    text: str
    score: float


class ProductInfo(TypedDict):
    product_id: str
    name: str
    is_custom: bool
    is_hygiene: bool
    is_digital: bool


class OrderInfo(TypedDict):
    order_id: str
    status: str
    delivered_at: str | None
    used: bool
    seal_opened: bool
    custom_production_started: bool
    digital_redeemed: bool
    product: ProductInfo | None


class Eligibility(TypedDict):
    order_id: str
    status: str  # eligible, ineligible, needs_review
    reason: str
    note: str


server = MCPServer(
    "supportops",
    instructions=(
        "가상 쇼핑몰 상담 보조 도구입니다. 정책 답변은 search_policy 결과의 chunk_id를 인용하세요. "
        "환불·취소 가능 여부는 직접 추론하지 말고 check_refund, check_cancel 결과를 따르세요. "
        "결과는 신청 가능 여부일 뿐 최종 승인이 아닙니다."
    ),
)


@lru_cache(maxsize=1)
def _chunks() -> dict[str, PolicyChunk]:
    return {chunk.chunk_id: chunk for chunk in load_policy_chunks(ROOT / "data/raw/policies", ROOT)}


@lru_cache(maxsize=1)
def _retriever():
    chunks = list(_chunks().values())
    if os.environ.get("SUPPORTOPS_MCP_RETRIEVER", "bm25") == "hybrid":
        from supportops.dense import DensePolicyIndex, load_embedding_model
        from supportops.hybrid import HybridPolicyIndex

        return HybridPolicyIndex(BM25PolicyIndex(chunks), DensePolicyIndex(chunks, load_embedding_model()))
    return BM25PolicyIndex(chunks)


@lru_cache(maxsize=1)
def _store() -> StructuredStore:
    structured = ROOT / "data/raw/structured"
    return StructuredStore(structured / "orders.csv", structured / "products.csv")


def _order(order_id: str) -> Order:
    """주문 ID 형식을 확인하고 주문을 찾는다. 형식이 다르거나 없으면 추측하지 않고 오류를 낸다."""
    normalized = order_id.strip().upper()
    if not ORDER_ID.fullmatch(normalized):
        raise ToolError(f"주문 ID는 ORD-1234 형식이어야 합니다: {order_id!r}")
    order = _store().get_order(normalized)
    if order is None:
        raise ToolError(f"주문을 찾을 수 없습니다: {normalized}")
    return order


def _assessment(order: Order, assessment: Assessment) -> Eligibility:
    return {
        "order_id": order.order_id,
        "status": assessment.status,
        "reason": assessment.reason,
        "note": "신청 가능 여부만 판단합니다. 하자·오배송 주장이나 상품별 개별 조건은 상담원 확인이 필요합니다.",
    }


def _as_of_date(value: str) -> date:
    try:
        return date.fromisoformat(value)
    except ValueError as error:
        raise ToolError(f"기준일은 YYYY-MM-DD 형식이어야 합니다: {value!r}") from error


@server.tool(annotations=READ_ONLY)
def search_policy(query: str, k: int = 3) -> list[PolicySection]:
    """정책 문서에서 질문과 관련된 섹션을 찾는다. 정책마다 가장 관련 있는 섹션 하나만 돌려준다."""
    if not query.strip():
        raise ToolError("검색어가 비어 있습니다.")
    if not 1 <= k <= MAX_RESULTS:
        raise ToolError(f"k는 1~{MAX_RESULTS} 사이여야 합니다.")
    chunks = _chunks()
    results = []
    for hit in _retriever().search(query, k=k):
        chunk = chunks[hit.chunk_id]
        results.append({
            "chunk_id": chunk.chunk_id,
            "policy_id": chunk.policy_id,
            "title": chunk.title,
            "heading": chunk.heading,
            "text": chunk.text,
            "score": round(hit.score, 4),
        })
    return results


@server.tool(annotations=READ_ONLY)
def get_order(order_id: str) -> OrderInfo:
    """주문 한 건과 상품 정보를 조회한다."""
    order = _order(order_id)
    product = _store().get_product(order.product_id)
    return {
        "order_id": order.order_id,
        "status": order.status,
        "delivered_at": order.delivered_at.isoformat() if order.delivered_at else None,
        "used": order.used,
        "seal_opened": order.seal_opened,
        "custom_production_started": order.custom_production_started,
        "digital_redeemed": order.digital_redeemed,
        "product": None if product is None else {
            "product_id": product.product_id,
            "name": product.name,
            "is_custom": product.is_custom,
            "is_hygiene": product.is_hygiene,
            "is_digital": product.is_digital,
        },
    }


@server.tool(annotations=READ_ONLY)
def check_refund(
    order_id: str,
    as_of: str,
    components_confirmed: bool = False,
    resale_damage_reported: bool = False,
    components_missing: bool = False,
) -> Eligibility:
    """단순 변심 환불을 신청할 수 있는지 규칙으로 판단한다. as_of는 기준일(YYYY-MM-DD)이다.

    고객이 구성품을 모두 갖고 있다고 밝혔으면 components_confirmed, 일부가 없다고 밝혔으면
    components_missing, 오염·훼손을 밝혔으면 resale_damage_reported를 true로 준다. 밝히지 않았으면 기본값(false)을 그대로 둔다.
    """
    order = _order(order_id)
    product = _store().get_product(order.product_id)
    if product is None:
        raise ToolError(f"상품 정보를 찾을 수 없습니다: {order.product_id}")
    assessment = check_refund_eligibility(
        order,
        product,
        _as_of_date(as_of),
        components_confirmed=components_confirmed,
        resale_damage_reported=resale_damage_reported,
        components_missing=components_missing,
    )
    return _assessment(order, assessment)


@server.tool(annotations=READ_ONLY)
def check_cancel(order_id: str) -> Eligibility:
    """전체 주문 취소를 요청할 수 있는지 규칙으로 판단한다."""
    order = _order(order_id)
    return _assessment(order, check_cancel_eligibility(order, _store().get_product(order.product_id)))


def main() -> None:
    server.run("stdio")


if __name__ == "__main__":
    main()
