"""고객지원 에이전트: 질문을 주문 처리와 정책 답변으로 나눠 처리한다.

- 주문 ID(ORD-####)가 없으면 정책 RAG(rag.py)로 넘긴다.
- 주문 ID가 있으면 작은 LLM(라우터)이 get_order 도구 호출과 요청 종류, 고객이 말한 상품 상태를 제안한다.
  LLM의 제안은 그대로 믿지 않고 주문 ID와 요청 종류를 코드로 검증한 뒤에만 조회한다.
- 조회는 모두 읽기 전용이고, 환불·취소·교환 가능 여부는 eligibility.py의 규칙이 정한다.
- 답변 문구와 인용 정책은 규칙 판단 결과(reason)에 따라 코드에서 고른다.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from datetime import date
from typing import Protocol

from ollama import Client

from supportops.eligibility import (
    Assessment,
    check_cancel_eligibility,
    check_exchange_eligibility,
    check_refund_eligibility,
    customer_components,
    is_partial_cancel,
    mentions_arrival,
    mentions_damage,
    mentions_opened_seal,
    requires_special_review,
)
from supportops.lexical import PolicyChunk
from supportops.rag import Citation, ORDER_ID_RE, PolicyRAG, RagAnswer
from supportops.structured import Order, OrderProductStore, Product
from supportops.tracing import observe
from supportops.usage import record_usage

MODEL_ID = "qwen2.5:3b"
# "2026-10-01에 받은"처럼 수령일을 말한 날짜와 섞이지 않게 "기준"이 붙은 날짜만 기준일로 쓴다.
AS_OF_RE = re.compile(r"(?<!\d)(?:(\d{4}-\d{2}-\d{2})\s*(?:일\s*)?기준|기준일?[은이을:]?\s*(\d{4}-\d{2}-\d{2}))")
INTENTS = ("refund", "cancel", "exchange", "delivery", "other")
REQUEST_WORDS = {"refund": "환불|반품", "cancel": "취소", "exchange": "교환"}
# 라우터 LLM에 제공하는 유일한 도구. 모델은 이 도구를 호출할지와 인자만 정하고, 실제 조회는 코드가 한다.
GET_ORDER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_order",
        "description": "Look up an order for a customer-support question. Copy the exact order ID, classify the request and report what the customer said about the item.",
        "parameters": {
            "type": "object",
            "properties": {
                "order_id": {"type": "string", "description": "Exact ORD-#### ID in the question"},
                "intent": {
                    "type": "string",
                    "enum": list(INTENTS),
                    "description": "refund=단순 변심 환불·반품, 신청 가능 여부, cancel=취소, exchange=교환·사이즈나 색상 변경, delivery=배송 위치·도착 시기, other=결제 수단 변경이나 영수증 발급처럼 환불·취소·교환·배송이 아닌 요청",
                },
                "components": {
                    "type": "string",
                    "enum": ["complete", "missing", "unknown"],
                    "description": "고객이 구성품·사은품이 모두 있다고 말했으면 complete, 일부라도 없거나 버렸거나 썼다고 말했으면 missing, 말하지 않았거나 모른다고 했으면 unknown",
                },
                "damaged": {
                    "type": "string",
                    "enum": ["yes", "no", "unknown"],
                    "description": "고객이 상품을 쓰다가 세탁, 얼룩, 오염, 흠집, 찢어짐이 생겼다고 말했으면 yes, 그런 일이 없다고 말했으면 no, 말하지 않았으면 unknown",
                },
                "seller_fault": {
                    "type": "string",
                    "enum": ["yes", "no"],
                    "description": "받은 상품에 처음부터 문제가 있었다고 말했으면 yes (고장, 파손, 불량, 다른 상품이나 색이 옴, 구성품이 안 들어 있음, 잘못 제작됨). 말하지 않았으면 no",
                },
            },
            "required": ["order_id", "intent", "components", "damaged", "seller_fault"],
        },
    },
}
ROUTER_PROMPT = (
    "주문 질문이면 get_order 도구를 한 번 호출하세요. 질문의 정확한 주문 ID와 요청 종류를 전달하세요. "
    "환불(refund), 취소(cancel), 교환이나 사이즈·색상 변경(exchange), 배송 위치나 도착 시기(delivery), 이 넷이 아니면 그 밖(other)입니다. "
    "고객이 말한 상품 상태도 전달하고, 말하지 않은 것은 추측하지 마세요. "
    "오타가 있어도 의도를 파악하세요. 직접 답하지 말고 도구를 호출하세요."
)


@dataclass(frozen=True)
class ToolRequest:
    """라우터 LLM이 제안한 도구 호출 (검증 전)."""

    name: str
    arguments: dict


@dataclass(frozen=True)
class ToolTrace:
    """실제로 실행한 도구와 결과. API 응답에 그대로 담아 판단 과정을 보여 준다."""

    name: str
    arguments: dict
    result: str


@dataclass(frozen=True)
class AgentResult:
    """에이전트 최종 결과. outcome은 어떤 경로로 끝났는지 나타내는 코드다."""

    answer: str
    abstained: bool
    outcome: str
    router_request: ToolRequest | None
    trace: tuple[ToolTrace, ...]
    citations: tuple[Citation, ...]


class OrderRouter(Protocol):
    """주문 질문의 도구 호출을 고르는 라우터 인터페이스. 테스트에서는 가짜 라우터를 쓴다."""

    def choose(self, question: str) -> ToolRequest | None: ...


class OllamaOrderRouter:
    """Ollama의 tool calling 기능으로 도구 호출을 고르는 라우터."""

    def __init__(self, model: str | None = None, host: str | None = None) -> None:
        self.model = model or os.environ.get("SUPPORTOPS_AGENT_MODEL", MODEL_ID)
        self.client = Client(host=host or os.environ.get("OLLAMA_HOST"), timeout=60)

    def choose(self, question: str) -> ToolRequest | None:
        """모델이 제안한 도구 호출 하나를 읽어 돌려준다.

        호출이 정확히 하나가 아니거나 인자 형식이 이상하면 None을 돌려준다.
        인자 값이 맞는지는 여기서 판단하지 않고 SupportAgent.run에서 검증한다.
        """
        messages = [{"role": "system", "content": ROUTER_PROMPT}, {"role": "user", "content": question}]
        with observe("route-order-question", "generation", input=messages, model=self.model) as step:
            response = self.client.chat(
                model=self.model,
                messages=messages,
                tools=[GET_ORDER_TOOL],
                options={"temperature": 0, "num_predict": 120},
                think=False,
            )
            calls = response.message.tool_calls or []
            step.record_generation(
                [{"tool": call.function.name, "input": call.function.arguments} for call in calls] or response.message.content,
                response.prompt_eval_count, response.eval_count, None,
            )
        record_usage(response.prompt_eval_count, response.eval_count)
        if len(calls) != 1:
            return None
        call = calls[0]
        if not isinstance(call.function.arguments, dict):
            return None
        return ToolRequest(call.function.name, dict(call.function.arguments))


class SupportAgent:
    """질문 하나를 받아 주문 처리 또는 정책 답변으로 처리하는 에이전트."""

    def __init__(
        self,
        store: OrderProductStore,
        router: OrderRouter,
        policy_chunks: list[PolicyChunk],
        policy_rag: PolicyRAG | None = None,
    ) -> None:
        self.store = store
        self.router = router
        self.chunks = {chunk.chunk_id: chunk for chunk in policy_chunks}
        self.policy_rag = policy_rag

    def _citations(self, *chunk_ids: str) -> tuple[Citation, ...]:
        """청크 ID 목록을 인용 객체로 바꾼다. 없는 ID면 KeyError가 나서 오타를 바로 잡을 수 있다."""
        return tuple(
            Citation(self.chunks[item].policy_id, item, self.chunks[item].source_path)
            for item in chunk_ids
        )

    def _policy_result(self, answer: RagAnswer) -> AgentResult:
        """정책 RAG 결과를 에이전트 결과 형식으로 바꾼다. 코드가 덧붙인 조건은 실행 내역에 남긴다."""
        trace = tuple(
            ToolTrace("check_required_conditions", {"chunk_id": item.chunk_id}, f"added_condition={item.name}")
            for item in answer.added_conditions
        )
        return AgentResult(answer.answer, answer.abstained, answer.reason or "policy_answer", None, trace, answer.citations)

    def run(self, question: str, as_of: date | None = None) -> AgentResult:
        """질문을 처리한다.

        주문 질문의 처리 순서
        1. 라우터 LLM이 제안한 도구 호출을 검증한다 (주문 ID가 질문과 같은지, 요청 종류가 허용 값인지).
        2. 주문을 조회하고, 필요하면 상품도 조회한다.
        3. 기준 날짜를 정한다 (질문에 "YYYY-MM-DD 기준"이 있으면 그 날짜, 없으면 as_of, 그것도 없으면 오늘).
        4. 환불·취소·교환 규칙으로 판단하고, 판단 결과에 맞는 답변과 인용을 만든다.
        각 단계의 조회·판단 내역은 trace에 남긴다.
        """
        with observe("answer-support-question", "agent", input=question) as step:
            result = self._run(question, as_of)
            step.update(
                output=result.answer,
                metadata={
                    "outcome": result.outcome,
                    "abstained": result.abstained,
                    "cited_chunk_ids": [item.chunk_id for item in result.citations],
                },
            )
            return result

    def _run(self, question: str, as_of: date | None) -> AgentResult:
        """run의 실제 처리."""
        order_ids = {item.upper() for item in ORDER_ID_RE.findall(question)}
        if not order_ids:
            if self.policy_rag is None:
                return AgentResult("주문 ID 또는 정책 질문이 필요합니다.", True, "no_order_id", None, (), ())
            return self._policy_result(self.policy_rag.answer(question))

        # 어느 주문을 묻는지 추측하지 않는다. 앞의 주문만 답하면 나머지도 확인한 것처럼 보인다.
        if len(order_ids) > 1:
            return AgentResult("주문번호가 여러 개라 한 번에 확인할 수 없습니다. 주문을 하나씩 물어봐 주세요.", True, "multiple_orders", None, (), ())

        requested_id = order_ids.pop()
        request = self.router.choose(question)
        # LLM이 주문 ID를 잘못 옮겨 적거나 정의되지 않은 요청 종류를 내면 조회하지 않고 보류한다.
        if (
            request is None
            or request.name != "get_order"
            or str(request.arguments.get("order_id")).upper() != requested_id
            or request.arguments.get("intent") not in INTENTS
        ):
            return AgentResult("주문 조회 요청을 검증할 수 없습니다.", True, "invalid_tool_request", request, (), ())

        intent = request.arguments["intent"]
        if intent == "other":
            # 작은 모델은 분명한 환불 질문도 other로 분류할 때가 있다. 요청이 하나만 적혀 있으면 그 말을 따른다.
            named = [name for name, words in REQUEST_WORDS.items() if re.search(words, question)]
            intent = named[0] if len(named) == 1 else "other"
        if intent == "other":
            return AgentResult("주문 질문은 환불, 취소, 교환 가능 여부와 주문 상태만 확인할 수 있습니다.", True, "unsupported_request", request, (), ())

        trace: list[ToolTrace] = []
        with observe("get-order", "tool", input={"order_id": requested_id}) as step:
            order = self.store.get_order(requested_id)
            step.update(output=order, metadata={"found": order is not None})
        order_summary = (
            f"status={order.status};product_id={order.product_id};delivered_at={order.delivered_at};"
            f"used={order.used};seal_opened={order.seal_opened};"
            f"custom_production_started={order.custom_production_started};digital_redeemed={order.digital_redeemed}"
            if order else "not_found"
        )
        trace.append(ToolTrace("get_order", {"order_id": requested_id}, order_summary))
        if order is None:
            return AgentResult("해당 주문을 찾을 수 없어 상태를 확인할 수 없습니다.", True, "order_not_found", request, tuple(trace), ())

        # 배송 위치는 송장·택배사 데이터가 없어 확인할 수 없다. 주문 상태만 알려 주고 보류한다.
        if intent == "delivery":
            return AgentResult(
                f"{order.order_id}의 주문 상태는 {order.status}입니다. 송장번호와 택배사 위치 정보가 없어 정확한 현재 위치는 확인할 수 없습니다.",
                True,
                "tracking_unavailable",
                request,
                tuple(trace),
                self._citations("policy_shipping_v1::04"),
            )

        # 상품 정보는 판단에 필요할 때만 조회한다 (환불, 교환, 준비 중 주문 취소, 주문제작 확인).
        product: Product | None = None
        if intent in ("refund", "exchange") or order.status == "PREPARING" or order.custom_production_started:
            with observe("get-product", "tool", input={"product_id": order.product_id}) as step:
                product = self.store.get_product(order.product_id)
                step.update(output=product, metadata={"found": product is not None})
            product_summary = (
                f"is_custom={product.is_custom};is_hygiene={product.is_hygiene};is_digital={product.is_digital}"
                if product else "not_found"
            )
            trace.append(ToolTrace("get_product", {"product_id": order.product_id}, product_summary))
            if product is None:
                return AgentResult("상품 정보를 찾을 수 없어 판단을 보류합니다.", True, "product_not_found", request, tuple(trace), ())

        explicit_date = AS_OF_RE.search(question)
        try:
            effective_date = date.fromisoformat(explicit_date.group(1) or explicit_date.group(2)) if explicit_date else (as_of or date.today())
        except ValueError:
            # 2026-02-30처럼 형식은 맞지만 존재하지 않는 날짜
            return AgentResult("질문의 기준 날짜를 확인할 수 없습니다.", True, "invalid_date", request, tuple(trace), ())
        # 하자·오배송은 어느 한쪽만 알아채도 확인으로 넘긴다. 잘못 넘겨도 보류라서 안전한 쪽이다.
        special_review = requires_special_review(question) or request.arguments.get("seller_fault") == "yes"
        if intent in ("refund", "exchange"):
            assert product is not None
            check = check_refund_eligibility if intent == "refund" else check_exchange_eligibility
            # 가능이나 불가는 라우터와 질문의 표현이 어긋나지 않을 때만 확정하고, 어긋나면 고객에게 확인한다.
            components = customer_components(question, request.arguments.get("components"), gifts_required=intent == "refund")
            missing = components == "missing"
            damaged = request.arguments.get("damaged") == "yes"
            opened = product.is_hygiene and not order.seal_opened and mentions_opened_seal(question)
            conditions = {
                "components_confirmed": components == "complete",
                "components_missing": missing,
                "resale_damage_reported": damaged,
                "condition_unclear": opened or (not damaged and mentions_damage(question)),
                "special_review_requested": special_review or ((missing or damaged) and mentions_arrival(question)),
            }
            with observe(f"check-{intent}-eligibility", "tool", input={"as_of": effective_date.isoformat()}) as step:
                assessment = check(order, product, effective_date, **conditions)
                step.update(metadata={"status": assessment.status, "reason": assessment.reason})
            trace.append(ToolTrace(f"check_{intent}_eligibility", {
                "order_id": order.order_id,
                "product_id": product.product_id,
                "as_of": effective_date.isoformat(),
                **conditions,
            }, assessment.reason))
            return self._return_result(intent, order, product, assessment, request, trace, question, effective_date)

        partial = is_partial_cancel(question)
        with observe("check-cancel-eligibility", "tool", input={"order_id": order.order_id}) as step:
            assessment = check_cancel_eligibility(order, product, special_review_requested=special_review, partial_requested=partial)
            step.update(metadata={"status": assessment.status, "reason": assessment.reason})
        trace.append(ToolTrace("check_cancel_eligibility", {
            "order_id": order.order_id, "special_review_requested": special_review, "partial_requested": partial,
        }, assessment.reason))
        return self._cancel_result(order, product, assessment, request, trace)

    def _return_result(
        self, intent: str, order: Order, product: Product, assessment: Assessment,
        request: ToolRequest, trace: list[ToolTrace], question: str, as_of: date,
    ) -> AgentResult:
        """환불·교환 판단 결과(reason)별 답변 문구와 근거 정책 청크를 고른다.

        문구를 LLM이 아니라 코드로 만들어서, 규칙 판단과 다른 내용의 답변이 나갈 수 없게 한다.
        환불 정책과 교환 정책은 1~4항과 6항이 같은 주제라 인용할 조항 번호도 같이 쓴다.
        """
        policy, word = f"policy_{intent}_v1", "환불" if intent == "refund" else "교환"
        # 교환 정책은 구성품만 요구하고 사은품은 말하지 않는다.
        items = "구성품·사은품" if intent == "refund" else "구성품"
        prefix = f"{order.order_id} 주문 상품 {product.name}({product.product_id}): "
        delivered = order.delivered_at.isoformat() if order.delivered_at else "미확인"
        hygiene_state = " 위생 상품의 보호 포장도 기록상 미개봉입니다." if product.is_hygiene and not order.seal_opened else ""
        components_state = "구성품과 사은품" if "사은품" in question else "구성품"
        use_state = "주문 기록에 사용 이력이 있고 " if order.used else ""
        # reason → (답변 문구, 인용할 정책 청크 ID)
        cases = {
            "refund_request_allowed": (f"배송 완료일이 {delivered}이고 기록상 미사용입니다.{hygiene_state} 질문에서 {components_state} 보존을 전제로 했으며 {as_of} 기준 신청 기간 내이므로 단순 변심 환불 신청이 가능합니다. 세탁·오염·훼손이 없고 상품 페이지에 별도 조건이 없는 경우입니다. 최종 환불은 반품 검수 후 진행됩니다.", (f"{policy}::01", f"{policy}::02")),
            "exchange_stock_unknown": (f"배송 완료일이 {delivered}이고 {as_of} 기준 교환 신청 기간 내입니다. 다만 재고 정보가 없어 교환 가능 여부를 확정할 수 없습니다. 원하는 색상이나 사이즈의 재고가 있으면 신청할 수 있고, 단순 변심이면 왕복 배송비는 고객이 부담합니다. 가격이 다른 상품으로는 바로 교환할 수 없어 환불 후 다시 주문해야 합니다.", (f"{policy}::01", f"{policy}::02", f"{policy}::05")),
            "custom_product": (f"주문제작 상품이라 단순 변심 {word} 신청이 불가합니다.", (f"{policy}::04", "policy_product_restrictions_v1::02")),
            "hygiene_seal_opened": (f"위생 상품의 보호 포장이 개봉되어 단순 변심 {word} 신청이 불가합니다.", (f"{policy}::04", "policy_product_restrictions_v1::03")),
            "digital_redeemed": ("디지털 코드가 사용되어 단순 변심 환불 신청이 불가합니다.", (f"{policy}::04", "policy_product_restrictions_v1::04")),
            "resale_damage": (f"{use_state}질문에서 세탁·오염·훼손이 있다고 했습니다. 재판매가 어려운 상품은 단순 변심 {word} 신청이 불가합니다.", (f"{policy}::04",)),
            "used_condition_unknown": (f"사용 이력이 있지만 재판매 가능 상태는 확인되지 않아 {word} 가능 여부를 확정할 수 없습니다.", (f"{policy}::02", f"{policy}::04")),
            "refund_window_expired": (f"{as_of} 기준 일반 상품의 7일 {word} 신청 기간을 지나 단순 변심 {word} 신청이 불가합니다.", (f"{policy}::01",)),
            "refund_window_not_started": (f"배송 완료일 다음 날부터 신청 기간이 시작되므로 {as_of} 기준으로는 {word} 가능 여부를 확정할 수 없습니다.", (f"{policy}::01",)),
            "delivery_unknown": (f"배송 완료일이 확인되지 않아 {word} 신청 기간을 판단할 수 없습니다.", (f"{policy}::01",)),
            "components_missing": (f"질문에서 {items} 일부가 없다고 했습니다. 모두 있어야 하므로 단순 변심 {word} 신청이 불가합니다.", (f"{policy}::02",)),
            "components_unknown": (f"{items} 보존 여부를 확인해야 {word} 신청 가능 여부를 판단할 수 있습니다.", (f"{policy}::02",)),
            "condition_unclear": (f"세탁·오염·훼손이나 보호 포장 개봉이 있었는지 확인해야 {word} 신청 가능 여부를 판단할 수 있습니다.", (f"{policy}::02", f"{policy}::04")),
            "confirmed_company_fault": ("회사 귀책이 확인되어 환불 신청이 가능하며 반품 배송비는 MoaShop이 부담합니다.", (f"{policy}::03",)),
            "special_condition_unverified": (f"하자·오배송 확인 또는 상품별 개별 조건 검토가 필요해 현재 {word} 가능 여부를 확정할 수 없습니다.", (f"{policy}::03", f"{policy}::06")),
        }
        text, chunk_ids = cases[assessment.reason]
        # 위생 상품이 환불 가능하면 위생 상품 제한 조항도 함께 인용한다.
        if assessment.reason == "refund_request_allowed" and product.is_hygiene:
            chunk_ids += ("policy_product_restrictions_v1::03",)
        # 하자·오배송이라는 말을 알아채지 못했을 때도 불가로 끝나지 않게 정책의 예외를 항상 알린다.
        if assessment.status == "ineligible":
            text += " 받을 때부터 문제가 있었다면 하자·오배송으로 따로 확인해야 합니다."
            chunk_ids += (f"{policy}::03",)
        # 상품 상태만 확인하면 교환할 수 있다고 읽히지 않게 재고 조건을 함께 알린다.
        if intent == "exchange" and assessment.reason in ("components_unknown", "condition_unclear", "used_condition_unknown"):
            text += " 교환하려면 원하는 옵션의 재고도 있어야 합니다."
            chunk_ids += (f"{policy}::05",)
        return AgentResult(prefix + text, assessment.status == "needs_review", assessment.reason, request, tuple(trace), self._citations(*chunk_ids))

    def _cancel_result(
        self, order: Order, product: Product | None, assessment: Assessment,
        request: ToolRequest, trace: list[ToolTrace],
    ) -> AgentResult:
        """취소 판단 결과(reason)별 답변 문구와 근거 정책 청크를 고른다."""
        if assessment.reason == "custom_production_started":
            text = f"{order.order_id}은 주문제작 상품의 제작이 시작되어 일반 취소 요청이 불가합니다. 제작이 잘못됐거나 하자가 있다면 따로 확인해야 합니다."
            chunks = ("policy_cancel_v1::02", "policy_product_restrictions_v1::02")
        elif assessment.reason == "cancel_request_allowed":
            detail = f"{order.order_id}: "
            if product:
                detail += f"상품은 {product.name}({product.product_id})입니다. "
                detail += "주문제작 상품이지만 제작 시작 전입니다. " if product.is_custom else "주문제작 상품이 아닙니다. "
            text = f"{detail}주문 상태는 {order.status}이며 전체 취소 요청이 가능합니다. 실제 취소는 실행하지 않았습니다."
            chunks = ("policy_cancel_v1::01",)
        elif assessment.reason == "already_shipped":
            text = f"{order.order_id}는 {order.status} 상태이므로 일반 취소 대신 반품/환불 절차를 확인해야 합니다."
            chunks = ("policy_cancel_v1::01",)
        elif assessment.reason == "partial_cancel_unsupported":
            text = f"{order.order_id}의 주문 상태는 {order.status}입니다. 주문 전체 취소만 확인할 수 있고, 일부 상품만 취소할 수 있는지는 확인할 수 없습니다."
            chunks = ("policy_cancel_v1::03",)
        elif assessment.reason == "special_condition_unverified":
            text = f"{order.order_id}는 하자·오배송 확인 또는 상품별 개별 조건 검토가 필요해 현재 취소 가능 여부를 확정할 수 없습니다."
            chunks = ("policy_cancel_v1::02", "policy_product_restrictions_v1::01")
        elif assessment.reason == "unknown_order_status":
            text = f"{order.order_id}의 주문 상태 {order.status}는 현재 취소 정책의 상태에 해당하지 않아 판단을 보류합니다."
            chunks = ("policy_cancel_v1::01",)
        else:
            text = f"{order.order_id}의 상품 정보를 확인하지 못해 취소 가능 여부를 판단할 수 없습니다."
            chunks = ("policy_cancel_v1::02",)
        return AgentResult(text, assessment.status == "needs_review", assessment.reason, request, tuple(trace), self._citations(*chunks))
