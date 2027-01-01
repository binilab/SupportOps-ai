"""SupportAgent의 주문 도구 호출 흐름과 환불/취소 자격 판정 규칙(결정론적 Python 규칙)을 검증한다."""

from __future__ import annotations

from dataclasses import replace
from datetime import date
from pathlib import Path

import pytest

from supportops.agent import SupportAgent, ToolRequest
from supportops.eligibility import (
    Assessment,
    check_cancel_eligibility,
    check_exchange_eligibility,
    check_refund_eligibility,
    customer_components,
    is_partial_cancel,
    mentions_damage,
    requires_special_review,
)
from supportops.lexical import load_policy_chunks
from supportops.product_problems import mentions_product_problem
from supportops.structured import StructuredStore, parse_bool

ROOT = Path(__file__).resolve().parents[1]
AS_OF = date(2026, 10, 5)


def store() -> StructuredStore:
    """테스트용 CSV 데이터로 StructuredStore를 만든다."""
    return StructuredStore(ROOT / "data/raw/structured/orders.csv", ROOT / "data/raw/structured/products.csv")


class FakeRouter:
    """LLM 없이 고정된 도구 요청을 돌려주는 가짜 라우터."""
    def __init__(self, request: ToolRequest | None) -> None:
        """라우터가 반환할 도구 요청을 저장한다."""
        self.request = request

    def choose(self, question: str) -> ToolRequest | None:
        """질문과 무관하게 미리 정한 도구 요청을 반환한다."""
        return self.request


def agent(order_id: str, intent: object, **state: str) -> SupportAgent:
    """지정한 주문 ID, 의도, 상품 상태로 get_order를 호출하는 가짜 라우터를 쓴 에이전트를 만든다."""
    return SupportAgent(
        store(), FakeRouter(ToolRequest("get_order", {"order_id": order_id, "intent": intent, **state})),
        load_policy_chunks(ROOT / "data/raw/policies", ROOT),
    )


def test_structured_records_and_invalid_bool() -> None:
    """주문/상품 CSV 로딩, 없는 주문 조회, 잘못된 불리언 값 처리를 확인한다."""
    data = store()
    assert len(data.orders) == 10 and len(data.products) == 10
    assert data.get_order("ORD-1001").product_id == "P-1001"
    assert data.get_order("ORD-9999") is None
    assert data.get_product("P-1004").is_hygiene
    with pytest.raises(ValueError, match="Invalid boolean"):
        parse_bool("maybe")


def test_refund_rules_keep_unknown_condition_separate_from_damage() -> None:
    """사용 상태 미확인과 재판매 손상을 구분하고, 업체 과실 및 특수 조건 검토 감지가 동작하는지 확인한다."""
    data = store()
    order = data.get_order("ORD-1007")
    product = data.get_product("P-1001")
    assert check_refund_eligibility(order, product, AS_OF, components_confirmed=True, resale_damage_reported=False).reason == "used_condition_unknown"
    assert check_refund_eligibility(order, product, AS_OF, components_confirmed=True, resale_damage_reported=True).reason == "resale_damage"
    assert check_refund_eligibility(order, product, AS_OF, components_confirmed=False, resale_damage_reported=True, company_fault_confirmed=True).reason == "confirmed_company_fault"
    assert check_refund_eligibility(order, product, AS_OF, components_confirmed=False, resale_damage_reported=False, special_review_requested=True).reason == "special_condition_unverified"
    assert requires_special_review("ORD-1004 불량이라고 주장하면 환불돼?")
    assert requires_special_review("상품 페이지의 별도 환불 조건이 있어요")
    assert not requires_special_review("별도 조건이 없으면 일반 정책을 따라?")


def test_refund_period_and_product_restrictions() -> None:
    """환불 기간 경계(배송 후 7일)와 위생 상품, 사용된 디지털 상품 제한을 확인한다."""
    data = store()
    base = data.get_order("ORD-1001")
    shirt = data.get_product("P-1001")
    assert check_refund_eligibility(base, shirt, AS_OF, components_confirmed=True, resale_damage_reported=False).status == "eligible"
    # ORD-1001은 10/1 배송이므로 10/8까지는 가능하고 10/9부터 기간이 만료된다.
    assert check_refund_eligibility(base, shirt, date(2026, 10, 8), components_confirmed=True, resale_damage_reported=False).status == "eligible"
    assert check_refund_eligibility(base, shirt, date(2026, 10, 9), components_confirmed=True, resale_damage_reported=False).reason == "refund_window_expired"
    assert check_refund_eligibility(base, shirt, AS_OF, components_confirmed=False, resale_damage_reported=False).reason == "components_unknown"
    assert check_refund_eligibility(data.get_order("ORD-1004"), data.get_product("P-1004"), AS_OF, components_confirmed=False, resale_damage_reported=False).reason == "hygiene_seal_opened"
    assert check_refund_eligibility(data.get_order("ORD-1005"), data.get_product("P-1005"), AS_OF, components_confirmed=False, resale_damage_reported=False).reason == "digital_redeemed"


def test_cancel_rules_and_workflow_tool_sequence() -> None:
    """취소 가능 여부 규칙과 에이전트가 호출하는 도구 순서를 확인한다."""
    data = store()
    assert check_cancel_eligibility(data.get_order("ORD-1003"), data.get_product("P-1003")).reason == "custom_production_started"
    assert check_cancel_eligibility(replace(data.get_order("ORD-1003"), custom_production_started=False), data.get_product("P-1003")).status == "eligible"
    assert check_cancel_eligibility(data.get_order("ORD-1003"), data.get_product("P-1003"), special_review_requested=True).reason == "special_condition_unverified"
    assert check_cancel_eligibility(data.get_order("ORD-1008"), None).status == "eligible"
    assert check_cancel_eligibility(replace(data.get_order("ORD-1002"), status="SHIPPED"), None).reason == "already_shipped"
    assert check_cancel_eligibility(replace(data.get_order("ORD-1002"), status="UNKNOWN"), None).reason == "unknown_order_status"

    paid = agent("ORD-1008", "cancel").run("ORD-1008 지금 취소 가능해?", AS_OF)
    preparing = agent("ORD-1009", "cancel").run("ORD-1009 주문 전체 취소 신청할 수 있어?", AS_OF)
    assert [item.name for item in paid.trace] == ["get_order", "check_cancel_eligibility"]
    assert [item.name for item in preparing.trace] == ["get_order", "get_product", "check_cancel_eligibility"]
    assert "실제 취소는 실행하지 않았습니다" in paid.answer


def test_agent_validates_model_arguments_and_missing_data() -> None:
    """모델이 낸 잘못된 인자와 누락된 데이터(없는 주문, 배송 추적, 불량 주장, 잘못된 날짜)에서 에이전트가 보류하는지 확인한다."""
    chunks = load_policy_chunks(ROOT / "data/raw/policies", ROOT)
    # 질문의 주문(ORD-1001)과 다른 주문 ID를 모델이 제안한 상황을 만든다.
    wrong = SupportAgent(store(), FakeRouter(ToolRequest("get_order", {"order_id": "ORD-1007", "intent": "refund"})), chunks)
    assert wrong.run("ORD-1001 환불 가능해?", AS_OF).outcome == "invalid_tool_request"
    assert wrong.run("ORD-1001 환불 가능해?", AS_OF).trace == ()

    missing = agent("ORD-9999", "refund").run("ORD-9999 환불돼?", AS_OF)
    assert missing.abstained and missing.outcome == "order_not_found"
    assert [item.name for item in missing.trace] == ["get_order"]

    shipping = agent("ORD-1002", "delivery").run("ORD-1002 배송 어디쯤 왔어?", AS_OF)
    assert shipping.abstained and shipping.outcome == "tracking_unavailable"
    assert "정확한 현재 위치는 확인할 수 없습니다" in shipping.answer

    defect = agent("ORD-1004", "refund").run("ORD-1004 마스크가 불량인데 환불돼?", AS_OF)
    assert defect.abstained and defect.outcome == "special_condition_unverified"

    invalid_date = agent("ORD-1001", "refund").run("2026-13-99 기준 ORD-1001 환불돼?", AS_OF)
    assert invalid_date.abstained and invalid_date.outcome == "invalid_date"


@pytest.mark.parametrize("question", ["ORD-1008은 취소돼요?", "ORD-1008을 취소할게요", "주문(ORD-1008)취소", "ord-1008 취소, ORD-1008이요"])
def test_order_id_with_particle_is_recognized(question: str) -> None:
    """주문번호에 조사가 붙거나 같은 번호를 두 번 써도 주문으로 처리한다. 소문자로 옮겨 적은 ID도 받는다."""
    assert agent("ord-1008", "cancel").run(question, AS_OF).outcome == "cancel_request_allowed"


@pytest.mark.parametrize("question", ["XORD-1008 취소", "ORD-1008A 취소"])
def test_other_codes_are_not_read_as_order_ids(question: str) -> None:
    assert agent("ORD-1008", "cancel").run(question, AS_OF).outcome == "no_order_id"


def test_multiple_orders_are_not_answered_with_only_the_first() -> None:
    """주문번호가 둘이면 앞의 주문만 답하지 않고 하나씩 물어 달라고 한다."""
    result = agent("ORD-1001", "cancel").run("ORD-1001이랑 ORD-1008 둘 다 취소해 주세요", AS_OF)
    assert result.abstained and (result.outcome, result.trace) == ("multiple_orders", ())


@pytest.mark.parametrize(("intent", "outcome"), [
    ("other", "unsupported_request"),
    ("shippinging", "invalid_tool_request"),
    (["cancel"], "invalid_tool_request"),
])
def test_unknown_requests_are_held(intent: object, outcome: str) -> None:
    """정해 둔 요청이 아니면 취소나 환불로 추측하지 않는다. 모델이 문자열이 아닌 값을 내도 오류가 나지 않는다."""
    result = agent("ORD-1008", intent).run("ORD-1008 카드 말고 계좌이체로 바꿀래요", AS_OF)
    assert result.abstained and (result.outcome, result.trace) == (outcome, ())


def test_only_a_stated_reference_date_changes_the_period() -> None:
    """수령일로 말한 날짜는 기준일로 쓰지 않고, "기준"이 붙은 날짜만 쓴다."""
    refund = agent("ORD-1001", "refund", components="complete")
    received = refund.run("2026-10-01에 받은 ORD-1001을 환불할게요. 구성품은 모두 있어요", AS_OF)
    assert received.outcome == "refund_request_allowed" and "2026-10-05 기준" in received.answer
    for question in ("2026-10-09 기준으로 ORD-1001은 환불되나요?", "ORD-1001 기준일은 2026-10-09로 잡아 주세요. 환불되나요?"):
        late = refund.run(question + " 구성품은 모두 있어요", AS_OF)
        assert late.outcome == "refund_window_expired" and "2026-10-09 기준" in late.answer


@pytest.mark.parametrize(("question", "routed", "expected"), [
    ("구성품과 사은품이 모두 있어요", "complete", "complete"),
    ("구성품 빠짐없이 다 있어요", "complete", "complete"),
    ("구성품이 모두 없어졌어요", "missing", "missing"),
    # 모델이 틀리게 뽑아도 환불 가능으로 이어지지 않아야 하는 경우
    ("구성품이 모두 없어졌어요", "complete", "unknown"),
    ("구성품은 있는데 사은품이 없어요", "complete", "unknown"),
    ("구성품이 모두 있는지 모르겠어요", "complete", "unknown"),
    ("색이 마음에 안 들어요", "complete", "unknown"),
    ("색이 마음에 안 들어요", "missing", "unknown"),
    ("구성품이 모두 있어요", ["complete"], "unknown"),
    ("구성품은 아마 다 있을 거예요", "complete", "unknown"),
    ("구성품도 같이 보내야 하나요?", "complete", "unknown"),
    ("구성품이 어디 있는지 아직 확인 못 했어요", "missing", "unknown"),
    ("구성품 모두 누락 없이 보관했어요", "complete", "complete"),
    ("구성품은 다 있고 흠집은 하나도 없어요", "complete", "complete"),
    ("사은품은 동생 줬어요", "missing", "missing"),
    # 정중한 질문 어미의 "있을까요"는 구성품 불확실 표현으로 읽지 않는다.
    ("ORD-1001 구성품과 사은품 다 있는데 환불 받을 수 있을까요?", "complete", "complete"),
    ("ORD-1001 사은품 버렸는데 환불 받을 수 있을까요?", "missing", "missing"),
])
def test_routed_components_need_support_in_the_question(question: str, routed: object, expected: str) -> None:
    """라우터가 뽑은 구성품 상태는 질문에 근거가 있을 때만 받아들인다."""
    assert customer_components(question, routed) == expected


@pytest.mark.parametrize(("question", "state", "outcome"), [
    ("ORD-1001 구성품 하나를 버렸는데 환불돼요?", {"components": "missing"}, "components_missing"),
    ("ORD-1001 구성품은 다 있는데 커피를 쏟았어요. 환불돼요?", {"components": "complete", "damaged": "yes"}, "resale_damage"),
    # 라우터가 훼손을 빼먹어도 질문에 표현이 있으면 가능으로 답하지 않는다.
    ("ORD-1001 구성품은 다 있고 한 번 빨았어요. 환불돼요?", {"components": "complete"}, "condition_unclear"),
    ("ORD-1001 구성품은 다 있고 얼룩이 생긴 적은 없어요. 환불돼요?", {"components": "complete", "damaged": "no"}, "condition_unclear"),
    # 주문 기록은 미개봉이지만 고객은 뜯었다고 말한다.
    ("ORD-1010 구성품은 다 있고 보호 필름만 벗겨 봤어요. 환불돼요?", {"components": "complete"}, "condition_unclear"),
    ("ORD-1010 뜯지 않았고 구성품도 다 있어요. 환불돼요?", {"components": "complete"}, "refund_request_allowed"),
    ("ORD-1001 구성품은 다 있어요. 특가 상품은 반품이 안 된다던데 환불돼요?", {"components": "complete"}, "special_condition_unverified"),
    # 하자라는 말을 라우터만 알아채도 기간 만료로 거절하지 않는다.
    ("ORD-1006 처음 꺼냈는데 밑단 박음질이 안 돼 있어요. 환불돼요?", {"seller_fault": "yes"}, "special_condition_unverified"),
    # 받을 때부터 그랬다는 말이 있으면 고객 책임으로 단정하지 않는다.
    ("ORD-1001 받아 보니 소매가 뜯어져 있어요. 환불돼요?", {"damaged": "yes"}, "special_condition_unverified"),
    ("ORD-1001 사은품이 빠진 채로 왔어요. 환불돼요?", {"components": "missing"}, "special_condition_unverified"),
    ("ORD-1001 고장난 게 왔어요. 환불해 주세요", {}, "special_condition_unverified"),
    # 하자라고 하지 않아도 상품 문제를 말하면 기간 만료로 거절하지 않는다.
    ("ORD-1006 새 바지인데 냄새가 너무 심해요. 환불돼요?", {}, "special_condition_unverified"),
    # 고객이 냈다고 밝힌 훼손은 그대로 훼손 규칙을 따른다.
    ("ORD-1001 구성품은 다 있는데 제가 못에 걸려 구멍을 냈어요. 환불돼요?", {"components": "complete", "damaged": "yes"}, "resale_damage"),
    # "갔다 왔는데"처럼 배송 도착과 무관한 "왔"은 상품 도착 표현으로 보지 않는다.
    ("ORD-1001 여행 갔다 왔는데 사은품 버렸어요. 환불돼요?", {"components": "missing"}, "components_missing"),
])
def test_refund_uses_the_stated_condition(question: str, state: dict[str, str], outcome: str) -> None:
    """고객이 말한 구성품과 상품 상태에 맞게 판단한다."""
    assert agent(question.split()[0], "refund", **state).run(question, AS_OF).outcome == outcome


def test_exchange_does_not_require_gifts() -> None:
    """교환 정책은 구성품만 요구하므로 사은품을 썼다고 교환 불가로 답하지 않는다."""
    result = agent("ORD-1001", "exchange", components="missing").run("ORD-1001 사은품 과자는 먹었어요. 다른 색으로 교환돼요?", AS_OF)
    assert result.outcome == "components_unknown"


def test_mentioned_word_does_not_override_other() -> None:
    """취소라는 말이 나와도 취소 요청이 아니면 취소 가능으로 답하지 않는다."""
    result = agent("ORD-1008", "other").run("ORD-1008 취소하려는 게 아니라 현금영수증만 받고 싶어요", AS_OF)
    assert result.abstained and result.outcome == "unsupported_request"


def test_negated_expressions_are_not_damage_or_defects() -> None:
    for question in ("오염되지 않았어요", "세탁은 안 했어요", "스크래치가 없어요"):
        assert not mentions_damage(question)
    assert not requires_special_review("다른 색으로 바꾸고 싶어요")


@pytest.mark.parametrize("question", [
    "세탁했더니 물이 많이 빠졌어요", "바르고 나서 두드러기가 났어요", "접시에 금이 가 있어요", "소파에서 냄새가 심하게 나요", "충전이 안 돼요",
    # "없다", "안", "동안"이 있어도 문제가 없다는 뜻이 아닌 말
    "얼룩이 안 지워져요", "냄새가 없어지지 않아요", "신는 동안 벗겨졌어요",
])
def test_problems_are_noticed_without_the_word_defect(question: str) -> None:
    """실제 상담에 자주 나온 말은 하자나 불량이라고 하지 않아도 상품 문제로 본다."""
    assert mentions_product_problem(question) and not requires_special_review(question)


@pytest.mark.parametrize("question", [
    # 문제가 없다고 하거나 가정하는 말
    "냄새는 안 나요", "찢어지지 않았고 꺼짐 현상도 없어요", "단추도 안 떨어졌고 새 상품이에요", "얼룩이나 구멍은 없어요",
    "트러블이 생길까 봐 아직 안 썼고, 찍힘이 있으면 안 된다는 것도 알아요",
    # 글자만 겹치는 낱말
    "문화상품권으로 결제했어요", "산 지 3일 된 스웨터지만 환불돼요?", "개봉제품도 환불돼요?", "물건이 새거예요", "선물이 새 상품이에요", "곰팡이 제거제랑 발열 내의를 주문했어요",
    # 상품 이야기가 아닌 말
    "가격이 떨어졌는데 차액을 받을 수 있나요?", "색상 변경해 주세요", "구성품 하나가 빠졌어요",
])
def test_similar_words_are_not_product_problems(question: str) -> None:
    """문제가 없다는 말이나 글자만 겹치는 낱말을 상품 문제로 읽지 않는다."""
    assert not mentions_product_problem(question)


def test_partial_cancel_is_held() -> None:
    """주문 전체 취소만 판단하므로 일부 취소를 전체 취소 가능으로 답하지 않는다."""
    result = agent("ORD-1009", "cancel").run("ORD-1009에서 접시 하나만 취소해 주세요", AS_OF)
    assert result.abstained and result.outcome == "partial_cancel_unsupported"
    assert is_partial_cancel("접시 중에서 파란 것만 빼 주세요")
    assert not is_partial_cancel("ORD-1008만 취소해 주세요")
    assert not is_partial_cancel("문의 하나만 드릴게요. 주문 전체 취소 가능할까요?")


@pytest.mark.parametrize(("order_id", "state", "status", "reason"), [
    ("ORD-1001", {"components": "complete"}, "needs_review", "exchange_stock_unknown"),
    ("ORD-1001", {}, "needs_review", "components_unknown"),
    ("ORD-1006", {"components": "complete"}, "ineligible", "refund_window_expired"),
    ("ORD-1003", {}, "ineligible", "custom_product"),
    ("ORD-1004", {}, "ineligible", "hygiene_seal_opened"),
    ("ORD-1005", {}, "needs_review", "special_condition_unverified"),
])
def test_exchange_never_confirms_without_stock(order_id: str, state: dict[str, str], status: str, reason: str) -> None:
    """교환은 환불과 같은 조건을 확인하되, 재고를 알 수 없어 가능하다고 확정하지 않는다."""
    result = agent(order_id, "exchange", **state).run(f"{order_id} 구성품은 있어요. 다른 색으로 교환할게요", AS_OF)
    assert (result.abstained, result.outcome) == (status == "needs_review", reason)
    assert "policy_exchange_v1" in {item.policy_id for item in result.citations}
    assert "환불 신청" not in result.answer
    if reason in ("exchange_stock_unknown", "components_unknown"):
        assert "재고" in result.answer
        # 재고 조건은 교환 정책 5항(옵션 변경)에 있다.
        assert "policy_exchange_v1::05" in {item.chunk_id for item in result.citations}
    if reason == "exchange_stock_unknown":
        assert "교환 가능 여부를 확정할 수 없습니다" in result.answer


@pytest.mark.parametrize("intent", ["refund", "exchange"])
def test_answer_wording_matches_the_assessment(intent: str) -> None:
    """판단은 불가인데 가능하다고 쓰는 식으로 결과와 답변 문구가 어긋나지 않는지 규칙이 낼 수 있는 결과마다 확인한다."""
    data, support = store(), agent("ORD-1001", intent)
    check = check_refund_eligibility if intent == "refund" else check_exchange_eligibility
    seen: dict[str, Assessment] = {}
    for order in data.orders.values():
        for day in (order.delivered_at or AS_OF, AS_OF, date(2026, 12, 1)):
            for confirmed, missing, damaged, unclear, special in ((0, 0, 0, 0, 0), (1, 0, 0, 0, 0), (0, 1, 0, 0, 0), (0, 0, 1, 0, 0), (0, 0, 0, 1, 0), (0, 0, 0, 0, 1)):
                product = data.get_product(order.product_id)
                assessment = check(
                    order, product, day, components_confirmed=bool(confirmed), components_missing=bool(missing),
                    resale_damage_reported=bool(damaged), condition_unclear=bool(unclear), special_review_requested=bool(special),
                )
                seen[assessment.reason] = assessment
                result = support._return_result(intent, order, product, assessment, support.router.request, [], day)
                assert result.citations
                assert result.abstained == (assessment.status == "needs_review")
                assert ("신청이 가능합니다" in result.answer) == (assessment.status == "eligible")
                # 고객이 구성품만 말했어도 정책이 요구하는 나머지 조건을 함께 알린다.
                if assessment.status == "eligible":
                    assert all(word in result.answer for word in ("구성품과 사은품이 모두 있고", "오염", "별도 조건이 없다면"))
                assert ("신청이 불가합니다" in result.answer) == (assessment.status == "ineligible")
                # 불가로 답할 때는 하자·오배송이면 따로 확인한다는 예외를 항상 알린다.
                assert assessment.status != "ineligible" or "하자·오배송으로 따로 확인" in result.answer
    assert len(seen) == (13 if intent == "refund" else 12)
