"""환불·취소 신청 가능 여부를 판단하는 확정적 규칙.

LLM에 맡기지 않고 Python 규칙으로만 판단해서, 같은 주문·같은 날짜에는 항상 같은 결과가 나온다.
결과는 "신청 가능 여부"까지만 말하며, 실제 환불·취소를 승인하거나 실행하지 않는다.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date

from supportops.structured import Order, Product


@dataclass(frozen=True)
class Assessment:
    """규칙 판단 결과. reason은 답변 문구와 인용 정책을 고르는 키로 쓰인다."""

    status: str  # eligible(가능), ineligible(불가), needs_review(확인 필요) 중 하나
    reason: str


def customer_components(question: str, routed: object, *, gifts_required: bool = True) -> str:
    """고객이 밝힌 구성품 상태를 complete(모두 있음), missing(없음), unknown(모름) 중 하나로 정한다.

    routed는 라우터가 뽑은 값이다. 작은 모델은 고객이 말하지 않은 것도 채워 넣을 때가 있어서,
    질문의 표현도 같은 뜻일 때만 받아들이고 추측이나 가정이면 모름으로 둔다.
    """
    items = "구성품|부속품|사은품" if gifts_required else "구성품|부속품"
    text = re.sub(r"(?:누락|빠짐|빠진\s?(?:것|거))\s?없이", "", question)
    # "환불 받을 수 있을까요?"처럼 질문 어미의 "있을/있는지"는 구성품 불확실 표현으로 보지 않는다.
    cleaned = re.sub(r"수\s*있(?:을까요?|는지)", "", text)
    if re.search(r"아마|것\s?같|있을(?!까요?)|있는지|모르|확인\s?(?:못|안)", cleaned):
        return "unknown"
    # "구성품은 다 있고 흠집은 없어요"의 "없"을 구성품에 붙여 읽지 않게 "있"을 넘어가지 않는다.
    absent = re.search(rf"(?:{items})(?:(?!있).){{0,30}}(?:없|빠[졌진]|버[렸리]|잃|분실|썼|써\s?버|줬|먹)", text)
    present = re.search(rf"(?:{items}).{{0,20}}(?:있(?:어(?!야)|습|고|는데|음|으니|네|구)|챙겨|챙겼|보관|그대로)", text)
    if routed == "missing" and absent:
        return "missing"
    return "complete" if routed == "complete" and present and not absent else "unknown"


def mentions_damage(question: str) -> bool:
    """세탁·오염·훼손을 말하는 표현이 있는지 본다. 부정하는 문장도 걸릴 수 있어 불가의 근거로는 쓰지 않는다."""
    return bool(re.search(
        r"오염(?:됐|되었|되어)|세탁했|빨았|묻었|찢어[졌져]|(?:얼룩|흠집|스크래치)[이가]?\s?(?:생[겼긴겨]|났|졌|있[어습])|재판매.{0,5}어려", question,
    ))


def mentions_opened_seal(question: str) -> bool:
    """보호 포장을 뜯었다는 표현이 있는지 본다. 주문 기록에 아직 반영되지 않았을 수 있어 확인하는 데 쓴다."""
    return bool(re.search(r"(?<!안 )(?:뜯(?!지)|벗[겼겨])|(?<!미)(?<!안 )개봉(?!하지|\s?안|\s?전)", question))


def mentions_arrival(question: str) -> bool:
    """상품을 받았을 때의 상태를 말하는 표현이 있는지 본다.

    받을 때부터 훼손되거나 빠져 있었다면 고객 책임이 아니므로 불가로 답하지 않고 확인을 요청해야 한다.
    """
    return bool(re.search(
        r"(?:받아|열어|뜯어|꺼내)\s?보니|받자마자|처음부터|받았는데|수령했는데"
        r"|(?:채로|안|빠져|깨져|찢어져|묻어|젖어|배송|택배.{0,6})\s?왔|도착",
        question,
    ))


def is_partial_cancel(question: str) -> bool:
    """주문의 일부만 취소하려는 질문인지 본다. 이 서비스는 주문 전체 취소만 판단한다."""
    return bool(re.search(r"부분\s*취소|(?:일부|하나|것|한\s?[개벌장]|\d+\s?[개벌장])만.{0,8}(?:취소|빼)", question))


def requires_special_review(question: str) -> bool:
    """하자·오배송 주장이나 상품별 개별 조건 언급이 있어 사람이 확인해야 하는지 판단한다."""
    if re.search(r"하자|불량|오배송|고장|파손|깨[져진]|잘못\s?(?:왔|온|보내|배송)|다른.{0,8}(?:왔|온\s|보냈|배송됐)", question):
        return True
    # "개별 조건이 없다"처럼 조건이 없다고 밝힌 경우는 검토 대상에서 뺀다.
    if re.search(r"(?:개별|별도).{0,8}조건.{0,5}(?:없|미기재)", question):
        return False
    return bool(re.search(r"(?:상품\s*페이지|개별|별도).{0,12}조건|(?:특가|세일|이벤트|프로모션|페이지).{0,20}(?:불가|제한|안\s?[된돼되])", question))


def check_refund_eligibility(
    order: Order,
    product: Product,
    as_of: date,
    *,
    components_confirmed: bool,
    resale_damage_reported: bool,
    components_missing: bool = False,
    condition_unclear: bool = False,
    company_fault_confirmed: bool = False,
    special_review_requested: bool = False,
) -> Assessment:
    """단순 변심 환불을 신청할 수 있는지 판단한다 (최종 환불 승인이 아님).

    위에서부터 먼저 걸리는 조건이 결과가 된다. 회사 귀책 → 개별 검토 → 상품 종류별 제한
    → 상품 상태 → 신청 기간(배송 완료 다음 날부터 7일) → 구성품 확인 순서다.
    """
    if company_fault_confirmed:
        return Assessment("eligible", "confirmed_company_fault")
    if special_review_requested:
        return Assessment("needs_review", "special_condition_unverified")
    # 주문제작·위생·디지털 상품은 상품 종류만으로 단순 변심 환불이 제한된다.
    if product.is_custom:
        return Assessment("ineligible", "custom_product")
    if product.is_hygiene and order.seal_opened:
        return Assessment("ineligible", "hygiene_seal_opened")
    if product.is_digital and order.digital_redeemed:
        return Assessment("ineligible", "digital_redeemed")
    if resale_damage_reported:
        return Assessment("ineligible", "resale_damage")
    # 사용 이력만으로는 재판매 가능 여부를 알 수 없어 불가가 아니라 확인 필요로 둔다.
    if order.used:
        return Assessment("needs_review", "used_condition_unknown")
    if order.status != "DELIVERED" or order.delivered_at is None:
        return Assessment("needs_review", "delivery_unknown")
    days = (as_of - order.delivered_at).days
    if days > 7:
        return Assessment("ineligible", "refund_window_expired")
    if days < 1:
        return Assessment("needs_review", "refund_window_not_started")
    if condition_unclear:
        return Assessment("needs_review", "condition_unclear")
    if components_missing:
        return Assessment("ineligible", "components_missing")
    if not components_confirmed:
        return Assessment("needs_review", "components_unknown")
    return Assessment("eligible", "refund_request_allowed")


def check_exchange_eligibility(
    order: Order,
    product: Product,
    as_of: date,
    *,
    components_confirmed: bool,
    resale_damage_reported: bool,
    components_missing: bool = False,
    condition_unclear: bool = False,
    special_review_requested: bool = False,
) -> Assessment:
    """단순 변심 교환을 신청할 수 있는지 판단한다.

    기간, 상품 상태, 구성품 조건은 환불 정책과 같아 환불 규칙을 그대로 쓴다.
    재고 데이터가 없어서 조건을 모두 만족해도 가능하다고 확정하지 않는다.
    """
    # 디지털 상품의 교환은 정책에 없다.
    if product.is_digital:
        return Assessment("needs_review", "special_condition_unverified")
    assessment = check_refund_eligibility(
        order, product, as_of,
        components_confirmed=components_confirmed,
        resale_damage_reported=resale_damage_reported,
        components_missing=components_missing,
        condition_unclear=condition_unclear,
        special_review_requested=special_review_requested,
    )
    return Assessment("needs_review", "exchange_stock_unknown") if assessment.status == "eligible" else assessment


def check_cancel_eligibility(
    order: Order, product: Product | None, *, special_review_requested: bool = False, partial_requested: bool = False
) -> Assessment:
    """전체 주문 취소를 요청할 수 있는지 판단한다. 취소를 실행하지는 않는다.

    결제 완료(PAID)·상품 준비 중(PREPARING) 상태만 취소 대상이고,
    이미 발송된 주문은 취소 대신 반품 절차로 안내한다.
    """
    if special_review_requested:
        return Assessment("needs_review", "special_condition_unverified")
    if order.status in {"SHIPPED", "DELIVERED"}:
        return Assessment("ineligible", "already_shipped")
    if order.status not in {"PAID", "PREPARING"}:
        return Assessment("needs_review", "unknown_order_status")
    if order.custom_production_started:
        return Assessment("ineligible", "custom_production_started")
    # 준비 중인 주문은 주문제작 여부를 상품 정보로 확인해야 해서 상품이 없으면 판단을 보류한다.
    if order.status == "PREPARING" and product is None:
        return Assessment("needs_review", "product_unknown")
    if partial_requested:
        return Assessment("needs_review", "partial_cancel_unsupported")
    return Assessment("eligible", "cancel_request_allowed")
