"""인용한 정책 조항의 필수 조건이 답변에서 빠졌는지 코드로 확인한다.

교환 재고 조건은 프롬프트와 정책 문구를 고쳐 한 번 해결했지만(docs/EXPERIMENTS.md),
다른 gemma4:12b 빌드(MLX)에서는 같은 질문에서 조건이 다시 빠졌다(2026-12-03).
조건이 분명한 항목은 모델의 문장 선택에 맡기지 않는다. 답변이 인용한 조항에 조건 문구가 있는데
답변에는 그 조건이 없으면, 정책에 적힌 조건을 문장으로 덧붙이고 무엇을 덧붙였는지 기록한다.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

from supportops.lexical import PolicyChunk


@dataclass(frozen=True)
class RequiredCondition:
    """인용 조항에 있으면 답변에도 있어야 하는 조건 하나."""

    name: str
    in_chunk: re.Pattern[str]  # 인용한 조항에 이 문구가 있으면 검사 대상
    answer_topic: re.Pattern[str]  # 답변이 이 주제를 다룰 때만 검사
    stated: re.Pattern[str]  # 답변에 이미 조건이 있는지 판단하는 문구
    note: str  # 조건이 빠졌을 때 덧붙일 문장 (정책 문구를 그대로 옮긴다)


REQUIRED_CONDITIONS: tuple[RequiredCondition, ...] = (
    RequiredCondition(
        name="exchange_same_option_stock",
        in_chunk=re.compile(r"동일 옵션의 재고가 있을 때 교환"),
        answer_topic=re.compile(r"교환"),
        stated=re.compile(r"재고"),
        note="다만 교환은 동일 옵션의 재고가 있을 때만 가능합니다.",
    ),
)


@dataclass(frozen=True)
class AddedCondition:
    """답변에 덧붙인 조건과 그 근거 청크."""

    name: str
    chunk_id: str
    note: str


def add_missing_conditions(
    answer: str,
    cited_chunks: Iterable[PolicyChunk],
    conditions: tuple[RequiredCondition, ...] = REQUIRED_CONDITIONS,
) -> tuple[str, tuple[AddedCondition, ...]]:
    """인용 조항의 필수 조건이 답변에 없으면 덧붙인 답변과 덧붙인 내역을 돌려준다."""
    chunks = list(cited_chunks)
    added: list[AddedCondition] = []
    for condition in conditions:
        if not condition.answer_topic.search(answer) or condition.stated.search(answer):
            continue
        source = next((chunk for chunk in chunks if condition.in_chunk.search(chunk.text)), None)
        if source is None:
            continue
        added.append(AddedCondition(condition.name, source.chunk_id, condition.note))
    if not added:
        return answer, ()
    return " ".join([answer.rstrip(), *(item.note for item in added)]), tuple(added)
