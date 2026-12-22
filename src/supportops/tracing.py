"""Langfuse 트레이싱. 키가 없으면 아무것도 하지 않아 테스트와 로컬 실행에 영향이 없다.

서비스 로그와 같은 원칙으로, 기본 설정에서는 질문·답변·주문 내용을 보내지 않고
단계, 순위, 점수, 토큰, 비용, 결과 코드만 보낸다. 합성 데이터로 실패를 분석할 때처럼
원문이 필요하면 SUPPORTOPS_TRACE_CONTENT=true로 켠다.
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from functools import lru_cache
from typing import Any, Iterator

from langfuse import Langfuse

# 원문이 들어갈 수 있어 SUPPORTOPS_TRACE_CONTENT가 켜졌을 때만 보내는 항목
CONTENT_FIELDS = ("input", "output")


@lru_cache(maxsize=1)
def get_client() -> Langfuse | None:
    """키가 모두 있을 때만 Langfuse 클라이언트를 한 번 만든다."""
    if not (os.environ.get("LANGFUSE_PUBLIC_KEY") and os.environ.get("LANGFUSE_SECRET_KEY")):
        return None
    return Langfuse()


def content_enabled() -> bool:
    """질문·답변 원문을 트레이스에 담을지 여부."""
    return os.environ.get("SUPPORTOPS_TRACE_CONTENT", "").strip().lower() in {"1", "true"}


def _allowed(fields: dict[str, Any]) -> dict[str, Any]:
    if content_enabled():
        return fields
    return {name: value for name, value in fields.items() if name not in CONTENT_FIELDS}


class Observation:
    """트레이스의 한 단계. 트레이싱이 꺼져 있으면 update가 아무 일도 하지 않는다."""

    def __init__(self, span: Any = None) -> None:
        self._span = span

    @property
    def trace_id(self) -> str | None:
        return self._span.trace_id if self._span is not None else None

    def update(self, **fields: Any) -> None:
        """결과를 덧붙인다. 원문 항목은 설정에 따라 뺀다."""
        if self._span is not None and (allowed := _allowed(fields)):
            self._span.update(**allowed)

    def record_generation(self, output: Any, input_tokens: int | None, output_tokens: int | None, cost_usd: float | None) -> None:
        """LLM 호출 결과와 토큰 수, 비용을 남긴다. 비용을 모르면 남기지 않는다."""
        fields: dict[str, Any] = {"output": output}
        if input_tokens is not None and output_tokens is not None:
            fields["usage_details"] = {"input": input_tokens, "output": output_tokens}
        if cost_usd is not None:
            fields["cost_details"] = {"total": cost_usd}
        self.update(**fields)


@contextmanager
def observe(name: str, as_type: str = "span", **fields: Any) -> Iterator[Observation]:
    """한 단계를 기록한다. 안에서 다시 호출하면 하위 단계로 들어간다."""
    client = get_client()
    if client is None:
        yield Observation()
        return
    with client.start_as_current_observation(name=name, as_type=as_type, **_allowed(fields)) as span:
        yield Observation(span)


def flush() -> None:
    """남은 트레이스를 보낸다. 스크립트는 끝나기 전에 꼭 불러야 한다."""
    client = get_client()
    if client is not None:
        client.flush()
