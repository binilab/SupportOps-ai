"""개발자 셸에 Langfuse 키가 있어도 테스트가 외부로 트레이스를 보내지 않게 한다."""

from __future__ import annotations

from typing import Iterator

import pytest

from supportops import tracing

# 테스트가 get_client를 바꿔 끼워도 원래 함수의 캐시를 비울 수 있게 잡아 둔다.
GET_CLIENT = tracing.get_client


@pytest.fixture(autouse=True)
def tracing_disabled(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    for name in ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY", "SUPPORTOPS_TRACE_CONTENT"):
        monkeypatch.delenv(name, raising=False)
    GET_CLIENT.cache_clear()
    yield
    GET_CLIENT.cache_clear()
