"""트레이스 구조와 원문 차단을 네트워크 없이 확인한다."""

from __future__ import annotations

import re
from pathlib import Path
from uuid import uuid4

import pytest
from langfuse import Langfuse
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from supportops import tracing
from supportops.agent import SupportAgent, ToolRequest
from supportops.lexical import load_policy_chunks
from supportops.structured import StructuredStore

ROOT = Path(__file__).resolve().parents[1]
QUESTION = "야, ORD-1008 취쏘 되냐?? 빨리 알려줘!"


class CancelRouter:
    def choose(self, question: str) -> ToolRequest:
        return ToolRequest("get_order", {"order_id": "ORD-1008", "intent": "cancel"})


def run_agent() -> None:
    store = StructuredStore(ROOT / "data/raw/structured/orders.csv", ROOT / "data/raw/structured/products.csv")
    result = SupportAgent(store, CancelRouter(), load_policy_chunks(ROOT / "data/raw/policies", ROOT)).run(QUESTION)
    assert result.outcome == "cancel_request_allowed"


def sent_text(exporter: InMemorySpanExporter) -> str:
    """보낸 속성을 한 문자열로 합친다. SDK가 한글을 \\uXXXX로 바꿔 담으므로 되돌려서 비교한다."""
    raw = " ".join(str(value) for span in exporter.get_finished_spans() for value in span.attributes.values())
    return re.sub(r"\\u([0-9a-fA-F]{4})", lambda match: chr(int(match.group(1), 16)), raw)


@pytest.fixture
def exporter(monkeypatch: pytest.MonkeyPatch) -> InMemorySpanExporter:
    """보낼 트레이스를 메모리에 모으는 클라이언트로 바꾼다. SDK가 공개 키별로 클라이언트를 재사용해 키를 매번 다르게 한다."""
    memory = InMemorySpanExporter()
    client = Langfuse(
        public_key=f"pk-lf-test-{uuid4().hex}", secret_key="sk-lf-test", base_url="http://127.0.0.1:1",
        span_exporter=memory, tracer_provider=TracerProvider(),
    )
    monkeypatch.setattr(tracing, "get_client", lambda: client)
    return memory


def test_disabled_without_keys() -> None:
    """키가 없으면 클라이언트를 만들지 않고도 에이전트가 그대로 동작하는지 확인한다."""
    assert tracing.get_client() is None
    run_agent()
    tracing.flush()


def test_content_is_not_sent_by_default(exporter: InMemorySpanExporter) -> None:
    """단계는 올바르게 중첩되고, 질문·주문 내용은 기본 설정에서 빠지는지 확인한다."""
    run_agent()
    tracing.flush()
    spans = {span.name: span for span in exporter.get_finished_spans()}
    assert set(spans) == {"answer-support-question", "get-order", "check-cancel-eligibility"}
    root = spans["answer-support-question"]
    assert all(spans[name].parent.span_id == root.context.span_id for name in spans if name != root.name)
    sent = sent_text(exporter)
    assert "cancel_request_allowed" in sent
    assert "취쏘" not in sent and "ORD-1008" not in sent and "PAID" not in sent


def test_content_is_sent_when_enabled(exporter: InMemorySpanExporter, monkeypatch: pytest.MonkeyPatch) -> None:
    """원문 옵션을 켜면 질문이 담기는지 확인한다."""
    monkeypatch.setenv("SUPPORTOPS_TRACE_CONTENT", "true")
    run_agent()
    tracing.flush()
    sent = sent_text(exporter)
    assert "취쏘" in sent and "PAID" in sent
