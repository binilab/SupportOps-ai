"""OpenAI provider를 가짜 클라이언트로 테스트한다. API 키와 네트워크가 필요 없다."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from supportops.agent import ToolRequest
from supportops.lexical import PolicyChunk
from supportops.openai_models import OpenAIAnswerModel, OpenAIOrderRouter, cost_usd
from supportops.providers import make_answer_model, make_order_router
from supportops.rag import SYSTEM_PROMPT
from supportops.usage import get_cost, get_usage, reset_usage

CHUNK = PolicyChunk("policy_shipping_v1::02", "policy_shipping_v1", "shipping.md", "배송", "배송비", "제주는 추가 배송비 3,000원")


class FakeClient:
    """정해 둔 Responses API 응답을 돌려주고 마지막 요청 인자를 기억한다."""

    def __init__(self, output: list, status: str = "completed", output_text: str = "") -> None:
        self.request: dict = {}
        usage = SimpleNamespace(
            input_tokens=1000, output_tokens=200,
            input_tokens_details=SimpleNamespace(cached_tokens=400, cache_write_tokens=300),
            output_tokens_details=SimpleNamespace(reasoning_tokens=50),
        )
        self.response = SimpleNamespace(output=output, status=status, output_text=output_text, usage=usage)
        self.responses = SimpleNamespace(create=self.create)

    def create(self, **kwargs: object) -> SimpleNamespace:
        self.request = kwargs
        return self.response


def message() -> SimpleNamespace:
    return SimpleNamespace(type="message")


def call(arguments: str) -> SimpleNamespace:
    return SimpleNamespace(type="function_call", name="get_order", arguments=arguments)


def test_answer_uses_shared_prompt_and_records_cached_cost() -> None:
    """같은 프롬프트와 strict 스키마를 보내고, 캐시 읽기·쓰기 단가를 반영해 비용을 기록하는지 확인한다."""
    client = FakeClient([message()], output_text='{"answer": "3,000원", "abstain": false, "evidence_ids": []}')
    reset_usage()
    output = OpenAIAnswerModel("gpt-6-luna", client).generate("제주 배송비?", [CHUNK])

    assert output == {"answer": "3,000원", "abstain": False, "evidence_ids": []}
    assert client.request["instructions"] == SYSTEM_PROMPT
    assert CHUNK.chunk_id in client.request["input"]
    assert client.request["text"]["format"]["strict"] is True
    assert client.request["store"] is False
    assert get_usage() == (1000, 200)
    assert get_cost() == pytest.approx((300 * 0.10 + 400 * 0.01 + 300 * 0.125 + 200 * 0.50) / 1_000_000)


@pytest.mark.parametrize(("status", "text"), [("incomplete", '{"answer": "가'), ("completed", "JSON 아님")])
def test_unfinished_or_invalid_answer_becomes_empty(status: str, text: str) -> None:
    """잘린 응답이나 JSON이 아닌 응답은 빈 dict가 되어 PolicyRAG가 보류하는지 확인한다."""
    assert OpenAIAnswerModel("gpt-6-luna", FakeClient([message()], status, text)).generate("?", [CHUNK]) == {}


def test_router_accepts_exactly_one_valid_call() -> None:
    """도구 호출이 정확히 하나이고 인자가 JSON 객체일 때만 요청으로 바꾸는지 확인한다."""
    client = FakeClient([call('{"order_id": "ORD-1008", "intent": "cancel"}')])
    assert OpenAIOrderRouter("gpt-6-luna", client).choose("ORD-1008 취소") == ToolRequest(
        "get_order", {"order_id": "ORD-1008", "intent": "cancel"}
    )
    assert client.request["tools"][0]["strict"] is True
    assert client.request["parallel_tool_calls"] is False
    one = call('{"order_id": "ORD-1008", "intent": "cancel"}')
    assert OpenAIOrderRouter("gpt-6-luna", FakeClient([one, one])).choose("?") is None
    assert OpenAIOrderRouter("gpt-6-luna", FakeClient([call("{")])).choose("?") is None
    assert OpenAIOrderRouter("gpt-6-luna", FakeClient([message()], output_text="안녕하세요")).choose("?") is None


def test_unknown_model_cost_is_not_guessed() -> None:
    assert cost_usd("gpt-6.2-sol", 1_000_000, 100_000) == pytest.approx(3.0)
    assert cost_usd("unknown-model", 1000, 1000) is None


def test_openai_provider_selection(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("SUPPORTOPS_RAG_MODEL", "SUPPORTOPS_AGENT_MODEL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "test-only")
    monkeypatch.setenv("SUPPORTOPS_LLM_PROVIDER", "openai")
    assert isinstance(make_answer_model(), OpenAIAnswerModel)
    assert isinstance(make_order_router(), OpenAIOrderRouter)
