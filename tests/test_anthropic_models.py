"""상용 API provider를 가짜 클라이언트로 테스트한다. API 키와 네트워크가 필요 없다."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from supportops.agent import OllamaOrderRouter, ToolRequest
from supportops.anthropic_models import AnthropicAnswerModel, AnthropicOrderRouter, cost_usd
from supportops.lexical import PolicyChunk
from supportops.providers import make_answer_model, make_order_router, provider_name
from supportops.rag import OllamaAnswerModel, SYSTEM_PROMPT
from supportops.usage import get_cost, get_usage, reset_usage

CHUNK = PolicyChunk("policy_shipping_v1::02", "policy_shipping_v1", "shipping.md", "배송", "배송비", "제주는 추가 배송비 3,000원")


class FakeClient:
    """정해 둔 응답을 돌려주고 마지막 요청 인자를 기억하는 가짜 SDK 클라이언트."""

    def __init__(self, content: list, stop_reason: str) -> None:
        self.request: dict = {}
        usage = SimpleNamespace(input_tokens=1000, output_tokens=200)
        self.response = SimpleNamespace(content=content, stop_reason=stop_reason, usage=usage)
        self.messages = SimpleNamespace(create=self.create)

    def create(self, **kwargs: object) -> SimpleNamespace:
        self.request = kwargs
        return self.response


def text(value: str) -> SimpleNamespace:
    return SimpleNamespace(type="text", text=value)


def tool(**arguments: str) -> SimpleNamespace:
    return SimpleNamespace(type="tool_use", name="get_order", input=arguments)


def test_answer_uses_shared_prompt_and_records_cost() -> None:
    """Ollama와 같은 프롬프트를 보내고, 생각 블록을 건너뛰어 JSON을 읽고, 토큰과 비용을 기록하는지 확인한다."""
    thinking = SimpleNamespace(type="thinking", thinking="")
    client = FakeClient([thinking, text('{"answer": "3,000원", "abstain": false, "evidence_ids": []}')], "end_turn")
    reset_usage()
    output = AnthropicAnswerModel("claude-haiku-5-5", client).generate("제주 배송비?", [CHUNK])

    assert output == {"answer": "3,000원", "abstain": False, "evidence_ids": []}
    assert client.request["system"] == SYSTEM_PROMPT
    assert CHUNK.chunk_id in client.request["messages"][0]["content"]
    assert client.request["output_config"]["format"]["schema"]["additionalProperties"] is False
    assert get_usage() == (1000, 200)
    assert get_cost() == pytest.approx(0.0002)


@pytest.mark.parametrize(("body", "stop_reason"), [('{"answer": "가', "max_tokens"), ("", "refusal"), ("JSON 아님", "end_turn")])
def test_unfinished_or_invalid_answer_becomes_empty(body: str, stop_reason: str) -> None:
    """잘린 응답, 거절, JSON이 아닌 응답은 빈 dict가 되어 PolicyRAG가 보류하는지 확인한다."""
    assert AnthropicAnswerModel("claude-haiku-5-5", FakeClient([text(body)], stop_reason)).generate("?", [CHUNK]) == {}


def test_router_accepts_exactly_one_tool_call() -> None:
    """도구 호출이 정확히 하나일 때만 요청으로 바꾸는지 확인한다."""
    call = tool(order_id="ORD-1008", intent="cancel")
    client = FakeClient([call], "tool_use")
    assert AnthropicOrderRouter("claude-haiku-5-5", client).choose("ORD-1008 취소") == ToolRequest(
        "get_order", {"order_id": "ORD-1008", "intent": "cancel"}
    )
    assert client.request["tools"][0]["strict"] is True
    assert AnthropicOrderRouter("claude-haiku-5-5", FakeClient([call, call], "tool_use")).choose("?") is None
    assert AnthropicOrderRouter("claude-haiku-5-5", FakeClient([text("안녕하세요")], "end_turn")).choose("?") is None


def test_unknown_model_cost_is_not_guessed() -> None:
    """단가표에 없는 모델의 비용은 추측하지 않는지 확인한다."""
    assert cost_usd("claude-sonnet-5-5", 1_000_000, 100_000) == pytest.approx(3.0)
    assert cost_usd("unknown-model", 1000, 1000) is None


def test_provider_selection(monkeypatch: pytest.MonkeyPatch) -> None:
    """기본값은 Ollama이고, 환경 변수로 바꿀 수 있고, 모르는 이름은 거절하는지 확인한다."""
    for name in ("SUPPORTOPS_LLM_PROVIDER", "SUPPORTOPS_RAG_MODEL", "SUPPORTOPS_AGENT_MODEL"):
        monkeypatch.delenv(name, raising=False)
    assert isinstance(make_answer_model(), OllamaAnswerModel)
    assert isinstance(make_order_router(), OllamaOrderRouter)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-only")
    monkeypatch.setenv("SUPPORTOPS_LLM_PROVIDER", "anthropic")
    assert isinstance(make_answer_model(), AnthropicAnswerModel)
    assert isinstance(make_order_router(), AnthropicOrderRouter)
    with pytest.raises(ValueError, match="SUPPORTOPS_LLM_PROVIDER"):
        provider_name("openai")
