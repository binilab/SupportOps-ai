"""상용 API(Anthropic Claude)로 답변 생성과 주문 라우팅을 실행한다.

Ollama 구현(rag.py, agent.py)과 같은 프롬프트·스키마·도구 정의를 쓰고, 같은 인터페이스를 맞춘다.
그래서 provider를 바꿔도 인용 검증, 주문 ID 검증, 환불·취소 규칙은 그대로 적용된다.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any

import anthropic

from supportops.agent import GET_ORDER_TOOL, ROUTER_PROMPT, ToolRequest
from supportops.lexical import PolicyChunk
from supportops.rag import ANSWER_SCHEMA, SYSTEM_PROMPT, build_user_prompt
from supportops.tracing import Observation, observe
from supportops.usage import record_usage

MODEL_ID = "claude-haiku-5-5"
EFFORT = "low"
# 모델이 답하기 전에 생각한 토큰도 이 한도에 포함된다. 답변 길이는 프롬프트(3문장)로 제한한다.
MAX_TOKENS = 4096


@dataclass(frozen=True)
class Price:
    """100만 토큰당 USD 단가."""

    input: float
    output: float


# https://platform.claude.com/docs/en/about-claude/pricing (2026-12-19 확인, 프롬프트 10만 토큰 이하 기준)
PRICES: dict[str, Price] = {
    "claude-haiku-5-5": Price(0.10, 0.50),
    "claude-sonnet-5-5": Price(2.00, 10.00),
    "claude-opus-5-5": Price(4.00, 20.00),
}


def cost_usd(model: str, input_tokens: int, output_tokens: int) -> float | None:
    """토큰 수로 비용을 계산한다. 단가를 모르는 모델이면 추측하지 않고 None을 돌려준다."""
    price = PRICES.get(model)
    if price is None:
        return None
    return (input_tokens * price.input + output_tokens * price.output) / 1_000_000


def make_client() -> anthropic.Anthropic:
    """SDK 클라이언트를 만든다. 인증 정보는 SDK가 환경 변수나 로그인 프로필에서 찾는다."""
    return anthropic.Anthropic(timeout=60, max_retries=2)


def _record(response: Any, model: str, step: Observation) -> None:
    """응답 하나의 토큰 수와 비용을 요청 집계와 트레이스에 남긴다."""
    usage = response.usage
    cost = cost_usd(model, usage.input_tokens, usage.output_tokens)
    record_usage(usage.input_tokens, usage.output_tokens, cost)
    output = [
        {"text": block.text} if block.type == "text" else {"tool": block.name, "input": block.input}
        for block in response.content
        if block.type in {"text", "tool_use"}
    ]
    step.record_generation(output, usage.input_tokens, usage.output_tokens, cost)
    step.update(metadata={"stop_reason": response.stop_reason})


class AnthropicAnswerModel:
    """Claude로 정책 답변을 생성한다."""

    def __init__(self, model: str | None = None, client: Any = None, effort: str | None = None) -> None:
        self.model = model or os.environ.get("SUPPORTOPS_RAG_MODEL") or MODEL_ID
        self.effort = effort or os.environ.get("SUPPORTOPS_ANTHROPIC_EFFORT") or EFFORT
        self.client = client or make_client()

    def generate(self, question: str, evidence: list[PolicyChunk]) -> dict:
        """근거와 질문을 보내 JSON 답변을 받는다.

        거절(refusal)이나 길이 초과로 끝난 응답은 스키마를 지킨다는 보장이 없다.
        그런 응답은 빈 dict로 돌려주고, PolicyRAG가 형식 오류로 보고 보류한다.
        """
        prompt = build_user_prompt(question, evidence)
        with observe(
            "generate-policy-answer", "generation", input={"system": SYSTEM_PROMPT, "user": prompt},
            model=self.model, model_parameters={"effort": self.effort, "max_tokens": MAX_TOKENS},
        ) as step:
            response = self.client.messages.create(
                model=self.model,
                max_tokens=MAX_TOKENS,
                system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": prompt}],
                output_config={
                    "effort": self.effort,
                    "format": {"type": "json_schema", "schema": {**ANSWER_SCHEMA, "additionalProperties": False}},
                },
            )
            _record(response, self.model, step)
        if response.stop_reason != "end_turn":
            return {}
        text = next((block.text for block in response.content if block.type == "text"), "")
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return {}


class AnthropicOrderRouter:
    """Claude의 tool use로 주문 도구 호출을 고르는 라우터."""

    def __init__(self, model: str | None = None, client: Any = None, effort: str | None = None) -> None:
        self.model = model or os.environ.get("SUPPORTOPS_AGENT_MODEL") or MODEL_ID
        self.effort = effort or os.environ.get("SUPPORTOPS_ANTHROPIC_EFFORT") or EFFORT
        self.client = client or make_client()

    def choose(self, question: str) -> ToolRequest | None:
        """모델이 제안한 도구 호출이 정확히 하나일 때만 돌려준다. 값 검증은 SupportAgent.run이 한다."""
        function = GET_ORDER_TOOL["function"]
        with observe(
            "route-order-question", "generation", input={"system": ROUTER_PROMPT, "user": question},
            model=self.model, model_parameters={"effort": self.effort, "max_tokens": MAX_TOKENS},
        ) as step:
            response = self.client.messages.create(
                model=self.model,
                max_tokens=MAX_TOKENS,
                system=ROUTER_PROMPT,
                messages=[{"role": "user", "content": question}],
                tools=[{
                    "name": function["name"],
                    "description": function["description"],
                    "strict": True,
                    "input_schema": {**function["parameters"], "additionalProperties": False},
                }],
                output_config={"effort": self.effort},
            )
            _record(response, self.model, step)
        calls = [block for block in response.content if block.type == "tool_use"]
        if response.stop_reason != "tool_use" or len(calls) != 1 or not isinstance(calls[0].input, dict):
            return None
        return ToolRequest(calls[0].name, dict(calls[0].input))
