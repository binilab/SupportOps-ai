"""OpenAI Responses API로 답변 생성과 주문 라우팅을 실행한다.

Ollama·Claude 구현과 같은 프롬프트, JSON 스키마, 도구 정의를 쓰고 같은 인터페이스(AnswerModel, OrderRouter)를 맞춘다.
그래서 provider를 바꿔도 인용 검증, 주문 ID 검증, 환불·취소 규칙은 그대로 적용된다.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any

import openai

from supportops.agent import GET_ORDER_TOOL, ROUTER_PROMPT, ToolRequest
from supportops.lexical import PolicyChunk
from supportops.rag import ANSWER_SCHEMA, SYSTEM_PROMPT, build_user_prompt
from supportops.tracing import Observation, observe
from supportops.usage import record_usage

MODEL_ID = "gpt-6-luna"
REASONING_EFFORT = "low"
# 추론 토큰도 이 한도에 포함된다. 답변 길이는 프롬프트(3문장)로 제한한다.
MAX_OUTPUT_TOKENS = 4096


@dataclass(frozen=True)
class Price:
    """100만 토큰당 USD 단가."""

    input: float
    cached_input: float
    output: float


# https://developers.openai.com/api/docs/pricing (2026-12-22 확인, Standard, 272K 이하 입력 기준)
PRICES: dict[str, Price] = {
    "gpt-6-luna": Price(0.10, 0.01, 0.50),
    "gpt-6.2-sol": Price(2.00, 0.10, 10.00),
    "gpt-6.3-astra": Price(8.00, 0.40, 40.00),
}
# 기본 30분 캐시에 쓴 입력은 입력 단가의 1.25배다. 입력 단가에 더하는 것이 아니라 대신 적용된다.
CACHE_WRITE_MULTIPLIER = 1.25


def cost_usd(
    model: str, input_tokens: int, output_tokens: int, cached_tokens: int = 0, cache_write_tokens: int = 0
) -> float | None:
    """토큰 수로 비용을 계산한다. 캐시에서 읽은 입력과 캐시에 쓴 입력은 각각의 단가를 쓴다. 단가를 모르면 None."""
    price = PRICES.get(model)
    if price is None:
        return None
    input_cost = (
        (input_tokens - cached_tokens - cache_write_tokens) * price.input
        + cached_tokens * price.cached_input
        + cache_write_tokens * price.input * CACHE_WRITE_MULTIPLIER
    )
    return (input_cost + output_tokens * price.output) / 1_000_000


def make_client() -> openai.OpenAI:
    """SDK 클라이언트를 만든다. 키는 OPENAI_API_KEY 환경 변수에서만 읽는다."""
    return openai.OpenAI(timeout=60, max_retries=2)


def cache_tokens(response: Any) -> tuple[int, int]:
    """입력 토큰 중 (캐시에서 읽은 토큰, 캐시에 쓴 토큰)."""
    usage = getattr(response, "usage", None)
    details = getattr(usage, "input_tokens_details", None)
    return getattr(details, "cached_tokens", 0) or 0, getattr(details, "cache_write_tokens", 0) or 0


def usage_of(response: Any, model: str) -> tuple[int, int, float | None]:
    """응답의 (입력 토큰, 출력 토큰, 비용)."""
    usage = getattr(response, "usage", None)
    if usage is None:
        return 0, 0, None
    return usage.input_tokens, usage.output_tokens, cost_usd(
        model, usage.input_tokens, usage.output_tokens, *cache_tokens(response)
    )


def _record(response: Any, model: str, step: Observation) -> None:
    """응답 하나의 토큰 수와 비용을 요청 집계와 트레이스에 남긴다."""
    input_tokens, output_tokens, cost = usage_of(response, model)
    record_usage(input_tokens, output_tokens, cost)
    output = [
        {"tool": item.name, "input": item.arguments} if item.type == "function_call" else {"text": response.output_text}
        for item in response.output
        if item.type in {"function_call", "message"}
    ]
    step.record_generation(output, input_tokens, output_tokens, cost)
    usage = getattr(response, "usage", None)
    reasoning = getattr(getattr(usage, "output_tokens_details", None), "reasoning_tokens", None)
    cached, cache_write = cache_tokens(response)
    step.update(metadata={
        "status": response.status, "reasoning_tokens": reasoning,
        "cached_tokens": cached, "cache_write_tokens": cache_write,
    })


class OpenAIAnswerModel:
    """OpenAI 모델로 정책 답변을 생성한다."""

    def __init__(self, model: str | None = None, client: Any = None, effort: str | None = None) -> None:
        self.model = model or os.environ.get("SUPPORTOPS_RAG_MODEL") or MODEL_ID
        self.effort = effort or os.environ.get("SUPPORTOPS_OPENAI_REASONING_EFFORT") or REASONING_EFFORT
        self.client = client or make_client()

    def generate(self, question: str, evidence: list[PolicyChunk]) -> dict:
        """근거와 질문을 보내 JSON 답변을 받는다.

        길이 초과나 거절로 완료되지 않은 응답은 스키마를 지킨다는 보장이 없다.
        그런 응답은 빈 dict로 돌려주고, PolicyRAG가 형식 오류로 보고 보류한다.
        """
        prompt = build_user_prompt(question, evidence)
        with observe(
            "generate-policy-answer", "generation", input={"system": SYSTEM_PROMPT, "user": prompt},
            model=self.model, model_parameters={"reasoning_effort": self.effort, "max_output_tokens": MAX_OUTPUT_TOKENS},
        ) as step:
            response = self.client.responses.create(
                model=self.model,
                instructions=SYSTEM_PROMPT,
                input=prompt,
                reasoning={"effort": self.effort},
                max_output_tokens=MAX_OUTPUT_TOKENS,
                text={"format": {
                    "type": "json_schema", "name": "policy_answer", "strict": True,
                    "schema": {**ANSWER_SCHEMA, "additionalProperties": False},
                }},
                store=False,
            )
            _record(response, self.model, step)
        if response.status != "completed":
            return {}
        try:
            return json.loads(response.output_text)
        except json.JSONDecodeError:
            return {}


class OpenAIOrderRouter:
    """OpenAI function calling으로 주문 도구 호출을 고르는 라우터."""

    def __init__(self, model: str | None = None, client: Any = None, effort: str | None = None) -> None:
        self.model = model or os.environ.get("SUPPORTOPS_AGENT_MODEL") or MODEL_ID
        self.effort = effort or os.environ.get("SUPPORTOPS_OPENAI_REASONING_EFFORT") or REASONING_EFFORT
        self.client = client or make_client()

    def choose(self, question: str) -> ToolRequest | None:
        """모델이 제안한 도구 호출이 정확히 하나일 때만 돌려준다. 값 검증은 SupportAgent.run이 한다."""
        function = GET_ORDER_TOOL["function"]
        with observe(
            "route-order-question", "generation", input={"system": ROUTER_PROMPT, "user": question},
            model=self.model, model_parameters={"reasoning_effort": self.effort, "max_output_tokens": MAX_OUTPUT_TOKENS},
        ) as step:
            response = self.client.responses.create(
                model=self.model,
                instructions=ROUTER_PROMPT,
                input=question,
                reasoning={"effort": self.effort},
                max_output_tokens=MAX_OUTPUT_TOKENS,
                tools=[{
                    "type": "function",
                    "name": function["name"],
                    "description": function["description"],
                    "strict": True,
                    "parameters": {**function["parameters"], "additionalProperties": False},
                }],
                parallel_tool_calls=False,
                store=False,
            )
            _record(response, self.model, step)
        calls = [item for item in response.output if item.type == "function_call"]
        if response.status != "completed" or len(calls) != 1:
            return None
        try:
            arguments = json.loads(calls[0].arguments)
        except json.JSONDecodeError:
            return None
        return ToolRequest(calls[0].name, arguments) if isinstance(arguments, dict) else None
