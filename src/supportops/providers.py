"""환경 변수 SUPPORTOPS_LLM_PROVIDER에 따라 쓸 모델 구현을 고른다 (기본값: 로컬 Ollama)."""

from __future__ import annotations

import importlib.metadata
import os

from supportops.agent import OllamaOrderRouter, OrderRouter
from supportops.rag import AnswerModel, OllamaAnswerModel

PROVIDERS = ("ollama", "openai", "anthropic")


def provider_name(provider: str | None = None) -> str:
    """사용할 provider 이름을 확인한다. 모르는 이름이면 다른 쪽으로 바꿔 실행하지 않고 오류를 낸다."""
    name = (provider or os.environ.get("SUPPORTOPS_LLM_PROVIDER") or "ollama").strip().lower()
    if name not in PROVIDERS:
        raise ValueError(f"SUPPORTOPS_LLM_PROVIDER must be one of {PROVIDERS}, got {name!r}")
    return name


def make_answer_model(provider: str | None = None, model: str | None = None) -> AnswerModel:
    """정책 답변 모델을 만든다."""
    name = provider_name(provider)
    if name == "openai":
        from supportops.openai_models import OpenAIAnswerModel

        return OpenAIAnswerModel(model)
    if name == "anthropic":
        from supportops.anthropic_models import AnthropicAnswerModel

        return AnthropicAnswerModel(model)
    return OllamaAnswerModel(model)


def make_order_router(provider: str | None = None, model: str | None = None) -> OrderRouter:
    """주문 라우터를 만든다."""
    name = provider_name(provider)
    if name == "openai":
        from supportops.openai_models import OpenAIOrderRouter

        return OpenAIOrderRouter(model)
    if name == "anthropic":
        from supportops.anthropic_models import AnthropicOrderRouter

        return AnthropicOrderRouter(model)
    return OllamaOrderRouter(model)


def describe_model(client_holder: AnswerModel | OrderRouter) -> dict[str, object]:
    """평가 보고서에 남길 모델 정보를 모은다. 로컬 모델은 빌드까지 알 수 있게 digest를 함께 남긴다."""
    if isinstance(client_holder, (OllamaAnswerModel, OllamaOrderRouter)):
        digest = next(
            (item.digest for item in client_holder.client.list().models if item.model == client_holder.model), None
        )
        return {
            "provider": "ollama",
            "model": client_holder.model,
            "model_digest": digest,
            "sdk_version": importlib.metadata.version("ollama"),
            "temperature": 0,
        }
    # 상용 추론 모델은 temperature를 받지 않으므로 effort만 남긴다.
    module = type(client_holder).__module__
    if module.endswith("openai_models"):
        return {
            "provider": "openai",
            "model": client_holder.model,
            "reasoning_effort": client_holder.effort,
            "sdk_version": importlib.metadata.version("openai"),
        }
    return {
        "provider": "anthropic",
        "model": client_holder.model,
        "effort": client_holder.effort,
        "sdk_version": importlib.metadata.version("anthropic"),
    }
