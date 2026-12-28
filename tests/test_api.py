"""FastAPI 엔드포인트, PostgreSQL 시드 적재, DB URL 검증, 토큰 사용량 집계를 검증한다.
PostgreSQL이 필요한 테스트는 SUPPORTOPS_TEST_DATABASE_URL이 없으면 건너뛴다."""

from __future__ import annotations

import json
import os
from datetime import date
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from supportops.agent import ToolRequest
from supportops.api import LOG, create_app
from supportops.database import OrderRow, ProductRow, SQLAlchemyStructuredStore, make_engine, seed_demo_data
from supportops.rag import Citation, RagAnswer
from supportops.usage import get_usage, record_usage, reset_usage

ROOT = Path(__file__).resolve().parents[1]


class FixedRouter:
    """질문 맨 앞의 주문 ID로 취소 의도의 get_order 요청을 만드는 가짜 라우터."""
    def choose(self, question: str) -> ToolRequest:
        """질문의 첫 토큰을 주문 ID로 사용해 도구 요청을 반환한다."""
        order_id = question.split()[0]
        return ToolRequest("get_order", {"order_id": order_id, "intent": "cancel"})


class FailedRouter:
    """항상 모델 연결 오류를 일으키는 가짜 라우터."""
    def choose(self, question: str) -> ToolRequest:
        """도구 요청을 만드는 대신 연결 오류를 던진다."""
        raise httpx.ConnectError("local model is down")


class FixedRAG:
    """고정된 배송 정책 답변과 인용을 돌려주는 가짜 RAG."""
    def answer(self, question: str) -> RagAnswer:
        """질문과 무관하게 제주 배송비 답변을 반환한다."""
        return RagAnswer("제주 배송비는 별도입니다.", False, (
            Citation("policy_shipping_v1", "policy_shipping_v1::02", "data/raw/policies/shipping.md"),
        ))


def test_request_validation_and_missing_configuration(monkeypatch: pytest.MonkeyPatch) -> None:
    """DB 설정이 없거나 연결할 수 없을 때 503을 내고, 잘못된 요청 본문은 422로 거절하는지 확인한다."""
    monkeypatch.delenv("SUPPORTOPS_DATABASE_URL", raising=False)
    with TestClient(create_app(router=FixedRouter(), policy_rag=FixedRAG())) as client:
        assert client.get("/health").status_code == 503
        assert client.post("/v1/answer", json={"question": "ORD-1008 취소 가능해?"}).status_code == 503
    with TestClient(create_app("postgresql://postgres:unused@127.0.0.1:1/supportops", router=FixedRouter(), policy_rag=FixedRAG())) as client:
        for payload in ({"question": "  "}, {"question": "x" * 2001}, {"question": "정책?", "unknown": 1}):
            assert client.post("/v1/answer", json=payload).status_code == 422
        unavailable = client.get("/health")
        assert unavailable.status_code == 503
        assert unavailable.json() == {"detail": "database unavailable"}


def test_ollama_connection_error_is_redacted(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ollama SDK는 연결 실패를 내장 ConnectionError로 바꾼다. DB 조회 전의 오류다."""
    def offline(self, question: str) -> ToolRequest:
        raise ConnectionError(question)

    monkeypatch.setattr(FailedRouter, "choose", offline)
    logs = []
    monkeypatch.setattr(LOG, "handle", logs.append)
    url = "postgresql://postgres:unused@127.0.0.1:1/supportops"
    with TestClient(create_app(url, router=FailedRouter())) as client:
        response = client.post("/v1/answer", json={"question": "ORD-1008 취소 가능해?"})
    assert response.status_code == 503
    assert response.json() == {"detail": "model unavailable"}
    assert len(logs) == 1 and logs[0].exc_info is None
    message = logs[0].getMessage()
    assert "ORD-1008" not in message
    event = json.loads(message)
    assert event["request_id"] == response.headers["X-Request-ID"]
    assert event["error_type"] == "ConnectionError"


@pytest.mark.skipif(not os.environ.get("SUPPORTOPS_TEST_DATABASE_URL"), reason="PostgreSQL not configured")
def test_postgres_seed_and_api_round_trip(tmp_path: Path) -> None:
    """CSV 시드의 멱등 적재와 불일치 감지, 그리고 API의 주문/정책/모델 장애 응답을 실제 PostgreSQL로 확인한다."""
    url = os.environ["SUPPORTOPS_TEST_DATABASE_URL"]
    engine = make_engine(url)
    paths = (ROOT / "data/raw/structured/orders.csv", ROOT / "data/raw/structured/products.csv")
    try:
        assert seed_demo_data(engine, *paths) == (10, 10)
        # 같은 데이터를 다시 적재해도 결과가 같아야 한다(멱등).
        assert seed_demo_data(engine, *paths) == (10, 10)
        changed_products = tmp_path / "products.csv"
        changed_products.write_text(
            paths[1].read_text(encoding="utf-8").replace("베이직 코튼 셔츠", "다른 이름", 1),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="differs from CSV"):
            seed_demo_data(engine, paths[0], changed_products)
        with Session(engine) as session:
            assert session.scalar(select(func.count()).select_from(OrderRow)) == 10
            assert session.scalar(select(func.count()).select_from(ProductRow)) == 10
            store = SQLAlchemyStructuredStore(session)
            assert store.get_order("ORD-1001").delivered_at == date(2026, 10, 1)
            assert store.get_order("ORD-9999") is None
            assert store.get_product("P-1004").is_hygiene

        with TestClient(create_app(url, router=FixedRouter(), policy_rag=FixedRAG())) as client:
            assert client.get("/health").json() == {"status": "ok"}
            response = client.post("/v1/answer", json={"question": "ORD-1008 지금 취소 가능해?", "as_of": "2026-10-05"})
            assert response.status_code == 200, response.text
            assert response.headers["X-Request-ID"]
            body = response.json()
            assert body["outcome"] == "cancel_request_allowed"
            assert [step["name"] for step in body["trace"]] == ["get_order", "check_cancel_eligibility"]
            assert body["citations"][0]["chunk_id"] == "policy_cancel_v1::01"

            missing = client.post("/v1/answer", json={"question": "ORD-9999 취소 가능해?"})
            assert missing.status_code == 200
            assert missing.json()["abstained"] and missing.json()["outcome"] == "order_not_found"

            policy = client.post("/v1/answer", json={"question": "제주 배송비는?"})
            assert policy.status_code == 200
            assert policy.json()["citations"][0]["policy_id"] == "policy_shipping_v1"

        with TestClient(create_app(url, router=FailedRouter(), policy_rag=FixedRAG())) as client:
            failed = client.post("/v1/answer", json={"question": "ORD-1008 취소 가능해?"})
            assert failed.status_code == 503
            assert failed.json() == {"detail": "model unavailable"}
    finally:
        engine.dispose()


def test_database_url_requires_psycopg_driver() -> None:
    """postgresql+psycopg 드라이버가 아닌 DB URL은 거절하는지 확인한다."""
    with pytest.raises(ValueError, match="postgresql\\+psycopg"):
        make_engine("sqlite:///:memory:")


def test_usage_counts_multiple_model_calls_without_guessing_missing_counts() -> None:
    """여러 모델 호출의 토큰 수를 합산하되, 집계되지 않은 값은 추측하지 않는지 확인한다."""
    reset_usage()
    assert get_usage() is None
    record_usage(None, 4)
    assert get_usage() is None
    record_usage(12, 3)
    record_usage(8, 2)
    assert get_usage() == (20, 5)
    reset_usage()
    assert get_usage() is None


def test_web_page_and_chunk_lookup(monkeypatch: pytest.MonkeyPatch) -> None:
    """상담원 웹 화면이 열리고, 인용 청크 원문은 서비스가 가진 ID만 조회되는지 확인한다 (DB 없이)."""
    monkeypatch.delenv("SUPPORTOPS_DATABASE_URL", raising=False)
    with TestClient(create_app(router=FixedRouter(), policy_rag=FixedRAG())) as client:
        page = client.get("/")
        assert page.status_code == 200
        assert "SupportOps AI" in page.text and "/v1/answer" in page.text
        chunk = client.get("/v1/chunks/policy_cancel_v1::01")
        assert chunk.status_code == 200
        body = chunk.json()
        assert body["policy_id"] == "policy_cancel_v1"
        assert body["text"]
        assert client.get("/v1/chunks/policy_unknown::99").status_code == 404
