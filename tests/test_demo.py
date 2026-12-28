"""공개 데모는 예시 밖의 질문이나 실시간 모델 호출을 허용하지 않는다."""

import os
import re

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text

from supportops import api
from supportops.database import make_engine, seed_demo_data
from supportops.demo import CREATE_COUNTER, Demo


def test_demo_examples_only(monkeypatch):
    monkeypatch.setenv("SUPPORTOPS_DEMO", "1")
    monkeypatch.setattr(api, "make_order_router", lambda: pytest.fail("live router"))
    monkeypatch.setattr(api, "_production_rag", lambda: pytest.fail("live RAG"))
    with TestClient(api.create_app("postgresql://localhost:1/unused")) as client:
        page = client.get("/").text
        assert 'data-demo="1"' in page
        assert "[hidden] { display: none !important; }" in page
        assert re.findall(r"<button>([^<]+)</button>", page) == list(Demo().examples)
        assert client.get("/live").status_code == 200
        for question in ("예시 외 질문", "ORD-1001 지금 취소 가능해?"):
            assert client.post("/v1/answer", json={"question": question}).status_code == 422


@pytest.mark.skipif(not os.getenv("SUPPORTOPS_TEST_DATABASE_URL"), reason="PostgreSQL not configured")
def test_demo_budget_and_answers(monkeypatch):
    monkeypatch.setenv("SUPPORTOPS_DEMO", "1")
    url = os.environ["SUPPORTOPS_TEST_DATABASE_URL"]
    engine = make_engine(url)
    raw = api.ROOT / "data/raw/structured"
    seed_demo_data(engine, raw / "orders.csv", raw / "products.csv")
    with engine.begin() as db:
        db.execute(text(CREATE_COUNTER))
        db.execute(text("DELETE FROM support_demo_usage"))
    try:
        with TestClient(api.create_app(url)) as client:
            for question, expected in zip(Demo().examples, (
                "cancel_request_allowed", "order_not_found", "policy_answer", "policy_answer", "requires_coupon_data"
            ), strict=True):
                response = client.post("/v1/answer", json={"question": question})
                assert response.json()["outcome"] == expected
                for citation in response.json()["citations"]:
                    assert client.get("/v1/chunks/" + citation["chunk_id"]).json()["text"]
        with engine.begin() as db:
            assert db.scalar(text("SELECT day_count FROM support_demo_usage")) == 5
            db.execute(text("UPDATE support_demo_usage SET day_count=300"))
        with TestClient(api.create_app(url)) as client:
            payload = {"question": question}
            assert client.post("/v1/answer", json=payload).status_code == 429
            with engine.begin() as db:
                db.execute(text("UPDATE support_demo_usage SET day=day-1, minute=minute-interval '1 day'"))
            assert client.post("/v1/answer", json=payload).status_code == 200
    finally:
        with engine.begin() as db:
            db.execute(text("DELETE FROM support_demo_usage"))
        engine.dispose()
