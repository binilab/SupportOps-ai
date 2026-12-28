"""Compose의 API 컨테이너에서 합성 주문과 정책으로 로컬 배포를 확인한다."""

import os
import re
import sys

import httpx


def main() -> int:
    if os.getenv("SUPPORTOPS_LLM_PROVIDER") != "ollama" or os.getenv("LANGFUSE_SECRET_KEY"):
        sys.exit("로컬 Ollama를 선택하고 Langfuse를 끈 뒤 실행하세요.")

    cases = [
        ("ORD-1008 지금 취소 가능해?", "cancel_request_allowed", "policy_cancel_v1"),
        ("ORD-9999 취소 가능해?", "order_not_found", None),
        ("제주도는 배송비가 더 붙어?", "policy_answer", "policy_shipping_v1"),
    ]
    with httpx.Client(base_url="http://127.0.0.1:8000", timeout=240, trust_env=False) as client:
        client.get("/health").raise_for_status()
        for question, outcome, policy in cases:
            response = client.post("/v1/answer", json={"question": question, "as_of": "2026-10-05"})
            request_id = response.headers.get("X-Request-ID")
            print(outcome, response.status_code, request_id, flush=True)
            response.raise_for_status()
            body = response.json()
            if not request_id or body["outcome"] != outcome or body["abstained"] != (policy is None):
                sys.exit("요청 ID, 처리 결과 또는 보류 여부를 확인하세요.")
            if policy is None:
                continue
            citation = next((c for c in body["citations"] if c["policy_id"] == policy), None)
            if not citation:
                sys.exit(f"{policy} 인용이 없습니다.")
            chunk = client.get("/v1/chunks/" + citation["chunk_id"]).raise_for_status().json()
            if chunk["policy_id"] != policy or not chunk["text"]:
                sys.exit(f"{policy} 원문을 확인할 수 없습니다.")
            if policy == "policy_shipping_v1" and not re.search(
                r"(?<!\d)3,?000\s*원", body["answer"]
            ):
                sys.exit("제주 추가 배송비 3,000원을 확인하세요.")
            print(body["answer"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
