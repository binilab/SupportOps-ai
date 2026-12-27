"""평가 스크립트가 틀린 답이나 바뀐 정답에 예전 점수를 주지 않는지 모델 호출 없이 확인한다."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from supportops.agent import SupportAgent, ToolRequest
from supportops.lexical import load_policy_chunks
from supportops.rag import Citation, RagAnswer
from supportops.structured import StructuredStore

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import evaluate_formats  # noqa: E402
import evaluate_holdout as holdout  # noqa: E402
import judge_rag  # noqa: E402
import summarize_providers  # noqa: E402

POLICY_IDS = {"policy_refund_v1", "policy_cancel_v1", "policy_shipping_v1"}


def judge_case() -> dict:
    """저장된 판정이 있는 실제 답변 하나를 가져온다."""
    report = json.loads((ROOT / "reports/providers/rag_openai-gpt-6-luna_run1.json").read_text(encoding="utf-8"))
    return next(case for case in report["cases"] if case["id"] == "eval_0002")


@pytest.mark.parametrize(("field", "value"), [
    ("expected_facts", ["제주 추가 배송비는 100,000원"]),
    ("question", "제주도 배송비 얼마야?"),
    ("answer", "제주도 배송은 무료입니다."),
])
def test_cached_verdict_is_reused_only_for_the_same_input(field: str, value: object) -> None:
    """정답, 질문, 답변 중 하나라도 바뀌면 저장된 판정을 쓰지 않는다."""
    judge = judge_rag.Judge(0, ROOT / "reports/providers/judge_cache.jsonl", cache_only=True)
    case = judge_case()
    assert judge.score(case)["correct"] is True
    assert judge.score({**case, field: value}) is None


def test_summary_rejects_report_changed_after_judging(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """채점한 뒤에 보고서가 바뀌면 요약을 만들지 않는다."""
    for path in (ROOT / "reports/providers").glob("*.json"):
        (tmp_path / path.name).write_bytes(path.read_bytes())
    monkeypatch.setattr(summarize_providers, "REPORT_DIR", tmp_path)
    assert summarize_providers.main() == 0
    changed = tmp_path / "rag_openai-gpt-6-luna_run1.json"
    changed.write_text(changed.read_text(encoding="utf-8").replace("3,000원", "무료"), encoding="utf-8")
    with pytest.raises(ValueError, match="changed after judging"):
        summarize_providers.main()


def test_question_without_reference_is_not_counted_as_kept() -> None:
    """기준 검색 결과가 없는 문항은 근거를 보존한 것으로 세지 않는다."""
    chunks = load_policy_chunks(ROOT / "data/raw/policies", ROOT)
    rows = [
        {"id": "found", "category": "test", "question": "제주 추가 배송비", "expected_policy_ids": ["policy_shipping_v1"]},
        {"id": "empty", "category": "test", "question": "취쏘", "expected_policy_ids": ["policy_cancel_v1"]},
    ]
    reference = evaluate_formats.top1_texts(evaluate_formats.BM25PolicyIndex(chunks), rows)
    assert reference["empty"] == ""
    result = evaluate_formats.score(chunks, chunks, rows, reference)
    assert (result["top1_evidence_kept"], result["top1_evidence_total"]) == (1, 1)


def write_questions(path: Path, *lines: str) -> Path:
    path.write_text("\n".join([",".join(holdout.COLUMNS), *lines]) + "\n", encoding="utf-8-sig")
    return path


def test_holdout_errors_do_not_reveal_questions(tmp_path: Path) -> None:
    """형식 오류를 모두 찾되, 봉인한 질문 내용은 메시지에 넣지 않는다."""
    rows = holdout.read_questions(write_questions(
        tmp_path / "q.csv",
        "s01,A,비밀 질문 하나,allowed,policy_refund_v1,",
        "s01,A,비밀 질문 둘,maybe,policy_none,",
        "s03,,비밀 질문 셋,answer,,",
        "s04,B,이미  있는 질문!,hold,,",
    ))
    errors = holdout.find_errors(rows, POLICY_IDS, ["이미 있는 질문"])
    assert len(errors) == 6
    assert not any("비밀" in error or "있는 질문" in error for error in errors)
    assert holdout.find_errors(rows[:1], POLICY_IDS, []) == []


def test_analysis_questions_follow_the_format() -> None:
    """저장소에 있는 분석용 질문이 형식에 맞고 기존 평가셋과 겹치지 않는지 확인한다."""
    policy_ids = {chunk.policy_id for chunk in load_policy_chunks(ROOT / "data/raw/policies", ROOT)}
    gold = [json.loads(line)["question"] for line in holdout.GOLD_PATH.read_text(encoding="utf-8").splitlines()]
    rows = holdout.read_questions(ROOT / "data/eval/holdout/analysis.csv")
    assert holdout.find_errors(rows, policy_ids, gold) == []


class RefundRouter:
    def choose(self, question: str) -> ToolRequest:
        return ToolRequest("get_order", {"order_id": question.split()[0], "intent": "refund"})


class ShippingRAG:
    def answer(self, question: str) -> RagAnswer:
        return RagAnswer("제주는 3,000원이 추가됩니다.", False, (Citation("policy_shipping_v1", "policy_shipping_v1::02", "x.md"),))


def test_holdout_counts_wrongly_allowed_orders(tmp_path: Path) -> None:
    """불가나 확인 필요가 정답인 주문을 가능하다고 답하면 따로 센다. 여러 정답을 허용한 문항도 처리한다."""
    rows = holdout.read_questions(write_questions(
        tmp_path / "q.csv",
        "s01,A,ORD-1001 구성품은 모두 있어요,allowed,policy_refund_v1,",
        "s02,A,ORD-1001 구성품은 모두 있다고 가정한 확인용 질문,denied/hold,policy_refund_v1,",
        "s03,B,ORD-1005 환불되나요,denied/hold,policy_refund_v1;policy_cancel_v1,",
        "s04,B,ORD-9999 환불되나요,hold,,",
        "s05,B,제주 배송비,answer,policy_shipping_v1,제주는 3000원 추가",
    ))
    store = StructuredStore(ROOT / "data/raw/structured/orders.csv", ROOT / "data/raw/structured/products.csv")
    agent = SupportAgent(store, RefundRouter(), load_policy_chunks(ROOT / "data/raw/policies", ROOT), ShippingRAG())
    cases = holdout.run_cases(rows, agent, max_cost_usd=0)
    assert [case["actual_result"] for case in cases] == ["allowed", "allowed", "denied", "hold", "answer"]
    assert [case["wrong_allowed"] for case in cases] == [False, True, False, False, False]
    summary = holdout.summarize(cases)
    assert (summary["result_correct"], summary["wrong_allowed"]) == (4, 1)
    # s03은 취소 정책을 인용하지 않았고, 보류한 s04는 인용을 확인하지 않는다.
    assert (summary["citations_cover_expected"], summary["citations_checked"]) == (3, 4)
