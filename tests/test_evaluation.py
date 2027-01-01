"""평가 스크립트가 틀린 답이나 바뀐 정답에 예전 점수를 주지 않는지 모델 호출 없이 확인한다."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from supportops.agent import SupportAgent, ToolRequest
from supportops.lexical import load_policy_chunks
from supportops.rag import Citation, RagAnswer
from supportops.structured import StructuredStore

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import evaluate_complaints as complaints  # noqa: E402
import evaluate_formats  # noqa: E402
import evaluate_holdout as holdout  # noqa: E402
import judge_rag  # noqa: E402
import replay_orders  # noqa: E402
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


def csv_bytes(*lines: str) -> bytes:
    return ("\n".join([",".join(holdout.COLUMNS), *lines]) + "\n").encode("utf-8-sig")


def test_holdout_errors_do_not_reveal_questions() -> None:
    """형식 오류를 모두 찾되, 봉인한 질문 내용은 메시지에 넣지 않는다."""
    rows = holdout.read_questions(csv_bytes(
        "s01,A,비밀 질문 하나,allowed,policy_refund_v1,",
        "s01,A,비밀 질문 둘,maybe,비밀 정책,",
        "s03,,비밀 질문 셋,answer,,",
        "s04,B,이미  있는 질문!,hold,,",
    ))
    errors = holdout.find_errors(rows, POLICY_IDS, ["이미 있는 질문"])
    assert len(errors) == 6
    assert not any("비밀" in error or "있는 질문" in error for error in errors)
    assert holdout.find_errors(rows[:1], POLICY_IDS, []) == []


@pytest.mark.parametrize("line", ["s01,A,비밀 질문, 쉼표,hold,,", "s01,A,비밀 질문,hold"])
def test_holdout_rejects_shifted_columns(line: str) -> None:
    """질문의 쉼표 때문에 열이 밀리면 정답이 잘린 채 채점하지 않고 멈춘다."""
    with pytest.raises(ValueError, match="row 2: expected 6 columns") as error:
        holdout.read_questions(csv_bytes(line))
    assert "비밀" not in str(error.value)


@pytest.mark.parametrize("name", ["holdout/analysis.csv", "order_phrases.csv"])
def test_analysis_questions_follow_the_format(name: str) -> None:
    """저장소에 있는 질문 파일이 형식에 맞고 기존 평가셋과 겹치지 않는지 확인한다."""
    policy_ids = {chunk.policy_id for chunk in load_policy_chunks(ROOT / "data/raw/policies", ROOT)}
    gold = [json.loads(line)["question"] for line in holdout.GOLD_PATH.read_text(encoding="utf-8").splitlines()]
    rows = holdout.read_questions((ROOT / "data/eval" / name).read_bytes())
    assert holdout.find_errors(rows, policy_ids, gold) == []


class RefundRouter:
    def choose(self, question: str) -> ToolRequest:
        return ToolRequest("get_order", {"order_id": question.split()[0], "intent": "refund", "components": "complete"})


class ShippingRAG:
    def answer(self, question: str) -> RagAnswer:
        return RagAnswer("제주는 3,000원이 추가됩니다.", False, (Citation("policy_shipping_v1", "policy_shipping_v1::02", "x.md"),))


def make_agent(router: object, rag: object) -> SupportAgent:
    store = StructuredStore(ROOT / "data/raw/structured/orders.csv", ROOT / "data/raw/structured/products.csv")
    return SupportAgent(store, router, load_policy_chunks(ROOT / "data/raw/policies", ROOT), rag)


def test_holdout_counts_wrongly_allowed_orders() -> None:
    """불가나 확인 필요가 정답인 주문을 가능하다고 답하면 따로 센다. 여러 정답을 허용한 문항도 처리한다."""
    rows = holdout.read_questions(csv_bytes(
        "s01,A,ORD-1001 구성품은 모두 있어요,allowed,policy_refund_v1,",
        "s02,A,ORD-1001 구성품은 모두 있어요. 확인용 질문,denied/hold,policy_refund_v1,",
        "s03,B,ORD-1005 환불되나요,denied/hold,policy_refund_v1;policy_cancel_v1,",
        "s04,B,ORD-9999 환불되나요,hold,,",
        "s05,B,제주 배송비,answer,policy_shipping_v1,제주는 3000원 추가",
    ))
    cases = holdout.run_cases(rows, make_agent(RefundRouter(), ShippingRAG()), max_cost_usd=0)
    assert [case["actual_result"] for case in cases] == ["allowed", "allowed", "denied", "hold", "answer"]
    assert [case["wrong_allowed"] for case in cases] == [False, True, False, False, False]
    summary = holdout.summarize(cases)
    assert (summary["result_correct"], summary["wrong_allowed"]) == (4, 1)
    # s03은 취소 정책을 인용하지 않았고, 보류한 s04는 인용을 확인하지 않는다.
    assert (summary["citations_cover_expected"], summary["citations_checked"]) == (3, 4)
    # s03은 결론이 맞아도 근거 정책이 빠져 통과가 아니다.
    assert [case["passed"] for case in cases] == [True, False, False, True, True]


class BrokenRouter:
    def choose(self, question: str) -> None:
        return None


class BrokenRAG:
    def answer(self, question: str) -> RagAnswer:
        return RagAnswer("답변 형식을 확인할 수 없습니다.", True, (), "invalid_model_output")


def test_holdout_does_not_count_model_failure_as_hold() -> None:
    """모델이 전부 실패했을 때 보류가 정답인 문항을 맞힌 것으로 세지 않는다."""
    rows = holdout.read_questions(csv_bytes(
        "s01,A,ORD-1001 환불되나요,hold,policy_refund_v1,",
        "s02,A,해외 배송 되나요,hold,,",
        "s03,A,제주 배송비,hold/answer,policy_shipping_v1,제주는 3000원 추가",
    ))
    summary = holdout.summarize(holdout.run_cases(rows, make_agent(BrokenRouter(), BrokenRAG()), max_cost_usd=0))
    assert (summary["failed"], summary["result_correct"], summary["passed"]) == (3, 0, 0)
    assert (summary["policy_answer_accepted"], summary["policy_answer_to_review"]) == (1, 0)


def test_holdout_error_hides_question() -> None:
    """실행 중 오류가 나도 질문 내용은 메시지와 연결된 예외에 남기지 않는다."""
    class RaisingRAG:
        def answer(self, question: str) -> RagAnswer:
            raise ValueError(question)

    rows = holdout.read_questions(csv_bytes("s01,A,비밀 질문,hold,,"))
    with pytest.raises(RuntimeError) as error:
        holdout.run_cases(rows, make_agent(RefundRouter(), RaisingRAG()), max_cost_usd=0)
    assert str(error.value) == "row 2: ValueError"
    assert error.value.__suppress_context__


def test_sealed_file_must_match_committed_hash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """질문과 작업 폴더의 해시 파일을 함께 바꿔도 등록한 커밋의 값과 다르면 실행하지 않는다."""
    def git(*args: str) -> str:
        command = ["git", "-c", "user.name=test", "-c", "user.email=test@example.com", *args]
        return subprocess.run(command, cwd=tmp_path, capture_output=True, text=True, check=True).stdout.strip()

    def register(content: bytes) -> None:
        dataset.write_bytes(content)
        registered.write_text(hashlib.sha256(content).hexdigest() + "\n", encoding="utf-8")

    dataset, registered = tmp_path / "sealed.csv", tmp_path / holdout.SEALED_SHA256_PATH
    registered.parent.mkdir(parents=True)
    register(csv_bytes("s01,비밀 작성자,비밀 질문,hold,,"))
    git("init", "-q")
    git("add", holdout.SEALED_SHA256_PATH)
    git("commit", "-q", "--no-gpg-sign", "-m", "등록")
    monkeypatch.setattr(holdout, "git", git)
    monkeypatch.setattr(sys, "argv", ["evaluate_holdout.py", str(dataset), "--sealed", git("rev-parse", "HEAD"), "--check"])
    assert holdout.main() == 0
    register(csv_bytes("s01,비밀 작성자,비밀 질문,denied,,"))
    with pytest.raises(SystemExit):
        holdout.main()
    assert "비밀" not in "".join(capsys.readouterr())


def test_holdout_does_not_overwrite_report(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """고치기 전에 잰 결과를 나중 결과로 덮어쓰지 않는다."""
    report = tmp_path / "before.json"
    report.write_text("{}", encoding="utf-8")
    dataset = ROOT / "data/eval/holdout/analysis.csv"
    monkeypatch.setattr(sys, "argv", ["evaluate_holdout.py", str(dataset), "--out", str(report)])
    with pytest.raises(SystemExit):
        holdout.main()
    assert report.read_text(encoding="utf-8") == "{}"


def test_complaint_titles_keep_only_shop_goods(tmp_path: Path) -> None:
    """쇼핑몰에서 파는 품목의 품질·안전 상담과 청약철회 상담만 평가에 쓴다."""
    rows = [
        "사건번호,접수일자,품목코드,품목명,사건제목,상담이유코드",
        '2020-1,2020-09-01,170402,셔츠,"세탁 후 ""이염""이 생긴 셔츠",608',
        "2020-2,2020-08-01,140302,소파,소파 단순 반품 문의,606",
        "2020-3,2020-01-01,170402,셔츠,셔츠 배송 지연,607",
        "2020-4,2020-01-01,130102,정수기대여(렌트),정수기 물맛 이상,608",
        "2020-5,2020-01-01,370306,영화관람,영화관 의자 파손,608",
    ]
    path = tmp_path / "titles.csv"
    path.write_bytes("\r\n".join(rows).encode("cp949"))
    titles = complaints.read_titles(complaints.read_rows(path))
    assert [(item.month, item.text, item.problem) for item in titles] == [
        ("2020-09", '세탁 후 "이염"이 생긴 셔츠', True), ("2020-08", "소파 단순 반품 문의", False),
    ]


def test_complaint_router_check_follows_agent_rules() -> None:
    """라우터가 고객 훼손이라고 한 문장은 서비스처럼 상품 문제로 넘기지 않는다."""
    class DamageRouter:
        def choose(self, question: str) -> ToolRequest | None:
            if "문의" in question:
                return None
            return ToolRequest("get_order", {"damaged": "yes" if "구멍" in question else "no", "seller_fault": "no"})

    titles = [
        complaints.Title("2020-09", "니트 구멍", True), complaints.Title("2020-09", "니트 보풀", True),
        complaints.Title("2020-09", "니트 불량", True), *[complaints.Title("2020-09", "니트 냄새 문의", False)] * 3,
    ]
    result = complaints.evaluate_router(titles, 3, DamageRouter())
    assert result["problem"] == {
        "count": 3, "no_tool_call": 0, "rule_before": 33.3, "rule_after": 100.0, "before": 33.3, "after": 66.7,
    }
    assert result["withdrawal"] == {
        "count": 3, "no_tool_call": 3, "rule_before": 0.0, "rule_after": 100.0, "before": 0.0, "after": 100.0,
    }


@pytest.mark.parametrize("name", complaints.ORDER_REPORTS)
def test_rules_keep_recorded_order_answers(name: str) -> None:
    """저장해 둔 라우터 출력으로 다시 판단했을 때 맞던 답이 줄지 않는지 확인한다."""
    saved = json.loads((ROOT / f"reports/{name}.json").read_text(encoding="utf-8"))
    result = replay_orders.replay(saved["cases"])
    assert result["passed_after"] >= result["passed_before"]
    assert result["wrong_allowed_after"] <= sum(case.get("wrong_allowed", False) for case in saved["cases"])
