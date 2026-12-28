"""evaluate_rag.py 보고서의 정책 답변을 LLM judge로 채점한다. 사람의 검토가 아니다.

문항마다 Gold의 필수 사실이 답변에 있는지 하나씩 판정하고, 인용한 정책에 없는 내용을 말했는지 본다.
judge에게는 어떤 모델의 답변인지 알려 주지 않는다. judge 모델은 비교 대상(gpt-6-luna, gpt-6.2-sol)과 다른 모델이다.
여러 보고서에 같은 답변이 있으면 한 번만 채점한다. 질문, 필수 사실, 정책 원문, 채점 설정 중 하나라도 바뀌면 다시 채점한다.
--calibrate를 주면 기존 수동 검토(reports/phase4_review.json)와 judge 판정이 얼마나 같은지도 잰다.

실행:
  python3 scripts/judge_rag.py --calibrate > reports/providers/judge_calibration.json
  python3 scripts/judge_rag.py reports/providers/rag_*_run*.json --cache reports/providers/judge_cache.jsonl \\
      > reports/providers/judge.json
--cache-only를 더하면 API를 부르지 않고 저장된 판정만으로 만든다. 판정이 없는 문항은 unjudged_ids에 남긴다.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from supportops.lexical import load_policy_documents  # noqa: E402
from supportops.openai_models import make_client, usage_of  # noqa: E402
from supportops.tracing import flush, observe  # noqa: E402

JUDGE_MODEL = "gpt-6.3-astra"
JUDGE_EFFORT = "low"
JUDGE_PROMPT = """당신은 고객지원 답변을 채점합니다. 답변을 쓴 모델이 누구인지는 알 수 없습니다.

1. 필수 사실마다 답변이 그 사실을 전달하는지 판정하세요. 표현이 달라도 뜻이 같으면 covered=true입니다.
   질문에 이미 나온 전제는 답변이 되풀이하지 않아도 됩니다. 필수 사실의 조건, 숫자, 예외 중 하나라도 빠지거나 틀리면 covered=false입니다.
2. 답변에 정책 원문이 뒷받침하지 않거나 원문과 어긋나는 구체적 주장이 있으면 unsupported_claim=true로 판정하세요.
   안내 문구나 정책을 풀어 쓴 표현은 해당하지 않습니다.
3. 판정 이유는 한 문장으로 쓰세요. 답변의 길이나 문체는 채점하지 마세요."""
JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "facts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"number": {"type": "integer"}, "reason": {"type": "string"}, "covered": {"type": "boolean"}},
                "required": ["number", "reason", "covered"],
                "additionalProperties": False,
            },
        },
        "unsupported_reason": {"type": "string"},
        "unsupported_claim": {"type": "boolean"},
    },
    "required": ["facts", "unsupported_reason", "unsupported_claim"],
    "additionalProperties": False,
}
PROMPT_SHA256 = hashlib.sha256(JUDGE_PROMPT.encode("utf-8")).hexdigest()
CALIBRATION_REPORT = ROOT / "reports" / "phase4_rag_local.json"
CALIBRATION_REVIEW = ROOT / "reports" / "phase4_review.json"


def input_sha256(content: str) -> str:
    """판정을 다시 써도 되는지 가리는 키. 채점 결과에 영향을 주는 입력과 설정을 모두 넣는다."""
    parts = [JUDGE_MODEL, JUDGE_EFFORT, JUDGE_PROMPT, JUDGE_SCHEMA, content]
    return hashlib.sha256(json.dumps(parts, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


class Judge:
    """답변을 채점하고 쓴 비용을 더한다. 채점 입력이 똑같은 답변은 다시 채점하지 않는다."""

    def __init__(self, max_cost_usd: float, cache_path: Path | None = None, cache_only: bool = False) -> None:
        self.client = None if cache_only else make_client()
        self.max_cost_usd = max_cost_usd
        self.cost = 0.0
        self.calls = 0
        self.cache: dict[str, dict] = {}
        # 판정을 하나씩 파일에 남겨, 중간에 멈춰도 다시 실행할 때 이미 채점한 답변은 건너뛴다.
        self.cache_path = cache_path
        if cache_path is not None and cache_path.exists():
            for line in cache_path.read_text(encoding="utf-8").splitlines():
                item = json.loads(line)
                self.cache[item["input_sha256"]] = item["verdict"]
        self.policies = {item.policy_id: item.text for item in load_policy_documents(ROOT / "data/raw/policies", ROOT)}

    def score(self, case: dict) -> dict | None:
        """답변해야 하는 문항 하나를 채점한다. 보류한 답변은 judge를 부르지 않고 오답으로 둔다. cache-only에서 판정이 없으면 None."""
        if case["abstained"]:
            return {"correct": False, "unsupported_claim": False, "facts": [], "note": "abstained"}
        content = self.content(case)
        key = input_sha256(content)
        if key not in self.cache and self.client is None:
            return None
        if key not in self.cache:
            self.cache[key] = self._ask(case, content)
            if self.cache_path is not None:
                with self.cache_path.open("a", encoding="utf-8") as file:
                    record = {"input_sha256": key, "case_id": case["id"], "answer": case["answer"], "verdict": self.cache[key]}
                    file.write(json.dumps(record, ensure_ascii=False) + "\n")
        return self.cache[key]

    def content(self, case: dict) -> str:
        """judge에게 보낼 글을 만든다. 정답 정책과 인용한 정책의 원문을 함께 준다."""
        policy_ids = sorted({*case["expected_policy_ids"], *(item["policy_id"] for item in case["citations"])})
        policies = "\n\n".join(self.policies[item] for item in policy_ids)
        facts = "\n".join(f"{number}. {fact}" for number, fact in enumerate(case["expected_facts"], start=1))
        return f"정책 원문:\n{policies}\n\n질문: {case['question']}\n\n필수 사실:\n{facts}\n\n채점할 답변:\n{case['answer']}"

    def _ask(self, case: dict, content: str) -> dict:
        if self.cost >= self.max_cost_usd:
            raise RuntimeError(f"Judge cost {self.cost:.4f} USD reached --max-cost-usd")
        with observe("judge-policy-answer", "evaluator", metadata={"case_id": case["id"]}):
            with observe("generate-verdict", "generation", input=content, model=JUDGE_MODEL) as step:
                response = self.client.responses.create(
                    model=JUDGE_MODEL,
                    instructions=JUDGE_PROMPT,
                    input=content,
                    reasoning={"effort": JUDGE_EFFORT},
                    max_output_tokens=8192,
                    text={"format": {"type": "json_schema", "name": "verdict", "strict": True, "schema": JUDGE_SCHEMA}},
                    store=False,
                )
                input_tokens, output_tokens, cost = usage_of(response, JUDGE_MODEL)
                step.record_generation(response.output_text, input_tokens, output_tokens, cost)
        self.cost += cost or 0.0
        self.calls += 1
        if response.status != "completed":
            raise RuntimeError(f"Judge stopped with status {response.status} on {case['id']}")
        verdict = json.loads(response.output_text)
        if sorted(item["number"] for item in verdict["facts"]) != list(range(1, len(case["expected_facts"]) + 1)):
            raise RuntimeError(f"Judge did not score every fact on {case['id']}")
        verdict["correct"] = all(item["covered"] for item in verdict["facts"])
        return verdict


def judge_report(judge: Judge, path: Path) -> dict:
    """보고서 하나에서 답변해야 하는 문항을 모두 채점한다."""
    raw = path.read_bytes()
    report = json.loads(raw)
    cases = [case for case in report["cases"] if case["expected_answer"]]
    scores = {case["id"]: judge.score(case) for case in cases}
    verdicts = {case_id: item for case_id, item in scores.items() if item is not None}
    return {
        "report": path.name,
        "report_sha256": hashlib.sha256(raw).hexdigest(),
        "model": report["model"],
        "case_count": len(cases),
        "unjudged_ids": [case_id for case_id, item in scores.items() if item is None],
        "all_facts_count": sum(item["correct"] for item in verdicts.values()),
        "missing_fact_ids": [case_id for case_id, item in verdicts.items() if not item["correct"]],
        "unsupported_claim_ids": [case_id for case_id, item in verdicts.items() if item["unsupported_claim"]],
        "verdicts": verdicts,
    }


def calibrate(judge: Judge) -> dict:
    """사람이 검토한 기존 답변 25개를 judge로도 채점해 판정이 같은 비율을 구한다."""
    review = json.loads(CALIBRATION_REVIEW.read_text(encoding="utf-8"))
    result = judge_report(judge, CALIBRATION_REPORT)
    if result["report_sha256"] != review["report_sha256"]:
        raise ValueError("Review does not match the response report")
    human_wrong = set(review["incorrect_answer_ids"])
    judge_wrong = set(result["missing_fact_ids"])
    return {
        "human_review": CALIBRATION_REVIEW.name,
        "case_count": result["case_count"],
        "agreement_count": result["case_count"] - len(human_wrong ^ judge_wrong),
        "human_incorrect_ids": sorted(human_wrong),
        "judge_incorrect_ids": sorted(judge_wrong),
        "verdicts": result["verdicts"],
    }


def main() -> int:
    """보고서들을 채점하고 판정과 judge 비용을 출력한다."""
    parser = argparse.ArgumentParser(description="정책 답변을 LLM judge로 채점합니다.")
    parser.add_argument("reports", type=Path, nargs="*")
    parser.add_argument("--calibrate", action="store_true", help="기존 수동 검토와 일치율을 함께 측정")
    parser.add_argument("--max-cost-usd", type=float, default=4.0)
    parser.add_argument("--cache", type=Path, help="판정을 한 줄씩 저장하고 다시 쓰는 JSONL 파일")
    parser.add_argument("--cache-only", action="store_true", help="API를 부르지 않고 --cache의 판정만 사용")
    args = parser.parse_args()
    if args.cache_only and (args.cache is None or args.calibrate):
        parser.error("--cache-only는 --cache와 함께 쓰고, --calibrate와는 같이 쓸 수 없습니다.")
    judge = Judge(args.max_cost_usd, args.cache, args.cache_only)
    output = {
        "scored_by": "LLM judge",
        "judge_model": JUDGE_MODEL,
        "judge_effort": JUDGE_EFFORT,
        "judge_prompt_sha256": PROMPT_SHA256,
        "calibration": calibrate(judge) if args.calibrate else None,
        "reports": [judge_report(judge, path) for path in args.reports],
    }
    print(json.dumps({**output, "judge_call_count": judge.calls, "judge_cost_usd": judge.cost}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    finally:
        flush()
