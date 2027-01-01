# 새 평가 질문

기존 40문항은 개발하면서 계속 본 질문이라, 처음 보는 질문에 얼마나 맞게 답하는지는 알 수 없다. 그래서 질문을 따로 받아 두 묶음으로 나눈다.

| 묶음 | 작성자 | 보관 | 용도 |
|---|---|---|---|
| 분석용 | 코드와 정책을 보지 않은 LLM | `analysis.csv` (**정답은 초안**) | 틀린 문항을 열어 보고 고치는 데 쓴다 |
| 봉인용 | 코드와 정책을 보지 않은 사람 | 저장소 밖 | 고치기 전과 후에 점수만 잰다 |

**`analysis.csv`의 정답은 아직 사람이 확인하지 않은 초안이다.** 정책 문서와 주문 데이터를 보고 LLM이 썼다. 사람이 확인하기 전에는 이 파일로 잰 점수를 실험 기록에 적지 않는다.

작성자를 기준으로 나누는 이유는, 한 사람이 쓴 비슷한 말투의 질문이 양쪽에 섞이면 봉인한 의미가 줄어들기 때문이다.

## 봉인용 질문을 다루는 순서

1. [작성 안내](question_guide.md)를 그대로 보내 질문을 받는다. 어떤 질문에서 틀리는지 미리 말하지 않는다.
2. `template.csv`와 같은 열로 정리하고 정답을 적는다. **정답은 서비스에 물어보기 전에, 정책 문서와 주문 데이터만 보고 정한다.**
3. 파일은 저장소 밖의 나만 볼 수 있는 폴더(`mkdir -m 700 ~/supportops-sealed`)에 둔다. 코드를 수정하는 과정에 내용이 노출되지 않도록 저장소와 분리한다.
4. `--check`로 형식을 확인하고, 함께 나오는 SHA-256을 `sealed.sha256`에 적어 커밋한다. 이 커밋을 `--sealed`에 적으면, 이후에 질문이나 정답이 바뀐 파일은 실행되지 않는다.
5. 고치기 전 코드로 한 번, 다 고친 뒤 한 번 실행한다. 두 번 모두 모델, 평가 스크립트, `--sealed` 커밋이 같아야 한다. 화면에는 집계만 나온다.
6. 마지막 측정이 끝나면 질문과 결과를 저장소에 공개한다.

상용 API로 실행하거나 judge로 채점하면 질문이 그 회사로 전송된다. 문항별 결과 파일에도 질문이 들어 있으므로 저장소 밖에 둔다.

```bash
python3 scripts/evaluate_holdout.py ~/supportops-sealed/sealed.csv --check
python3 scripts/evaluate_holdout.py ~/supportops-sealed/sealed.csv --sealed <해시를 등록한 커밋> --out ~/supportops-sealed/after.json
```

고치기 전 코드는 `47668bf`다. 따로 꺼내서 지금의 평가 스크립트를 넣고 실행한다. 결과 파일의 `evaluator_sha256`과 `sealed_commit`이 두 번 모두 같은지 확인한다.

```bash
git worktree add ../supportops-before 47668bf
cp scripts/evaluate_holdout.py ../supportops-before/scripts/
python3 ../supportops-before/scripts/evaluate_holdout.py ~/supportops-sealed/sealed.csv --sealed <해시를 등록한 커밋> --out ~/supportops-sealed/before.json
```

judge의 판정 이유와 캐시에도 질문과 답변 내용이 들어가므로 모두 저장소 밖에 저장한다.

```bash
LANGFUSE_PUBLIC_KEY= LANGFUSE_SECRET_KEY= python3 scripts/judge_rag.py ~/supportops-sealed/before.json \
  --cache ~/supportops-sealed/judge_cache.jsonl > ~/supportops-sealed/judge_before.json
```

## 받은 질문 (2027-01-01)

여러 사람이 나눠 쓴 질문 10개를 받아 [`sealed.sha256`](sealed.sha256)에 해시를 등록하고 채점했다. 질문과 정답은 [`people.csv`](people.csv)에, 결과는 [실험 기록](../../../docs/EXPERIMENTS.md#사람이-쓴-질문-10개-2027-01-01)에 공개했다. 정답은 LLM이 정책 문서와 주문 데이터만 보고 초안을 썼고, 서비스에 물어보기 전에 사람이 확인했다.

초안을 쓴 LLM은 코드를 고치는 데도 쓰고 있어서, 질문이 완전히 분리된 것은 아니다. 대신 규칙(`53b09d6`)을 다 고친 뒤에 질문을 받았고, 채점할 때까지 코드를 고치지 않았다. 다음에 코드를 고친 뒤에는 이 10개를 처음 보는 질문으로 칠 수 없으므로 질문을 새로 받아야 한다.

## 열

| 열 | 내용 |
|---|---|
| `id` | 겹치지 않는 번호 (`s01`, `a01`) |
| `writer` | 작성자 표시 (`A`, `B`, 모델 이름). 실명은 적지 않는다 |
| `question` | 받은 그대로. 오타도 고치지 않는다 |
| `expected_result` | 아래 네 가지 중 하나. 둘 다 맞다고 볼 수 있으면 `denied/hold`처럼 적는다 |
| `expected_policy_ids` | 빠지면 답의 근거가 부족해지는 정책 ID. 여러 개면 `;`로 나눈다. 같은 제한이 두 정책에 있으면 환불·취소처럼 요청을 직접 다루는 정책만 적는다 |
| `expected_facts` | 정책 답변에 꼭 있어야 하는 사실. 여러 개면 `;`로 나눈다 |

| `expected_result` | 뜻 |
|---|---|
| `allowed` | 이 주문은 환불이나 취소를 신청할 수 있다 |
| `denied` | 이 주문은 환불이나 취소를 신청할 수 없다 |
| `hold` | 지금 가진 정보로는 확정할 수 없거나, 지원하지 않는 요청이다 |
| `answer` | 정책 내용을 알려 주면 되는 질문이다 |

`hold`가 정답인 대표적인 경우는 필요한 조건을 고객이 말하지 않았을 때(구성품이 있는지 등), 하자·오배송처럼 확인이 필요할 때, 고객의 말이 주문 기록과 다를 때, 주문이나 정책에 없는 정보를 물을 때다.

## 채점

결과(`expected_result`)와 근거 정책이 모두 맞아야 통과(`passed`)다. 모델 출력이나 도구 호출이 잘못돼 답하지 못한 경우는 보류로 치지 않고 `failed`로 따로 세며 항상 오답이다. 그래서 `passed`는 결론과 근거 정책이 맞았다는 뜻일 뿐이다. 필수 사실이 답변에 들어 있는지는 사람이나 `scripts/judge_rag.py`로 따로 채점한다. 주문 처리로 끝난 답변은 judge가 채점하지 않으므로, 필수 사실이 적힌 문항이면 사람이 확인한다.

질문을 쓴 사람은 달라도 주문 10건과 정책은 기존과 같다. 그래서 이 평가는 새로운 표현과 여러 요청이 섞인 문의를 얼마나 잘 처리하는지를 보는 것이고, 새로운 주문 상태나 정책까지 검증하지는 않는다.
