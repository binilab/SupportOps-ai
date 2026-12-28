# 실행·운영 가이드

## 1. Docker Compose로 실행

필요한 것: Docker Compose, 호스트에서 실행 중인 [Ollama](https://ollama.com/download)

```bash
cp .env.example .env
# .env의 SUPPORTOPS_DB_PASSWORD를 URL에 넣을 수 있는 로컬 비밀번호로 변경
ollama pull qwen2.5:3b
ollama pull gemma4:12b
docker compose up -d --build
docker compose ps --all
```

같은 태그로 이미지를 두 번 빌드하면 저장할 때 충돌할 수 있어 `api`에서만 빌드하고 `init`도 그 이미지를 쓴다. Compose는 pgvector가 포함된 PostgreSQL이 준비되면 합성 주문 10건·상품 10건을 적재하고, 적재가 끝난 뒤 API를 띄운다.

- API는 `127.0.0.1:8000`에만 열리고, DB는 외부 포트를 열지 않는다.
- API 컨테이너는 `host.docker.internal:11434`로 호스트의 Ollama에 연결한다.
- `db_data`(DB)와 `model_cache`(임베딩 모델) 볼륨은 `docker compose down` 후에도 남는다. `docker compose down -v`는 둘 다 **삭제**한다.
- 로그: `docker compose logs -f api`

```bash
curl -sS http://127.0.0.1:8000/health
curl -sS http://127.0.0.1:8000/v1/answer -H 'Content-Type: application/json' \
  -d '{"question":"ORD-1008 지금 취소 가능해?","as_of":"2026-10-05"}'
curl -sS http://127.0.0.1:8000/v1/answer -H 'Content-Type: application/json' \
  -d '{"question":"ORD-9999 취소 가능해?","as_of":"2026-10-05"}'
curl -sS http://127.0.0.1:8000/v1/answer -H 'Content-Type: application/json' \
  -d '{"question":"제주도는 배송비가 더 붙어?"}'
```

첫 정책 질문은 임베딩 모델을 내려받고 초기화하느라 느리다 (이 환경에서 약 92초).

### 배포 전 점검

현재 구성은 합성 데이터로 내부 시연할 때 쓴다. 인증과 주문별 접근 제어가 없어 주문번호만 알면 다른 사람의 주문도 조회할 수 있다. 실제 고객 데이터는 연결하지 않고 API 포트는 로컬에만 연다.

```bash
docker compose config --quiet
docker compose up -d --build --wait
docker compose exec -T api python - < scripts/check_deployment.py
```

`/health`는 DB 연결만 확인한다. 점검 스크립트는 API 컨테이너 안에서 주문 취소 가능 여부, 없는 주문의 보류, 제주 추가 배송비와 인용 원문까지 확인한다. 로컬 Ollama 설정과 비어 있는 Langfuse 비밀 키가 필요하다. 세 요청의 처리 결과와 요청 ID를 출력하고 하나라도 실패하면 오류로 종료한다. 금액이 맞더라도 설명에 오류가 있을 수 있으니 출력된 답변도 읽어 본다.

점검이 실패하면 트래픽을 연결하지 않는다. `docker compose ps --all`로 초기화 결과를 보고 `docker compose logs api`에서 요청 ID를 찾는다. 이전 버전으로 돌아갈 때는 직전 검증을 통과한 소스와 설정으로 다시 빌드하고 같은 점검을 반복한다. 기존 DB와 CSV가 다르면 볼륨을 삭제하지 말고 먼저 데이터 버전을 확인한다.

외부에 공개하기 전에는 인증과 주문별 권한 검사, HTTPS, 요청량 제한을 적용하고 동시 요청에서의 응답 시간과 장애 복구를 별도로 검증해야 한다.

2026-12-28에는 별도 Compose 프로젝트에서 새 이미지 태그와 빈 DB, 기존 임베딩 캐시로 기동했다. 주문과 상품이 각각 10건 적재됐고 위 세 요청과 인용 원문 조회가 통과했다. API 컨테이너 안에서 Ollama 주소를 닫힌 포트로 지정한 별도 프로세스로 503과 요청 ID도 확인했다. 캐시가 없는 첫 다운로드와 외부 배포는 이번 점검에 포함하지 않았다.

## 2. Docker 없이 실행

Python 3.11 이상, PostgreSQL, Ollama가 필요하다. DB 주소는 환경 변수로만 넘긴다.

```bash
python3 -m pip install -e '.[dev]'
export SUPPORTOPS_DATABASE_URL='postgresql://USER:PASSWORD@127.0.0.1:5432/supportops'
python3 scripts/init_database.py
PYTHONPATH=src python3 -m uvicorn supportops.api:app --host 127.0.0.1 --port 8000
```

API 없이 질문 하나만 확인하려면 스크립트를 쓴다.

```bash
python3 scripts/ask_policy.py '제주도는 배송비가 더 붙어?'
python3 scripts/ask_support.py 'ORD-1008 지금 취소 가능해?' --as-of 2026-10-05
```

| 환경 변수 | 용도 | 기본값 |
|---|---|---|
| `SUPPORTOPS_DATABASE_URL` | 주문·상품 DB 주소 | 없음 (없으면 `/health`가 503) |
| `OLLAMA_HOST` | Ollama 서버 주소 | Ollama SDK 기본값 |
| `SUPPORTOPS_LLM_PROVIDER` | `ollama`, `openai`, `anthropic` | `ollama` |
| `SUPPORTOPS_AGENT_MODEL` | 주문 라우터 모델 | `qwen2.5:3b` / `gpt-6-luna` / `claude-haiku-5-5` |
| `SUPPORTOPS_RAG_MODEL` | 정책 답변 모델 | `gemma4:12b` / `gpt-6-luna` / `claude-haiku-5-5` |
| `SUPPORTOPS_OPENAI_REASONING_EFFORT` | OpenAI의 reasoning effort | `low` |
| `SUPPORTOPS_ANTHROPIC_EFFORT` | Claude의 effort | `low` |
| `OPENAI_API_KEY` | OpenAI API 키 (`openai`일 때만) | 없음 |
| `ANTHROPIC_API_KEY` | Claude API 키 (`anthropic`일 때만) | 없음 |
| `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `LANGFUSE_BASE_URL` | Langfuse 트레이싱 (키가 없으면 꺼짐) | 없음 |
| `SUPPORTOPS_TRACE_CONTENT` | 트레이스에 질문·답변·주문 내용까지 담을지 | `false` |
| `SUPPORTOPS_TEST_DATABASE_URL` | DB 통합 테스트용 주소 | 없음 (없으면 2개 건너뜀) |

### 상용 API로 실행

기본값은 로컬 Ollama다. `.env`에 `SUPPORTOPS_LLM_PROVIDER=openai`와 `OPENAI_API_KEY`를 넣으면 Compose의 API 서비스가 OpenAI Responses API를 쓴다. 스크립트는 `.env`를 자동으로 읽지 않으므로 셸에 올린 뒤 실행한다.

```bash
set -a; source .env; set +a
SUPPORTOPS_LLM_PROVIDER=openai python3 scripts/ask_support.py 'ORD-1008 지금 취소 가능해?' --as-of 2026-10-05
```

프롬프트, JSON 스키마, 인용·주문 ID 검증, 환불·취소 규칙은 두 provider가 같이 쓴다. 평가 스크립트는 `--max-cost-usd`(기본 1달러)를 넘으면 멈춘다. OpenAI 요청은 `store=False`로 보내 응답을 OpenAI 쪽에 저장하지 않는다.

Claude(`anthropic`) 연결 코드와 가짜 클라이언트 테스트도 있지만, API 키가 없어 실제 호출로는 검증하지 않았다.

## 3. API

### `GET /health`

DB에 `SELECT 1`을 보내 성공하면 `{"status": "ok"}`. Ollama 모델 준비 상태는 확인하지 않는다.

### `POST /v1/answer`

요청

```json
{"question": "ORD-1008 지금 취소 가능해?", "as_of": "2026-10-05"}
```

- `question`: 공백을 뺀 1~2000자
- `as_of`: 환불 기간 계산 기준일 (ISO 날짜, 생략하면 오늘). 질문에 `2026-10-05 기준`처럼 기준일을 적으면 그 날짜가 우선한다.

응답

| 필드 | 내용 |
|---|---|
| `answer` | 답변 문구 |
| `abstained` | 보류했으면 `true` |
| `outcome` | 처리 결과 코드 (예: `cancel_request_allowed`, `order_not_found`, `invalid_citation`) |
| `citations` | 인용한 정책 (`policy_id`, `chunk_id`, `source_path`) |
| `trace` | 실행한 도구와 결과 (`get_order`, `get_product`, `check_refund_eligibility` 등) |

모든 응답에 `X-Request-ID` 헤더가 붙는다.

| 상태 코드 | 경우 |
|---|---|
| 422 | 입력 형식 오류 |
| 503 | DB 미설정·접속 장애, LLM 호출 장애 |
| 500 | 그 밖의 내부 오류 (예외 내용은 응답에 넣지 않음) |

### 로그

요청마다 JSON 한 줄을 남긴다: 요청 ID, 경로, 상태 코드, 결과 코드, 보류 여부, 지연 시간, LLM 입력·출력 토큰 수, API 비용(`model_cost`, USD). 모델을 호출하지 않았으면 토큰 값은 `null`이고, 로컬 모델이거나 단가를 모르는 모델이면 비용은 `null`이다. 애플리케이션 로그의 경로는 라우트 형식으로 기록한다. 처리 중 예외가 나면 원문 대신 예외 종류(`error_type`)만 남긴다. Uvicorn과 프록시의 접근 로그에는 실제 URL이 남을 수 있으므로 질문이나 주문번호를 URL에 넣지 않는다.

### 트레이싱 (Langfuse)

`LANGFUSE_PUBLIC_KEY`와 `LANGFUSE_SECRET_KEY`가 있으면 요청마다 아래 단계를 Langfuse에 남긴다. 키가 없으면 트레이싱 코드는 아무것도 하지 않는다.

```text
handle-answer-request            (API 요청, 로그의 request_id를 메타데이터로)
└ answer-support-question        agent: 결과 코드, 보류 여부, 인용 청크
  ├ route-order-question         generation: 모델, 토큰, 비용
  ├ get-order / get-product      tool: 조회 여부
  ├ check-*-eligibility          tool: 규칙 판정 사유
  └ answer-policy-question       chain: 보류 사유, 인용, 코드가 덧붙인 조건
    ├ retrieve-policies          retriever: RRF 순위
    │ ├ search-bm25              retriever: BM25 순위, 질문 토큰이 문서 어휘에 있는지
    │ └ search-embedding         retriever: 임베딩 순위
    └ generate-policy-answer     generation: 모델, 토큰, 비용
```

서비스 로그와 같은 원칙으로, 기본값에서는 질문·답변·주문 내용은 보내지 않고 단계, 순위, 점수, 토큰, 비용, 결과 코드만 보낸다. 합성 데이터로 실패를 분석할 때만 `SUPPORTOPS_TRACE_CONTENT=true`로 원문까지 보낸다. `scripts/show_trace.py <trace_id>`는 저장된 트레이스를 터미널에 트리로 출력한다.

### MCP 서버

에이전트가 쓰는 정책 검색, 주문 조회, 환불·취소 규칙 판단을 MCP 서버로도 열었습니다. MCP를 지원하는 다른 LLM 클라이언트가 붙어도 에이전트와 같은 규칙으로 판단하게 하려는 것입니다. 네 도구 모두 조회만 하는 읽기 전용(`readOnlyHint`)으로 표시했고, DB 대신 저장소의 CSV를 읽어서 Docker 없이 실행됩니다.

| 도구 | 하는 일 |
|---|---|
| `search_policy` | 정책 섹션을 검색해 인용할 `chunk_id`와 원문을 돌려줍니다. 기본은 BM25이고 `SUPPORTOPS_MCP_RETRIEVER=hybrid`이면 서비스와 같은 하이브리드 검색을 씁니다. |
| `get_order` | 주문과 상품 정보를 조회합니다. |
| `check_refund` | 기준일을 받아 단순 변심 환불을 신청할 수 있는지 판단합니다. |
| `check_cancel` | 전체 주문 취소를 요청할 수 있는지 판단합니다. |

```bash
python3 -m pip install -e .
python3 -m supportops.mcp_server     # stdio로 실행
```

클라이언트 설정에는 `{"command": "python3", "args": ["-m", "supportops.mcp_server"]}`를 등록하면 됩니다. 주문 ID나 날짜 형식이 틀리면 추측하지 않고 오류로 돌려줍니다. `tests/test_mcp_server.py`는 주문 10건 모두에서 MCP 도구의 환불 판단이 에이전트가 쓰는 규칙과 같은지 확인합니다.

## 4. 테스트와 CI

```bash
python3 scripts/validate_gold_dataset.py
python3 -m pytest -q
```

DB 통합 테스트(pgvector 저장·검색, API의 DB 경로)까지 돌리려면 테스트 전용 DB를 따로 준비한다. Compose의 DB는 호스트 포트를 열지 않으므로 쓸 수 없다.

```bash
docker run --rm --name supportops-test-db \
  -e POSTGRES_USER=supportops -e POSTGRES_DB=supportops \
  -e POSTGRES_PASSWORD="$SUPPORTOPS_DB_PASSWORD" \
  -p 127.0.0.1:55432:5432 -d pgvector/pgvector:0.8.7-pg17
SUPPORTOPS_TEST_DATABASE_URL="postgresql://supportops:$SUPPORTOPS_DB_PASSWORD@127.0.0.1:55432/supportops" \
  python3 -m pytest -q
docker stop supportops-test-db
```

GitHub Actions(`.github/workflows/ci.yml`)는 push와 pull request마다 Python 3.11, CPU용 PyTorch, pgvector PostgreSQL을 준비해 평가셋 검증과 pytest 전체를 실행하고 `docker compose config`도 확인한다. CI는 가짜 모델로 규칙·검증·DB 경로를 확인하므로 Ollama나 API 키나 Langfuse 키가 필요 없다. 테스트는 셸에 Langfuse 키가 있어도 트레이스를 보내지 않는다. 실제 LLM 답변 품질은 [실험 기록](EXPERIMENTS.md)을 본다.

## 5. 문제 해결

| 증상 | 원인과 해결 |
|---|---|
| `docker compose up`이 바로 실패 | `.env`에 `SUPPORTOPS_DB_PASSWORD`가 없다. |
| DB 인증 실패 | 기존 볼륨이 있는 상태에서 `.env` 비밀번호만 바꿨다. DB 안에서 비밀번호를 바꾸거나, 데이터를 버려도 되면 `docker compose down -v` 후 다시 띄운다. |
| `/health`는 200인데 답변이 503 | 호스트 Ollama가 꺼져 있거나 모델을 받지 않았다. 컨테이너에서 호스트 Ollama로 접속이 허용돼야 한다. |
| 첫 정책 질문이 매우 느림 | 임베딩 모델 다운로드. 두 번째부터는 `model_cache` 볼륨을 쓴다. |
| 적재 컨테이너가 오류로 종료 | DB의 기존 데이터가 CSV와 다르다. 적재는 덮어쓰지 않고 오류를 낸다. |
