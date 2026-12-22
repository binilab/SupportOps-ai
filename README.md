# SupportOps AI

**근거를 인용하고, 근거가 부족하면 답하지 않는 한국어 커머스 고객지원 에이전트**

가상의 쇼핑몰 MoaShop 상담원을 돕는 읽기 전용 상담 보조 시스템입니다.

## 개선 사례 · 오배송 교환 답변

**질문** “사진 확인 결과 회사 오배송으로 판정됐어. 환불이나 교환이 가능하고 배송비는 누가 내?”

- **수정 전 답변 발췌** “회사 귀책으로 확인된 오배송의 경우 환불이나 교환이 가능합니다.”
- **수정 후 답변** “회사 귀책으로 확인된 오배송의 경우 환불과 교환이 모두 가능하며, 이때 발생하는 배송비는 MoaShop이 부담합니다. 다만, 교환을 원하실 경우 동일 옵션의 재고가 있어야 가능합니다.”

교환 정책은 소제목 단위로 모델에 전달합니다. 모델은 오배송 조항(§3)을 인용하면서 별도 조항(§4)에 있던 재고 조건을 빠뜨렸고, 프롬프트를 수정한 뒤에도 같은 질문에서 조건이 빠졌습니다. §3에 기존 재고 조건을 함께 적자 답변에도 조건이 들어갔습니다. [실제 응답 원문과 8문항 비교](docs/EXPERIMENTS.md#교환-재고-조건-재평가-2026-12-02)

그런데 다른 `gemma4:12b` 빌드(MLX)에서는 같은 질문에서 조건이 다시 빠졌습니다. 그래서 인용한 조항의 필수 조건이 답변에 없으면 코드가 조건 문장을 덧붙이고 실행 내역에 남기도록 바꿨습니다. [기록](docs/EXPERIMENTS.md#모델-빌드가-바뀌자-다시-빠진-재고-조건-2026-12-03)

## 어떤 질문에 답하나요

- **정책 질문** ("제주도는 배송비가 더 붙어?") → 정책 문서를 검색해 답하고, 어떤 문서의 어느 섹션을 근거로 했는지 함께 보여 줍니다.
- **주문 질문** ("ORD-1008 지금 취소 가능해?") → 주문·상품을 조회한 뒤 Python 규칙으로 환불·취소 가능 여부를 판단합니다.
- **근거가 부족한 질문** → 지어내지 않고 "확인할 수 없다"고 보류합니다.

실제 환불·취소는 실행하지 않으며, 모든 데이터는 직접 설계한 합성 데이터입니다.

![실제 API 응답을 재생한 데모](demo/supportops-demo.gif)

## 핵심 결과

평가셋 40문항(정답 정책·필수 사실·도구 호출 여부를 미리 정해 둔 고정 데이터)으로 측정했습니다.

| 항목 | 결과 |
|---|---|
| 정책 검색 Recall@5 | BM25 0.946 · 임베딩 0.919 → **하이브리드(RRF) 0.973** |
| 정책 답변: 필수 사실을 모두 포함 | **22/25** (수동 검토) |
| 정책 답변: 정답 정책 ID 기준 인용 정밀도 / 재현율 | **0.980 / 0.960** (자동 대조) |
| 답하면 안 되는 질문을 보류 | **15/15** |
| 주문 질문: 도구 호출·판정·보류가 모두 정답 | **11/11** |

위 표는 최초 개발 평가 결과입니다. 인용 지표는 어떤 정책을 인용했는지 비교하며, 답변이 교환 재고 같은 적용 조건까지 반영했는지는 필수 사실 검토에서 따로 확인했습니다. 실험 과정과 누락 사례는 [실험 기록](docs/EXPERIMENTS.md)에 있습니다.

## 동작 구조

```mermaid
flowchart LR
    Q["상담원 질문"] --> API["FastAPI"] --> A["SupportAgent"]
    A -->|주문 ID 있음| T["라우터 LLM<br/>qwen2.5:3b"]
    T --> V["주문 ID·요청 종류 검증"] --> SQL["PostgreSQL<br/>주문·상품 조회"]
    SQL --> RULE["Python 환불·취소 규칙"] --> OUT["답변 · 보류 · 인용 · 실행 내역"]
    A -->|정책 질문| RET["BM25 + 임베딩<br/>RRF 결합 검색"]
    RET --> LLM["답변 LLM<br/>gemma4:12b"] --> CITE["인용 ID 검증"] --> OUT
```

**정책 질문 처리**
1. 정책 Markdown 8개를 소제목 단위로 나눈 35개 청크에서 BM25와 임베딩 검색을 각각 실행합니다.
2. 두 검색의 순위를 RRF로 합쳐 상위 정책 3개를 고릅니다.
3. LLM에 근거 청크를 주고 JSON(답변, 보류 여부, 사용한 청크 ID)으로 답하게 합니다.
4. 모델이 인용한 청크 ID가 실제로 넘겨준 근거에 있는지 코드로 확인하고, 아니면 답변을 보류합니다.

**주문 질문 처리**
1. 작은 LLM이 `get_order` 도구 호출과 요청 종류(환불/취소/배송)를 제안합니다.
2. 제안된 주문 ID가 질문의 주문 ID와 다르거나 요청 종류가 이상하면 조회하지 않습니다.
3. 주문·상품을 조회하고, 환불·취소 가능 여부는 LLM이 아니라 Python 규칙이 판단합니다.
4. 답변 문구와 인용 정책도 규칙 판단 결과에 따라 코드에서 정합니다.

## 설계에서 중요하게 본 것

- **판단은 코드로.** 환불 기간(배송 완료 다음 날부터 7일), 주문제작·위생·디지털 상품 제한처럼 조건이 명확한 규칙은 LLM에 맡기지 않았습니다. 같은 입력에는 항상 같은 결과가 나오고 테스트로 검증할 수 있습니다.
- **LLM 출력은 검증 후에만 사용.** 라우터가 잘못 옮겨 적은 주문 ID로 다른 주문을 조회하지 않고, 답변 LLM이 만들어 낸 인용 ID는 거부합니다.
- **평가셋을 먼저 고정.** 검색 방식을 바꾸기 전에 평가셋을 만들고, 성능에 맞춰 평가셋이나 정책 문구를 고치지 않았습니다.
- **프레임워크는 필요할 때만.** 검색 1회 → 생성 1회 → 검증으로 끝나는 구조라 LangChain/LangGraph 없이 직접 구현했습니다.

선택 이유와 대안은 [설계 결정](docs/DESIGN.md)에 있습니다.

## 실행

Docker Compose와 [Ollama](https://ollama.com/download)가 필요합니다.

```bash
cp .env.example .env          # SUPPORTOPS_DB_PASSWORD 값을 바꿔 주세요
ollama pull qwen2.5:3b
ollama pull gemma4:12b
docker compose up -d --build

curl -sS http://127.0.0.1:8000/v1/answer \
  -H 'Content-Type: application/json' \
  -d '{"question":"ORD-1008 지금 취소 가능해?","as_of":"2026-10-05"}'
```

브라우저에서 `http://127.0.0.1:8000`을 열면 상담원 화면에서 같은 질문을 보내고, 답변·인용한 정책 원문·도구 실행 내역을 한 화면에서 볼 수 있습니다.

응답 예시: `outcome: cancel_request_allowed`, 인용 `policy_cancel_v1::01`, "실제 취소는 실행하지 않았습니다." 존재하지 않는 주문(`ORD-9999`)은 보류합니다. 첫 정책 질문은 임베딩 모델을 내려받느라 1분 이상 걸릴 수 있습니다.

API 명세, 로컬 실행, 테스트 DB 설정은 [실행·운영 가이드](docs/OPERATIONS.md)를 참고해 주세요.

## MCP 서버로 도구 쓰기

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

## PDF·워드·엑셀·PPT 정책 문서 읽기

실제 정책은 Markdown보다 PDF나 워드, 엑셀, 교육용 PPT로 오는 경우가 많아서, 같은 정책 8개를 네 형식으로 바꿔 놓고 다시 읽어 봤습니다 (`data/raw/policy_formats/`). `src/supportops/documents.py`가 형식마다 제목·소제목·목록을 되살려 Markdown과 같은 섹션 청크로 만듭니다.

| 읽는 방법 | 섹션 일치 | 머리말·꼬리말이 섞인 청크 | 정책 검색 Recall@5 | 1위 근거 보존 |
|---|---:|---:|---:|---:|
| 구조 복원 (DOCX·XLSX·PPTX) | 35/35 | 0 | 0.946 | 37/37 |
| 구조 복원 (PDF) | 32/35 | 0 | 0.946 | 36/37 |
| 글자만 뽑아 200자씩 자르기 | 0/35 | PPTX 24/24 · PDF 8/23 | 0.946 | 16~18/37 |

정책 단위 Recall@5는 어떤 방법이든 0.946으로 같았습니다. 하지만 글자만 뽑아 자르면 Markdown에서 1위였던 근거 섹션이 1위 청크에 통째로 들어 있는 문항이 37개 중 16~18개뿐이었습니다. 검색 지표가 같아도 LLM에 넘어가는 근거는 달라질 수 있어서 따로 쟀습니다. PDF는 줄이 바뀐 자리의 띄어쓰기를 11곳 중 8곳만 맞게 되살렸고, 남은 문제는 [실험 기록](docs/EXPERIMENTS.md#5-문서-형식별-읽기-pdfdocxxlsxpptx)에 정리했습니다.

```bash
python3 scripts/evaluate_formats.py > reports/format_parsing_bm25.json
```

## 테스트

```bash
python3 -m pip install -e '.[dev]'
python3 scripts/validate_gold_dataset.py   # 평가셋 형식·정책 ID 검증
python3 -m pytest -q                       # DB 없이 65개 통과, DB 통합 테스트 2개는 건너뜀
```

GitHub Actions CI는 PostgreSQL/pgvector를 띄워 DB 통합 테스트까지 67개를 모두 실행합니다. CI에서는 실제 LLM 대신 가짜 모델을 써서 규칙·검증 경로를 확인합니다.

## 코드 구성

| 경로 | 역할 |
|---|---|
| `src/supportops/lexical.py` | 정책 문서를 청크로 나누고 BM25로 검색 |
| `src/supportops/dense.py` | 다국어 임베딩 모델로 검색 |
| `src/supportops/hybrid.py` | 두 검색 결과를 RRF로 결합 |
| `src/supportops/vector_store.py` | pgvector 저장·검색 (메모리 검색과 결과 비교용) |
| `src/supportops/rag.py` | 근거 기반 답변 생성과 인용 검증 |
| `src/supportops/openai_models.py`, `anthropic_models.py`, `providers.py` | 상용 API 구현과 provider 선택 (Claude는 실제 호출 미검증) |
| `src/supportops/eligibility.py` | 환불·취소 가능 여부 규칙 |
| `src/supportops/agent.py` | 주문/정책 질문 분기, 도구 호출 검증, 답변 구성 |
| `src/supportops/structured.py`, `database.py` | 주문·상품 데이터 (CSV, PostgreSQL) |
| `src/supportops/api.py` | FastAPI 서비스와 구조화 로그 |
| `src/supportops/tracing.py` | Langfuse 트레이싱 (키가 없으면 꺼짐, 기본값은 원문 제외) |
| `src/supportops/mcp_server.py` | 같은 도구를 MCP 서버로 제공 (읽기 전용) |
| `src/supportops/documents.py` | PDF·DOCX·XLSX·PPTX 정책 문서를 섹션 구조로 읽기 |
| `scripts/` | 평가 실행, DB 적재, 단일 질문 실행 |
| `reports/` | 평가 결과 원본(JSON)과 수동 검토 기록 |
| `data/raw/policies/` | 합성 정책 문서 8개 |
| `data/raw/policy_formats/` | 같은 정책을 PDF·DOCX·XLSX·PPTX로 바꾼 파일 |
| `data/raw/structured/` | 합성 주문 10건·상품 10건 |
| `data/eval/gold_dataset.jsonl` | 평가셋 40문항 |

## 한계

- 오타가 있는 취소 질문(`eval_0033`)은 하이브리드 검색에서도 취소 정책을 상위 5개 안에 찾지 못합니다.
- 인용 ID가 실제 근거에 있는지는 확인하지만, 답변 문장이 근거에서 논리적으로 따라오는지까지 자동으로 보장하지는 않습니다. 실제로 교환 재고 조건, 개별 쿠폰 조건의 우선순위를 빠뜨린 답변이 3건 있었습니다.
- 로컬 `gemma4:12b`의 정책 답변은 질문당 20초대가 걸려 실제 상담 보조로 쓰기에는 느립니다.
- 수동 평가는 한 사람이 했습니다.
- 문서 형식 비교는 직접 만든 깔끔한 문서로 했습니다. 스캔 PDF(OCR)나 표가 섞인 문서는 아직 다루지 않습니다.
- 인증, 실제 결제·환불 연동, 클라우드 배포는 범위 밖입니다.
