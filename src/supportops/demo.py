"""공개 데모는 합성 예시로 미리 실행한 라우터와 정책 답변만 사용한다."""

import json
from contextlib import contextmanager
from pathlib import Path
from threading import BoundedSemaphore

from fastapi import HTTPException
from sqlalchemy import text
from sqlalchemy.orm import Session

from supportops.agent import ToolRequest
from supportops.conditions import AddedCondition
from supportops.rag import Citation, RagAnswer

# 분·일 단위 고정 구간을 한 행에서 갱신한다. 질문과 IP는 저장하지 않는다.
CREATE_COUNTER = """
CREATE TABLE IF NOT EXISTS support_demo_usage (
    id integer PRIMARY KEY CHECK (id = 1),
    minute timestamptz NOT NULL, day date NOT NULL,
    minute_count integer NOT NULL, day_count integer NOT NULL
)
"""
RESERVE = text("""
INSERT INTO support_demo_usage AS u VALUES
    (1, date_trunc('minute', now()), (now() AT TIME ZONE 'Asia/Seoul')::date, 1, 1)
ON CONFLICT (id) DO UPDATE SET
    minute = excluded.minute, day = excluded.day,
    minute_count = CASE WHEN u.minute = excluded.minute THEN u.minute_count + 1 ELSE 1 END,
    day_count = CASE WHEN u.day = excluded.day THEN u.day_count + 1 ELSE 1 END
WHERE u.minute <= excluded.minute AND u.day <= excluded.day
  AND (u.minute <> excluded.minute OR u.minute_count < 30)
  AND (u.day <> excluded.day OR u.day_count < 300)
RETURNING id
""")


class Demo:
    def __init__(self):
        self.examples = json.loads(Path(__file__).with_name("examples.json").read_text(encoding="utf-8"))
        self.slots = BoundedSemaphore(2)

    @contextmanager
    def admit(self, question: str, session: Session):
        if question not in self.examples:
            raise HTTPException(422, "공개 데모에서는 아래 예시 문장만 사용할 수 있습니다.")
        if not self.slots.acquire(blocking=False):
            raise HTTPException(429, "다른 문의를 처리 중입니다. 잠시 후 다시 시도해 주세요.")
        try:
            with session.begin():
                session.execute(text("SET LOCAL statement_timeout = '3s'"))
                if session.scalar(RESERVE) is None:
                    raise HTTPException(429, "데모 이용 한도에 도달했습니다. 분당 30건, 하루 300건까지 가능합니다.")
            session.execute(text("SET LOCAL statement_timeout = '3s'"))
            yield
        finally:
            self.slots.release()

    def choose(self, question: str) -> ToolRequest:
        return ToolRequest(**self.examples[question])

    def answer(self, question: str) -> RagAnswer:
        row = self.examples[question]
        return RagAnswer(
            row["answer"], row["abstained"], tuple(Citation(**c) for c in row["citations"]),
            row["reason"], tuple(AddedCondition(**c) for c in row["added_conditions"]),
        )
