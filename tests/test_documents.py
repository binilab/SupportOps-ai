"""PDF·DOCX·XLSX·PPTX 정책 문서 읽기 테스트.

data/raw/policy_formats/의 파일은 data/raw/policies/의 Markdown을 그대로 옮긴 것이라,
다시 읽었을 때 Markdown과 같은 청크가 나와야 한다.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from supportops.documents import (
    fixed_size_chunks,
    join_wrapped,
    load_policy_file,
    load_policy_folder,
    read_pdf,
)
from supportops.lexical import chunk_policy_documents, load_policy_chunks

ROOT = Path(__file__).resolve().parents[1]
POLICY_DIR = ROOT / "data" / "raw" / "policies"
FORMAT_DIR = ROOT / "data" / "raw" / "policy_formats"
HEADER_FOOTER_RE = re.compile(r"내부용|교육 자료|\b\d+\s*/\s*\d+\b")


def plain(text: str) -> str:
    lines = [line.removeprefix("- ") for line in text.splitlines()]
    return " ".join(" ".join(lines).replace("**", "").replace("`", "").split())


def load_format(fmt: str):
    paths = sorted((FORMAT_DIR / fmt).glob(f"*.{fmt}"))
    assert len(paths) == 8
    return chunk_policy_documents([load_policy_file(path, ROOT) for path in paths])


@pytest.fixture(scope="module")
def markdown_chunks():
    return load_policy_chunks(POLICY_DIR, ROOT)


@pytest.mark.parametrize("fmt", ["docx", "xlsx", "pptx"])
def test_office_files_give_same_sections_as_markdown(fmt, markdown_chunks):
    parsed = load_format(fmt)
    assert [(c.chunk_id, c.heading, plain(c.text)) for c in parsed] == [
        (c.chunk_id, c.heading, plain(c.text)) for c in markdown_chunks
    ]


def test_pdf_sections_match_markdown_except_spacing(markdown_chunks):
    # PDF는 줄바꿈 자리의 띄어쓰기를 완벽히 되살리지 못해서 띄어쓰기만 빼고 비교한다.
    parsed = load_format("pdf")
    assert [(c.chunk_id, c.heading) for c in parsed] == [(c.chunk_id, c.heading) for c in markdown_chunks]
    for got, expected in zip(parsed, markdown_chunks, strict=True):
        assert "".join(plain(got.text).split()) == "".join(plain(expected.text).split()), got.chunk_id


@pytest.mark.parametrize("fmt", ["pdf", "pptx"])
def test_header_and_footer_are_not_in_chunks(fmt):
    for chunk in load_format(fmt):
        assert not HEADER_FOOTER_RE.search(chunk.text), chunk.chunk_id


def test_plain_extraction_keeps_slide_footers():
    # 비교용 단순 추출은 꼬리말을 그대로 가져온다. 평가에서 이 차이를 보려고 일부러 남겨 둔 방식이다.
    chunks = fixed_size_chunks(FORMAT_DIR / "pptx" / "refund_policy.pptx", ROOT, size=200)
    assert chunks[0].policy_id == "policy_refund_v1"
    assert any("교육 자료" in chunk.text for chunk in chunks)


def test_pdf_code_font_stays_in_sentence_order():
    # 코드 글꼴(`PAID`)이 다른 줄로 잡혀서 문장 뒤로 밀리던 문제
    policy = read_pdf(FORMAT_DIR / "pdf" / "cancellation_policy.pdf")
    first = policy.sections[0].blocks[0][1]
    assert first.startswith("주문 상태가 PAID 또는 PREPARING이면")


@pytest.mark.parametrize(
    ("left", "right", "mode", "expected"),
    [
        ("후 처리", "한다.", "smart", "후 처리한다."),
        ("별 조건이", "없으면", "smart", "별 조건이 없으면"),
        ("후 처리", "한다.", "space", "후 처리 한다."),
        ("별 조건이", "없으면", "none", "별 조건이없으면"),
        ("SHIPPED", "이상이면", "smart", "SHIPPED 이상이면"),
    ],
)
def test_join_wrapped(left, right, mode, expected):
    assert join_wrapped(left, right, mode) == expected


def test_folder_with_same_policy_twice_is_rejected(tmp_path):
    for name in ("a.md", "b.md"):
        (tmp_path / name).write_text((POLICY_DIR / "shipping_policy.md").read_text(encoding="utf-8"), encoding="utf-8")
    with pytest.raises(ValueError, match="같은 정책 ID"):
        load_policy_folder(tmp_path, tmp_path)


def test_unsupported_file_is_rejected(tmp_path):
    path = tmp_path / "policy.hwp"
    path.write_bytes(b"")
    with pytest.raises(ValueError, match="지원하지 않는"):
        load_policy_file(path, tmp_path)
