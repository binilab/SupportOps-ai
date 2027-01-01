"""PDF·DOCX·XLSX·PPTX 정책 문서를 읽어서 Markdown 정책 문서와 같은 모양으로 바꾼다.

검색과 인용은 `# 제목`, `정책 ID:` 줄, `## 소제목` 구조를 전제로 한다(lexical.py).
그래서 형식마다 제목·소제목·목록을 다시 찾아서 이 구조로 맞춰 주는 게 이 모듈의 일이다.

비교용으로 "글자만 뽑아서 일정 길이로 자르는" 단순한 방법도 같이 넣어 뒀다.
(scripts/evaluate_formats.py에서 두 방법을 같은 평가셋으로 비교한다.)
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from supportops.lexical import PolicyChunk, PolicyDocument

SUPPORTED_SUFFIXES = (".md", ".pdf", ".docx", ".xlsx", ".pptx")
POLICY_ID_LINE_RE = re.compile(r"정책\s*ID\s*[:：]?\s*`?([A-Za-z0-9_]+)`?")
HANGUL_RE = re.compile(r"[가-힣]")

# PDF 줄바꿈을 이을 때 쓰는 규칙. 앞줄이 이 글자로 끝나면 단어가 끝났다고 보고 띄어 쓴다.
# 조사·어미로 자주 끝나는 글자를 모은 것이라 완벽하지 않다. (평가 스크립트에서 맞은 비율을 따로 잰다)
WORD_END_SYLLABLES = set("은는이가을를에의와과도만로서고며면다요게지나까께랑야든던된될할인일함음임후")


@dataclass
class ParsedSection:
    heading: str
    # ("bullet" 또는 "text", 내용) 목록
    blocks: list[tuple[str, str]] = field(default_factory=list)


@dataclass
class ParsedPolicy:
    title: str
    policy_id: str
    sections: list[ParsedSection]


# ---------------------------------------------------------------------------
# Markdown <-> ParsedPolicy


def parse_policy_markdown(text: str) -> ParsedPolicy:
    """정책 Markdown을 제목, 정책 ID, 섹션(소제목 + 목록/문단)으로 나눈다."""
    lines = text.splitlines()
    if not lines or not lines[0].startswith("# "):
        raise ValueError("정책 문서 첫 줄에 '# 제목'이 없습니다")
    title = lines[0][2:].strip()
    policy_id = ""
    sections: list[ParsedSection] = []
    for line in lines[1:]:
        stripped = line.strip()
        if not stripped:
            continue
        match = POLICY_ID_LINE_RE.match(stripped)
        if match and not policy_id:
            policy_id = match.group(1)
        elif stripped.startswith("## "):
            sections.append(ParsedSection(stripped[3:].strip()))
        elif sections:
            if stripped.startswith("- "):
                sections[-1].blocks.append(("bullet", stripped[2:].strip()))
            else:
                sections[-1].blocks.append(("text", stripped))
    if not policy_id:
        raise ValueError(f"정책 ID를 찾지 못했습니다: {title}")
    return ParsedPolicy(title, policy_id, sections)


def policy_to_markdown(policy: ParsedPolicy) -> str:
    """lexical.chunk_policy_documents가 읽을 수 있는 Markdown으로 다시 적는다."""
    lines = [f"# {policy.title}", "", f"정책 ID: `{policy.policy_id}`", ""]
    for section in policy.sections:
        lines.append(f"## {section.heading}")
        for kind, text in section.blocks:
            lines.append(f"- {text}" if kind == "bullet" else text)
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


# ---------------------------------------------------------------------------
# 형식별 구조 복원


def read_docx(path: Path) -> ParsedPolicy:
    """워드 문서: 스타일 이름(Heading 1/2, List Bullet)으로 구조를 찾는다. 머리말은 읽지 않는다."""
    from docx import Document

    doc = Document(str(path))
    title, policy_id = "", ""
    sections: list[ParsedSection] = []
    for paragraph in doc.paragraphs:
        text = paragraph.text.strip()
        if not text:
            continue
        style = paragraph.style.name if paragraph.style is not None else ""
        match = POLICY_ID_LINE_RE.match(text)
        if style in ("Heading 1", "Title") and not title:
            title = text
        elif match and not policy_id:
            policy_id = match.group(1)
        elif style.startswith("Heading"):
            sections.append(ParsedSection(text))
        elif sections:
            sections[-1].blocks.append(("bullet" if "List" in style else "text", text))
    return _checked(ParsedPolicy(title, policy_id, sections), path)


def read_xlsx(path: Path) -> ParsedPolicy:
    """엑셀: 첫 칸이 제목, `정책 ID` 행, `구분 | 내용` 표. 비어 있는 구분 칸은 위 칸 값을 이어 쓴다."""
    from openpyxl import load_workbook

    wb = load_workbook(path, read_only=True, data_only=True)
    try:
        sheet = wb.worksheets[0]
        title, policy_id = "", ""
        sections: list[ParsedSection] = []
        in_table = False
        for row in sheet.iter_rows(values_only=True):
            cells = ["" if value is None else str(value).strip() for value in row]
            if not any(cells):
                continue
            first, second = cells[0], cells[1] if len(cells) > 1 else ""
            if not title:
                title = first
            elif first.replace(" ", "") == "정책ID":
                policy_id = second
            elif first == "구분" and second == "내용":
                in_table = True
            elif in_table and second:
                if first:
                    sections.append(ParsedSection(first))
                if sections:
                    sections[-1].blocks.append(("bullet", second))
    finally:
        wb.close()
    return _checked(ParsedPolicy(title, policy_id, sections), path)


def read_pptx(path: Path) -> ParsedPolicy:
    """파워포인트: 첫 슬라이드는 표지, 나머지는 슬라이드 제목이 소제목.

    꼬리말·번호 같은 글상자는 자리표시자(placeholder)가 아니라서 본문으로 읽지 않는다.
    """
    from pptx import Presentation

    prs = Presentation(str(path))
    title, policy_id = "", ""
    sections: list[ParsedSection] = []
    for number, slide in enumerate(prs.slides):
        slide_title = slide.shapes.title.text_frame.text.strip() if slide.shapes.title is not None else ""
        body_lines: list[str] = []
        for shape in slide.placeholders:
            if shape == slide.shapes.title or not shape.has_text_frame:
                continue
            body_lines += [p.text.strip() for p in shape.text_frame.paragraphs if p.text.strip()]
        if number == 0:
            title = slide_title
            for line in body_lines:
                match = POLICY_ID_LINE_RE.match(line)
                if match:
                    policy_id = match.group(1)
            continue
        section = ParsedSection(slide_title)
        section.blocks = [("bullet", line) for line in body_lines]
        sections.append(section)
    return _checked(ParsedPolicy(title, policy_id, sections), path)


@dataclass
class _PdfLine:
    page: int
    text: str
    size: float
    x0: float
    top: float
    bottom: float
    page_height: float
    bullet: bool = False


def _pdf_lines(path: Path) -> list[_PdfLine]:
    """PDF 글자를 줄 단위로 모은다. 글머리 기호(작은 동그라미)는 글자가 아니라 도형이라 따로 찾는다."""
    import pdfplumber

    lines: list[_PdfLine] = []
    with pdfplumber.open(str(path)) as pdf:
        for page_no, page in enumerate(pdf.pages):
            # 처음에는 글자의 top 값을 반올림해서 줄을 나눴는데, `PAID` 같은 코드 글꼴은 top이 1pt쯤 달라서
            # 따로 한 줄로 잡히고 문장 순서가 뒤섞였다. 그래서 글자의 세로 중심이 이미 만든 줄 높이 안에 들어오면
            # 같은 줄로 묶는다.
            rows: list[list[dict]] = []
            for char in sorted(page.chars, key=lambda c: (c["top"], c["x0"])):
                middle = (char["top"] + char["bottom"]) / 2
                for row in rows:
                    if row[0]["top"] - 1 <= middle <= row[0]["bottom"] + 1:
                        row.append(char)
                        break
                else:
                    rows.append([char])
            dots = [c for c in page.curves if (c["x1"] - c["x0"]) < 6 and (c["bottom"] - c["top"]) < 6]
            for chars in sorted(rows, key=lambda r: r[0]["top"]):
                chars.sort(key=lambda c: c["x0"])
                visible = [c for c in chars if c["text"].strip()]
                if not visible:
                    continue
                line = _PdfLine(
                    page=page_no,
                    text="".join(c["text"] for c in chars).strip(),
                    size=max(c["size"] for c in visible),
                    x0=visible[0]["x0"],
                    top=min(c["top"] for c in visible),
                    bottom=max(c["bottom"] for c in visible),
                    page_height=float(page.height),
                )
                line.bullet = any(
                    d["x1"] < line.x0 and line.top <= (d["top"] + d["bottom"]) / 2 <= line.bottom for d in dots
                )
                lines.append(line)
    return lines


def join_wrapped(left: str, right: str, mode: str = "smart") -> str:
    """PDF에서 다음 줄로 넘어간 부분을 다시 잇는다.

    PDF에는 줄이 바뀐 곳에 띄어쓰기가 있었는지가 남지 않는다. 한국어는 단어 중간에서도 줄이 바뀌어서
    - "space": 항상 띄우면 `처리 / 하지` 같은 단어가 둘로 갈라지고
    - "none": 항상 붙이면 `따라 / 제작된`이 `따라제작된`으로 붙는다.
    - "smart": 한글끼리 이어질 때 앞 글자가 조사·어미로 자주 쓰이는 글자면 띄우고, 아니면 붙인다.
      영어·숫자 뒤에서 줄이 바뀐 건 단어 중간일 일이 거의 없어서 띄운다.
    """
    if mode == "space":
        return f"{left} {right}"
    if mode == "none":
        return left + right
    last, first = left[-1:], right[:1]
    if HANGUL_RE.match(last) and HANGUL_RE.match(first):
        return f"{left} {right}" if last in WORD_END_SYLLABLES else left + right
    return f"{left} {right}"


def read_pdf(path: Path, join_mode: str = "smart", wraps: list | None = None) -> ParsedPolicy:
    """PDF: 글자 크기로 제목·소제목을 찾고, 여백에 있는 작은 글씨(머리말·쪽 번호)는 뺀다.

    wraps에 리스트를 넘기면 줄바꿈을 이은 곳을 (앞줄 끝 5글자, 다음 줄 앞 5글자, 넣은 공백)으로 남긴다. 평가용.
    """
    lines = _pdf_lines(path)
    if not lines:
        raise ValueError(f"PDF에서 글자를 찾지 못했습니다: {path}")
    body_size = Counter(round(line.size, 1) for line in lines).most_common(1)[0][0]

    def is_margin_note(line: _PdfLine) -> bool:
        in_margin = line.top < line.page_height * 0.1 or line.bottom > line.page_height * 0.9
        return in_margin and line.size < body_size - 0.5

    content = [line for line in lines if not is_margin_note(line)]
    title_size = max(line.size for line in content)
    title, policy_id = "", ""
    sections: list[ParsedSection] = []
    previous: _PdfLine | None = None
    for line in content:
        match = POLICY_ID_LINE_RE.match(line.text)
        if not title and line.size == title_size:
            title = line.text
        elif match and not policy_id:
            policy_id = match.group(1)
        elif line.size > body_size * 1.1:
            if previous is not None and previous.size == line.size and sections and not sections[-1].blocks:
                sections[-1].heading += " " + line.text  # 소제목이 두 줄로 넘어간 경우
            else:
                sections.append(ParsedSection(line.text))
        elif sections:
            blocks = sections[-1].blocks
            pitch = line.size * 1.75  # 같은 문단 안의 줄 간격보다 조금 넉넉하게
            continues = (
                previous is not None
                and blocks
                and not line.bullet
                and previous.page == line.page
                and line.top - previous.top <= pitch
                and abs(line.x0 - previous.x0) < 2
                and previous.size <= body_size * 1.1
            )
            if continues:
                kind, text = blocks[-1]
                joined = join_wrapped(text, line.text, join_mode)
                if wraps is not None:
                    gap = " " if joined == f"{text} {line.text}" else ""
                    wraps.append((previous.text[-5:], line.text[:5], gap))
                blocks[-1] = (kind, joined)
            else:
                blocks.append(("bullet" if line.bullet else "text", line.text))
        previous = line
    return _checked(ParsedPolicy(title, policy_id, sections), path)


def _checked(policy: ParsedPolicy, path: Path) -> ParsedPolicy:
    if not policy.title or not policy.policy_id or not policy.sections:
        raise ValueError(f"제목·정책 ID·섹션 중 찾지 못한 것이 있습니다: {path}")
    return policy


READERS = {".pdf": read_pdf, ".docx": read_docx, ".xlsx": read_xlsx, ".pptx": read_pptx}


def load_policy_file(path: Path, root: Path) -> PolicyDocument:
    """파일 하나를 PolicyDocument로 읽는다. Markdown은 그대로, 나머지는 구조를 복원해서 Markdown으로 바꾼다."""
    suffix = path.suffix.lower()
    if suffix == ".md":
        parsed = parse_policy_markdown(path.read_text(encoding="utf-8"))
    elif suffix in READERS:
        parsed = READERS[suffix](path)
    else:
        raise ValueError(f"지원하지 않는 형식입니다: {path.name}")
    return PolicyDocument(
        policy_id=parsed.policy_id,
        source_path=path.relative_to(root).as_posix(),
        title=parsed.title,
        text=policy_to_markdown(parsed),
    )


def load_policy_folder(folder: Path, root: Path) -> list[PolicyDocument]:
    """폴더 안의 지원 형식 파일을 모두 읽는다. 같은 정책 ID가 두 번 나오면 오류를 낸다."""
    documents = [load_policy_file(p, root) for p in sorted(folder.iterdir()) if p.suffix.lower() in SUPPORTED_SUFFIXES]
    seen = Counter(document.policy_id for document in documents)
    duplicated = [policy_id for policy_id, count in seen.items() if count > 1]
    if duplicated:
        raise ValueError(f"같은 정책 ID가 여러 파일에 있습니다: {duplicated}")
    if not documents:
        raise ValueError(f"읽을 수 있는 정책 문서가 없습니다: {folder}")
    return documents


# ---------------------------------------------------------------------------
# 비교용: 글자만 뽑아서 고정 길이로 자르기


def extract_plain_text(path: Path) -> str:
    """구조를 신경 쓰지 않고 글자만 뽑는다. 라이브러리 예제에 흔히 나오는 방식 그대로다."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        from pypdf import PdfReader

        return "\n".join(page.extract_text() or "" for page in PdfReader(str(path)).pages)
    if suffix == ".docx":
        from docx import Document

        return "\n".join(p.text for p in Document(str(path)).paragraphs)
    if suffix == ".xlsx":
        from openpyxl import load_workbook

        wb = load_workbook(path, read_only=True, data_only=True)
        try:
            sheet = wb.worksheets[0]
            rows = [" ".join(str(v) for v in row if v is not None) for row in sheet.iter_rows(values_only=True)]
        finally:
            wb.close()
        return "\n".join(rows)
    if suffix == ".pptx":
        from pptx import Presentation

        texts = []
        for slide in Presentation(str(path)).slides:
            texts += [shape.text_frame.text for shape in slide.shapes if shape.has_text_frame]
        return "\n".join(texts)
    if suffix == ".md":
        return path.read_text(encoding="utf-8")
    raise ValueError(f"지원하지 않는 형식입니다: {path.name}")


def fixed_size_chunks(path: Path, root: Path, size: int = 200) -> list[PolicyChunk]:
    """단순 추출한 글자를 size 글자씩 자른다. 제목은 첫 줄, 정책 ID는 본문에서 찾는다."""
    text = extract_plain_text(path)
    match = POLICY_ID_LINE_RE.search(text)
    if match is None:
        raise ValueError(f"정책 ID를 찾지 못했습니다: {path}")
    policy_id = match.group(1)
    title = next((line.strip() for line in text.splitlines() if line.strip()), "")
    flat = " ".join(text.split())
    pieces = [flat[i : i + size] for i in range(0, len(flat), size)]
    source = path.relative_to(root).as_posix()
    return [
        PolicyChunk(f"{policy_id}::{n:02d}", policy_id, source, title, "", piece)
        for n, piece in enumerate(pieces, start=1)
    ]
