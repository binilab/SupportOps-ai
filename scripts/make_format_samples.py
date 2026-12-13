"""정책 Markdown 8개를 PDF·DOCX·XLSX·PPTX로 바꿔 data/raw/policy_formats/에 저장한다.

실제 회사 문서는 Markdown보다 PDF나 워드, 엑셀, 발표 자료로 오는 경우가 많다.
원본을 알고 있는 문서를 다른 형식으로 바꿔 두면, 다시 읽었을 때 무엇이 깨졌는지 글자 단위로 비교할 수 있다.

- PDF: 사내 문서처럼 머리말(문서명)과 꼬리말(쪽 번호)을 넣는다. Chrome으로 인쇄한다.
- DOCX: 제목/소제목 스타일과 글머리 기호 목록을 쓰고, 머리말에 문서명을 넣는다.
- XLSX: 정책 하나를 시트 하나에 `구분 | 내용` 표로 적는다. 구분 칸은 섹션 첫 줄에만 적는다.
- PPTX: 섹션 하나를 슬라이드 하나로 만들고, 슬라이드마다 교육 자료 꼬리말과 번호를 넣는다.

실행: python3 scripts/make_format_samples.py   (PDF를 만들려면 google-chrome이 필요)
만든 파일은 저장소에 같이 올려서 테스트와 평가는 Chrome 없이 돌아가게 했다.
"""

from __future__ import annotations

import datetime as dt
import html
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from docx import Document
from docx.shared import Pt
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font
from pptx import Presentation
from pptx.util import Inches
from pptx.util import Pt as PptPt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from supportops.documents import parse_policy_markdown  # noqa: E402

POLICY_DIR = ROOT / "data" / "raw" / "policies"
OUT_DIR = ROOT / "data" / "raw" / "policy_formats"
HEADER_TEXT = "MoaShop 운영 정책 · 내부용"
SLIDE_FOOTER = "MoaShop 상담원 교육 자료"
# 파일 안에 저장되는 작성 시각을 고정해서 다시 만들어도 내용이 같게 한다.
FIXED_TIME = dt.datetime(2026, 12, 14, 9, 0, 0)

PDF_CSS = f"""
@page {{
  size: A4; margin: 22mm 20mm;
  @top-left {{ content: "{HEADER_TEXT}"; font-size: 8pt; color: #666; font-family: "Noto Sans CJK KR"; }}
  @bottom-center {{ content: counter(page) " / " counter(pages); font-size: 8pt; color: #666; font-family: "Noto Sans CJK KR"; }}
}}
body {{ font-family: "Noto Sans CJK KR"; font-size: 10.5pt; line-height: 1.6; }}
h1 {{ font-size: 17pt; margin: 0 0 6px; }}
h2 {{ font-size: 12.5pt; margin: 16px 0 4px; }}
ul {{ margin: 2px 0; }}
p {{ margin: 4px 0; }}
"""


def inline_html(text: str) -> str:
    """Markdown의 **굵게**와 `코드` 표시를 HTML로 바꾼다."""
    out = html.escape(text)
    parts = out.split("**")
    out = "".join(f"<b>{part}</b>" if i % 2 else part for i, part in enumerate(parts))
    parts = out.split("`")
    return "".join(f"<code>{part}</code>" if i % 2 else part for i, part in enumerate(parts))


def plain(text: str) -> str:
    """서식 기호를 뺀 글자만 남긴다. 워드·엑셀·파워포인트에는 이 글자를 넣는다."""
    return text.replace("**", "").replace("`", "")


def make_pdf(policy, out_path: Path) -> None:
    body = [f"<h1>{html.escape(policy.title)}</h1>", f"<p>정책 ID: {policy.policy_id}</p>"]
    for section in policy.sections:
        body.append(f"<h2>{html.escape(section.heading)}</h2>")
        in_list = False
        for kind, text in section.blocks:
            if kind == "bullet" and not in_list:
                body.append("<ul>")
                in_list = True
            if kind != "bullet" and in_list:
                body.append("</ul>")
                in_list = False
            tag = "li" if kind == "bullet" else "p"
            body.append(f"<{tag}>{inline_html(text)}</{tag}>")
        if in_list:
            body.append("</ul>")
    page = f'<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8"><style>{PDF_CSS}</style></head><body>{"".join(body)}</body></html>'
    with tempfile.TemporaryDirectory() as tmp:
        html_path = Path(tmp) / "policy.html"
        html_path.write_text(page, encoding="utf-8")
        subprocess.run(
            ["google-chrome", "--headless=new", "--no-sandbox", "--disable-gpu", "--no-pdf-header-footer",
             f"--print-to-pdf={out_path}", html_path.as_uri()],
            check=True, capture_output=True, timeout=120,
        )


def make_docx(policy, out_path: Path) -> None:
    doc = Document()
    doc.styles["Normal"].font.size = Pt(10.5)
    doc.sections[0].header.paragraphs[0].text = HEADER_TEXT
    doc.add_heading(policy.title, level=1)
    doc.add_paragraph(f"정책 ID: {policy.policy_id}")
    for section in policy.sections:
        doc.add_heading(section.heading, level=2)
        for kind, text in section.blocks:
            doc.add_paragraph(plain(text), style="List Bullet" if kind == "bullet" else None)
    doc.core_properties.created = FIXED_TIME
    doc.core_properties.modified = FIXED_TIME
    doc.save(out_path)


def make_xlsx(policy, out_path: Path) -> None:
    wb = Workbook()
    ws = wb.active
    ws.title = "정책"
    ws.append([policy.title])
    ws["A1"].font = Font(bold=True, size=14)
    ws.append(["정책 ID", policy.policy_id])
    ws.append([])
    ws.append(["구분", "내용"])
    for cell in ws[4]:
        cell.font = Font(bold=True)
    for section in policy.sections:
        for index, (_, text) in enumerate(section.blocks):
            # 실제 엑셀 문서처럼 구분 칸은 섹션 첫 줄에만 적고 아래는 비워 둔다.
            ws.append([section.heading if index == 0 else None, plain(text)])
    ws.column_dimensions["A"].width = 22
    ws.column_dimensions["B"].width = 90
    for row in ws.iter_rows(min_row=5):
        row[1].alignment = Alignment(wrap_text=True, vertical="top")
    wb.properties.created = FIXED_TIME
    wb.properties.modified = FIXED_TIME
    wb.save(out_path)


def add_footer(slide, number: int) -> None:
    """슬라이드 아래에 교육 자료 이름과 번호를 글상자로 넣는다."""
    footer = slide.shapes.add_textbox(Inches(0.5), Inches(7.0), Inches(6), Inches(0.4))
    footer.text_frame.text = SLIDE_FOOTER
    footer.text_frame.paragraphs[0].runs[0].font.size = PptPt(10)
    page = slide.shapes.add_textbox(Inches(12.2), Inches(7.0), Inches(0.8), Inches(0.4))
    page.text_frame.text = str(number)
    page.text_frame.paragraphs[0].runs[0].font.size = PptPt(10)


def make_pptx(policy, out_path: Path) -> None:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    cover = prs.slides.add_slide(prs.slide_layouts[0])
    cover.shapes.title.text = policy.title
    cover.placeholders[1].text = f"정책 ID: {policy.policy_id}"
    add_footer(cover, 1)
    for number, section in enumerate(policy.sections, start=2):
        slide = prs.slides.add_slide(prs.slide_layouts[1])
        slide.shapes.title.text = section.heading
        body = slide.placeholders[1].text_frame
        for index, (_, text) in enumerate(section.blocks):
            paragraph = body.paragraphs[0] if index == 0 else body.add_paragraph()
            paragraph.text = plain(text)
        add_footer(slide, number)
    prs.core_properties.created = FIXED_TIME
    prs.core_properties.modified = FIXED_TIME
    prs.save(out_path)


def main() -> int:
    makers = {"pdf": make_pdf, "docx": make_docx, "xlsx": make_xlsx, "pptx": make_pptx}
    if shutil.which("google-chrome") is None:
        print("google-chrome이 없어 PDF는 건너뜁니다.", file=sys.stderr)
        makers.pop("pdf")
    for path in sorted(POLICY_DIR.glob("*.md")):
        policy = parse_policy_markdown(path.read_text(encoding="utf-8"))
        for ext, maker in makers.items():
            folder = OUT_DIR / ext
            folder.mkdir(parents=True, exist_ok=True)
            maker(policy, folder / f"{path.stem}.{ext}")
        print("만듦:", path.stem)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
