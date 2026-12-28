"""문서 형식(PDF·DOCX·XLSX·PPTX)과 읽는 방법에 따라 검색 결과가 달라지는지 잰다.

비교하는 읽기 방법
- 구조 복원: documents.py가 제목·소제목·목록을 되살려 Markdown과 같은 섹션 청크로 만든다.
- 단순 추출: 글자만 뽑아서 200자씩 자른다. (PDF는 pypdf, 나머지는 각 라이브러리의 기본 텍스트)

재는 것 (원본 Markdown 결과와 비교)
1. 섹션 일치: Markdown 청크 35개 중 소제목과 본문이 그대로 같은 청크가 몇 개인지
2. 머리말·꼬리말이 섞인 청크 수: "내부용", "교육 자료", "1 / 2" 같은 문구가 들어간 청크
3. 단어 보존율: 원문 본문의 단어(토큰) 중 읽어 온 본문에도 남은 비율
4. BM25 정책 검색 Recall@1/3/5, MRR (평가셋 37문항, 기존 방식과 같음)
5. 1위 근거 보존: Markdown에서 1위로 나온 섹션 본문이 이 방식의 1위 청크 안에 통째로 들어 있는 질문 수.
   (띄어쓰기는 무시하고 비교한다.) 정책 ID만 맞으면 Recall은 같게 나오지만, LLM에 실제로 넘어가는
   근거 글은 잘리거나 다른 섹션과 섞일 수 있어서 따로 쟀다.
6. (PDF만) 줄바꿈을 이은 곳 중 원문 띄어쓰기와 맞게 이은 수. 이어 붙이는 규칙 3가지를 비교한다.

실행: python3 scripts/evaluate_formats.py > reports/format_parsing_bm25.json
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from supportops.documents import (  # noqa: E402
    fixed_size_chunks,
    load_policy_file,
    read_pdf,
)
from supportops.lexical import (  # noqa: E402
    BM25PolicyIndex,
    chunk_policy_documents,
    load_policy_chunks,
    tokenize,
)
from supportops.retrieval_eval import evaluate  # noqa: E402

GOLD_PATH = ROOT / "data" / "eval" / "gold_dataset.jsonl"
POLICY_DIR = ROOT / "data" / "raw" / "policies"
FORMAT_DIR = ROOT / "data" / "raw" / "policy_formats"
FORMATS = ("pdf", "docx", "xlsx", "pptx")
NOISE_RE = re.compile(r"내부용|교육 자료|\b\d+\s*/\s*\d+\b")


def plain(text: str) -> str:
    """비교할 때는 목록 기호, 굵게·코드 표시, 줄바꿈 차이를 무시한다."""
    lines = [line.removeprefix("- ") for line in text.splitlines()]
    return " ".join(" ".join(lines).replace("**", "").replace("`", "").split())


def word_recall(reference: list[str], parsed: list[str]) -> float:
    """원문 토큰이 읽어 온 글에 몇 개나 그대로 있는지 (같은 단어가 여러 번 나오면 횟수까지 센다)."""
    ref, got = Counter(reference), Counter(parsed)
    return sum(min(count, got[token]) for token, count in ref.items()) / sum(ref.values())


def top1_texts(index: BM25PolicyIndex, rows: list[dict]) -> dict[str, str]:
    """질문별 1위 청크 본문(띄어쓰기 제거). 검색 결과는 정책마다 대표 청크 하나라서 1위 청크 ID로 본문을 찾는다."""
    by_id = {chunk.chunk_id: chunk for chunk in index.chunks}
    result = {}
    for row in rows:
        hits = index.search(row["question"], 1)
        result[row["id"]] = "".join(plain(by_id[hits[0].chunk_id].text).split()) if hits else ""
    return result


def score(chunks, reference_chunks, rows, reference_top1) -> dict:
    index = BM25PolicyIndex(chunks)
    metrics = evaluate(rows, index)
    reference_set = {(c.heading, plain(c.text)) for c in reference_chunks}
    parsed_set = {(c.heading, plain(c.text)) for c in chunks}
    top1 = top1_texts(index, [row for row in rows if row["expected_policy_ids"]])
    return {
        "chunk_count": len(chunks),
        "section_match": len(reference_set & parsed_set),
        "section_total": len(reference_set),
        "chunks_with_header_footer": sum(1 for c in chunks if NOISE_RE.search(c.text)),
        "word_recall": round(
            word_recall(
                tokenize(" ".join(plain(c.text) for c in reference_chunks)),
                tokenize(" ".join(plain(c.text) for c in chunks)),
            ),
            4,
        ),
        "recall_at_1": round(metrics["recall_at_1"], 4),
        "recall_at_3": round(metrics["recall_at_3"], 4),
        "recall_at_5": round(metrics["recall_at_5"], 4),
        "mrr": round(metrics["mrr"], 4),
        # Markdown에서도 검색 결과가 없는 문항은 비교할 근거가 없으므로 뺀다. 빈 글은 어떤 글에나 들어 있어 늘 보존으로 세게 된다.
        "top1_evidence_kept": sum(1 for qid, text in top1.items() if reference_top1[qid] and reference_top1[qid] in text),
        "top1_evidence_total": sum(1 for text in reference_top1.values() if text),
        "failures_at_5": [f["id"] for f in metrics["failures_at_5"]],
    }


def pdf_wrap_check(reference_by_stem: dict[str, str]) -> dict:
    """PDF 줄바꿈을 이은 곳이 원문 띄어쓰기와 맞는지 규칙별로 센다."""
    result = {}
    for mode in ("space", "none", "smart"):
        total = correct = 0
        mistakes = []
        for path in sorted((FORMAT_DIR / "pdf").glob("*.pdf")):
            wraps: list = []
            read_pdf(path, join_mode=mode, wraps=wraps)
            source = reference_by_stem[path.stem]
            for left, right, gap in wraps:
                total += 1
                joined = " ".join(f"{left}{gap}{right}".replace("`", "").split())
                if joined in source:
                    correct += 1
                else:
                    mistakes.append(f"{path.stem}: {left}|{right} → {joined}")
        result[mode] = {"wraps": total, "correct": correct, "mistakes": mistakes}
    return result


def main() -> int:
    rows = [json.loads(line) for line in GOLD_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    eligible = [row for row in rows if row["expected_policy_ids"]]
    reference_chunks = load_policy_chunks(POLICY_DIR, ROOT)
    reference_top1 = top1_texts(BM25PolicyIndex(reference_chunks), eligible)

    results = {"markdown": score(reference_chunks, reference_chunks, rows, reference_top1)}
    for fmt in FORMATS:
        paths = sorted((FORMAT_DIR / fmt).glob(f"*.{fmt}"))
        structured = chunk_policy_documents([load_policy_file(p, ROOT) for p in paths])
        naive = [chunk for p in paths for chunk in fixed_size_chunks(p, ROOT, size=200)]
        results[f"{fmt}_structured"] = score(structured, reference_chunks, rows, reference_top1)
        results[f"{fmt}_plain_200"] = score(naive, reference_chunks, rows, reference_top1)

    reference_by_stem = {
        p.stem: plain(p.read_text(encoding="utf-8")) for p in sorted(POLICY_DIR.glob("*.md"))
    }
    format_digest = hashlib.sha256()
    for path in sorted(FORMAT_DIR.rglob("*")):
        if path.is_file():
            format_digest.update(path.relative_to(FORMAT_DIR).as_posix().encode("utf-8") + b"\0" + path.read_bytes())
    output = {
        "evaluated_questions": len(eligible),
        "results": results,
        "pdf_line_joins": pdf_wrap_check(reference_by_stem),
        "gold_sha256": hashlib.sha256(GOLD_PATH.read_bytes()).hexdigest(),
        "format_files_sha256": format_digest.hexdigest(),
        "python_version": sys.version.split()[0],
        "libraries": {
            name: importlib.metadata.version(name)
            for name in ("pdfplumber", "pypdf", "python-docx", "openpyxl", "python-pptx", "rank-bm25")
        },
    }
    print(json.dumps(output, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
