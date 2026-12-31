"""상품 문제 표현 규칙을 실제 소비자 상담으로 평가한다.

공정거래위원회가 공공데이터포털에 공개한 파일 두 개를 쓴다. 용량이 커서 저장소에는 넣지 않았다.
- 소비자상담 접수내역(https://www.data.go.kr/data/15098314/fileData.do): 2020년 상담 제목과 상담원이 고른 상담이유
- 위해위험 소비자상담 내역(https://www.data.go.kr/data/15098320/fileData.do): 제품 문제로 상담한 제목과 본문

실행: python3 scripts/evaluate_complaints.py 접수내역.csv 위해위험.csv > reports/complaint_phrases.json
- --reviews: 고객이 직접 쓴 쇼핑몰 후기(https://github.com/bab2min/corpus/tree/master/sentiment)로도 잰다.
- --classifier: 제목으로 학습한 분류기(TF-IDF + 로지스틱 회귀)도 같은 조건에서 잰다.
- --router 200: 제목 200개씩을 주문 질문으로 바꿔 라우터까지 합친 결과도 잰다(Ollama 필요).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from supportops.agent import OllamaOrderRouter, OrderRouter  # noqa: E402
from supportops.eligibility import requires_special_review  # noqa: E402
from supportops.product_problems import (  # noqa: E402
    IGNORED_RE,
    NOT_A_PROBLEM,
    PROBLEM_NOUNS,
    PROBLEM_VERBS,
    mentions_product_problem,
)

# MoaShop처럼 옷과 생활용품을 파는 쇼핑몰의 품목만 쓴다. 식품, 휴대전화, 자동차, 부동산, 서비스는 뺀다.
GOODS = {"12": "주방가전", "13": "주방용품", "14": "가구", "15": "생활가전·가사용품", "17": "의류·신발·가방", "18": "화장품·위생용품"}
PROBLEM_REASONS, WITHDRAWAL_REASON = {"608", "609"}, "606"  # 품질, 안전 / 청약철회
# 표시·광고, 약관, 가격, 이자, 계약불이행(배송 지연 등), 계약해제, 거래관행, 부당행위. 분류기에 문제가 아닌 상담을 더 줄 때 쓴다.
OTHER_REASONS = {"601", "602", "603", "604", "607", "611", "613", "615"}
TEST_ROW_RE = re.compile(r"IN-|OUT-|TEST|^\d{8}")
ONLINE_RE = re.compile(r"인터넷|온라인|쇼핑몰|쿠팡|11번가|지마켓|G마켓|옥션|네이버|스마트스토어|위메프|티몬")
RETURN_RE = re.compile(r"환불|환급|교환|반품")
# 파일에 코드 설명이 없어, 온라인 구매 이야기가 가장 많이 나오는 판매방식코드를 전자상거래로 봤다.
ONLINE_SALE = "24"
# 2017년 매트 유해물질, 2018년 침대 라돈처럼 한 사건에 상담이 몰린 해가 있어 뺀 결과도 함께 잰다.
INCIDENT_RE = re.compile(r"크림하우스|대진|라돈|릴리안|생리대|방사능|유해|발암|검출|리콜|친환경\s?인증")
ORDER_REPORTS = ("order_phrases_after", "order_phrases_second_review", "phase5_agent_after_order_fix")
# 후기 앞부분은 "안 깨지고 잘 왔어요"처럼 잘못 걸리는 말을 찾는 데 썼다. 나머지로만 잰다.
REVIEWS_SEEN = 100_000


@dataclass(frozen=True)
class Title:
    """상담 제목 하나. 상담원이 품질이나 안전으로 분류했으면 problem이 참이다."""

    month: str
    text: str
    problem: bool


def read_rows(path: Path) -> list[dict[str, str]]:
    """CP949 CSV를 읽는다. 본문에 짝이 맞지 않는 따옴표가 있어 줄마다 따로 나눈다."""
    lines = path.read_bytes().decode("cp949").splitlines()
    # 위해위험 파일의 열 이름은 "사건제목(ACCIDENT_TITLE)" 모양이라 괄호를 뗀다.
    names = [re.sub(r"\(.*\)$", "", name) for name in next(csv.reader([lines[0]]))]
    return [dict(zip(names, next(csv.reader([line])), strict=True)) for line in lines[1:] if line]


def read_titles(rows: list[dict[str, str]], reasons: set[str] = PROBLEM_REASONS | {WITHDRAWAL_REASON}) -> list[Title]:
    """정한 상담이유의 제목만 남긴다. 기본은 품질·안전과 청약철회다. 렌털과 시험 입력은 뺀다."""
    titles = []
    for row in rows:
        reason, text = row["상담이유코드"], re.sub(r"\s+", " ", row["사건제목"]).strip()
        if reason not in reasons or row["품목코드"][:2] not in GOODS or "대여" in row["품목명"]:
            continue
        if TEST_ROW_RE.search(text) or len(text) < 4:
            continue
        titles.append(Title(row["접수일자"][:7], text, reason in PROBLEM_REASONS))
    return titles


def read_online_cases(rows: list[dict[str, str]]) -> list[tuple[str, str, str]]:
    """같은 품목을 온라인으로 사고 환불·교환을 물은 상담의 연도, 제목, 본문."""
    cases = []
    for row in rows:
        title, body = row["사건제목"].strip(), row["사건내용"].strip()
        text = f"{title} {body}"
        online = row["판매방식코드"] == ONLINE_SALE or ONLINE_RE.search(text)
        if row["품목코드"][:2] in GOODS and online and RETURN_RE.search(text):
            cases.append((row["접수일자"][:4], title, body))
    return cases


def after(text: str) -> bool:
    """고친 뒤의 규칙. 기존 하자 표현이나 새로 넣은 상품 문제 표현이 있으면 참이다."""
    return requires_special_review(text) or mentions_product_problem(text)


def percent(values: list[bool]) -> float:
    return round(100 * sum(values) / len(values), 1)


def rates(titles: list[Title], predict: Callable[[str], bool]) -> dict[str, float]:
    """found는 문제 상담을 알아챈 비율, false_alarm은 청약철회 상담을 문제로 읽은 비율이다."""
    return {
        "found": percent([predict(item.text) for item in titles if item.problem]),
        "false_alarm": percent([predict(item.text) for item in titles if not item.problem]),
    }


def evaluate_titles(splits: dict[str, list[Title]]) -> dict[str, dict]:
    """나눈 달마다 고치기 전과 뒤의 비율을 잰다."""
    return {
        name: {
            "problem_count": sum(item.problem for item in titles),
            "withdrawal_count": sum(not item.problem for item in titles),
            "before": rates(titles, requires_special_review),
            "after": rates(titles, after),
            "withdrawal_newly_matched": sum(
                not item.problem and after(item.text) and not requires_special_review(item.text) for item in titles
            ),
        }
        for name, titles in splits.items()
    }


def evaluate_cases(cases: list[tuple[str, str, str]]) -> dict[str, dict]:
    """해마다 규칙이 알아챈 비율을 잰다. 모두 제품 문제 상담이라 헛경보는 잴 수 없다."""
    # 2020년 상담은 표현을 고를 때 본 제목과 겹칠 수 있어 따로 묶는다.
    groups = {year: [case for case in cases if case[0] == year] for year in sorted({case[0] for case in cases})}
    groups["2016-2019"] = [case for case in cases if case[0] < "2020"]
    groups["2016-2019_without_incidents"] = [
        case for case in groups["2016-2019"] if not INCIDENT_RE.search(f"{case[1]} {case[2]}")
    ]
    return {
        name: {
            "count": len(group),
            "title_before": percent([requires_special_review(title) for _, title, _ in group]),
            "title_after": percent([after(title) for _, title, _ in group]),
            "body_before": percent([requires_special_review(f"{title} {body}") for _, title, body in group]),
            "body_after": percent([after(f"{title} {body}") for _, title, body in group]),
        }
        for name, group in groups.items()
    }


def count_words(titles: list[Title]) -> list[dict]:
    """기존 규칙이 놓친 제목에서 표현마다 몇 번 나오는지 센다. ratio는 청약철회보다 몇 배 자주 나왔는지다."""
    missed = [(IGNORED_RE.sub("  ", item.text), item.problem) for item in titles if not requires_special_review(item.text)]
    problems = sum(problem for _, problem in missed)
    withdrawals = len(missed) - problems
    counts = []
    for word in PROBLEM_NOUNS + PROBLEM_VERBS:
        pattern = re.compile(f"(?:{word}){NOT_A_PROBLEM}")
        matched = [problem for text, problem in missed if pattern.search(text)]
        found, alarm = sum(matched), len(matched) - sum(matched)
        # 청약철회 제목에 한 번도 없으면 0.5번으로 본다.
        ratio = (found / problems) / (max(alarm, 0.5) / withdrawals)
        counts.append({"word": word, "problem": found, "withdrawal": alarm, "ratio": round(ratio, 1)})
    return counts


def evaluate_classifier(splits: dict[str, list[Title]], others: list[Title], questions: list[str]) -> dict:
    """제목의 글자 1~3개 조각으로 학습한 분류기를 고친 규칙과 같은 헛경보 비율에서 비교한다.

    others는 배송 지연이나 계약 해지처럼 상품 문제가 아닌 다른 상담이다. 비워 두면 청약철회만 문제가 아닌 상담으로 쓴다.
    """
    import numpy as np
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    train, valid = splits["train"] + others, splits["valid"]
    # max_features로 개수를 자르면 빈도가 같은 조각 중 무엇이 뽑힐지 컴퓨터마다 달라서, 나온 횟수로 자른다.
    vectorizer = TfidfVectorizer(sublinear_tf=True, analyzer="char", ngram_range=(1, 3), min_df=50)
    model = LogisticRegression(max_iter=3000, class_weight="balanced", solver="liblinear")
    model.fit(vectorizer.fit_transform([item.text for item in train]), [item.problem for item in train])

    def scores(texts: list[str]) -> np.ndarray:
        return model.decision_function(vectorizer.transform(texts))

    # 기준값은 8월에서만 정한다.
    withdrawals = scores([item.text for item in valid if not item.problem])
    threshold = float(np.quantile(withdrawals, 1 - rates(valid, after)["false_alarm"] / 100))
    result = {"added_titles": len(others)}
    for name in ("valid", "test"):
        found = scores([item.text for item in splits[name] if item.problem]) > threshold
        alarm = scores([item.text for item in splits[name] if not item.problem]) > threshold
        result[name] = {"found": percent(list(found)), "false_alarm": percent(list(alarm))}
    # 이미 있는 주문 질문에 넣었을 때 무엇을 상품 문제로 읽는지 본다.
    plain = [re.sub(r"ORD-\d{4}", "", question, flags=re.IGNORECASE).strip() for question in questions]
    result["order_questions"] = [
        question for question, score in zip(questions, scores(plain), strict=True) if score > threshold
    ]
    return result


def evaluate_reviews(path: Path) -> dict[str, dict]:
    """별점이 낮은 후기와 높은 후기에서 규칙이 걸리는 비율을 잰다. 별점이 높아도 작은 문제를 적은 후기가 있다."""
    lines = path.read_text(encoding="utf-8").splitlines()[REVIEWS_SEEN:]
    result = {}
    for name, stars in (("low_rating", "12"), ("high_rating", "45")):
        texts = [line[2:] for line in lines if line[0] in stars]
        result[name] = {
            "count": len(texts),
            "before": percent([requires_special_review(text) for text in texts]),
            "after": percent([after(text) for text in texts]),
        }
    return result


def evaluate_router(titles: list[Title], count: int, router: OrderRouter) -> dict[str, dict]:
    """제목을 주문 질문으로 바꿔 라우터에 넣고, 규칙만 쓸 때와 라우터까지 합쳤을 때 확인으로 넘기는 비율을 잰다."""
    result = {}
    for name, problem in (("problem", True), ("withdrawal", False)):
        rule_before, rule_after, before, changed, no_tool_call = [], [], [], [], 0
        for item in random.Random(2027).sample([item for item in titles if item.problem == problem], count):
            question = f"ORD-1001 {item.text}. 환불돼요?"
            request = router.choose(question)
            no_tool_call += request is None
            arguments = request.arguments if request else {}
            rule_before.append(requires_special_review(question))
            rule_after.append(after(question))
            before.append(rule_before[-1] or arguments.get("seller_fault") == "yes")
            # agent.py처럼 라우터가 고객 훼손이라고 하면 훼손 규칙을 따른다.
            changed.append(before[-1] or (arguments.get("damaged") != "yes" and mentions_product_problem(question)))
        result[name] = {
            "count": count, "no_tool_call": no_tool_call,
            "rule_before": percent(rule_before), "rule_after": percent(rule_after),
            "before": percent(before), "after": percent(changed),
        }
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="상품 문제 표현 규칙을 실제 소비자 상담으로 평가합니다.")
    parser.add_argument("titles", type=Path, help="소비자상담 접수내역 CSV")
    parser.add_argument("cases", type=Path, help="위해위험 소비자상담 내역 CSV")
    parser.add_argument("--reviews", type=Path, metavar="FILE", help="쇼핑몰 후기로도 잰다")
    parser.add_argument("--classifier", action="store_true", help="제목 분류기도 학습해 비교한다")
    parser.add_argument("--router", type=int, metavar="N", help="문제 제목과 청약철회 제목 N개씩으로 라우터까지 합쳐 잰다")
    args = parser.parse_args()

    title_rows = read_rows(args.titles)
    titles = read_titles(title_rows)
    # 표현은 1~7월 제목에서 고르고 8월로 확인했다. 9~10월은 재는 데만 쓴다.
    splits = {
        "train": [item for item in titles if item.month <= "2020-07"],
        "valid": [item for item in titles if item.month == "2020-08"],
        "test": [item for item in titles if item.month >= "2020-09"],
    }
    # 같은 상담이 여러 번 접수돼 앞달과 글자까지 똑같은 제목이 있다. 이것을 빼도 결과가 같은지 본다.
    seen = {item.text for item in splits["train"] + splits["valid"]}
    unseen = [item for item in splits["test"] if item.text not in seen]
    report = {
        "titles_sha256": hashlib.sha256(args.titles.read_bytes()).hexdigest(),
        "cases_sha256": hashlib.sha256(args.cases.read_bytes()).hexdigest(),
        "goods": GOODS,
        "titles": evaluate_titles({**splits, "test_unseen": unseen}),
        "online_cases": evaluate_cases(read_online_cases(read_rows(args.cases))),
        "words_in_train": count_words(splits["train"]),
    }
    if args.reviews:
        report["reviews_sha256"] = hashlib.sha256(args.reviews.read_bytes()).hexdigest()
        report["reviews"] = evaluate_reviews(args.reviews)
    if args.classifier:
        saved = [json.loads((ROOT / f"reports/{name}.json").read_text(encoding="utf-8")) for name in ORDER_REPORTS]
        questions = [case["question"] for item in saved for case in item["cases"]]
        others = [item for item in read_titles(title_rows, OTHER_REASONS) if item.month <= "2020-07"]
        report["classifier"] = {
            "order_question_count": len(questions),
            "rule_order_questions": [question for question in questions if mentions_product_problem(question)],
            "withdrawal_only": evaluate_classifier(splits, [], questions),
            "with_other_reasons": evaluate_classifier(splits, others, questions),
        }
    if args.router:
        router = OllamaOrderRouter()
        report["router"] = {"model": router.model, **evaluate_router(splits["test"], args.router, router)}
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
