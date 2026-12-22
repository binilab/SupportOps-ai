"""Langfuse에 저장된 트레이스를 단계 트리로 출력한다. 터미널에서 실패 사례를 빠르게 확인할 때 쓴다.
실행: python3 scripts/show_trace.py <trace_id> [--json]   (trace_id를 생략하면 가장 최근 트레이스)"""

from __future__ import annotations

import argparse
import json

from langfuse import Langfuse

# 기본 응답에는 이름과 종류만 있어 입출력, 모델, 토큰, 지연 시간을 함께 요청한다.
FIELDS = "core,basic,io,metadata,model,usage,metrics"


def fetch(client: Langfuse, trace_id: str | None) -> list:
    """트레이스의 모든 단계를 시작 시각 순으로 가져온다."""
    if trace_id is None:
        latest = client.api.observations.get_many(limit=1, is_root_observation=True).data
        if not latest:
            raise SystemExit("트레이스가 없습니다.")
        trace_id = latest[0].trace_id
    observations, cursor = [], None
    while True:
        page = client.api.observations.get_many(
            trace_id=trace_id, limit=100, cursor=cursor, fields=FIELDS, expand_metadata="ranking"
        )
        observations += page.data
        cursor = getattr(page.meta, "cursor", None)
        if not cursor:
            return in_tree_order(observations)


def in_tree_order(observations: list) -> list:
    """부모 다음에 자식이 오도록 깊이 우선으로 정렬한다.

    짧은 단계는 시작 시각이 밀리초까지 같아서 시각만으로 정렬하면 자식이 부모보다 앞에 올 수 있다.
    """
    ids = {item.id for item in observations}
    children: dict[str | None, list] = {}
    for item in observations:
        parent = item.parent_observation_id if item.parent_observation_id in ids else None
        children.setdefault(parent, []).append(item)
    ordered: list = []

    def visit(parent: str | None) -> None:
        for item in sorted(children.get(parent, []), key=lambda node: (node.start_time, node.end_time)):
            ordered.append(item)
            visit(item.id)

    visit(None)
    return ordered


def main() -> int:
    """트레이스 하나를 들여쓰기 트리로 출력한다."""
    parser = argparse.ArgumentParser()
    parser.add_argument("trace_id", nargs="?")
    parser.add_argument("--json", action="store_true", help="단계별 입출력과 메타데이터까지 JSON으로 출력")
    args = parser.parse_args()
    observations = fetch(Langfuse(), args.trace_id)
    by_id = {item.id: item for item in observations}

    def depth(item: object) -> int:
        level, parent = 0, item.parent_observation_id
        while parent in by_id:
            level, parent = level + 1, by_id[parent].parent_observation_id
        return level

    if args.json:
        print(json.dumps([
            {"name": item.name, "type": item.type, "depth": depth(item), "input": item.input, "output": item.output,
             "metadata": item.metadata, "model": item.model, "usage": item.usage_details, "cost_usd": item.total_cost,
             "latency_s": item.latency}
            for item in observations
        ], ensure_ascii=False, indent=2, default=str))
        return 0
    print(f"trace {observations[0].trace_id}")
    for item in observations:
        details = {"model": item.model, "tokens": item.usage_details, "cost_usd": item.total_cost, "latency_s": item.latency}
        print("  " * depth(item) + f"- [{item.type}] {item.name}", {key: value for key, value in details.items() if value})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
