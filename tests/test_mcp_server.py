"""MCP 서버 도구가 에이전트와 같은 규칙으로 조회·판단하는지 확인한다."""

import asyncio
import os
import sys
from datetime import date

from mcp.client.client import Client, StdioServerParameters

from supportops.eligibility import check_refund_eligibility
from supportops.mcp_server import ROOT, _store, server


def call(name: str, arguments: dict):
    async def run():
        async with Client(server) as client:
            return await client.call_tool(name, arguments)

    return asyncio.run(run())


def test_all_tools_are_marked_read_only() -> None:
    async def run():
        async with Client(server) as client:
            return (await client.list_tools()).tools

    tools = {tool.name: tool for tool in asyncio.run(run())}
    assert set(tools) == {"search_policy", "get_order", "check_refund", "check_cancel"}
    assert all(tool.annotations.read_only_hint and not tool.annotations.destructive_hint for tool in tools.values())


def test_refund_tool_matches_the_rule_used_by_the_agent() -> None:
    store = _store()
    for order_id in store.orders:
        order = store.get_order(order_id)
        expected = check_refund_eligibility(
            order, store.get_product(order.product_id), date(2026, 10, 5),
            components_confirmed=True, resale_damage_reported=False,
        )
        result = call("check_refund", {"order_id": order_id, "as_of": "2026-10-05", "components_confirmed": True})
        assert not result.is_error
        assert (result.structured_content["status"], result.structured_content["reason"]) == (expected.status, expected.reason)


def test_cancel_tool_refuses_shipped_orders() -> None:
    result = call("check_cancel", {"order_id": "ORD-1002"})
    assert result.structured_content["status"] == "ineligible"
    assert result.structured_content["reason"] == "already_shipped"


def test_search_returns_citable_policy_sections() -> None:
    result = call("search_policy", {"query": "단순 변심 환불 왕복 배송비", "k": 2})
    sections = result.structured_content["result"]
    assert sections[0]["chunk_id"] == "policy_refund_v1::02"
    assert len({section["policy_id"] for section in sections}) == len(sections)


def test_invalid_input_is_reported_instead_of_guessed() -> None:
    for name, arguments, message in [
        ("get_order", {"order_id": "ORD-99"}, "ORD-1234 형식"),
        ("get_order", {"order_id": "ORD-9999"}, "찾을 수 없습니다"),
        ("check_refund", {"order_id": "ORD-1001", "as_of": "10/05"}, "YYYY-MM-DD"),
        ("search_policy", {"query": " "}, "비어 있습니다"),
    ]:
        result = call(name, arguments)
        assert result.is_error
        assert message in result.content[0].text


def test_server_starts_over_stdio() -> None:
    async def run():
        # 설치하지 않고 실행해도 src의 패키지를 찾도록 경로를 넘긴다.
        env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
        params = StdioServerParameters(command=sys.executable, args=["-m", "supportops.mcp_server"], cwd=str(ROOT), env=env)
        async with Client(params) as client:
            return await client.call_tool("get_order", {"order_id": "ORD-1001"})

    result = asyncio.run(run())
    assert result.structured_content["status"] == "DELIVERED"
