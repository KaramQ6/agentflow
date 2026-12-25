"""MCP tools against a fake of the official SDK's client."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest

from agentflow import Agent, Pipeline, ToolError
from agentflow.contrib.mcp import mcp_tools
from agentflow.effects import EffectScope, EffectUncertainError, InMemoryLedger, run_tool_once
from agentflow.testing import FakeLLM, tool_call


def spec(name):
    return SimpleNamespace(name=name, description=f"does {name}",
                           input_schema={"type": "object", "properties": {"q": {"type": "string"}}})


def text(value):
    return SimpleNamespace(type="text", text=value)


class FakeClient:
    """Two pages of tools, like a server that paginates."""

    calls: list = []

    def __init__(self, server):
        self.server = server

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def list_tools(self, *, cursor=None):
        if cursor is None:
            return SimpleNamespace(tools=[spec("search")], next_cursor="2")
        return SimpleNamespace(tools=[spec("delete"), spec("photo")], next_cursor=None)

    async def call_tool(self, name, arguments):
        self.calls.append((name, arguments))
        if name == "delete":
            return SimpleNamespace(content=[text("denied")], is_error=True)
        if name == "photo":
            return SimpleNamespace(content=[text("see"), SimpleNamespace(type="image")], is_error=False)
        return SimpleNamespace(content=[text(f"found {arguments['q']}")], is_error=False)


@pytest.fixture(autouse=True)
def sdk(monkeypatch):
    monkeypatch.setattr(FakeClient, "calls", [])
    monkeypatch.setitem(sys.modules, "mcp", SimpleNamespace(Client=FakeClient))


async def test_every_page_of_tools_is_offered_and_assumed_to_write():
    async with mcp_tools("https://x/mcp", read_only=["search"]) as tools:
        assert [(t.name, t.side_effect) for t in tools] == [
            ("search", False), ("delete", True), ("photo", True)]


async def test_an_agent_can_call_a_prefixed_tool():
    async with mcp_tools("https://x/mcp", include=["search"], prefix="web_") as tools:
        @Agent(name="a", role="r", tools=tools)
        async def agent(task, context):
            return task

        llm = FakeLLM([tool_call("web_search", q="cats"), "done"])
        result = await Pipeline(llm=llm).add(agent).run("t")
    assert FakeClient.calls == [("search", {"q": "cats"})], "the server knows only its own name"
    assert result.results["a"].metadata["tool_calls"][0]["result"] == "found cats"


async def test_errors_and_non_text_content_are_reported():
    async with mcp_tools("https://x/mcp") as tools:
        _, delete, photo = tools
        with pytest.raises(ToolError, match="denied"):
            await delete.acall({})
        assert await photo.acall({}) == "see\n[image content omitted]"
        with pytest.raises(ToolError, match="invalid JSON"):
            await photo.acall("{")


async def test_a_misspelled_tool_name_fails_at_connect():
    with pytest.raises(ToolError, match="serach"):
        async with mcp_tools("https://x/mcp", include=["serach"]):
            pass


async def test_the_missing_extra_is_explained(monkeypatch):
    monkeypatch.setitem(sys.modules, "mcp", None)
    with pytest.raises(ImportError, match=r"agentflowkit\[mcp\]"):
        async with mcp_tools("https://x/mcp"):
            pass


async def test_a_write_whose_answer_was_lost_is_uncertain(monkeypatch):
    async def lost(self, name, arguments):
        raise RuntimeError("Connection closed")

    monkeypatch.setattr(FakeClient, "call_tool", lost)
    async with mcp_tools("https://x/mcp", include=["delete"]) as tools:
        with pytest.raises(EffectUncertainError):
            await run_tool_once(tools[0], {}, EffectScope(InMemoryLedger(), "run", "a"))
