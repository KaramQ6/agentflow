"""Use the tools of any MCP server as agentflow tools. Opt-in: import it directly.

    pip install "agentflowkit[mcp]"     # Python 3.11+

    from agentflow.contrib.mcp import mcp_tools

    async with mcp_tools("https://example.com/mcp") as tools:
        @Agent(name="assistant", role="Assistant", tools=tools)
        async def assistant(task, context):
            return task

        result = await Pipeline(llm=llm).add(assistant).run("...")

A URL connects over streamable HTTP. For a local server pass
``mcp.StdioServerParameters(command="uvx", args=["some-server"])``.

Tool descriptions and results come from the server. Treat them as untrusted input:
use *include* to expose only the tools you reviewed, and an ``ApprovalPolicy`` for the
ones that act on the world.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Collection
from contextlib import asynccontextmanager
from typing import Any

from ..exceptions import ToolError
from ..tools import Effect, InvalidArguments, Tool

__all__ = ["mcp_tools"]


class _MCPTool(Tool):
    """A tool whose schema and implementation live on an MCP server."""

    def __init__(self, client: Any, spec: Any, name: str, effect: Effect):
        self.name = name
        self.description = spec.description or ""
        self.parameters = spec.input_schema
        self.effect = effect
        self._is_async = True
        self._client = client
        self._remote_name = spec.name

    def _validate(self, arguments: dict[str, Any] | str) -> dict[str, Any]:
        """Check the shape only: the server owns the schema and validates against it."""
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments) if arguments.strip() else {}
            except json.JSONDecodeError as e:
                raise InvalidArguments(self.name, f"invalid JSON arguments: {e}") from e
        if not isinstance(arguments, dict):
            raise InvalidArguments(self.name, "arguments must be a JSON object")
        return arguments

    async def _invoke(self, kwargs: dict[str, Any]) -> str:
        try:
            result = await self._client.call_tool(self._remote_name, kwargs)
        except Exception as e:
            # A server that refuses says so in its result. An exception means the answer was
            # lost, so the call may have happened: TimeoutError is how effects.py knows.
            raise ToolError(self.name, f"no answer from the MCP server: {e}") from TimeoutError(str(e))
        text = "\n".join(_as_text(block) for block in result.content)
        if result.is_error:
            raise ToolError(self.name, text or "the server reported an error")
        return text


def _as_text(block: Any) -> str:
    text = getattr(block, "text", None)
    return text if isinstance(text, str) else f"[{getattr(block, 'type', 'unknown')} content omitted]"


@asynccontextmanager
async def mcp_tools(
    server: Any,
    *,
    include: Collection[str] | None = None,
    prefix: str = "",
    read_only: Collection[str] = (),
) -> AsyncIterator[list[Tool]]:
    """Connect to an MCP server and yield its tools. They work only inside the block.

    Args:
        server: A streamable HTTP URL, ``mcp.StdioServerParameters``, or an MCP transport.
        include: Names of the tools to expose. ``None`` exposes all of them.
        prefix: Added to every name, to keep two servers' tools apart.
        read_only: Names of tools that change nothing. Every other tool is marked
            ``effect="write"``, because a server's own claim cannot be trusted.

    Raises:
        ToolError: A name in *include* or *read_only* does not exist on the server.
    """
    try:
        from mcp import Client
    except ImportError as e:
        raise ImportError(
            "MCP tools need the 'mcp' package, version 2 or later, on Python 3.11 or later: "
            'pip install "agentflowkit[mcp]"'
        ) from e

    async with Client(server) as client:
        specs: dict[str, Any] = {}
        cursor: str | None = None
        while True:
            page = await client.list_tools(cursor=cursor)
            specs.update((spec.name, spec) for spec in page.tools)
            cursor = page.next_cursor
            if not cursor:
                break
        unknown = sorted({*(include or ()), *read_only} - specs.keys())
        if unknown:
            raise ToolError(", ".join(unknown), f"not offered by the MCP server; it has {sorted(specs)}")
        chosen = specs if include is None else include
        yield [
            _MCPTool(client, specs[name], prefix + name, effect="read" if name in read_only else "write")
            for name in chosen
        ]
