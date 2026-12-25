# MCP servers

Any [Model Context Protocol](https://modelcontextprotocol.io) server can supply an agent's tools.

```bash
pip install "agentflowkit[mcp]"      # Python 3.11 or later
```

```python
from agentflow.contrib.mcp import mcp_tools

async with mcp_tools("https://example.com/mcp", include=["search"], read_only=["search"]) as tools:
    @Agent(name="assistant", role="Assistant", tools=tools)
    async def assistant(task, context):
        return task

    result = await Pipeline(llm=llm).add(assistant).run("...")
```

For a server on your own machine, pass
`mcp.StdioServerParameters(command="uvx", args=["some-server"])` instead of a URL. The tools work
only inside the `async with` block.

- `include` limits which tools the model can see. A name the server does not have is an error, so
  a rename does not go unnoticed.
- `read_only` names the tools that change nothing. Every other tool counts as a side effect, so
  an [effect ledger](effects.md) does not repeat it. A server's own claim is not used.
- `prefix="github_"` keeps the tools of two servers apart.

Descriptions and results come from the server and reach the model as they are. Connect only
servers you trust, and guard tools that act with an [approval](approvals.md).

!!! warning "New"

    This adapter is tested against a simulated client, not yet against a live server.
