# Built-in tools

`agentflow.toolkit` has four kinds of tool that need no extra package. They are written for the
case where the model, or a page it read, asks for something it should not get.

```python
from agentflow.toolkit import calculator, current_time, file_tools, http_get

tools = [
    calculator,
    current_time,
    http_get(allow_hosts=["api.example.com"]),
    *file_tools("reports"),
]
```

| Tool | Does | Refuses |
|---|---|---|
| `calculator` | arithmetic, `abs min max round sqrt` | everything else; it never uses `eval` |
| `current_time` | the time in any IANA zone | unknown zones |
| `http_get(...)` | GET a text page or JSON | private and local addresses, other ports, credentials in the URL, binaries |
| `file_tools(root)` | `read_file`, `list_files` | paths and links that lead out of `root` |
| `file_tools(root, write=True)` | also `write_file` | the same, and files over `max_bytes` |

What they do not do:

- **They do not make content safe.** A page or file can contain instructions aimed at the model.
  Set `allow_hosts` in production: without it, an injected instruction can send your data to any
  public server inside a URL. Put an [approval](approvals.md) in front of anything irreversible.
- `file_tools` does not protect against another program that swaps a link while a file is being
  opened.
- On Windows, time zones other than UTC need `pip install tzdata`.

To run code written by a model, see `agentflow.sandbox` and read its warnings first.
