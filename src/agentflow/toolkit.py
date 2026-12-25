"""Ready-made tools with narrow, explicit limits. Opt-in: import it directly.

    from agentflow.toolkit import calculator, current_time, file_tools, http_get

    tools = [calculator, current_time, *file_tools("notes"), http_get(allow_hosts=["api.example.com"])]

Whatever ``http_get`` and ``read_file`` return was written by someone else and may try to
instruct the model. Gate anything irreversible with an ``ApprovalPolicy``.
"""

from __future__ import annotations

import ast
import http.client
import ipaddress
import math
import operator
import socket
import ssl
from collections.abc import Callable, Collection
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import SplitResult, urljoin, urlsplit
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from .tools import Tool

__all__ = ["calculator", "current_time", "file_tools", "http_get"]

# ── calculator ────────────────────────────────────────────────────────────────

_MAX_EXPRESSION = 500
_OPERATORS: dict[type[ast.AST], Callable[..., float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}
_FUNCTIONS: dict[str, Callable[..., float]] = {
    "abs": abs, "min": min, "max": max, "round": round, "sqrt": math.sqrt,
}


def _evaluate(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, int | float):
        return float(node.value)  # floats overflow; huge integer powers would hang instead
    if isinstance(node, ast.BinOp) and type(node.op) in _OPERATORS:
        return _OPERATORS[type(node.op)](_evaluate(node.left), _evaluate(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPERATORS:
        return _OPERATORS[type(node.op)](_evaluate(node.operand))
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in _FUNCTIONS
        and not node.keywords
    ):
        return _FUNCTIONS[node.func.id](*[_evaluate(arg) for arg in node.args])
    raise ValueError("only numbers, + - * / // % **, parentheses and "
                     f"{', '.join(_FUNCTIONS)} are allowed")


def _calculate(expression: str) -> str:
    """Evaluate an arithmetic expression, for example ``(17.5 * 12) / 4``."""
    if len(expression) > _MAX_EXPRESSION:
        raise ValueError(f"expression is longer than {_MAX_EXPRESSION} characters")
    value = _evaluate(ast.parse(expression.strip(), mode="eval").body)
    if isinstance(value, complex) or not math.isfinite(value):
        raise ValueError("the result is not a finite real number")
    result = float(value)  # round() returns an int
    return str(int(result)) if result.is_integer() and abs(result) < 2**53 else str(result)


calculator = Tool(_calculate, name="calculator", effect="read")
"""Arithmetic on an allow-listed syntax tree. Never ``eval``."""


# ── current_time ──────────────────────────────────────────────────────────────


def _now(timezone_name: str = "UTC") -> str:
    """The current date and time in an IANA time zone such as ``Asia/Amman``, as ISO 8601."""
    if timezone_name.upper() == "UTC":
        return datetime.now(timezone.utc).isoformat(timespec="seconds")
    try:
        zone = ZoneInfo(timezone_name)
    except (ZoneInfoNotFoundError, ValueError, OSError) as e:
        raise ValueError(
            f"unknown time zone {timezone_name!r} (on Windows, 'pip install tzdata' adds the data)"
        ) from e
    return datetime.now(zone).isoformat(timespec="seconds")


current_time = Tool(_now, name="current_time", effect="read")


# ── files ─────────────────────────────────────────────────────────────────────

_WINDOWS_DEVICES = {"CON", "PRN", "AUX", "NUL"} | {
    f"{kind}{n}" for kind in ("COM", "LPT") for n in range(1, 10)
}


def file_tools(
    root: str | Path, *, write: bool = False, max_bytes: int = 1_000_000
) -> list[Tool]:
    """``read_file`` and ``list_files`` confined to *root*, plus ``write_file`` if *write*.

    Links are resolved before the check, so a link out of *root* is refused. This does
    not defend against another local process swapping a link between the check and the
    open; run hostile code in ``agentflow.sandbox`` instead.
    """
    base = Path(root).resolve(strict=True)

    def read_file(path: str) -> str:
        """Read a UTF-8 text file. The path is relative to the working folder."""
        target = _inside(base, path)
        with target.open("rb") as file:
            data = file.read(max_bytes + 1)
        if len(data) > max_bytes:
            raise ValueError(f"{path} is larger than {max_bytes} bytes")
        return data.decode("utf-8", errors="replace")

    def list_files(path: str = ".") -> list[str]:
        """List a folder. Folder names end with a slash."""
        entries = sorted(_inside(base, path).iterdir())
        return [e.relative_to(base).as_posix() + ("/" if e.is_dir() else "") for e in entries]

    async def write_file(path: str, content: str) -> str:
        """Create or replace a UTF-8 text file. The path is relative to the working folder."""
        data = content.encode("utf-8")
        if len(data) > max_bytes:
            raise ValueError(f"content is larger than {max_bytes} bytes")
        target = _inside(base, path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        return f"wrote {len(data)} bytes to {path}"

    tools = [Tool(read_file, effect="read"), Tool(list_files, effect="read")]
    if write:
        tools.append(Tool(write_file, effect="write"))
    return tools


def _inside(base: Path, relative: str) -> Path:
    """Resolve *relative* under *base*, refusing anything that could name another place.

    Windows rules apply everywhere, so a tool behaves the same on every system.
    """
    parts = relative.replace("\\", "/").split("/")
    if (
        "\0" in relative
        or ":" in relative  # drive letters and NTFS streams
        or relative.startswith(("/", "\\"))
        or any(p.split(".")[0].strip().upper() in _WINDOWS_DEVICES for p in parts)
        or any(p != p.rstrip(" .") for p in parts if p not in (".", ".."))
    ):
        raise ValueError(f"{relative!r} is not a plain relative path")
    target = (base / "/".join(parts)).resolve()
    if not target.is_relative_to(base):
        raise ValueError(f"{relative!r} is outside the working folder")
    return target


# ── http_get ──────────────────────────────────────────────────────────────────

_MAX_REDIRECTS = 3
_PORTS = {"http": 80, "https": 443}
_NAT64 = ipaddress.ip_network("64:ff9b::/96")
_TEXT_TYPES = ("text/", "application/json", "application/xml", "application/xhtml+xml")


def http_get(
    *,
    allow_hosts: Collection[str] | None = None,
    max_bytes: int = 200_000,
    timeout: float = 10.0,
) -> Tool:
    """A tool that fetches public text pages and nothing on your own network.

    Only http and https on their standard ports. The host is resolved once, every address
    must be public, and the connection goes to that address, so a name cannot resolve to
    something else after the check. Redirects are checked the same way. No cookies,
    credentials or proxy settings are used.

    Args:
        allow_hosts: Exact host names the tool may contact. Set it in production: without
            it a prompt injection can send data to any public server inside a URL.
        max_bytes: Longest body returned; the rest is cut off.
        timeout: Seconds allowed for each network operation.
    """
    allowed = None if allow_hosts is None else {h.lower() for h in allow_hosts}

    def get(url: str) -> str:
        """Fetch a public web page or JSON document over HTTP(S) and return its text."""
        for _ in range(_MAX_REDIRECTS + 1):
            target = _checked_url(url, allowed)
            status, headers, body = _fetch(target, max_bytes, timeout)
            location = headers.get("location")
            if status in (301, 302, 303, 307, 308) and location:
                url = urljoin(url, location)
                continue
            if status >= 400:
                raise ValueError(f"HTTP {status} from {target.hostname}")
            kind = headers.get("content-type", "").lower()
            if not kind.startswith(_TEXT_TYPES) and "+json" not in kind:
                raise ValueError(f"not a text response: {kind or 'no content type'}")
            return body.decode(_charset(kind), errors="replace")
        raise ValueError(f"more than {_MAX_REDIRECTS} redirects")

    return Tool(get, name="http_get", effect="read")


def _checked_url(url: str, allowed: Collection[str] | None) -> SplitResult:
    parts = urlsplit(url)
    if parts.scheme not in _PORTS or not parts.hostname:
        raise ValueError("only http:// and https:// URLs are allowed")
    if parts.username is not None or parts.password is not None:
        raise ValueError("credentials in URLs are not allowed")
    if parts.port not in (None, _PORTS[parts.scheme]):
        raise ValueError("only the standard ports 80 and 443 are allowed")
    if allowed is not None and parts.hostname.lower() not in allowed:
        raise ValueError(f"host {parts.hostname!r} is not in allow_hosts")
    return parts


def _is_public(address: str) -> bool:
    ip = ipaddress.ip_address(address.split("%")[0])
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.ipv4_mapped is not None:
            ip = ip.ipv4_mapped
        elif ip.sixtofour or ip.teredo or ip in _NAT64:
            return False  # wraps an IPv4 address that may be private
    return ip.is_global and not ip.is_multicast


def _public_address(host: str, port: int) -> str:
    found = {str(info[4][0]) for info in socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)}
    if not found or not all(_is_public(a) for a in found):
        raise ValueError(f"{host} does not resolve to a public address")
    return min(found, key=lambda a: (":" in a, a))  # IPv4 first: it works on more networks


def _fetch(url: SplitResult, max_bytes: int, timeout: float) -> tuple[int, Any, bytes]:
    """One GET to the checked address, keeping the host name for TLS and ``Host``."""
    host, port = url.hostname or "", _PORTS[url.scheme]
    sock = socket.create_connection((_public_address(host, port), port), timeout=timeout)
    connection = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        if url.scheme == "https":
            sock = ssl.create_default_context().wrap_socket(sock, server_hostname=host)
        connection.sock = sock
        path = (url.path or "/") + (f"?{url.query}" if url.query else "")
        connection.request(
            "GET", path, headers={"User-Agent": "agentflow", "Accept-Encoding": "identity"}
        )
        response = connection.getresponse()
        return response.status, response.headers, response.read(max_bytes)
    finally:
        connection.close()
        sock.close()


def _charset(content_type: str) -> str:
    name = content_type.partition("charset=")[2].split(";")[0].strip(" \"'")
    try:
        "".encode(name)
    except LookupError:
        return "utf-8"
    return name or "utf-8"
