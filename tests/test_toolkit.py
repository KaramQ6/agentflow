"""The built-in tools, mostly from an attacker's point of view."""

from __future__ import annotations

import os
import socket
from email.message import Message

import pytest

from agentflow import ToolError, toolkit
from agentflow.toolkit import calculator, current_time, file_tools, http_get

# ── calculator and clock ──────────────────────────────────────────────────────


@pytest.mark.parametrize(("expression", "expected"), [
    ("(17.5 * 12) / 4", "52.5"), ("2 ** 10", "1024"), ("-7 // 2", "-4"),
    ("round(2.6)", "3"), ("max(1, sqrt(16))", "4"),
])
async def test_calculator_evaluates_arithmetic(expression, expected):
    assert await calculator.acall({"expression": expression}) == expected


@pytest.mark.parametrize("expression", [
    "__import__('os')", "().__class__", "'a' * 9", "9 ** 9 ** 9", "1 / 0", "(-8) ** 0.5",
    "[1 for _ in (1,)]", "1 if 1 else 2", "abs", "max(1, key=2)", "1" + "+1" * 400, "",
])
async def test_calculator_refuses_everything_else(expression):
    with pytest.raises(ToolError):
        await calculator.acall({"expression": expression})


async def test_current_time_reports_the_requested_offset():
    assert (await current_time.acall({})).endswith("+00:00")
    with pytest.raises(ToolError, match="unknown time zone"):
        await current_time.acall({"timezone_name": "Mars/Base"})


# ── files ─────────────────────────────────────────────────────────────────────


@pytest.fixture
def folder(tmp_path):
    root = tmp_path / "root"
    (root / "sub").mkdir(parents=True)
    (root / "a.txt").write_text("مرحبا", encoding="utf-8")
    (tmp_path / "secret.txt").write_text("secret")
    return root


def by_name(tools):
    return {t.name: t for t in tools}


async def test_files_are_read_and_listed(folder):
    tools = by_name(file_tools(folder))
    assert await tools["read_file"].acall({"path": "a.txt"}) == "مرحبا"
    assert await tools["list_files"].acall({}) == '["a.txt", "sub/"]'
    assert "write_file" not in tools, "writing must be asked for"


async def test_writing_is_opt_in_and_marked_as_a_side_effect(folder):
    write = by_name(file_tools(folder, write=True))["write_file"]
    assert write.side_effect is True
    await write.acall({"path": "new/b.txt", "content": "hi"})
    assert (folder / "new" / "b.txt").read_text() == "hi"


@pytest.mark.parametrize("path", [
    "../secret.txt", "..\\secret.txt", "sub/../../secret.txt", "/etc/passwd", "\\\\host\\share",
    "C:secret", "C:/x", "a.txt:stream", "NUL", "sub/aux.txt", "a.txt\0", "a.txt.", "sub /x",
])
async def test_paths_that_could_leave_the_folder_are_refused(folder, path):
    for tool in file_tools(folder, write=True):
        arguments = {"path": path, "content": "x"} if tool.name == "write_file" else {"path": path}
        with pytest.raises(ToolError, match="not a plain relative path|outside the working"):
            await tool.acall(arguments)


async def test_a_link_out_of_the_folder_is_refused(folder):
    try:
        os.symlink(folder.parent / "secret.txt", folder / "link.txt")
    except OSError:
        pytest.skip("creating links needs a privilege this account lacks")
    with pytest.raises(ToolError, match="outside"):
        await by_name(file_tools(folder))["read_file"].acall({"path": "link.txt"})


async def test_large_files_are_refused(folder):
    with pytest.raises(ToolError, match="larger than 3 bytes"):
        await by_name(file_tools(folder, max_bytes=3))["read_file"].acall({"path": "a.txt"})


# ── http_get ──────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("address", [
    "127.0.0.1", "169.254.169.254", "10.0.0.1", "192.168.1.1", "0.0.0.0", "100.64.0.1", "224.0.0.1",
    "::1", "fd00::1", "fe80::1%eth0", "::ffff:127.0.0.1", "64:ff9b::7f00:1", "2002:7f00:1::",
])
def test_non_public_addresses_are_recognised(address):
    assert not toolkit._is_public(address)


def test_public_addresses_are_accepted():
    assert toolkit._is_public("8.8.8.8") and toolkit._is_public("2606:4700:4700::1111")


@pytest.mark.parametrize("url", [
    "file:///etc/passwd", "ftp://example.com", "http://user:pw@example.com", "http://example.com:22",
    "http://", "http://localhost/", "http://127.0.0.1/", "http://2130706433/", "http://[::1]/",
])
async def test_unsafe_urls_are_refused(url):
    with pytest.raises(ToolError):
        await http_get(timeout=1).acall({"url": url})


def resolve_to(monkeypatch, *addresses):
    found = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (a, 80)) for a in addresses]
    monkeypatch.setattr(toolkit.socket, "getaddrinfo", lambda *a, **k: found)


async def test_a_name_with_one_private_address_is_refused(monkeypatch):
    resolve_to(monkeypatch, "8.8.8.8", "10.0.0.5")
    with pytest.raises(ToolError, match="public address"):
        await http_get().acall({"url": "http://mixed.example/"})


def serve(monkeypatch, *responses):
    """Replace the network hop; returns the list of URLs that reached it."""
    seen, queue = [], list(responses)

    def fetch(url, max_bytes, timeout):
        seen.append(url.geturl())
        status, header_values, body = queue.pop(0)
        headers = Message()
        for key, value in header_values.items():
            headers[key] = value
        return status, headers, body[:max_bytes]

    monkeypatch.setattr(toolkit, "_fetch", fetch)
    return seen


async def test_text_is_decoded_and_cut_at_the_limit(monkeypatch):
    serve(monkeypatch, (200, {"Content-Type": "text/html; charset=latin-1"}, b"caf\xe9 ole"))
    assert await http_get(max_bytes=4).acall({"url": "https://example.com"}) == "café"


async def test_a_redirect_is_checked_like_any_url(monkeypatch):
    seen = serve(monkeypatch, (302, {"Location": "http://evil.example/"}, b""))
    with pytest.raises(ToolError, match="allow_hosts"):
        await http_get(allow_hosts=["good.example"]).acall({"url": "https://good.example/"})
    assert seen == ["https://good.example/"], "the second host must never be contacted"


async def test_redirect_loops_errors_and_binaries_are_refused(monkeypatch):
    serve(monkeypatch, *[(302, {"Location": "/again"}, b"")] * 4)
    with pytest.raises(ToolError, match="redirects"):
        await http_get().acall({"url": "https://example.com"})
    serve(monkeypatch, (404, {}, b""))
    with pytest.raises(ToolError, match="HTTP 404"):
        await http_get().acall({"url": "https://example.com"})
    serve(monkeypatch, (200, {"Content-Type": "image/png"}, b""))
    with pytest.raises(ToolError, match="not a text"):
        await http_get().acall({"url": "https://example.com"})


async def test_the_connection_goes_to_the_address_that_was_checked(monkeypatch):
    """A real socket round trip, with the public-address check pointed at a local server."""
    import http.server
    import threading

    hosts = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802 - the stdlib's name
            hosts.append(self.headers["Host"])
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.end_headers()
            self.wfile.write(self.path.encode())

        def log_message(self, *args):
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        monkeypatch.setattr(toolkit, "_public_address", lambda host, port: "127.0.0.1")
        real = socket.create_connection
        monkeypatch.setattr(toolkit.socket, "create_connection",
                            lambda addr, timeout: real((addr[0], server.server_port), timeout))
        assert await http_get().acall({"url": "http://site.example/p?q=1"}) == "/p?q=1"
        assert hosts == ["site.example"], "the server must see the name, not the address"
    finally:
        server.shutdown()
        server.server_close()
