"""Run side-effecting tools at most once per pipeline run.

Opt-in module, best-effort and NOT covered by semver (see ``PUBLIC_API.md``).
Import it by full path::

    from agentflow import Pipeline, tool
    from agentflow.effects import InMemoryLedger

    @tool(side_effect=True)
    async def charge_card(customer: str, amount: int) -> str:
        ...

    pipeline = Pipeline(llm=llm, retry_failed_agents=2, effect_ledger=InMemoryLedger())

A retried or resumed agent that repeats a call it already completed gets the
stored result back instead of charging the card again. See ADR 0004.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import sqlite3
import time
from collections.abc import Iterator, Mapping
from contextlib import closing, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from enum import Enum
from typing import Any, Protocol

from .exceptions import AgentError
from .tools import Tool

_log = logging.getLogger("agentflow.effects")


class EffectStatus(str, Enum):
    PENDING = "pending"
    DONE = "done"
    FAILED = "failed"


@dataclass(frozen=True)
class EffectRecord:
    key: str
    status: EffectStatus
    result: str


class EffectLedger(Protocol):
    """Where effect records live. Both methods must be atomic per key."""

    async def claim(self, key: str) -> EffectRecord | None:
        """Take ownership of ``key``.

        With no record, or a ``FAILED`` one, write ``PENDING`` and return ``None``:
        the caller owns the effect and must run it. Otherwise return the existing
        record unchanged.
        """
        ...

    async def settle(self, key: str, status: EffectStatus, result: str) -> None: ...


class InMemoryLedger:
    """One-process ledger. Covers retries inside a run; lost on restart."""

    def __init__(self) -> None:
        self._records: dict[str, EffectRecord] = {}
        self._lock = asyncio.Lock()

    async def claim(self, key: str) -> EffectRecord | None:
        async with self._lock:
            record = self._records.get(key)
            if record is None or record.status is EffectStatus.FAILED:
                self._records[key] = EffectRecord(key, EffectStatus.PENDING, "")
                return None
            return record

    async def settle(self, key: str, status: EffectStatus, result: str) -> None:
        async with self._lock:
            self._records[key] = EffectRecord(key, status, result)


class SqliteLedger:
    """Durable ledger in one SQLite file (stdlib ``sqlite3``).

    Survives restarts, so it also covers ``resume()`` in a new process. Several
    processes may share the file: ``claim`` takes the write lock before reading.
    """

    def __init__(self, path: str | os.PathLike[str]) -> None:
        self._path = os.fspath(path)
        with closing(self._connect()) as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute(
                "CREATE TABLE IF NOT EXISTS effects (key TEXT PRIMARY KEY, "
                "status TEXT NOT NULL, result TEXT NOT NULL, updated_at REAL NOT NULL)"
            )

    def _connect(self) -> sqlite3.Connection:
        # timeout: a concurrent writer waits for the lock instead of failing at once.
        # isolation_level=None: transactions are opened explicitly below.
        return sqlite3.connect(self._path, timeout=5.0, isolation_level=None)

    async def claim(self, key: str) -> EffectRecord | None:
        return await asyncio.to_thread(self._claim, key)

    async def settle(self, key: str, status: EffectStatus, result: str) -> None:
        await asyncio.to_thread(self._write, key, status, result)

    def _claim(self, key: str) -> EffectRecord | None:
        with closing(self._connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                row = conn.execute(
                    "SELECT status, result FROM effects WHERE key = ?", (key,)
                ).fetchone()
                if row is not None and row[0] != EffectStatus.FAILED.value:
                    record: EffectRecord | None = EffectRecord(key, EffectStatus(row[0]), row[1])
                else:
                    record = None
                    self._upsert(conn, key, EffectStatus.PENDING, "")
                conn.execute("COMMIT")
            except BaseException:
                conn.execute("ROLLBACK")
                raise
            return record

    def _write(self, key: str, status: EffectStatus, result: str) -> None:
        with closing(self._connect()) as conn:
            self._upsert(conn, key, status, result)

    @staticmethod
    def _upsert(conn: sqlite3.Connection, key: str, status: EffectStatus, result: str) -> None:
        conn.execute(
            "INSERT OR REPLACE INTO effects (key, status, result, updated_at) VALUES (?, ?, ?, ?)",
            (key, status.value, result, time.time()),
        )


@dataclass(frozen=True)
class EffectScope:
    """What makes two identical calls the same effect: one ledger, one run, one agent."""

    ledger: EffectLedger
    run_id: str
    agent: str


class EffectUncertainError(AgentError):
    """A previous attempt started this effect and never finished.

    The library cannot tell whether it happened, so it refuses to guess. The
    pipeline does not retry this error.
    """

    def __init__(self, agent_name: str, tool_name: str, key: str):
        self.tool_name = tool_name
        self.key = key
        super().__init__(
            agent_name,
            f"tool '{tool_name}' was started earlier in this run and never finished; "
            f"the effect may or may not have happened. Check it before re-running "
            f"(effect key {key}).",
        )


def effect_key(scope: EffectScope, tool_name: str, arguments: Mapping[str, Any]) -> str:
    payload = json.dumps(
        [scope.run_id, scope.agent, tool_name, arguments],
        sort_keys=True,
        default=str,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode()).hexdigest()


async def run_tool_once(tool: Tool, arguments: dict[str, Any] | str, scope: EffectScope) -> str:
    """Call ``tool``; if it has side effects, at most once per ``scope``.

    Raises:
        ToolError: Invalid arguments (nothing recorded) or the tool failed
            (recorded ``FAILED``, so a later attempt runs it again).
        EffectUncertainError: An earlier attempt never finished this call, or this
            one raised ``TimeoutError``, which says nothing about the other side.
    """
    if not tool.side_effect:
        return await tool.acall(arguments)
    kwargs = tool._validate(arguments)
    key = effect_key(scope, tool.name, kwargs)
    record = await scope.ledger.claim(key)
    if record is not None:
        if record.status is EffectStatus.DONE:
            _log.info("tool %r replayed from effect ledger (key %s)", tool.name, key)
            return record.result
        raise EffectUncertainError(scope.agent, tool.name, key)
    try:
        output = await tool._invoke(kwargs)
    except Exception as e:
        if isinstance(e.__cause__, TimeoutError | asyncio.TimeoutError):
            # The other side may have acted before we stopped waiting. Leave it PENDING.
            raise EffectUncertainError(scope.agent, tool.name, key) from e
        await scope.ledger.settle(key, EffectStatus.FAILED, str(e))
        raise
    # CancelledError is not an Exception: the record stays PENDING on purpose.
    await scope.ledger.settle(key, EffectStatus.DONE, output)
    return output


_current: ContextVar[EffectScope | None] = ContextVar("agentflow_effect_scope", default=None)


def current_effects() -> EffectScope | None:
    return _current.get()


@contextmanager
def using_effects(scope: EffectScope | None) -> Iterator[None]:
    """Route every tool call made inside this block, in this task and its children."""
    token = _current.set(scope)
    try:
        yield
    finally:
        _current.reset(token)
