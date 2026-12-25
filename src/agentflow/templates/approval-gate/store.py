"""Keeps paused runs in files, so they can be approved later and from another process."""

import json
from pathlib import Path
from typing import Any

from agentflow import BaseMemory


class FileMemory(BaseMemory):
    def __init__(self, folder: Path):
        self._folder = folder
        folder.mkdir(parents=True, exist_ok=True)

    def _path(self, session_id: str) -> Path:
        name = session_id.replace("::", "--")  # a pause is saved under "<session>::agentflow-hitl"
        if not name.replace("-", "").isalnum():
            raise ValueError(f"not a session id: {session_id!r}")
        return self._folder / f"session-{name}.json"

    def _write(self, session_id: str, data: dict[str, Any]) -> None:
        temporary = self._path(session_id).with_suffix(".tmp")
        temporary.write_text(json.dumps(data), encoding="utf-8")
        temporary.replace(self._path(session_id))  # atomic: a crash leaves the old file

    async def load_context(self, session_id: str) -> dict[str, Any]:
        path = self._path(session_id)
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

    async def save_context(self, session_id: str, key: str, value: Any) -> None:
        self._write(session_id, {**await self.load_context(session_id), key: value})

    async def delete_key(self, session_id: str, key: str) -> None:
        data = await self.load_context(session_id)
        data.pop(key, None)
        self._write(session_id, data)

    async def clear(self, session_id: str) -> None:
        self._path(session_id).unlink(missing_ok=True)
