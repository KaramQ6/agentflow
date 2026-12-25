"""Which agents of a DAG may start next. Pure bookkeeping: no I/O and no awaits."""

from __future__ import annotations

from collections import deque
from collections.abc import Collection, Mapping, Sequence


class Frontier:
    """Releases node names as their predecessors settle, in O(nodes + edges) overall.

    With ``eager`` a node is released once its own dependencies have settled. Without
    it, a node also waits for every node of the levels before its own.

    Args:
        levels: Node names grouped by topological level.
        depends_on: Dependencies of every node.
        settled: Nodes that already completed or were skipped, for a resumed run.
        eager: Release by dependency instead of by level.
    """

    def __init__(
        self,
        levels: Sequence[Sequence[str]],
        depends_on: Mapping[str, Collection[str]],
        *,
        settled: Collection[str] = (),
        eager: bool = False,
    ):
        self.level_of = {name: i for i, level in enumerate(levels) for name in level}
        self.rank = {name: i for i, name in enumerate(self.level_of)}
        self.settled = set(settled)
        self.ready: deque[str] = deque()
        self._levels = levels
        self._eager = eager
        self._unsettled = [sum(n not in self.settled for n in level) for level in levels]
        self._waiting = {n: len(set(depends_on[n]) - self.settled) for n in self.rank}
        self._dependents: dict[str, list[str]] = {n: [] for n in self.rank}
        for name in self.rank:
            for dep in set(depends_on[name]):
                self._dependents[dep].append(name)

        if eager:
            self.ready.extend(
                n for n in self.rank if n not in self.settled and self._waiting[n] == 0
            )
        else:
            self._open_level(0)

    def settle(self, name: str) -> None:
        """Mark *name* completed or skipped, moving whatever it was blocking to ``ready``."""
        self.settled.add(name)
        level = self.level_of[name]
        self._unsettled[level] -= 1
        if not self._eager:
            if self._unsettled[level] == 0:
                self._open_level(level + 1)
            return
        for child in self._dependents[name]:
            self._waiting[child] -= 1
            if self._waiting[child] == 0:
                self.ready.append(child)

    def _open_level(self, index: int) -> None:
        while index < len(self._levels) and self._unsettled[index] == 0:
            index += 1
        if index < len(self._levels):
            self.ready.extend(n for n in self._levels[index] if n not in self.settled)
