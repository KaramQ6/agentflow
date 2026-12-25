"""Pipeline orchestrator for multi-agent execution."""

from __future__ import annotations

import asyncio
import contextlib
import functools
import json
import logging
import time
from collections import deque
from collections.abc import AsyncGenerator, Callable, Collection, Coroutine
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

from ._frontier import Frontier
from ._scope import Budget, RunScope, Spend, current_scope, new_run_id, run_scope, tracking
from .agent import AgentLike, AgentSpec
from .effects import EffectLedger, EffectScope, EffectUncertainError, using_effects
from .events import EventEmitter
from .exceptions import AgentError, AgentTimeoutError, BudgetExceededError, PipelineError
from .hitl import ApprovalPolicy, PauseExecution
from .llm import LLM, unpriced_budget_error
from .memory import BaseMemory
from .observability import Hooks, safe_invoke
from .pricing import is_priced
from .types import AgentResult, Event, PipelineResult

if TYPE_CHECKING:
    from .triggers import BaseTrigger

_logger = logging.getLogger(__name__)


def _unpriced_models_used(results: dict[str, AgentResult]) -> list[str]:
    """Models in *results* with no pricing entry, so their cost is a placeholder.

    Sorted for a stable, comparable value.
    """
    models = {
        model
        for r in results.values()
        if (model := r.metadata.get("model")) and not is_priced(model)
    }
    return sorted(models)


def _run_totals(results: dict[str, AgentResult]) -> tuple[int, float]:
    """Tokens and cost of the run: kept results plus attempts whose result was discarded."""
    scope = current_scope()
    discarded = scope.discarded if scope is not None else Spend()
    tokens = sum(r.tokens_used for r in results.values()) + discarded.tokens
    cost = sum(r.cost for r in results.values()) + discarded.cost
    return tokens, round(cost, 6)


def _discard(spend: Spend) -> None:
    """Count the spend of an attempt whose result is thrown away."""
    scope = current_scope()
    if scope is not None:
        scope.discarded.add(spend.cost, spend.tokens)


def _budget_stop() -> Exception | None:
    """The run's budget refusal, if any. Agents may wrap or swallow it; the pipeline must not."""
    scope = current_scope()
    return scope.budget.blocked if scope is not None and scope.budget is not None else None


def _discarded_state() -> tuple[float, int]:
    scope = current_scope()
    return (scope.discarded.cost, scope.discarded.tokens) if scope is not None else (0.0, 0)


def _last_output_of(results: dict[str, AgentResult]) -> str:
    """The most recently recorded agent output, or ``""`` when nothing ran."""
    return next(reversed(results.values())).output if results else ""


def _levels_completed(results: dict[str, AgentResult]) -> int:
    """How many DAG levels produced results (``AgentResult.level`` is 0-indexed)."""
    return max((r.level for r in results.values()), default=-1) + 1


async def _with_limit(
    semaphore: asyncio.Semaphore | None,
    start: Callable[[], Coroutine[Any, Any, AgentResult]],
) -> AgentResult:
    """Await the coroutine *start* produces, holding *semaphore* if configured.

    Takes a factory rather than a coroutine so that a task cancelled while
    queueing never creates one — an un-awaited coroutine is a RuntimeWarning
    and a confusing traceback.
    """
    if semaphore is None:
        return await start()
    async with semaphore:
        return await start()


class _PipelineNode:
    """Internal node in the pipeline graph."""

    def __init__(
        self,
        agent: AgentLike,
        depends_on: list[str],
        timeout: float | None = None,
        condition: Callable[[dict[str, Any]], bool] | None = None,
    ):
        self.agent = agent
        self.depends_on = depends_on
        self.timeout = timeout
        self.condition = condition


@dataclass
class _Run:
    """The state of one run, filled in as agents finish."""

    task: str
    run_id: str
    session_id: str
    levels: list[list[_PipelineNode]]
    wall_start: float
    results: dict[str, AgentResult] = field(default_factory=dict)
    context: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class _Decision:
    """What the human said about a paused tool call."""

    approved: bool
    feedback: str


def _settled_before_pause(
    state: dict[str, Any], levels: list[list[_PipelineNode]]
) -> set[str]:
    """Agents a saved run is done with. State saved before 0.8 recorded only a level."""
    if "settled" in state:
        return set(state["settled"])
    done = levels[: state["current_level"] + 1]
    return {n.agent.name for level in done for n in level} - {state["paused_agent_name"]}


class Pipeline:
    """Multi-agent pipeline with parallel DAG execution.

    Agents that do not depend on each other run concurrently.

    Args:
        llm: The LLM provider for all agents.
        retry_failed_agents: How many times to retry a failed agent (default 0).
        budget_usd: Optional hard cost ceiling for a single run. Every LLM call
            reserves its worst case first; one that does not fit raises
            BudgetExceededError instead of being sent.
        max_concurrency: Maximum agents in flight at once, across the whole
            run. Without it a level of 40 agents opens 40 concurrent LLM
            calls. ``None`` (default) means the level width is the only limit.
        effect_ledger: Where side-effecting tool calls (``@tool(side_effect=True)``)
            are recorded so retries and ``resume()`` never repeat them. See
            ``agentflow.effects``. ``None`` (default) keeps 0.7.1 behaviour.
        schedule: ``"level"`` (default) starts a level once the previous one is done.
            ``"eager"`` starts each agent as soon as its own dependencies are done,
            which is faster when branches take uneven time. Eager conditions see only
            the agent's declared dependencies. See ADR 0005.

    Usage:
        pipe = Pipeline(llm=llm)
        pipe.add(researcher)
        pipe.add(fact_checker)                          # runs in parallel with researcher
        pipe.add(writer, depends_on=["researcher", "fact_checker"])
        result = await pipe.run("AI in Healthcare")
    """

    def __init__(
        self,
        llm: LLM,
        retry_failed_agents: int = 0,
        hooks: Hooks | None = None,
        memory: BaseMemory | None = None,
        session_id: str | None = None,
        approval_policy: ApprovalPolicy | None = None,
        budget_usd: float | None = None,
        max_concurrency: int | None = None,
        effect_ledger: EffectLedger | None = None,
        schedule: Literal["level", "eager"] = "level",
    ):
        if schedule not in ("level", "eager"):
            raise PipelineError(f"schedule must be 'level' or 'eager', got {schedule!r}")
        self._schedule = schedule
        self._resuming: set[str] = set()
        if max_concurrency is not None and max_concurrency < 1:
            raise PipelineError(
                f"max_concurrency must be at least 1, got {max_concurrency}"
            )
        self._max_concurrency = max_concurrency
        self._effect_ledger = effect_ledger
        self._llm = llm
        self._retry_failed_agents = retry_failed_agents
        self._hooks = hooks
        self._memory = memory
        self._session_id = session_id
        self._approval_policy = approval_policy
        self._budget_usd = budget_usd
        self._nodes: list[_PipelineNode] = []
        self._agent_names: set[str] = set()

    def add(
        self,
        agent: AgentLike,
        depends_on: list[str] | None = None,
        timeout: float | None = None,
        condition: Callable[[dict[str, Any]], bool] | None = None,
    ) -> Pipeline:
        """Add an agent to the pipeline.

        Args:
            agent: An @Agent-decorated function or BaseAgent subclass instance.
            depends_on: List of agent names this agent depends on. Forward
                references are allowed — the graph is validated when it is
                resolved (``run``/``stream``/``explain``), not as you build it,
                so you are not forced to topologically sort your own source.
            timeout: Max seconds this agent may run before AgentTimeoutError is raised.
            condition: Callable receiving current context dict; if it returns False
                       the agent is skipped (emits agent_skipped event).

        Returns:
            self (for chaining).
        """
        name = agent.name
        if name in self._agent_names:
            raise PipelineError(f"Duplicate agent name: '{name}'")

        deps = depends_on or []
        self._nodes.append(_PipelineNode(agent, deps, timeout=timeout, condition=condition))
        self._agent_names.add(name)
        return self

    def _resolve_levels(self) -> list[list[_PipelineNode]]:
        """Group agents into parallel execution levels using Kahn's algorithm.

        Returns a list of levels; agents within the same level have no
        inter-dependencies and can run concurrently.

        Example:
            researcher, fact_checker (no deps) -> Level 0  [parallel]
            writer (depends on both)           -> Level 1
        """
        node_map = {n.agent.name: n for n in self._nodes}

        # Dependencies are validated here rather than in add() so that a node
        # may name an agent added after it.
        for node in self._nodes:
            unknown = sorted(d for d in node.depends_on if d not in node_map)
            if unknown:
                raise PipelineError(
                    f"Agent '{node.agent.name}' depends on unknown agent(s): "
                    f"{', '.join(unknown)}. "
                    f"Agents in this pipeline: {', '.join(sorted(node_map)) or '(none)'}"
                )

        # Build in-degree count
        in_degree: dict[str, int] = {n.agent.name: 0 for n in self._nodes}
        dependents: dict[str, list[str]] = {n.agent.name: [] for n in self._nodes}

        for node in self._nodes:
            for dep in node.depends_on:
                in_degree[node.agent.name] += 1
                dependents[dep].append(node.agent.name)

        # Within a level, add() order: it decides which agent's output is the run's output.
        position = {n.agent.name: i for i, n in enumerate(self._nodes)}

        # Kahn's BFS for level assignment
        queue: deque[str] = deque(
            name for name, degree in in_degree.items() if degree == 0
        )
        levels: list[list[_PipelineNode]] = []

        while queue:
            level_size = len(queue)
            level: list[_PipelineNode] = []
            for _ in range(level_size):
                name = queue.popleft()
                level.append(node_map[name])
                for child in dependents[name]:
                    in_degree[child] -= 1
                    if in_degree[child] == 0:
                        queue.append(child)
            level.sort(key=lambda n: position[n.agent.name])
            levels.append(level)

        if sum(len(lvl) for lvl in levels) != len(self._nodes):
            cycle_members = sorted(name for name, deg in in_degree.items() if deg > 0)
            raise PipelineError(
                "Cycle detected in pipeline dependency graph involving: "
                + ", ".join(cycle_members)
            )

        return levels

    def explain(self) -> str:
        """Describe the resolved DAG without running it or calling any LLM.

        Answers "why did my agents run in that order" — and, because it
        resolves the graph, fails on a cycle or an unknown dependency the same
        way :meth:`run` would. Cheap enough to assert on in a test.

        Returns:
            A multi-line description; print it or log it.

        Example::

            >>> print(pipe.explain())
            Pipeline: 3 agents, 2 levels, max 2 concurrent
            Level 0 (2 agents, run in parallel):
              researcher    role=Research Analyst
              fact_checker  role=Fact Checker
            Level 1 (1 agent):
              writer        role=Content Writer  after=[fact_checker, researcher]
        """
        levels = self._resolve_levels()
        widest = max((len(lvl) for lvl in levels), default=0)
        cap = self._max_concurrency or widest
        lines = [
            f"Pipeline: {len(self._nodes)} agents, {len(levels)} levels, "
            f"max {min(cap, widest) if widest else 0} concurrent"
        ]

        for index, level in enumerate(levels):
            count = len(level)
            suffix = ", run in parallel" if count > 1 else ""
            lines.append(f"Level {index} ({count} agent{'s' if count != 1 else ''}{suffix}):")
            width = max(len(n.agent.name) for n in level)
            for node in level:
                parts = [f"  {node.agent.name.ljust(width)}  role={node.agent.role}"]
                if node.depends_on:
                    parts.append(f"after=[{', '.join(sorted(node.depends_on))}]")
                if node.timeout is not None:
                    parts.append(f"timeout={node.timeout}s")
                if node.condition is not None:
                    parts.append("conditional (may be skipped at run time)")
                lines.append("  ".join(parts))

        return "\n".join(lines)

    def _new_scope(self, run_id: str, spent: float = 0.0) -> RunScope:
        """A run scope with this pipeline's budget. Refuses a budget that cannot be measured."""
        if self._budget_usd is None:
            return RunScope(run_id, approval_policy=self._approval_policy)
        # A duck-typed LLM without a model name reports its own cost; the per-level
        # check still enforces the ceiling on what it reports.
        model = getattr(self._llm, "model", None)
        if model is not None and not is_priced(model):
            raise unpriced_budget_error(model)
        return RunScope(run_id, budget=Budget(self._budget_usd, spent),
                        approval_policy=self._approval_policy)

    async def _execute_node(
        self,
        node: _PipelineNode,
        task: str,
        context: dict[str, Any],
        level_index: int,
        session_id: str,
    ) -> AgentResult:
        """Execute a single node with timeout and retry support."""
        agent = node.agent
        attempts = self._retry_failed_agents + 1

        for attempt in range(attempts):
            spend = Spend()
            try:
                with tracking(spend), using_effects(self._effects_for(agent.name)):
                    result = await self._attempt(node, task, context, session_id)
                result.level = level_index
                return result

            except PauseExecution:
                raise  # its spend travels in the pause state, on the resumed result
            except (AgentTimeoutError, EffectUncertainError):
                _discard(spend)
                raise  # not retriable: a timeout repeats, an uncertain effect needs a human
            except AgentError as exc:
                _discard(spend)
                stop = _budget_stop()
                if stop is not None:
                    raise stop from exc  # retrying cannot make a full budget fit
                if attempt < attempts - 1:
                    await asyncio.sleep(2 ** attempt)
                    continue
                raise
            except BaseException:
                _discard(spend)  # includes cancellation by a failing sibling
                raise

        # unreachable, but makes type-checkers happy
        raise AgentError(agent.name, "all retry attempts exhausted")

    def _effects_for(self, agent_name: str) -> EffectScope | None:
        """The effect scope for *agent_name* in the current run, if a ledger is set."""
        scope = current_scope()
        if self._effect_ledger is None or scope is None:
            return None
        return EffectScope(self._effect_ledger, scope.run_id, agent_name)

    async def _attempt(
        self, node: _PipelineNode, task: str, context: dict[str, Any], session_id: str
    ) -> AgentResult:
        """One execution of *node*, with its timeout."""
        agent = node.agent
        if isinstance(agent, AgentSpec):
            # Run-scoped state travels with the call — mutating a shared agent
            # instance would cross-contaminate concurrent pipeline runs.
            coro = agent.execute(
                task,
                context,
                self._llm,
                session_id=session_id,
                approval_policy=self._approval_policy,
            )
        else:
            coro = agent.execute(task, context, self._llm)
        if node.timeout is None:
            return await coro
        try:
            return await asyncio.wait_for(coro, timeout=node.timeout)
        except asyncio.TimeoutError:
            raise AgentTimeoutError(agent.name, node.timeout) from None

    async def _persist_pause_state(
        self, run: _Run, pauses: list[dict[str, Any]], settled: Collection[str]
    ) -> None:
        """Save what :meth:`resume` needs: the first pause, those queued behind it, and progress."""
        if self._memory is None:
            return
        first, *queued = pauses
        pipeline_state = json.dumps(
            {
                "task": run.task,
                "run_id": run.run_id,
                "session_id": run.session_id,
                "results": {k: v.model_dump() for k, v in run.results.items()},
                "context": run.context,
                "settled": sorted(settled),
                "paused_agent_name": first["agent_name"],
                "queued_pauses": queued,
                "discarded_spend": _discarded_state(),
            }
        )
        await self._memory.save_context(run.session_id, "__hitl_pipeline", pipeline_state)
        await self._memory.save_context(run.session_id, "__hitl_agent", json.dumps(first))

    def _check_budget(self, results: dict[str, AgentResult]) -> None:
        """Raise BudgetExceededError if accumulated cost passed ``budget_usd``."""
        if self._budget_usd is None:
            return
        stop = _budget_stop()
        if stop is not None:
            raise stop
        _, spent = _run_totals(results)
        if spent > self._budget_usd:
            raise BudgetExceededError(self._budget_usd, round(spent, 6))

    def _build_result(self, run: _Run, pause: PauseExecution | None = None) -> PipelineResult:
        """The result so far (``paused`` when *pause* is given)."""
        total_tokens, total_cost = _run_totals(run.results)
        return PipelineResult(
            unpriced_models=_unpriced_models_used(run.results),
            output=_last_output_of(run.results),
            results=run.results,
            total_tokens=total_tokens,
            total_cost=total_cost,
            total_duration=round(sum(r.duration for r in run.results.values()), 3),
            wall_time=round(time.perf_counter() - run.wall_start, 3),
            run_id=run.run_id,
            levels_executed=_levels_completed(run.results),
            agents_with_cache_hits=sum(1 for r in run.results.values() if r.cached),
            status="paused" if pause is not None else "completed",
            pause_info=(
                {
                    "agent_name": pause.agent_name,
                    "tool_name": pause.tool_name,
                    "tool_arguments": pause.tool_arguments,
                    "session_id": run.session_id,
                }
                if pause is not None
                else None
            ),
        )

    async def _drive(
        self,
        run: _Run,
        *,
        settled: Collection[str] = (),
        emitter: EventEmitter | None = None,
    ) -> PauseExecution | None:
        """Start agents as the schedule releases them, until the DAG is done.

        The single driver behind :meth:`run`, :meth:`resume`, and :meth:`stream`:
        conditions, dependency-scoped context, error/pause precedence, result
        recording, hooks/events, and budget enforcement live only here.
        ``run.context`` and ``run.results`` are filled in place.

        The first real failure cancels every agent still running: its output would be
        discarded, so finishing it only costs money. A
        :class:`~agentflow.hitl.PauseExecution` is control flow, not a failure. Nothing
        new starts, but running agents finish, because their results are persisted with
        the pause. If both happen the error wins: a lost pause triggers again on a
        re-run, a lost exception does not.

        Returns:
            The first pause that stopped the run (its state already persisted), or None
            when every agent settled.
        """
        eager = self._schedule == "eager"
        nodes = {n.agent.name: n for n in self._nodes}
        frontier = Frontier(
            [[n.agent.name for n in level] for level in run.levels],
            {name: node.depends_on for name, node in nodes.items()},
            settled=settled,
            eager=eager,
        )
        rank, level_of, ready = frontier.rank, frontier.level_of, frontier.ready
        # Per-run, not per-pipeline: two concurrent runs of the same Pipeline
        # (as serve() dispatches) each get their own budget of in-flight
        # agents rather than contending for one shared pool.
        semaphore = (
            asyncio.Semaphore(self._max_concurrency)
            if self._max_concurrency is not None
            else None
        )
        running: dict[asyncio.Task[AgentResult], str] = {}
        finished: asyncio.Queue[asyncio.Task[AgentResult]] = asyncio.Queue()
        pauses: list[tuple[int, PauseExecution]] = []

        try:
            while ready or running:
                while ready and not pauses:
                    name = ready.popleft()
                    node = nodes[name]
                    # Execution order, so prompts do not depend on who finished first.
                    deps = {
                        d: run.context[d]
                        for d in sorted(set(node.depends_on), key=rank.__getitem__)
                        if d in run.context
                    }
                    # Eager conditions see only declared dependencies: anything else in
                    # the context would be there or not depending on timing.
                    if node.condition is not None and not node.condition(
                        deps if eager else run.context
                    ):
                        if emitter is not None:
                            emitter.emit("agent_skipped", agent=name, level=level_of[name])
                        frontier.settle(name)
                        continue
                    self._report_start(node, level_of[name], emitter)
                    task = asyncio.ensure_future(
                        _with_limit(
                            semaphore,
                            functools.partial(
                                self._execute_node,
                                node, run.task, deps, level_of[name], run.session_id,
                            ),
                        )
                    )
                    running[task] = name
                    task.add_done_callback(finished.put_nowait)
                if not running:
                    break

                batch = [await finished.get()]
                while not finished.empty():
                    batch.append(finished.get_nowait())
                failure: tuple[str, BaseException] | None = None
                for task in sorted(batch, key=lambda t: rank[running[t]]):
                    name = running.pop(task)
                    error = (
                        AgentError(name, "was cancelled") if task.cancelled() else task.exception()
                    )
                    if error is None:
                        self._record(name, task.result(), run, emitter)
                        frontier.settle(name)
                    elif isinstance(error, PauseExecution):
                        pauses.append((rank[name], error))
                    elif failure is None:
                        failure = (name, error)
                if failure is not None:
                    if pauses:
                        _logger.warning(
                            "Discarding HITL pause from agent '%s': agent '%s' failed",
                            pauses[0][1].agent_name, failure[0],
                        )
                    self._report_error(*failure, emitter)
                    raise failure[1]
                if not pauses and (eager or not running):
                    self._check_budget(run.results)
        finally:
            if running:
                for task in running:
                    task.cancel()
                await asyncio.gather(*running, return_exceptions=True)
            # Results in execution order, whatever order they finished in.
            for name in rank:
                if name in run.results:
                    run.results[name] = run.results.pop(name)

        if not pauses:
            return None
        ordered = [pause for _, pause in sorted(pauses, key=lambda p: p[0])]
        await self._persist_pause_state(run, [p.as_dict() for p in ordered], frontier.settled)
        return ordered[0]

    def _report_start(
        self, node: _PipelineNode, level: int, emitter: EventEmitter | None
    ) -> None:
        if self._hooks is not None:
            safe_invoke(self._hooks, "on_agent_start", node.agent.name, level)
        if emitter is not None:
            emitter.emit(
                "agent_start", agent=node.agent.name, role=node.agent.role, level=level
            )

    def _report_error(
        self, name: str, error: BaseException, emitter: EventEmitter | None
    ) -> None:
        if self._hooks is not None:
            err = error if isinstance(error, Exception) else Exception(str(error))
            safe_invoke(self._hooks, "on_agent_error", name, err)
        if emitter is not None:
            emitter.emit("agent_error", agent=name, error=str(error))

    def _record(
        self, name: str, result: AgentResult, run: _Run, emitter: EventEmitter | None = None
    ) -> None:
        """Make a finished agent's result visible to its dependents, hooks and stream."""
        run.results[name] = result
        run.context[name] = result.data if result.data is not None else result.output
        if self._hooks is not None:
            safe_invoke(self._hooks, "on_agent_end", result)
        if emitter is not None:
            emitter.emit(
                "agent_complete",
                agent=name,
                tokens=result.tokens_used,
                duration=result.duration,
                cached=result.cached,
                level=result.level,
                output_preview=result.output[:200],
            )

    async def run(self, task: str) -> PipelineResult:
        """Execute the pipeline with parallel level execution.

        Args:
            task: The task string passed to each agent.

        Returns:
            PipelineResult with all agent results and pipeline metadata.
            When an HITL approval policy blocks a tool call the returned
            result has ``status="paused"`` and ``pause_info`` containing the
            details needed to later call :meth:`resume`.
        """
        wall_start = time.perf_counter()
        run = self._new_run(task, new_run_id(), wall_start)
        with run_scope(self._new_scope(run.run_id)):
            if self._hooks is not None:
                safe_invoke(self._hooks, "on_pipeline_start", task, run.run_id, len(self._nodes))
            return self._finish(run, await self._drive_or_attach_partial(run))

    def _new_run(self, task: str, run_id: str, wall_start: float) -> _Run:
        return _Run(
            task=task,
            run_id=run_id,
            session_id=self._session_id or run_id,
            levels=self._resolve_levels(),
            wall_start=wall_start,
        )

    async def _drive_or_attach_partial(
        self,
        run: _Run,
        *,
        settled: Collection[str] = (),
        emitter: EventEmitter | None = None,
    ) -> PauseExecution | None:
        try:
            return await self._drive(run, settled=settled, emitter=emitter)
        except BudgetExceededError as exc:
            # The completed agents have already been paid for; hand them back
            # rather than making the ceiling destroy what it was protecting.
            exc.partial_result = self._build_result(run)
            raise

    def _finish(self, run: _Run, pause: PauseExecution | None) -> PipelineResult:
        result = self._build_result(run, pause)
        if pause is None:
            result.levels_executed = len(run.levels)
            if self._hooks is not None:
                safe_invoke(self._hooks, "on_pipeline_end", result)
        return result

    async def resume(
        self, session_id: str, human_feedback: str, approved: bool
    ) -> PipelineResult:
        """Resume a pipeline paused by the HITL approval mechanism.

        Loads the saved pipeline and agent state from memory, applies the
        human decision (execute the pending tool or inject feedback), then
        continues executing the remaining DAG levels.

        Args:
            session_id: The session identifier returned in
                        ``PipelineResult.pause_info["session_id"]``.
            human_feedback: A message injected as a tool observation when
                            *approved* is ``False``, allowing the agent to
                            self-correct.
            approved: ``True`` to execute the pending tool call; ``False`` to
                      reject it and feed *human_feedback* to the agent.

        Returns:
            A ``PipelineResult`` with ``status="completed"`` and all agent
            outputs including the resumed agent and any downstream agents.

        Raises:
            PipelineError: If no memory backend is configured, no paused state
                           exists for the session, or the paused agent is
                           no longer part of the pipeline.
        """
        wall_start = time.perf_counter()
        if self._memory is None:
            raise PipelineError("Cannot resume without a memory backend configured")
        if session_id in self._resuming:
            # A double-clicked "Approve" must not run the approved tool twice.
            raise PipelineError(f"Session '{session_id}' is already being resumed")
        self._resuming.add(session_id)
        try:
            return await self._load_and_resume(session_id, human_feedback, approved, wall_start)
        finally:
            self._resuming.discard(session_id)

    async def _load_and_resume(
        self, session_id: str, human_feedback: str, approved: bool, wall_start: float
    ) -> PipelineResult:
        assert self._memory is not None  # checked by resume()
        ctx = await self._memory.load_context(session_id)
        pipeline_raw = ctx.get("__hitl_pipeline")
        agent_raw = ctx.get("__hitl_agent")

        if not pipeline_raw or not agent_raw:
            raise PipelineError(
                f"No paused state found for session '{session_id}'"
            )

        pipeline_state: dict[str, Any] = (
            json.loads(pipeline_raw) if isinstance(pipeline_raw, str) else pipeline_raw
        )
        pause_data: dict[str, Any] = (
            json.loads(agent_raw) if isinstance(agent_raw, str) else agent_raw
        )

        run = self._new_run(pipeline_state["task"], pipeline_state["run_id"], wall_start)
        run.session_id = session_id
        run.context = pipeline_state["context"]
        run.results = {n: AgentResult(**r) for n, r in pipeline_state["results"].items()}
        queued: list[dict[str, Any]] = pipeline_state.get("queued_pauses", [])

        discarded = pipeline_state.get("discarded_spend", (0.0, 0))
        spent_before = (
            discarded[0]
            + sum(r.cost for r in run.results.values())
            + sum(p["total_cost"] for p in (pause_data, *queued))
        )
        scope = self._new_scope(run.run_id, spent=spent_before)
        scope.discarded.add(*discarded)
        settled = _settled_before_pause(pipeline_state, run.levels)
        with run_scope(scope):
            decision = _Decision(approved, human_feedback)
            return await self._resume(run, decision, [pause_data, *queued], settled)

    async def _resume(
        self,
        run: _Run,
        decision: _Decision,
        pauses: list[dict[str, Any]],
        settled: set[str],
    ) -> PipelineResult:
        assert self._memory is not None  # checked by resume()
        pause_data, *queued = pauses
        paused_name: str = pause_data["agent_name"]

        # Locate the paused agent in the pipeline.
        node = next((n for n in self._nodes if n.agent.name == paused_name), None)
        if node is None or not hasattr(node.agent, "resume_execution"):
            raise PipelineError(
                f"Paused agent '{paused_name}' not found in pipeline or "
                "does not support resume_execution"
            )

        # Resume the agent with run-scoped state — never mutate the shared
        # instance (concurrent pipeline runs may share it).
        spend = Spend()
        try:
            with tracking(spend), using_effects(self._effects_for(paused_name)):
                result = await node.agent.resume_execution(
                    pause_data,
                    self._llm,
                    decision.approved,
                    decision.feedback,
                    session_id=run.session_id,
                    approval_policy=self._approval_policy,
                )
        except PauseExecution as again:
            # The same agent needs another decision. Persisting replaces the old state, so
            # the call just approved can never be approved a second time.
            await self._persist_pause_state(run, [again.as_dict(), *queued], settled)
            return self._finish(run, again)
        except BaseException as error:
            _discard(spend)
            self._report_error(paused_name, error, None)
            raise

        result.level = next(
            i for i, level in enumerate(run.levels) if node in level
        )
        self._record(paused_name, result, run)
        settled.add(paused_name)
        if queued:
            # Other agents paused alongside this one; each needs its own decision.
            await self._persist_pause_state(run, queued, settled)
            return self._finish(run, PauseExecution.from_dict(queued[0]))

        pause = await self._drive_or_attach_partial(run, settled=settled)
        if pause is None:
            await self._memory.delete_key(run.session_id, "__hitl_pipeline")
            await self._memory.delete_key(run.session_id, "__hitl_agent")
        return self._finish(run, pause)

    async def stream(self, task: str) -> AsyncGenerator[Event, None]:
        """Execute the pipeline and yield real-time events.

        Yields Event objects as agents start, complete, skip, or error.
        The final event has type "pipeline_complete", "pipeline_error",
        or "pipeline_paused" (when the HITL policy blocks a tool call).
        """
        emitter = EventEmitter()
        run = self._new_run(task, new_run_id(), time.perf_counter())

        async def _run() -> None:
            try:
                with run_scope(self._new_scope(run.run_id)):
                    pause = await self._drive_or_attach_partial(run, emitter=emitter)
                    result = self._build_result(run, pause)
                if pause is not None:
                    emitter.emit(
                        "pipeline_paused",
                        agent=pause.agent_name,
                        tool_name=pause.tool_name,
                        tool_arguments=pause.tool_arguments,
                        session_id=run.session_id,
                    )
                    return
                emitter.emit(
                    "pipeline_complete",
                    output=result.output,
                    total_tokens=result.total_tokens,
                    total_cost=result.total_cost,
                    total_duration=result.total_duration,
                    wall_time=result.wall_time,
                    agents_completed=len(result.results),
                    levels_executed=len(run.levels),
                    unpriced_models=result.unpriced_models,
                )
            except BudgetExceededError as e:
                partial = e.partial_result
                emitter.emit(
                    "pipeline_error",
                    error=str(e),
                    budget_usd=e.budget_usd,
                    spent_usd=e.spent_usd,
                    partial_result=partial.model_dump() if partial is not None else None,
                )
            except Exception as e:
                emitter.emit("pipeline_error", error=str(e))
            finally:
                emitter.done()

        run_task = asyncio.create_task(_run())

        try:
            async for event in emitter.stream():
                yield event
        finally:
            # Also reached when the consumer abandons the generator early —
            # don't leave the pipeline running in the background.
            if not run_task.done():
                run_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await run_task

    async def serve(
        self,
        trigger: BaseTrigger,
        max_concurrent: int = 5,
        on_result: Callable[[PipelineResult], Any] | None = None,
        on_error: Callable[[Exception, str], Any] | None = None,
    ) -> None:
        """Run the pipeline as a daemon consuming a continuous trigger stream.

        Continuously consumes ``(task_prompt, context_data)`` tuples from
        *trigger* and dispatches independent :meth:`run` invocations in the
        background via ``asyncio.create_task``.  The method runs forever
        until the trigger stream is exhausted or a ``CancelledError`` is
        received.

        A semaphore-based backpressure mechanism caps the number of
        concurrently executing pipeline runs to *max_concurrent*, preventing
        a spike of incoming messages from overwhelming the host.

        When a trigger yields a non-empty ``context_data`` dict, it is
        appended to the task prompt as a JSON block so the payload reaches
        the agents.

        Args:
            trigger: A :class:`~agentflow.triggers.BaseTrigger` that yields
                     ``(task_prompt, context_data)`` tuples.
            max_concurrent: Maximum number of pipeline runs allowed to execute
                            in parallel (default 5).
            on_result: Optional async/sync callback invoked with each
                       completed :class:`PipelineResult`.
            on_error: Optional async/sync callback invoked with
                      ``(exception, task_prompt)`` when a single pipeline
                      run fails.  If not provided errors are logged and
                      swallowed so the daemon keeps running.

        Example::

            pipe = Pipeline(llm=LLM(...))
            pipe.add(my_agent)
            await pipe.serve(
                MQTTTrigger(broker="localhost", topic="sensors/#"),
                max_concurrent=3,
                on_result=lambda r: print(f"Done: {r.run_id}"),
            )
        """
        sem = asyncio.Semaphore(max_concurrent)

        async def _run_one(task_prompt: str, context_data: dict[str, Any]) -> None:
            # Trigger payloads travel with the task — otherwise they'd be lost.
            if context_data:
                task_prompt = (
                    f"{task_prompt}\n\nContext data (JSON):\n{json.dumps(context_data)}"
                )
            try:
                result = await self.run(task_prompt)
                if on_result is not None:
                    maybe_coro = on_result(result)
                    if asyncio.iscoroutine(maybe_coro):
                        await maybe_coro
            except Exception as exc:
                if on_error is not None:
                    maybe_coro = on_error(exc, task_prompt)
                    if asyncio.iscoroutine(maybe_coro):
                        await maybe_coro
                else:
                    _logger.error(
                        "Pipeline daemon run failed for prompt %r: %s",
                        task_prompt[:200],
                        exc,
                    )

        tasks: set[asyncio.Task[None]] = set()

        def _run_done(task: asyncio.Task[None]) -> None:
            tasks.discard(task)
            sem.release()

        try:
            async for task_prompt, context_data in trigger.listen():
                # Taken before the task exists, so the trigger is not read while full.
                await sem.acquire()
                task = asyncio.create_task(_run_one(task_prompt, context_data))
                tasks.add(task)
                task.add_done_callback(_run_done)
        except asyncio.CancelledError:
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)
            raise

        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
