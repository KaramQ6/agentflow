"""Command line: start a project from a template, run a pipeline, check the installation.

``run`` and ``explain`` import the module you name, so they execute its code.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib
import json
import os
import re
import sys
from collections.abc import Sequence
from importlib import metadata, resources, util
from pathlib import Path
from typing import TYPE_CHECKING

from . import __version__
from .exceptions import AgentFlowError, BudgetExceededError
from .observability import Hooks
from .pipeline import Pipeline
from .types import AgentResult, PipelineResult

if TYPE_CHECKING:
    from importlib.resources.abc import Traversable  # Python 3.11+

OK, FAILED, USAGE, PAUSED, OVER_BUDGET = range(5)

TEMPLATES = {
    "quickstart": "two analysts in parallel, then a writer",
    "tool-agent": "one agent that calls your Python functions",
    "research-brief": "many sources at once, a gap check, a hard budget",
    "approval-gate": "a refund that waits for a person and never runs twice",
    "doc-extract": "invoices in any language to validated JSON",
    "iot-monitor": "sensor stream, typed thresholds, triage agents, MQTT",
}
_RENAMED = {"env.example": ".env.example", "gitignore.tmpl": ".gitignore",
            "pyproject.toml.tmpl": "pyproject.toml"}
_KEY_VARIABLES = ("AGENTFLOW_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY",
                  "GROQ_API_KEY", "OPENROUTER_API_KEY", "DEEPSEEK_API_KEY", "MISTRAL_API_KEY")
_EXTRAS = {"docker": "docker", "mqtt": "aiomqtt", "otel": "opentelemetry", "redis": "redis",
           "mcp": "mcp"}


class UsageError(Exception):
    """The command cannot start; the message says what to change."""


def main(argv: Sequence[str] | None = None) -> int:
    """Run one command and return its exit code."""
    for stream in (sys.stdout, sys.stderr):  # a Windows pipe may not encode every character
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    args = _parser().parse_args(argv)
    try:
        code: int = args.command(args)
        return code
    except UsageError as e:
        print(f"error: {e}", file=sys.stderr)
        return USAGE


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="agentflowkit", description="Multi-agent pipelines.")
    parser.add_argument("--version", action="version", version=f"agentflowkit {__version__}")
    commands = parser.add_subparsers(required=True, metavar="COMMAND")

    commands.add_parser("templates", help="list the project templates").set_defaults(command=_templates)

    new = commands.add_parser("new", help="create a project from a template")
    new.add_argument("template", choices=TEMPLATES, metavar="TEMPLATE")
    new.add_argument("folder", nargs="?", type=Path, help="default: the template's name")
    new.set_defaults(command=_new)

    target_help = "module:name of a Pipeline, or of a function that returns one"
    run = commands.add_parser(
        "run", help="run a pipeline (imports and executes the module)",
        epilog="Exit codes: 0 done, 1 failed, 2 wrong usage, 3 paused for approval, 4 over budget.",
    )
    run.add_argument("target", help=target_help)
    run.add_argument("task", nargs="?", help="default: read it from standard input")
    run.add_argument("--json", action="store_true", help="print the whole result as JSON")
    run.add_argument("--quiet", action="store_true", help="no progress on standard error")
    run.set_defaults(command=_run)

    explain = commands.add_parser("explain", help="show what would run, without calling a model")
    explain.add_argument("target", help=target_help)
    explain.set_defaults(command=_explain)

    commands.add_parser("doctor", help="check the installation").set_defaults(command=_doctor)
    return parser


# ── templates, new ────────────────────────────────────────────────────────────


def _templates(args: argparse.Namespace) -> int:
    for name, summary in TEMPLATES.items():
        print(f"{name:16} {summary}")
    print("\nCreate one: agentflowkit new quickstart")
    return OK


def _new(args: argparse.Namespace) -> int:
    folder: Path = args.folder or Path(args.template)
    if folder.exists() and (not folder.is_dir() or any(folder.iterdir())):
        raise UsageError(f"{folder} already exists and is not empty")
    name = re.sub(r"[^a-z0-9]+", "-", folder.resolve().name.lower()).strip("-") or args.template
    source = resources.files("agentflow") / "templates"
    for part in ("_common", args.template):
        _copy(source / part, folder, name)
    print(f"Created {folder}\n\nNext:\n  cd {folder}\n  python demo.py")
    return OK


def _copy(source: Traversable, destination: Path, project_name: str) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    for entry in source.iterdir():
        if entry.name == "__pycache__":  # installers may compile the templates in place
            continue
        target = destination / _RENAMED.get(entry.name, entry.name)
        if entry.is_dir():
            _copy(entry, target, project_name)
        else:
            text = entry.read_text(encoding="utf-8").replace("{{project_name}}", project_name)
            target.write_bytes(text.encode("utf-8"))  # bytes: no newline translation


# ── run, explain ──────────────────────────────────────────────────────────────


def _load(target: str) -> Pipeline:
    module_name, separator, attribute = target.partition(":")
    if not (module_name and separator and attribute):
        raise UsageError(f"expected module:name, such as app:pipe, not {target!r}")
    sys.path.insert(0, os.getcwd())
    try:
        found = getattr(importlib.import_module(module_name), attribute)
        pipeline = found if isinstance(found, Pipeline) or not callable(found) else found()
    except Exception as e:
        raise UsageError(f"cannot load {target}: {type(e).__name__}: {e}") from e
    if not isinstance(pipeline, Pipeline):
        raise UsageError(f"{target} is a {type(pipeline).__name__}, not a Pipeline")
    return pipeline


class _Progress(Hooks):
    """Reports each agent on standard error, then calls the pipeline's own hooks."""

    def __init__(self, inner: Hooks | None):
        self._inner = inner or Hooks()

    def on_pipeline_start(self, task: str, run_id: str, agent_count: int) -> None:
        self._inner.on_pipeline_start(task, run_id, agent_count)

    def on_agent_start(self, agent: str, level: int) -> None:
        print(f"[start] {agent}", file=sys.stderr)
        self._inner.on_agent_start(agent, level)

    def on_agent_end(self, result: AgentResult) -> None:
        print(f"[done]  {result.agent} {result.duration:.1f}s ${result.cost:.6f}", file=sys.stderr)
        self._inner.on_agent_end(result)

    def on_agent_error(self, agent: str, error: Exception) -> None:
        print(f"[error] {agent}: {error}", file=sys.stderr)
        self._inner.on_agent_error(agent, error)

    def on_pipeline_end(self, result: PipelineResult) -> None:
        self._inner.on_pipeline_end(result)


def _run(args: argparse.Namespace) -> int:
    pipeline = _load(args.target)
    task = args.task if args.task is not None else sys.stdin.read().strip()
    if not task:
        raise UsageError("the task is empty")
    if not args.quiet:
        pipeline._hooks = _Progress(pipeline._hooks)
    try:
        result = asyncio.run(pipeline.run(task))
    except BudgetExceededError as e:
        print(f"over budget: {e}", file=sys.stderr)
        if e.partial_result is not None:
            _print_result(e.partial_result, args)
        return OVER_BUDGET
    except AgentFlowError as e:
        print(f"failed: {e}", file=sys.stderr)
        return FAILED
    _print_result(result, args)
    if result.status == "paused" and result.pause_info:
        info = result.pause_info
        print(f"waiting for approval: {info['tool_name']}({info['tool_arguments']})\n"
              f"session: {info['session_id']}", file=sys.stderr)
        return PAUSED
    return OK


def _print_result(result: PipelineResult, args: argparse.Namespace) -> None:
    if args.json:
        print(result.model_dump_json())
    elif result.output:
        print(result.output)
    if not args.quiet:
        unpriced = f" (no price for {', '.join(result.unpriced_models)})" if result.unpriced_models else ""
        print(f"[total] {result.wall_time:.1f}s, {result.total_tokens} tokens, "
              f"${result.total_cost:.6f}{unpriced}", file=sys.stderr)


def _explain(args: argparse.Namespace) -> int:
    pipeline = _load(args.target)
    try:
        print(pipeline.explain())
    except AgentFlowError as e:
        print(f"failed: {e}", file=sys.stderr)
        return FAILED
    return OK


# ── doctor ────────────────────────────────────────────────────────────────────


def _doctor(args: argparse.Namespace) -> int:
    """Print what matters for a bug report. Key variables by name only, never their value."""
    print(f"python       {sys.version.split()[0]} on {sys.platform}\nagentflowkit {__version__}")
    for package in ("openai", "pydantic"):
        print(f"{package:12} {metadata.version(package)}")
    installed = [extra for extra, module in _EXTRAS.items() if util.find_spec(module)]
    print(f"extras       {', '.join(installed) or 'none'}")
    print(f"keys set     {', '.join(k for k in _KEY_VARIABLES if os.environ.get(k)) or 'none'}")

    problems = []
    owners = set(metadata.packages_distributions().get("agentflow", ())) - {"agentflowkit"}
    if owners:
        problems.append(f"{', '.join(sorted(owners))} also installs a package named 'agentflow' and "
                        "overwrites this one. Uninstall both, then install agentflowkit again.")
    if os.environ.get("PYTHONPATH"):
        problems.append("PYTHONPATH is set, so packages from outside this environment may be "
                        f"imported first: {json.dumps(os.environ['PYTHONPATH'])}")
    for problem in problems:
        print(f"problem: {problem}")
    print("ok" if not problems else f"{len(problems)} problem(s)")
    return FAILED if problems else OK
