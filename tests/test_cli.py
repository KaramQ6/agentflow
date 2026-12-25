"""The command line, and every project template, exactly as a new user meets them."""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import agentflow
from agentflow import cli

SRC = Path(agentflow.__file__).parents[1]
APP = """
from agentflow import Agent, ApprovalPolicy, Hooks, InMemoryContext, Pipeline, tool
from agentflow.testing import FakeLLM, tool_call

@Agent(name="a", role="r")
async def agent(task, context):
    return task

@tool
def pay(n: int) -> str:
    return "paid"

@Agent(name="p", role="r", tools=[pay])
async def payer(task, context):
    return task

seen = []

class Mine(Hooks):
    def on_agent_end(self, result):
        seen.append(result.agent)

ready = Pipeline(llm=FakeLLM(["\\u2192 answer"]), hooks=Mine()).add(agent)
number = 7

def broken():
    raise RuntimeError("set the key first")

def failing():
    return Pipeline(llm=FakeLLM()).add(agent, depends_on=["ghost"])

def poor():
    pipe = Pipeline(llm=FakeLLM(["x" * 4000, "never"], model="gpt-4o"), budget_usd=0.045)
    return pipe.add(agent).add(payer, depends_on=["a"])

def gated():
    return Pipeline(llm=FakeLLM([tool_call("pay", n=1)]), memory=InMemoryContext(),
                    approval_policy=ApprovalPolicy(blocked_tools=["pay"])).add(payer)
"""


@pytest.fixture
def app(tmp_path, monkeypatch):
    (tmp_path / "cli_app.py").write_text(APP, encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "path", list(sys.path))
    sys.modules.pop("cli_app", None)
    yield
    sys.modules.pop("cli_app", None)


def test_run_prints_only_the_answer_on_stdout(app, capsys):
    assert cli.main(["run", "cli_app:ready", "hi"]) == cli.OK
    out, err = capsys.readouterr()
    assert out == "→ answer\n"
    assert "[start] a" in err and "[total]" in err
    assert sys.modules["cli_app"].seen == ["a"], "the pipeline's own hooks must still fire"


def test_run_reads_the_task_from_stdin_and_can_print_json(app, capsys, monkeypatch):
    monkeypatch.setattr(sys, "stdin", io.StringIO("from a pipe\n"))
    assert cli.main(["run", "cli_app:ready", "--json", "--quiet"]) == cli.OK
    out, err = capsys.readouterr()
    assert json.loads(out)["results"]["a"]["output"] == "→ answer"
    assert err == ""


@pytest.mark.parametrize(("target", "code", "message"), [
    ("cli_app", cli.USAGE, "module:name"),
    ("nowhere:x", cli.USAGE, "nowhere"),
    ("cli_app:missing", cli.USAGE, "missing"),
    ("cli_app:number", cli.USAGE, "is a int, not a Pipeline"),
    ("cli_app:broken", cli.USAGE, "set the key first"),
    ("cli_app:failing", cli.FAILED, "ghost"),
    ("cli_app:gated", cli.PAUSED, "waiting for approval: pay"),
    ("cli_app:poor", cli.OVER_BUDGET, "over budget"),
])
def test_each_outcome_has_its_own_exit_code_and_message(app, capsys, target, code, message):
    assert cli.main(["run", target, "hi"]) == code
    assert message in capsys.readouterr().err


def test_an_empty_task_is_refused(app, capsys):
    assert cli.main(["run", "cli_app:ready", ""]) == cli.USAGE


def test_explain_shows_the_graph_or_what_is_wrong_with_it(app, capsys):
    assert cli.main(["explain", "cli_app:ready"]) == cli.OK
    assert "Level 0" in capsys.readouterr().out
    assert cli.main(["explain", "cli_app:failing"]) == cli.FAILED


def test_doctor_names_keys_without_their_values(capsys, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-very-secret")
    monkeypatch.setenv("PYTHONPATH", "elsewhere")
    monkeypatch.setattr(cli.metadata, "packages_distributions",
                        lambda: {"agentflow": ["agentflow", "agentflowkit"]})
    assert cli.main(["doctor"]) == cli.FAILED
    out = capsys.readouterr().out
    assert "OPENAI_API_KEY" in out and "secret" not in out
    assert "2 problem(s)" in out


def test_doctor_is_quiet_on_a_clean_installation(capsys, monkeypatch):
    monkeypatch.delenv("PYTHONPATH", raising=False)
    monkeypatch.setattr(cli.metadata, "packages_distributions", lambda: {"agentflow": ["agentflowkit"]})
    assert cli.main(["doctor"]) == cli.OK
    assert capsys.readouterr().out.endswith("ok\n")


def test_new_refuses_to_write_into_a_used_folder(tmp_path, capsys):
    (tmp_path / "mine.txt").write_text("keep")
    assert cli.main(["new", "quickstart", str(tmp_path)]) == cli.USAGE
    assert [p.name for p in tmp_path.iterdir()] == ["mine.txt"]


def test_every_template_folder_is_listed(capsys):
    folders = {p.name for p in (SRC / "agentflow" / "templates").iterdir() if p.is_dir()}
    assert folders - {"_common"} == set(cli.TEMPLATES)
    assert cli.main(["templates"]) == cli.OK
    assert all(name in capsys.readouterr().out for name in ["iot-monitor"])


NO_NETWORK = """
import socket
real = socket.socket.connect
def connect(self, address):
    if isinstance(address, tuple) and address[0] not in ("127.0.0.1", "::1"):
        raise RuntimeError(f"a template tried to reach {address}")
    return real(self, address)
socket.socket.connect = connect
"""


@pytest.mark.parametrize("template", cli.TEMPLATES)
def test_a_new_project_runs_its_demo_and_tests_offline(template, tmp_path):
    project = tmp_path / "My Project"
    assert cli.main(["new", template, str(project)]) == cli.OK
    names = {p.name for p in project.iterdir()}
    assert {".env.example", ".gitignore", "pyproject.toml", "README.md", "app.py"} <= names
    assert 'name = "my-project"' in (project / "pyproject.toml").read_text()
    leftovers = [p for p in project.rglob("*") if p.is_file() and b"{{" in p.read_bytes() and p.suffix != ".py"]
    assert not leftovers, f"unfilled placeholders in {leftovers}"

    guard = tmp_path / "guard"
    guard.mkdir()
    (guard / "sitecustomize.py").write_text(NO_NETWORK)
    secrets = ("KEY", "TOKEN", "AGENTFLOW", "COV", "PYTEST", "PYTHONUTF8", "PYTHONIOENCODING")
    env = {k: v for k, v in os.environ.items() if not any(s in k.upper() for s in secrets)}
    env["PYTHONPATH"] = os.pathsep.join([str(guard), str(SRC)])
    commands = [["demo.py"], ["-m", "pytest", "-q", "-p", "no:cacheprovider"]]
    running = [subprocess.Popen([sys.executable, *c], cwd=project, env=env,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE) for c in commands]
    for command, process in zip(commands, running, strict=True):
        out, err = process.communicate(timeout=60)
        assert process.returncode == 0, f"{command}: {out.decode(errors='replace')}{err.decode(errors='replace')}"
        assert out.strip()


def test_the_real_model_path_explains_what_is_missing(tmp_path, monkeypatch, capsys):
    project = tmp_path / "p"
    cli.main(["new", "quickstart", str(project)])
    env = {k: v for k, v in os.environ.items() if not k.startswith("AGENTFLOW")}
    env["PYTHONPATH"] = str(SRC)
    command = [sys.executable, "-m", "agentflow", "explain", "app:pipe"]
    missing = subprocess.run(command, cwd=project, env=env, capture_output=True, text=True)
    assert missing.returncode == cli.USAGE and "AGENTFLOW_MODEL is not set" in missing.stderr
    (project / ".env").write_text("# note\nAGENTFLOW_MODEL='m'\nAGENTFLOW_BASE_URL=http://localhost:1/v1\nAGENTFLOW_PRICE=0,0\n")
    ready = subprocess.run(command, cwd=project, env=env, capture_output=True, text=True)
    assert ready.returncode == cli.OK and "3 agents" in ready.stdout, ready.stderr
