"""The code a visitor copies first has to work."""

from __future__ import annotations

import ast
import re
import runpy
from pathlib import Path

import pytest

import agentflow
from agentflow import cli
from agentflow.pricing import is_priced
from agentflow.testing import FakeLLM

ROOT = Path(__file__).parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")
PAGES = [ROOT / "README.md", *(ROOT / "docs").glob("*.md"), *(ROOT / "docs" / "guides").glob("*.md")]


def python_blocks(text):
    blocks = re.findall(r"^( *)```python\n(.*?)^ *```", text, re.M | re.S)
    return [re.sub(rf"^{indent}", "", code, flags=re.M) for indent, code in blocks]


def test_the_readme_program_runs_as_printed(tmp_path, monkeypatch, capsys):
    fake = FakeLLM(rules={"Editor": "Try it for a quarter.", "Analyst": "notes"}, model="gpt-6-luna")
    monkeypatch.setattr(agentflow, "LLM", lambda model: fake)
    script = tmp_path / "program.py"
    script.write_text(python_blocks(README)[0], encoding="utf-8")
    runpy.run_path(str(script))
    assert "Try it for a quarter." in capsys.readouterr().out


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.name)
def test_every_python_block_is_valid_python(page):
    for block in python_blocks(page.read_text(encoding="utf-8")):
        compile(block, page.name, "exec", flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)


def test_the_models_we_tell_people_to_use_have_a_price():
    text = README + (ROOT / "docs" / "getting-started.md").read_text(encoding="utf-8")
    cloud = set(re.findall(r'model="([^"]+)"', text)) - {"llama3.2"}
    assert cloud and all(is_priced(m) for m in cloud), f"a budget would refuse one of {cloud}"


def test_the_readme_lists_every_template_and_works_on_pypi():
    assert all(f"`{name}`" in README for name in cli.TEMPLATES)
    links = re.findall(r"\]\(([^)]+)\)", README)
    assert all(link.startswith("https://") for link in links), "PyPI does not resolve relative links"
    for link in links:
        path = re.match(r"https://github.com/KaramQ6/agentflow/(?:blob|tree)/main/(.+)", link)
        assert path is None or (ROOT / path[1]).exists(), f"broken link: {link}"
