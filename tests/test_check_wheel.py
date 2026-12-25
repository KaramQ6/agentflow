"""The release gate has to fail on the things it exists for."""

from __future__ import annotations

import importlib.util
import zipfile
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "check_wheel", Path(__file__).parents[1] / "scripts" / "check_wheel.py")
check_wheel = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check_wheel)


def build(tmp_path, extra=(), leave_out=()):
    source = tmp_path / "src"
    (source / "templates").mkdir(parents=True)
    for name in ("cli.py", "templates/env.example"):
        (source / name).write_text("x")
    wheel = tmp_path / "p-1-py3-none-any.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr("p-1.dist-info/METADATA", "Name: p")
        for name in ("cli.py", "templates/env.example"):
            if name not in leave_out:
                archive.writestr(f"agentflow/{name}", "x")
        for name, text in extra:
            archive.writestr(name, text)
    return check_wheel.problems(wheel, source)


def test_a_complete_wheel_passes(tmp_path):
    assert build(tmp_path) == []


def test_a_template_file_left_out_is_reported(tmp_path):
    assert build(tmp_path, leave_out=["templates/env.example"]) == [
        "missing: agentflow/templates/env.example"]


def test_local_files_and_secrets_are_reported(tmp_path):
    found = build(tmp_path, extra=[
        ("agentflow/templates/.env", "A=1"), ("notes/plan.md", ""), ("agentflow/k.py", "sk-" + "a" * 30)])
    assert found == ["looks like a secret: agentflow/k.py", "forbidden: agentflow/templates/.env",
                     "unexpected: notes/plan.md"]
