"""Fail if the wheel is missing a template file or holds anything it should not.

The companion of check_sdist.py: templates are plain data to the build backend, so
nothing else notices when one is left out, or when a local .env goes in.

Usage:
    python -m build
    python scripts/check_wheel.py [dist_dir]
"""

from __future__ import annotations

import re
import sys
import zipfile
from pathlib import Path

SOURCE = Path(__file__).parents[1] / "src" / "agentflow"
FORBIDDEN_NAME = re.compile(r"(^|/)(\.env|\.git|.*\.pyc|.*\.db|\.state)(/|$)")
SECRET = re.compile(rb"\b(sk-[\w-]{20,}|gsk_\w{20,}|pypi-[\w-]{20,}|ghp_\w{20,}|AIza[\w-]{30,})")


def problems(wheel: Path, source: Path = SOURCE) -> list[str]:
    """What is wrong with *wheel*, compared with the package source it was built from."""
    found = []
    with zipfile.ZipFile(wheel) as archive:
        names = set(archive.namelist())
        for name in sorted(names):
            top = name.split("/")[0]
            if top != "agentflow" and not top.endswith(".dist-info"):
                found.append(f"unexpected: {name}")
            if FORBIDDEN_NAME.search(name):
                found.append(f"forbidden: {name}")
            if SECRET.search(archive.read(name)):
                found.append(f"looks like a secret: {name}")
    expected = {
        f"agentflow/{p.relative_to(source).as_posix()}"
        for p in source.rglob("*")
        if p.is_file() and "__pycache__" not in p.parts
    }
    return found + [f"missing: {name}" for name in sorted(expected - names)]


def main(argv: list[str]) -> int:
    dist = Path(argv[1]) if len(argv) > 1 else Path("dist")
    wheels = sorted(dist.glob("*.whl"))
    if not wheels:
        print(f"error: no wheel found in {dist}/ - run `python -m build` first")
        return 1
    failed = False
    for wheel in wheels:
        for problem in problems(wheel):
            failed = True
            print(f"error: {wheel.name}: {problem}")
    if not failed:
        print(f"ok: {len(wheels)} wheel(s) checked")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
