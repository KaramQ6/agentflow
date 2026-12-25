"""Which model to use, read from the environment or from a .env file next to this one."""

import os
from pathlib import Path

from agentflow import LLM, register_price


def load_env() -> None:
    """Read KEY=VALUE lines. Variables that are already set win."""
    path = Path(__file__).with_name(".env")
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        key, separator, value = line.partition("=")
        if separator and not key.lstrip().startswith("#"):
            os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


def llm_from_env() -> LLM:
    load_env()
    model = os.environ.get("AGENTFLOW_MODEL")
    if not model:
        raise RuntimeError(
            "AGENTFLOW_MODEL is not set. Copy .env.example to .env and fill it in, "
            "or run 'python demo.py', which needs no model."
        )
    if price := os.environ.get("AGENTFLOW_PRICE"):
        prompt, completion = price.split(",")
        register_price(model, float(prompt), float(completion))
    base_url = os.environ.get("AGENTFLOW_BASE_URL") or None
    api_key = os.environ.get("AGENTFLOW_API_KEY") or ("not-needed" if base_url else None)
    return LLM(model=model, base_url=base_url, api_key=api_key)
