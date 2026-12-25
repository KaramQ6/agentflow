import pytest
import tools
from app import build_pipeline

from agentflow.testing import FakeLLM, tool_call


@pytest.mark.parametrize(("approved", "refunds"), [(True, 1), (False, 0)])
async def test_money_moves_only_after_approval(tmp_path, monkeypatch, approved, refunds):
    monkeypatch.setattr(tools, "STATE", tmp_path)
    log = tmp_path / "refunds.jsonl"
    asks = FakeLLM([tool_call("issue_refund", order_id="A-100", amount=80)])
    paused = await build_pipeline(asks, tmp_path).run("Refund A-100")
    assert paused.status == "paused" and not log.exists()

    after = build_pipeline(FakeLLM(["done"]), tmp_path)
    result = await after.resume(paused.pause_info["session_id"], "no", approved=approved)
    assert result.output == "done"
    assert len(log.read_text().splitlines() if log.exists() else []) == refunds
