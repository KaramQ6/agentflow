import pytest
from app import build_pipeline
from sensors import RECORDED, policy

from agentflow.testing import FakeLLM


def test_only_abnormal_valid_readings_start_a_run():
    assert [r["pump"] for r in RECORDED if policy.evaluate(r)] == ["P2", "P4"]


@pytest.mark.parametrize("payload", [{}, {"pump": "P9"}, {"temperature_c": 500}])
def test_malformed_readings_are_ignored(payload):
    assert not policy.evaluate(payload)


async def test_the_work_order_is_typed():
    llm = FakeLLM(rules={"Dispatcher": '{"severity": "low", "action": "watch"}', ".": "fine"})
    result = await build_pipeline(llm).run("Pump P1")
    assert result.results["dispatcher"].data == {"severity": "low", "action": "watch"}
