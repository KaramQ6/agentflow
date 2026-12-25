import app
import pytest
from app import build_pipeline

from agentflow import BudgetExceededError
from agentflow.testing import FakeLLM


@pytest.mark.parametrize("complete", [True, False])
async def test_the_second_look_happens_only_when_something_is_missing(complete):
    review = f'{{"complete": {str(complete).lower()}, "missing": ["cost"]}}'
    llm = FakeLLM(rules={"Writer": "brief", "fills gaps": "more", "Reviewer": review, "Researcher": "notes"})
    result = await build_pipeline(llm).run("q")
    assert result.output == "brief"
    assert ("second_look" in result.results) is not complete


async def test_a_call_that_could_pass_the_budget_is_not_sent(monkeypatch):
    monkeypatch.setattr(app, "BUDGET_USD", 0.000001)
    llm = FakeLLM(["never sent"])
    with pytest.raises(BudgetExceededError):
        await build_pipeline(llm).run("q")
    assert llm.requests == []
