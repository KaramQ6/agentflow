from app import build_pipeline

from agentflow.testing import FakeLLM


async def test_the_writer_sees_both_analyses():
    llm = FakeLLM(rules={"Editor": "done", "benefits": "cheap", "risks": "slow"})
    result = await build_pipeline(llm).run("a plan")
    prompt = llm.requests[-1]["messages"][-1]["content"]
    assert result.output == "done"
    assert "cheap" in prompt and "slow" in prompt
