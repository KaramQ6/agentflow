from app import build_pipeline

from agentflow.testing import FakeLLM, tool_call


async def test_a_wrong_product_code_goes_back_to_the_model():
    llm = FakeLLM([tool_call("stock_level", sku="nope"), "sorry"])
    result = await build_pipeline(llm).run("How many?")
    assert result.output == "sorry"
    assert "known products" in llm.requests[-1]["messages"][-1]["content"]
