"""Run the agent offline. The model's choices are scripted; the tools really run."""

import asyncio

from app import build_pipeline

from agentflow.testing import FakeLLM, tool_call, tool_calls

SCRIPT = [
    tool_calls(("stock_level", {"sku": "LMP-01"}), ("stock_level", {"sku": "LMP-2"})),
    tool_call("stock_level", sku="LMP-02"),  # it read the error and corrected the code
    tool_call("calculator", expression="(140 + 12) * 19.5"),
    "There are 152 lamps in stock, worth 2,964.00 at 19.50 each.",
]


async def main() -> None:
    print("Demo mode: scripted model, real tools.\n")
    result = await build_pipeline(FakeLLM(SCRIPT)).run("What are our lamps worth at 19.50 each?")
    for call in result.results["assistant"].metadata["tool_calls"]:
        print(f"{call['tool']}({call['arguments']}) -> {call['result']}")
    print("\n" + result.output)


if __name__ == "__main__":
    asyncio.run(main())
