"""Run the brief offline, once in full and once with a budget that is too small."""

import asyncio

import app

from agentflow import BudgetExceededError
from agentflow.testing import FakeLLM

RULES = {
    r"Writer of": "Insulate first (18% less heating, paid back in 4 years) [insulation]. Add the night "
    "tariff (11% lower bills) [tariff]. Batteries take about 22 years to pay back [battery].",
    r"fills gaps": "6,400 / 290 a year = about 22 years.",
    r"Reviewer": '{"complete": false, "missing": ["payback time of the battery"]}',
    r"battery\.md": "Peak use -61%. Saves 290 a year. Costs 6,400.",
    r"tariff\.md": "Bills -11%, no hardware. 20% dropped out.",
    r"insulation\.md": "Heating -18%. Costs 900, paid back in ~4 years.",
}
QUESTION = "Which home energy measure should a council fund first?"


async def main() -> None:
    print("Demo mode: scripted replies, no model is called.\n")
    result = await app.build_pipeline(FakeLLM(rules=RULES, latency=0.2)).run(QUESTION)
    print(result.output)
    print(f"\n{len(result.results)} agents in {result.wall_time:.1f} s, ${result.total_cost:.6f}\n")

    # A call is sent only if the most it could cost still fits, so the limit is never passed.
    app.BUDGET_USD = 0.0425
    try:
        await app.build_pipeline(FakeLLM(rules=RULES, model="gpt-4o")).run(QUESTION)
        print("The small budget was enough.")
    except BudgetExceededError as stop:
        done = ", ".join(stop.partial_result.results)
        print(f"Again on gpt-4o, with a ${app.BUDGET_USD} limit: stopped at ${stop.spent_usd:.6f}.")
        print(f"Kept the work of: {done}")


if __name__ == "__main__":
    asyncio.run(main())
