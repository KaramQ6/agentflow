"""Replay recorded readings offline. No broker, no hardware, no model."""

import asyncio

from app import build_pipeline
from sensors import RECORDED, policy

from agentflow.testing import FakeLLM

RULES = {
    r"Dispatcher[\s\S]*P2": '{"severity": "high", "action": "Stop P2 and replace the bearing"}',
    r"Dispatcher[\s\S]*P4": '{"severity": "medium", "action": "Clean the P4 cooling fins today"}',
    r"Mechanic": "Worn bearing or blocked cooling.",
    r"Process engineer": "Line 2 stops within hours.",
}


async def main() -> None:
    print("Demo mode: recorded readings, scripted replies.\n")
    pipe = build_pipeline(FakeLLM(rules=RULES))
    for payload in RECORDED:
        if not policy.evaluate(payload):
            print(f"{payload['pump']}: no agents started")
            continue
        result = await pipe.run(policy.build_task_prompt(payload))
        order = result.results["dispatcher"].data
        print(f"{payload['pump']}: {order['severity'].upper()} - {order['action']}")


if __name__ == "__main__":
    asyncio.run(main())
