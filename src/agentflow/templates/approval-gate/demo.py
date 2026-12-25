"""Pause, restart and approve, offline. The model is scripted; the gate and the files are real."""

import asyncio

from app import build_pipeline
from tools import STATE

from agentflow.testing import FakeLLM, tool_call


async def main() -> None:
    print("Demo mode: scripted model, no money moves.\n")
    first = FakeLLM([
        tool_call("find_order", order_id="A-100"),
        tool_call("issue_refund", order_id="A-100", amount=80),
    ])
    paused = await build_pipeline(first).run("Order A-100 arrived damaged, please refund it.")
    info = paused.pause_info
    print(f"Status: {paused.status}")
    print(f"Waiting for approval: {info['tool_name']}({info['tool_arguments']})\n")

    # A new pipeline stands in for a new process: everything it needs is on disk.
    second = FakeLLM(["The 80.00 refund for order A-100 is on its way."])
    done = await build_pipeline(second).resume(info["session_id"], "", approved=True)
    print(f"Status: {done.status}\n{done.output}")
    print("Last recorded refund:", (STATE / "refunds.jsonl").read_text("utf-8").splitlines()[-1])


if __name__ == "__main__":
    asyncio.run(main())
