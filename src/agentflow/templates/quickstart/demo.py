"""Run the pipeline offline. The replies are scripted; the scheduling and accounting are real."""

import asyncio

from app import build_pipeline

from agentflow.testing import FakeLLM

RULES = {
    r"Editor": "Adopt it for one team first. Fewer handoffs outweigh the risk, if on-call stays shared.",
    r"benefits": "1. Faster releases\n2. Clear ownership\n3. Fewer handoffs",
    r"risks": "1. On-call load\n2. Duplicate tooling\n3. Knowledge silos",
}


async def main() -> None:
    print("Demo mode: scripted replies, no model is called.\n")
    pipe = build_pipeline(FakeLLM(rules=RULES, latency=0.5))
    print(pipe.explain(), "\n")
    result = await pipe.run("letting each team deploy its own services")
    print(result.output, "\n")
    print(f"{len(result.results)} agents, each 0.5 s, finished in {result.wall_time:.1f} s")
    print(f"{result.total_tokens} tokens, ${result.total_cost:.6f} at gpt-4o-mini prices")


if __name__ == "__main__":
    asyncio.run(main())
