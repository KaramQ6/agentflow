"""A support agent that may look things up freely but needs a person to approve refunds."""

from pathlib import Path

from settings import llm_from_env
from store import FileMemory
from tools import STATE, find_order, issue_refund

from agentflow import LLM, Agent, ApprovalPolicy, Pipeline
from agentflow.effects import SqliteLedger


@Agent(name="support", role="Support agent", tools=[find_order, issue_refund])
async def support(task, context):
    return task


def build_pipeline(llm: LLM, state: Path = STATE) -> Pipeline:
    memory = FileMemory(state)
    return Pipeline(
        llm=llm,
        memory=memory,
        approval_policy=ApprovalPolicy(blocked_tools=["issue_refund"]),
        effect_ledger=SqliteLedger(state / "effects.db"),  # a retry never refunds twice
        retry_failed_agents=1,
    ).add(support)


def pipe() -> Pipeline:
    return build_pipeline(llm_from_env())
