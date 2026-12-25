"""One agent that decides for itself which tools to call, and in what order."""

from settings import llm_from_env
from tools import stock_level

from agentflow import LLM, Agent, Pipeline
from agentflow.toolkit import calculator, current_time


@Agent(
    name="assistant",
    role="Warehouse assistant who looks numbers up instead of guessing them",
    tools=[stock_level, calculator, current_time],
)
async def assistant(task, context):
    return task


def build_pipeline(llm: LLM) -> Pipeline:
    return Pipeline(llm=llm).add(assistant, timeout=120)


def pipe() -> Pipeline:
    return build_pipeline(llm_from_env())
