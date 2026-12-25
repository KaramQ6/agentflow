"""Triage an abnormal reading: two specialists at once, then one work order."""

from typing import Literal

from pydantic import BaseModel
from settings import llm_from_env

from agentflow import LLM, Agent, Pipeline


class WorkOrder(BaseModel):
    severity: Literal["low", "medium", "high"]
    action: str


@Agent(name="mechanic", role="Mechanic who reads vibration data")
async def mechanic(task, context):
    return f"Name the most likely mechanical cause. {task}"


@Agent(name="process", role="Process engineer who judges the effect on the plant")
async def process(task, context):
    return f"What happens to the plant if this continues? {task}"


@Agent(name="dispatcher", role="Dispatcher who writes one work order", output_schema=WorkOrder)
async def dispatcher(task, context):
    return f"{task}\n\nCause: {context['mechanic']}\n\nEffect: {context['process']}"


def build_pipeline(llm: LLM) -> Pipeline:
    pipe = Pipeline(llm=llm, retry_failed_agents=1)
    pipe.add(mechanic, timeout=30).add(process, timeout=30)
    pipe.add(dispatcher, depends_on=["mechanic", "process"], timeout=30)
    return pipe


def pipe() -> Pipeline:
    return build_pipeline(llm_from_env())
