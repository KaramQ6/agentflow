"""Two analysts work at the same time; a writer combines what they found."""

from settings import llm_from_env

from agentflow import LLM, Agent, Pipeline


@Agent(name="benefits", role="Analyst who finds the strongest benefits")
async def benefits(task, context):
    return f"List the three strongest benefits of: {task}"


@Agent(name="risks", role="Analyst who finds the most serious risks")
async def risks(task, context):
    return f"List the three most serious risks of: {task}"


@Agent(name="writer", role="Editor who writes short, balanced recommendations")
async def writer(task, context):
    return (
        f"Write a recommendation about: {task}\n\n"
        f"Benefits:\n{context['benefits']}\n\nRisks:\n{context['risks']}"
    )


def build_pipeline(llm: LLM) -> Pipeline:
    pipe = Pipeline(llm=llm)
    pipe.add(benefits).add(risks)
    pipe.add(writer, depends_on=["benefits", "risks"])
    return pipe


def pipe() -> Pipeline:
    return build_pipeline(llm_from_env())
