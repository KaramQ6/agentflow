"""Read several sources at once, check the notes for gaps, then write a brief.

The whole run stops before it can cost more than BUDGET_USD.
"""

from pathlib import Path

from pydantic import BaseModel
from settings import llm_from_env

from agentflow import LLM, Agent, Pipeline

DATA = Path(__file__).with_name("data")
BUDGET_USD = 0.25


class Review(BaseModel):
    complete: bool
    missing: list[str]


def reader(path: Path) -> Agent:
    @Agent(name=f"read_{path.stem}", role=f"Researcher taking notes on {path.name}")
    async def read(task, context):
        return f"Question: {task}\n\nNote every relevant fact and number in:\n\n{path.read_text('utf-8')}"

    return read


def notes(context: dict) -> str:
    return "\n\n".join(f"[{name}]\n{text}" for name, text in context.items() if name.startswith("read_"))


@Agent(name="critic", role="Reviewer who looks for gaps in evidence", output_schema=Review)
async def critic(task, context):
    return f"Question: {task}\n\nDo these notes answer it? List what is missing.\n\n{notes(context)}"


@Agent(name="second_look", role="Researcher who fills gaps")
async def second_look(task, context):
    sources = "\n\n".join(p.read_text("utf-8") for p in sorted(DATA.glob("*.md")))
    return f"Find only this, or say it is not there: {context['critic']['missing']}\n\n{sources}"


@Agent(name="writer", role="Writer of one-page briefs that cite their sources")
async def writer(task, context):
    extra = context.get("second_look", "none")
    return f"Question: {task}\n\nWrite the brief.\n\n{notes(context)}\n\nFollow-up:\n{extra}"


def build_pipeline(llm: LLM) -> Pipeline:
    pipe = Pipeline(llm=llm, budget_usd=BUDGET_USD, max_concurrency=8)
    readers = [reader(path) for path in sorted(DATA.glob("*.md"))]
    names = [r.name for r in readers]
    for r in readers:
        pipe.add(r)
    pipe.add(critic, depends_on=names)
    pipe.add(second_look, depends_on=["critic"], condition=lambda c: not c["critic"]["complete"])
    pipe.add(writer, depends_on=[*names, "second_look"])
    return pipe


def pipe() -> Pipeline:
    return build_pipeline(llm_from_env())
