"""Turn a folder of invoices, in any language, into validated JSON lines.

python app.py data invoices.jsonl
"""

import asyncio
import sys
from pathlib import Path

from schema import Invoice
from settings import llm_from_env

from agentflow import LLM, Agent, AgentFlowError, Pipeline

MAX_AT_ONCE = 4


@Agent(name="extract", role="Clerk who copies figures exactly", output_schema=Invoice, output_retries=2)
async def extract(task, context):
    return f"Extract this invoice. Copy names in the original language.\n\n{task}"


def build_pipeline(llm: LLM) -> Pipeline:
    return Pipeline(llm=llm).add(extract)


def pipe() -> Pipeline:
    return build_pipeline(llm_from_env())


async def extract_folder(pipeline: Pipeline, folder: Path) -> dict[str, Invoice | Exception]:
    """One result per file. A document that fails does not stop the others."""
    slots = asyncio.Semaphore(MAX_AT_ONCE)

    async def one(path: Path) -> Invoice | Exception:
        async with slots:
            try:
                result = await pipeline.run(path.read_text(encoding="utf-8"))
            except AgentFlowError as error:
                return error
            return Invoice.model_validate(result.results["extract"].data)

    paths = sorted(folder.glob("*.txt"))
    return dict(zip([p.name for p in paths], await asyncio.gather(*map(one, paths)), strict=True))


def main(folder: str, output: str) -> None:
    results = asyncio.run(extract_folder(pipe(), Path(folder)))
    good = {name: r for name, r in results.items() if isinstance(r, Invoice)}
    Path(output).write_text("".join(i.model_dump_json() + "\n" for i in good.values()), encoding="utf-8")
    print(f"{len(good)} of {len(results)} invoices written to {output}")
    for name in results.keys() - good.keys():
        print(f"failed: {name}: {results[name]}", file=sys.stderr)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(*sys.argv[1:])
