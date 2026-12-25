from app import build_pipeline, extract_folder
from schema import Invoice

from agentflow.testing import FakeLLM

GOOD = (
    '{"number": "1", "vendor": "V", "date": "2026-01-02", "currency": "EUR", "total": "5",'
    ' "lines": [{"description": "x", "quantity": 1, "amount": "5"}]}'
)


async def test_a_document_that_never_validates_does_not_stop_the_others(tmp_path):
    (tmp_path / "a.txt").write_text("good one")
    (tmp_path / "b.txt").write_text("bad one")
    llm = FakeLLM(rules={"good one": GOOD, "bad one": GOOD.replace('"total": "5"', '"total": "9"')})
    results = await extract_folder(build_pipeline(llm), tmp_path)
    assert isinstance(results["a.txt"], Invoice)
    assert "add up to 5" in str(results["b.txt"])
