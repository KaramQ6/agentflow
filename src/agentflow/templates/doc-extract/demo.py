"""Extract three invoices offline. One scripted reply is wrong, and validation catches it."""

import asyncio
import json
from pathlib import Path

from app import build_pipeline, extract_folder

from agentflow.testing import FakeLLM


def reply(number, vendor, date, currency, total, *lines):
    items = [{"description": d, "quantity": q, "amount": a} for d, q, a in lines]
    return json.dumps({"number": number, "vendor": vendor, "date": date, "currency": currency,
                       "lines": items, "total": total})


BERLIN = ("7731", "Werkstatt Krause GmbH", "2026-04-02", "EUR", "100.00")
RULES = {
    "2041": reply("2041", "مكتبة النور", "2026-03-14", "JOD", "40.000",
                  ("ورق طباعة A4", 10, "32.500"), ("أقلام حبر", 5, "7.500")),
    "7731": [
        reply(*BERLIN, ("Lampe Typ B", 2, "19.50"), ("Montage", 1, "61.00")),  # unit price: wrong
        reply(*BERLIN, ("Lampe Typ B", 2, "39.00"), ("Montage", 1, "61.00")),
    ],
    "10-58": reply("10-58", "Red Oak Coffee Co.", "2026-04-21", "USD", "80.00",
                   ("House blend, 5 lb", 3, "72.00"), ("Paper filters", 1, "8.00")),
}


async def main() -> None:
    print("Demo mode: scripted replies, real validation.\n")
    llm = FakeLLM(rules=RULES)
    results = await extract_folder(build_pipeline(llm), Path(__file__).with_name("data"))
    for name, invoice in results.items():
        print(f"{name:12} {invoice.date}  {invoice.total:>8} {invoice.currency}  {len(invoice.lines)} lines")
    print(f"\n{len(results)} documents took {len(llm.requests)} calls: in one reply the lines did not")
    print("add up to the total, so the error went back to the model and it corrected itself.")


if __name__ == "__main__":
    asyncio.run(main())
