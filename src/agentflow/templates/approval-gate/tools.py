"""One tool that only reads, and one that moves money."""

import json
from pathlib import Path

from agentflow import tool

STATE = Path(__file__).with_name(".state")
ORDERS = {"A-100": {"customer": "Lina", "paid": 80.0, "status": "arrived damaged"}}


@tool(effect="read")
def find_order(order_id: str) -> dict:
    """Look up an order."""
    if order_id not in ORDERS:
        raise ValueError(f"no order {order_id!r}")
    return ORDERS[order_id]


@tool(effect="write")
async def issue_refund(order_id: str, amount: float) -> str:
    """Pay money back to the customer."""
    if not 0 < amount <= ORDERS[order_id]["paid"]:
        raise ValueError("the refund must be positive and no more than was paid")
    STATE.mkdir(exist_ok=True)
    with (STATE / "refunds.jsonl").open("a", encoding="utf-8") as file:  # call your payment API here
        file.write(json.dumps({"order_id": order_id, "amount": amount}) + "\n")
    return f"refunded {amount:.2f} for {order_id}"
