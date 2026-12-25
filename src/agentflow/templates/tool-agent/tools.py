"""Your own tools. The type hints become the schema the model sees."""

from typing import Annotated

from pydantic import Field

from agentflow import tool

STOCK = {"LMP-01": 140, "LMP-02": 12, "CHR-07": 0}


@tool(effect="read")
def stock_level(sku: Annotated[str, Field(description="Product code, such as LMP-01")]) -> int:
    """How many units of a product are in the warehouse."""
    if sku not in STOCK:
        # The message goes back to the model, so say what would work.
        raise ValueError(f"unknown product {sku!r}; known products: {', '.join(STOCK)}")
    return STOCK[sku]
