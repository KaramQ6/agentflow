"""What a valid invoice looks like. A reply that breaks a rule goes back to the model."""

import datetime
from decimal import Decimal

from pydantic import BaseModel, Field, model_validator


class Line(BaseModel):
    description: str
    quantity: Decimal
    amount: Decimal = Field(description="Total for this line, not the unit price")


class Invoice(BaseModel):
    number: str
    vendor: str
    date: datetime.date
    currency: str = Field(pattern="^[A-Z]{3}$", description="ISO 4217 code")
    lines: list[Line]
    total: Decimal

    @model_validator(mode="after")
    def lines_add_up(self) -> "Invoice":
        if (found := sum(line.amount for line in self.lines)) != self.total:
            raise ValueError(f"the lines add up to {found}, but the total is {self.total}")
        return self
