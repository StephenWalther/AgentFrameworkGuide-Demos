"""Small strict schemas for the agent's next step and proposed replacement."""

from typing import Literal
from pydantic import BaseModel, ConfigDict, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Proposal(StrictModel):
    order_id: str
    option_id: str
    sku: str
    item: str
    delivery_date: str
    shipping: str
    cost: int


class Decision(StrictModel):
    kind: Literal["answer", "clarify", "propose"]
    message: str
    order_id: str | None
    proposal: Proposal | None

    @model_validator(mode="after")
    def valid_next_step(self):
        if (self.kind == "propose") != (self.proposal is not None):
            raise ValueError("Only a proposal decision may include replacement details.")
        return self
