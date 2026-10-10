from datetime import date
from typing import Literal
from pydantic import BaseModel, Field, ConfigDict

class Conditions(BaseModel):
    model_config = ConfigDict(extra="forbid")
    departure: str | None = None
    destination: str | None = None
    departure_date: date | None = None
    passengers: int | None = Field(default=None, ge=1, le=9)
    budget: float | None = Field(default=None, gt=0)
    budget_scope: Literal["transport_total"] | None = None

class Extraction(BaseModel):
    model_config = ConfigDict(extra="forbid")
    intent: Literal["flight", "order"] = "flight"
    changes: Conditions = Field(default_factory=Conditions)
    order_id: str | None = None

class TurnRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    session_id: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,64}$")
    request_id: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,64}$")
    message: str = Field(min_length=1, max_length=2000)

class FlightArgs(BaseModel):
    departure: str = Field(min_length=1)
    destination: str = Field(min_length=1)
    departure_date: date
    passengers: int = Field(ge=1, le=9)

class OrderArgs(BaseModel):
    order_id: str = Field(pattern=r"^O[0-9]+$")
