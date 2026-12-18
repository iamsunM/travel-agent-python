from __future__ import annotations

from datetime import date
from typing import Any, Literal
from pydantic import BaseModel, ConfigDict, Field


class Conditions(BaseModel):
    """Structured travel slot state preserved independently from raw chat history."""

    model_config = ConfigDict(extra="forbid")

    departure: str | None = None
    destination: str | None = None
    departure_date: date | None = None
    return_date: date | None = None
    nights: int | None = Field(default=None, ge=1, le=30)
    passengers: int | None = Field(default=None, ge=1, le=9)
    budget: float | None = Field(default=None, gt=0)
    budget_scope: Literal["transport_total", "hotel_per_night", "total"] | None = None
    hotel_preference: str | None = None


IntentType = Literal[
    "flight",
    "hotel",
    "trip_plan",
    "order_query",
    "order_cancel",
    "order_refund",
    "coupon_query",
    "policy_rag",
]


class Extraction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    intent: IntentType = "flight"
    changes: Conditions = Field(default_factory=Conditions)
    order_id: str | None = None
    policy_query: str | None = None
    user_preference_note: str | None = None
    simulate_write_timeout: bool = False


class PlanStep(BaseModel):
    model_config = ConfigDict(extra="forbid")

    step_id: str
    tool_name: str
    args: dict[str, Any]
    risk: Literal["read", "high_write"] = "read"
    reason: str = ""


class TurnRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    session_id: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,64}$")
    request_id: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,64}$")
    message: str = Field(min_length=1, max_length=2000)


class ApprovalDecisionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    approved: bool
    comment: str | None = Field(default=None, max_length=500)


class FlightArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    departure: str = Field(min_length=1)
    destination: str = Field(min_length=1)
    departure_date: date
    passengers: int = Field(ge=1, le=9)


class HotelArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    destination: str = Field(min_length=1)
    check_in: date
    nights: int = Field(default=1, ge=1, le=30)
    max_price: float | None = Field(default=None, gt=0)
    preference: str | None = None


class OrderArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    order_id: str = Field(pattern=r"^O[0-9]+$")


class CancelOrderArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    order_id: str = Field(pattern=r"^O[0-9]+$")
    reason: str = Field(default="用户主动申请取消", min_length=1, max_length=200)
    idempotency_key: str = Field(min_length=4, max_length=128)
    simulate_timeout: bool = False


class RefundOrderArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    order_id: str = Field(pattern=r"^O[0-9]+$")
    reason: str = Field(default="行程变更申请退款", min_length=1, max_length=200)
    idempotency_key: str = Field(min_length=4, max_length=128)
    simulate_timeout: bool = False


class CouponArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    category: Literal["flight", "hotel", "all"] = "all"


class PolicyQueryArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=2, max_length=500)
    category: str | None = None


class MCPJsonRpcRequest(BaseModel):
    jsonrpc: Literal["2.0"] = "2.0"
    id: str | int = 1
    method: Literal["tools/list", "tools/call"]
    params: dict[str, Any] = Field(default_factory=dict)
