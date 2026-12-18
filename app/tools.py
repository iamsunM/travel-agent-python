from __future__ import annotations

"""
Compatibility exports & LangChain tool bindings.
Core tool execution, RBAC, field pruning, circuit breaker, and Read-before-Retry live in `app/mcp_server.py`.
"""

from langchain_core.tools import tool
from app.schemas import (
    CancelOrderArgs,
    CouponArgs,
    FlightArgs,
    HotelArgs,
    OrderArgs,
    PolicyQueryArgs,
    RefundOrderArgs,
)


@tool(args_schema=FlightArgs)
def search_flights(departure: str, destination: str, departure_date, passengers: int) -> dict:
    """查询指定出发地、目的地、日期与人数的模拟实时航班。"""
    return {"tool": "search_flights"}


@tool(args_schema=HotelArgs)
def search_hotels(destination: str, check_in, nights: int = 1, max_price: float | None = None, preference: str | None = None) -> dict:
    """查询指定目的地、入住日期与晚数的模拟酒店房态与价格。"""
    return {"tool": "search_hotels"}


@tool(args_schema=OrderArgs)
def get_order(order_id: str) -> dict:
    """读取用户本人的模拟订单状态（服务端强制校验订单归属权）。"""
    return {"tool": "get_order"}


@tool(args_schema=CouponArgs)
def list_coupons(category: str = "all") -> dict:
    """查询当前用户可用的机票或酒店满减优惠券。"""
    return {"tool": "list_coupons"}


@tool(args_schema=PolicyQueryArgs)
def query_travel_policy(query: str, category: str | None = None) -> dict:
    """检索退改签政策、会员权益、优惠券规则与目的地静态攻略（Hybrid RAG）。"""
    return {"tool": "query_travel_policy"}


@tool(args_schema=CancelOrderArgs)
def cancel_order(order_id: str, reason: str, idempotency_key: str, simulate_timeout: bool = False) -> dict:
    """【高危写操作】取消本人订单（需人工二次确认 HITL + 幂等键）。"""
    return {"tool": "cancel_order"}


@tool(args_schema=RefundOrderArgs)
def refund_order(order_id: str, reason: str, idempotency_key: str, simulate_timeout: bool = False) -> dict:
    """【高危写操作】申请订单退款（需人工二次确认 HITL + 幂等键 + Read-before-Retry）。"""
    return {"tool": "refund_order"}


TOOLS = [
    search_flights,
    search_hotels,
    get_order,
    list_coupons,
    query_travel_policy,
    cancel_order,
    refund_order,
]
