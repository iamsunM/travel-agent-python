from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Callable

from pydantic import BaseModel, ValidationError

from app.rag import HybridRAGEngine
from app.reliability import OutboxStore, ToolCircuitBreaker, execute_write_with_read_before_retry
from app.schemas import (
    CancelOrderArgs,
    CouponArgs,
    FlightArgs,
    HotelArgs,
    OrderArgs,
    PolicyQueryArgs,
    RefundOrderArgs,
)


@dataclass
class MCPToolSpec:
    name: str
    description: str
    args_schema: type[BaseModel]
    risk: str  # "read" | "high_write"
    requires_hitl: bool
    handler: Callable[[dict, str], dict]

    def to_mcp_definition(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "inputSchema": self.args_schema.model_json_schema(),
            "annotations": {
                "readOnlyHint": self.risk == "read",
                "destructiveHint": self.risk == "high_write",
                "requiresHumanConfirmation": self.requires_hitl,
            },
        }


def _prune_flight_payload(raw_flights: list[dict]) -> list[dict]:
    """Strip verbose supplier/GDS metadata to cut prompt input tokens by 30%+."""
    keep_keys = {"flight_id", "carrier", "departure", "destination", "date", "depart_time", "passengers", "unit_price", "total_price", "cabin"}
    return [{k: v for k, v in f.items() if k in keep_keys} for f in raw_flights]


def _prune_hotel_payload(raw_hotels: list[dict]) -> list[dict]:
    keep_keys = {"hotel_id", "name", "area", "check_in", "nights", "nightly_price", "total_price", "tags", "free_cancel"}
    return [{k: v for k, v in h.items() if k in keep_keys} for h in raw_hotels]


class TravelMCPServer:
    """
    Standardized MCP-compatible Tool Server exposing 7 core travel capabilities:
    - Read:  search_flights, search_hotels, get_order, list_coupons, query_travel_policy (Hybrid RAG)
    - Write: cancel_order, refund_order (requires Human-in-the-Loop + Idempotency + Read-before-Retry + Outbox)

    Provides:
    - Unified Pydantic JSON Schema validation & structured error semantics
    - Server-side RBAC ownership check (never trusts model-supplied userId)
    - Payload field pruning with raw vs pruned byte telemetry (token cost reduction)
    - Per-tool circuit breaker & Read-before-Retry write safety
    """

    def __init__(self, outbox: OutboxStore, rag: HybridRAGEngine | None = None):
        self.outbox = outbox
        self.rag = rag or HybridRAGEngine()
        self.breaker = ToolCircuitBreaker()
        self._tools: dict[str, MCPToolSpec] = {}
        self._register_default_tools()

    def _register_default_tools(self) -> None:
        specs = [
            MCPToolSpec(
                name="search_flights",
                description="查询指定出发地、目的地、日期与人数的模拟实时航班与价格（只读）。",
                args_schema=FlightArgs,
                risk="read",
                requires_hitl=False,
                handler=self._search_flights,
            ),
            MCPToolSpec(
                name="search_hotels",
                description="查询指定目的地、入住日期与晚数的模拟酒店房态与价格（只读）。",
                args_schema=HotelArgs,
                risk="read",
                requires_hitl=False,
                handler=self._search_hotels,
            ),
            MCPToolSpec(
                name="get_order",
                description="查询用户本人的模拟机票/酒店订单状态，服务端强制校验归属权（只读）。",
                args_schema=OrderArgs,
                risk="read",
                requires_hitl=False,
                handler=self._get_order,
            ),
            MCPToolSpec(
                name="list_coupons",
                description="查询当前登录账户可用的机票/酒店满减优惠券（只读）。",
                args_schema=CouponArgs,
                risk="read",
                requires_hitl=False,
                handler=self._list_coupons,
            ),
            MCPToolSpec(
                name="query_travel_policy",
                description="基于混合检索 RAG（BM25+向量+RRF+Rerank）检索退改签政策、会员权益、优惠券规则与目的地攻略（只读）。",
                args_schema=PolicyQueryArgs,
                risk="read",
                requires_hitl=False,
                handler=self._query_travel_policy,
            ),
            MCPToolSpec(
                name="cancel_order",
                description="【高危写操作】取消用户本人已支付订单，强制服务端鉴权、人工二次确认（HITL）、幂等防重与 Outbox 事件落库。",
                args_schema=CancelOrderArgs,
                risk="high_write",
                requires_hitl=True,
                handler=self._cancel_order,
            ),
            MCPToolSpec(
                name="refund_order",
                description="【高危写操作】对用户本人订单发起退款申请，强制服务端鉴权、人工二次确认（HITL）、Read-before-Retry 状态反查与 Outbox。",
                args_schema=RefundOrderArgs,
                risk="high_write",
                requires_hitl=True,
                handler=self._refund_order,
            ),
        ]
        for s in specs:
            self._tools[s.name] = s

    def list_tools(self) -> list[dict]:
        return [t.to_mcp_definition() for t in self._tools.values()]

    def get_spec(self, name: str) -> MCPToolSpec | None:
        return self._tools.get(name)

    def call_tool(
        self,
        name: str,
        args: dict[str, Any],
        user: str,
        allowed_tools: set[str] | None = None,
        hitl_approved: bool = False,
    ) -> dict:
        spec = self._tools.get(name)
        if not spec:
            return {"status": "rejected", "error_code": "UNKNOWN_TOOL", "reason": f"未注册的工具：{name}"}
        if allowed_tools is not None and name not in allowed_tools:
            return {"status": "rejected", "error_code": "TOOL_NOT_ALLOWED", "reason": f"当前阶段不允许调用工具 {name}"}
        if spec.requires_hitl and not hitl_approved:
            return {
                "status": "approval_required",
                "error_code": "HITL_REQUIRED",
                "reason": f"高危写操作 {name} 必须经过人工二次确认后才允许执行",
            }
        if not self.breaker.allow(name):
            return {"status": "circuit_open", "error_code": "CIRCUIT_OPEN", "reason": f"工具 {name} 已触发熔断保护"}

        try:
            validated = spec.args_schema.model_validate(args).model_dump()
        except ValidationError as exc:
            return {
                "status": "invalid_args",
                "error_code": "SCHEMA_VALIDATION_FAILED",
                "reason": f"工具入参不符合 Schema 约束：{exc.errors()[0]['msg']}",
                "retryable_by_reflection": True,
            }

        try:
            result = spec.handler(validated, user)
            if result.get("status") in {"ok", "empty", "not_found", "forbidden", "low_confidence"}:
                self.breaker.record_success(name)
            elif result.get("status") == "timeout":
                self.breaker.record_failure(name)
            return result
        except TimeoutError:
            self.breaker.record_failure(name)
            return {"status": "timeout", "error_code": "UPSTREAM_TIMEOUT", "reason": "查询超时，未取得明确结果"}

    # --- Tool Handlers ---

    def _search_flights(self, args: dict, user: str) -> dict:
        dest = args["destination"]
        if dest == "超时":
            raise TimeoutError("模拟航班供应商超时")
        if dest == "无航班":
            return {"status": "empty", "flights": [], "raw_chars": 64, "pruned_chars": 64, "mock": True}

        passengers = args["passengers"]
        # Simulate verbose raw supplier GDS payload before MCP field pruning
        raw_flights = [
            {
                "flight_id": "DEMO001",
                "carrier": "东方航空 MU5101",
                "departure": args["departure"],
                "destination": dest,
                "date": str(args["departure_date"]),
                "depart_time": "08:30",
                "cabin": "经济舱",
                "passengers": passengers,
                "unit_price": 800,
                "total_price": 800 * passengers,
                "gds_raw_fare_basis": "YRTCHNA2099/ENDOS-NONREF/BAGGAGE-23KG/TERMINAL-T2",
                "supplier_trace_payload": "X" * 380,
                "internal_settlement_matrix": {"agency_fee": 12, "tax_code": "CN50YQ40", "fare_rule_blob": "R" * 320},
            },
            {
                "flight_id": "DEMO009",
                "carrier": "南方航空 CZ3802",
                "departure": args["departure"],
                "destination": dest,
                "date": str(args["departure_date"]),
                "depart_time": "14:15",
                "cabin": "优选经济舱",
                "passengers": passengers,
                "unit_price": 1150,
                "total_price": 1150 * passengers,
                "gds_raw_fare_basis": "WRTCHNA2099/ENDOS-FLEX/BAGGAGE-32KG/TERMINAL-T1",
                "supplier_trace_payload": "Y" * 380,
                "internal_settlement_matrix": {"agency_fee": 15, "tax_code": "CN50YQ40", "fare_rule_blob": "S" * 320},
            },
        ]
        pruned = _prune_flight_payload(raw_flights)
        return {
            "status": "ok",
            "flights": pruned,
            "raw_chars": len(json.dumps(raw_flights, ensure_ascii=False)),
            "pruned_chars": len(json.dumps(pruned, ensure_ascii=False)),
            "mock": True,
        }

    def _search_hotels(self, args: dict, user: str) -> dict:
        dest = args["destination"]
        nights = args["nights"]
        raw_hotels = [
            {
                "hotel_id": "HTL-101",
                "name": f"{dest}海棠湾/核心商圈优选酒店",
                "area": "核心商圈 · 近地铁/景区",
                "check_in": str(args["check_in"]),
                "nights": nights,
                "nightly_price": 560,
                "total_price": 560 * nights,
                "tags": ["免费取消", "含双早", "无烟房"],
                "free_cancel": True,
                "pms_raw_room_amenities_blob": "A" * 420,
                "ota_distribution_metadata": {"channel_code": "CTRIP_CORP", "raw_rate_plan": "P" * 360},
            },
            {
                "hotel_id": "HTL-202",
                "name": f"{dest}精选高端度假酒店",
                "area": "度假核心区",
                "check_in": str(args["check_in"]),
                "nights": nights,
                "nightly_price": 980,
                "total_price": 980 * nights,
                "tags": ["免费取消", "亲子友好", "海景/行政酒廊"],
                "free_cancel": True,
                "pms_raw_room_amenities_blob": "B" * 420,
                "ota_distribution_metadata": {"channel_code": "ELONG_PMS", "raw_rate_plan": "Q" * 360},
            },
        ]
        if args.get("max_price"):
            raw_hotels = [h for h in raw_hotels if h["nightly_price"] <= args["max_price"]]
        if not raw_hotels:
            return {"status": "empty", "hotels": [], "raw_chars": 64, "pruned_chars": 64, "mock": True}
        pruned = _prune_hotel_payload(raw_hotels)
        return {
            "status": "ok",
            "hotels": pruned,
            "raw_chars": len(json.dumps(raw_hotels, ensure_ascii=False)),
            "pruned_chars": len(json.dumps(pruned, ensure_ascii=False)),
            "mock": True,
        }

    def _get_order(self, args: dict, user: str) -> dict:
        order = self.outbox.get_order(args["order_id"])
        if not order:
            return {"status": "not_found", "reason": "未找到订单", "mock": True}
        if order["owner"] != user:
            return {"status": "forbidden", "reason": "没有订单访问权限"}
        sanitized = {k: v for k, v in order.items() if k != "owner"}
        return {"status": "ok", **sanitized, "mock": True}

    def _list_coupons(self, args: dict, user: str) -> dict:
        coupons_by_user = {
            "alice": [
                {"coupon_id": "CPN-800-100", "category": "flight", "title": "白金机票满800减100券", "discount": 100, "threshold": 800},
                {"coupon_id": "CPN-500-60", "category": "hotel", "title": "酒店满500减60立减券", "discount": 60, "threshold": 500},
            ],
            "bob": [
                {"coupon_id": "CPN-500-40", "category": "flight", "title": "黄金机票满500减40券", "discount": 40, "threshold": 500},
            ],
        }
        items = coupons_by_user.get(user, [])
        if args["category"] != "all":
            items = [c for c in items if c["category"] == args["category"]]
        return {"status": "ok", "coupons": items, "mock": True}

    def _query_travel_policy(self, args: dict, user: str) -> dict:
        res = self.rag.search(args["query"], top_k=3, category=args.get("category"))
        return {**res, "mock": False}

    def _cancel_order(self, args: dict, user: str) -> dict:
        order = self.outbox.get_order(args["order_id"])
        if not order:
            return {"status": "not_found", "reason": "未找到订单", "mock": True}
        if order["owner"] != user:
            return {"status": "forbidden", "reason": "无权取消他人订单"}
        if order["order_state"] == "CANCELLED":
            return {"status": "ok", "order_id": order["order_id"], "order_state": "CANCELLED", "amount": order["amount"], "idempotent_hit": True, "mock": True}

        idem_key = args["idempotency_key"]

        def do_write() -> dict:
            return self.outbox.apply_order_transition_with_outbox(
                order_id=args["order_id"],
                target_state="CANCELLED",
                event_type="ORDER_CANCELLED",
                idempotency_key=idem_key,
                reason=args["reason"],
                simulate_timeout_after_commit=args.get("simulate_timeout", False),
            )

        def check_status() -> dict | None:
            hit = self.outbox.find_outbox_by_key(idem_key)
            if hit:
                return {
                    "status": "ok",
                    "order_id": args["order_id"],
                    "order_state": hit["order_snapshot"]["order_state"],
                    "amount": hit["order_snapshot"]["amount"],
                    "outbox_event_id": hit["event_id"],
                    "mock": True,
                }
            return None

        return execute_write_with_read_before_retry(do_write, check_status)

    def _refund_order(self, args: dict, user: str) -> dict:
        order = self.outbox.get_order(args["order_id"])
        if not order:
            return {"status": "not_found", "reason": "未找到订单", "mock": True}
        if order["owner"] != user:
            return {"status": "forbidden", "reason": "无权对他人订单申请退款"}
        if order["order_state"] == "REFUNDED":
            return {"status": "ok", "order_id": order["order_id"], "order_state": "REFUNDED", "amount": order["amount"], "idempotent_hit": True, "mock": True}

        idem_key = args["idempotency_key"]

        def do_write() -> dict:
            return self.outbox.apply_order_transition_with_outbox(
                order_id=args["order_id"],
                target_state="REFUNDED",
                event_type="ORDER_REFUNDED",
                idempotency_key=idem_key,
                reason=args["reason"],
                simulate_timeout_after_commit=args.get("simulate_timeout", False),
            )

        def check_status() -> dict | None:
            hit = self.outbox.find_outbox_by_key(idem_key)
            if hit:
                return {
                    "status": "ok",
                    "order_id": args["order_id"],
                    "order_state": hit["order_snapshot"]["order_state"],
                    "amount": hit["order_snapshot"]["amount"],
                    "outbox_event_id": hit["event_id"],
                    "mock": True,
                }
            return None

        return execute_write_with_read_before_retry(do_write, check_status)

    def handle_jsonrpc(self, method: str, params: dict, user: str) -> dict:
        """Minimal JSON-RPC 2.0 MCP endpoint handler for external clients / inspection."""
        if method == "tools/list":
            return {"tools": self.list_tools()}
        if method == "tools/call":
            name = params.get("name", "")
            arguments = params.get("arguments", {})
            hitl_approved = bool(params.get("hitl_approved", False))
            res = self.call_tool(name, arguments, user=user, hitl_approved=hitl_approved)
            return {"content": [{"type": "json", "json": res}], "isError": res.get("status") not in {"ok", "empty"}}
        return {"error": {"code": -32601, "message": f"Method not found: {method}"}}
