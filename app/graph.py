from __future__ import annotations

import uuid
from datetime import date
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import ValidationError

from app.mcp_server import TravelMCPServer
from app.model import route_model_tier
from app.schemas import Conditions


class State(TypedDict, total=False):
    user: str
    session_id: str
    request_id: str
    message: str
    conditions: dict
    intent: str
    model_tier: str
    order_id: str | None
    policy_query: str | None
    user_preference_note: str | None
    simulate_write_timeout: bool
    user_profile: dict
    short_term_summary: str
    version: int
    stage: str
    missing: list[str]
    plan: list[dict]
    step_results: list[dict]
    result: dict
    pending_approval: dict | None
    raw_tool_chars: int
    pruned_tool_chars: int
    answer: str
    trace: list[dict]


def _allowed_tools_for_intent(intent: str) -> set[str]:
    return {
        "flight": {"search_flights"},
        "hotel": {"search_hotels"},
        "trip_plan": {"search_flights", "search_hotels", "list_coupons", "query_travel_policy"},
        "order_query": {"get_order"},
        "order_cancel": {"cancel_order"},
        "order_refund": {"refund_order"},
        "coupon_query": {"list_coupons"},
        "policy_rag": {"query_travel_policy"},
    }.get(intent, {"search_flights"})


def build_graph(model, saver, mcp_server: TravelMCPServer):
    """
    Production-pattern LangGraph Plan-Execute StateGraph:
    extract -> validate -> (clarify | plan -> query/execute -> answer)
    Includes:
    - Tiered model routing (light vs strong)
    - Deterministic Pydantic validation & parameter anti-tampering
    - Multi-step Plan-Execute over standardized MCP Tools
    - Failure reflection & retry on invalid tool args
    - Pre-approval RBAC guard + Human-in-the-Loop (HITL) pause for high-risk write ops
    """

    def extract(s: State):
        try:
            parsed = model.extract(s["message"], s.get("conditions", {}), s.get("user_profile"))
            old = s.get("conditions", {})
            changes = parsed.changes.model_dump(mode="json", exclude_none=True)
            merged = Conditions.model_validate({**old, **changes}).model_dump(mode="json", exclude_none=True)
            tier = route_model_tier(parsed.intent)
            return {
                "conditions": merged,
                "intent": parsed.intent,
                "model_tier": tier,
                "order_id": parsed.order_id,
                "policy_query": parsed.policy_query,
                "user_preference_note": parsed.user_preference_note,
                "simulate_write_timeout": parsed.simulate_write_timeout,
                "version": s.get("version", 0) + (merged != old),
                "stage": "EXTRACTED",
                "pending_approval": None,
                "step_results": [],
                "raw_tool_chars": 0,
                "pruned_tool_chars": 0,
                "trace": [
                    {
                        "node": "extract",
                        "intent": parsed.intent,
                        "model_tier": tier,
                        "changes": changes,
                        "conditions": merged,
                    }
                ],
            }
        except (ValidationError, ValueError):
            return {
                "stage": "INVALID",
                "answer": "参数不合法，请检查日期、人数、晚数或预算金额。",
                "trace": [{"node": "extract", "error": "validation_failed"}],
            }

    def validate(s: State):
        intent = s["intent"]
        cond = s.get("conditions", {})
        missing: list[str] = []

        if intent in {"order_query", "order_cancel", "order_refund"}:
            if not s.get("order_id"):
                missing = ["order_id"]
        elif intent in {"flight", "trip_plan"}:
            missing = [k for k in ["departure", "destination", "departure_date", "passengers"] if not cond.get(k)]
        elif intent == "hotel":
            missing = [k for k in ["destination", "departure_date"] if not cond.get(k)]

        if not missing and intent in {"flight", "hotel", "trip_plan"} and cond.get("departure_date"):
            if date.fromisoformat(cond["departure_date"]) < date.today():
                return {
                    "stage": "INVALID",
                    "answer": "出发/入住日期不能早于今天。",
                    "trace": s["trace"] + [{"node": "validate", "error": "past_date"}],
                }

        return {
            "missing": missing,
            "stage": "CLARIFY" if missing else "READY",
            "trace": s["trace"] + [{"node": "validate", "missing": missing, "stage": "CLARIFY" if missing else "READY"}],
        }

    def clarify(s: State):
        labels = {
            "departure": "出发地",
            "destination": "目的地",
            "departure_date": "明确日期YYYY-MM-DD",
            "passengers": "人数",
            "order_id": "订单号（如O100）",
        }
        return {
            "answer": "请补充：" + "、".join(labels[k] for k in s["missing"]),
            "trace": s["trace"] + [{"node": "clarify", "missing": s["missing"]}],
        }

    def plan(s: State):
        steps = model.plan(s["intent"], s)
        plan_dicts = [st.model_dump() for st in steps]
        return {
            "plan": plan_dicts,
            "stage": "PLANNED",
            "trace": s["trace"] + [
                {
                    "node": "plan",
                    "model_tier": s.get("model_tier", "light"),
                    "steps": [{"step_id": p["step_id"], "tool": p["tool_name"], "risk": p["risk"], "reason": p["reason"]} for p in plan_dicts],
                }
            ],
        }

    def query(s: State):
        intent = s["intent"]
        allowed = _allowed_tools_for_intent(intent)
        steps = s.get("plan", [])
        step_results: list[dict] = []
        trace_entries: list[dict] = []
        raw_total = 0
        pruned_total = 0
        primary_result: dict = {"status": "empty"}
        pending_approval: dict | None = None

        for step in steps:
            tool_name = step["tool_name"]
            expected_args = step["args"]

            # Parameter anti-tampering check for single-step read queries via model.select hook
            if len(steps) == 1 and intent in {"flight", "order_query"}:
                selected_name, proposed_args = model.select(intent, expected_args)
                if selected_name != tool_name or proposed_args != expected_args:
                    res = {"status": "rejected", "reason": "工具参数偏离已确认条件"}
                    primary_result = res
                    step_results.append({"step_id": step["step_id"], "tool": selected_name, "args": proposed_args, "result": res})
                    trace_entries.append({"node": "query", "tool": selected_name, "args": proposed_args, "result": res, "version": s.get("version", 0)})
                    break

            spec = mcp_server.get_spec(tool_name)
            # High-risk write guardrail: enforce RBAC BEFORE pausing for Human-in-the-Loop confirmation
            if spec and spec.requires_hitl:
                order = mcp_server.outbox.get_order(expected_args.get("order_id", ""))
                if not order:
                    res = {"status": "not_found", "reason": "未找到订单"}
                    primary_result = res
                    step_results.append({"step_id": step["step_id"], "tool": tool_name, "args": expected_args, "result": res})
                    trace_entries.append({"node": "query", "tool": tool_name, "args": expected_args, "result": res})
                    break
                if order["owner"] != s["user"]:
                    res = {"status": "forbidden", "reason": "无权操作他人订单（服务端RBAC拦截）"}
                    primary_result = res
                    step_results.append({"step_id": step["step_id"], "tool": tool_name, "args": expected_args, "result": res})
                    trace_entries.append({"node": "query", "guard": "rbac_blocked", "tool": tool_name, "result": res})
                    break

                approval_id = "APR-" + uuid.uuid4().hex[:8].upper()
                pending_approval = {
                    "approval_id": approval_id,
                    "user": s["user"],
                    "session_id": s.get("session_id", ""),
                    "tool_name": tool_name,
                    "action_label": "取消订单" if tool_name == "cancel_order" else "订单退款",
                    "order_id": order["order_id"],
                    "order_summary": order["summary"],
                    "current_state": order["order_state"],
                    "amount": order["amount"],
                    "args": expected_args,
                    "status": "PENDING",
                }
                res = {"status": "approval_required", "pending_approval": pending_approval}
                primary_result = res
                step_results.append({"step_id": step["step_id"], "tool": tool_name, "args": expected_args, "result": res})
                trace_entries.append({"node": "hitl_guard", "tool": tool_name, "approval_id": approval_id, "order_id": order["order_id"]})
                break

            # Execute read MCP tool with reflection-retry on schema validation failure
            res = mcp_server.call_tool(tool_name, expected_args, user=s["user"], allowed_tools=allowed, hitl_approved=False)
            if res.get("status") == "invalid_args" and res.get("retryable_by_reflection"):
                # Reflection fallback: sanitize optional null/out-of-range fields and retry once
                cleaned_args = {k: v for k, v in expected_args.items() if v is not None}
                trace_entries.append({"node": "reflect", "tool": tool_name, "error": res.get("reason"), "action": "sanitize_and_retry"})
                res = mcp_server.call_tool(tool_name, cleaned_args, user=s["user"], allowed_tools=allowed, hitl_approved=False)

            # Deterministic post-tool budget filter (never delegate arithmetic to LLM)
            if tool_name == "search_flights" and res.get("status") == "ok":
                budget = s.get("conditions", {}).get("budget")
                if budget and s.get("conditions", {}).get("budget_scope") == "transport_total":
                    res["flights"] = [f for f in res["flights"] if f["total_price"] <= budget]
                    if not res["flights"]:
                        res["status"] = "empty"

            raw_total += int(res.get("raw_chars", 0))
            pruned_total += int(res.get("pruned_chars", 0))
            step_results.append({"step_id": step["step_id"], "tool": tool_name, "args": expected_args, "result": res})
            trace_entries.append({
                "node": "query",
                "step_id": step["step_id"],
                "tool": tool_name,
                "args": expected_args,
                "result": res,
                "version": s.get("version", 0),
            })

        if step_results and not pending_approval:
            primary_result = step_results[0]["result"]

        next_stage = "WAITING_APPROVAL" if pending_approval else "QUERIED"
        return {
            "step_results": step_results,
            "result": primary_result,
            "pending_approval": pending_approval,
            "raw_tool_chars": raw_total,
            "pruned_tool_chars": pruned_total,
            "stage": next_stage,
            "trace": s["trace"] + trace_entries,
        }

    def answer(s: State):
        text = model.answer(s["intent"], s.get("step_results", []), s.get("result", {}), s.get("user_profile"))
        final_stage = "WAITING_APPROVAL" if s.get("pending_approval") else "DONE"
        return {
            "answer": text,
            "stage": final_stage,
            "trace": s["trace"] + [{"node": "answer", "stage": final_stage}],
        }

    g = StateGraph(State)
    for name, fn in [
        ("extract", extract),
        ("validate", validate),
        ("clarify", clarify),
        ("plan", plan),
        ("query", query),
        ("answer", answer),
    ]:
        g.add_node(name, fn)

    g.add_edge(START, "extract")
    g.add_conditional_edges(
        "extract",
        lambda s: "stop" if s["stage"] == "INVALID" else "next",
        {"stop": END, "next": "validate"},
    )
    g.add_conditional_edges(
        "validate",
        lambda s: s["stage"],
        {"INVALID": END, "CLARIFY": "clarify", "READY": "plan"},
    )
    g.add_edge("clarify", END)
    g.add_edge("plan", "query")
    g.add_edge("query", "answer")
    g.add_edge("answer", END)
    return g.compile(checkpointer=saver)
