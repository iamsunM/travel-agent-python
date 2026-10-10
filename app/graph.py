from typing import TypedDict
from datetime import date
from pydantic import ValidationError
from langgraph.graph import StateGraph, START, END
from app.schemas import Conditions
from app.tools import execute_tool

class State(TypedDict, total=False):
    user: str
    message: str
    conditions: dict
    intent: str
    order_id: str | None
    version: int
    stage: str
    missing: list[str]
    result: dict
    answer: str
    trace: list[dict]

def build_graph(model, saver):
    def extract(s):
        try:
            parsed = model.extract(s["message"], s.get("conditions", {}))
            old = s.get("conditions", {})
            changes = parsed.changes.model_dump(mode="json", exclude_none=True)
            merged = Conditions.model_validate({**old, **changes}).model_dump(mode="json", exclude_none=True)
            return {"conditions": merged, "intent": parsed.intent, "order_id": parsed.order_id,
                    "version": s.get("version", 0) + (merged != old), "stage": "EXTRACTED",
                    "trace": [{"node": "extract", "changes": changes, "conditions": merged}]}
        except (ValidationError, ValueError):
            return {"stage": "INVALID", "answer": "参数不合法，请检查日期、人数或金额。",
                    "trace": [{"node": "extract", "error": "validation_failed"}]}

    def validate(s):
        if s["intent"] == "order":
            missing = [] if s.get("order_id") else ["order_id"]
        else:
            missing = [k for k in ["departure", "destination", "departure_date", "passengers"]
                       if not s["conditions"].get(k)]
        if not missing and s["intent"] == "flight":
            if date.fromisoformat(s["conditions"]["departure_date"]) < date.today():
                return {"stage": "INVALID", "answer": "出发日期不能早于今天。",
                        "trace": s["trace"] + [{"node": "validate", "error": "past_date"}]}
        return {"missing": missing, "stage": "CLARIFY" if missing else "READY",
                "trace": s["trace"] + [{"node": "validate", "missing": missing}]}

    def clarify(s):
        labels = {"departure": "出发地", "destination": "目的地", "departure_date": "明确日期YYYY-MM-DD",
                  "passengers": "人数", "order_id": "订单号"}
        return {"answer": "请补充：" + "、".join(labels[k] for k in s["missing"]),
                "trace": s["trace"] + [{"node": "clarify"}]}

    def query(s):
        args = {"order_id": s["order_id"]} if s["intent"] == "order" else {
            k: s["conditions"][k] for k in ["departure", "destination", "departure_date", "passengers"]}
        name, proposed = model.select(s["intent"], args)
        # 已校验条件作为查询依据，模型不得私自改日期、人数或订单。
        if proposed != args:
            result = {"status": "rejected", "reason": "工具参数偏离已确认条件"}
        else:
            result = execute_tool(name, proposed, s["user"], s["intent"])
        if s["intent"] == "flight" and result["status"] == "ok":
            budget = s["conditions"].get("budget")
            if budget and s["conditions"].get("budget_scope") == "transport_total":
                result["flights"] = [f for f in result["flights"] if f["total_price"] <= budget]
                if not result["flights"]:
                    result["status"] = "empty"
        return {"result": result, "stage": "QUERIED",
                "trace": s["trace"] + [{"node": "query", "tool": name, "args": proposed,
                                       "result": result, "version": s.get("version", 0)}]}

    def answer(s):
        return {"answer": model.answer(s["result"]), "stage": "DONE",
                "trace": s["trace"] + [{"node": "answer"}]}

    g = StateGraph(State)
    for name, fn in [("extract", extract), ("validate", validate), ("clarify", clarify),
                     ("query", query), ("answer", answer)]:
        g.add_node(name, fn)
    g.add_edge(START, "extract")
    g.add_conditional_edges("extract", lambda s: "stop" if s["stage"] == "INVALID" else "next",
                            {"stop": END, "next": "validate"})
    g.add_conditional_edges("validate", lambda s: s["stage"],
                            {"INVALID": END, "CLARIFY": "clarify", "READY": "query"})
    g.add_edge("clarify", END)
    g.add_edge("query", "answer")
    g.add_edge("answer", END)
    return g.compile(checkpointer=saver)
