from __future__ import annotations

import os
import re
from datetime import date

from app.schemas import Conditions, Extraction, IntentType, PlanStep
from app.tools import TOOLS


def route_model_tier(intent: IntentType) -> str:
    """
    Size-tiered model routing:
    - Light model (fast/cheap): intent classification, sliding-window summary, simple policy/coupon/order lookups
    - Strong reasoning model: multi-step trip planning, complex flight constraints, high-risk write workflows
    """
    if intent in {"trip_plan", "order_cancel", "order_refund"}:
        return "strong"
    return "light"


class OfflineModel:
    """
    Deterministic zero-key test & demo engine (no external API required).
    Supports multi-turn slot filling, multi-step trip planning (flight+hotel+coupon+RAG),
    hybrid RAG policies, RBAC order lookups, HITL cancel/refund, and write-timeout Read-before-Retry.
    """

    def extract(self, text: str, current: dict, profile: dict | None = None) -> Extraction:
        changes: dict = {}
        dep_match = re.search(r"从([^，,。\s去]+?)(?:出发|去)", text)
        if dep_match:
            changes["departure"] = dep_match.group(1).strip()

        dest_match = re.search(r"去([^，,。\s\d]+)", text)
        if dest_match:
            dest_val = re.sub(r"(玩|出差|旅游|行程|酒店).*$", "", dest_match.group(1)).strip()
            if dest_val:
                changes["destination"] = dest_val

        # Also catch "查三亚酒店" / "三亚攻略" when "去XX" isn't written
        if "destination" not in changes:
            for city in ("三亚", "上海", "成都", "北京", "杭州", "苏州"):
                if city in text and changes.get("departure") != city and (
                    "酒店" in text or "行程" in text or "规划" in text or "攻略" in text
                ):
                    changes["destination"] = city
                    break

        match = re.search(r"\d{4}-\d{2}-\d{2}", text)
        if match:
            changes["departure_date"] = match.group()

        match = re.search(r"(\d+)人", text)
        if match:
            changes["passengers"] = int(match.group(1))

        match = re.search(r"(\d+)晚", text)
        if match:
            changes["nights"] = int(match.group(1))

        match = re.search(r"交通总预算(\d+)", text)
        if match:
            changes.update(budget=float(match.group(1)), budget_scope="transport_total")
        else:
            match = re.search(r"每晚预算(\d+)", text)
            if match:
                changes.update(budget=float(match.group(1)), budget_scope="hotel_per_night")

        pref_note = None
        if "记住" in text or "以后" in text or "偏好" in text:
            pref_note = text.strip()
        if "无烟房" in text:
            changes["hotel_preference"] = "无烟房"

        order_match = re.search(r"O\d+", text)
        order_id = order_match.group() if order_match else None
        sim_timeout = ("模拟超时" in text) or ("模拟写超时" in text) or ("写超时" in text)

        # Intent classification
        intent: IntentType = "flight"
        policy_query: str | None = None
        is_policy_question = any(
            k in text
            for k in (
                "规则", "政策", "手续费", "怎么算", "权益", "攻略", "报销",
                "行程单", "发票", "延误", "航变", "退回", "什么时候", "免费取消",
                "可以吗", "怎么看", "量子", "宇宙", "股票",
            )
        )

        if any(k in text for k in ("退票", "退款", "退掉")) and order_id:
            intent = "order_refund"
        elif "取消" in text and order_id:
            intent = "order_cancel"
        elif order_id or ("订单" in text and not is_policy_question):
            intent = "order_query"
        elif any(k in text for k in ("规划", "行程", "几天", "全链路")):
            intent = "trip_plan"
            if "nights" not in changes and not current.get("nights"):
                changes["nights"] = 2
        elif "优惠券" in text and not is_policy_question:
            intent = "coupon_query"
        elif "酒店" in text and not is_policy_question and not any(k in text for k in ("航班", "机票")):
            intent = "hotel"
            if "nights" not in changes and not current.get("nights"):
                changes["nights"] = 1
        elif is_policy_question:
            intent = "policy_rag"
            policy_query = text

        return Extraction(
            intent=intent,
            changes=Conditions.model_validate(changes) if changes else Conditions(),
            order_id=order_id,
            policy_query=policy_query,
            user_preference_note=pref_note,
            simulate_write_timeout=sim_timeout,
        )

    def plan(self, intent: IntentType, state: dict) -> list[PlanStep]:
        cond = state.get("conditions", {})
        if intent == "flight":
            args = {k: cond[k] for k in ["departure", "destination", "departure_date", "passengers"]}
            return [PlanStep(step_id="step-1", tool_name="search_flights", args=args, risk="read", reason="查询实时航班与票价")]

        if intent == "hotel":
            args = {
                "destination": cond["destination"],
                "check_in": cond["departure_date"],
                "nights": cond.get("nights") or 1,
                "max_price": cond.get("budget") if cond.get("budget_scope") == "hotel_per_night" else None,
                "preference": cond.get("hotel_preference"),
            }
            return [PlanStep(step_id="step-1", tool_name="search_hotels", args=args, risk="read", reason="查询实时酒店房态与价格")]

        if intent == "trip_plan":
            dest = cond["destination"]
            flight_args = {k: cond[k] for k in ["departure", "destination", "departure_date", "passengers"]}
            hotel_args = {
                "destination": dest,
                "check_in": cond["departure_date"],
                "nights": cond.get("nights") or 2,
                "preference": cond.get("hotel_preference"),
            }
            return [
                PlanStep(step_id="step-1", tool_name="search_flights", args=flight_args, risk="read", reason="查询去程实时航班"),
                PlanStep(step_id="step-2", tool_name="search_hotels", args=hotel_args, risk="read", reason="匹配目的地酒店"),
                PlanStep(step_id="step-3", tool_name="list_coupons", args={"category": "all"}, risk="read", reason="查询可用会员优惠券"),
                PlanStep(step_id="step-4", tool_name="query_travel_policy", args={"query": f"{dest} 攻略 行程推荐", "category": "destination_guide"}, risk="read", reason="RAG检索目的地静态攻略"),
            ]

        if intent == "order_query":
            return [PlanStep(step_id="step-1", tool_name="get_order", args={"order_id": state["order_id"]}, risk="read", reason="查询本人订单状态")]

        if intent == "coupon_query":
            return [PlanStep(step_id="step-1", tool_name="list_coupons", args={"category": "all"}, risk="read", reason="查询可用优惠券")]

        if intent == "policy_rag":
            q = state.get("policy_query") or state.get("message", "")
            return [PlanStep(step_id="step-1", tool_name="query_travel_policy", args={"query": q}, risk="read", reason="Hybrid RAG检索静态政策与攻略")]

        if intent in {"order_cancel", "order_refund"}:
            tool_name = "cancel_order" if intent == "order_cancel" else "refund_order"
            idem_key = f"{tool_name}:{state['user']}:{state['order_id']}:{state.get('request_id', 'req')}"
            return [
                PlanStep(
                    step_id="step-1",
                    tool_name=tool_name,
                    args={
                        "order_id": state["order_id"],
                        "reason": "用户通过旅行助手发起售后申请",
                        "idempotency_key": idem_key,
                        "simulate_timeout": bool(state.get("simulate_write_timeout", False)),
                    },
                    risk="high_write",
                    reason="高危订单写操作（强制人工二次确认 HITL）",
                )
            ]

        return []

    def select(self, intent: str, args: dict) -> tuple[str, dict]:
        """Legacy compatibility hook for single-tool validation tests."""
        mapping = {
            "order": "get_order",
            "order_query": "get_order",
            "flight": "search_flights",
            "hotel": "search_hotels",
            "coupon_query": "list_coupons",
            "policy_rag": "query_travel_policy",
        }
        return (mapping.get(intent, "search_flights"), args)

    def summarize(self, prev_summary: str, overflow_turns: list[dict]) -> str:
        """Light-model sliding-window compression."""
        parts = [f"用户曾问「{t['user'][:36]}」" for t in overflow_turns]
        combined = (prev_summary + "；" if prev_summary else "") + "；".join(parts)
        return combined[-280:]

    def answer(self, intent: str, step_results: list[dict], primary_result: dict, profile: dict | None = None) -> str:
        # Handle single error states cleanly with deterministic messaging
        status = primary_result.get("status")
        if intent == "trip_plan" and step_results:
            return self._format_trip_plan(step_results, profile)

        if status == "approval_required":
            pa = primary_result.get("pending_approval", {})
            return (
                f"⚠️ 检测到高危写操作（{pa.get('action_label')}），已按安全护栏挂起等待您二次确认："
                f"订单 {pa.get('order_id')}（{pa.get('order_summary')}，金额 {pa.get('amount')} 元）。"
                f"请确认是否执行（Approval ID: {pa.get('approval_id')}）。"
            )

        if status == "low_confidence":
            return (
                "抱歉，当前知识库中未检索到足够高置信度的依据（为防止幻觉已触发安全拒答）。"
                "请问您想了解具体哪类出行政策（如国内机票退改签、酒店取消时限、会员权益、优惠券规则或报销行程单）？"
            )

        if status == "ok" and "flights" in primary_result:
            flights = primary_result["flights"]
            f = flights[0]
            extra = f"；另有 {flights[1]['flight_id']}（总价 {flights[1]['total_price']} 元）可选" if len(flights) > 1 else ""
            return (
                f"为您查到演示航班 {f['flight_id']}（{f.get('carrier', '')} {f.get('depart_time', '')}），"
                f"{f['passengers']} 人交通总价 {f['total_price']} 元{extra}。模拟数据，不可预订。"
            )

        if status == "ok" and "hotels" in primary_result:
            h = primary_result["hotels"][0]
            return (
                f"为您匹配演示酒店：{h['name']}（{h['area']}），入住 {h['check_in']} 共 {h['nights']} 晚，"
                f"每晚 {h['nightly_price']} 元（总价 {h['total_price']} 元，标签：{'/'.join(h['tags'])}）。模拟数据，不可预订。"
            )

        if status == "ok" and "coupons" in primary_result:
            coupons = primary_result["coupons"]
            if not coupons:
                return "当前账户暂无可用优惠券。"
            desc = "；".join(f"{c['title']}（减{c['discount']}元）" for c in coupons)
            return f"您的账户当前有 {len(coupons)} 张可用优惠券：{desc}。"

        if status == "ok" and "hits" in primary_result:
            citation = f"[{primary_result['top_doc_id']} · {primary_result['top_title']} / {primary_result['top_section']}]"
            return (
                f"根据知识库检索结果（置信度 {primary_result['confidence']}）：\n"
                f"{primary_result['top_content']}\n"
                f"依据来源：{citation}"
            )

        if status == "ok" and "order_id" in primary_result:
            rec = "（已通过 Read-before-Retry 状态反查自动恢复，零重复执行）" if primary_result.get("recovered_via") == "read_before_retry" else ""
            outbox_note = f"，Outbox 事件 #{primary_result['outbox_event_id']} 已落库" if primary_result.get("outbox_event_id") else ""
            return f"模拟订单 {primary_result['order_id']} 当前状态为 {primary_result['order_state']}，金额 {primary_result['amount']} 元{outbox_note}{rec}。"

        return {
            "empty": "没有满足条件的模拟航班或酒店，请调整预算或日期条件。",
            "timeout": "外部供应商查询超时，未取得明确结果，请稍后重试。",
            "forbidden": "无权操作或查看该订单（服务端已拦截越权请求）。",
            "not_found": "未找到对应订单，请核对订单号。",
            "rejected": "工具请求未通过服务端参数或权限护栏校验。",
            "circuit_open": "下游通道已触发熔断保护，请稍后再试。",
        }.get(status, "暂时无法完成任务。")

    def _format_trip_plan(self, step_results: list[dict], profile: dict | None) -> str:
        by_tool = {s["tool"]: s["result"] for s in step_results}
        lines = ["✈️ 为您生成多步编排行程方案（演示模拟数据）："]

        flight_res = by_tool.get("search_flights", {})
        if flight_res.get("status") == "ok" and flight_res.get("flights"):
            f = flight_res["flights"][0]
            lines.append(f"1. **推荐航班**：{f['flight_id']}（{f.get('carrier','')} {f.get('depart_time','')}），{f['passengers']}人总价 {f['total_price']} 元。")
        elif flight_res.get("status") == "empty":
            lines.append("1. **航班**：当前预算下暂无匹配航班，建议适当放宽预算。")

        hotel_res = by_tool.get("search_hotels", {})
        if hotel_res.get("status") == "ok" and hotel_res.get("hotels"):
            h = hotel_res["hotels"][0]
            lines.append(f"2. **推荐酒店**：{h['name']}，{h['nights']}晚总价 {h['total_price']} 元（{'/'.join(h['tags'])}）。")

        coupon_res = by_tool.get("list_coupons", {})
        if coupon_res.get("status") == "ok" and coupon_res.get("coupons"):
            c_txt = "、".join(c["title"] for c in coupon_res["coupons"])
            lines.append(f"3. **可用权益/券**：{c_txt}。")

        rag_res = by_tool.get("query_travel_policy", {})
        if rag_res.get("status") == "ok":
            lines.append(f"4. **目的地攻略参考**（来源 `{rag_res['top_doc_id']}`）：{rag_res['top_content']}")

        if profile and profile.get("dietary_or_travel_notes"):
            lines.append(f"5. **已结合您的长期偏好**：{'；'.join(profile['dietary_or_travel_notes'])}。")

        return "\n".join(lines)


class LiveModel(OfflineModel):
    """
    Real OpenAI-compatible tiered LLM router (supports OpenAI / Qwen / DeepSeek / vLLM).
    Uses OPENAI_LIGHT_MODEL for extraction/summary and OPENAI_STRONG_MODEL (or OPENAI_MODEL) for synthesis.
    Deterministic safety guardrails, RBAC, HITL, and Outbox ALWAYS remain enforced in server code.
    """

    def __init__(self):
        from langchain_openai import ChatOpenAI

        key = os.environ.get("OPENAI_API_KEY")
        strong_name = os.environ.get("OPENAI_STRONG_MODEL") or os.environ.get("OPENAI_MODEL")
        light_name = os.environ.get("OPENAI_LIGHT_MODEL") or strong_name
        if not key or not strong_name:
            raise RuntimeError("真实模型模式必须设置 OPENAI_API_KEY 和 OPENAI_MODEL")

        base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
        self.light_llm = ChatOpenAI(model=light_name, api_key=key, base_url=base_url, temperature=0, timeout=20, max_retries=0)
        self.strong_llm = ChatOpenAI(model=strong_name, api_key=key, base_url=base_url, temperature=0, timeout=30, max_retries=0)

    def extract(self, text: str, current: dict, profile: dict | None = None) -> Extraction:
        return self.light_llm.with_structured_output(Extraction, method="function_calling").invoke(
            f"今天是 {date.today()}。提取用户本轮明确变化的出行条件、意图和订单号，未提及字段为 null，不要猜测。"
            f"当前已确认条件：{current}；用户长期偏好：{profile or {}}；用户消息：{text}"
        )

    def select(self, intent: str, args: dict) -> tuple[str, dict]:
        response = self.light_llm.bind_tools(TOOLS).invoke(
            f"根据意图 {intent} 选择最合适的工具，参数必须严格使用 {args}，不要修改任何字段。"
        )
        if len(response.tool_calls) != 1:
            raise ValueError("模型必须提出一次明确工具调用")
        call = response.tool_calls[0]
        return call["name"], call["args"]

    def summarize(self, prev_summary: str, overflow_turns: list[dict]) -> str:
        prompt = f"将已有摘要「{prev_summary}」与历史对话 {overflow_turns} 压缩为不超过120字的中文要点摘要。"
        return str(self.light_llm.invoke(prompt).content).strip()

    def answer(self, intent: str, step_results: list[dict], primary_result: dict, profile: dict | None = None) -> str:
        # Non-success / HITL / low-confidence states are ALWAYS rendered deterministically!
        if primary_result.get("status") != "ok":
            return super().answer(intent, step_results, primary_result, profile)
        llm = self.strong_llm if route_model_tier(intent) == "strong" else self.light_llm
        prompt = (
            f"请基于以下工具返回结果用简洁中文回复用户，严禁编造不存在的航班、价格或政策，并在末尾注明模拟数据不可真实预订。"
            f"若包含知识库引用 doc_id 请保留引用出处。结果：{step_results or primary_result}"
        )
        return str(llm.invoke(prompt).content)


def build_model() -> OfflineModel:
    mode = os.environ.get("MODEL_MODE", "offline")
    if mode == "offline":
        return OfflineModel()
    if mode == "openai":
        return LiveModel()
    raise ValueError("MODEL_MODE 必须是 offline 或 openai")
