import os
import re
from datetime import date
from app.schemas import Extraction
from app.tools import TOOLS

class OfflineModel:
    """确定性测试替身，不是LLM；只支持README列出的演示语句。"""
    def extract(self, text: str, current: dict) -> Extraction:
        changes = {}
        for field, pattern in [("departure", r"从([^，。\s]+?)出发"),
                               ("destination", r"去([^，。\s]+)")]:
            match = re.search(pattern, text)
            if match:
                changes[field] = match.group(1)
        match = re.search(r"\d{4}-\d{2}-\d{2}", text)
        if match:
            changes["departure_date"] = match.group()
        match = re.search(r"(\d+)人", text)
        if match:
            changes["passengers"] = int(match.group(1))
        match = re.search(r"交通总预算(\d+)", text)
        if match:
            changes.update(budget=float(match.group(1)), budget_scope="transport_total")
        match = re.search(r"O\d+", text)
        return Extraction(intent="order" if "订单" in text else "flight",
                          changes=changes, order_id=match.group() if match else None)

    def select(self, intent: str, args: dict) -> tuple[str, dict]:
        return ("get_order" if intent == "order" else "search_flights", args)

    def answer(self, result: dict) -> str:
        if result["status"] == "ok" and "flights" in result:
            f = result["flights"][0]
            return f"演示航班{f['flight_id']}，{f['passengers']}人交通总价{f['total_price']}元。模拟数据，不可预订。"
        if result["status"] == "ok":
            return f"模拟订单{result['order_id']}状态为{result['order_state']}，金额{result['amount']}元。"
        return {"empty": "没有满足条件的模拟航班，请调整条件。",
                "timeout": "航班查询超时，暂时无法给出结果。",
                "forbidden": "无权查看该订单。", "not_found": "未找到订单。",
                "rejected": "工具请求未通过服务端校验。"}.get(result["status"], "暂时无法完成任务。")

class LiveModel:
    def __init__(self):
        from langchain_openai import ChatOpenAI
        key = os.environ.get("OPENAI_API_KEY")
        name = os.environ.get("OPENAI_MODEL")
        if not key or not name:
            raise RuntimeError("真实模型模式必须设置OPENAI_API_KEY和OPENAI_MODEL")
        self.model = ChatOpenAI(model=name, api_key=key,
            base_url=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
            temperature=0, timeout=20, max_retries=0)

    def extract(self, text: str, current: dict) -> Extraction:
        # 服务商需支持function calling，Pydantic还会做本地校验。
        return self.model.with_structured_output(Extraction, method="function_calling").invoke(
            f"今天{date.today()}。提取本轮明确改变的出行条件，未提及字段为null。不要猜人数、预算范围、出发地。"
            f"不确定日期不要填。当前条件{current}。用户消息：{text}")

    def select(self, intent: str, args: dict) -> tuple[str, dict]:
        response = self.model.bind_tools(TOOLS).invoke(
            f"调用{'get_order' if intent == 'order' else 'search_flights'}，参数必须使用{args}。不要执行其他操作。")
        if len(response.tool_calls) != 1:
            raise ValueError("模型必须提出一次明确工具调用")
        call = response.tool_calls[0]
        return call["name"], call["args"]

    def answer(self, result: dict) -> str:
        # 非成功状态由确定性代码表达，不让模型把超时说成成功。
        if result["status"] != "ok":
            return OfflineModel().answer(result)
        return str(self.model.invoke(f"用中文简短说明这些模拟结果，不补充不存在的航班或金额，声明不可真实预订：{result}").content)

def build_model():
    mode = os.environ.get("MODEL_MODE", "offline")
    if mode == "offline":
        return OfflineModel()
    if mode == "openai":
        return LiveModel()
    raise ValueError("MODEL_MODE必须是offline或openai")
