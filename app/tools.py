from langchain_core.tools import tool
from app.schemas import FlightArgs, OrderArgs

@tool(args_schema=FlightArgs)
def search_flights(departure: str, destination: str, departure_date, passengers: int) -> dict:
    """查询模拟航班。所有价格为演示数据，不可用于真实预订。"""
    if destination == "超时":
        raise TimeoutError("模拟航班供应商超时")
    if destination == "无航班":
        return {"status": "empty", "flights": [], "mock": True}
    flights = [{"flight_id": "DEMO001", "departure": departure,
                "destination": destination, "date": str(departure_date),
                "passengers": passengers, "unit_price": 800,
                "total_price": 800 * passengers}]
    return {"status": "ok", "flights": flights, "mock": True}

@tool(args_schema=OrderArgs)
def get_order(order_id: str) -> dict:
    """读取模拟订单。必须由应用先检查登录用户权限，不能直接开放调用。"""
    orders = {"O100": {"owner": "alice", "order_state": "PAID", "amount": 1600},
              "O200": {"owner": "bob", "order_state": "PAID", "amount": 800}}
    if order_id not in orders:
        return {"status": "not_found", "mock": True}
    return {"status": "ok", "order_id": order_id, **orders[order_id], "mock": True}

TOOLS = [search_flights, get_order]

def execute_tool(name: str, args: dict, user: str, intent: str) -> dict:
    # 模型只能建议参数，服务端决定允许执行什么。
    allowed = "get_order" if intent == "order" else "search_flights"
    if name != allowed:
        return {"status": "rejected", "reason": "当前阶段不允许该工具"}
    try:
        if name == "get_order":
            parsed = OrderArgs.model_validate(args)
            result = get_order.invoke(parsed.model_dump())
            if result.get("owner") != user and result["status"] == "ok":
                return {"status": "forbidden", "reason": "没有订单访问权限"}
            result.pop("owner", None)
            return result
        parsed = FlightArgs.model_validate(args)
        return search_flights.invoke(parsed.model_dump())
    except TimeoutError:
        return {"status": "timeout", "reason": "查询超时，未取得明确结果"}
