from app.service import AgentService
from app.schemas import TurnRequest
import json

s = AgentService("data/demo.sqlite")
try:
    # 每次演示新会话；一次提交的重试应复用request_id。
    import uuid
    session = "demo-" + uuid.uuid4().hex[:8]
    for i, message in enumerate(["去三亚", "从上海出发，2099-11-06，2人", "改成3人"]):
        result = s.turn("alice", TurnRequest(session_id=session, request_id=f"r{i}", message=message))
        print(json.dumps(result, ensure_ascii=False, indent=2))
finally:
    s.close()
