from __future__ import annotations

import json
import uuid

from app.schemas import TurnRequest
from app.service import AgentService


def main() -> None:
    s = AgentService("data/demo.sqlite")
    try:
        session = "demo-" + uuid.uuid4().hex[:8]
        print(f"=== Travel Agent End-to-End Demo (session={session}) ===\n")

        steps = [
            "去三亚",
            "从上海出发，2099-11-06，2人，交通总预算3000",
            "帮我规划从上海去三亚3天2晚行程，2099-11-06出发，2人",
            "国内机票退票手续费怎么算？",
            "帮我申请退款订单O101，模拟写超时",
        ]
        last_approval_id = None
        for idx, msg in enumerate(steps, start=1):
            res = s.turn("alice", TurnRequest(session_id=session, request_id=f"r{idx}", message=msg))
            print(f"[{idx}] 用户: {msg}")
            print(f"    stage={res['stage']} | tier={res['model_tier']} | saved_tokens={res['telemetry']['saved_pct']}%")
            print(f"    助手: {res['answer']}\n")
            if res.get("pending_approval"):
                last_approval_id = res["pending_approval"]["approval_id"]

        if last_approval_id:
            print(f"[HITL 人工二次确认] 批准执行 {last_approval_id}（含 Read-before-Retry 状态反查）...")
            post = s.decide_approval("alice", last_approval_id, approved=True)
            print("    回执:", json.dumps(post, ensure_ascii=False, indent=2))
    finally:
        s.close()


if __name__ == "__main__":
    main()
