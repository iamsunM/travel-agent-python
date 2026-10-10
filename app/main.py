import os
import json
from contextlib import asynccontextmanager
from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import StreamingResponse
from app.schemas import TurnRequest
from app.service import AgentService, Conflict

@asynccontextmanager
async def lifespan(app):
    app.state.agent = AgentService(os.environ.get("AGENT_DB", "data/agent.sqlite"))
    yield
    app.state.agent.close()

app = FastAPI(title="旅行Agent个人实践（模拟业务）", lifespan=lifespan)

def identity(token: str | None):
    # 演示凭据，与真实身份认证无关；公开环境必须替换为JWT/OIDC等。
    users = {"demo-alice": "alice", "demo-bob": "bob"}
    if token not in users:
        raise HTTPException(401, "需要X-Demo-Token: demo-alice或demo-bob")
    return users[token]

@app.get("/health")
def health():
    return {"status": "ok", "mock_business": True}

@app.post("/turn")
def turn(req: TurnRequest, x_demo_token: str | None = Header(default=None)):
    user = identity(x_demo_token)
    try:
        return app.state.agent.turn(user, req)
    except Conflict as exc:
        raise HTTPException(409, str(exc)) from exc
    except Exception as exc:
        raise HTTPException(503, "执行中断；可检查原会话状态后恢复") from exc

@app.get("/sessions/{session_id}")
def state(session_id: str, x_demo_token: str | None = Header(default=None)):
    return app.state.agent.state(identity(x_demo_token), session_id)

@app.post("/sessions/{session_id}/resume")
def resume(session_id: str, x_demo_token: str | None = Header(default=None)):
    try:
        return app.state.agent.resume(identity(x_demo_token), session_id)
    except KeyError as exc:
        raise HTTPException(404, "会话不存在") from exc

@app.post("/turn/events")
def events(req: TurnRequest, x_demo_token: str | None = Header(default=None)):
    user = identity(x_demo_token)
    def generate():
        yield "event: progress\ndata: " + json.dumps({"stage": "processing"}) + "\n\n"
        try:
            result = app.state.agent.turn(user, req)
            for item in result["trace"]:
                yield "event: node\ndata: " + json.dumps(item, ensure_ascii=False) + "\n\n"
            yield "event: result\ndata: " + json.dumps(result, ensure_ascii=False) + "\n\n"
        except Exception:
            yield 'event: error\ndata: {"message":"执行中断，请检查会话状态"}\n\n'
    return StreamingResponse(generate(), media_type="text/event-stream")
