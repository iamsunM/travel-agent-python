from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse

from app.schemas import ApprovalDecisionRequest, MCPJsonRpcRequest, TurnRequest
from app.service import AgentService, ApprovalForbidden, ApprovalNotFound, Conflict

STATIC_DIR = Path(__file__).resolve().parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.agent = AgentService(os.environ.get("AGENT_DB", "data/agent.sqlite"))
    yield
    app.state.agent.close()


app = FastAPI(
    title="Travel Agent · 生产级 Multi-Agent 编排与安全护栏控制台",
    description="FastAPI + LangGraph Plan-Execute + MCP Tool Server + Hybrid RAG + HITL + Read-before-Retry + Outbox + Langfuse-compatible Telemetry",
    version="2.0.0",
    lifespan=lifespan,
)


def identity(token: str | None) -> str:
    """Demo identity verifier. Replace with JWT/OIDC gateway verification in production."""
    users = {"demo-alice": "alice", "demo-bob": "bob"}
    if token not in users:
        raise HTTPException(401, "需要请求头 X-Demo-Token: demo-alice 或 demo-bob")
    return users[token]


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def console_ui():
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        return HTMLResponse("<h1>Travel Agent API Running</h1><p>Visit <a href='/docs'>/docs</a></p>")
    return HTMLResponse(index_file.read_text(encoding="utf-8"))


@app.get("/health")
def health():
    return {
        "status": "ok",
        "mock_business": True,
        "model_mode": os.environ.get("MODEL_MODE", "offline"),
        "mcp_tools": len(app.state.agent.mcp.list_tools()),
        "langfuse_enabled": app.state.agent.obs.langfuse_enabled,
    }


@app.post("/turn")
def turn(req: TurnRequest, x_demo_token: str | None = Header(default=None)):
    user = identity(x_demo_token)
    try:
        return app.state.agent.turn(user, req)
    except Conflict as exc:
        raise HTTPException(409, str(exc)) from exc
    except Exception as exc:
        raise HTTPException(503, f"执行中断；可检查原会话状态后恢复: {type(exc).__name__}") from exc


@app.post("/turn/events")
def events(req: TurnRequest, x_demo_token: str | None = Header(default=None)):
    user = identity(x_demo_token)

    def generate():
        yield "event: progress\ndata: " + json.dumps({"stage": "processing", "message": "正在加载分级记忆与意图路由..."}, ensure_ascii=False) + "\n\n"
        try:
            result = app.state.agent.turn(user, req)
            for item in result.get("trace", []):
                yield "event: node\ndata: " + json.dumps(item, ensure_ascii=False) + "\n\n"
            yield "event: result\ndata: " + json.dumps(result, ensure_ascii=False) + "\n\n"
        except Conflict as exc:
            yield "event: error\ndata: " + json.dumps({"code": 409, "message": str(exc)}, ensure_ascii=False) + "\n\n"
        except Exception as exc:
            yield "event: error\ndata: " + json.dumps({"code": 503, "message": f"执行中断: {type(exc).__name__}"}, ensure_ascii=False) + "\n\n"

    return StreamingResponse(generate(), media_type="text/event-stream")


@app.post("/approvals/{approval_id}")
def decide_approval(
    approval_id: str,
    body: ApprovalDecisionRequest,
    x_demo_token: str | None = Header(default=None),
):
    user = identity(x_demo_token)
    try:
        return app.state.agent.decide_approval(user, approval_id, approved=body.approved, comment=body.comment)
    except ApprovalNotFound as exc:
        raise HTTPException(404, str(exc)) from exc
    except ApprovalForbidden as exc:
        raise HTTPException(403, str(exc)) from exc


@app.get("/sessions/{session_id}")
def session_state(session_id: str, x_demo_token: str | None = Header(default=None)):
    return app.state.agent.state(identity(x_demo_token), session_id)


@app.post("/sessions/{session_id}/resume")
def resume(session_id: str, x_demo_token: str | None = Header(default=None)):
    try:
        return app.state.agent.resume(identity(x_demo_token), session_id)
    except KeyError as exc:
        raise HTTPException(404, "会话不存在") from exc


@app.post("/mcp")
def mcp_endpoint(body: MCPJsonRpcRequest, x_demo_token: str | None = Header(default=None)):
    """Standard JSON-RPC 2.0 MCP endpoint (`tools/list`, `tools/call`)."""
    user = identity(x_demo_token)
    res = app.state.agent.mcp.handle_jsonrpc(body.method, body.params, user=user)
    return {"jsonrpc": "2.0", "id": body.id, "result": res}


@app.get("/metrics")
def metrics(x_demo_token: str | None = Header(default=None)):
    identity(x_demo_token)
    return {
        "observability": app.state.agent.obs.summary(),
        "circuit_breaker": app.state.agent.mcp.breaker.snapshot(),
        "mcp_tools": app.state.agent.mcp.list_tools(),
    }


@app.get("/outbox")
def list_outbox(x_demo_token: str | None = Header(default=None)):
    identity(x_demo_token)
    return {"events": app.state.agent.outbox.list_outbox_events(limit=20)}


@app.post("/outbox/dispatch")
def dispatch_outbox(x_demo_token: str | None = Header(default=None)):
    identity(x_demo_token)
    count = app.state.agent.outbox.dispatch_pending_events()
    return {"dispatched": count, "events": app.state.agent.outbox.list_outbox_events(limit=20)}
