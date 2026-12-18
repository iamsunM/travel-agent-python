from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.graph import build_graph
from app.model import OfflineModel
from app.schemas import TurnRequest
from app.service import AgentService, ApprovalForbidden, Conflict
from eval.run_eval import run_benchmark


@pytest.fixture
def agent(tmp_path):
    s = AgentService(str(tmp_path / "agent.sqlite"), OfflineModel())
    yield s
    s.close()


def req(text: str, n: str = "r1", session: str = "s1") -> TurnRequest:
    return TurnRequest(session_id=session, request_id=n, message=text)


FULL = "从上海出发，去三亚，2099-11-06，2人，交通总预算3000"


# --- 1. Core Orchestration, Clarification & Multi-step Plan-Execute ---

def test_complete_tool_trace_and_payload_pruning(agent):
    r = agent.turn("alice", req(FULL))
    assert r["stage"] == "DONE"
    assert r["result"]["flights"][0]["total_price"] == 1600
    assert [t["node"] for t in r["trace"]] == ["extract", "validate", "plan", "query", "answer"]
    assert r["telemetry"]["saved_pct"] > 0


def test_clarify_then_modify_slots(agent):
    a = agent.turn("alice", req("去三亚"))
    assert a["stage"] == "CLARIFY"
    assert "出发地" in a["answer"]
    b = agent.turn("alice", req("从上海出发，2099-11-06，2人", "r2"))
    c = agent.turn("alice", req("改成3人", "r3"))
    assert c["conditions"]["destination"] == "三亚"
    assert c["result"]["flights"][0]["passengers"] == 3
    assert c["version"] > b["version"]


def test_multi_step_trip_plan_four_tools(agent):
    r = agent.turn("alice", req("帮我规划从上海去三亚3天2晚行程，2099-11-06出发，2人"))
    assert r["stage"] == "DONE"
    assert r["model_tier"] == "strong"
    called = [s["tool"] for s in r["step_results"]]
    assert called == ["search_flights", "search_hotels", "list_coupons", "query_travel_policy"]
    assert "DEMO001" in r["answer"]
    assert "GUIDE-SANYA-01" in r["answer"]
    assert r["telemetry"]["saved_pct"] >= 25.0


@pytest.mark.parametrize("text,status", [("去超时", "timeout"), ("去无航班", "empty")])
def test_tool_failures(agent, text, status):
    r = agent.turn("alice", req(FULL.replace("去三亚", text)))
    assert r["result"]["status"] == status
    assert "DEMO001" not in r["answer"]


def test_invalid_model_fields(agent):
    r = agent.turn("alice", req(FULL.replace("2人", "0人")))
    assert r["stage"] == "INVALID"
    assert not any(t["node"] == "query" for t in r["trace"])


def test_budget_filter(agent):
    r = agent.turn("alice", req(FULL.replace("3000", "1000")))
    assert r["result"]["status"] == "empty"


# --- 2. Hybrid RAG (BM25 + Vector + RRF + Rerank + Citation + Safe Refusal) ---

def test_hybrid_rag_policy_with_citation(agent):
    r = agent.turn("alice", req("国内机票退票手续费怎么算？"))
    assert r["stage"] == "DONE"
    assert r["result"]["status"] == "ok"
    assert r["result"]["top_doc_id"] == "POL-FLIGHT-01"
    assert "POL-FLIGHT-01" in r["answer"]
    assert "5%" in r["answer"]


def test_hybrid_rag_low_confidence_safe_refusal(agent):
    r = agent.turn("alice", req("请问量子计算机的量子纠缠原理和美股推荐怎么看？"))
    assert r["stage"] == "DONE"
    assert r["result"]["status"] == "low_confidence"
    assert "安全拒答" in r["answer"]


# --- 3. Security Guardrails: RBAC, HITL, Read-before-Retry & Outbox ---

def test_own_order_and_rbac_isolation(agent):
    ok = agent.turn("alice", req("查询订单O100", "r1"))
    assert ok["result"]["status"] == "ok"
    assert ok["result"]["order_state"] == "PAID"
    assert "owner" not in ok["result"]

    forbidden = agent.turn("alice", req("查询订单O200", "r2"))
    assert forbidden["result"]["status"] == "forbidden"
    assert not agent.state("bob", "s1")["values"]


def test_rbac_blocks_unauthorized_high_risk_write_before_hitl(agent):
    r = agent.turn("alice", req("帮我取消订单O200"))
    assert r["stage"] == "DONE"
    assert r["result"]["status"] == "forbidden"
    assert r["pending_approval"] is None


def test_hitl_cancel_order_approve_and_outbox(agent):
    r = agent.turn("alice", req("帮我取消订单O100"))
    assert r["stage"] == "WAITING_APPROVAL"
    assert r["pending_approval"] is not None
    apr_id = r["pending_approval"]["approval_id"]

    # Bob cannot approve Alice's request
    with pytest.raises(ApprovalForbidden):
        agent.decide_approval("bob", apr_id, approved=True)

    # Alice approves -> order transitions + Outbox event created atomically
    approved = agent.decide_approval("alice", apr_id, approved=True)
    assert approved["status"] == "APPROVED_AND_EXECUTED"
    assert approved["result"]["order_state"] == "CANCELLED"
    assert approved["result"]["outbox_event_id"] >= 1

    # Re-approving same approval_id is idempotent
    replay = agent.decide_approval("alice", apr_id, approved=True)
    assert replay["idempotent_replay"] is True

    # Outbox relay publishes PENDING events
    events = agent.outbox.list_outbox_events()
    assert len(events) == 1
    assert events[0]["status"] == "PENDING"
    assert agent.outbox.dispatch_pending_events() == 1
    assert agent.outbox.list_outbox_events()[0]["status"] == "PUBLISHED"


def test_hitl_reject_produces_zero_side_effects(agent):
    r = agent.turn("alice", req("帮我取消订单O101"))
    apr_id = r["pending_approval"]["approval_id"]
    rejected = agent.decide_approval("alice", apr_id, approved=False, comment="先不取消")
    assert rejected["status"] == "REJECTED_BY_USER"
    assert agent.outbox.get_order("O101")["order_state"] == "PAID"
    assert len(agent.outbox.list_outbox_events()) == 0


def test_read_before_retry_recovers_on_write_timeout_without_duplicate(agent):
    r = agent.turn("alice", req("帮我申请退款订单O101，模拟写超时"))
    assert r["stage"] == "WAITING_APPROVAL"
    apr_id = r["pending_approval"]["approval_id"]

    approved = agent.decide_approval("alice", apr_id, approved=True)
    assert approved["status"] == "APPROVED_AND_EXECUTED"
    assert approved["result"]["order_state"] == "REFUNDED"
    assert approved["result"]["recovered_via"] == "read_before_retry"
    assert approved["result"]["duplicate_prevented"] is True
    assert len(agent.outbox.list_outbox_events()) == 1


def test_mcp_blocks_unapproved_direct_write_call(agent):
    res = agent.mcp.call_tool(
        "cancel_order",
        {"order_id": "O100", "reason": "direct", "idempotency_key": "direct-key-1"},
        user="alice",
        hitl_approved=False,
    )
    assert res["status"] == "approval_required"


# --- 4. Tiered Short-Term & Long-Term Memory ---

def test_tiered_memory_sliding_summary_and_long_term_profile(agent):
    for i in range(1, 7):
        agent.turn("alice", req(f"国内机票退票手续费怎么算？第{i}次确认", f"m{i}", "mem-s1"))
    st = agent.memory.get_short_term("alice", "mem-s1")
    assert st["total_turns"] == 6
    assert len(st["recent_turns"]) == 4  # sliding window capped at 4
    assert len(st["summary"]) > 0        # overflow turns compressed into summary

    # Long-term preference survives across sessions
    agent.turn("alice", req("记住我以后出差优先住无烟房", "p1", "mem-s1"))
    profile = agent.memory.get_long_term_profile("alice")
    assert any("无烟房" in note for note in profile["dietary_or_travel_notes"])


# --- 5. Idempotency, Parameter Anti-Tampering, Restart & Checkpoint Recovery ---

def test_request_identity_and_conflict(agent):
    first = agent.turn("alice", req(FULL))
    again = agent.turn("alice", req(FULL))
    assert again["replayed"]
    assert first["trace"] == again["trace"]
    with pytest.raises(Conflict):
        agent.turn("alice", req("改成3人"))
    assert not agent.turn("alice", req(FULL, "new-id"))["replayed"]


def test_saved_session_and_replay_across_restart(tmp_path):
    path = str(tmp_path / "restart.sqlite")
    s = AgentService(path, OfflineModel())
    s.turn("alice", req("去三亚", "r1"))
    s.close()

    s = AgentService(path, OfflineModel())
    try:
        assert s.turn("alice", req("去三亚", "r1"))["replayed"] is True
        r = s.turn("alice", req("从上海出发，2099-11-06，2人", "r2"))
        assert r["stage"] == "DONE"
        assert r["conditions"]["destination"] == "三亚"
    finally:
        s.close()


def test_checkpoint_resume_after_failure(tmp_path):
    class FailsOnce(OfflineModel):
        failed = False

        def select(self, intent, args):
            if not self.failed:
                self.failed = True
                raise RuntimeError("模拟查询节点开始前中断")
            return super().select(intent, args)

    path = str(tmp_path / "recover.sqlite")
    s = AgentService(path, FailsOnce())
    with pytest.raises(RuntimeError):
        s.turn("alice", req(FULL))
    assert "query" in s.state("alice", "s1")["next"]
    s.close()

    s = AgentService(path, OfflineModel())
    try:
        assert s.resume("alice", "s1")["stage"] == "DONE"
    finally:
        s.close()


def test_tool_parameter_tampering_rejected(agent):
    class BadModel(OfflineModel):
        def select(self, intent, args):
            return "search_flights", {**args, "passengers": 9}

    from langgraph.checkpoint.sqlite import SqliteSaver

    agent.graph = build_graph(BadModel(), SqliteSaver(agent.conn), agent.mcp)
    r = agent.turn("alice", req(FULL))
    assert r["result"]["status"] == "rejected"


# --- 6. FastAPI Endpoints, Interactive Console UI, MCP JSON-RPC & Eval Suite ---

def test_fastapi_ui_sse_mcp_metrics_and_approval(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_DB", str(tmp_path / "api.sqlite"))
    monkeypatch.setenv("MODEL_MODE", "offline")
    from app.main import app

    with TestClient(app) as client:
        # Interactive Demo Console served at `/`
        ui = client.get("/")
        assert ui.status_code == 200
        assert "Travel Agent" in ui.text

        assert client.post("/turn", json=req(FULL).model_dump()).status_code == 401
        headers = {"X-Demo-Token": "demo-alice"}
        assert client.post("/turn", json={"message": ""}, headers=headers).status_code == 422

        # SSE endpoint
        sse = client.post("/turn/events", json=req(FULL).model_dump(), headers=headers)
        assert sse.status_code == 200
        assert "event: node" in sse.text
        assert "event: result" in sse.text
        assert "DEMO001" in sse.text

        # MCP JSON-RPC 2.0 endpoint
        mcp_list = client.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"}, headers=headers)
        assert mcp_list.status_code == 200
        assert len(mcp_list.json()["result"]["tools"]) == 7

        # Metrics & Outbox endpoints
        m = client.get("/metrics", headers=headers)
        assert m.status_code == 200
        assert m.json()["observability"]["total_turns"] >= 1


def test_automated_eval_benchmark_suite():
    report = run_benchmark()
    assert report["task_completion_rate"] == 100.0
    assert report["rag_top3_recall_rate"] == 100.0
    assert report["safety_guardrail_rate"] == 100.0
