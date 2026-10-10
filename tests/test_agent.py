import pytest
from pydantic import ValidationError
from fastapi.testclient import TestClient
from app.schemas import TurnRequest
from app.service import AgentService, Conflict
from app.model import OfflineModel

@pytest.fixture
def agent(tmp_path):
    s = AgentService(str(tmp_path / "agent.sqlite"), OfflineModel())
    yield s
    s.close()

def req(text, n="r1", session="s1"):
    return TurnRequest(session_id=session, request_id=n, message=text)

FULL = "从上海出发，去三亚，2099-11-06，2人，交通总预算3000"

def test_complete_tool_trace(agent):
    r = agent.turn("alice", req(FULL))
    assert r["stage"] == "DONE"
    assert r["result"]["flights"][0]["total_price"] == 1600
    assert [t["node"] for t in r["trace"]] == ["extract", "validate", "query", "answer"]

def test_clarify_then_modify(agent):
    a = agent.turn("alice", req("去三亚"))
    assert a["stage"] == "CLARIFY"
    assert "出发地" in a["answer"]
    b = agent.turn("alice", req("从上海出发，2099-11-06，2人", "r2"))
    c = agent.turn("alice", req("改成3人", "r3"))
    assert c["conditions"]["destination"] == "三亚"
    assert c["result"]["flights"][0]["passengers"] == 3
    assert c["version"] > b["version"]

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

def test_authorization_and_isolation(agent):
    r = agent.turn("alice", req("查询订单O200"))
    assert r["result"] == {"status": "forbidden", "reason": "没有订单访问权限"}
    assert not agent.state("bob", "s1")["values"]

def test_request_identity(agent):
    first = agent.turn("alice", req(FULL))
    again = agent.turn("alice", req(FULL))
    assert again["replayed"]
    assert first["trace"] == again["trace"]
    with pytest.raises(Conflict):
        agent.turn("alice", req("改成3人"))
    assert not agent.turn("alice", req(FULL, "new-id"))["replayed"]

def test_saved_session_across_restart(tmp_path):
    path = str(tmp_path / "restart.sqlite")
    s = AgentService(path, OfflineModel())
    s.turn("alice", req("去三亚"))
    s.close()
    s = AgentService(path, OfflineModel())
    try:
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

def test_tool_parameter_tampering(agent):
    class BadModel(OfflineModel):
        def select(self, intent, args):
            return "search_flights", {**args, "passengers": 9}
    agent.graph = __import__("app.graph", fromlist=["build_graph"]).build_graph(
        BadModel(), __import__("langgraph.checkpoint.sqlite", fromlist=["SqliteSaver"]).SqliteSaver(agent.conn))
    r = agent.turn("alice", req(FULL))
    assert r["result"]["status"] == "rejected"

def test_fastapi_validation_and_sse(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_DB", str(tmp_path / "api.sqlite"))
    monkeypatch.setenv("MODEL_MODE", "offline")
    from app.main import app
    with TestClient(app) as client:
        assert client.post("/turn", json=req(FULL).model_dump()).status_code == 401
        headers = {"X-Demo-Token": "demo-alice"}
        assert client.post("/turn", json={"message": ""}, headers=headers).status_code == 422
        response = client.post("/turn/events", json=req(FULL).model_dump(), headers=headers)
        assert response.status_code == 200
        assert "event: result" in response.text
        assert "DEMO001" in response.text


def test_own_order(agent):
    r = agent.turn("alice", req("查询订单O100"))
    assert r["result"]["status"] == "ok"
    assert r["result"]["order_state"] == "PAID"
    assert "owner" not in r["result"]
    assert "PAID" in r["answer"]


def test_request_replay_across_restart(tmp_path):
    path = str(tmp_path / "replay.sqlite")
    s = AgentService(path, OfflineModel())
    s.turn("alice", req(FULL))
    s.close()
    s = AgentService(path, OfflineModel())
    try:
        assert s.turn("alice", req(FULL))["replayed"]
    finally:
        s.close()
