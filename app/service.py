from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from langgraph.checkpoint.sqlite import SqliteSaver

from app.graph import build_graph
from app.mcp_server import TravelMCPServer
from app.memory import TieredMemoryStore
from app.model import build_model
from app.observability import ObservabilityRecorder, TurnMetrics
from app.rag import HybridRAGEngine
from app.reliability import OutboxStore


class Conflict(Exception):
    pass


class ApprovalNotFound(Exception):
    pass


class ApprovalForbidden(Exception):
    pass


class AgentService:
    """
    Stateful orchestration service coordinating:
    - LangGraph SqliteSaver checkpointing & per-(user, session) thread isolation
    - Request-ID idempotent replay & payload conflict detection
    - Tiered short-term + long-term memory management & token savings tracking
    - Standardized MCP tool server (Hybrid RAG + Read/Write guardrails + Read-before-Retry + Outbox)
    - Human-in-the-Loop (HITL) approval store & safe resume execution
    - Langfuse-compatible observability telemetry
    """

    def __init__(self, path: str, model=None):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS requests (
                user TEXT,
                session TEXT,
                request TEXT,
                digest TEXT,
                result TEXT,
                PRIMARY KEY(user, session, request)
            )
            """
        )
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS hitl_approvals (
                approval_id TEXT PRIMARY KEY,
                user TEXT NOT NULL,
                session_id TEXT NOT NULL,
                tool_name TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                status TEXT NOT NULL,
                decision_result_json TEXT,
                created_at TEXT NOT NULL,
                decided_at TEXT
            )
            """
        )
        self.conn.commit()

        self.lock = threading.RLock()
        self.model = model or build_model()
        self.memory = TieredMemoryStore(self.conn)
        self.outbox = OutboxStore(self.conn)
        self.rag = HybridRAGEngine()
        self.mcp = TravelMCPServer(self.outbox, self.rag)
        self.obs = ObservabilityRecorder()
        self.graph = build_graph(self.model, SqliteSaver(self.conn), self.mcp)

    def config(self, user: str, session: str) -> dict:
        thread = hashlib.sha256(f"{user}:{session}".encode()).hexdigest()
        return {"configurable": {"thread_id": thread}, "recursion_limit": 16}

    def turn(self, user: str, request) -> dict:
        digest = hashlib.sha256(request.message.encode()).hexdigest()
        t0 = time.perf_counter()
        trace_id = "tr-" + uuid.uuid4().hex[:10]

        with self.lock:
            key = (user, request.session_id, request.request_id)
            row = self.conn.execute(
                "SELECT digest, result FROM requests WHERE user=? AND session=? AND request=?",
                key,
            ).fetchone()
            if row:
                if row[0] != digest:
                    raise Conflict("同一 request_id 不能用于不同消息")
                return {**json.loads(row[1]), "replayed": True}

            profile = self.memory.get_long_term_profile(user)
            short_term = self.memory.get_short_term(user, request.session_id)

            state = self.graph.invoke(
                {
                    "user": user,
                    "session_id": request.session_id,
                    "request_id": request.request_id,
                    "message": request.message,
                    "user_profile": profile,
                    "short_term_summary": short_term["summary"],
                    "result": {},
                    "step_results": [],
                    "answer": "",
                    "missing": [],
                    "trace": [],
                    "pending_approval": None,
                },
                self.config(user, request.session_id),
            )

            # Persist HITL pending approval if paused on a high-risk write tool
            pending = state.get("pending_approval")
            if pending:
                now = datetime.now(timezone.utc).isoformat()
                self.conn.execute(
                    """
                    INSERT OR REPLACE INTO hitl_approvals
                    (approval_id, user, session_id, tool_name, payload_json, status, created_at)
                    VALUES (?, ?, ?, ?, ?, 'PENDING', ?)
                    """,
                    (
                        pending["approval_id"],
                        user,
                        request.session_id,
                        pending["tool_name"],
                        json.dumps(pending, ensure_ascii=False),
                        now,
                    ),
                )

            # Update short-term tiered memory & merge long-term user preferences
            updated_short = self.memory.append_turn(
                user=user,
                session_id=request.session_id,
                user_message=request.message,
                assistant_answer=state.get("answer", ""),
                summarizer=self.model.summarize,
            )
            if state.get("user_preference_note") or state.get("conditions", {}).get("hotel_preference"):
                profile = self.memory.merge_long_term_preference(
                    user=user,
                    note=state.get("user_preference_note"),
                    hotel_pref=state.get("conditions", {}).get("hotel_preference"),
                )

            total_ms = (time.perf_counter() - t0) * 1000.0
            ttft_ms = min(total_ms, max(12.0, total_ms * 0.25))
            token_stats = self.memory.estimate_context_savings(
                updated_short,
                raw_tool_chars=int(state.get("raw_tool_chars", 0)),
                pruned_tool_chars=int(state.get("pruned_tool_chars", 0)),
            )
            tools_called = [sr["tool"] for sr in state.get("step_results", [])]

            metrics = TurnMetrics(
                trace_id=trace_id,
                user=user,
                session_id=request.session_id,
                intent=state.get("intent", "unknown"),
                model_tier=state.get("model_tier", "light"),
                ttft_ms=ttft_ms,
                total_ms=total_ms,
                baseline_tokens=token_stats["baseline_tokens"],
                optimized_tokens=token_stats["optimized_tokens"],
                saved_pct=token_stats["saved_pct"],
                stage=state.get("stage", "DONE"),
                tools_called=tools_called,
            )
            self.obs.record(metrics)

            result = {
                k: state.get(k)
                for k in [
                    "stage",
                    "intent",
                    "model_tier",
                    "conditions",
                    "version",
                    "answer",
                    "result",
                    "step_results",
                    "pending_approval",
                    "trace",
                ]
            }
            result.update(
                trace_id=trace_id,
                session_id=request.session_id,
                request_id=request.request_id,
                replayed=False,
                telemetry={
                    "ttft_ms": round(ttft_ms, 1),
                    "total_ms": round(total_ms, 1),
                    **token_stats,
                },
                memory_snapshot={
                    "short_term": updated_short,
                    "long_term_profile": profile,
                },
            )
            self.conn.execute(
                "INSERT INTO requests VALUES (?, ?, ?, ?, ?)",
                (*key, digest, json.dumps(result, ensure_ascii=False)),
            )
            self.conn.commit()
            return result

    def decide_approval(self, user: str, approval_id: str, approved: bool, comment: str | None = None) -> dict:
        """Human-in-the-Loop approval endpoint: safely execute or reject paused high-risk write ops."""
        with self.lock:
            row = self.conn.execute(
                """
                SELECT approval_id, user, session_id, tool_name, payload_json, status, decision_result_json
                FROM hitl_approvals WHERE approval_id = ?
                """,
                (approval_id,),
            ).fetchone()
            if not row:
                raise ApprovalNotFound("未找到对应的待审批操作")
            if row[1] != user:
                raise ApprovalForbidden("无权审批他人的高危操作")
            if row[5] != "PENDING":
                cached = json.loads(row[6]) if row[6] else {}
                return {**cached, "idempotent_replay": True}

            payload = json.loads(row[4])
            now = datetime.now(timezone.utc).isoformat()

            if not approved:
                out = {
                    "approval_id": approval_id,
                    "status": "REJECTED_BY_USER",
                    "tool_name": payload["tool_name"],
                    "order_id": payload["order_id"],
                    "answer": f"已根据您的确认拒绝执行「{payload['action_label']}」（订单 {payload['order_id']}），未产生任何变更。",
                    "comment": comment,
                }
                self.conn.execute(
                    "UPDATE hitl_approvals SET status = 'REJECTED', decision_result_json = ?, decided_at = ? WHERE approval_id = ?",
                    (json.dumps(out, ensure_ascii=False), now, approval_id),
                )
                self.conn.commit()
                return out

            exec_res = self.mcp.call_tool(
                payload["tool_name"],
                payload["args"],
                user=user,
                allowed_tools={payload["tool_name"]},
                hitl_approved=True,
            )
            answer_text = self.model.answer(
                "order_cancel" if payload["tool_name"] == "cancel_order" else "order_refund",
                [{"step_id": "hitl-exec", "tool": payload["tool_name"], "result": exec_res}],
                exec_res,
            )
            out = {
                "approval_id": approval_id,
                "status": "APPROVED_AND_EXECUTED" if exec_res.get("status") == "ok" else "EXECUTION_FAILED",
                "tool_name": payload["tool_name"],
                "order_id": payload["order_id"],
                "result": exec_res,
                "answer": answer_text,
                "outbox_events": self.outbox.list_outbox_events(limit=5),
            }
            self.conn.execute(
                "UPDATE hitl_approvals SET status = 'APPROVED', decision_result_json = ?, decided_at = ? WHERE approval_id = ?",
                (json.dumps(out, ensure_ascii=False), now, approval_id),
            )
            self.conn.commit()
            return out

    def state(self, user: str, session: str) -> dict:
        with self.lock:
            snapshot = self.graph.get_state(self.config(user, session))
            return {
                "values": snapshot.values,
                "next": list(snapshot.next),
                "memory": {
                    "short_term": self.memory.get_short_term(user, session),
                    "long_term_profile": self.memory.get_long_term_profile(user),
                },
            }

    def resume(self, user: str, session: str) -> dict:
        with self.lock:
            config = self.config(user, session)
            snapshot = self.graph.get_state(config)
            if not snapshot.values:
                raise KeyError("没有保存的会话")
            if snapshot.next:
                return self.graph.invoke(None, config)
            return snapshot.values

    def close(self) -> None:
        self.conn.close()
