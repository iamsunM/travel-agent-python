from __future__ import annotations

import json
import sqlite3
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Callable, Optional


@dataclass
class CircuitBreakerState:
    failures: int = 0
    opened_at: float | None = None


class ToolCircuitBreaker:
    """Per-tool lightweight circuit breaker protecting main orchestration from degraded suppliers."""

    def __init__(self, failure_threshold: int = 3, recovery_seconds: float = 30.0):
        self.failure_threshold = failure_threshold
        self.recovery_seconds = recovery_seconds
        self._states: dict[str, CircuitBreakerState] = {}

    def allow(self, tool_name: str) -> bool:
        st = self._states.get(tool_name)
        if not st or st.opened_at is None:
            return True
        if time.time() - st.opened_at >= self.recovery_seconds:
            return True  # half-open probe
        return False

    def record_success(self, tool_name: str) -> None:
        self._states[tool_name] = CircuitBreakerState(failures=0, opened_at=None)

    def record_failure(self, tool_name: str) -> None:
        st = self._states.setdefault(tool_name, CircuitBreakerState())
        st.failures += 1
        if st.failures >= self.failure_threshold:
            st.opened_at = time.time()

    def snapshot(self) -> dict[str, dict]:
        return {
            name: {"failures": st.failures, "open": st.opened_at is not None}
            for name, st in self._states.items()
        }


class OutboxStore:
    """
    Transactional Outbox + Order Snapshot + Write Idempotency store (SQLite).
    Mirrors production MySQL Outbox + RocketMQ asynchronous eventual consistency:
    - Order state mutation, snapshot, and outbox event commit atomically in one transaction.
    - Pending outbox events can be inspected and dispatched asynchronously.
    """

    INITIAL_ORDERS = [
        ("O100", "alice", "FLIGHT", "PAID", 1600.0, "上海 -> 三亚 (DEMO001, 2人)"),
        ("O101", "alice", "HOTEL", "PAID", 1280.0, "三亚海棠湾度假酒店 (2晚)"),
        ("O200", "bob", "FLIGHT", "PAID", 800.0, "苏州/上海 -> 成都 (DEMO002, 1人)"),
    ]

    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn
        self._init_tables()

    def _init_tables(self) -> None:
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS mock_orders (
                order_id TEXT PRIMARY KEY,
                owner TEXT NOT NULL,
                order_type TEXT NOT NULL,
                order_state TEXT NOT NULL,
                amount REAL NOT NULL,
                summary TEXT NOT NULL,
                last_idempotency_key TEXT,
                updated_at TEXT NOT NULL
            )
            """
        )
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS outbox_events (
                event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                aggregate_id TEXT NOT NULL,
                event_type TEXT NOT NULL,
                idempotency_key TEXT NOT NULL UNIQUE,
                payload_json TEXT NOT NULL,
                order_snapshot_json TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'PENDING',
                created_at TEXT NOT NULL,
                dispatched_at TEXT
            )
            """
        )
        now = datetime.now(timezone.utc).isoformat()
        for oid, owner, otype, state, amount, summary in self.INITIAL_ORDERS:
            self.conn.execute(
                """
                INSERT OR IGNORE INTO mock_orders
                (order_id, owner, order_type, order_state, amount, summary, last_idempotency_key, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, NULL, ?)
                """,
                (oid, owner, otype, state, amount, summary, now),
            )
        self.conn.commit()

    def get_order(self, order_id: str) -> dict | None:
        row = self.conn.execute(
            """
            SELECT order_id, owner, order_type, order_state, amount, summary, last_idempotency_key, updated_at
            FROM mock_orders WHERE order_id = ?
            """,
            (order_id,),
        ).fetchone()
        if not row:
            return None
        return {
            "order_id": row[0],
            "owner": row[1],
            "order_type": row[2],
            "order_state": row[3],
            "amount": row[4],
            "summary": row[5],
            "last_idempotency_key": row[6],
            "updated_at": row[7],
        }

    def find_outbox_by_key(self, idempotency_key: str) -> dict | None:
        row = self.conn.execute(
            """
            SELECT event_id, aggregate_id, event_type, idempotency_key, payload_json, order_snapshot_json, status, created_at
            FROM outbox_events WHERE idempotency_key = ?
            """,
            (idempotency_key,),
        ).fetchone()
        if not row:
            return None
        return {
            "event_id": row[0],
            "aggregate_id": row[1],
            "event_type": row[2],
            "idempotency_key": row[3],
            "payload": json.loads(row[4]),
            "order_snapshot": json.loads(row[5]),
            "status": row[6],
            "created_at": row[7],
        }

    def apply_order_transition_with_outbox(
        self,
        order_id: str,
        target_state: str,
        event_type: str,
        idempotency_key: str,
        reason: str,
        simulate_timeout_after_commit: bool = False,
    ) -> dict:
        """
        Atomically update order state + record snapshot + insert Outbox event.
        If simulate_timeout_after_commit=True, commits downstream mutation and THEN raises TimeoutError
        to authentically test Read-before-Retry recovery without duplicate side effects!
        """
        existing = self.find_outbox_by_key(idempotency_key)
        if existing:
            return {
                "status": "ok",
                "idempotent_hit": True,
                "order_id": order_id,
                "order_state": existing["order_snapshot"]["order_state"],
                "amount": existing["order_snapshot"]["amount"],
                "outbox_event_id": existing["event_id"],
                "mock": True,
            }

        order = self.get_order(order_id)
        if not order:
            return {"status": "not_found", "reason": "未找到订单", "mock": True}

        now = datetime.now(timezone.utc).isoformat()
        snapshot = {**order, "order_state": target_state, "updated_at": now}
        snapshot.pop("owner", None)
        payload = {"order_id": order_id, "from_state": order["order_state"], "to_state": target_state, "reason": reason}

        with self.conn:
            self.conn.execute(
                """
                UPDATE mock_orders
                SET order_state = ?, last_idempotency_key = ?, updated_at = ?
                WHERE order_id = ?
                """,
                (target_state, idempotency_key, now, order_id),
            )
            cursor = self.conn.execute(
                """
                INSERT INTO outbox_events
                (aggregate_id, event_type, idempotency_key, payload_json, order_snapshot_json, status, created_at)
                VALUES (?, ?, ?, ?, ?, 'PENDING', ?)
                """,
                (
                    order_id,
                    event_type,
                    idempotency_key,
                    json.dumps(payload, ensure_ascii=False),
                    json.dumps(snapshot, ensure_ascii=False),
                    now,
                ),
            )
            event_id = cursor.lastrowid

        if simulate_timeout_after_commit:
            raise TimeoutError("模拟下游已受理但网络回包超时（执行结果未知）")

        return {
            "status": "ok",
            "idempotent_hit": False,
            "order_id": order_id,
            "order_state": target_state,
            "amount": order["amount"],
            "outbox_event_id": event_id,
            "mock": True,
        }

    def list_outbox_events(self, limit: int = 20) -> list[dict]:
        rows = self.conn.execute(
            """
            SELECT event_id, aggregate_id, event_type, idempotency_key, payload_json, status, created_at, dispatched_at
            FROM outbox_events ORDER BY event_id DESC LIMIT ?
            """,
            (limit,),
        ).fetchall()
        return [
            {
                "event_id": r[0],
                "aggregate_id": r[1],
                "event_type": r[2],
                "idempotency_key": r[3],
                "payload": json.loads(r[4]),
                "status": r[5],
                "created_at": r[6],
                "dispatched_at": r[7],
            }
            for r in rows
        ]

    def dispatch_pending_events(self) -> int:
        """Simulated RocketMQ Outbox relay worker marking PENDING events as PUBLISHED."""
        now = datetime.now(timezone.utc).isoformat()
        with self.conn:
            cur = self.conn.execute(
                "UPDATE outbox_events SET status = 'PUBLISHED', dispatched_at = ? WHERE status = 'PENDING'",
                (now,),
            )
            return cur.rowcount


def execute_write_with_read_before_retry(
    action: Callable[[], dict],
    status_checker: Callable[[], Optional[dict]],
    max_retries: int = 2,
) -> dict:
    """
    Production Read-before-Retry pattern for non-idempotent / high-risk write tools:
    On TimeoutError (ambiguous outcome), NEVER blindly retry; ALWAYS query downstream state first.
    """
    for attempt in range(1, max_retries + 1):
        try:
            return action()
        except TimeoutError:
            checked = status_checker()
            if checked is not None:
                return {
                    **checked,
                    "recovered_via": "read_before_retry",
                    "duplicate_prevented": True,
                }
            if attempt == max_retries:
                return {
                    "status": "timeout",
                    "reason": "写请求超时且反查未确认，已转入定时补偿对账队列",
                    "recovered_via": "compensation_queued",
                }
            time.sleep(0.05 * (2 ** (attempt - 1)))
    return {"status": "error", "reason": "未知执行状态"}
