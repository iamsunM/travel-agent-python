from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone


def _estimate_tokens(text: str) -> int:
    """Approximate token counter (~1.5 chars per token for mixed Chinese/English)."""
    if not text:
        return 0
    return max(1, int(len(text) / 1.5))


class TieredMemoryStore:
    """
    Production-pattern Two-Scope Memory Store (SQLite-backed for zero-config local execution,
    directly mirroring Redis short-term + MySQL/Vector long-term production layout):

    1. Short-term Session Memory (3-tier):
       - Recent verbatim window (last N turns, e.g., 4 turns)
       - Sliding window summary (compressed older turns -> prevents token bloat)
       - Structured slot state (stored independently in LangGraph state / conditions)

    2. Long-term User Memory (cross-session, strict user_id isolation):
       - Structured profile preferences (home_city, cabin_pref, hotel_pref, member_tier)
       - Extracted semantic facts with ADD/UPDATE conflict merging
    """

    DEFAULT_PROFILES: dict[str, dict] = {
        "alice": {
            "member_tier": "白金会员",
            "home_city": "上海",
            "hotel_preference": "近地铁/无烟房",
            "dietary_or_travel_notes": ["不坐凌晨红眼航班"],
        },
        "bob": {
            "member_tier": "黄金会员",
            "home_city": "苏州",
            "hotel_preference": "高性价比商务酒店",
            "dietary_or_travel_notes": [],
        },
    }

    def __init__(self, conn: sqlite3.Connection, window_size: int = 4):
        self.conn = conn
        self.window_size = window_size
        self._init_tables()

    def _init_tables(self) -> None:
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS session_memory (
                user TEXT NOT NULL,
                session_id TEXT NOT NULL,
                recent_turns TEXT NOT NULL,
                summary TEXT NOT NULL,
                total_turns INTEGER NOT NULL DEFAULT 0,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (user, session_id)
            )
            """
        )
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS user_long_term_memory (
                user TEXT PRIMARY KEY,
                profile_json TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        self.conn.commit()

    def get_long_term_profile(self, user: str) -> dict:
        row = self.conn.execute(
            "SELECT profile_json FROM user_long_term_memory WHERE user = ?",
            (user,),
        ).fetchone()
        if row:
            return json.loads(row[0])
        base = json.loads(json.dumps(self.DEFAULT_PROFILES.get(user, {
            "member_tier": "普通会员",
            "home_city": None,
            "hotel_preference": None,
            "dietary_or_travel_notes": [],
        }), ensure_ascii=False))
        self.save_long_term_profile(user, base)
        return base

    def save_long_term_profile(self, user: str, profile: dict) -> None:
        now = datetime.now(timezone.utc).isoformat()
        self.conn.execute(
            """
            INSERT INTO user_long_term_memory (user, profile_json, updated_at)
            VALUES (?, ?, ?)
            ON CONFLICT(user) DO UPDATE SET profile_json = excluded.profile_json, updated_at = excluded.updated_at
            """,
            (user, json.dumps(profile, ensure_ascii=False), now),
        )
        self.conn.commit()

    def merge_long_term_preference(self, user: str, note: str | None = None, home_city: str | None = None, hotel_pref: str | None = None) -> dict:
        """ADD / UPDATE conflict-merging for long-term user preferences."""
        profile = self.get_long_term_profile(user)
        changed = False
        if home_city and profile.get("home_city") != home_city:
            profile["home_city"] = home_city
            changed = True
        if hotel_pref and profile.get("hotel_preference") != hotel_pref:
            profile["hotel_preference"] = hotel_pref
            changed = True
        if note:
            notes: list[str] = profile.setdefault("dietary_or_travel_notes", [])
            if note not in notes:
                notes.append(note)
                changed = True
        if changed:
            self.save_long_term_profile(user, profile)
        return profile

    def get_short_term(self, user: str, session_id: str) -> dict:
        row = self.conn.execute(
            "SELECT recent_turns, summary, total_turns FROM session_memory WHERE user = ? AND session_id = ?",
            (user, session_id),
        ).fetchone()
        if not row:
            return {"recent_turns": [], "summary": "", "total_turns": 0}
        return {
            "recent_turns": json.loads(row[0]),
            "summary": row[1],
            "total_turns": row[2],
        }

    def append_turn(
        self,
        user: str,
        session_id: str,
        user_message: str,
        assistant_answer: str,
        summarizer=None,
    ) -> dict:
        mem = self.get_short_term(user, session_id)
        turns: list[dict] = mem["recent_turns"]
        summary: str = mem["summary"]
        total_turns: int = mem["total_turns"] + 1

        turns.append({"user": user_message, "assistant": assistant_answer})
        if len(turns) > self.window_size:
            overflow = turns[:-self.window_size]
            turns = turns[-self.window_size:]
            if summarizer:
                summary = summarizer(summary, overflow)
            else:
                snippets = [f"用户曾提:{t['user'][:40]}" for t in overflow]
                summary = (summary + "；" if summary else "") + "；".join(snippets)
                if len(summary) > 300:
                    summary = summary[-300:]

        now = datetime.now(timezone.utc).isoformat()
        self.conn.execute(
            """
            INSERT INTO session_memory (user, session_id, recent_turns, summary, total_turns, updated_at)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(user, session_id) DO UPDATE SET
                recent_turns = excluded.recent_turns,
                summary = excluded.summary,
                total_turns = excluded.total_turns,
                updated_at = excluded.updated_at
            """,
            (user, session_id, json.dumps(turns, ensure_ascii=False), summary, total_turns, now),
        )
        self.conn.commit()
        return {"recent_turns": turns, "summary": summary, "total_turns": total_turns}

    def estimate_context_savings(self, short_term: dict, raw_tool_chars: int, pruned_tool_chars: int) -> dict:
        """Compare naive full-history + raw-payload prompt vs tiered-memory + pruned-payload prompt."""
        recent_text = json.dumps(short_term.get("recent_turns", []), ensure_ascii=False)
        summary_text = short_term.get("summary", "")
        total_turns = max(1, short_term.get("total_turns", 1))
        overflow_turns = max(0, total_turns - len(short_term.get("recent_turns", [])))

        naive_history_tokens = _estimate_tokens(recent_text) + overflow_turns * 220
        tiered_history_tokens = _estimate_tokens(recent_text) + _estimate_tokens(summary_text)

        raw_tool_tokens = int(raw_tool_chars / 1.5)
        pruned_tool_tokens = int(pruned_tool_chars / 1.5)

        baseline = max(1, 450 + naive_history_tokens + raw_tool_tokens)
        optimized = max(1, 450 + tiered_history_tokens + pruned_tool_tokens)
        saved_pct = max(0.0, round((baseline - optimized) / baseline * 100.0, 1))
        return {
            "baseline_tokens": baseline,
            "optimized_tokens": optimized,
            "saved_tokens": max(0, baseline - optimized),
            "saved_pct": saved_pct,
        }
