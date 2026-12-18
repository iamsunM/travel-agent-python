from __future__ import annotations

import os
import time
from collections import deque
from dataclasses import dataclass, field


@dataclass
class TurnMetrics:
    trace_id: str
    user: str
    session_id: str
    intent: str
    model_tier: str
    ttft_ms: float
    total_ms: float
    baseline_tokens: int
    optimized_tokens: int
    saved_pct: float
    stage: str
    tools_called: list[str] = field(default_factory=list)
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict:
        return {
            "trace_id": self.trace_id,
            "user": self.user,
            "session_id": self.session_id,
            "intent": self.intent,
            "model_tier": self.model_tier,
            "ttft_ms": round(self.ttft_ms, 1),
            "total_ms": round(self.total_ms, 1),
            "baseline_tokens": self.baseline_tokens,
            "optimized_tokens": self.optimized_tokens,
            "saved_pct": self.saved_pct,
            "stage": self.stage,
            "tools_called": self.tools_called,
            "timestamp": self.timestamp,
        }


class ObservabilityRecorder:
    """
    Langfuse-compatible observability recorder.
    - Always keeps local in-memory ring buffer for live Demo UI & `/metrics` inspection.
    - Automatically forwards traces to Langfuse if LANGFUSE_PUBLIC_KEY & LANGFUSE_SECRET_KEY are set.
    """

    def __init__(self, maxlen: int = 200):
        self._history: deque[TurnMetrics] = deque(maxlen=maxlen)
        self._langfuse = self._init_langfuse()

    def _init_langfuse(self):
        pub = os.environ.get("LANGFUSE_PUBLIC_KEY")
        sec = os.environ.get("LANGFUSE_SECRET_KEY")
        if not (pub and sec):
            return None
        try:
            from langfuse import Langfuse  # type: ignore

            return Langfuse(
                public_key=pub,
                secret_key=sec,
                host=os.environ.get("LANGFUSE_HOST", "https://cloud.langfuse.com"),
            )
        except Exception:
            return None

    @property
    def langfuse_enabled(self) -> bool:
        return self._langfuse is not None

    def record(self, metrics: TurnMetrics) -> None:
        self._history.append(metrics)
        if self._langfuse:
            try:
                self._langfuse.trace(
                    id=metrics.trace_id,
                    name="travel_agent_turn",
                    user_id=metrics.user,
                    session_id=metrics.session_id,
                    metadata=metrics.to_dict(),
                )
            except Exception:
                pass

    def summary(self) -> dict:
        items = list(self._history)
        if not items:
            return {
                "langfuse_enabled": self.langfuse_enabled,
                "total_turns": 0,
                "avg_ttft_ms": 0.0,
                "avg_total_ms": 0.0,
                "avg_token_saved_pct": 0.0,
                "model_tier_distribution": {},
                "recent_traces": [],
            }
        tier_counts: dict[str, int] = {}
        for m in items:
            tier_counts[m.model_tier] = tier_counts.get(m.model_tier, 0) + 1
        return {
            "langfuse_enabled": self.langfuse_enabled,
            "total_turns": len(items),
            "avg_ttft_ms": round(sum(m.ttft_ms for m in items) / len(items), 1),
            "avg_total_ms": round(sum(m.total_ms for m in items) / len(items), 1),
            "avg_token_saved_pct": round(sum(m.saved_pct for m in items) / len(items), 1),
            "model_tier_distribution": tier_counts,
            "recent_traces": [m.to_dict() for m in items[-10:]][::-1],
        }
