"""Live traffic stats for the health dashboard: the last N chat turns, in memory.

Per instance and reset on restart. Cloud Logging keeps the full history (every turn is
logged as JSON), so this is the "right now" view, not the system of record.
"""

from __future__ import annotations

import statistics
import threading
import time
from collections import Counter, deque
from dataclasses import asdict, dataclass


@dataclass
class Turn:
    ts: float
    latency_ms: int
    first_token_ms: int | None
    tokens: int
    tool_calls: int
    streaming: bool
    error: bool = False
    refusal: bool = False
    verdict: str | None = None


def _pct(values: list[float], p: float) -> float | None:
    if not values:
        return None
    if len(values) == 1:
        return values[0]
    return round(statistics.quantiles(values, n=100, method="inclusive")[p - 1], 1)


class LiveStats:
    def __init__(self, maxlen: int = 1000):
        self._turns: deque[Turn] = deque(maxlen=maxlen)
        self._lock = threading.Lock()
        self.started = time.time()

    def record(self, turn: Turn) -> None:
        with self._lock:
            self._turns.append(turn)

    def reset(self) -> None:
        with self._lock:
            self._turns.clear()
            self.started = time.time()

    def summary(self, window_s: int = 24 * 3600) -> dict:
        now = time.time()
        with self._lock:
            turns = [t for t in self._turns if now - t.ts <= window_s]
        ok = [t for t in turns if not t.error]
        lat = [t.latency_ms for t in ok]
        ftt = [t.first_token_ms for t in ok if t.first_token_ms is not None]
        per_min = Counter(int((now - t.ts) // 60) for t in turns if now - t.ts < 3600)
        return {
            "since": self.started,
            "window_hours": window_s / 3600,
            "requests": len(turns),
            "errors": len(turns) - len(ok),
            "error_rate": round((len(turns) - len(ok)) / len(turns), 4) if turns else None,
            "latency_ms": {"p50": _pct(lat, 50), "p95": _pct(lat, 95)},
            "first_token_ms": {"p50": _pct(ftt, 50), "p95": _pct(ftt, 95)},
            "avg_tokens": round(statistics.fmean(t.tokens for t in ok), 1) if ok else None,
            "avg_tool_calls": round(statistics.fmean(t.tool_calls for t in ok), 2) if ok else None,
            "refusal_rate": round(sum(t.refusal for t in ok) / len(ok), 4) if ok else None,
            "verdicts": dict(Counter(t.verdict or "none" for t in ok)),
            "requests_per_minute": [per_min.get(m, 0) for m in range(59, -1, -1)],
            "recent": [asdict(t) for t in list(turns)[-10:]][::-1],
        }


LIVE = LiveStats()
