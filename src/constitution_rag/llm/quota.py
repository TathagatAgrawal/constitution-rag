"""Client-side quota ledger so free-tier limits are never exceeded.

Every provider call goes through :meth:`QuotaLedger.acquire`, which:

- refuses to call a model whose limits are not configured;
- waits when the per-minute limit (after the safety margin) would be exceeded;
- raises :class:`QuotaExhausted` once the per-day limit is reached, until the
  provider's reset (midnight Pacific time for Gemini).

Counts persist in ``data/state/quota.json`` so separate runs on the same day
share one budget. The provider's own counter is authoritative; this ledger keeps
us under it, and a provider 429 is also recorded as "exhausted for today".
"""

from __future__ import annotations

import json
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from constitution_rag.config import Settings

STATE_PATH = Path("data/state/quota.json")


class QuotaExhausted(RuntimeError):
    """The daily request budget for a model is used up."""


class LimitsNotConfigured(RuntimeError):
    """A model has no RPM/RPD values in config/settings.yaml."""


class QuotaLedger:
    """Tracks requests per model per day and per rolling minute."""

    def __init__(self, cfg: Settings, path: Path = STATE_PATH, clock=time.time, sleep=time.sleep) -> None:
        """Load persisted daily counts for the current reset period."""
        self.cfg = cfg
        self.path = path
        self.clock = clock
        self.sleep = sleep
        self.tz = ZoneInfo(cfg.rate_limits.reset_timezone)
        self.lock = threading.Lock()
        self.minute: dict[str, deque[float]] = {}
        self.state = self._load()

    def _day(self) -> str:
        """Return the current quota day in the reset timezone."""
        return datetime.fromtimestamp(self.clock(), self.tz).date().isoformat()

    def _load(self) -> dict:
        """Read the ledger file, discarding counts from earlier days."""
        if self.path.exists():
            data = json.loads(self.path.read_text())
            if data.get("day") == self._day():
                return data
        return {"day": self._day(), "used": {}, "exhausted": []}

    def _save(self) -> None:
        """Persist the ledger atomically."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, indent=2))
        tmp.replace(self.path)

    def _roll_day(self) -> None:
        """Reset counts when the quota day changes."""
        if self.state["day"] != self._day():
            self.state = {"day": self._day(), "used": {}, "exhausted": []}

    def used_today(self, provider: str, model: str) -> int:
        """Return requests recorded today for a model."""
        with self.lock:
            self._roll_day()
            return self.state["used"].get(f"{provider}:{model}", 0)

    def remaining_today(self, provider: str, model: str) -> int:
        """Return requests left today after the safety margin."""
        _, rpd = self._limits(provider, model)
        return max(0, rpd - self.used_today(provider, model))

    def _limits(self, provider: str, model: str) -> tuple[int, int]:
        """Return effective (rpm, rpd), refusing models without configured limits."""
        rpm, rpd = self.cfg.rate_limits.effective(provider, model)
        if rpm is None or rpd is None:
            raise LimitsNotConfigured(f"set rpm/rpd for {provider}:{model} in config/settings.yaml")
        return rpm, rpd

    def acquire(self, provider: str, model: str, n: int = 1) -> None:
        """Reserve n requests for a model, waiting for per-minute room if needed."""
        rpm, rpd = self._limits(provider, model)
        key = f"{provider}:{model}"
        with self.lock:
            self._roll_day()
            if key in self.state["exhausted"]:
                raise QuotaExhausted(f"{key}: provider reported quota exhausted today ({self.state['day']})")
            if self.state["used"].get(key, 0) + n > rpd:
                raise QuotaExhausted(f"{key}: daily budget of {rpd} requests used ({self.state['day']})")
            window = self.minute.setdefault(key, deque())
            while True:
                now = self.clock()
                while window and now - window[0] >= 60:
                    window.popleft()
                if len(window) + n <= rpm:
                    break
                self.sleep(60 - (now - window[0]) + 0.05)
            for _ in range(n):
                window.append(self.clock())
            self.state["used"][key] = self.state["used"].get(key, 0) + n
            self._save()

    def mark_exhausted(self, provider: str, model: str) -> None:
        """Record that the provider rejected a call for quota, for the rest of the day."""
        with self.lock:
            self._roll_day()
            key = f"{provider}:{model}"
            if key not in self.state["exhausted"]:
                self.state["exhausted"].append(key)
            self._save()
