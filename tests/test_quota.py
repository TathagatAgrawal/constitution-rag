"""Tests for the quota ledger and quota-error classification."""

import pytest

from constitution_rag import config
from constitution_rag.llm.gemini import classify_quota_error
from constitution_rag.llm.quota import QuotaExhausted, QuotaLedger


class FakeClock:
    """A controllable clock; sleeping advances time."""

    def __init__(self, start=1_800_000_000.0):
        """Start at a fixed timestamp."""
        self.now = start
        self.slept = 0.0

    def time(self):
        """Return the current fake time."""
        return self.now

    def sleep(self, seconds):
        """Advance the fake time."""
        self.now += seconds
        self.slept += seconds


@pytest.fixture
def ledger(tmp_path):
    """Return a ledger with a 10/min, 25/day limit on the embedding model."""
    cfg = config.load()
    cfg.rate_limits.gemini["gemini-embedding-001"].rpm = 10
    cfg.rate_limits.gemini["gemini-embedding-001"].rpd = 25
    clock = FakeClock()
    return QuotaLedger(cfg, tmp_path / "quota.json", clock=clock.time, sleep=clock.sleep), clock


def test_per_minute_limit_waits(ledger):
    """Exceeding the per-minute budget (after the 90% margin) sleeps instead of failing."""
    led, clock = ledger
    led.acquire("gemini", "gemini-embedding-001", 9)
    assert clock.slept == 0
    led.acquire("gemini", "gemini-embedding-001", 1)
    assert clock.slept > 59


def test_daily_limit_raises_and_persists(ledger, tmp_path):
    """Hitting the daily budget raises; counts survive a new ledger instance."""
    led, clock = ledger
    for _ in range(2):
        led.acquire("gemini", "gemini-embedding-001", 9)
        clock.sleep(61)
    with pytest.raises(QuotaExhausted):
        led.acquire("gemini", "gemini-embedding-001", 9)
    again = QuotaLedger(led.cfg, tmp_path / "quota.json", clock=clock.time, sleep=clock.sleep)
    assert again.used_today("gemini", "gemini-embedding-001") == 18


def test_unconfigured_model_is_refused(ledger):
    """A model without limits cannot be called."""
    from constitution_rag.llm.quota import LimitsNotConfigured

    led, _ = ledger
    led.cfg.rate_limits.gemini["gemini-3.8-flash"].rpm = None
    with pytest.raises(LimitsNotConfigured):
        led.acquire("gemini", "gemini-3.8-flash")


def test_classify_quota_errors():
    """Per-minute and per-day 429s are told apart, with the API's retry delay."""
    minute = "Quota exceeded ... description: Embed content requests per minute limit exceeded. Please retry in 27.94s."
    day = "Quota exceeded for metric ... requests per day limit exceeded. Please retry in 3600s."
    assert classify_quota_error(minute) == ("per_minute", 27.94)
    assert classify_quota_error(day)[0] == "per_day"


def test_two_ledgers_share_counts(tmp_path):
    """Regression: two processes (here, two ledger objects) on one file add up instead of overwriting."""
    cfg = config.load()
    cfg.rate_limits.gemini["gemini-embedding-001"].rpm = 1000
    cfg.rate_limits.gemini["gemini-embedding-001"].rpd = 1000
    a = QuotaLedger(cfg, tmp_path / "quota.json")
    b = QuotaLedger(cfg, tmp_path / "quota.json")
    a.acquire("gemini", "gemini-embedding-001", 3)
    b.acquire("gemini", "gemini-embedding-001", 4)
    a.acquire("gemini", "gemini-embedding-001", 1)
    assert a.used_today("gemini", "gemini-embedding-001") == 8
    assert b.used_today("gemini", "gemini-embedding-001") == 8
