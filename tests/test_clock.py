from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from simulator.clock import SimulatedClock, format_utc_iso_ms, parse_utc_iso


def test_parse_and_format_utc_iso_ms() -> None:
    dt = parse_utc_iso("2026-12-14T08:15:30Z")
    assert dt.tzinfo == timezone.utc
    assert format_utc_iso_ms(dt) == "2026-12-14T08:15:30.000Z"

    dt_ms = datetime(2026, 12, 14, 8, 15, 30, 456789, tzinfo=timezone.utc)
    assert format_utc_iso_ms(dt_ms) == "2026-12-14T08:15:30.456Z"


def test_clock_steps_and_duration_bounds() -> None:
    clock = SimulatedClock.from_config(
        start_time="2026-12-14T00:00:00Z",
        step_seconds=10,
        mode="fast",
        duration_hours=1 / 360,  # 10 seconds total -> 1 step
    )
    assert clock.has_next_step() is True
    new_now = clock.tick()
    assert new_now == datetime(2026, 12, 14, 0, 0, 10, tzinfo=timezone.utc)
    assert clock.has_next_step() is False


def test_clock_rejects_non_positive_step() -> None:
    with pytest.raises(ValueError):
        SimulatedClock(now=datetime.now(timezone.utc), step_seconds=0)