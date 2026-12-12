from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import time
from typing import Literal

ClockMode = Literal["fast", "realtime"]


def ensure_utc(dt: datetime) -> datetime:
    """Normalize a datetime to timezone-aware UTC."""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def parse_utc_iso(value: str | datetime) -> datetime:
    """Parse an ISO 8601 timestamp string (including trailing 'Z') into UTC."""
    if isinstance(value, datetime):
        return ensure_utc(value)
    normalized = value.strip()
    if normalized.endswith("Z"):
        normalized = normalized[:-1] + "+00:00"
    return ensure_utc(datetime.fromisoformat(normalized))


def format_utc_iso_ms(dt: datetime) -> str:
    """Format a UTC datetime as ISO 8601 with milliseconds and trailing 'Z'."""
    utc_dt = ensure_utc(dt)
    millis = utc_dt.microsecond // 1000
    base = utc_dt.strftime("%Y-%m-%dT%H:%M:%S")
    return f"{base}.{millis:03d}Z"


@dataclass
class SimulatedClock:
    """UTC simulated clock stepping in fixed intervals."""

    now: datetime
    step_seconds: float = 1.0
    mode: ClockMode = "fast"
    end_time: datetime | None = None
    _last_wall_tick: float | None = None

    def __post_init__(self) -> None:
        if self.step_seconds <= 0:
            raise ValueError("step_seconds must be positive")
        self.now = ensure_utc(self.now)
        if self.end_time is not None:
            self.end_time = ensure_utc(self.end_time)

    @classmethod
    def from_config(
        cls,
        start_time: str | datetime,
        step_seconds: float = 1.0,
        mode: ClockMode = "fast",
        duration_hours: float | None = None,
    ) -> SimulatedClock:
        start_dt = parse_utc_iso(start_time)
        end_dt = (
            start_dt + timedelta(hours=duration_hours)
            if duration_hours is not None
            else None
        )
        return cls(
            now=start_dt,
            step_seconds=step_seconds,
            mode=mode,
            end_time=end_dt,
        )

    @property
    def step_delta(self) -> timedelta:
        return timedelta(seconds=self.step_seconds)

    def has_next_step(self) -> bool:
        if self.end_time is None:
            return True
        return self.now < self.end_time

    def tick(self) -> datetime:
        """Advance simulated time by one step and pace if in realtime mode."""
        if self.mode == "realtime":
            now_wall = time.monotonic()
            if self._last_wall_tick is not None:
                elapsed = now_wall - self._last_wall_tick
                remaining = self.step_seconds - elapsed
                if remaining > 0:
                    time.sleep(remaining)
            self._last_wall_tick = time.monotonic()

        next_dt = self.now + self.step_delta
        if self.end_time is not None and next_dt > self.end_time:
            self.now = self.end_time
        else:
            self.now = next_dt
        return self.now