"""Seeded, in-memory cardholder responses to simulator alerts."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
import math
from typing import Literal

import numpy as np


@dataclass(frozen=True)
class SimulatedUserReply:
    action: Literal["ALLOW", "CANCEL"]
    at: datetime


class UserFeedbackSimulator:
    """Generate repeatable replies without changing the engine's other random streams."""

    def __init__(
        self,
        *,
        seed: int,
        no_response_probability: float,
        response_delay_seconds: tuple[float, float],
    ) -> None:
        low, high = response_delay_seconds
        if not math.isfinite(no_response_probability) or not 0 <= no_response_probability <= 1:
            raise ValueError("user_feedback.no_response_probability must be between 0 and 1")
        if not math.isfinite(low) or not math.isfinite(high) or low <= 0 or high < low:
            raise ValueError("user_feedback.response_delay_seconds must be two positive, ordered values")
        self.no_response_probability = no_response_probability
        self.response_delay_seconds = (low, high)
        self._rng = np.random.default_rng(np.random.SeedSequence([seed, 0x5420]))

    @classmethod
    def from_config(cls, config: dict, seed: int) -> UserFeedbackSimulator:
        feedback = config.get("user_feedback") or {}
        delay = feedback.get("response_delay_seconds", [2.0, 30.0])
        if not isinstance(delay, (list, tuple)) or len(delay) != 2:
            raise ValueError("user_feedback.response_delay_seconds must contain [minimum, maximum]")
        return cls(
            seed=seed,
            no_response_probability=float(feedback.get("no_response_probability", 0.10)),
            response_delay_seconds=(float(delay[0]), float(delay[1])),
        )

    def reply(
        self,
        *,
        is_fraud: bool,
        alert_at: datetime,
        expires_at: datetime,
    ) -> SimulatedUserReply | None:
        if self._rng.random() < self.no_response_probability:
            return None
        delay = float(self._rng.uniform(*self.response_delay_seconds))
        at = alert_at + timedelta(seconds=delay)
        if at >= expires_at:
            return None
        return SimulatedUserReply(action="CANCEL" if is_fraud else "ALLOW", at=at)
