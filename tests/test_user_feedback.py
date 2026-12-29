from datetime import datetime, timedelta, timezone

import pytest

from closed_loop.user_feedback import UserFeedbackSimulator


ALERT_AT = datetime(2026, 12, 14, tzinfo=timezone.utc)


def test_replies_are_seeded_and_follow_simulated_truth():
    def make():
        return UserFeedbackSimulator(
            seed=41, no_response_probability=0, response_delay_seconds=(2, 30)
        )

    first, second = make(), make()
    for is_fraud in (True, False):
        a = first.reply(is_fraud=is_fraud, alert_at=ALERT_AT, expires_at=ALERT_AT + timedelta(minutes=5))
        b = second.reply(is_fraud=is_fraud, alert_at=ALERT_AT, expires_at=ALERT_AT + timedelta(minutes=5))
        assert a == b
        assert a is not None
        assert a.action == ("CANCEL" if is_fraud else "ALLOW")
        assert ALERT_AT < a.at < ALERT_AT + timedelta(minutes=5)


def test_no_response_and_reply_after_timeout_both_produce_no_reply():
    missed = UserFeedbackSimulator(
        seed=1, no_response_probability=1, response_delay_seconds=(2, 2)
    )
    assert missed.reply(
        is_fraud=True, alert_at=ALERT_AT, expires_at=ALERT_AT + timedelta(minutes=5)
    ) is None

    too_slow = UserFeedbackSimulator(
        seed=1, no_response_probability=0, response_delay_seconds=(300, 300)
    )
    assert too_slow.reply(
        is_fraud=False, alert_at=ALERT_AT, expires_at=ALERT_AT + timedelta(minutes=5)
    ) is None


@pytest.mark.parametrize(
    "config",
    [
        {"user_feedback": {"no_response_probability": 1.1}},
        {"user_feedback": {"response_delay_seconds": [0, 2]}},
        {"user_feedback": {"response_delay_seconds": [3, 2]}},
        {"user_feedback": {"response_delay_seconds": [1]}},
    ],
)
def test_invalid_user_feedback_config_is_rejected(config):
    with pytest.raises(ValueError):
        UserFeedbackSimulator.from_config(config, seed=1)
