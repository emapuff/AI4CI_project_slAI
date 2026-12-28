"""Tests for the fixed-point Rules-Only baseline."""

from __future__ import annotations

from ml.rules import ALERT_CUTOFF, RulesBaseline


def test_rules_baseline_uses_six_point_cutoff() -> None:
    baseline = RulesBaseline(alert_cutoff=6)
    row = {
        "txn_count_10m": 4,
        "amount_to_card_mean": 3.0,
        "device_new_for_card": True,
        "ctx_login_anomaly_1h": True,
        "ctx_vpn_proxy_1h": False,
        "ip_country_mismatch": False,
        "distinct_merchants_1h": 1,
        "ctx_new_device_1h": False,
        "shipping_country_mismatch": False,
        "amount_sum_1h": 100.0,
    }
    action, score, fired = baseline.decide(row)
    assert score == 6
    assert action == "ALERT_USER"
    assert fired["rapid_card_activity"] == 2
    assert fired["amount_out_of_character"] == 1
    assert fired["new_device_login_anomaly"] == 2


def test_rules_baseline_alerts_at_cutoff() -> None:
    baseline = RulesBaseline(
        alert_cutoff=6,
        amount_sum_1h_p99=100.0,
    )
    row = {
        "txn_count_10m": 4,
        "amount_to_card_mean": 3.0,
        "device_new_for_card": True,
        "ctx_login_anomaly_1h": True,
        "ctx_vpn_proxy_1h": False,
        "ip_country_mismatch": False,
        "distinct_merchants_1h": 1,
        "ctx_new_device_1h": False,
        "shipping_country_mismatch": False,
        "amount_sum_1h": 150.0,
    }
    action, score, fired = baseline.decide(row)
    assert ALERT_CUTOFF == 6
    assert score == 8
    assert action == "ALERT_USER"
    assert fired["top_one_percent_1h_spend"] == 2


def test_unknown_context_does_not_fire_context_rules() -> None:
    baseline = RulesBaseline()
    row = {
        "txn_count_10m": 0,
        "amount_to_card_mean": None,
        "device_new_for_card": None,
        "ctx_login_anomaly_1h": None,
        "ctx_vpn_proxy_1h": None,
        "ip_country_mismatch": None,
        "distinct_merchants_1h": 0,
        "ctx_new_device_1h": False,
        "shipping_country_mismatch": False,
        "amount_sum_1h": 10.0,
    }
    action, score, fired = baseline.decide(row)
    assert action == "ALLOW"
    assert score == 0
    assert fired == {}


def test_four_point_cutoff_is_configurable() -> None:
    baseline = RulesBaseline(alert_cutoff=4)
    row = {
        "txn_count_10m": 0,
        "amount_to_card_mean": None,
        "device_new_for_card": None,
        "ctx_login_anomaly_1h": None,
        "ctx_vpn_proxy_1h": None,
        "ip_country_mismatch": None,
        "distinct_merchants_1h": 3,
        "ctx_new_device_1h": False,
        "shipping_country_mismatch": True,
        "amount_sum_1h": 10.0,
    }
    action, score, _ = baseline.decide(row)
    assert score == 2
    assert action == "ALLOW"
