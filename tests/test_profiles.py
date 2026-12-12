from __future__ import annotations

import numpy as np

from simulator.profiles import build_population


def test_build_population_deterministic() -> None:
    cis_cal = {
        "amount": {"quantiles": {"0.5": 50.0, "0.75": 100.0}},
        "device_identity_coverage": {"any_device_field_present_rate": 0.25},
    }
    ecom_cal = {
        "signals": {
            "vpn_proxy_gap_fill": {"normal_rate": 0.078},
            "new_device_before_purchase": {"normal_rate": 0.194},
            "login_anomaly": {"normal_rate": 0.299},
        }
    }

    ch1, cards1 = build_population(
        rng=np.random.default_rng(123),
        n_cardholders=25,
        cis_calibration=cis_cal,
        ecommerce_calibration=ecom_cal,
    )
    ch2, cards2 = build_population(
        rng=np.random.default_rng(123),
        n_cardholders=25,
        cis_calibration=cis_cal,
        ecommerce_calibration=ecom_cal,
    )

    assert ch1 == ch2
    assert cards1 == cards2
    assert len(ch1) == 25
    assert len(cards1) >= 25
    for user_id, ch in ch1.items():
        assert len(ch.card_ids) >= 1
        for cid in ch.card_ids:
            assert cards1[cid].user_id == user_id