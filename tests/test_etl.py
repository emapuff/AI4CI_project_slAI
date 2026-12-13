"""Offline ETL: point-in-time features, label join and leakage checks."""
from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import pytest

from etl.features import FEATURE_NAMES, FeatureBuilder
from etl.labels import resolve_labels
from etl.loader import MissingIngestTime, dedupe, load_table, write_table
from etl.pipeline import build_features, build_training_table, run
from simulator.clock import format_utc_iso_ms, parse_utc_iso
from simulator.context_stream import generate as context_generate
from simulator.engine import SimulationEngine
from simulator.labels import write_labels
from simulator.profiles import load_yaml
from simulator.scenarios import build_handlers

REPO = Path(__file__).resolve().parents[1]


def ts(s: str) -> str:
    return f"2026-12-14T{s}.000Z"


def txn(eid, event, ingest=None, card="c1", amount=10.0, **kw):
    r = {"stream": "transactions.raw", "event_id": eid, "card_id": card, "user_id": "u1",
         "event_time": ts(event), "ingest_time": ts(ingest or event), "amount": amount,
         "billing_country": "FR", "ip_country": "FR", "shipping_country": "FR",
         "device_hash": "d1", "merchant_id": "m1", "channel": "W", "merchant_category": "x"}
    r.update(kw)
    return r


def ctx(eid, event, ingest=None, card="c1", **flags):
    r = {"stream": "user.context.events", "event_id": eid, "card_id": card, "user_id": "u1",
         "event_time": ts(event), "ingest_time": ts(ingest or event),
         "vpn_proxy": False, "new_device": False, "login_anomaly": False}
    r.update(flags)
    return r


def by_id(rows):
    return {r["event_id"]: r for r in rows}


# -- point-in-time rule on hand-made records ------------------------------

def test_features_use_only_earlier_transactions():
    t = [txn("a", "09:50:00", amount=20), txn("b", "09:55:00", amount=25),
         txn("c", "10:00:00", amount=900), txn("d", "10:02:00"), txn("e", "10:05:00")]
    rows = by_id(build_features(t, []))
    c = rows["c"]
    assert c["txn_count_1h"] == 2  # a, b -- not d, e (future), not c itself
    assert c["amount_sum_1h"] == 45.0
    assert c["card_amount_mean"] == 22.5
    assert c["amount_to_card_mean"] == 40.0
    assert c["seconds_since_last_txn"] == 300.0
    assert rows["a"]["txn_count_1h"] == 0
    assert rows["a"]["card_amount_mean"] is None  # unknown, not 0


def test_late_context_counts_only_after_it_arrives():
    # happened 09:58, arrived 10:07
    c = [ctx("x", "09:58:00", ingest="10:07:00", new_device=True)]
    t = [txn("t1", "10:00:00"), txn("t2", "10:10:00")]
    rows = by_id(build_features(t, c))
    assert rows["t1"]["ctx_new_device_1h"] is False
    assert rows["t1"]["seconds_since_last_context"] is None
    assert rows["t2"]["ctx_new_device_1h"] is True
    assert rows["t2"]["seconds_since_last_context"] == 720.0  # measured on event_time


def test_late_transaction_counts_only_after_it_arrives():
    t = [txn("late", "09:59:00", ingest="10:01:00"), txn("t1", "10:00:00"), txn("t2", "10:02:00")]
    rows = by_id(build_features(t, []))
    assert rows["t1"]["txn_count_10m"] == 0
    assert rows["t2"]["txn_count_10m"] == 2  # the late one has arrived by now, plus t1
    assert rows["late"]["score_time"] == ts("10:01:00")


def test_same_instant_context_counts_same_instant_transaction_does_not():
    c = [ctx("x", "10:00:00", login_anomaly=True)]
    t = [txn("t1", "10:00:00"), txn("t2", "10:00:00")]
    rows = by_id(build_features(t, c))
    for eid in ("t1", "t2"):
        assert rows[eid]["ctx_login_anomaly_1h"] is True
        assert rows[eid]["txn_count_10m"] == 0


def test_windows_and_new_device():
    t = [txn("a", "08:00:00"), txn("b", "09:30:00"), txn("c", "10:00:00", device_hash="d2")]
    c = [ctx("x", "08:30:00", vpn_proxy=True)]
    r = by_id(build_features(t, c))["c"]
    assert (r["txn_count_10m"], r["txn_count_1h"], r["txn_count_24h"]) == (0, 1, 2)
    assert r["device_new_for_card"] is True
    assert r["ctx_vpn_proxy_1h"] is False  # 08:30 is outside the 1h window
    assert r["ctx_events_24h"] == 1


def test_every_row_has_every_feature():
    rows = build_features([txn("a", "10:00:00")], [])
    assert set(FEATURE_NAMES) <= set(rows[0])


def test_missing_ingest_time_is_refused(tmp_path):
    rec = txn("a", "10:00:00")
    del rec["ingest_time"]
    write_table([rec], tmp_path / "transactions.raw.jsonl")
    with pytest.raises(MissingIngestTime):
        load_table("transactions", tmp_path)


def test_dedupe_keeps_first_arrival():
    rows = dedupe([txn("a", "10:00:00", ingest="10:00:05"), txn("a", "10:00:00")])
    assert len(rows) == 1 and rows[0]["ingest_time"] == ts("10:00:00")


# -- label join -------------------------------------------------------------

def _lab(eid, label, when, source="fraud_report"):
    return {"label_id": "l_" + eid + when, "event_id": eid, "card_id": "c1",
            "label": label, "label_source": source, "label_time": when}


def test_labels_known_only_by_as_of():
    rows = [{"event_id": "a", "event_time": ts("10:00:00")}]
    labels = [_lab("a", "fraud", "2026-12-20T00:00:00.000Z")]
    before = resolve_labels(rows, labels, parse_utc_iso("2026-12-18T00:00:00Z"), 30)
    after = resolve_labels(rows, labels, parse_utc_iso("2026-12-21T00:00:00Z"), 30)
    assert before[0]["label"] == "pending" and before[0]["is_fraud"] is None
    assert after[0]["label"] == "fraud" and after[0]["is_fraud"] == 1


def test_maturity_uncertain_and_latest_definite():
    rows = [{"event_id": e, "event_time": ts("10:00:00")} for e in ("ok", "unc", "fix")]
    labels = [
        _lab("unc", "uncertain", "2026-12-14T10:05:00.000Z", "alert_timeout"),
        _lab("fix", "legit", "2026-12-14T10:01:00.000Z", "alert_reply"),
        _lab("fix", "fraud", "2026-12-20T00:00:00.000Z"),
    ]
    out = by_id(resolve_labels(rows, labels, parse_utc_iso("2027-01-20T00:00:00Z"), 30))
    assert (out["ok"]["label"], out["ok"]["label_source"]) == ("legit", "matured")
    assert out["unc"]["label"] == "uncertain"  # a timeout is not proof either way
    assert out["fix"]["label"] == "fraud"  # later report corrects the earlier reply


# -- leakage and parity on a real engine run --------------------------------

@pytest.fixture(scope="module")
def sim_run(tmp_path_factory):
    out = tmp_path_factory.mktemp("week2")
    cfg = load_yaml(REPO / "config" / "simulator.yaml")
    cfg["engine"].update(seed=7, n_cardholders=3000, duration_hours=40 / 60)
    cfg["fraud_scenarios"]["fraud_rate"] = 0.03
    engine = SimulationEngine.from_config(
        cfg, scenarios=build_handlers(cfg["fraud_scenarios"]),
        context_generator=context_generate, output_dir=out,
    )
    online = FeatureBuilder()
    online_rows = []
    n_txn = n_ctx = 0
    while engine.clock.has_next_step():
        now = engine.clock.now
        engine.step()
        # what the online processor would receive in this instant
        batch = engine._transactions_sink[n_txn:] + engine._context_sink[n_ctx:]
        n_txn, n_ctx = len(engine._transactions_sink), len(engine._context_sink)
        if batch:
            online_rows.extend(online.process_batch(batch, now))
    engine.write_jsonl_sinks()
    write_labels(out, cfg)
    return {"out": out, "cfg": cfg, "end": engine.clock.now, "online": online_rows}


def test_engine_stamps_ingest_time(sim_run):
    txns = load_table("transactions", sim_run["out"])
    ctxs = load_table("context_events", sim_run["out"])
    assert all(r["ingest_time"] >= r["event_time"] for r in txns + ctxs)
    assert any(r["ingest_time"] > r["event_time"] for r in ctxs)  # late events exist


def test_future_records_do_not_change_past_rows(sim_run):
    """Cut the history at T: every row scored by T must be identical."""
    txns = load_table("transactions", sim_run["out"])
    ctxs = load_table("context_events", sim_run["out"])
    full = by_id(build_features(txns, ctxs))
    cut = parse_utc_iso(txns[len(txns) // 2]["ingest_time"])
    partial = build_features(txns, ctxs, as_of=cut)
    assert partial and len(partial) < len(full)
    for row in partial:
        assert row == full[row["event_id"]]


def test_offline_replay_equals_online_processing(sim_run):
    """The ETL rebuilds exactly what a live processor saw (no train/serve skew)."""
    txns = load_table("transactions", sim_run["out"])
    ctxs = load_table("context_events", sim_run["out"])
    offline = by_id(build_features(txns, ctxs))
    online = by_id(sim_run["online"])
    assert offline.keys() == online.keys()
    for eid, row in online.items():
        for name in FEATURE_NAMES:
            assert offline[eid][name] == row[name], (eid, name)


def test_training_table_end_to_end(sim_run, tmp_path):
    as_of = sim_run["end"] + timedelta(days=30)
    res = run(sim_run["out"], format_utc_iso_ms(as_of), tmp_path / "training.jsonl", 30)
    assert res["rows"] > 200
    assert res["labels"].get("fraud", 0) > 0
    rows = load_table("ground_truth", sim_run["out"])  # oracle, for checking only
    truth = {r["event_id"]: r["is_fraud"] for r in rows}
    table = [r for r in build_training_table(
        load_table("transactions", sim_run["out"]), load_table("context_events", sim_run["out"]),
        load_table("labels", sim_run["out"]), as_of, 30)]
    # a fraud label is never wrong; unreported fraud shows up as matured legit
    assert all(truth[r["event_id"]] for r in table if r["label"] == "fraud")
    assert all(r["label_time"] is None or parse_utc_iso(r["label_time"]) <= as_of for r in table)
    # the label never feeds a feature
    assert not {"label", "is_fraud", "label_time"} & set(FEATURE_NAMES)
