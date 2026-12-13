"""Offline ETL: point-in-time features, label join and leakage checks."""
from __future__ import annotations

import json
from collections import defaultdict
from datetime import timedelta
from pathlib import Path

import pytest

from etl.features import FEATURE_NAMES, FeatureBuilder, arrival_key
from etl.labels import resolve_labels
from etl.loader import MissingIngestTime, dedupe, load_table, write_table
from etl.pipeline import DEFAULT_MATURITY_DAYS, build_features, build_training_table, run
from simulator.clock import format_utc_iso_ms, parse_utc_iso
from simulator.context_stream import generate as context_generate
from simulator.engine import SimulationEngine
from simulator.labels import write_labels
from simulator.profiles import load_yaml
from simulator.scenarios import build_handlers

REPO = Path(__file__).resolve().parents[1]


def ts(s: str) -> str:
    return f"2026-12-14T{s}.000Z"


def txn(eid, event, ingest=None, card="c1", amount=10.0, seq=None, **kw):
    r = {"stream": "transactions.raw", "event_id": eid, "card_id": card, "user_id": "u1",
         "event_time": ts(event), "ingest_time": ts(ingest or event), "amount": amount,
         "billing_country": "FR", "ip_country": "FR", "shipping_country": "FR",
         "device_hash": "d1", "merchant_id": "m1", "channel": "W", "merchant_category": "x"}
    if seq is not None:
        r["ingest_seq"] = seq
    r.update(kw)
    return r


def ctx(eid, event, ingest=None, card="c1", seq=None, **flags):
    r = {"stream": "user.context.events", "event_id": eid, "card_id": card, "user_id": "u1",
         "event_time": ts(event), "ingest_time": ts(ingest or event),
         "vpn_proxy": False, "new_device": False, "login_anomaly": False}
    if seq is not None:
        r["ingest_seq"] = seq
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
    assert rows["t1"]["ctx_observed_1h"] is False
    assert rows["t1"]["ctx_new_device_1h"] is None  # nothing known: unknown, not False
    assert rows["t1"]["seconds_since_last_context"] is None
    assert rows["t2"]["ctx_new_device_1h"] is True
    assert rows["t2"]["seconds_since_last_context"] == 720.0  # measured on event_time


def test_late_transaction_counts_only_after_it_arrives():
    t = [txn("late", "09:59:00", ingest="10:01:00"), txn("t1", "10:00:00"), txn("t2", "10:02:00")]
    rows = by_id(build_features(t, []))
    assert rows["t1"]["txn_count_10m"] == 0
    assert rows["t2"]["txn_count_10m"] == 2  # the late one has arrived by now, plus t1
    assert rows["late"]["score_time"] == ts("10:01:00")


def test_arrival_order_decides_within_the_same_instant():
    # context arrived after the purchase (higher ingest_seq): not visible to it
    after = by_id(build_features([txn("t", "10:00:00", seq=1)],
                                 [ctx("x", "10:00:00", seq=2, login_anomaly=True)]))
    assert after["t"]["ctx_login_anomaly_1h"] is None
    # context arrived just before the purchase: visible
    before = by_id(build_features([txn("t", "10:00:00", seq=2)],
                                  [ctx("x", "10:00:00", seq=1, login_anomaly=True)]))
    assert before["t"]["ctx_login_anomaly_1h"] is True
    # two purchases in the same instant: the second sees the first, not the reverse
    two = by_id(build_features([txn("p1", "10:00:00", seq=1), txn("p2", "10:00:00", seq=2)], []))
    assert (two["p1"]["txn_count_10m"], two["p2"]["txn_count_10m"]) == (0, 1)


def test_windows_new_device_and_unknowns():
    t = [txn("a", "08:00:00"), txn("b", "09:30:00"),
         txn("c", "10:00:00", device_hash="d2", ip_country=None)]
    c = [ctx("x", "08:30:00", vpn_proxy=True)]
    r = by_id(build_features(t, c))["c"]
    assert (r["txn_count_10m"], r["txn_count_1h"], r["txn_count_24h"]) == (0, 1, 2)
    assert r["device_new_for_card"] is True
    assert r["ctx_observed_1h"] is False and r["ctx_vpn_proxy_1h"] is None  # 08:30 is outside 1h
    assert r["ctx_events_24h"] == 1
    assert r["ip_country_mismatch"] is None  # missing field: unknown, not "no mismatch"
    assert r["shipping_country_mismatch"] is False


def test_window_boundary_is_exclusive_at_the_start():
    rows = by_id(build_features([txn("a", "09:00:00"), txn("b", "10:00:00")], []))
    assert rows["b"]["txn_count_1h"] == 0  # exactly 1h old: outside (T-1h, T]
    assert rows["b"]["txn_count_24h"] == 1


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


def test_labels_from_several_files_are_all_read(tmp_path):
    write_table([{"label_id": "1"}], tmp_path / "labels.fraud_report.jsonl")
    write_table([{"label_id": "2"}], tmp_path / "labels.alerts.jsonl")
    assert {r["label_id"] for r in load_table("labels", tmp_path)} == {"1", "2"}


def test_parquet_folder_source(tmp_path):
    pytest.importorskip("pyarrow")
    part = tmp_path / "transactions" / "date=2026-12-14"
    write_table([txn("a", "10:00:00")], part / "part-0.parquet")
    rows = load_table("transactions", tmp_path)
    assert rows[0]["event_id"] == "a" and rows[0]["event_time"] == ts("10:00:00")


# -- label join -------------------------------------------------------------

def _lab(eid, label, when, source="fraud_report", lid=None):
    return {"label_id": lid or ("l_" + eid + when), "event_id": eid, "card_id": "c1",
            "label": label, "label_source": source, "label_time": when}


def test_labels_known_only_by_as_of():
    rows = [{"event_id": "a", "event_time": ts("10:00:00")}]
    labels = [_lab("a", "fraud", "2026-12-20T00:00:00.000Z")]
    before = resolve_labels(rows, labels, parse_utc_iso("2026-12-18T00:00:00Z"), 45)
    after = resolve_labels(rows, labels, parse_utc_iso("2026-12-21T00:00:00Z"), 45)
    assert before[0]["label"] == "pending" and before[0]["is_fraud"] is None
    assert after[0]["label"] == "fraud" and after[0]["is_fraud"] == 1


def test_label_precedence():
    rows = [{"event_id": e, "event_time": ts("10:00:00")} for e in ("ok", "unc", "fix", "undo", "tie")]
    labels = [
        _lab("unc", "uncertain", "2026-12-14T10:05:00.000Z", "alert_timeout"),
        _lab("fix", "legit", "2026-12-14T10:01:00.000Z", "alert_reply"),
        _lab("fix", "fraud", "2026-12-20T00:00:00.000Z"),           # report after a wrong "it was me"
        _lab("undo", "fraud", "2026-12-14T10:01:00.000Z", "alert_reply"),
        _lab("undo", "legit", "2026-12-20T00:00:00.000Z", "alert_reply"),  # cannot undo fraud
        _lab("tie", "fraud", "2026-12-20T00:00:00.000Z", lid="b"),
        _lab("tie", "fraud", "2026-12-20T00:00:00.000Z", lid="a"),
    ]
    out = by_id(resolve_labels(rows, labels, parse_utc_iso("2027-02-20T00:00:00Z"), 45))
    assert (out["ok"]["label"], out["ok"]["label_source"]) == ("legit", "matured")
    assert out["unc"]["label"] == "uncertain"
    assert out["fix"]["label"] == "fraud"
    assert out["undo"]["label"] == "fraud"
    assert out["tie"]["label_source"] == "fraud_report"
    reversed_out = by_id(resolve_labels(rows, list(reversed(labels)), parse_utc_iso("2027-02-20T00:00:00Z"), 45))
    assert reversed_out == out  # input order does not matter


def test_maturity_covers_the_longest_report_delay():
    cfg = load_yaml(REPO / "config" / "simulator.yaml")
    max_delay_days = cfg["labels"]["report_delay_hours"]["max"] / 24
    assert cfg["etl"]["label_maturity_days"] >= max_delay_days
    assert DEFAULT_MATURITY_DAYS >= max_delay_days


# -- engine run: arrival stamps, leakage and parity -------------------------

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

    def feed():
        nonlocal n_txn, n_ctx
        batch = engine._transactions_sink[n_txn:] + engine._context_sink[n_ctx:]
        n_txn, n_ctx = len(engine._transactions_sink), len(engine._context_sink)
        online_rows.extend(online.process_batch(batch))

    while engine.clock.has_next_step():
        engine.step()
        feed()  # what a live processor receives in this step
    engine.drain_delayed()
    feed()
    engine.write_jsonl_sinks()
    write_labels(out, cfg)
    return {"out": out, "cfg": cfg, "end": engine.clock.now, "online": online_rows}


def _all(sim_run):
    return load_table("transactions", sim_run["out"]), load_table("context_events", sim_run["out"])


def test_engine_stamps_arrival_order(sim_run):
    txns, ctxs = _all(sim_run)
    records = txns + ctxs
    assert all(r["ingest_time"] >= r["event_time"] for r in records)
    assert any(r["ingest_time"] > r["event_time"] for r in ctxs)  # late events exist
    seqs = sorted(r["ingest_seq"] for r in records)
    assert seqs == list(range(1, len(records) + 1))  # one total order, no gaps
    by_seq = sorted(records, key=lambda r: r["ingest_seq"])
    assert [r["ingest_time"] for r in by_seq] == sorted(r["ingest_time"] for r in by_seq)


def test_records_delayed_past_the_end_are_still_written(tmp_path):
    cfg = load_yaml(REPO / "config" / "simulator.yaml")
    cfg["engine"].update(n_cardholders=50, duration_hours=5 / 3600)

    def very_late(rng, now, cardholders, cards, config, step_txns):
        card = next(iter(cards.values()))
        return [{"stream": "user.context.events", "event_id": f"late_{now.second}",
                 "event_time": now, "card_id": card.card_id, "user_id": card.user_id,
                 "_delay_seconds": 90000.0}]  # > 24h, far past the 5 s run

    engine = SimulationEngine.from_config(cfg, context_generator=very_late, output_dir=tmp_path)
    engine.run()
    late = [r for r in engine._context_sink if r["event_id"].startswith("late_")]
    assert len(late) == 5
    for r in late:
        assert (parse_utc_iso(r["ingest_time"]) - parse_utc_iso(r["event_time"])).total_seconds() == 90000.0


def _reference(txn, card_txns, card_ctx):
    """Brute force, written apart from FeatureBuilder: filter, then count."""
    key, T = arrival_key(txn), parse_utc_iso(txn["ingest_time"])
    prior_t = [t for t in card_txns if arrival_key(t) < key]
    prior_c = [c for c in card_ctx if arrival_key(c) < key]

    def inside(r, secs):
        return T - timedelta(seconds=secs) < parse_utc_iso(r["event_time"]) <= T

    ctx_1h = [c for c in prior_c if inside(c, 3600)]
    exp = {f"txn_count_{n}": sum(inside(t, s) for t in prior_t)
           for n, s in (("10m", 600), ("1h", 3600), ("24h", 86400))}
    exp["amount_sum_1h"] = sum(t["amount"] for t in prior_t if inside(t, 3600))
    exp["card_amount_mean"] = (sum(t["amount"] for t in prior_t) / len(prior_t)) if prior_t else None
    exp["seconds_since_last_txn"] = (
        (T - max(parse_utc_iso(t["event_time"]) for t in prior_t)).total_seconds() if prior_t else None)
    exp["ctx_observed_1h"] = bool(ctx_1h)
    for flag in ("vpn_proxy", "new_device", "login_anomaly"):
        exp[f"ctx_{flag}_1h"] = any(c[flag] for c in ctx_1h) if ctx_1h else None
    exp["ctx_events_24h"] = sum(inside(c, 86400) for c in prior_c)
    return exp


def test_features_match_an_independent_reference(sim_run):
    txns, ctxs = _all(sim_run)
    t_by_card, c_by_card = defaultdict(list), defaultdict(list)
    for t in txns:
        t_by_card[t["card_id"]].append(t)
    for c in ctxs:
        c_by_card[c["card_id"]].append(c)
    rows = by_id(build_features(txns, ctxs))
    checked = 0
    for t in txns:
        exp = _reference(t, t_by_card[t["card_id"]], c_by_card[t["card_id"]])
        got = rows[t["event_id"]]
        for name, value in exp.items():
            if isinstance(value, float):
                assert got[name] == pytest.approx(value, abs=0.01), (t["event_id"], name)
            else:
                assert got[name] == value, (t["event_id"], name)
        checked += 1
    assert checked > 200
    assert any(r["ctx_observed_1h"] for r in rows.values())


def test_future_records_do_not_change_past_rows(sim_run):
    """Cut the history at T: every row scored by T must be identical."""
    txns, ctxs = _all(sim_run)
    full = by_id(build_features(txns, ctxs))
    cut = parse_utc_iso(txns[len(txns) // 2]["ingest_time"])
    partial = build_features(txns, ctxs, as_of=cut)
    assert partial and len(partial) < len(full)
    for row in partial:
        assert row == full[row["event_id"]]


def test_offline_replay_equals_step_by_step_processing(sim_run):
    """Replay consistency: rebuilding from the stored files gives what a
    processor fed step by step computed. It checks the stored arrival stamps,
    not the feature rules (the reference test above does that)."""
    txns, ctxs = _all(sim_run)
    offline = by_id(build_features(txns, ctxs))
    online = by_id(sim_run["online"])
    assert offline.keys() == online.keys()
    for eid, row in online.items():
        for name in FEATURE_NAMES:
            assert offline[eid][name] == row[name], (eid, name)


def test_training_table_end_to_end(sim_run, tmp_path):
    as_of = sim_run["end"] + timedelta(days=DEFAULT_MATURITY_DAYS)
    res = run(sim_run["out"], format_utc_iso_ms(as_of), tmp_path / "training.jsonl")
    assert res["rows_trainable"] > 200 and res["labels"].get("fraud", 0) > 0
    train = load_table_jsonl(tmp_path / "training.jsonl")
    snapshot = load_table_jsonl(tmp_path / "training.snapshot.jsonl")
    manifest = json.loads((tmp_path / "training.manifest.json").read_text())
    assert {r["label"] for r in train} <= {"fraud", "legit"}
    assert all(r["is_fraud"] in (0, 1) for r in train)
    assert len(snapshot) == manifest["rows_total"] >= len(train) == manifest["rows_trainable"]
    assert manifest["as_of"] == format_utc_iso_ms(as_of)

    truth = {r["event_id"]: r["is_fraud"] for r in load_table("ground_truth", sim_run["out"])}
    # a fraud label is never wrong; unreported fraud shows up as matured legit
    assert all(truth[r["event_id"]] for r in train if r["label"] == "fraud")
    assert all(r["label_time"] is None or parse_utc_iso(r["label_time"]) <= as_of for r in snapshot)
    assert not {"label", "is_fraud", "label_time", "label_source"} & set(FEATURE_NAMES)


def test_reported_fraud_is_never_first_exported_as_legit(sim_run):
    """With maturity >= the longest report delay, a label can only go
    pending -> fraud or pending -> legit, never legit -> fraud."""
    txns, ctxs = _all(sim_run)
    labels = load_table("labels", sim_run["out"])
    reported = {l["event_id"] for l in labels}
    seen_legit = set()
    for days in (1, 5, 20, 40, 44, 46, 60):
        table = build_training_table(txns, ctxs, labels, sim_run["end"] + timedelta(days=days))
        for r in table:
            if r["label"] == "legit" and r["event_id"] in reported:
                seen_legit.add(r["event_id"])
    assert not seen_legit


def load_table_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
