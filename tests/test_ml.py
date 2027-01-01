"""Week 3: metrics, dataset encoding, baseline costs, training and scoring."""
from __future__ import annotations

import json

import numpy as np
import pytest

from etl.features import FEATURE_NAMES
from etl.features import arrival_key as etl_arrival_key
from ml import baseline
from ml.dataset import arrival_key, categories, chronological_split, column_names, to_matrix
from ml.metrics import pr_auc, prevalence_weights, recall_at_fpr
from ml.score import Scorer
from ml.train import acceptance, by_scenario, fit_platt, promote, to_score, train


def test_pr_auc_perfect_random_and_weighted():
    y = np.array([0, 0, 0, 1, 1])
    assert pr_auc(y, [0.1, 0.2, 0.3, 0.8, 0.9]) == pytest.approx(1.0)
    assert pr_auc(y, [0.5] * 5) == pytest.approx(0.4)  # all tied -> fraud share
    w = prevalence_weights(y, 0.001)
    assert np.sum(w * y) / np.sum(w) == pytest.approx(0.001)
    assert pr_auc(y, [0.5] * 5, w) == pytest.approx(0.001)


def test_recall_at_fpr():
    y = np.array([0] * 100 + [1] * 4)
    s = np.r_[np.arange(100) / 100, [0.995, 0.985, 0.5, 0.1]]
    recall, thr = recall_at_fpr(y, s, 0.01)  # one legit (0.99) may be flagged
    assert thr == pytest.approx(0.985) and recall == pytest.approx(0.5)
    assert np.mean(s[y == 0] >= thr) <= 0.01  # FPR holds with the production comparator (>=)
    tied = np.array([0.5] * 10 + [0.9])
    _, t2 = recall_at_fpr(np.array([0] * 10 + [1]), tied, 0.05)
    assert t2 == pytest.approx(0.9)  # a tie group of legit scores is never split


def test_matrix_keeps_unknown_as_nan_and_unknown_category_as_zeros():
    rows = [{f: None for f in FEATURE_NAMES} | {"channel": "W", "merchant_category": "x", "amount": 5.0,
             "ctx_vpn_proxy_1h": True}]
    cats = categories(rows)
    X = to_matrix(rows + [dict(rows[0], channel="Q")], cats)
    cols = column_names(cats)
    assert X[0, cols.index("amount")] == 5.0 and X[0, cols.index("ctx_vpn_proxy_1h")] == 1.0
    assert np.isnan(X[0, cols.index("seconds_since_last_txn")])
    assert X[0, cols.index("channel=W")] == 1.0 and X[1, cols.index("channel=W")] == 0.0


def test_split_is_chronological():
    rows = [{"event_id": str(i), "score_time": f"2026-12-14T00:{i % 60:02d}:00.000Z"} for i in range(60)]
    tr, va, te = chronological_split(list(reversed(rows)), (0.7, 0.15, 0.15))
    assert max(r["score_time"] for r in tr) <= min(r["score_time"] for r in va)
    assert max(r["score_time"] for r in va) <= min(r["score_time"] for r in te)
    assert (len(tr), len(va), len(te)) == (42, 9, 9)


def test_split_orders_ties_by_arrival_sequence():
    # same second, event_ids in the opposite order of arrival
    t0, t1 = "2026-12-14T10:00:00.000Z", "2026-12-14T10:00:01.000Z"
    rows = [{"event_id": "z", "score_time": t1, "ingest_seq": "1"},
            {"event_id": "m", "score_time": t1, "ingest_seq": "2"},
            {"event_id": "a", "score_time": t1, "ingest_seq": "3"},
            {"event_id": "q", "score_time": t0, "ingest_seq": "0"}]
    (first, second) = chronological_split(list(reversed(rows)), (0.5, 0.5))
    assert [r["event_id"] for r in first + second] == ["q", "z", "m", "a"]
    # no ingest_seq (table from elsewhere): file order is kept inside a tie
    plain = [{"event_id": e, "score_time": t1} for e in ("z", "m", "a")]
    assert [r["event_id"] for r in sum(chronological_split(plain, (0.5, 0.5)), [])] == ["z", "m", "a"]
    # time is compared as time, not as text: "10:00:00Z" is before "10:00:00.500Z"
    mixed = [{"event_id": "late", "score_time": "2026-12-14T10:00:00.500Z", "ingest_seq": "6"},
             {"event_id": "early", "score_time": "2026-12-14T10:00:00Z", "ingest_seq": "5"}]
    assert [r["event_id"] for r in sum(chronological_split(mixed, (0.5, 0.5)), [])] == ["early", "late"]
    assert arrival_key({"score_time": t0, "ingest_seq": "0"}) == etl_arrival_key(
        {"ingest_time": t0, "ingest_seq": 0, "event_id": "x"})[:2]


def test_first_payment_of_an_attack_is_the_first_to_arrive():
    t = "2026-12-14T10:00:00.000Z"
    # same second; event_id order and score order both disagree with arrival order
    rows = [{"event_id": "a1", "score_time": t, "ingest_seq": "2"},
            {"event_id": "a0", "score_time": t, "ingest_seq": "1"}]
    gt = {"a0": {"is_fraud": True, "scenario": "card_testing", "attack_id": "atk"},
          "a1": {"is_fraud": True, "scenario": "card_testing", "attack_id": "atk"}}
    alerted_first = by_scenario(rows, [1.0, 9.0], 5.0, gt)["card_testing"]  # a0 arrived first, alerted
    assert alerted_first["attacks_first_txn_alerted"] == 1.0
    missed_first = by_scenario(rows, [9.0, 1.0], 5.0, gt)["card_testing"]
    assert missed_first["attacks_first_txn_alerted"] == 0.0 and missed_first["attacks_with_an_alert"] == 1.0


def test_baseline_costs_and_threshold():
    y, amount = np.array([0, 1]), np.array([50.0, 200.0])
    costs = {"alert_eur": 1.0, "wrong_cancel_eur": 20.0, "legit_miss_alert_prob": 0.5}
    # allow all: lose the 200 fraud; alert all: 1 + (1 + 0.5 * 20)
    assert baseline.expected_cost(y, [10, 90], amount, 101, costs) == pytest.approx(1000 * 200 / 2)
    assert baseline.expected_cost(y, [10, 90], amount, 0, costs) == pytest.approx(1000 * (1 + 11) / 2)
    t, _ = baseline.choose_threshold(y, [10, 90], amount, costs)
    assert 10 < t <= 90 and baseline.decide(95, t) == "ALERT_USER" and baseline.decide(5, t) == "ALLOW"


def _synthetic_table(path, n=3000, seed=0):
    rng = np.random.default_rng(seed)
    with path.open("w", encoding="utf-8") as f:
        for i in range(n):
            fraud = rng.random() < 0.05
            row = {k: None for k in FEATURE_NAMES}
            row.update(event_id=f"t{i}", score_time=f"2026-12-14T{i // 3600:02d}:{i // 60 % 60:02d}:{i % 60:02d}.000Z",
                       amount=float(rng.uniform(5, 500 if fraud else 120)), channel="W", merchant_category="x",
                       txn_count_10m=int(rng.poisson(4 if fraud else 0.1)), is_fraud=int(fraud))
            f.write(json.dumps(row) + "\n")


def test_train_store_and_score(tmp_path):
    table = tmp_path / "training.jsonl"
    _synthetic_table(table, n=4000)
    cfg = {"model": {"xgboost": {"n_estimators": 60}, "acceptance": {"min_test_fraud_rows": 5}}, "costs": {}}
    res = train(table, tmp_path / "models", cfg)
    assert res["version"] == 1 and res["promoted"], res["failed_gates"]
    assert res["test_pr_auc_simulated_rate"] > 0.5
    bands = res["test_rows_per_band"]
    assert bands["low"] > 0 and bands["high"] > 0  # every routing branch is reachable
    assert res["risk_bands"]["medium"] <= res["risk_bands"]["high"]
    v1 = tmp_path / "models" / "xgb_v1"
    assert {"model.json", "meta.json", "test_scores.csv"} <= {p.name for p in v1.iterdir()}

    scorer = Scorer.load(tmp_path / "models")
    row = {k: None for k in FEATURE_NAMES} | {"amount": 400.0, "channel": "W", "txn_count_10m": 6}
    s = scorer.score(row)
    assert 0 <= s <= 100
    assert scorer.risk_band(s) in ("low", "medium", "high")
    assert scorer.baseline_decision(s) in ("ALLOW", "ALERT_USER")
    quiet = scorer.score(dict(row, amount=20.0, txn_count_10m=0))
    assert s > quiet


def test_scorer_rejects_a_model_with_other_columns(tmp_path):
    table = tmp_path / "training.jsonl"
    _synthetic_table(table, n=4000)
    cfg = {"model": {"xgboost": {"n_estimators": 20}, "acceptance": {"min_test_fraud_rows": 5}}, "costs": {}}
    train(table, tmp_path / "models", cfg)
    meta_path = tmp_path / "models" / "xgb_v1" / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["columns"][0], meta["columns"][1] = meta["columns"][1], meta["columns"][0]
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError, match="column order"):
        Scorer.load(tmp_path / "models", version=1)


def test_train_refuses_a_split_without_legit_rows(tmp_path):
    table = tmp_path / "training.jsonl"
    _synthetic_table(table, n=400)
    rows = [json.loads(l) for l in table.read_text(encoding="utf-8").splitlines()]
    table.write_text("".join(json.dumps(dict(r, is_fraud=1)) + "\n" for r in rows), encoding="utf-8")
    with pytest.raises(ValueError, match="both fraud and legit"):
        train(table, tmp_path / "models", {"model": {}, "costs": {}})


def test_acceptance_gates_decide_promotion(tmp_path):
    gates = {"min_test_fraud_rows": 20, "min_pr_auc_at_target_rate": 0.3, "min_recall_at_fpr": 0.5}
    good = {"test_pr_auc_at_target_rate": 0.6, "test_recall_at_fpr": 0.8}
    assert acceptance(good, 30, gates) == []
    assert len(acceptance(good, 5, gates)) == 1  # too few test frauds to trust
    assert len(acceptance({"test_pr_auc_at_target_rate": 0.1, "test_recall_at_fpr": 0.2}, 30, gates)) == 2
    assert not promote(tmp_path, 1, ["x"]) and not (tmp_path / "CURRENT").exists()
    assert promote(tmp_path, 2, []) and (tmp_path / "CURRENT").read_text() == "2"


def test_calibrated_score_matches_the_target_rate():
    rng = np.random.default_rng(1)
    y = (rng.random(20000) < 0.03).astype(int)
    raw = np.clip(np.where(y == 1, rng.beta(5, 2, len(y)), rng.beta(2, 5, len(y))), 1e-4, 1 - 1e-4)
    platt = fit_platt(raw, y, prevalence_weights(y, 0.001))
    s = to_score(raw, platt)
    w = prevalence_weights(y, 0.001)
    assert np.sum(w * s / 100) / np.sum(w) == pytest.approx(0.001, rel=0.25)  # mean score ~ real fraud rate


def test_calibration_does_not_diverge_on_almost_separated_scores():
    rng = np.random.default_rng(0)
    y = np.r_[np.ones(180, dtype=int), np.zeros(3800, dtype=int)]
    raw = np.r_[np.full(175, 1 - 1e-6), rng.uniform(1e-6, 1e-4, 5), rng.uniform(1e-6, 2e-6, 3790), rng.uniform(0.5, 0.9, 10)]
    a, b = fit_platt(raw, y, prevalence_weights(y, 0.001))
    assert np.isfinite([a, b]).all() and 0 < a < 10
    fraud, legit = to_score(np.array([1 - 1e-6, 1e-6]), (a, b))
    assert fraud > 50 and legit < 1
