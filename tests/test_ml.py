"""Week 3: metrics, dataset encoding, baseline costs, training and scoring."""
from __future__ import annotations

import json

import numpy as np
import pytest

from etl.features import FEATURE_NAMES
from ml import baseline
from ml.dataset import categories, chronological_split, column_names, to_matrix
from ml.metrics import pr_auc, prevalence_weights, recall_at_fpr
from ml.score import Scorer
from ml.train import _promote, train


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
    recall, thr = recall_at_fpr(y, s, 0.01)  # one legit (0.99) may be above
    assert thr == pytest.approx(0.98) and recall == pytest.approx(0.5)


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
    _synthetic_table(table)
    cfg = {"model": {"xgboost": {"n_estimators": 60}}, "costs": {}}
    res = train(table, tmp_path / "models", cfg)
    assert res["version"] == 1 and res["promoted"]
    assert res["test_pr_auc_simulated_rate"] > 0.5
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


def test_worse_model_is_not_promoted(tmp_path):
    for v, auc in ((1, 0.8), (2, 0.6)):
        d = tmp_path / f"xgb_v{v}"
        d.mkdir()
        (d / "meta.json").write_text(json.dumps({"metrics": {"test_pr_auc_at_target_rate": auc}}))
    assert _promote(tmp_path, 1, 0.8)
    assert not _promote(tmp_path, 2, 0.6)
    assert (tmp_path / "CURRENT").read_text() == "1"
