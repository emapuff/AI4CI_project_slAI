"""T25: retraining on a finished run, and the switch to a better model only."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

from ml.dataset import load_rows
from ml.retrain import compare, main, retrain
from ml.score import Scorer
from ml.train import file_hash, train
from simulator.clock import format_utc_iso_ms

START = datetime(2026, 12, 14, tzinfo=timezone.utc)
CONFIG = {
    "model": {"xgboost": {"n_estimators": 60},
              "acceptance": {"min_test_fraud_rows": 5, "min_pr_auc_at_target_rate": 0.0, "min_recall_at_fpr": 0.0}},
    "costs": {},
}


def write_run(directory: Path, seed: int, *, new_fraud: bool, reports: bool = True, n: int = 3000) -> Path:
    """Old fraud has a large amount, new fraud an ordinary one and a foreign IP address.

    The labels are as T20 and simulator.labels write them.
    """
    rng = np.random.default_rng(seed)
    directory.mkdir()
    payments, labels = [], []
    for i in range(n):
        at, fraud = START + timedelta(seconds=20 * i), rng.random() < 0.06
        event = {"event_id": f"txn_{i}", "card_id": f"card_{i % 700}"}
        payments.append({
            **event, "user_id": "u", "event_time": format_utc_iso_ms(at), "ingest_time": format_utc_iso_ms(at),
            "ingest_seq": i + 1, "amount": round(float(rng.uniform(*((300, 600) if fraud and not new_fraud else (5, 100)))), 2),
            "currency": "EUR", "channel": "W", "card_type": "debit", "merchant_category": "retail",
            "merchant_id": "m", "billing_country": "FR", "shipping_country": "FR", "ip_country": "BR" if fraud and new_fraud else "FR",
            "device_hash": "d",
        })

        def label(value: str, source: str, delay: timedelta) -> None:
            labels.append({**event, "label_id": f"{source}_{i}", "label": value, "label_source": source,
                           "label_time": format_utc_iso_ms(at + delay)})

        if fraud and reports:
            label("fraud", "fraud_report", timedelta(days=3))
        elif not fraud and i % 50 == 0:
            label("uncertain", "alert_timeout", timedelta(minutes=5))
        elif not fraud and i % 50 == 1:
            label("legit", "alert_reply", timedelta(seconds=9))
    for name, rows in (("transactions.raw", payments), ("user.context.events", []), ("labels.all", labels)):
        (directory / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return directory


@pytest.fixture
def store(tmp_path):
    """The current model knows only fraud with large amounts."""
    from etl.pipeline import run

    old = write_run(tmp_path / "old", 1, new_fraud=False)
    run(old, "2027-02-01T00:00:00Z", old / "training.csv")
    assert train(old / "training.csv", tmp_path / "models", CONFIG)["promoted"]
    return tmp_path / "models"


def test_new_fraud_pattern_gives_a_better_model_and_the_switch(tmp_path, store):
    new_run = write_run(tmp_path / "new", 2, new_fraud=True)
    report = retrain(new_run, store, CONFIG)
    assert report["switched"] and report["reasons_against"] == []
    assert (store / "CURRENT").read_text() == "2" and Scorer.load(store).meta["version"] == 2
    assert not (store / "CURRENT.new").exists()
    costs = {k: report["comparison"][k]["cost_per_1000_txn_eur"] for k in ("current", "new")}
    assert costs["new"] < costs["current"] and report["comparison"]["confidence"] > 0.8
    assert json.loads((store / "xgb_v2" / "retrain.json").read_text(encoding="utf-8")) == report

    # replies count as labels, a timeout is neither fraud nor legit
    assert report["label_sources"]["alert_reply"] > 0 and report["labels"]["uncertain"] > 0
    rows = load_rows(new_run / "training.csv")
    assert {r["label"] for r in rows} == {"fraud", "legit"}

    # the old table only adds to the training split
    data = Scorer.load(store).meta["data"]
    assert [b["table"] for b in data["base_tables"]] == [(tmp_path / "old" / "training.csv").as_posix()]
    old_rows = len(load_rows(tmp_path / "old" / "training.csv"))
    assert data["rows"]["train"] == old_rows + int(len(rows) * 0.40)
    assert data["rows"]["test"] == report["comparison"]["test_rows"] == len(rows) - int(len(rows) * 0.70)

    with pytest.raises(ValueError, match="already trained on"):
        retrain(new_run, store, CONFIG)


def test_a_model_that_is_not_clearly_better_is_kept_but_not_used(tmp_path, store):
    report = retrain(write_run(tmp_path / "same", 3, new_fraud=False), store, CONFIG)
    assert not report["switched"] and "confidence" in report["reasons_against"][0]
    assert (store / "CURRENT").read_text() == "1"
    assert (store / "xgb_v2" / "model.json").exists()


def test_failed_gates_prevent_the_switch_of_a_cheaper_model(tmp_path, store):
    strict = {**CONFIG, "model": {**CONFIG["model"], "acceptance": {"min_test_fraud_rows": 10_000}}}
    report = retrain(write_run(tmp_path / "new", 2, new_fraud=True), store, strict)
    assert report["comparison"]["confidence"] > 0.8
    assert not report["switched"] and "test fraud rows" in report["reasons_against"][0]
    assert (store / "CURRENT").read_text() == "1"


def test_a_model_is_never_better_than_itself(tmp_path, store):
    scorer = Scorer.load(store)
    result = compare(scorer, scorer, load_rows(tmp_path / "old" / "training.csv"), {}, 0.001)
    assert result["current"] == result["new"] and result["confidence"] == 0.0


def test_a_run_without_fraud_reports_is_refused(tmp_path, store, capsys):
    run = write_run(tmp_path / "new", 2, new_fraud=True, reports=False)
    with pytest.raises(SystemExit) as stopped:
        main(["--input", str(run), "--store", str(store)])
    assert stopped.value.code == 1 and "simulator.labels" in capsys.readouterr().err
    assert not (store / "xgb_v2").exists()


def test_the_old_tables_must_be_unchanged(tmp_path, store):
    old, new_run = tmp_path / "old" / "training.csv", write_run(tmp_path / "new", 2, new_fraud=True)
    before = file_hash(old)
    old.write_bytes(old.read_bytes().replace(b"\n", b"\r\n"))  # git on Windows
    assert file_hash(old) == before
    old.write_text(old.read_text(encoding="utf-8")[:-200], encoding="utf-8")
    with pytest.raises(ValueError, match="missing or has changed"):
        retrain(new_run, store, CONFIG)
    assert retrain(new_run, store, CONFIG, base_tables=[])["base_tables"] == []
