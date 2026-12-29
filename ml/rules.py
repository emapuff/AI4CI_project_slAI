"""T11: rules-only decision baseline built on the shared stream features.

The policy assigns fixed points to explainable fraud signals. ``ALERT_USER`` is
used at a rule-score cutoff of 6; all lower scores are ``ALLOW``.

The 99th-percentile 1-hour spend threshold is the only data-derived rule input.
Calibration rows determine that threshold before test rows are scored.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from etl.features import FeatureBuilder
from ml.dataset import chronological_split, labels, load_rows
from ml.metrics import pr_auc, prevalence_weights, recall_at_fpr
from simulator.scenarios.runner import build_handlers
from simulator.context_stream import generate as context_generate
from simulator.engine import SimulationEngine
from simulator.profiles import load_yaml

REPO = Path(__file__).resolve().parents[1]
ALERT_CUTOFF = 6


class RulesBaseline:
    """Fixed-point rules-only policy over shared processor features."""

    def __init__(self, alert_cutoff: int = ALERT_CUTOFF, amount_sum_1h_p99: float | None = None) -> None:
        self.alert_cutoff = alert_cutoff
        self.amount_sum_1h_p99 = amount_sum_1h_p99

    def calibrate(self, rows: Iterable[dict[str, Any]]) -> "RulesBaseline":
        """Set the 1-hour spend threshold from legitimate calibration rows."""
        values = [
            float(row["amount_sum_1h"])
            for row in rows
            if not row.get("_is_fraud", False) and row.get("amount_sum_1h") is not None
        ]
        self.amount_sum_1h_p99 = float(np.percentile(values, 99)) if values else 0.0
        return self

    def rule_points(self, row: dict[str, Any]) -> dict[str, int]:
        """Return points for every rule that fires."""
        points: dict[str, int] = {}
        if row.get("txn_count_10m") is not None and row["txn_count_10m"] >= 4:
            points["rapid_card_activity"] = 2

        amount_ratio = row.get("amount_to_card_mean")
        if amount_ratio is not None and amount_ratio >= 3:
            points["amount_out_of_character"] = 1

        if row.get("device_new_for_card") is True and row.get("ctx_login_anomaly_1h") is True:
            points["new_device_login_anomaly"] = 2

        if row.get("ctx_vpn_proxy_1h") is True and row.get("ip_country_mismatch") is True:
            points["vpn_country_mismatch"] = 2

        if row.get("distinct_merchants_1h") is not None and row["distinct_merchants_1h"] >= 3:
            points["merchant_spread"] = 1

        if row.get("ctx_new_device_1h") is True or row.get("device_new_for_card") is True:
            points["recent_device_change"] = 1

        if row.get("shipping_country_mismatch") is True:
            points["shipping_country_mismatch"] = 1

        amount_sum = row.get("amount_sum_1h")
        if (
            amount_sum is not None
            and self.amount_sum_1h_p99 is not None
            and amount_sum >= self.amount_sum_1h_p99
        ):
            points["top_one_percent_1h_spend"] = 2

        return points

    def score(self, row: dict[str, Any]) -> tuple[int, dict[str, int]]:
        """Return total rule points and the fired-rule breakdown."""
        points = self.rule_points(row)
        return sum(points.values()), points

    def decide(self, row: dict[str, Any]) -> tuple[str, int, dict[str, int]]:
        """Return ``ALERT_USER`` at the cutoff, otherwise ``ALLOW``."""
        score, fired = self.score(row)
        action = "ALERT_USER" if score >= self.alert_cutoff else "ALLOW"
        return action, score, fired


def chronological_rows(
    records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Replay transaction/context records through FeatureBuilder."""
    from etl.features import arrival_key

    builder = FeatureBuilder()
    rows: list[dict[str, Any]] = []
    for record in sorted(records, key=arrival_key):
        row = builder.process(record)
        if row is not None:
            rows.append(row)
    return rows


def _config_for_run(
    *,
    seed: int,
    cardholders: int,
    duration_hours: float,
    fraud_rate: float,
) -> dict[str, Any]:
    cfg = load_yaml(REPO / "config" / "simulator.yaml")
    cfg["engine"].update(
        seed=seed,
        n_cardholders=cardholders,
        duration_hours=duration_hours,
        mode="fast",
    )
    cfg["fraud_scenarios"]["fraud_rate"] = fraud_rate
    return cfg


def run_rules_benchmark(
    *,
    seed: int = 42,
    cardholders: int = 2000,
    duration_hours: float = 24.0,
    fraud_rate: float = 0.01,
    alert_cutoff: int = ALERT_CUTOFF,
    output: Path | str = "out_rules_benchmark",
) -> dict[str, Any]:
    """Run a seeded simulation and evaluate the fixed-point policy."""
    cfg = _config_for_run(
        seed=seed,
        cardholders=cardholders,
        duration_hours=duration_hours,
        fraud_rate=fraud_rate,
    )
    engine = SimulationEngine.from_config(
        cfg,
        scenarios=build_handlers(cfg["fraud_scenarios"]),
        context_generator=context_generate,
        output_dir=REPO / output,
    )
    engine.run()

    records = [
        *engine._transactions_sink,
        *engine._context_sink,
    ]
    rows = chronological_rows(records)
    truth = {r["event_id"]: r for r in engine._truth_sink}

    labeled: list[dict[str, Any]] = []
    for row in rows:
        oracle = truth.get(row["event_id"], {})
        labeled.append({**row, "_is_fraud": bool(oracle.get("is_fraud", False))})

    if not labeled:
        raise RuntimeError("simulation produced no transactions")

    # Fixed chronological split; test is never used to tune the rules or cutoff.
    n = len(labeled)
    train_end = int(n * 0.60)
    cal_end = int(n * 0.85)
    train_rows = labeled[:train_end]
    calibration_rows = labeled[train_end:cal_end]
    test_rows = labeled[cal_end:]

    baseline = RulesBaseline(alert_cutoff=alert_cutoff)
    baseline.calibrate(row for row in calibration_rows)

    decisions: list[dict[str, Any]] = []
    for row in test_rows:
        action, score, fired = baseline.decide(row)
        decisions.append({
            "event_id": row["event_id"],
            "is_fraud": row["_is_fraud"],
            "amount": float(row["amount"]),
            "action": action,
            "score": score,
            "fired": fired,
        })

    fraud = [d for d in decisions if d["is_fraud"]]
    legit = [d for d in decisions if not d["is_fraud"]]
    fraud_alerts = [d for d in fraud if d["action"] == "ALERT_USER"]
    legit_alerts = [d for d in legit if d["action"] == "ALERT_USER"]

    costs = cfg["costs"]
    cost = sum(
        costs["alert_eur"]
        if d["action"] == "ALERT_USER" and d["is_fraud"]
        else d["amount"]
        if d["is_fraud"]
        else costs["alert_eur"] + costs["legit_miss_alert_prob"] * costs["wrong_cancel_eur"]
        if d["action"] == "ALERT_USER"
        else 0.0
        for d in decisions
    )

    y = np.asarray([1 if d["is_fraud"] else 0 for d in decisions], dtype=int)
    per_row_cost = np.asarray([
        costs["alert_eur"]
        if d["action"] == "ALERT_USER" and d["is_fraud"]
        else d["amount"]
        if d["is_fraud"]
        else costs["alert_eur"] + costs["legit_miss_alert_prob"] * costs["wrong_cancel_eur"]
        if d["action"] == "ALERT_USER"
        else 0.0
        for d in decisions
    ], dtype=float)
    target_rate = float(cfg["model"]["target_fraud_rate"])
    weights = prevalence_weights(y, target_rate)
    cost_at_target = 1000 * float(np.sum(weights * per_row_cost) / np.sum(weights))

    legit_cancellations = len(legit_alerts) * costs["legit_miss_alert_prob"]
    fraud_caught = len(fraud_alerts)

    return {
        "seed": seed,
        "cardholders": cardholders,
        "duration_hours": duration_hours,
        "fraud_rate_config": fraud_rate,
        "alert_cutoff": alert_cutoff,
        "amount_sum_1h_p99": baseline.amount_sum_1h_p99,
        "rows_total": n,
        "test_rows": len(decisions),
        "test_fraud": len(fraud),
        "test_legit": len(legit),
        "fraud_alerts": fraud_caught,
        "fraud_caught_rate": round(fraud_caught / len(fraud), 4) if fraud else 0.0,
        "fraud_money_caught_eur": round(sum(d["amount"] for d in fraud_alerts), 2),
        "fraud_money_total_eur": round(sum(d["amount"] for d in fraud), 2),
        "legit_alerts": len(legit_alerts),
        "alerts_per_1000_legit": round(1000 * len(legit_alerts) / len(legit), 2) if legit else 0.0,
        "expected_legitimate_cancellations": round(legit_cancellations, 2),
        "cost_eur_per_1000_test_transactions": round(1000 * cost / len(decisions), 2) if decisions else 0.0,
        "cost_eur_per_1000_at_target_fraud_rate": round(cost_at_target, 2),
        "rule_score_counts": dict(sorted(defaultdict(int, {
            str(d["score"]): sum(1 for x in decisions if x["score"] == d["score"])
            for d in decisions
        }).items(), key=lambda item: int(item[0]))),
    }


def _table_value(row: dict[str, Any], name: str) -> Any:
    """Convert CSV/JSONL feature values to types expected by RulesBaseline."""
    value = row.get(name)
    if value in (None, "", "None"):
        return None
    if isinstance(value, str):
        if value == "True":
            return True
        if value == "False":
            return False
    return value


def evaluate_training_table(
    table: Path | str,
    *,
    seed: int = 42,
    alert_cutoff: int = ALERT_CUTOFF,
) -> dict[str, Any]:
    """Evaluate Rules-Only on the exact chronological split used by offline ML."""
    rows = load_rows(table)
    tr, va, ca, te = chronological_split(rows, (0.60, 0.15, 0.10, 0.15))

    calibration_rows: list[dict[str, Any]] = []
    for row in ca:
        normalized = dict(row)
        for name in (
            "amount",
            "amount_sum_1h",
            "amount_to_card_mean",
            "txn_count_10m",
            "txn_count_1h",
            "distinct_merchants_1h",
        ):
            value = _table_value(row, name)
            normalized[name] = float(value) if value is not None else None
        for name in (
            "ip_country_mismatch",
            "shipping_country_mismatch",
            "device_new_for_card",
            "ctx_observed_1h",
            "ctx_vpn_proxy_1h",
            "ctx_new_device_1h",
            "ctx_login_anomaly_1h",
        ):
            normalized[name] = _table_value(row, name)
        normalized["_is_fraud"] = int(float(row["is_fraud"])) == 1
        calibration_rows.append(normalized)

    baseline = RulesBaseline(alert_cutoff=alert_cutoff)
    baseline.calibrate(calibration_rows)

    decisions: list[dict[str, Any]] = []
    rule_scores: list[float] = []
    y_test: list[int] = []
    for row in te:
        normalized = dict(row)
        for name in (
            "amount",
            "amount_sum_1h",
            "amount_to_card_mean",
            "txn_count_10m",
            "txn_count_1h",
            "distinct_merchants_1h",
        ):
            value = _table_value(row, name)
            normalized[name] = float(value) if value is not None else None
        for name in (
            "ip_country_mismatch",
            "shipping_country_mismatch",
            "device_new_for_card",
            "ctx_observed_1h",
            "ctx_vpn_proxy_1h",
            "ctx_new_device_1h",
            "ctx_login_anomaly_1h",
        ):
            normalized[name] = _table_value(row, name)

        action, score, fired = baseline.decide(normalized)
        is_fraud = int(float(row["is_fraud"]))
        y_test.append(is_fraud)
        rule_scores.append(float(score))
        decisions.append({
            "event_id": row["event_id"],
            "is_fraud": is_fraud == 1,
            "amount": float(row["amount"]),
            "action": action,
            "score": score,
            "fired": fired,
        })

    cfg = load_yaml(REPO / "config" / "simulator.yaml")
    costs = cfg["costs"]
    target = float(cfg["model"]["target_fraud_rate"])
    y = np.asarray(y_test, dtype=int)
    scores = np.asarray(rule_scores, dtype=float)
    per_row_cost = np.asarray([
        costs["alert_eur"]
        if d["action"] == "ALERT_USER" and d["is_fraud"]
        else d["amount"]
        if d["is_fraud"]
        else costs["alert_eur"] + costs["legit_miss_alert_prob"] * costs["wrong_cancel_eur"]
        if d["action"] == "ALERT_USER"
        else 0.0
        for d in decisions
    ], dtype=float)
    weights = prevalence_weights(y, target)
    cost_at_target = 1000 * float(np.sum(weights * per_row_cost) / np.sum(weights))

    fraud = [d for d in decisions if d["is_fraud"]]
    legit = [d for d in decisions if not d["is_fraud"]]
    fraud_alerts = [d for d in fraud if d["action"] == "ALERT_USER"]
    legit_alerts = [d for d in legit if d["action"] == "ALERT_USER"]
    recall, fixed_threshold = recall_at_fpr(y, scores, 0.01)

    return {
        "table": str(table),
        "seed": seed,
        "alert_cutoff": alert_cutoff,
        "amount_sum_1h_p99": baseline.amount_sum_1h_p99,
        "rows": {"train": len(tr), "validation": len(va), "calibration": len(ca), "test": len(te)},
        "test_fraud": len(fraud),
        "test_legit": len(legit),
        "fraud_alerts": len(fraud_alerts),
        "fraud_caught_rate": round(len(fraud_alerts) / len(fraud), 4) if fraud else 0.0,
        "fraud_money_caught_eur": round(sum(d["amount"] for d in fraud_alerts), 2),
        "fraud_money_total_eur": round(sum(d["amount"] for d in fraud), 2),
        "legit_alerts": len(legit_alerts),
        "alerts_per_1000_legit": round(1000 * len(legit_alerts) / len(legit), 2) if legit else 0.0,
        "expected_legitimate_cancellations": round(len(legit_alerts) * costs["legit_miss_alert_prob"], 2),
        "cost_eur_per_1000_at_target_fraud_rate": round(cost_at_target, 2),
        "test_pr_auc_simulated_rate": round(pr_auc(y, scores), 4),
        "test_pr_auc_at_target_rate": round(pr_auc(y, scores, weights), 4),
        "test_recall_at_fpr": round(recall, 4),
        "test_threshold_at_fpr": round(fixed_threshold, 4),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the Rules-Only baseline")
    parser.add_argument("--table", help="Evaluate an existing ETL CSV/JSONL instead of running a simulation")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cardholders", type=int, default=2000)
    parser.add_argument("--hours", type=float, default=24.0)
    parser.add_argument("--fraud-rate", type=float, default=0.01)
    parser.add_argument("--cutoff", type=int, default=ALERT_CUTOFF)
    parser.add_argument("--out", default="out_rules_benchmark")
    args = parser.parse_args(argv)

    if args.table:
        result = evaluate_training_table(
            args.table,
            seed=args.seed,
            alert_cutoff=args.cutoff,
        )
        print(json.dumps(result, indent=2))
        return 0

    result = run_rules_benchmark(
        seed=args.seed,
        cardholders=args.cardholders,
        duration_hours=args.hours,
        fraud_rate=args.fraud_rate,
        alert_cutoff=args.cutoff,
        output=args.out,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
