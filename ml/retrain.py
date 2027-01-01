"""T25: retrain on a finished run and use the new model only if it beats the current one.

    python -m ml.retrain --input RUN_DIR

1. ETL     the run's payments with the labels known at ``--as-of`` (user replies, timeouts, fraud
           reports) become RUN_DIR/training.csv (etl.pipeline)
2. train   on the older part of the run plus the tables the current model was trained on (ml.train)
3. compare both models decide the same newest payments of the run, which neither was trained on
4. switch  models/CURRENT moves to the new model only if it passes the fixed gates (model.acceptance) and
           is cheaper than the current one with enough confidence (model.retraining.min_confidence)

The confidence is the share of 1,000 resamples of the test cards in which the new model is cheaper. Cards,
not payments: the payments of one attack are not independent. The cost is that of the T12 baseline, each
model with its own alert threshold; the agent is not part of it.

The new model is always kept in models/xgb_vN/, with the comparison in retrain.json. Programs that are
already running keep the model they loaded: restart the router, the MCP server and the worker together.
"""

from __future__ import annotations

import argparse
import json
from datetime import timedelta
from pathlib import Path
from typing import Any

import numpy as np

from etl.labels import LABEL_VALUES
from etl.loader import load_table
from etl.pipeline import DEFAULT_MATURITY_DAYS, run as run_etl
from ml import baseline
from ml.dataset import chronological_split, labels, load_rows
from ml.metrics import pr_auc, prevalence_weights
from ml.score import Scorer
from ml.train import DEFAULTS, REPO, file_hash, promote, train
from simulator.clock import format_utc_iso_ms, parse_utc_iso
from simulator.profiles import load_yaml

RESAMPLES = 1000
RETRAINING: dict[str, Any] = {"split": [0.40, 0.10, 0.20, 0.30], "min_confidence": 0.8}  # config: model.retraining


def retrain(
    source: str | Path,
    store: str | Path = REPO / "models",
    config: dict[str, Any] | None = None,
    as_of: str | None = None,
    base_tables: list[str | Path] | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Run the four steps; returns the comparison. ``base_tables=None``: those of the current model."""
    cfg = config if config is not None else load_yaml(REPO / "config" / "simulator.yaml")
    source, store = Path(source), Path(store)
    current = Scorer.load(store)
    table = source / "training.csv"
    known = _trained_on(current.meta)
    etl = _build_table(source, table, cfg, as_of)
    if file_hash(table) in known.values():
        raise ValueError(f"the current model v{current.meta['version']} was already trained on {source}")
    if base_tables is None:
        base_tables = _find(known)

    model_cfg = {**DEFAULTS, **(cfg.get("model") or {})}
    rules = {**RETRAINING, **(model_cfg.get("retraining") or {})}
    # The older tables are training data, so more of the new run is left to set the threshold and to compare.
    # Without them the run has to do everything itself.
    split = rules["split"] if base_tables else model_cfg["split"]
    result = train(table, store, {**cfg, "model": {**model_cfg, "split": split}}, seed=seed,
                   base_tables=base_tables, activate=False)
    new = Scorer.load(store, version=result["version"])
    test = chronological_split(load_rows(table), tuple(split))[-1]
    comparison = compare(current, new, test, cfg.get("costs") or {}, float(model_cfg["target_fraud_rate"]), seed)

    needed = float(rules["min_confidence"])
    reasons = list(result["failed_gates"])
    if comparison["confidence"] < needed:
        reasons.append(f"cheaper than v{current.meta['version']} with confidence "
                       f"{comparison['confidence']:.2f} < {needed:.2f}")
    report = {
        "current": int(current.meta["version"]),
        "new": result["version"],
        "switched": promote(store, result["version"], reasons),
        "reasons_against": reasons,
        "labels": etl["labels"],
        "label_sources": etl["label_sources"],
        "base_tables": [Path(b).as_posix() for b in base_tables],
        "comparison": comparison,
    }
    (Path(result["path"]) / "retrain.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def compare(current: Scorer, new: Scorer, rows: list[dict[str, Any]], costs: dict[str, float],
            target_rate: float, seed: int = 42) -> dict[str, Any]:
    """Both models on the same rows, and how sure it is that the new one is cheaper."""
    y, amount = labels(rows), np.array([float(r["amount"]) for r in rows])
    w = prevalence_weights(y, target_rate)
    c = {**baseline.DEFAULT_COSTS, **costs}
    out: dict[str, Any] = {"test_rows": len(rows), "test_fraud_rows": int(y.sum())}
    per_row = {}
    for name, scorer in (("current", current), ("new", new)):
        score, threshold = scorer.score_many(rows), scorer.meta["baseline_threshold"]
        alert = score >= threshold
        legit_alert = c["alert_eur"] + c["legit_miss_alert_prob"] * c["wrong_cancel_eur"]
        per_row[name] = w * np.where(y == 1, np.where(alert, c["alert_eur"], amount), legit_alert * alert)
        summary = baseline.summary(y, score, amount, threshold, costs, target_rate)
        out[name] = {
            "cost_per_1000_txn_eur": summary["cost_per_1000_txn_eur"],
            "fraud_caught": round(summary["fraud_caught"], 4),
            "fraud_eur_caught_share": round(summary["fraud_eur_caught_share"], 4),
            "alerts_per_1000_legit": summary["alerts_per_1000_legit"],
            "pr_auc_at_target_rate": round(pr_auc(y, score, w), 4),
        }
    # What the new model saves per card; a resample draws as many cards again, with repetition.
    _, card = np.unique([r["card_id"] for r in rows], return_inverse=True)
    saved = np.bincount(card, weights=per_row["current"] - per_row["new"])
    rng = np.random.default_rng(seed)
    totals = [saved[rng.integers(0, len(saved), len(saved))].sum() for _ in range(RESAMPLES)]
    out["confidence"] = float(np.mean(np.array(totals) > 0))
    return out


def _build_table(source: Path, table: Path, cfg: dict[str, Any], as_of: str | None) -> dict[str, Any]:
    known = load_table("labels", source)
    if not any(label["label_source"] == "fraud_report" for label in known):
        # Without them every fraud that nobody was asked about would be learned as legitimate.
        raise ValueError(f"{source} has no fraud reports: run python -m simulator.labels --input {source}")
    maturity = float((cfg.get("etl") or {}).get("label_maturity_days", DEFAULT_MATURITY_DAYS))
    if as_of is None:  # the first moment at which every label is known
        last = max(parse_utc_iso(p["ingest_time"]) for p in load_table("transactions", source))
        as_of = format_utc_iso_ms(last + timedelta(days=maturity))
    summary = run_etl(source, as_of, table, maturity)
    manifest = json.loads(table.with_name(f"{table.stem}.manifest.json").read_text(encoding="utf-8"))
    return {"labels": {k: summary["labels"].get(k, 0) for k in LABEL_VALUES}, "label_sources": manifest["label_sources"]}


def _trained_on(meta: dict[str, Any]) -> dict[str, str]:
    """table -> sha256 of everything the model was trained on."""
    data = meta["data"]
    return {data["table"]: data["sha256"], **{b["table"]: b["sha256"] for b in data.get("base_tables", [])}}


def _find(tables: dict[str, str]) -> list[Path]:
    paths = []
    for name, sha256 in tables.items():
        path = Path(name) if Path(name).is_absolute() else REPO / name
        if not path.exists() or file_hash(path) != sha256:
            raise ValueError(f"{name}, a training table of the current model, is missing or has changed: "
                             "name the tables to use with --base, or use --no-base")
        paths.append(path)
    return paths


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m ml.retrain", description=__doc__.splitlines()[0])
    p.add_argument("--input", required=True, help="output directory of a finished run, with labels*.jsonl")
    p.add_argument("--store", default=str(REPO / "models"))
    p.add_argument("--as-of", help="use only labels known at this UTC time (default: when all of them are)")
    base = p.add_mutually_exclusive_group()
    base.add_argument("--base", nargs="+", metavar="TABLE",
                      help="older training tables to add (default: those of the current model)")
    base.add_argument("--no-base", action="store_true", help="train on the new run only")
    args = p.parse_args(argv)
    try:
        report = retrain(args.input, args.store, as_of=args.as_of, base_tables=[] if args.no_base else args.base)
    except (OSError, ValueError) as exc:
        p.exit(1, f"error: {exc}\n")
    print(json.dumps(report, indent=2))
    if report["switched"]:
        print(f"models/CURRENT is now v{report['new']}: restart the router, the MCP server and the worker")
    else:
        print(f"v{report['current']} stays the current model")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
