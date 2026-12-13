"""T13: train the class-weighted XGBoost risk model and store it.

    python -m ml.train --table out_week3/training.csv

1. chronological split of the ETL table: 70% train, 15% validation, 15% test
2. XGBoost with scale_pos_weight = legit / fraud in the training split
3. metrics on the test split: PR-AUC (also re-weighted to the real ~0.1%
   fraud rate), recall at 1% FPR; baseline threshold chosen on validation
4. saved as models/xgb_vN/ (model.json, meta.json, test_scores.csv);
   models/CURRENT points to the version in use, and is moved only if the
   new test PR-AUC is at least the current one ("passes evaluation")
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import xgboost as xgb

from etl.features import FEATURE_VERSION
from ml import baseline
from ml.dataset import categories, chronological_split, column_names, labels, load_rows, to_matrix
from ml.metrics import pr_auc, prevalence_weights, recall_at_fpr
from simulator.profiles import load_yaml

REPO = Path(__file__).resolve().parents[1]
DEFAULTS = {
    "target_fraud_rate": 0.001,
    "split": [0.70, 0.15, 0.15],
    "fpr_for_recall": 0.01,
    "xgboost": {"n_estimators": 400, "max_depth": 4, "learning_rate": 0.05, "subsample": 0.9,
                "colsample_bytree": 0.9, "early_stopping_rounds": 40},
}


def to_score(proba: np.ndarray) -> np.ndarray:
    """Risk score 0-100 (one decimal) from the model probability."""
    return np.round(100.0 * np.asarray(proba), 1)


def predict(model: xgb.Booster, d: xgb.DMatrix) -> np.ndarray:
    """Probability of fraud, using the trees up to the best validation round."""
    best = getattr(model, "best_iteration", None)
    return model.predict(d, iteration_range=(0, best + 1) if best is not None else (0, 0))


def _next_version(store: Path) -> int:
    nums = [int(p.name.split("_v")[1]) for p in store.glob("xgb_v*") if p.name.split("_v")[1].isdigit()]
    return max(nums, default=0) + 1


def train(table: str | Path, store: str | Path = REPO / "models", config: dict | None = None, seed: int = 42) -> dict[str, Any]:
    cfg_all = config if config is not None else load_yaml(REPO / "config" / "simulator.yaml")
    cfg = {**DEFAULTS, **(cfg_all.get("model") or {})}
    costs = cfg_all.get("costs") or {}
    target = float(cfg["target_fraud_rate"])

    rows = load_rows(table)
    tr, va, te = chronological_split(rows, tuple(cfg["split"]))
    cats = categories(tr)
    Xtr, Xva, Xte = (to_matrix(r, cats) for r in (tr, va, te))
    ytr, yva, yte = labels(tr), labels(va), labels(te)
    if ytr.sum() == 0 or yva.sum() == 0 or yte.sum() == 0:
        raise ValueError(f"every split needs fraud rows (train {ytr.sum()}, val {yva.sum()}, test {yte.sum()}); simulate longer")

    params = {**DEFAULTS["xgboost"], **dict(cfg["xgboost"])}
    rounds, patience = int(params.pop("n_estimators")), int(params.pop("early_stopping_rounds"))
    booster_params = {
        "objective": "binary:logistic", "eval_metric": "aucpr", "seed": seed, "nthread": 2,
        "scale_pos_weight": float((ytr == 0).sum() / ytr.sum()),
        "max_depth": params["max_depth"], "eta": params["learning_rate"],
        "subsample": params["subsample"], "colsample_bytree": params["colsample_bytree"],
    }
    dtr, dva, dte = xgb.DMatrix(Xtr, ytr), xgb.DMatrix(Xva, yva), xgb.DMatrix(Xte)
    model = xgb.train(booster_params, dtr, rounds, evals=[(dva, "validation")],
                      early_stopping_rounds=patience, verbose_eval=False)

    s_va = to_score(predict(model, dva))
    s_te = to_score(predict(model, dte))
    amt_va = np.array([float(r["amount"]) for r in va])
    amt_te = np.array([float(r["amount"]) for r in te])
    threshold, _ = baseline.choose_threshold(yva, s_va, amt_va, costs, target)
    recall, recall_thr = recall_at_fpr(yte, s_te, float(cfg["fpr_for_recall"]))
    metrics = {
        "test_pr_auc_simulated_rate": round(pr_auc(yte, s_te), 4),
        "test_pr_auc_at_target_rate": round(pr_auc(yte, s_te, prevalence_weights(yte, target)), 4),
        f"test_recall_at_fpr_{cfg['fpr_for_recall']}": round(recall, 4),
        "test_score_at_that_fpr": recall_thr,
        "baseline_test": baseline.summary(yte, s_te, amt_te, threshold, costs, target),
    }

    store = Path(store)
    store.mkdir(parents=True, exist_ok=True)
    version = _next_version(store)
    out = store / f"xgb_v{version}"
    out.mkdir()
    model.save_model(out / "model.json")
    meta = {
        "version": version,
        "feature_version": FEATURE_VERSION,
        "columns": column_names(cats),
        "categories": cats,
        "table": str(table),
        "rows": {"train": len(tr), "validation": len(va), "test": len(te)},
        "fraud_rows": {"train": int(ytr.sum()), "validation": int(yva.sum()), "test": int(yte.sum())},
        "test_period": [te[0]["score_time"], te[-1]["score_time"]],
        "target_fraud_rate": target,
        "best_iteration": int(getattr(model, "best_iteration", rounds - 1)),
        "baseline_threshold": threshold,
        "risk_bands": cfg_all.get("model", {}).get("risk_bands", {"medium": 30, "high": 70}),
        "costs": {**baseline.DEFAULT_COSTS, **costs},
        "metrics": metrics,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    with (out / "test_scores.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["event_id", "score_time", "amount", "is_fraud", "score", "decision"])
        for r, y, s in zip(te, yte, s_te):
            w.writerow([r["event_id"], r["score_time"], r["amount"], int(y), s, baseline.decide(s, threshold)])

    promoted = _promote(store, version, metrics["test_pr_auc_at_target_rate"])
    return {"version": version, "promoted": promoted, "path": str(out), **metrics}


def _promote(store: Path, version: int, pr_auc_value: float) -> bool:
    current = store / "CURRENT"
    if current.exists():
        old = json.loads((store / f"xgb_v{current.read_text().strip()}" / "meta.json").read_text())
        if pr_auc_value < old["metrics"]["test_pr_auc_at_target_rate"]:
            return False
    current.write_text(str(version))
    return True


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Train the XGBoost risk model")
    p.add_argument("--table", required=True, help="ETL training file (.csv or .jsonl)")
    p.add_argument("--store", default=str(REPO / "models"))
    args = p.parse_args(argv)
    print(json.dumps(train(args.table, args.store), indent=2))


if __name__ == "__main__":
    main()
