"""T13: train the class-weighted XGBoost risk model and store it.

    python -m ml.train --table out_week3/training.csv [--truth out_week3/ground_truth.jsonl]

1. chronological split of the ETL table (``model.split``):
   train 60% | validation 15% (early stopping) | calibration 10% | test 15%
2. XGBoost with scale_pos_weight = legit / fraud in the training split
3. calibration (Platt) on the calibration split, weighted to the real fraud
   rate: the score is the estimated probability of fraud at ~0.1%, times 100
4. on the calibration split: the baseline / alert threshold (lowest cost) and
   the agent band (top ``agent_review_fpr`` of legit traffic)
5. on the test split, once: PR-AUC (simulated and real fraud rate), recall at
   1% FPR, baseline cost. Nothing is chosen on the test split.
6. saved as models/xgb_vN/; models/CURRENT moves to it only if it passes the
   fixed acceptance gates (``model.acceptance``)
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import xgboost as xgb

from etl.features import FEATURE_VERSION
from ml import baseline
from ml.dataset import arrival_key, categories, chronological_split, column_names, labels, load_rows, to_matrix
from ml.metrics import pr_auc, prevalence_weights, recall_at_fpr, threshold_at_fpr
from simulator.profiles import load_yaml

REPO = Path(__file__).resolve().parents[1]
DEFAULTS: dict[str, Any] = {
    "target_fraud_rate": 0.001,
    "split": [0.60, 0.15, 0.10, 0.15],
    "fpr_for_recall": 0.01,
    "agent_review_fpr": 0.01,
    "xgboost": {"n_estimators": 400, "max_depth": 4, "learning_rate": 0.05, "subsample": 0.9,
                "colsample_bytree": 0.9, "early_stopping_rounds": 40},
    "acceptance": {"min_test_fraud_rows": 20, "min_pr_auc_at_target_rate": 0.3, "min_recall_at_fpr": 0.5},
}


# -- calibration ---------------------------------------------------------------

def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def fit_platt(raw: np.ndarray, y: np.ndarray, w: np.ndarray, iters: int = 50) -> tuple[float, float]:
    """Weighted logistic regression of y on logit(raw): P = sigmoid(a * logit(raw) + b)."""
    x, y, w = _logit(raw), np.asarray(y, dtype=float), np.asarray(w, dtype=float)
    a, b = 1.0, 0.0
    theta = np.array([a, b], dtype=float)

    def loss(t: np.ndarray) -> float:
        z = t[0] * x + t[1]
        return float(np.sum(w * (np.logaddexp(0, z) - y * z)) + 0.5e-3 * ((t[0] - 1) ** 2 + t[1] ** 2))

    for _ in range(iters):  # Newton steps with a small ridge for stability
        a, b = theta
        p = np.exp(-np.logaddexp(0, -(a * x + b)))
        g = np.array([np.sum(w * (p - y) * x), np.sum(w * (p - y))]) + 1e-3 * np.array([a - 1, b])
        h = w * p * (1 - p)
        H = np.array([[np.sum(h * x * x), np.sum(h * x)], [np.sum(h * x), np.sum(h)]]) + 1e-3 * np.eye(2)
        step = np.linalg.solve(H, g)
        # A full step can overshoot and diverge when fraud and legit are almost separated: halve it until it helps.
        size, before = 1.0, loss(theta)
        while size > 1e-6 and loss(theta - size * step) > before:
            size /= 2
        theta = theta - size * step
        if np.max(np.abs(size * step)) < 1e-8:
            break
    a, b = theta
    return float(a), float(b)


def to_score(raw: np.ndarray, platt: tuple[float, float]) -> np.ndarray:
    """Risk score 0-100: calibrated probability of fraud at the real fraud rate, x 100.

    Not rounded: rounding to 0.01 ties most legit scores and moves the fixed-FPR threshold.
    """
    a, b = platt
    return 100.0 / (1 + np.exp(-(a * _logit(raw) + b)))


def predict(model: xgb.Booster, d: xgb.DMatrix, best: int | None = None) -> np.ndarray:
    """Raw model output, using the trees up to the best validation round."""
    best = getattr(model, "best_iteration", None) if best is None else best
    return model.predict(d, iteration_range=(0, best + 1) if best is not None else (0, 0))


# -- store ---------------------------------------------------------------------

def _next_version(store: Path) -> int:
    nums = [int(p.name.split("_v")[1]) for p in store.glob("xgb_v*") if p.name.split("_v")[1].isdigit()]
    return max(nums, default=0) + 1


def _git_commit() -> str | None:
    try:
        return subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:
        return None


def acceptance(metrics: dict[str, Any], fraud_test: int, gates: dict[str, Any]) -> list[str]:
    """Fixed gates a model must pass to be used. Returns the failed gates."""
    failed = []
    if fraud_test < gates["min_test_fraud_rows"]:
        failed.append(f"test fraud rows {fraud_test} < {gates['min_test_fraud_rows']}")
    if not metrics["test_pr_auc_at_target_rate"] >= gates["min_pr_auc_at_target_rate"]:
        failed.append(f"PR-AUC {metrics['test_pr_auc_at_target_rate']} < {gates['min_pr_auc_at_target_rate']}")
    if not metrics["test_recall_at_fpr"] >= gates["min_recall_at_fpr"]:
        failed.append(f"recall {metrics['test_recall_at_fpr']} < {gates['min_recall_at_fpr']}")
    return failed


def promote(store: Path, version: int, failed_gates: list[str]) -> bool:
    if failed_gates:
        return False
    new = store / "CURRENT.new"
    new.write_text(str(version))
    new.replace(store / "CURRENT")  # in one step: a reader sees the old or the new version, never an empty file
    return True


def file_hash(path: str | Path) -> str:
    """Of the content with LF line ends: git on Windows may check a table out with CRLF."""
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


# -- training ------------------------------------------------------------------

def train(table: str | Path, store: str | Path = REPO / "models", config: dict | None = None,
          seed: int = 42, truth: str | Path | None = None,
          base_tables: Sequence[str | Path] = (), activate: bool = True) -> dict[str, Any]:
    """Train on ``table``, save the model and, if it passes the gates, make it the current one.

    ``base_tables`` (tables of earlier runs) only add to the training split: early stopping, calibration,
    thresholds and test use the newest data alone. ``activate=False`` leaves models/CURRENT as it is.
    """
    cfg_all = config if config is not None else load_yaml(REPO / "config" / "simulator.yaml")
    user = cfg_all.get("model") or {}
    cfg = {**DEFAULTS, **user,
           "xgboost": {**DEFAULTS["xgboost"], **(user.get("xgboost") or {})},
           "acceptance": {**DEFAULTS["acceptance"], **(user.get("acceptance") or {})}}
    costs = cfg_all.get("costs") or {}
    target = float(cfg["target_fraud_rate"])

    rows = load_rows(table)
    tr, va, ca, te = chronological_split(rows, tuple(cfg["split"]))
    tr = [row for base in base_tables for row in load_rows(base)] + tr
    cats = categories(tr)
    X = {k: to_matrix(r, cats) for k, r in (("tr", tr), ("va", va), ("ca", ca), ("te", te))}
    y = {"tr": labels(tr), "va": labels(va), "ca": labels(ca), "te": labels(te)}
    one_class = [k for k in y if y[k].sum() == 0 or y[k].sum() == len(y[k])]
    if one_class:
        counts = {k: {"fraud": int(v.sum()), "legit": int(len(v) - v.sum())} for k, v in y.items()}
        raise ValueError(f"splits without both fraud and legit rows: {one_class} ({counts}); simulate longer")

    p = dict(cfg["xgboost"])
    rounds, patience = int(p.pop("n_estimators")), int(p.pop("early_stopping_rounds"))
    booster_params = {
        "objective": "binary:logistic", "eval_metric": "aucpr", "seed": seed, "nthread": 2,
        "scale_pos_weight": float((y["tr"] == 0).sum() / y["tr"].sum()),
        "max_depth": p["max_depth"], "eta": p["learning_rate"],
        "subsample": p["subsample"], "colsample_bytree": p["colsample_bytree"],
    }
    model = xgb.train(booster_params, xgb.DMatrix(X["tr"], y["tr"]), rounds,
                      evals=[(xgb.DMatrix(X["va"], y["va"]), "validation")],
                      early_stopping_rounds=patience, verbose_eval=False)
    raw = {k: predict(model, xgb.DMatrix(X[k])) for k in ("ca", "te")}

    platt = fit_platt(raw["ca"], y["ca"], prevalence_weights(y["ca"], target))
    s_ca, s_te = to_score(raw["ca"], platt), to_score(raw["te"], platt)
    amt_ca = np.array([float(r["amount"]) for r in ca])
    amt_te = np.array([float(r["amount"]) for r in te])

    alert_from, _ = baseline.choose_threshold(y["ca"], s_ca, amt_ca, costs, target)
    agent_from = min(threshold_at_fpr(y["ca"], s_ca, float(cfg["agent_review_fpr"])), alert_from)
    bands = {"medium": agent_from, "high": alert_from}

    recall, recall_thr = recall_at_fpr(y["te"], s_te, float(cfg["fpr_for_recall"]))
    test_bands = {b: int(np.sum([band_of(s, bands) == b for s in s_te])) for b in ("low", "medium", "high")}
    metrics = {
        "test_pr_auc_simulated_rate": round(pr_auc(y["te"], s_te), 4),
        "test_pr_auc_at_target_rate": round(pr_auc(y["te"], s_te, prevalence_weights(y["te"], target)), 4),
        "test_recall_at_fpr": round(recall, 4),
        "test_threshold_at_fpr": recall_thr,
        "fpr_for_recall": float(cfg["fpr_for_recall"]),
        "test_rows_per_band": test_bands,
        "baseline_test": baseline.summary(y["te"], s_te, amt_te, alert_from, costs, target),
    }
    failed = acceptance(metrics, int(y["te"].sum()), cfg["acceptance"])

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
        "score_meaning": "calibrated probability of fraud at target_fraud_rate, x 100",
        "platt": list(platt),
        "best_iteration": int(model.best_iteration),
        "risk_bands": bands,
        "baseline_threshold": alert_from,
        "target_fraud_rate": target,
        "costs": {**baseline.DEFAULT_COSTS, **costs},
        "data": {
            "table": Path(table).as_posix(),
            "sha256": file_hash(table),
            "base_tables": [{"table": Path(b).as_posix(), "sha256": file_hash(b)} for b in base_tables],
            "rows": {k: len(v) for k, v in (("train", tr), ("validation", va), ("calibration", ca), ("test", te))},
            "fraud_rows": {k: int(y[s].sum()) for k, s in (("train", "tr"), ("validation", "va"),
                                                          ("calibration", "ca"), ("test", "te"))},
            "test_period": [te[0]["score_time"], te[-1]["score_time"]],
        },
        "training": {"seed": seed, "split": cfg["split"], "params": booster_params, "rounds": rounds,
                     "early_stopping_rounds": patience, "xgboost_version": xgb.__version__,
                     "git_commit": _git_commit()},
        "metrics": metrics,
        "acceptance": {"gates": cfg["acceptance"], "failed": failed},
    }
    gt = _write_test_scores(out / "test_scores.csv", te, y["te"], s_te, bands, alert_from, truth)
    if gt:
        metrics["test_by_scenario"] = by_scenario(te, s_te, alert_from, gt)
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    promoted = activate and promote(store, version, failed)
    return {"version": version, "promoted": promoted, "failed_gates": failed, "risk_bands": bands,
            "path": out.as_posix(), **metrics}


def band_of(score: float, bands: dict[str, float]) -> str:
    return "high" if score >= bands["high"] else "medium" if score >= bands["medium"] else "low"


def by_scenario(rows, scores, threshold, gt) -> dict[str, Any]:
    """Per attack type, on the true labels: transactions alerted, attacks with
    at least one alert, attacks whose first test transaction is alerted."""
    out: dict[str, Any] = {}
    attacks: dict[tuple[str, str], list[tuple[tuple[str, int], float]]] = {}
    for r, s in zip(rows, scores):
        t = gt.get(r["event_id"], {})
        if t.get("is_fraud"):
            attacks.setdefault((t.get("scenario") or "unknown", t.get("attack_id") or r["event_id"]), []).append(
                (arrival_key(r), float(s)))
    for scen in sorted({k[0] for k in attacks}):
        groups = [sorted(v, key=lambda e: e[0]) for k, v in attacks.items() if k[0] == scen]
        txn = [s for g in groups for _, s in g]
        out[scen] = {
            "attacks": len(groups),
            "transactions": len(txn),
            "txn_alerted": round(float(np.mean([s >= threshold for s in txn])), 3),
            "attacks_with_an_alert": round(float(np.mean([any(s >= threshold for _, s in g) for g in groups])), 3),
            "attacks_first_txn_alerted": round(float(np.mean([g[0][1] >= threshold for g in groups])), 3),
        }
    return out


def _write_test_scores(path, rows, y, scores, bands, threshold, truth) -> dict[str, Any]:
    """Test-split scores for evaluation (T14). With --truth, adds scenario and attack_id."""
    gt = {}
    if truth:
        for line in Path(truth).read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                gt[r["event_id"]] = r
    with Path(path).open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["event_id", "score_time", "amount", "is_fraud", "score", "risk_band", "decision",
                    "true_is_fraud", "scenario", "attack_id"])
        for r, yi, s in zip(rows, y, scores):
            t = gt.get(r["event_id"], {})
            w.writerow([r["event_id"], r["score_time"], r["amount"], int(yi), s, band_of(s, bands),
                        baseline.decide(s, threshold), t.get("is_fraud", ""), t.get("scenario") or "",
                        t.get("attack_id") or ""])
    return gt


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Train the XGBoost risk model")
    p.add_argument("--table", required=True, help="ETL training file (.csv or .jsonl)")
    p.add_argument("--store", default=str(REPO / "models"))
    p.add_argument("--truth", help="ground_truth.jsonl, adds scenario/attack_id to test_scores.csv (evaluation only)")
    args = p.parse_args(argv)
    print(json.dumps(train(args.table, args.store, truth=args.truth), indent=2))


if __name__ == "__main__":
    main()
