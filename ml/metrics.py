"""Metrics for rare fraud: PR-AUC, recall at a fixed FPR, cost.

Training data is simulated at a higher fraud rate than reality (so a short
run has enough attacks). ``prevalence_weights`` re-weights legitimate rows so
precision and cost are reported as if fraud were ``target_rate`` (~0.1%).
Recall and FPR do not depend on the fraud rate.

One comparator everywhere: a payment is flagged when ``score >= threshold``.
"""

from __future__ import annotations

import numpy as np


def prevalence_weights(y: np.ndarray, target_rate: float | None) -> np.ndarray:
    """Weight 1 for fraud, w for legit, so the weighted fraud share is target_rate."""
    y = np.asarray(y)
    w = np.ones(len(y), dtype=float)
    p = y.mean() if len(y) else 0.0
    if target_rate and 0 < p < 1:
        w[y == 0] = (p / (1 - p)) * ((1 - target_rate) / target_rate)
    return w


def pr_auc(y: np.ndarray, score: np.ndarray, weights: np.ndarray | None = None) -> float:
    """Average precision (area under the precision-recall curve)."""
    y, score = np.asarray(y), np.asarray(score, dtype=float)
    w = np.ones(len(y)) if weights is None else np.asarray(weights, dtype=float)
    if y.sum() == 0:
        return float("nan")
    order = np.argsort(-score, kind="stable")
    y, s, w = y[order], score[order], w[order]
    tp = np.cumsum(w * (y == 1))
    fp = np.cumsum(w * (y == 0))
    last = np.r_[s[1:] != s[:-1], True]  # one point per distinct score (ties together)
    tp, fp = tp[last], fp[last]
    precision = tp / np.maximum(tp + fp, 1e-12)
    recall = tp / tp[-1]
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def threshold_at_fpr(y: np.ndarray, score: np.ndarray, max_fpr: float) -> float:
    """Lowest threshold t with FPR(score >= t) <= max_fpr (ties stay together)."""
    y, score = np.asarray(y), np.asarray(score, dtype=float)
    legit = score[y == 0]
    best = float(np.max(score)) + 1.0 if len(score) else 101.0  # flags nothing
    for t in np.unique(score)[::-1]:  # high to low
        if np.mean(legit >= t) > max_fpr:
            break
        best = float(t)
    return best


def recall_at_fpr(y: np.ndarray, score: np.ndarray, max_fpr: float) -> tuple[float, float]:
    """Best recall with FPR <= max_fpr. Returns (recall, threshold)."""
    y, score = np.asarray(y), np.asarray(score, dtype=float)
    t = threshold_at_fpr(y, score, max_fpr)
    return (float(np.mean(score[y == 1] >= t)) if (y == 1).any() else float("nan")), t
