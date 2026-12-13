"""Load the current model and score feature rows (for routing and evaluation).

    from ml.score import Scorer
    scorer = Scorer.load()                 # models/CURRENT
    s = scorer.score(feature_row)          # 0-100: P(fraud) at the real fraud rate, x 100
    scorer.risk_band(s)                    # "low" | "medium" | "high"
    scorer.baseline_decision(s)            # "ALLOW" | "ALERT_USER"  (T12)

Bands (set per model in training, stored in meta.json): ``high`` from the
cost-optimal alert threshold, ``medium`` from the score above which the top
1% of legitimate traffic falls (what the agent reviews). The T12 baseline
alerts exactly the ``high`` band; ``medium`` is allowed because the baseline
has no agent.

``feature_row`` is a row from ``etl.features.FeatureBuilder`` (online) or the
ETL table (offline): the same features either way.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import xgboost as xgb

from etl.features import FEATURE_VERSION
from ml import baseline
from ml.dataset import column_names, to_matrix
from ml.train import REPO, band_of, predict, to_score


@dataclass
class Scorer:
    model: xgb.Booster
    meta: dict[str, Any]

    @classmethod
    def load(cls, store: str | Path = REPO / "models", version: int | None = None) -> "Scorer":
        store = Path(store)
        current = store / "CURRENT"
        if version is None and not current.exists():
            raise FileNotFoundError(f"no accepted model in {store}: no version passed the acceptance gates yet")
        v = version if version is not None else int(current.read_text().strip())
        meta = json.loads((store / f"xgb_v{v}" / "meta.json").read_text(encoding="utf-8"))
        if meta["feature_version"] != FEATURE_VERSION:
            raise ValueError(f"model v{v} uses features v{meta['feature_version']}, code has v{FEATURE_VERSION}; retrain")
        if column_names(meta["categories"]) != meta["columns"]:
            raise ValueError(f"model v{v} was trained on other feature columns or column order than the code builds; retrain")
        model = xgb.Booster()
        model.load_model(store / f"xgb_v{v}" / "model.json")
        return cls(model, meta)

    def score_many(self, rows: list[dict[str, Any]]) -> np.ndarray:
        d = xgb.DMatrix(to_matrix(rows, self.meta["categories"]))
        raw = predict(self.model, d, int(self.meta["best_iteration"]))
        return to_score(raw, tuple(self.meta["platt"]))

    def score(self, row: dict[str, Any]) -> float:
        return float(self.score_many([row])[0])

    def risk_band(self, score: float) -> str:
        return band_of(score, self.meta["risk_bands"])

    def baseline_decision(self, score: float) -> str:
        return baseline.decide(score, self.meta["baseline_threshold"])
