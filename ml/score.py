"""Load the current model and score feature rows (for routing and evaluation).

    from ml.score import Scorer
    scorer = Scorer.load()                 # models/CURRENT
    s = scorer.score(feature_row)          # 0-100
    scorer.risk_band(s)                    # "low" | "medium" | "high"
    scorer.baseline_decision(s)            # "ALLOW" | "ALERT_USER"  (T12)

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
from ml.dataset import to_matrix
from ml.train import REPO, to_score


@dataclass
class Scorer:
    model: xgb.Booster
    meta: dict[str, Any]

    @classmethod
    def load(cls, store: str | Path = REPO / "models", version: int | None = None) -> "Scorer":
        store = Path(store)
        v = version if version is not None else int((store / "CURRENT").read_text().strip())
        meta = json.loads((store / f"xgb_v{v}" / "meta.json").read_text(encoding="utf-8"))
        if meta["feature_version"] != FEATURE_VERSION:
            raise ValueError(f"model v{v} uses features v{meta['feature_version']}, code has v{FEATURE_VERSION}; retrain")
        model = xgb.Booster()
        model.load_model(store / f"xgb_v{v}" / "model.json")
        return cls(model, meta)

    def score_many(self, rows: list[dict[str, Any]]) -> np.ndarray:
        d = xgb.DMatrix(to_matrix(rows, self.meta["categories"]))
        best = int(self.meta["best_iteration"])
        return to_score(self.model.predict(d, iteration_range=(0, best + 1)))

    def score(self, row: dict[str, Any]) -> float:
        return float(self.score_many([row])[0])

    def risk_band(self, score: float) -> str:
        bands = self.meta["risk_bands"]
        return "high" if score >= bands["high"] else "medium" if score >= bands["medium"] else "low"

    def baseline_decision(self, score: float) -> str:
        return baseline.decide(score, self.meta["baseline_threshold"])
