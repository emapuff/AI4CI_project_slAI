# Week 3 (Anca): risk model (T13) and ML-Threshold-Only baseline (T12)

```
pip install -r requirements.txt
python -m etl.demo --minutes 360 --cardholders 10000 --fraud-rate 0.03 --out out_week3   # ~10 min
python -m ml.train --table out_week3/training.csv
```

| File | What it does |
|---|---|
| `dataset.py` | ETL table -> numbers; unknown stays NaN (XGBoost treats it as missing); split by time: 70% train, 15% validation, 15% test |
| `train.py` | Class-weighted XGBoost (`scale_pos_weight` = legit / fraud), metrics, model store |
| `metrics.py` | PR-AUC, recall at a fixed FPR, re-weighting to the real ~0.1% fraud rate |
| `baseline.py` | T12: score >= threshold -> `ALERT_USER`, else `ALLOW`; threshold with the lowest cost on validation |
| `score.py` | `Scorer.load()`, `score(row) -> 0-100`, `risk_band`, `baseline_decision` |

**Model store.** Each run writes `models/xgb_vN/` with `model.json`, `meta.json` (features,
split sizes, metrics, threshold, costs) and `test_scores.csv`. `models/CURRENT` names the version
in use and only moves if the new model's test PR-AUC (at the real fraud rate) is at least as
good. `models/` is generated, so it is not in git.

**For Clementina (T14, evaluation):** `test_scores.csv` has `event_id, score_time, amount,
is_fraud, score, decision` for the test period. `ml.metrics` has the PR-AUC and recall-at-FPR
code already used here; reuse it or check against it.

**For Ema (T15/T16, routing and latency):** `Scorer.load().score(row)` takes a feature row from
`etl.features.FeatureBuilder`; `risk_band(score)` uses `model.risk_bands` in
`config/simulator.yaml` (medium from 30, high from 70).

**Settings to agree with the team** (`config/simulator.yaml`): `costs:` (alert 1 EUR, wrongly
cancelled payment 25 EUR, 10% of real users miss an alert) and `model.risk_bands`.

**Data note.** Training data is simulated at 3% fraud so a 6-hour run has enough attacks
(167 fraud rows); metrics and costs are also reported re-weighted to 0.1%. Labels are the ETL's
point-in-time labels, so unreported fraud counts as legitimate, as it would in reality.
