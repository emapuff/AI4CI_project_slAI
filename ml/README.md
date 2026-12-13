# Week 3 (Anca): risk model (T13) and ML-Threshold-Only baseline (T12)

```
pip install -r requirements.txt
python -m etl.demo --minutes 360 --cardholders 10000 --fraud-rate 0.03 --out out_week3   # ~10 min
python -m ml.train --table out_week3/training.csv
```

| File | What it does |
|---|---|
| `dataset.py` | ETL table -> numbers; unknown stays NaN (XGBoost treats it as missing); split by time: 60% train, 15% validation (early stopping), 10% calibration, 15% test |
| `train.py` | Class-weighted XGBoost (`scale_pos_weight` = legit / fraud), calibration to the real fraud rate, bands, acceptance gates, model store |
| `metrics.py` | PR-AUC, threshold and recall at a fixed FPR (with the production comparator `score >= threshold`), re-weighting to ~0.1% fraud |
| `baseline.py` | T12: score >= threshold -> `ALERT_USER`, else `ALLOW`; threshold with the lowest cost on the calibration split |
| `score.py` | `Scorer.load()`, `score(row) -> 0-100`, `risk_band`, `baseline_decision` |

**What the score means.** Class weighting makes the raw model output too high, so it is
calibrated (Platt scaling) on the calibration split, re-weighted to `model.target_fraud_rate`
(0.1%). The score is the estimated probability that the payment is fraud at the real fraud rate,
times 100. This is how the model is "tuned for ~0.1%": the class weights handle the imbalance in
training, the calibration and every reported metric use the real rate.

**Bands and actions** (stored per model in `meta.json`, chosen on the calibration split, never on
the test split):

| Band | From score | Routing (Ema, T16) | T12 baseline |
|---|---|---|---|
| low | 0 | `ALLOW` | `ALLOW` |
| medium | 1% of legit traffic is above it (`agent_review_fpr`) | LLM agent | `ALLOW` (no agent) |
| high | lowest-cost alert threshold | `ALERT_USER` | `ALERT_USER` |

`CANCEL` is never chosen directly: it follows when an alert times out or the user answers
"not me" (`SimulationEngine.apply_decision`). A timeout stays labelled "uncertain".

**Model store.** Each run writes `models/xgb_vN/` with `model.json`, `meta.json` (features,
calibration, bands, data hash, seed, parameters, XGBoost version, git commit, metrics) and
`test_scores.csv`. `models/CURRENT` moves to a new version only if it passes the fixed gates in
`model.acceptance` (at least 20 test frauds, PR-AUC at 0.1% >= 0.3, recall at 1% FPR >= 0.5).
The test split is used once, for these gates; nothing is tuned on it. `models/` is generated, so
it is not in git.

**For Clementina (T14, evaluation):** run with `--truth out_week3/ground_truth.jsonl` and
`test_scores.csv` also has `true_is_fraud, scenario, attack_id`, and `meta.json` gets
`test_by_scenario` (per attack type: transactions alerted, attacks with an alert, attacks whose
first test transaction is alerted). Ground truth is used only for this evaluation, never for
training. Confidence intervals and the precision-recall curve are part of T14.

**For Ema (T15/T16):** `Scorer.load().score(row)` takes a feature row from
`etl.features.FeatureBuilder`. A warm single-row call measured about 0.5 ms (p95 0.8 ms).

**Settings to agree with the team** (`config/simulator.yaml`): `costs:` (alert 1 EUR, wrongly
cancelled payment 25 EUR, 10% of real users miss an alert), `model.agent_review_fpr`, and
`model.acceptance`.

**Data, and how far to trust the numbers.** The 6-hour run (10,000 cardholders, 3% fraud) has
167 fraud rows, but its test period holds only 28 fraud rows from 2 attacks (25 card testing,
3 cash-out, no account takeover). The model leans on burst features (`seconds_since_last_txn`,
`txn_count_10m`), which the simulated attacks make easy. Treat its metrics as a working
pipeline, not as evidence of performance. For a real evaluation, simulate at least 24 hours
(about 40 minutes on this machine) so the test period has many attacks of every type:

```
python -m etl.demo --minutes 1440 --cardholders 10000 --fraud-rate 0.03 --out out_week3_24h
python -m ml.train --table out_week3_24h/training.csv --truth out_week3_24h/ground_truth.jsonl
```

Labels are the ETL's point-in-time labels, so unreported fraud counts as legitimate, as it would
in reality.
