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
The test split is used once, for these gates; nothing is tuned on it. `models/` and `out_*/` are
ignored by git, so new runs stay local; only the reference model `xgb_v1` and its data
`out_week3_24h/` are committed (with `git add -f`).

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

## Results: model `xgb_v1` (in the repo)

Trained on a 24-hour run, 10,000 cardholders, 3% fraud, simulation seed 42, labels with the
30-day report window. The run's data is committed in `out_week3_24h/` and the model in
`models/xgb_v1/`, so the results can be checked without re-running the simulation (about 40
minutes). The labels, ETL and training can be redone in a few minutes from the committed streams:

```
python -m simulator.labels --input out_week3_24h
python -m etl.pipeline --input out_week3_24h --as-of 2027-01-14T00:00:00Z --output out_week3_24h/training.csv
python -m ml.train --table out_week3_24h/training.csv --truth out_week3_24h/ground_truth.jsonl
```

Test period (the newest 15%): 4,372 payments, 16 attacks (4 account takeover, 7 card testing,
5 cash-out), 142 fraudulent payments by ground truth, of which 138 are labelled fraud (the other 4
belong to an attack nobody reported). All acceptance gates passed.

| Metric (test split, training seed 42) | Value |
|---|---|
| PR-AUC at the real 0.1% fraud rate | 0.37 |
| PR-AUC at the simulated 3% | 0.91 |
| Recall at 1% FPR | 1.00 |
| Baseline (T12) cost per 1,000 payments | 31 EUR (171 EUR with no detection) |
| Fraud money caught by the baseline | 88% |
| Fraud payments alerted by the baseline | 55% |
| Alerts on legitimate payments | 2.6 per 1,000 |
| Risk bands | medium from 0.58, high (alert) from 6.04 |

| Attack type (seed 42) | Attacks with at least one alert | Payments alerted | First payment alerted |
|---|---|---|---|
| Account takeover | 4 of 4 | 88% | 75% |
| Card testing | 7 of 7 | 50% | 57% |
| Cash-out | 5 of 5 | 87% | 60% |

**How stable are these numbers?** The test period has only 16 attacks, so they move with the
training seed. Five seeds (1, 7, 42, 123, 2026) on the same data gave:

| Metric | Min | Median | Max |
|---|---|---|---|
| PR-AUC at 0.1% | 0.37 | 0.44 | 0.47 |
| Recall at 1% FPR | 0.64 | 1.00 | 1.00 |
| Baseline cost per 1,000 payments (EUR) | 25 | 31 | 55 |
| Fraud payments alerted | 52% | 55% | 56% |
| Alerts per 1,000 legitimate payments | 0.7 | 2.4 | 2.6 |

Report ranges, not single values. Recall at 1% FPR jumps between 0.64 and 1.00 because that
threshold falls inside a group of tied low scores. A longer simulation or several simulation
seeds would narrow the ranges.

Reading the results:

- Every attack in the test period gets at least one alert; once alerts lead to cancels (Week 4),
  that stops the attack.
- The first payment of an attack is often missed (cash-out 60%, card testing 57% alerted); that is
  where the first money is lost.
- The score is a probability at the real fraud rate, so thresholds look small: an alert at 6
  means a 6% chance of fraud, about 60 times the average payment.
- Metrics use the ETL's point-in-time labels. 4 of the 142 fraudulent test payments are labelled
  legitimate because their attack was never reported, so label noise is small in this test period
  (about 15% of attacks are unreported in the simulator, so it can be larger elsewhere).
- The model relies mostly on burst features (`seconds_since_last_txn`, `txn_count_10m`), which
  the simulated attacks produce. Adaptive attackers (Week 4) will test this.
