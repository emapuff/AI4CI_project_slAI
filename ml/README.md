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
| `retrain.py` | T25: retrain on a finished run, switch only to a better model |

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
ignored by git, so new runs stay local; only the reference model `xgb_v2` and its data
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

## Results: model `xgb_v2` (in the repo)

Trained on a 24-hour run, 10,000 cardholders, 3% fraud, simulation seed 42, labels with the
30-day report window, XGBoost 3.4.1 and numpy 2.5.5 (pinned in `requirements.txt`: another
XGBoost version or machine can stop at a different iteration and give a different model from
the same data; on macOS XGBoost also needs `brew install libomp`). The run's data is committed in `out_week3_24h/` and the model in
`models/xgb_v2/`, so the results can be checked without re-running the simulation (about 40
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
| PR-AUC at the real 0.1% fraud rate | 0.53 |
| PR-AUC at the simulated 3% | 0.88 |
| Recall at 1% FPR | 0.74 |
| Baseline (T12) cost per 1,000 payments | 29 EUR (171 EUR with no detection) |
| Fraud money caught by the baseline | 86% |
| Fraud payments alerted by the baseline | 54% |
| Alerts on legitimate payments | 1.4 per 1,000 |
| Risk bands | medium from 0.40, high (alert) from 3.83 |

| Attack type (seed 42) | Attacks with at least one alert | Payments alerted | First payment alerted |
|---|---|---|---|
| Account takeover | 4 of 4 | 75% | 2 of 4 |
| Card testing | 7 of 7 | 50% | 7 of 7 |
| Cash-out | 5 of 5 | 87% | 3 of 5 |

"First payment" is the attack's first payment to arrive in the test period (arrival order,
`ingest_seq` inside the same second).

**How stable are these numbers?** The test period has only 16 attacks, so they move with the
training seed. Five seeds (1, 7, 42, 123, 2026) on the same data gave:

| Metric | Min | Median | Max |
|---|---|---|---|
| PR-AUC at 0.1% | 0.35 | 0.49 | 0.53 |
| Recall at 1% FPR | 0.74 | 1.00 | 1.00 |
| Baseline cost per 1,000 payments (EUR) | 26 | 29 | 44 |
| Fraud payments alerted | 53% | 54% | 62% |
| Alerts per 1,000 legitimate payments | 1.4 | 1.7 | 2.6 |

Report ranges, not single values. A longer simulation or several simulation seeds would narrow
the ranges.

Reading the results:

- Every attack in the test period gets at least one alert; once alerts lead to cancels (Week 4),
  that stops the attack.
- The first payment of an account takeover or cash-out is often missed (2 of 4 and 3 of 5
  alerted); that is where the first money is lost. Card testing is caught from its first payment.
- The score is a probability at the real fraud rate, so thresholds look small: an alert at 3.83
  means about a 3.83% chance of fraud on the calibration split, 38 times the average payment.
  On the later test period the score underestimates fraud: weighted to the real rate, payments
  in the high band average a score of 13.7 but are 27.7% fraud. Platt is fitted on only 67 frauds.
- Metrics use the ETL's point-in-time labels. 4 of the 142 fraudulent test payments are labelled
  legitimate because their attack was never reported, so label noise is small in this test period
  (about 15% of attacks are unreported in the simulator, so it can be larger elsewhere).
- The model relies mostly on burst features (`seconds_since_last_txn`, `txn_count_10m`), which
  the simulated attacks produce. Adaptive attackers (Week 4) will test this.

## Retraining (T25)

```
python -m simulator.labels --input RUN_DIR      # fraud reports, days to weeks later; needs the run's config
python -m ml.retrain --input RUN_DIR
```

`RUN_DIR` is the `--output` of a finished `closed_loop simulate` (it has the replies and timeouts of T20 in
`labels.alerts.jsonl`) or of an offline run.

1. **ETL**: replies and fraud reports become labels. A timeout stays `uncertain` and is left out.
2. **Train** on the first 40% of the run plus the tables of the current model. The next 10% stops the training, 20% set
   the calibration and thresholds, and the newest 30% are the test (`model.retraining.split`).
3. **Compare** the new and the current model on that test part, which neither was trained on, with the cost of the T12
   baseline at the real fraud rate.
4. **Switch** `models/CURRENT` only if the new model passes the gates of `model.acceptance` and is cheaper in at least 80%
   of 1,000 resamples of the test cards (`model.retraining.min_confidence`).

The new model is always kept in `models/xgb_vN/`, with the comparison in `retrain.json`. To go back, write the old number
into `models/CURRENT`. Git ignores new models: use `git add -f` to share one.

Programs that are running keep the model they loaded. After a switch, restart the router, the MCP server and the worker
together, between runs: the worker stops if its model is not the router's.

**Checked** on three closed-loop runs (seeds 301-303, 14 hours, 10,000 cardholders, 6% fraud; the fallback rule instead of the
LLM). Retrained on one run with three training seeds, and judged on the two other runs:

| Split of the new run | Switches | of them to a model that was not better on the other runs |
|---|---|---|
| 60/15/10/15, as in the first training | 6 of 9 | 3 |
| **40/10/20/30** | 4 of 9 | 0 |

The rule is careful: the 5 models it refused were better too. One run has few attacks, so a small test part can prefer a worse
model by luck. The split was chosen on these three runs, so new runs may do a little worse.

The live run has 0.1% fraud, too little to retrain on: the gates need 20 fraudulent test payments. Raise
`fraud_scenarios.fraud_rate` for a run that is meant for training.
