# Rules-Only vs Offline ML: 3% replay

This report compares Rules-Only and offline XGBoost on the exact 3,000-
cardholder, 24-hour, 3% fraud replay used for the initial Rules-Only cutoff
sweep:
`out_rules_benchmark_3pct_cutoff4/training.csv`.

## Data and chronological split

The replay has 8,875 delayed-ETL trainable rows, including 191 fraud-labelled
payments.

| Split | Rows | Fraud rows |
|---|---:|---:|
| Train | 5,325 | 86 |
| Validation | 1,331 | 33 |
| Calibration | 887 | 29 |
| Test | 1,332 | 43 |

Test period: `2026-12-14T21:52:20Z` to `2026-12-14T23:59:53Z`.

The Rules-Only 99th-percentile 1-hour spend threshold, derived from legitimate
calibration rows, is **EUR 670.7990**.

## Rules

| Rule | Points |
|---|---:|
| `txn_count_10m >= 4` | 2 |
| `amount_to_card_mean >= 3` | 1 |
| `device_new_for_card == True` and `ctx_login_anomaly_1h == True` | 2 |
| `ctx_vpn_proxy_1h == True` and `ip_country_mismatch == True` | 2 |
| `distinct_merchants_1h >= 3` | 1 |
| `ctx_new_device_1h == True` or `device_new_for_card == True` | 1 |
| `shipping_country_mismatch == True` | 1 |
| `amount_sum_1h` at or above the calibration 99th percentile | 2 |

Unknown values do not fire risk rules.

## Rules-Only cutoff results

| Cutoff | Fraud alerts | Fraud caught | Fraud money caught | Legitimate alerts | Alerts/1k legit | Cost/1k at 0.1% |
|---:|---:|---:|---:|---:|---:|---:|
| 3 | 32 | 32/43 (74.42%) | EUR 8,784.59 / EUR 12,533.66 | 5 | 3.88 | EUR 101.49 |
| 4 | 19 | 19/43 (44.19%) | EUR 7,204.13 / EUR 12,533.66 | 0 | 0.00 | EUR 124.38 |
| 5 | 7 | 7/43 (16.28%) | EUR 7,170.87 / EUR 12,533.66 | 0 | 0.00 | EUR 124.88 |
| 6 | 4 | 4/43 (9.30%) | EUR 4,550.69 / EUR 12,533.66 | 0 | 0.00 | EUR 185.74 |
| 7 | 0 | 0/43 (0.00%) | EUR 0.00 / EUR 12,533.66 | 0 | 0.00 | EUR 291.48 |

Cutoff 3 has the highest fraud capture, but produces 3.88 legitimate alerts
per 1,000. Cutoff 4 avoids legitimate alerts but catches only 44.19% of fraud
payments.

## Offline ML result

An XGBoost model was trained on the replay training table and promoted as
`models/rules_comparison_3pct/xgb_v1`.

| Metric | Offline XGBoost |
|---|---:|
| Test PR-AUC at simulated 3% | 0.8647 |
| Test PR-AUC at 0.1% target | 0.4608 |
| Recall at 1% FPR | 97.67% |
| Fraud payments caught | 42/43 (97.67%) |
| Fraud money caught | 99.96% |
| Legitimate alerts / 1,000 | 9.31 |
| Cost / 1,000 at 0.1% | EUR 33.64 |

## Direct comparison

| Metric | Rules cutoff 3 | Rules cutoff 4 | Rules cutoff 5 | XGBoost |
|---|---:|---:|---:|---:|
| PR-AUC, 0.1% target | 0.4927 | 0.4927 | 0.4927 | 0.4608 |
| Recall at 1% FPR | 74.42% | 74.42% | 74.42% | 97.67% |
| Fraud payments caught | 74.42% | 44.19% | 16.28% | 97.67% |
| Fraud money caught | EUR 8,784.59 | EUR 7,204.13 | EUR 7,170.87 | 99.96% |
| Legitimate alerts / 1,000 | 3.88 | 0.00 | 0.00 | 9.31 |
| Cost / 1,000 at 0.1% | EUR 101.49 | EUR 124.38 | EUR 124.88 | EUR 33.64 |

The Rules cutoffs share the same integer rule-score distribution, so recall at
1% FPR is identical across cutoffs 3-5. Direct action counts differ because
the alert cutoff changes which point scores become `ALERT_USER`.

On this replay, XGBoost is stronger in PR-AUC at the simulated 3% rate, recall
at 1% FPR, fraud-money capture, and target-cost. It also creates more
legitimate alerts. Rules cutoff 4 avoids false alerts but catches only 44.19%
of fraud-labelled payments.

## Reproduce

```powershell
python -m ml.rules --table out_rules_benchmark_3pct_cutoff4/training.csv --cutoff 3
python -m ml.rules --table out_rules_benchmark_3pct_cutoff4/training.csv --cutoff 4
python -m ml.rules --table out_rules_benchmark_3pct_cutoff4/training.csv --cutoff 5
python -m ml.rules --table out_rules_benchmark_3pct_cutoff4/training.csv --cutoff 6
python -m ml.rules --table out_rules_benchmark_3pct_cutoff4/training.csv --cutoff 7
python -m ml.train --table out_rules_benchmark_3pct_cutoff4/training.csv --store models/rules_comparison_3pct --truth out_rules_benchmark_3pct_cutoff4/ground_truth.jsonl
```
