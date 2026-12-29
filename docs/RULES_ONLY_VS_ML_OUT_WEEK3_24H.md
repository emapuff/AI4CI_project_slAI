# Rules-Only vs Offline ML: out_week3_24h

This report compares the Rules-Only baseline with offline XGBoost `xgb_v2`
on the exact committed 24-hour dataset:
`out_week3_24h/training.csv`.

## Data and chronological split

| Split | Rows | Fraud rows |
|---|---:|---:|
| Train | 17,487 | 477 |
| Validation | 4,371 | 66 |
| Calibration | 2,915 | 67 |
| Test | 4,372 | 138 |

Test period: `2026-12-14T21:46:50Z` to `2026-12-14T23:59:59Z`.

The Rules-Only 99th-percentile 1-hour spend threshold, derived from legitimate
calibration rows, is **EUR 411.1601**.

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
| 3 | 101 | 101/138 (73.19%) | EUR 10,679.38 / EUR 23,541.53 | 15 | 3.54 | EUR 106.32 |
| 4 | 66 | 66/138 (47.83%) | EUR 9,663.37 / EUR 23,541.53 | 5 | 1.18 | EUR 105.17 |
| 5 | 16 | 16/138 (11.59%) | EUR 9,359.89 / EUR 23,541.53 | 1 | 0.24 | EUR 103.71 |
| 6 | 6 | 6/138 (4.35%) | EUR 6,101.45 / EUR 23,541.53 | 0 | 0.00 | EUR 126.42 |
| 7 | 3 | 3/138 (2.17%) | EUR 3,563.05 / EUR 23,541.53 | 0 | 0.00 | EUR 144.79 |

Cutoff 5 has the lowest target-cost among the tested rules cutoffs, but catches
only 11.59% of fraud payments. Cutoff 4 catches 47.83% of fraud payments and
41.05% of fraud money, with 1.18 legitimate alerts per 1,000.

## Offline ML result

`xgb_v2` was trained on the same chronological splits.

| Metric | XGBoost `xgb_v2` |
|---|---:|
| Test PR-AUC at simulated 3% | 0.8817 |
| Test PR-AUC at 0.1% target | 0.5263 |
| Recall at 1% FPR | 73.91% |
| Fraud payments caught | 54.35% |
| Fraud money caught | 86.49% |
| Legitimate alerts / 1,000 | 1.42 |
| Cost / 1,000 at 0.1% | EUR 28.54 |

## Direct comparison

| Metric | Rules cutoff 3 | Rules cutoff 4 | Rules cutoff 5 | XGBoost |
|---|---:|---:|---:|---:|
| PR-AUC, 0.1% target | 0.2175 | 0.2175 | 0.2175 | 0.5263 |
| Recall at 1% FPR | 73.19% | 73.19% | 73.19% | 73.91% |
| Fraud payments caught | 73.19% | 47.83% | 11.59% | 54.35% |
| Fraud money caught | EUR 10,679.38 | EUR 9,663.37 | EUR 9,359.89 | 86.49% |
| Legitimate alerts / 1,000 | 3.54 | 1.18 | 0.24 | 1.42 |
| Cost / 1,000 at 0.1% | EUR 106.32 | EUR 105.17 | EUR 103.71 | EUR 28.54 |

XGBoost has substantially better PR-AUC and much lower target-cost. Rules
cutoff 3 has slightly higher fraud payment capture in this test, but also
produces more legitimate alerts. XGBoost also recovers substantially more fraud
money.

## Reproduce

```powershell
python -m ml.rules --table out_week3_24h/training.csv --cutoff 3
python -m ml.rules --table out_week3_24h/training.csv --cutoff 4
python -m ml.rules --table out_week3_24h/training.csv --cutoff 5
python -m ml.rules --table out_week3_24h/training.csv --cutoff 6
python -m ml.rules --table out_week3_24h/training.csv --cutoff 7
```
