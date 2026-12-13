# Offline ETL (Week 2, Anca)

Turns the stored history into a training table: one row per transaction, with features computed
only from what had arrived before it was scored, and the label known at `as_of`.

| File | What it does |
|---|---|
| `features.py` | Feature definitions (`FEATURE_SPEC`) and the per-card state `FeatureBuilder`. Shared with the online processor. |
| `labels.py` | Joins the labels known at `as_of`: fraud / legit / uncertain / pending. |
| `loader.py` | Reads and writes tables (JSONL, Parquet file or Parquet folder). The only file that changes when storage moves to PostgreSQL. |
| `pipeline.py` | The ETL itself and its command line. Writes the training file, a snapshot of all rows and a manifest. |
| `demo.py` | Simulate, write delayed labels, build the table, in one command. |

Delayed labels are produced by `simulator/labels.py`.

Quick start:

```
python -m etl.demo --minutes 120 --cardholders 10000 --fraud-rate 0.03
```

The rules (arrival order, unknown values, label meanings, storage layout) are in
`docs/WEEK2_CONTRACTS.md`. Tests: `tests/test_etl.py` and `tests/test_labels.py`.
