# Drift Tracker

Compares a reference dataset with a production batch and reports feature drift, prediction drift, schema breaks and data quality problems as OK, WARN or ALERT.

[![CI](https://github.com/Thush099/drift-tracker/actions/workflows/tests.yml/badge.svg)](https://github.com/Thush099/drift-tracker/actions/workflows/tests.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

![Workbench after comparing the demo batches: overall ALERT, with PSI, KS and JS per numeric feature and unseen category rates for region and employment type](docs/screenshot.png)

Use this to check one batch against a baseline, for example in a scheduled job. For a live stream where labels arrive and the model should retrain itself, use [drift-detector](https://github.com/Thush099/drift-detector) instead.

## Why

A model can get worse long before you have the labels to prove it: inputs move, a new category appears, a column starts arriving empty. None of that raises an error. This tool needs only the two tables, no labels, and turns the differences into a report and an exit code a pipeline can act on.

## Quick start

```bash
git clone https://github.com/Thush099/drift-tracker.git
cd drift-tracker
python3 -m venv .venv && source .venv/bin/activate
pip install -e .

python main.py          # report on the bundled CSVs in data/
python ui/server.py     # workbench at http://127.0.0.1:8125
```

The bundled batches are synthetic and deliberately drifted (1000 rows each). The result is `ALERT`, for reasons such as:

| Finding | Value | Status |
|---|---|---|
| `credit_score` distribution moved | PSI 1.3250, mean 706.6 to 640.7 | ALERT |
| `region` has a value never seen before (`APAC`) | 11.90% of rows | ALERT |
| `employment_type` has a new value (`Contractor`) | 9.50% of rows | WARN |
| `income` started arriving empty | 8.10% null, was 0% | ALERT |
| `age` is stable | PSI 0.0166 | OK |

<details>
<summary>Report tables printed by <code>python main.py</code></summary>

```markdown
# Drift Tracker Observability Report

- **Overall Status:** `ALERT`
- **Reference Rows:** 1000 | **Current Rows:** 1000
- **Schema Status:** `OK` (missing: 0, extra: 0)

## Numeric Feature Drift

| Feature | PSI | KS Stat | KS p-value | JS Div | Ref Mean | Cur Mean | Status |
|---|---:|---:|---:|---:|---:|---:|---|
| `age` | 0.0166 | 0.0390 | 0.4326 | 0.0030 | 38.8369 | 39.1721 | **OK** |
| `income` | 0.3783 | 0.2735 | 4.934e-32 | 0.0662 | 73537.2390 | 62421.3624 | **ALERT** |
| `credit_score` | 1.3250 | 0.4790 | 3.179e-104 | 0.2163 | 706.6110 | 640.6560 | **ALERT** |
| `debt_ratio` | 0.5613 | 0.3030 | 6.548e-41 | 0.0960 | 0.2893 | 0.4191 | **ALERT** |
| `account_tenure` | 0.0307 | 0.0570 | 0.07761 | 0.0055 | 5.9422 | 6.2407 | **OK** |

## Categorical Feature Drift

| Feature | JS Div | Unseen Categories | Unseen Rate | Status |
|---|---:|---|---:|---|
| `region` | 0.0795 | APAC | 11.90% | **ALERT** |
| `employment_type` | 0.0814 | Contractor | 9.50% | **WARN** |

## Prediction Drift

| Output | Kind | PSI | KS Stat | KS p-value | JS Div | Unseen Classes | Status |
|---|---|---:|---:|---:|---:|---|---|
| `pred_proba` | probability | 1.3317 | 0.5010 | 1.837e-114 | 0.2152 | none | **ALERT** |
| `prediction` | class | 0.8319 | 0.4400 | 2.091e-87 | 0.1447 | none | **ALERT** |

## Data Quality

| Column | Ref Null | Cur Null | Null Delta | Out-of-Range | OOR Rate | Status |
|---|---:|---:|---:|---:|---:|---|
| `age` | 0.00% | 0.00% | +0.00% | 2 | 0.20% | **OK** |
| `income` | 0.00% | 8.10% | +8.10% | 16 | 1.74% | **ALERT** |
| `credit_score` | 0.00% | 0.00% | +0.00% | 87 | 8.70% | **ALERT** |
| `debt_ratio` | 0.00% | 0.00% | +0.00% | 42 | 4.20% | **WARN** |
| `account_tenure` | 0.00% | 0.00% | +0.00% | 1 | 0.10% | **OK** |
| `region` | 0.00% | 0.00% | +0.00% | 0 | 0.00% | **OK** |
| `employment_type` | 0.00% | 0.00% | +0.00% | 0 | 0.00% | **OK** |
| `pred_proba` | 0.00% | 0.00% | +0.00% | 10 | 1.00% | **WARN** |
| `prediction` | 0.00% | 0.00% | +0.00% | 0 | 0.00% | **OK** |
```

The real output continues with the list of findings.

</details>

## Checks and thresholds

| Check Category | Metric / Rule | `OK` | `WARN` | `ALERT` |
|---|---|---|---|---|
| **Numeric Feature Drift** | Population Stability Index (`compute_psi`, 10 quantile bins + smoothing) | `< 0.10` | `0.10 to 0.25` | `>= 0.25` |
| | Two-sample Kolmogorov-Smirnov (`ks_2samp` statistic & p-value) | Reported alongside PSI | `p < ks_alpha` adds at least `WARN` | never |
| | Jensen-Shannon Divergence (base 2, `[0, 1]`) | `< 0.05` | `0.05 to 0.15` | `>= 0.15` |
| **Categorical Feature Drift** | Jensen-Shannon Divergence (base 2, `[0, 1]`) | `< 0.05` | `0.05 to 0.15` | `>= 0.15` |
| | Unseen Categories (`new_categories`) | None | Unseen rate `< 10%` | Unseen rate `>= 10%` |
| **Prediction Drift** | PSI and JS with the cutoffs above, plus KS for numeric outputs | No `WARN` or `ALERT` condition | PSI `>= 0.10`, JS `>= 0.05`, an unseen class, or KS `p < ks_alpha` on scores | PSI `>= 0.25` or JS `>= 0.15` |
| **Data Quality** | Change in null rate, either direction | `< 2%` | `2% to 5%` | `>= 5%` or current batch is 100% null |
| | Out-of-range rate (vs. reference `[min, max]`) | `< 1%` | `1% to 5%` | `>= 5%` |
| **Schema Validation** | Missing, extra, or dtype-mismatched columns | None | Extra columns | Missing / dtype mismatch |

A column's status is the worst of its checks, and the overall status is the worst column or schema result. KS is a secondary signal (`ks_alpha=0.05`): large batches make tiny shifts significant, so it can raise a column to `WARN` but never to `ALERT`.

## How it works

```mermaid
flowchart LR
    R["Reference"] --> S["Schema check"]
    C["Current batch"] --> S
    S --> N["Numeric: PSI, KS, JS"]
    S --> K["Categorical: JS, unseen values"]
    S --> P["Prediction drift"]
    S --> Q["Nulls and out-of-range"]
    N --> O["Worst status wins"]
    K --> O
    P --> O
    Q --> O
```

Design choices:

- **Bins come from the reference only,** as quantiles, with open outer edges, so values outside the old range are still counted.
- **Columns with few distinct values get one bin per value.** Quantile edges would merge a 0/1 flag into a single bin and report no drift.
- **Several measures, not one.** PSI and Jensen-Shannon measure how much a distribution moved; KS says whether the move is likely to be noise.
- **Type changes are reported, not compared.** A column that turns from numeric to text raises `ALERT` in the schema check and skips the drift metrics.

## CLI

```bash
python main.py \
  --reference data/reference.csv \
  --current data/production_drifted.csv \
  --output-json outputs/drift_report.json \
  --output-markdown outputs/drift_report.md \
  --output-csv outputs/drift_summary.csv
```

Use `--fail-on alert` or `--fail-on warn` to exit `1` and stop a pipeline (`warn` also fails on `ALERT`). The default, `none`, always exits `0` after a successful comparison.

<details>
<summary>Other flags and threshold overrides</summary>

| Flag | Default | Meaning |
|---|---|---|
| `--prediction-col` | `prediction` | Model output column, if present |
| `--proba-col` | `pred_proba` | Score or probability column, if present |
| `--target-col` | `target` | Label column, left out of feature drift |
| `--demo` | off | Generate synthetic batches in memory |
| `--seed` | `42` | Seed for `--demo` |
| `--config` | none | JSON file of threshold overrides |

`--reference` and `--current` must be given together. A missing file is reported by name.

The PSI, JS, KS, null-rate and out-of-range cutoffs are `DriftTrackerConfig` fields (`config.py`). The 10% unseen-category cutoff is fixed in the code. Override only what you need:

```bash
cat > thresholds.json <<'JSON'
{ "null_delta_warn": 0.01, "null_delta_alert": 0.02, "psi_alert": 0.3 }
JSON

python main.py --config thresholds.json --fail-on alert
```

Unknown keys and non-numeric values are rejected by name, and an invalid file exits `2`, so a typo cannot silently leave a default in place.

</details>

## Library and web UI

```python
import pandas as pd
from src.pipeline import DriftTracker

report = DriftTracker().compare(
    pd.read_csv("data/reference.csv"), pd.read_csv("data/production_drifted.csv")
)
print(report.overall_status, len(report.alerts), len(report.warnings))
# ALERT 8 3
```

The workbench (`ui/server.py`, standard library HTTP server) runs the same `compare()` call on generated demo data or two pasted CSVs, up to 2,000,000 bytes each.

## Limitations

- Each column is tested on its own. A change in how two features relate, with both marginals unchanged, is not detected.
- It does not measure model accuracy. Drift is a reason to look, not proof that the model got worse.
- Out-of-range means outside the reference minimum and maximum, so a few new extremes are normal in a large batch.
- CSV files are loaded fully into memory with pandas.

## Development

```bash
pip install -e ".[dev]"
pytest
ruff check . && ruff format --check .
mypy config.py main.py src
```

## License

MIT, see [LICENSE](LICENSE).
