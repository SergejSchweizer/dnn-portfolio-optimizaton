# ETF Test-Sample Prices

This project retrieves adjusted daily closing prices for SPY (equity), TLT (long-term Treasury bonds), SHY (cash-like short-term Treasury bonds), GLD (gold), and DBO (crude oil) for the test period 2018-01-01 through 2022-12-30 inclusive.

## Setup

Python 3.14 and `uv` are required. The commands below use a separate `.venv-etf` environment so the existing environment and `.python-version` selection are left intact:

```sh
UV_PROJECT_ENVIRONMENT=.venv-etf uv sync --python 3.14 --extra test
UV_PROJECT_ENVIRONMENT=.venv-etf uv run --python 3.14 pytest
```

## Collect the sample

```sh
UV_PROJECT_ENVIRONMENT=.venv-etf uv run --python 3.14 etf-prices
```

The command writes `data/test/etf_adjusted_close.csv` and `data/test/etf_collection_report.json`. The CSV contains a row for each ETF and expected XNYS session. Missing prices remain blank. The report records the source, retrieval timestamp, adjustment settings, versions, per-symbol counts, validation issues, and whether the collection is complete. These generated files are ignored by git by default.

Use the sample only after verifying that the report status is `complete` and that the CSV and report run identifiers match. An incomplete report means a download, validation, or output issue occurred; inspect its issues before using the data. When the initial status marker can be written, a failed new run is marked incomplete before downloading, so an earlier successful dataset is not mistaken for the latest run. If that first marker write itself fails (for example, because the output directory is read-only), collection exits before downloading and the previous CSV/report pair remains untouched; consumers cannot infer that attempt from those files, so check the command exit status and resolve the write failure before treating the artifacts as current. `etf_prices.output.read_complete_sample()` enforces report status and matching run identifiers for programmatic reads.

The 2018–2022 period is a test sample and must not be used to fit models. Validation compares against the XNYS calendar, which is an expected-session baseline and does not prove Yahoo Finance data is correct. The data comes from Yahoo Finance through the community-maintained yfinance library, may change when the source revises historical values, and is subject to Yahoo Finance terms. yfinance documents intended personal use; review the source terms before other uses.

## Integrated study notebook

The single deliverable notebook is `notebooks/etf_study.ipynb`. It presents Step 1 (the 2018–2022 descriptive analysis) and Step 2 (the 2008–2022 MLP forecasting experiment), with the methods implemented in the installed `src/etf_prices/study.py` helper module. Install notebook dependencies, then run its saved cache mode:

```sh
UV_PROJECT_ENVIRONMENT=.venv-etf uv sync --python 3.14 --extra test --extra notebook
UV_PROJECT_ENVIRONMENT=.venv-etf uv run --python 3.14 python -m etf_prices.notebook_runner
```

The runner executes in a clean kernel into a temporary file and publishes the notebook only after every cell succeeds and saved plots/tables are present. Cached mode validates the EDA and MLP source IDs and hashes, loads the saved completed experiment, and performs no model fits. The notebook displays selected features for each ETF, SFFS elimination paths, held-out metrics against a zero-return baseline, EDA diagnostics and source provenance. Lag features `lag_1`–`lag_30` are trailing compounded simple returns over 1–30 sessions, ending at the forecast origin; the target is the forward 25-session compounded simple return in decimal units. The extended search also includes its registered 10- and 50-session compounded-return features; `lag_25` is past-looking and distinct from the future 25-session target.

To acquire both data samples and repeat the complete experiment, set `FULL_RERUN = True` in the notebook's first code cell, then execute it with `UV_PROJECT_ENVIRONMENT=.venv-etf uv run --python 3.14 python -m etf_prices.notebook_runner --timeout 21600`. For a new SFFS run using already validated cached input snapshots, set `RETRAIN_SFFS = True` instead; this skips downloads. The full Sequential Forward Floating Selection (SFFS) evaluates trailing compounded simple-return lag features 1–30 across three temporal folds separately for each ETF, with each window ending at the forecast origin. The forecast target is the subsequent 25-session compounded simple return in decimal units. Its candidate count is path-dependent: at least 465 distinct subsets per ETF (6,975 selection fits across all five ETFs), with conditional exclusions potentially increasing this substantially, followed by five final fits. Pickleable model fits run in isolated processes, with BLAS/OpenMP thread counts limited to one; workers follow the process CPU-affinity mask. Checkpoints are saved every 25 new subsets and completed ETF results can be resumed. The run can take hours. Versioned snapshots, model results, predictions and provenance are written under `data/mlp/`. The held-out 2018–2022 sample remains excluded from training and selection.

For the expanded ETF feature study, set `EXPERIMENT_MODE = "extended"` and
`RETRAIN_EXTENDED_SFFS = True` in `notebooks/etf_study.ipynb`. The new path
can use Yahoo Finance snapshots without signed point-in-time evidence for an
explicitly exploratory study. A later Yahoo Finance download does not prove
historical availability; reports disclose possible retrospective revisions.
Verified evidence can optionally use trusted Ed25519 public keys in
`ETF_POINT_IN_TIME_PUBLIC_KEYS` (JSON mapping key IDs to PEM public-key text).
OHLC features are included where consistent verified data is available; otherwise
exclusions are recorded. The matched lag-only comparison uses the same rows and
folds. The full expanded search has up to 111 candidates per ETF and requires at
least 93,240 fold fits across five ETFs, plus floating steps and the lag-only
comparison. Worker allocation respects available CPU resources and limits inner
numerical threads. Interrupted runs reuse only compatible fingerprinted
checkpoints; keep the input snapshots and keys unchanged when resuming.
