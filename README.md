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

## Exploratory analysis notebook

Install the analysis tools into the same isolated environment and execute the notebook safely:

```sh
UV_PROJECT_ENVIRONMENT=.venv-etf uv sync --python 3.14 --extra test --extra notebook
UV_PROJECT_ENVIRONMENT=.venv-etf uv run --python 3.14 python -m etf_prices.notebook_runner
```

The runner locates the repository independently of the caller's working directory, executes from a clean kernel into a temporary notebook beside the deliverable, and publishes it only after every cell succeeds and saved plots/tables are present. Failed attempts clean their temporary output and leave the prior notebook intact. Open `notebooks/etf_eda.ipynb` to see the saved findings. The analysis reports the input run ID and retrieval time, counts, package versions, adjusted price and log-return summaries, descriptive monthly averages, ADF outcomes, joint distributions and both price/return correlation and covariance matrices. It identifies the source prices as USD/share and return covariance as squared dimensionless daily log returns.

The notebook is descriptive analysis of the held-out 2018–2022 test sample. It cannot provide an unbiased basis for choosing future model inputs or hyperparameters. No external data connection is used during analysis.


## MLP forecast experiment

The full MLP workflow requires a separate complete 2008–2022 snapshot. It writes under `data/mlp/` and leaves `data/test/` untouched:

```sh
UV_PROJECT_ENVIRONMENT=.venv-etf uv sync --python 3.14 --extra test --extra notebook
UV_PROJECT_ENVIRONMENT=.venv-etf uv run --python 3.14 python -c "from etf_prices.mlp.snapshot import fetch_snapshot; fetch_snapshot()"
UV_PROJECT_ENVIRONMENT=.venv-etf uv run --python 3.14 python -m etf_prices.notebook_runner --notebook notebooks/etf_mlp.ipynb --timeout 7200
```

The notebook performs the complete backward selection (325 candidate sets × three folds × five ETFs = 4,875 selection fits) plus five final fits. It can take many minutes. It records the selected elimination path, fit progress, fold-local convergence warnings, selected lags and metrics in the notebook and machine-readable artifacts. Each validated retrieval is stored under an immutable snapshot ID with a SHA-256 hash, and each experiment archives the exact snapshot it used. The safe runner executes in a fresh kernel into a temporary notebook and publishes it only after every cell succeeds. The test period was previously explored and remains reserved from training and selection.
