# Quickstart: ETF Exploratory Analysis

Python 3.14, uv and the existing complete ETF dataset are required. Analysis uses local files only and does not access the network. All commands use `.venv-etf`, preserving `.venv` and `.python-version`.

```sh
UV_PROJECT_ENVIRONMENT=.venv-etf uv sync --python 3.14 --extra test --extra notebook
UV_PROJECT_ENVIRONMENT=.venv-etf uv run --python 3.14 pytest
UV_PROJECT_ENVIRONMENT=.venv-etf uv run --python 3.14 python -m etf_prices.notebook_runner
```

The runner finds the repository root from its installed module, starts a clean kernel using the locked project Python, resolves the sample from the repository even when invoked outside the root, and executes into a temporary file in `notebooks/`. It first removes stale temporary outputs from earlier runs and removes its own temporary file on every exit path. It atomically replaces `notebooks/etf_eda.ipynb` only after successful execution and output validation. If execution fails, the existing notebook remains unchanged and is an earlier run, not the result of the failed attempt.

Open `notebooks/etf_eda.ipynb` and inspect the saved figures, tables and narrative. The notebook records source run ID, source and retrieval timestamp, input interval, analysis UTC timestamp, test-sample designation, formula, first and last return dates, exclusions, counts, versions and ADF settings. It contains individual price and daily log-return summaries and dynamics, distributions, monthly means/counts, ADF results, joint scatter matrices, and labeled 5-by-5 correlation and covariance matrices for prices and returns. Price covariance is in USD²/share²; log-return covariance is in squared dimensionless daily log returns.

The saved analysis is grounded in the local 1,259-session dataset: five funds have 1,259 valid prices and 1,258 aligned returns each, with return dates 2018-01-03 to 2022-12-30. In the executed run, all five ADF tests rejected the unit-root null at the 5% threshold. This is evidence against that null only, not proof of full stationarity. Return correlation ranged from -0.248 (SPY–TLT) to 0.599 (TLT–SHY); price-level correlation ranged from -0.510 (TLT–DBO) to 0.888 (TLT–SHY), which must not be interpreted as return dependence. The sample's pooled mean of ETF monthly averages was highest in July and lowest in September. These results describe the held-out test period and cannot justify choosing future model inputs or settings; use separate training data for those decisions.
