# Quickstart: ETF Exploratory Analysis

The current deliverable is the integrated notebook `notebooks/etf_study.ipynb`. It contains descriptive analysis (Step 1) and the forecasting experiment (Step 2); reusable code is provided by the installed project package under `src/etf_prices/`.

Python 3.14, uv and the existing saved inputs/results are required for cached execution. All commands use `.venv-etf`, preserving `.venv` and `.python-version`.

```sh
UV_PROJECT_ENVIRONMENT=.venv-etf uv sync --python 3.14 --extra test --extra notebook
UV_PROJECT_ENVIRONMENT=.venv-etf uv run --python 3.14 pytest -q
UV_PROJECT_ENVIRONMENT=.venv-etf uv run --python 3.14 python -m etf_prices.notebook_runner
```

The runner executes `notebooks/etf_study.ipynb` in a clean kernel into a temporary file and publishes it only after every cell succeeds and saved plots/tables are present. Failed execution leaves the prior notebook intact. Default cached mode validates the EDA and MLP source IDs and hashes, loads the saved completed model experiment, and performs no network access or model fits.

Open `notebooks/etf_study.ipynb` to inspect the saved figures, tables and narrative. Step 1 records provenance and sample settings and shows price and daily log-return summaries/dynamics, distributions, monthly and weekday means with counts, ADF diagnostics, joint distributions, and Pearson/Spearman correlation and covariance matrices. It labels price covariance in USD²/share² and log-return covariance in squared dimensionless-return units. Step 2 documents lag/target construction, purged expanding folds, selected lag features for each ETF, complete elimination paths, held-out metrics against the zero-return baseline, and source-snapshot comparison.

For a complete new acquisition and training run, set `FULL_RERUN = True` in the first code cell before executing the runner with `UV_PROJECT_ENVIRONMENT=.venv-etf uv run --python 3.14 python -m etf_prices.notebook_runner --timeout 7200`. The explicit 7,200-second per-cell timeout accommodates the previously measured full-run duration (about 1,396 seconds). That mode downloads the 2018–2022 descriptive sample and a separate 2008–2022 MLP snapshot and performs all 4,875 selection fits plus five final fits. It requires network access and can take many minutes. The test period has previously been explored; its descriptive findings must not be used to select future model settings.

The current saved study uses 1,259 price dates and 1,258 daily-return dates per ETF from 2018-01-03 through 2022-12-30. Its ADF outcomes and correlations are descriptive evidence for that historical sample, not proof of stationarity or a basis for future model selection. See the notebook's provenance and limitations sections for source retrieval times, possible vendor revisions and validation boundaries.
