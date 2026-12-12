# Notebook Contract

> **Historical contract:** This contract describes the original separate EDA notebook. The final deliverable is consolidated into `notebooks/etf_study.ipynb`; use [quickstart.md](../quickstart.md) for current execution instructions.

Deliver `notebooks/etf_eda.ipynb` as an executed notebook with saved outputs. It reads `data/test/etf_adjusted_close.csv` and `data/test/etf_collection_report.json` using `read_complete_sample`; no network or data refresh is required.

The notebook contains concise narrative and saved tables and labeled plots for all five ETFs, covering price and daily log-return dynamics, summary statistics, individual and joint distributions, and distinct 5-by-5 Pearson correlation and sample covariance matrices for prices and returns. It includes a calendar-month return summary with counts, log-return ADF diagnostics, provenance and test-sample caveats. Interpret price-level correlations carefully and label all units. Record the collection run ID and analysis settings alongside outputs.

From a fresh kernel, running all cells must complete with valid inputs and save outputs into the notebook. Incomplete or invalid input must stop execution clearly, rather than producing a successful analysis. An unavailable ADF test must be shown as unavailable with the reason and never called stationary. If execution fails, old embedded outputs must not be presented as a fresh successful run; clear outputs before execution and save only a fully executed notebook, preserving the prior file separately if needed.
