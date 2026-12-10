# Collection CLI Contract

Command: `UV_PROJECT_ENVIRONMENT=.venv-etf uv run --python 3.14 etf-prices` from the repository root after implementation and dependency installation.

- No input arguments are required; the command uses the fixed five symbols and the inclusive test interval.
- Outputs: `data/test/etf_adjusted_close.csv` and `data/test/etf_collection_report.json`. CSV columns are `run_id,date,symbol,adjusted_close`; JSON fields and validation are defined in [data-model.md](../data-model.md).
- A successful collection writes both matching run artifacts, reports their paths and complete status, and exits 0.
- An incomplete collection writes a matching diagnostic report and, when possible, a partial CSV with blank missing prices; it prints the affected symbols and exits nonzero. A previous successful artifact must never be reported as the current result. Write staged files and promote with a shared run ID; if artifact writing fails, exit nonzero and report the failure. Readers must reject a mismatched report and CSV. The command publishes an incomplete report before retrieval when it can write to the output directory; a completed report is written only after the matching CSV is promoted. If the initial marker write fails, the command exits before retrieval and any previous artifact pair remains untouched, so the caller must treat it as stale.
- Network access is required. A failed request, empty response, missing session, duplicate, invalid value, or unexpected date is reported and never silently presented as complete.
