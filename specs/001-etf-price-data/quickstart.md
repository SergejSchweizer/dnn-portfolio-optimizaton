# Quickstart: ETF Test-Sample Collection

These commands describe the planned implementation; they become runnable after `$speckit-implement` creates the package and tests.

## Prerequisites

Python 3.14 and uv are required. The live retrieval requires network access to Yahoo Finance. Commands use `.venv-etf` so the existing `.python-version` and `.venv` are not modified.

## Setup and deterministic checks

```sh
UV_PROJECT_ENVIRONMENT=.venv-etf uv sync --python 3.14 --extra test
UV_PROJECT_ENVIRONMENT=.venv-etf uv run --python 3.14 pytest
```

Tests should cover five symbols, adjusted-close selection, the exclusive source end, holiday handling, missing sessions including dates absent for every ETF, partial or empty responses, invalid/duplicate/out-of-range data, and stale-output protection without requiring network access.

## Live collection

```sh
UV_PROJECT_ENVIRONMENT=.venv-etf uv run --python 3.14 etf-prices
```

Check the two files in `data/test/`. Their run identifiers must match; the report must show `complete`, all five ETFs, the source and adjustment convention, and the requested dates. The CSV must contain no dates outside the interval and must include 2022-12-30 if available. If the source is unavailable or validation finds issues, expect a nonzero exit and inspect the incomplete report before using the data. If the command cannot write its initial status marker, it exits before retrieval and leaves any previous artifact pair untouched; treat the artifacts as stale until a run completes successfully. A live result is subject to source terms and later revision.

## Verification record

Verified on 2026-12-10 with Python 3.14.7:

- `UV_PROJECT_ENVIRONMENT=.venv-etf uv run --python 3.14 pytest -q` — 15 passed.
- `UV_PROJECT_ENVIRONMENT=.venv-etf uv run --python 3.14 etf-prices` — completed successfully against Yahoo Finance.
- Artifact validation — complete report, matching run identifiers, 6,295 rows across five ETFs, 1,259 expected sessions per ETF, dates 2018-01-02 through 2022-12-30.
