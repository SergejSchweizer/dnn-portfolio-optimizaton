# Implementation Plan: ETF Exploratory Data Analysis

**Branch**: `main` (no feature branch created; active feature `002-etf-exploratory-analysis`) | **Date**: 2026-12-10 | **Spec**: [spec.md](spec.md)

**Input**: `specs/002-etf-exploratory-analysis/spec.md`

> **Historical planning record:** This plan predates the notebook consolidation. The sole current deliverable is `notebooks/etf_study.ipynb`; `notebooks/etf_eda.ipynb` below records the original implementation target. Follow [quickstart.md](quickstart.md) for current execution instructions.

## Summary


Create a concise, executed Jupyter notebook with saved tables, figures and interpretations for adjusted prices and daily log returns of five ETFs. Show individual and joint distributions, correlation and covariance for both representations, time dynamics, descriptive seasonality and log-return ADF tests. The 2018–2022 data is a designated test sample: its exploration is descriptive and cannot justify choosing a future model's input representation without leaking holdout information.

## Technical Context

**Language/Version**: Existing Python 3.14 project and separate `.venv-etf`; preserve `.venv` and `.python-version`.

**Primary Dependencies**: Existing pandas and `etf_prices.output.read_complete_sample`; add matplotlib, statsmodels, Jupyter kernel and notebook execution tooling with versions locked in `uv.lock`.

**Storage**: Existing `data/test/` inputs; executed notebook `notebooks/etf_eda.ipynb` with embedded outputs and source metadata.

**Testing**: pytest for transformation and diagnostic edge cases; execute the notebook headlessly from a clean kernel and inspect saved outputs and provenance.

**Target Platform**: Local Linux, interactive notebook and headless execution.

**Project Type**: Jupyter notebook with small reusable analysis helpers in the existing Python package as needed.

**Performance Goals**: No latency target; run on the five-fund local sample without network access.

**Constraints**: Do not refetch or mutate input, fabricate observations, claim predictive seasonality, or use test-period findings to choose model settings. Record unavailable ADF results without calling them stationary.

**Scale/Scope**: Five ETFs, approximately 1,259 price dates and 1,258 daily log-return dates; descriptive exploration, not fitting or forecasting.

## Constitution Check

*GATE: Must pass before Phase 0 research. Re-check after Phase 1 design.*

- Explicit requirements: PASS — stories, data constraints, notebook outputs and error cases are specified.
- Reproducible results: PASS — transformation, ADF settings, alignment, input run ID and dependency versions are recorded; test designation and leakage risks are explicit.
- Verification: PASS — deterministic checks cover log returns, statistics, ADF, alignment and invalid input, plus full notebook execution.
- Data and secret protection: PASS — read existing local market data; preserve provenance and usage limitations.
- Simplicity: PASS — one notebook, existing data reader and reusable helpers only where needed.

**Post-design gate**: PASS. ADF on this test sample is descriptive; future model input selection needs separate training data. Inspection means this period is no longer blind to the analyst.

## Project Structure

### Documentation (this feature)

```text
specs/002-etf-exploratory-analysis/
├── spec.md
├── plan.md
├── research.md
├── data-model.md
├── quickstart.md
├── contracts/notebook.md
└── tasks.md              # future $speckit-tasks output
```

### Source Code (repository root)

```text
notebooks/etf_eda.ipynb    # planned executed, saved notebook
src/etf_prices/            # existing package; add analysis helpers as needed
tests/                     # planned deterministic and notebook checks
pyproject.toml, uv.lock    # dependency updates
```

**Structure Decision**: The executed notebook is the primary deliverable, including saved plot outputs and interpretations. Extend the existing package and strict input reader; do not introduce a separate analysis CLI.

## Complexity Tracking

No constitution violations require justification.
