# Implementation Plan: ETF Test-Sample Price Data

**Branch**: `main` (no feature branch created; active feature `001-etf-price-data`) | **Date**: 2026-12-10 | **Spec**: [spec.md](spec.md)

**Input**: Feature specification from `specs/001-etf-price-data/spec.md`

## Summary

Download daily adjusted closes for SPY, TLT, SHY, GLD and DBO for the inclusive 2018-01-01 to 2022-12-30 test period using yfinance. Validate each symbol against an expected US equity session calendar, preserve missing observations as missing, and deliver a CSV with a JSON quality and provenance report. Treat source failures or invalid, duplicate, missing, or out-of-range data as incomplete.

## Technical Context

**Language/Version**: Python 3.14, available locally; explicitly select it with uv. The existing `.python-version` points to 3.15.0rc2 and must not be silently overwritten.

**Primary Dependencies**: yfinance (required source), pandas (tabular handling), exchange_calendars (XNYS expected sessions); pin resolved versions in a lockfile during implementation.

**Storage**: Local CSV observations and JSON metadata under `data/test/`, explicitly labeled test sample.

**Testing**: pytest with deterministic mocked source responses and a small calendar fixture; optional live source smoke test.

**Target Platform**: Local Linux development environment, portable Python where dependencies support it.

**Project Type**: Small Python command-line data collection tool.

**Performance Goals**: One historical request per ETF; no latency guarantee for an external service.

**Constraints**: Inclusive date boundary; no imputation; source availability and terms apply; no training or returns computation.

**Scale/Scope**: Five funds, approximately five years of daily trading sessions, one research user.

## Constitution Check

*GATE: Must pass before Phase 0 research. Re-check after Phase 1 design.*

- Explicit requirements: PASS — spec contains bounded scope, data-quality behavior and acceptance scenarios.
- Reproducible results: PASS — fixed symbols, interval, adjustment convention, dependency lock, retrieval time and source metadata; test sample separated from training.
- Verification: PASS — deterministic coverage for date boundaries, market holidays, data faults, and source failures; optional live check.
- Data and secrets: PASS — public market data only, no credentials required; source usage constraints documented.
- Simplicity: PASS — one local collection command and two output files, no service or database.

Post-design recheck: PASS. Completeness is relative to the selected exchange calendar and source response; no validation can prove that the external source itself is correct.

## Project Structure

### Documentation (this feature)

```text
specs/001-etf-price-data/
├── plan.md
├── research.md
├── data-model.md
├── quickstart.md
├── contracts/collection-cli.md
└── tasks.md             # future $speckit-tasks output
```

### Source Code (repository root)

```text
pyproject.toml                 # planned dependencies and command
uv.lock                        # planned lockfile
src/etf_prices/                # planned collection, validation, CLI
tests/                        # planned deterministic tests
data/test/                    # planned outputs and provenance
```

**Structure Decision**: Use a small package with a single collection CLI; maintain the existing project configuration and avoid modifying the user's Python version selection. Paths above describe planned files, not existing implementation.

## Complexity Tracking

No constitution violations require justification.
