---
description: "Implementation tasks for ETF test-sample price collection"
---

# Tasks: ETF Test-Sample Price Data

**Input**: Design documents from `specs/001-etf-price-data/`

**Prerequisites**: [plan.md](plan.md), [spec.md](spec.md), [research.md](research.md), [data-model.md](data-model.md), [collection contract](contracts/collection-cli.md), [quickstart.md](quickstart.md)

**Tests**: The specification defines independently testable scenarios and the constitution requires appropriate regression coverage. Tests use deterministic source fixtures; a live check is optional.

## Format: `[ID] [P?] [Story] Description`

`[P]` marks work that can proceed concurrently after prerequisites are met, without overlapping file edits. Story labels identify the associated user journey. Paths are relative to the repository root.

## Phase 1: Setup (Shared Infrastructure)

- [X] T001 Create `pyproject.toml` with Python 3.14 support, yfinance, pandas, exchange_calendars, pytest, and the `etf-prices` entry point; resolve and lock dependencies in `uv.lock` using Python 3.14 while preserving `.python-version` and the existing `.venv`.
- [X] T002 Create the package initializer in `src/etf_prices/__init__.py` and isolate test artifacts from tracked output in `data/test/` without changing unrelated ignore rules.

## Phase 2: Foundational (Blocking Prerequisites)

- [X] T003 Define fixed fund mapping and test interval in `src/etf_prices/config.py`, implementing [data-model.md](data-model.md) `ETF.symbol` uniqueness and asset-class mapping, and `Collection report.sample role`, `Collection report.requested inclusive dates`, `Collection report.exclusive source end`, and `Collection report.calendar identifier`.
- [X] T004 Define shared result and issue structures in `src/etf_prices/models.py`, implementing [data-model.md](data-model.md) `Price observation.run_id`, `Price observation.date`, `Price observation.symbol`, `Price observation.adjusted_close`, and `Collection report.overall status` with their documented constraints.

**Checkpoint**: Configuration and shared structures are available for both stories.

## Phase 3: User Story 1 - Obtain the test sample (Priority: P1)

**Goal**: Obtain and deliver the five-fund adjusted-close test sample with provenance.

**Independent Test**: With a deterministic complete source fixture, run the command and verify five symbols, adjusted closes, the inclusive interval including 2022-12-30, and matching CSV/report identifiers.

### Tests for User Story 1

- [X] T005 [P] [US1] Create deterministic download tests in `tests/test_download.py` covering five symbols, adjusted-close field selection, explicit download options, and exclusive end date.
- [X] T006 [P] [US1] Create successful command and output contract tests in `tests/test_collection_success.py` covering provenance, sample role, matching run identifiers, and inclusion of the final trading date.

### Implementation for User Story 1

- [X] T007 [US1] Implement independent per-symbol yfinance requests and field normalization in `src/etf_prices/download.py`, using the settings and source limitations in `specs/001-etf-price-data/research.md`.
- [X] T008 [P] [US1] Implement XNYS expected-session generation for the fixed interval in `src/etf_prices/calendar.py`, honoring [data-model.md](data-model.md) `Price observation.date` and `Collection report.calendar identifier`.
- [X] T009 [US1] Implement CSV and JSON serialization plus staged artifact promotion in `src/etf_prices/output.py`, enforcing [data-model.md](data-model.md) `Price observation.run_id`, `Price observation.date`, `Price observation.symbol`, `Price observation.adjusted_close`, and `Collection report` provenance, symbol counts, output path, and shared run identifier.
- [X] T010 [US1] Implement complete-path orchestration and the `etf-prices` entry point in `src/etf_prices/cli.py`, integrating `src/etf_prices/download.py`, `src/etf_prices/calendar.py`, and `src/etf_prices/output.py` according to `specs/001-etf-price-data/contracts/collection-cli.md`.

**Checkpoint**: The complete-source journey works independently; incomplete results must not be presented as complete even before the next phase is finished.

## Phase 4: User Story 2 - Identify incomplete data (Priority: P2)

**Goal**: Detect and clearly report source failures, gaps, and invalid observations without fabricating prices or reusing stale results.

**Independent Test**: Feed empty, partial, missing-session, duplicate, invalid, and out-of-range responses; verify symbol-specific diagnostics, incomplete status, blank missing values, and nonzero exit.

### Tests for User Story 2

- [X] T011 [P] [US2] Add deterministic validation tests in `tests/test_validation.py` for holidays, per-symbol and common missing sessions, empty responses, invalid prices, duplicates, and unexpected or out-of-range dates.
- [X] T012 [P] [US2] Add failure and stale-artifact contract tests in `tests/test_collection_failure.py` for network errors, partial outputs, write failures, mismatched run identifiers, incomplete status, and nonzero exit.

### Implementation for User Story 2

- [X] T013 [US2] Implement per-symbol validation and issue generation in `src/etf_prices/validation.py`, enforcing [data-model.md](data-model.md) `Price observation.date`, `Price observation.symbol`, `Price observation.adjusted_close`, the `(date, symbol)` uniqueness rule, and `Collection report.overall status` and issue details.
- [X] T014 [US2] Integrate validation, diagnostics, missing-value preservation, and nonzero incomplete exits in `src/etf_prices/cli.py`, satisfying [data-model.md](data-model.md) `Collection report.overall status` and issue details and the failure behavior in `specs/001-etf-price-data/contracts/collection-cli.md`.
- [X] T015 [US2] Harden staged output in `src/etf_prices/output.py` for partial collections and write errors so report and CSV run identifiers expose mismatches and prior successful artifacts cannot masquerade as the latest run, as required by `specs/001-etf-price-data/contracts/collection-cli.md`.

**Checkpoint**: The complete and incomplete paths both satisfy their independent scenarios.

## Phase 5: Polish & Cross-Cutting Concerns

- [X] T016 Document setup, source and usage limitations, test-sample boundaries, output interpretation, and recovery from incomplete runs in `README.md`, keeping commands consistent with `specs/001-etf-price-data/quickstart.md` and preserving the existing `.venv`.
- [X] T017 Run the deterministic suite and command checks described in `specs/001-etf-price-data/quickstart.md`; record actual results and any unavailable live-source verification in `specs/001-etf-price-data/quickstart.md`.

## Dependencies & Execution Order

- Setup T001–T002 precedes foundational T003–T004; the foundation precedes both user stories.
- US1 is the MVP: T005 and T006 can be prepared independently; T007 and T008 can run concurrently after foundation. T009 follows the shared models; T010 integrates T007–T009.
- US2 tests T011–T012 can be prepared independently after foundation. T013 uses configuration and models; T014 and T015 follow US1's corresponding CLI and output work, respectively, and integrate T013. Thus US2 can be tested with fixtures independently but depends on US1's collection/output components for the delivered command.
- T016 can begin once the interface is stable. T017 follows implementation and tests. Do not assign simultaneous writes to the same file.

## Parallel Example: User Story 1

After the foundation, prepare `tests/test_download.py` (T005) and `tests/test_collection_success.py` (T006) independently. Implement `src/etf_prices/download.py` (T007) and `src/etf_prices/calendar.py` (T008) independently; integrate them only after both are ready.

## Parallel Example: User Story 2

After the foundation, prepare `tests/test_validation.py` (T011) and `tests/test_collection_failure.py` (T012) independently. Implement `src/etf_prices/validation.py` (T013) while US1's distinct output module is being developed; defer integration into the CLI and output files until their US1 work is complete.

## Implementation Strategy

Deliver setup and shared models, then US1 as the MVP and verify its complete-source flow. Add US2's diagnostic and failure handling before considering the full feature complete. Finish with documentation, deterministic verification, and an optional live smoke test; do not claim a live download succeeded unless it was actually performed.
