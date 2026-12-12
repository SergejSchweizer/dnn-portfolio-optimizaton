---
description: "Implementation tasks for the ETF exploratory analysis notebook"
---
# Tasks: ETF Exploratory Data Analysis

> **Historical task record:** Completed notebook paths below refer to the original split implementation. The current sole notebook is `notebooks/etf_study.ipynb`; see [quickstart.md](quickstart.md) for current executable instructions.

**Input**: Design documents from `specs/002-etf-exploratory-analysis/`

**Prerequisites**: [spec.md](spec.md), [plan.md](plan.md), [research.md](research.md), [data-model.md](data-model.md), [notebook contract](contracts/notebook.md), [quickstart.md](quickstart.md)

**Tests**: The specification includes independent test scenarios and failure outcomes; regression checks also follow the project constitution.

## Format: `[ID] [P?] [Story] Description`

`[P]` marks independent work in separate files after its prerequisites. Story labels connect tasks to the user scenarios. Paths are relative to the repository root.

## Phase 1: Setup

- [X] T001 Add matplotlib, statsmodels, Jupyter kernel and notebook execution dependencies to `pyproject.toml`, including a `notebook` extra; update `uv.lock` using Python 3.14 and `UV_PROJECT_ENVIRONMENT=.venv-etf`, preserving `.venv` and `.python-version`.

## Phase 2: Foundational

- [X] T002 Add validated input loading and aligned log-return calculation in `src/etf_prices/eda_data.py` using `read_complete_sample`; implement [data-model.md](data-model.md) `Validated price sample.status`, `Validated price sample.run ID`, `Validated price sample.adjusted close`, `Daily log return.log_return`, `Daily log return.date`, and `Daily log return.symbol` and their stated validation and alignment rules.
- [X] T003 Add the notebook structure and input/provenance cells in `notebooks/etf_eda.ipynb`, implementing [data-model.md](data-model.md) `Executed notebook.input run ID`, `Executed notebook.input interval`, `Executed notebook.analysis UTC timestamp`, `Executed notebook.test-sample designation`, `Executed notebook.return formula`, `Executed notebook.first and last return dates`, `Executed notebook.counts and exclusions`, `Executed notebook.source and retrieval timestamp`, and `Executed notebook.dependency versions`; fail clearly on invalid input.

## Phase 3: User Story 1 - Describe individual ETFs (Priority: P1)

**Goal**: Describe the price and log-return dynamics, individual distributions, seasonality and stationarity of all five funds in a concise saved notebook.

**Independent Test**: Execute the individual-analysis cells on validated input; verify five funds, price and log-return summaries and plots, monthly counts, ADF results, and saved outputs.

### Tests

- [X] T004 [P] [US1] Create `tests/test_eda_individual.py` to check known log returns, first-session exclusion, invalid input rejection, summary statistics, monthly counts and ADF unavailable behavior with deterministic fixtures.

### Implementation

- [X] T005 [US1] Implement individual statistics, monthly summaries and log-return ADF diagnostics in `src/etf_prices/eda_individual.py`, applying [data-model.md](data-model.md) `Statistics and diagnostics.per-symbol statistics`, `Statistics and diagnostics.monthly seasonality`, `Statistics and diagnostics.ADF records`, and `Executed notebook.ADF settings`.
- [X] T006 [US1] Add concise price and log-return dynamics, individual distributions, descriptive monthly seasonality, ADF tables and interpretations to `notebooks/etf_eda.ipynb`, using the settings in `specs/002-etf-exploratory-analysis/research.md` and explicitly distinguishing unit-root evidence from proof of full stationarity.

**Checkpoint**: Individual analysis can be run and checked independently; it does not yet satisfy the requested joint analysis.

## Phase 4: User Story 2 - Describe joint behavior (Priority: P1)

**Goal**: Show and interpret joint distributions, correlations and covariances for both prices and log returns.

**Independent Test**: Compare both representations' aligned 5-by-5 matrices against independent calculations and inspect the saved pairwise visualizations and units.

### Tests

- [X] T007 [P] [US2] Create `tests/test_eda_joint.py` with deterministic fixtures verifying aligned price and log-return Pearson correlations, sample covariances and labeled matrix shapes.

### Implementation

- [X] T008 [P] [US2] Implement aligned joint statistics for both representations in `src/etf_prices/eda_joint.py`, applying [data-model.md](data-model.md) `Statistics and diagnostics.Pearson correlation`, `Statistics and diagnostics.sample covariance`, and `Daily log return.date` alignment.
- [X] T009 [US2] Add joint distribution plots, price and log-return correlation and covariance tables and concise interpretation to `notebooks/etf_eda.ipynb`; distinguish currency-squared price covariance from squared log-return covariance and caution against interpreting price-level correlations as return dependence.

**Checkpoint**: Both requested user stories are integrated into the notebook.

## Phase 5: Polish & Cross-Cutting Concerns

- [X] T010 Add a notebook execution and saved-output regression check in `tests/test_eda_notebook.py` covering clean-kernel execution, embedded plots and tables, provenance, both representations and failure on incomplete input.
- [X] T011 Add usage, separate-environment setup, saved-notebook execution, source limitations and the held-out-sample warning to `README.md`, consistent with `specs/002-etf-exploratory-analysis/quickstart.md`.
- [X] T012 Execute `notebooks/etf_eda.ipynb` from a clean kernel into a separate file and replace the saved notebook only on success; verify saved outputs, actual five-fund findings, 1,258 aligned log-return rows per ETF for the existing dataset, and correct data-dependent narrative.
- [X] T013 Run the targeted and existing pytest suite and the notebook execution workflow in `specs/002-etf-exploratory-analysis/quickstart.md`; record actual verification results and any limitations in `specs/002-etf-exploratory-analysis/quickstart.md`.

## Dependencies & Execution Order

- Setup T001 precedes foundational T002–T003. T003 uses the validated data and transform from T002.
- US1: T004 can be written after the foundation; T005 provides calculations used by T006.
- US2: T007 and T008 can begin after T002, independently of US1 calculations; T009 uses T008 and must wait for US1's T006 because both modify the same notebook.
- In the original split-notebook implementation, T010–T013 followed the notebook work; T012 ran after T006 and T009, with edits to the then-existing EDA notebook serialized to avoid conflicts.

## Parallel Example: User Story 1

After the foundation, prepare `tests/test_eda_individual.py` while separately implementing `src/etf_prices/eda_individual.py`; integrate and edit the notebook after the helper is ready.

## Parallel Example: User Story 2

After T002, prepare `tests/test_eda_joint.py` and implement `src/etf_prices/eda_joint.py` independently of the US1 helper. Wait for US1 notebook editing to finish before adding US2 cells.

## Implementation Strategy

Complete setup and validated transformations, then deliver US1 as an independently inspectable first increment. Add US2 before treating the user's full request as complete. Finish with a fresh-kernel execution that saves the notebook outputs and with deterministic checks. Keep the 2018–2022 test-sample warning visible; choosing future model inputs requires separate training data.
