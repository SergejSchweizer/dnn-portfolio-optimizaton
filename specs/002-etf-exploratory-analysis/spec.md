# Feature Specification: ETF Exploratory Data Analysis

**Feature Branch**: Not created  
**Created**: 2026-12-10  
**Status**: Draft

**Input**: Create a saved notebook briefly analyzing adjusted prices and daily log returns for all five ETFs, including individual and joint distributions, correlations/covariances, seasonality, stationarity and ADF tests.

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Describe individual ETFs (Priority: P1)

As a researcher, I want concise statistics and visualizations of each ETF's price and return behavior so I can identify the main characteristics of the test sample.

**Independent Test**: Run the analysis on the complete validated dataset and inspect the five-series price, return, distribution, seasonality and stationarity outputs.

1. **Given** a valid collection, **When** analysis runs, **Then** it shows all five ETF series, individual price and daily log-return summary statistics, distributions and time evolution in a saved notebook.
2. **Given** the return series, **When** analysis runs, **Then** it reports the ADF test and describes seasonal patterns as exploratory rather than established effects.

### User Story 2 - Describe joint behavior (Priority: P1)

As a researcher, I want joint distribution visualizations, correlations and covariances so I can see how the ETFs move together.

**Independent Test**: Compare the return correlation and covariance tables and at least one pairwise visualization against independently calculated aligned returns.

1. **Given** synchronized returns for five ETFs, **When** analysis runs, **Then** it provides labeled 5-by-5 correlation and covariance matrices and a visualization of pairwise behavior.

### Edge Cases

- An incomplete or mismatched input dataset must be rejected rather than silently analyzed.
- Missing, invalid, duplicate, or nonpositive prices must not be forward-filled or used to calculate returns.
- An ADF test that cannot run or produces an inconclusive result must be reported without claiming stationarity.
- Calendar grouping must not create fabricated observations on non-trading days.

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001**: Analyze the existing complete adjusted daily closing prices for SPY, TLT, SHY, GLD and DBO from 2018-01-01 through 2022-12-30 inclusive.
- **FR-002**: Produce a brief, reproducible executed notebook that saves its narrative, tables and labeled plots, including individual and joint distributions and dynamics for both adjusted prices and daily log returns.
- **FR-003**: Calculate per-ETF adjusted-price and log-return summary statistics and show aligned correlations and covariances for both representations with units and sample definitions.
- **FR-004**: Explore calendar seasonality and clearly identify the sample size and descriptive limits of the results.
- **FR-005**: Calculate and report an ADF test for each log-return series, including statistic, p-value, settings, observation count, significance threshold and interpretation; do not present rejection as proof of all forms of stationarity.
- **FR-006**: Explain the chosen daily-return transformation, its suitability and limitations; do not claim a model has been fitted or evaluated.
- **FR-007**: Preserve the test-sample designation; any later model or transformation selection must be performed using separate training data, not tuned using these test-period results.
- **FR-008**: Verify input completeness and provenance before analysis and record source run identifier, interval, analysis settings and exclusions in the outputs.

### Key Entities

- **Price sample**: Validated adjusted closes and provenance for five ETFs.
- **Daily log-return observation**: The natural logarithm of the ratio of consecutive valid trading-session adjusted closes.
- **Analysis notebook**: An executed notebook containing saved brief narrative, statistics, visualizations, stationarity diagnostics and reproducibility details.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: All five ETFs appear in individual price and log-return statistics, dynamics and distributions, and in log-return ADF results.
- **SC-002**: Price and log-return correlation and covariance results each contain 25 labeled values and use aligned observations within their representation.
- **SC-003**: The output contains at least one individual-distribution visualization, one joint-distribution visualization, one dynamics visualization and one descriptive seasonality visualization.
- **SC-004**: Invalid or incomplete input produces an explicit failure rather than a successful report.
- **SC-005**: The executed notebook saves its plots, tables and brief interpretation, records sufficient transformation, test and source details to reproduce findings, and identifies the data as a test sample.

## Assumptions

- The existing validated collection is the input; no new download or model fitting is required.
- The 2018–2022 period is a held-out test sample. Test-period exploration is descriptive and cannot be used to select or tune a future model without compromising that holdout.
- Daily log returns are calculated as ln(adjusted close divided by the previous session’s adjusted close); any model-input selection requires a separate training-data decision.
