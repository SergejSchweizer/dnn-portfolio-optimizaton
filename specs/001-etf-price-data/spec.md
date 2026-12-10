# Feature Specification: ETF Test-Sample Price Data

**Feature Branch**: Not created

**Created**: 2026-12-10

**Status**: Draft

**Input**: Gather daily prices for five asset-class ETFs for the January 1, 2018 through December 30, 2022 test sample, using yfinance.

## Clarifications

### Session 2026-12-10

- Q: Which closing price should the test sample use? → A: Adjusted closing prices.

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Obtain the test sample (Priority: P1)

As a researcher, I want daily prices for the five representative ETFs so I can use a common test sample in subsequent portfolio analysis.

**Why this priority**: The requested historical dataset is the foundation for subsequent work.

**Independent Test**: Request the default dataset and inspect its symbols, dates, prices, and source metadata.

**Acceptance Scenarios**:

1. **Given** the data source is available, **When** the researcher requests the default sample, **Then** the result identifies SPY, TLT, SHY, GLD, and DBO and contains their available daily prices within the inclusive requested period.
2. **Given** December 30, 2022 is available from the source, **When** the sample is retrieved, **Then** that date is included and no date after it appears.

### User Story 2 - Identify incomplete data (Priority: P2)

As a researcher, I want missing or unavailable observations to be visible so that I do not mistake an incomplete sample for a complete one.

**Why this priority**: Reliable analysis depends on recognizing gaps and download failures.

**Independent Test**: Supply or simulate an empty response and a response with a missing observation and inspect the reported outcome.

**Acceptance Scenarios**:

1. **Given** one ETF cannot be retrieved or returns no observations, **When** the request finishes, **Then** the result identifies the affected symbol and reports that the sample is incomplete.
2. **Given** a date has a price for some requested ETFs but not others, **When** the researcher inspects the data, **Then** the missing observation is identifiable and is not silently replaced with a fabricated price.

### Edge Cases

- January 1, 2018 is a non-trading day; absence of an observation on a non-trading day is not an error.
- Weekends and market holidays do not require price observations.
- A failed or partial source response must not be reported as a complete sample.
- Duplicate dates, invalid prices, or observations outside the requested period must be identified rather than silently accepted.

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001**: The default sample MUST cover these ETFs and asset classes: SPY (equity), TLT (long-term Treasury bonds), SHY (short-term Treasury bonds/cash-like), GLD (gold), and DBO (crude oil).
- **FR-002**: The sample MUST include available daily observations dated from 2018-01-01 through 2022-12-30, inclusive, and exclude observations outside that range.
- **FR-003**: The data MUST be obtained using the yfinance library, as requested.
- **FR-004**: Each observation MUST identify its ETF, trading date, and adjusted closing price; the resulting dataset MUST identify the price field and adjustment convention used.
- **FR-005**: The result MUST identify the source, retrieval date, requested interval, symbols, and any missing, duplicate, or invalid observations detected.
- **FR-006**: Missing prices MUST remain identifiable; the system MUST NOT silently fill or fabricate prices.
- **FR-007**: A source failure, empty response for any requested ETF, or invalid or duplicate observation MUST be reported with the affected symbol and prevent the sample from being represented as complete.
- **FR-008**: The resulting sample MUST be available for subsequent analysis and distinguishable from any training data.

### Key Entities *(include if feature involves data)*

- **ETF**: A named fund identified by its symbol and representative asset class.
- **Daily price observation**: A price associated with an ETF, trading date, and documented price and adjustment convention.
- **Test sample**: The requested set of observations together with its interval, source, retrieval date, and data-quality status.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: A successful default sample identifies all five requested ETFs and contains at least one valid observation for each.
- **SC-002**: 100% of returned observation dates fall within the inclusive requested period, and all source-available daily observations within that period are represented or explicitly reported as missing.
- **SC-003**: Every missing, duplicate, invalid, or unavailable observation identified during validation is visible in the outcome, with no silent price substitution.
- **SC-004**: A researcher can identify the source, retrieval date, price convention, and completeness status from the delivered sample and its accompanying information.

## Assumptions

- All five ETFs are the default scope. The assignment's permission for groups of one or two to use only three is an alternative, not a request to reduce this sample; a configurable subset is outside this feature.
- Adjusted closing prices are used consistently across ETFs. No return calculation or model fitting is included.
- Only dates on which the source reports trading observations are expected; holidays and weekends are not missing observations.
- Retrieval depends on availability of the external source and its historical data; source revisions may change later downloads.
- The 2018–2022 period is designated as the test sample and must not be used for model fitting.
