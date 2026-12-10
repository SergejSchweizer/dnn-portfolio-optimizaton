# Research: ETF Test-Sample Price Data

## Adjusted prices and date boundaries

**Decision**: For each symbol request `start=2018-01-01`, `end=2022-12-31`, `interval=1d`, `auto_adjust=True`, and `keepna=True`; use the resulting adjusted `Close` field. Set options explicitly and normalize the returned columns by name, including multi-index output.

**Rationale**: The [yfinance download reference](https://ranaroussi.github.io/yfinance/reference/api/yfinance.download.html) defines an inclusive start and exclusive end, and describes adjustment and missing-row handling. An exclusive December 31 bound includes December 30 when available.

**Alternatives considered**: Unadjusted closes do not meet the clarified requirement. Relying on defaults risks changes in behavior across library versions.

## Completeness and failures

**Decision**: Retrieve symbols independently, validate each result against XNYS sessions during the interval, report gaps and unexpected observations, and classify the overall result incomplete if any issue occurs. Failures and partial results must produce diagnostics and a nonzero exit; do not silently reuse prior output. Keep missing values blank and do not invent prices.

**Rationale**: Comparing only the returned symbols' dates cannot detect a session missing from every series. The [exchange_calendars project](https://github.com/gerrymanoim/exchange_calendars) provides an XNYS session calendar. It is an expected-session proxy for these US-listed ETFs; fund-specific suspensions and source errors remain visible, not automatically explained. yfinance can return empty or partial data without raising a useful exception.

**Alternatives considered**: Weekday checks misclassify holidays. A union of observed dates misses common gaps. A static hand-written calendar is harder to maintain and verify.

## Local format and reproducibility

**Decision**: Write long-form CSV and companion JSON report with a common run identifier, retrieval timestamp, configuration, source/library versions, completeness, and issue details. Use a staged write and require matching run identifiers so failed reruns cannot masquerade as an earlier success.

**Rationale**: CSV is easy to inspect and consume in later analysis, and JSON supports structured per-symbol quality information. Data source revisions mean a later fetch may differ even with the same configuration.

**Alternatives considered**: A database is unnecessary for this small local sample; CSV alone cannot reliably represent provenance and diagnostics.

## Runtime and dependency management

**Decision**: Use the locally available stable Python 3.14 explicitly with uv and lock resolved package versions. Preserve the existing `.python-version` and `.venv`; verify dependency installation and tests on the chosen interpreter during implementation.

**Rationale**: The current project selection is a Python 3.15 release candidate, while 3.14 is already installed. An explicit runtime avoids changing user configuration and reduces prerelease compatibility risk.

**Alternatives considered**: Using the existing prerelease without verifying dependency compatibility risks installation failures; modifying the version file would change user configuration.

## Source limitations

**Decision**: Record that data comes from Yahoo Finance through yfinance, may be revised, and is subject to the source's terms. Document intended personal use stated by the [yfinance project](https://github.com/ranaroussi/yfinance).

**Alternatives considered**: Treating the feed as an authoritative immutable market record would overstate what can be verified.
