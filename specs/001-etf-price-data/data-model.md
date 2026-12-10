# Data Model: ETF Test Sample

## ETF

A fixed mapping: SPY → equity; TLT → long-term Treasury bonds; SHY → short-term Treasury bonds/cash-like; GLD → gold; DBO → crude oil. Symbol is unique.

## Price observation

Fields: `run_id`, `date` (ISO date), `symbol`, `adjusted_close` (finite positive number, or empty when missing). The pair `(date, symbol)` is unique per run. Dates must be within 2018-01-01 through 2022-12-30 inclusive. Each XNYS session and ETF has a row; missing values stay empty. Duplicate, nonnumeric, nonfinite, nonpositive, unexpected-session, or out-of-range source observations are reported as issues and do not become silently accepted data. Unexpected and out-of-range observations are excluded from CSV and recorded in the report.

## Collection report

Fields: run identifier, sample role (`test`), source (`Yahoo Finance via yfinance`), UTC retrieval timestamp, requested inclusive dates, exclusive source end, symbol-to-asset mapping, adjusted-close convention and explicit download settings, Python and dependency versions, calendar identifier, overall status (`complete` or `incomplete`), per-symbol observation counts and issues, and output path. Issues include symbol, date when applicable, category, and explanation. Source failure or empty series has a symbol-specific issue even without a date.

A run is complete only if every expected symbol/session has one valid price and no source, duplicate, invalid, unexpected-session, or out-of-range issues were detected. Calendar results provide a validation baseline, not proof of source truth. The report and CSV share a run identifier; consumers must check the report status before analysis.
