# Data Model: ETF Exploratory Analysis

## Validated price sample

The collection report must have `status=complete`, matching run IDs and exactly one finite positive adjusted close for each ETF and expected XNYS session. The source run ID, source, requested interval and retrieval timestamp are inherited from the collection report. Do not mutate input files. Prices remain in the source currency with that currency and adjusted-close convention stated.

## Daily log return

For each ETF and session after the first, `log_return = ln(adjusted_close / previous_session_adjusted_close)`; the prior price must be the immediately preceding expected session. Each `(date, symbol)` pair is unique; all five symbols share the same ordered set of dates. The first price date is omitted from returns. No filling or gap-bridging is permitted. Values are dimensionless daily log returns.

## Statistics and diagnostics

For both price and log return, per-symbol statistics include count, mean, median, sample standard deviation (`ddof=1`), min, 5th percentile, 95th percentile and max. Pairwise Pearson correlation and sample covariance (`ddof=1`) are 5-by-5 matrices computed from aligned rows within each representation; price and log-return samples differ by the first session. Clearly distinguish currency-squared price covariance from dimensionless squared-log-return covariance. Monthly seasonality is the mean daily log return grouped by calendar month and symbol, with observation counts.

ADF records: symbol, test statistic, p-value, used lag, effective observations, critical values, regression mode, autolag setting, 0.05 threshold and outcome (`reject_unit_root`, `do_not_reject`, or `unavailable`), plus an explanatory error for unavailable tests. Outcomes do not assert full stationarity.

## Executed notebook

Save narrative, figures, tables and provenance in the notebook: input run ID, input interval, analysis UTC timestamp, test-sample designation, return formula, first and last return dates, counts and exclusions, source and retrieval timestamp, dependency versions and ADF settings. Failed validation must not be represented as a successful analysis.
