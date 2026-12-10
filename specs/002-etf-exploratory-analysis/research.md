# Research: ETF Exploratory Analysis

## Transformation and holdout discipline

**Decision**: Use adjusted prices and daily log returns `ln(P_t / P_(t-1))`, without interpolation or bridging missing sessions. The existing strict reader must confirm complete matching input before transformation. Omit the first price date from returns and align all funds on the same return dates.

**Rationale**: Log returns are additive over time and compare changes across price scales. They are not identical to simple returns and cannot be summed across assets to calculate portfolio returns. The test period is already designated held out: its ADF and charts are descriptive evidence only. Selecting transformation, model, features or hyperparameters from them would leak information; inspection means the period is not blind to the analyst. [Scikit-learn's leakage guidance](https://scikit-learn.org/stable/common_pitfalls.html#data-leakage) explains the training-data separation.

**Alternatives considered**: Simple returns are directly aggregable across assets but the user explicitly requested log returns. Prices are also analyzed but may have unit roots and different scales.

## ADF stationarity diagnostic

**Decision**: Apply `statsmodels.tsa.stattools.adfuller` separately to each full aligned daily log-return series, with `regression='c'`, `autolag='AIC'`, and significance threshold 0.05. Record statistic, p-value, used lag, effective observations, critical values, settings and errors. If p < 0.05, describe evidence against the unit-root null; otherwise report that the null was not rejected. A failure is an unavailable diagnostic, not evidence of stationarity.

**Rationale**: [Statsmodels documentation](https://www.statsmodels.org/stable/generated/statsmodels.tsa.stattools.adfuller.html) describes the unit-root null and settings. Rejecting that null alone does not establish constant variance or full stationarity; heteroskedasticity and dependence can persist. Model-input justification must be repeated on training data when available.

**Alternatives considered**: Declaring stationarity from a p-value is unsound; testing price levels alone does not address the chosen return series.

## Individual, joint and seasonal views

**Decision**: Include normalized price paths and log-return dynamics, individual distributions for both adjusted prices and returns, joint scatter views and labeled Pearson correlation and sample covariance (`ddof=1`) matrices for both representations. Include per-fund count, mean, median, standard deviation, min, max and selected quantiles. Show monthly descriptive summaries with counts. Label prices in source currency and log returns in dimensionless daily units; covariance units are squared units of the corresponding representation. Do not annualize.

**Rationale**: Scatter plots reveal joint behavior that correlation alone misses; price-level relationships can reflect trends and scale, so they must not be interpreted as return dependence. Five years are insufficient to establish reliable seasonal effects; group observed trading dates only.

**Alternatives considered**: Seasonal decomposition on irregular trading-day data implies unsupported periodicity; an interactive dashboard is unnecessary.

## Saved notebook

**Decision**: Use one `.ipynb` notebook with embedded executed outputs, short narrative, tables, plots and provenance. Execute from a fresh kernel in a documented reproducible environment, resolving the input path reliably from repository root or notebook location. Preserve the user's environment and notebook outputs.

**Rationale**: A saved notebook satisfies the requested combined narrative and graphics. [Jupyter documentation](https://nbformat.readthedocs.io/en/latest/format_description.html) specifies stored code-cell outputs; headless execution verifies that saved results reproduce.

**Alternatives considered**: A CLI producing separate Markdown and image files does not meet the requested primary notebook deliverable.
