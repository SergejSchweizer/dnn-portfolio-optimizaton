"""Test-only prediction and metrics; no fitting or selection occurs here."""
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from .dataset import LAG_COLUMNS


def calculate_metrics(actual, predicted):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    if len(actual) != len(predicted) or len(actual) == 0:
        raise ValueError("Metric inputs must have equal, nonzero lengths")
    r2 = None
    r2_reason = None
    if len(actual) < 2:
        r2_reason = "R² requires at least two observations"
    elif np.all(actual == actual[0]):
        r2_reason = "R² is undefined for a constant actual target"
    else:
        r2 = float(r2_score(actual, predicted))
    return {"mae": float(mean_absolute_error(actual, predicted)),
            "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
            "r2": r2, "r2_unavailable_reason": r2_reason, "count": int(len(actual))}


def evaluate_test_model(test_rows, model, selected_lags):
    test = test_rows.loc[test_rows["split"] == "test"].copy()
    if test.empty:
        raise ValueError("No in-period test forecast rows")
    origins = pd.to_datetime(test["origin_date"])
    targets = pd.to_datetime(test["target_date"])
    if (origins < pd.Timestamp("2018-01-01")).any() or (targets > pd.Timestamp("2022-12-30")).any():
        raise ValueError("Test forecast origin and target must remain in 2018–2022")
    lag_columns = [f"lag_{lag}" for lag in selected_lags]
    result = test[["symbol", "split", "origin_date", "target_date", "target"]].copy()
    actual = test["target"].to_numpy(dtype=float)
    result["actual_target"] = actual
    result["predicted_target"] = model.predict(test[lag_columns])
    result["baseline_prediction"] = 0.0
    return result, calculate_metrics(actual, result["predicted_target"]), calculate_metrics(actual, result["baseline_prediction"])
