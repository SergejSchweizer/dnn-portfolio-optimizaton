"""Final pre-test fit and in-sample predictions for each ETF."""
import numpy as np
import pandas as pd

from .config import MLPConfig, TEST_START
from .dataset import LAG_COLUMNS
from .model import fit_model


def train_final_model(development, selected_lags, config=None, fit_fn=fit_model):
    config = config or MLPConfig()
    train = development.loc[(development["split"] == "development") & (pd.to_datetime(development["target_date"]) < pd.Timestamp(TEST_START))].copy()
    if train.empty:
        raise ValueError("No pre-2018 training observations")
    lag_columns = [f"lag_{lag}" for lag in selected_lags]
    model, warnings_seen = fit_fn(train[lag_columns], train["target"].to_numpy(dtype=float), config)
    predictions = model.predict(train[lag_columns])
    result = train[["symbol", "split", "origin_date", "target_date", "target"]].copy()
    result["actual_target"] = result.pop("target")
    result["split"] = "train"
    result["predicted_target"] = predictions
    return model, result, warnings_seen, {"training_observations": len(train), "origin_start": pd.to_datetime(train.origin_date).min().date().isoformat(),
                                         "origin_end": pd.to_datetime(train.origin_date).max().date().isoformat(),
                                         "target_end": pd.to_datetime(train.target_date).max().date().isoformat(),
                                         "selected_lags": selected_lags, "configuration": config.as_dict()}
