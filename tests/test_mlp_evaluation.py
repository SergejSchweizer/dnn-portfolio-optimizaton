from datetime import date

import numpy as np
import pandas as pd
import pytest

from etf_prices.mlp.evaluation import calculate_metrics, evaluate_test_model
from etf_prices.mlp.dataset import LAG_COLUMNS


def test_metrics_and_zero_baseline_are_calculated_on_same_test_rows():
    actual = np.array([1., 2., 3.])
    prediction = np.array([1., 2., 2.])
    metrics = calculate_metrics(actual, prediction)
    assert metrics["mae"] == pytest.approx(1/3)
    assert metrics["rmse"] == pytest.approx((1/3)**.5)
    assert metrics["r2"] == pytest.approx(.5)
    rows = pd.DataFrame({"symbol": ["SPY"]*3, "split": ["test"]*3,
                         "origin_date": pd.to_datetime(["2018-01-02", "2018-01-03", "2018-01-04"]),
                         "target_date": pd.to_datetime(["2018-02-06", "2018-02-07", "2018-02-08"]),
                         "target": actual, **{c: [0., 0., 0.] for c in LAG_COLUMNS}})
    class Model:
        def predict(self, features): return prediction
    predictions, model_metrics, baseline_metrics = evaluate_test_model(rows, Model(), [1])
    assert len(predictions) == 3
    assert model_metrics["count"] == baseline_metrics["count"] == 3
    assert np.all(predictions.baseline_prediction == 0)
    assert baseline_metrics["mae"] == pytest.approx(2.)


def test_r2_unavailable_for_constant_or_single_target():
    constant = calculate_metrics([2., 2.], [1., 3.])
    single = calculate_metrics([2.], [1.])
    assert constant["r2"] is None and "constant" in constant["r2_unavailable_reason"]
    assert single["r2"] is None and "two observations" in single["r2_unavailable_reason"]


def test_test_predictions_must_have_origin_and_target_in_test_period():
    rows = pd.DataFrame({"symbol": ["SPY"], "split": ["test"], "origin_date": [pd.Timestamp("2017-12-29")],
                        "target_date": [pd.Timestamp("2018-02-05")], "target": [0.1], **{c: [0.] for c in LAG_COLUMNS}})
    class Model:
        def predict(self, features): return np.zeros(len(features))
    with pytest.raises(ValueError, match="origin and target"):
        evaluate_test_model(rows, Model(), [1])
