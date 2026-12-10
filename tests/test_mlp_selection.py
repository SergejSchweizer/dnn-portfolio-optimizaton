import numpy as np
import pandas as pd
import pytest

from etf_prices.mlp.config import MLPConfig
from etf_prices.mlp.dataset import LAG_COLUMNS
from etf_prices.mlp.model import fit_model
from etf_prices.mlp.selection import select_lags
import etf_prices.mlp.selection as selection_module


class ZeroModel:
    def predict(self, frame):
        return np.zeros(len(frame))


def fake_folds():
    rng = np.random.default_rng(42)
    folds = []
    for year in (2015, 2016, 2017):
        train = pd.DataFrame(rng.normal(size=(8, 25)), columns=LAG_COLUMNS)
        train["target"] = rng.normal(size=8)
        validation = pd.DataFrame(rng.normal(size=(4, 25)), columns=LAG_COLUMNS)
        validation["target"] = rng.normal(size=4)
        folds.append({"year": year, "train": train, "validation": validation})
    return folds


def test_full_backward_selection_counts_sets_fits_and_resolves_ties():
    calls = []
    def fit_fn(features, target, config):
        calls.append(tuple(features.columns))
        return ZeroModel(), ["ConvergenceWarning: synthetic visible warning"]
    result = select_lags(fake_folds(), MLPConfig(), fit_fn=fit_fn)
    assert result["set_count"] == 325
    assert result["fit_count"] == 975
    assert len(calls) == 975
    assert result["selected_lags"] == [25]
    assert result["tie_tolerance"] == 1e-12
    assert result["convergence_warning_fit_count"] == 975
    assert result["convergence_warnings"] == ["ConvergenceWarning: synthetic visible warning"]
    assert len(result["evaluations"]) == len({tuple(item["lags"]) for item in result["evaluations"]})
    assert result["elimination"][0]["selected_removed_lag"] == 1
    assert result["elimination"][-1]["selected_lags"] == [25]


def test_failed_candidate_fit_propagates_as_incomplete_work():
    def fail(*args):
        raise RuntimeError("fit failed")
    with pytest.raises(RuntimeError, match="fit failed"):
        select_lags(fake_folds(), fit_fn=fail)


def test_final_choice_is_limited_to_full_set_and_selected_elimination_path(monkeypatch):
    original = selection_module._evaluate_set

    def score_set(folds, feature_names, config, fit_fn):
        result = original(folds, feature_names, config, fit_fn)
        lags = tuple(int(name.removeprefix("lag_")) for name in feature_names)
        # This globally best singleton is evaluated as a branch candidate but
        # is never on the selected path, which repeatedly removes lag 1.
        result["pooled_mse"] = 0.0 if lags == (1,) else 1.0
        result["fold_mse"] = [result["pooled_mse"]] * len(folds)
        return result

    monkeypatch.setattr(selection_module, "_evaluate_set", score_set)
    result = select_lags(fake_folds(), fit_fn=lambda *args: (ZeroModel(), []))
    assert result["selected_lags"] == [25]
    assert len(result["final_candidate_lags"]) == 25
    assert result["final_candidate_lags"][0] == list(range(1, 26))
    assert result["final_candidate_lags"][-1] == [25]
    assert [1] not in result["final_candidate_lags"]


def test_scaler_is_inside_pipeline_and_fit_to_training_rows_only():
    x = pd.DataFrame({"a": [1., 2., 3.], "b": [3., 5., 7.]})
    model, _ = fit_model(x, np.array([0.1, 0.2, 0.3]), MLPConfig(hidden_layer_sizes=(3,), max_iter=5))
    assert list(model.named_steps) == ["scaler", "mlp"]
    assert np.allclose(model.named_steps["scaler"].mean_, x.mean().to_numpy())
