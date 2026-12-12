import numpy as np
import pandas as pd
import pytest
import threading
import time
import warnings

from sklearn.exceptions import ConvergenceWarning

from etf_prices.mlp.config import LAG_COUNT, MLPConfig
from etf_prices.mlp.dataset import LAG_COLUMNS
from etf_prices.mlp.model import fit_model
from etf_prices.mlp.warning_capture import capture_convergence_warnings
from etf_prices.mlp.selection import select_lags
import etf_prices.mlp.selection as selection_module


class ZeroModel:
    def predict(self, frame):
        return np.zeros(len(frame))


class ConstantModel:
    def __init__(self, value):
        self.value = value

    def predict(self, frame):
        return np.full(len(frame), self.value)


def scoring_folds():
    folds = fake_folds()
    for fold in folds:
        fold["validation"]["target"] = 0.0
    return folds


def scoring_fit(score_fn, seen=None):
    def fit(features, target, config):
        lags = tuple(sorted(int(name.removeprefix("lag_")) for name in features.columns))
        if seen is not None:
            seen.append(tuple(features.columns))
        return ConstantModel(np.sqrt(score_fn(lags))), []
    return fit


def fake_folds():
    rng = np.random.default_rng(42)
    folds = []
    for year in (2015, 2016, 2017):
        train = pd.DataFrame(rng.normal(size=(8, LAG_COUNT)), columns=LAG_COLUMNS)
        train["target"] = rng.normal(size=8)
        validation = pd.DataFrame(rng.normal(size=(4, LAG_COUNT)), columns=LAG_COLUMNS)
        validation["target"] = rng.normal(size=4)
        folds.append({"year": year, "train": train, "validation": validation})
    return folds


def test_sffs_uses_all_30_features_has_finite_stages_and_resolves_ties():
    calls = []
    def fit_fn(features, target, config):
        calls.append(tuple(features.columns))
        return ZeroModel(), ["ConvergenceWarning: synthetic visible warning"]
    result = select_lags(fake_folds(), MLPConfig(), fit_fn=fit_fn)
    assert LAG_COUNT == len(LAG_COLUMNS) == 30
    assert result["feature_count"] == 30
    assert len(result["steps"]) == 30
    assert result["set_count"] == len({tuple(item["lags"]) for item in result["evaluations"]})
    assert result["fit_count"] == result["set_count"] * 3 == len(calls)
    assert result["set_count"] >= 30 * 31 // 2
    assert result["set_count"] <= result["evaluated_subset_count_upper_bound"]
    assert result["selected_lags"] == [1]
    assert result["tie_tolerance"] == 1e-12
    assert result["convergence_warning_fit_count"] == result["fit_count"]
    assert result["convergence_warnings"] == ["ConvergenceWarning: synthetic visible warning"]
    assert result["steps"][0]["forward_selected_added_lag"] == 1
    assert result["steps"][-1]["forward_selected_lags"] == list(range(1, 31))
    assert all(step["stage"] == i for i, step in enumerate(result["steps"], start=1))


def test_sffs_performs_conditional_exclusion_only_when_prior_best_improves():
    def score(lags):
        if lags == (1,):
            mse = 0.0
        elif lags in {(2,), (3,)}:
            mse = 1.0
        elif lags == (1, 2):
            mse = 0.5
        elif lags == (2, 3):
            mse = 0.1
        else:
            mse = 10.0 + len(lags)
        return mse
    result = select_lags(scoring_folds(), config=MLPConfig(), fit_fn=scoring_fit(score),
                         feature_names=["lag_1", "lag_2", "lag_3"])
    stage2 = result["steps"][1]
    assert stage2["forward_selected_lags"] == [1, 2]
    stage3 = result["steps"][2]
    assert stage3["conditional_exclusions"][0]["accepted"] is True
    assert stage3["conditional_exclusions"][0]["selected_removed_lags"] == [1]
    assert stage3["current_lags_after_floating"] == [2, 3]
    assert result["selected_lags"] == [1]
    assert len(result["steps"]) == 4
    assert result["steps"][3]["base_lags"] == [2, 3]
    assert result["steps"][3]["forward_selected_lags"] == [1, 2, 3]


def test_sffs_final_choice_uses_best_subset_of_each_size_with_tie_rule():
    def score(lags):
        # [3] is a branch subset discovered by conditional exclusion; its score
        # should be eligible in the final best-by-cardinality comparison.
        return { (1,): 1.0, (2,): 0.5, (3,): 0.1, (1, 2): 0.2 }.get(lags, 2.0)
    result = select_lags(scoring_folds(), config=MLPConfig(), fit_fn=scoring_fit(score),
                         feature_names=["lag_1", "lag_2", "lag_3"])
    assert result["selected_lags"] == [3]
    assert result["final_candidate_lags"][0] == [3]


def test_failed_candidate_fit_propagates_as_incomplete_work():
    def fail(*args):
        raise RuntimeError("fit failed")
    with pytest.raises(RuntimeError, match="fit failed"):
        select_lags(fake_folds(), fit_fn=fail)


def test_invalid_feature_list_rejected():
    with pytest.raises(ValueError, match="unique positive lag"):
        select_lags(fake_folds(), feature_names=["lag_1", "lag_1"])


def test_scaler_is_inside_pipeline_and_fit_to_training_rows_only():
    x = pd.DataFrame({"a": [1., 2., 3.], "b": [3., 5., 7.]})
    model, _ = fit_model(x, np.array([0.1, 0.2, 0.3]), MLPConfig(hidden_layer_sizes=(3,), max_iter=5))
    assert list(model.named_steps) == ["scaler", "mlp"]
    assert np.allclose(model.named_steps["scaler"].mean_, x.mean().to_numpy())


def test_unsorted_feature_names_keep_lag_number_mapping():
    seen = []
    result = select_lags(scoring_folds(), config=MLPConfig(), fit_fn=scoring_fit(lambda lags: sum(lags), seen),
                         feature_names=["lag_3", "lag_1", "lag_2"])
    assert ("lag_1",) in seen
    assert ("lag_2",) in seen
    assert ("lag_3",) in seen
    assert result["feature_count"] == 3


def test_parallel_candidate_fold_fits_are_concurrent_and_match_serial_results():
    lock = threading.Lock()
    active = 0
    max_active = 0

    def slow_fit(features, target, config):
        nonlocal active, max_active
        with lock:
            active += 1
            max_active = max(max_active, active)
        time.sleep(0.02)
        with lock:
            active -= 1
        return ZeroModel(), []

    folds = fake_folds()
    parallel = select_lags(folds, MLPConfig(), fit_fn=slow_fit,
                           feature_names=["lag_1", "lag_2", "lag_3"], parallel_workers=6)
    serial = select_lags(folds, MLPConfig(), fit_fn=lambda *args: (ZeroModel(), []),
                         feature_names=["lag_1", "lag_2", "lag_3"], parallel_workers=1)
    assert parallel["parallel_workers"] == 6
    assert max_active > 1
    assert parallel["steps"] == serial["steps"]
    assert parallel["evaluations"] == serial["evaluations"]


def test_parallel_convergence_warnings_are_attributed_to_the_emitting_fit():
    original_showwarning = warnings.showwarning
    original_filters = list(warnings.filters)

    def warning_fit(features, target, config):
        label = ",".join(features.columns)
        with capture_convergence_warnings() as captured:
            time.sleep(0.01)
            warnings.warn(f"warning from {label}", ConvergenceWarning)
        return ZeroModel(), captured

    result = select_lags(fake_folds(), MLPConfig(), fit_fn=warning_fit,
                         feature_names=["lag_1", "lag_2", "lag_3"], parallel_workers=9)
    for evaluation in result["evaluations"]:
        label = ",".join(f"lag_{lag}" for lag in evaluation["lags"])
        assert evaluation["warnings"] == [f"ConvergenceWarning: warning from {label}"]
        assert evaluation["warning_fit_count"] == 3
    assert result["convergence_warning_fit_count"] == result["fit_count"]
    assert warnings.showwarning is original_showwarning
    assert warnings.filters == original_filters


def test_picklable_fits_use_isolated_process_workers():
    config = MLPConfig(hidden_layer_sizes=(3,), max_iter=5)
    result = select_lags(fake_folds(), config, fit_fn=fit_model,
                         feature_names=["lag_1", "lag_2"], parallel_workers=3)
    assert result["parallel_backend"] == "process"
    assert result["parallel_workers"] == 3
    assert all(np.isfinite(item["pooled_mse"]) for item in result["evaluations"])


def test_sffs_resumes_from_evaluation_checkpoint_without_refitting():
    cached = []
    first_calls = []
    def fit_fn(features, target, config):
        first_calls.append(tuple(features.columns))
        return ZeroModel(), []
    result = select_lags(fake_folds(), MLPConfig(), fit_fn=fit_fn,
                         feature_names=["lag_1", "lag_2", "lag_3"],
                         checkpoint=lambda evaluations: cached.__setitem__(slice(None), list(evaluations)))
    resumed_calls = []
    resumed = select_lags(fake_folds(), MLPConfig(),
                          fit_fn=lambda *args: resumed_calls.append(args) or (ZeroModel(), []),
                          feature_names=["lag_1", "lag_2", "lag_3"], cached_evaluations=cached)
    assert len(first_calls) == result["fit_count"]
    assert not resumed_calls
    assert resumed["fit_count"] == result["fit_count"]
    assert resumed["selected_lags"] == result["selected_lags"]
    assert resumed["steps"] == result["steps"]


def test_resume_checkpoint_rejects_wrong_number_of_fold_metrics():
    cached = [{"lags": [1], "fold_mse": [0.2], "pooled_mse": 0.2,
               "fold_validation_counts": [4], "warnings": [], "warning_fit_count": 0}]
    with pytest.raises(ValueError, match="candidate or fold metrics"):
        select_lags(fake_folds(), feature_names=["lag_1"], cached_evaluations=cached)
