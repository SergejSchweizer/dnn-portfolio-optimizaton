import numpy as np
import pandas as pd
import pytest

from etf_prices.mlp.config import MLPConfig
from etf_prices.mlp.selection import select_features


class ConstantModel:
    def __init__(self, value):
        self.value = value

    def predict(self, frame):
        return np.full(len(frame), self.value)


def folds():
    out = []
    for _ in range(3):
        train = pd.DataFrame({"a": [1., 2.], "b": [3., 4.], "c": [5., 6.], "target": [0., 0.]})
        validation = pd.DataFrame({"a": [1.], "b": [2.], "c": [3.], "target": [0.]})
        out.append({"train": train, "validation": validation})
    return out


def fit_for(score):
    def fit(features, target, config):
        ids = tuple(sorted(features.columns))
        return ConstantModel(np.sqrt(score(ids))), []
    return fit


def test_generic_sffs_selects_best_multi_feature_subset_and_finishes_full_path():
    score = lambda ids: {("a",): 1., ("b",): 1., ("c",): 2.,
                         ("a", "b"): 0., ("a", "c"): 3., ("b", "c"): 3.,
                         ("a", "b", "c"): 4.}[ids]
    result = select_features(folds(), ["a", "b", "c"],
                             config=MLPConfig(), fit_fn=fit_for(score), parallel_workers=1)
    assert result["selected_features"] == ["a", "b"]
    assert result["selected_set_size"] == 2
    assert result["final_candidate_features"] == [["a"], ["a", "b"], ["a", "b", "c"]]
    assert result["steps"][-1]["forward_selected_features"] == ["a", "b", "c"]
    assert result["set_count"] >= 3 * 4 // 2
    assert result["fit_count"] == result["set_count"] * 3


def test_generic_sffs_resolves_equal_scores_by_lexicographic_feature_id():
    renamed = [{"train": frame["train"].rename(columns={"a": "x_a", "b": "x_b", "c": "x_c"}),
                "validation": frame["validation"].rename(columns={"a": "x_a", "b": "x_b", "c": "x_c"})}
               for frame in folds()]
    result = select_features(renamed, {"z": "x_b", "a": "x_a"},
                             fit_fn=lambda *args: (ConstantModel(1.), []), parallel_workers=1)
    assert result["selected_features"] == ["a"]
    assert result["steps"][0]["forward_candidates"] == [["a"], ["z"]]


def test_generic_sffs_uses_lexical_ids_for_mixed_lag_and_non_lag_ties():
    result = select_features(
        folds(), {"lag_2": "a", "lag_10": "b", "alpha": "c"},
        fit_fn=lambda *args: (ConstantModel(1.), []), parallel_workers=1)
    assert result["steps"][0]["forward_candidates"] == [["alpha"], ["lag_10"], ["lag_2"]]
    assert result["selected_features"] == ["alpha"]


def test_generic_sffs_rejects_duplicate_ids_and_duplicate_columns():
    with pytest.raises(ValueError, match="IDs must be unique"):
        select_features(folds(), ["a", "a"])
    with pytest.raises(ValueError, match="columns must be unique"):
        select_features(folds(), {"a": "a", "b": "a"})


def test_generic_sffs_rejects_checkpoint_with_unknown_feature_id():
    cached = [{"features": ["missing"], "fold_mse": [0.1] * 3, "pooled_mse": 0.1}]
    with pytest.raises(ValueError, match="candidate or fold metrics"):
        select_features(folds(), ["a"], cached_evaluations=cached)
