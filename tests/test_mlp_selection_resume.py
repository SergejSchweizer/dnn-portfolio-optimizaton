import numpy as np
import pandas as pd
import pytest

from etf_prices.mlp.selection import select_features


class ZeroModel:
    def predict(self, frame):
        return np.zeros(len(frame))


def folds():
    result = []
    for _ in range(2):
        train = pd.DataFrame({"a": [1., 2.], "b": [3., 4.], "target": [0., 0.]})
        valid = pd.DataFrame({"a": [1.], "b": [2.], "target": [0.]})
        result.append({"train": train, "validation": valid})
    return result


def test_generic_selection_resumes_checkpoint_without_refitting():
    checkpoint = []
    first = select_features(folds(), ["b", "a"], fit_fn=lambda *args: (ZeroModel(), []),
                            parallel_workers=1, checkpoint=lambda items: checkpoint.__setitem__(slice(None), list(items)))
    calls = []
    resumed = select_features(folds(), ["a", "b"], fit_fn=lambda *args: calls.append(args) or (ZeroModel(), []),
                              parallel_workers=1, cached_evaluations=checkpoint)
    assert calls == []
    assert resumed["evaluations"] == first["evaluations"]
    assert resumed["selected_features"] == first["selected_features"]
    assert resumed["steps"] == first["steps"]


def test_generic_selection_rejects_checkpoint_with_wrong_fold_count():
    cached = [{"features": ["a"], "fold_mse": [0.2], "pooled_mse": 0.2}]
    with pytest.raises(ValueError, match="candidate or fold metrics"):
        select_features(folds(), ["a"], cached_evaluations=cached)
