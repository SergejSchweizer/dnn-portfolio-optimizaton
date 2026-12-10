import numpy as np
import pandas as pd
import pytest

from etf_prices.config import FUNDS
from etf_prices.eda_data import calculate_log_returns
from etf_prices.eda_joint import joint_statistics


def test_joint_price_and_return_matrices_match_independent_calculation():
    values = np.array([
        [10., 20., 30., 40., 50.],
        [11., 19., 32., 42., 49.],
        [12., 18., 31., 45., 48.],
        [13., 17., 35., 43., 52.],
    ])
    frame = pd.DataFrame(values, index=pd.date_range("2020-01-01", periods=4), columns=list(FUNDS))
    for aligned in (frame, calculate_log_returns(frame)):
        actual = joint_statistics(aligned)
        assert actual["correlation"].shape == (5, 5)
        assert actual["spearman_correlation"].shape == (5, 5)
        assert actual["covariance"].shape == (5, 5)
        assert list(actual["correlation"].index) == list(FUNDS)
        assert np.allclose(actual["correlation"], aligned.corr(method="pearson"))
        assert np.allclose(actual["spearman_correlation"], aligned.corr(method="spearman"))
        assert np.allclose(actual["covariance"], aligned.cov(ddof=1))
        assert actual["observation_count"] == len(aligned)


def test_joint_statistics_reject_unaligned_or_empty_values():
    with pytest.raises(ValueError, match="aligned"):
        joint_statistics(pd.DataFrame({"SPY": [1., np.nan], "TLT": [2., 3.]}))
