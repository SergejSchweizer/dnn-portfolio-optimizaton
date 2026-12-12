import json
import uuid

import numpy as np
import pandas as pd
import pytest

import etf_prices.mlp.expanding as expanding
from etf_prices.mlp.config import SYMBOLS
from etf_prices.mlp.snapshot import expected_sessions


def _business_observations(start="2015-01-01", end="2018-05-04"):
    origins = pd.to_datetime(expected_sessions(pd.Timestamp(start).date(), pd.Timestamp(end).date()))
    # Give each origin a 25-business-session label horizon.
    target_dates = [origins[index + 25] if index + 25 < len(origins) else pd.NaT
                    for index in range(len(origins))]
    rows = pd.DataFrame({
        "symbol": "SPY", "origin_date": origins, "target_date": target_dates,
        "target": np.linspace(-0.02, 0.02, len(origins)),
        "split": np.where(origins.year < 2018, "development", "test"),
        "lag_1": np.sin(np.arange(len(origins))),
        "f1": np.cos(np.arange(len(origins))),
    })
    rows = rows.dropna(subset=["target_date"]).copy()
    rows.attrs["feature_ids_by_symbol"] = {"SPY": ("f1",)}
    return rows


def test_inner_folds_are_limited_to_2015_and_purged_at_both_boundaries():
    rows = _business_observations()
    folds = expanding.build_inner_purged_folds(
        rows, "2018-01-01", min_train=10, min_validation=5)
    assert [fold["year"] for fold in folds] == [2015, 2016, 2017]
    for fold in folds:
        train = fold["train"]
        validation = fold["validation"]
        assert pd.to_datetime(train.origin_date).min() >= pd.Timestamp("2015-01-01")
        assert (pd.to_datetime(train.target_date) < pd.to_datetime(validation.origin_date).min()).all()
        assert (pd.to_datetime(validation.target_date) < pd.Timestamp("2018-01-01")).all()
    assert pd.to_datetime(folds[0]["validation"].origin_date).min() >= pd.Timestamp("2015-10-01")


def test_later_refit_keeps_all_history_from_2015_and_pre_boundary_targets():
    rows = _business_observations()
    folds = expanding.build_inner_purged_folds(
        rows, "2018-03-01", min_train=10, min_validation=5)
    assert [fold["year"] for fold in folds] == [2015, 2016, 2017, 2018]
    prior = pd.concat([fold["train"] for fold in folds], ignore_index=True)
    assert (pd.to_datetime(prior.origin_date) >= pd.Timestamp("2015-01-01")).all()
    # 2017 forecasts whose 25-session labels mature in 2018 are eligible for
    # this later refit, even though the legacy train/test splitter drops them.
    assert ((pd.to_datetime(folds[2]["validation"].origin_date).dt.year == 2017) &
            (pd.to_datetime(folds[2]["validation"].target_date).dt.year == 2018)).any()


def test_observation_builder_keeps_2017_origins_whose_targets_mature_in_2018():
    sessions = pd.to_datetime(expected_sessions(pd.Timestamp("2015-01-01").date(),
                                                 pd.Timestamp("2018-03-30").date()))
    rows = []
    for symbol_index, symbol in enumerate(SYMBOLS):
        closes = 100.0 + symbol_index + np.arange(len(sessions)) * 0.02
        for day, close in zip(sessions, closes):
            rows.append({"date": day, "symbol": symbol, "adjusted_close": close,
                         "adjusted_open": close * 0.999,
                         "adjusted_high": close * 1.002,
                         "adjusted_low": close * 0.998})
    observations, _ = expanding._build_expanding_observations(pd.DataFrame(rows))
    crossed = observations.loc[(observations["symbol"] == "SPY") &
                               (pd.to_datetime(observations["origin_date"]).dt.year == 2017) &
                               (pd.to_datetime(observations["target_date"]).dt.year == 2018)]
    assert not crossed.empty
    assert set(observations.attrs["feature_ids_by_symbol"]["SPY"]) >= {
        "high_low_range_1obs", "stoch_k_14", "donchian_breakout_up"}


def test_refit_schedule_has_five_calendar_year_blocks():
    blocks = expanding._annual_refit_blocks("2018-01-01", "2022-12-30")
    assert len(blocks) == 5
    assert [item["refit_date"].strftime("%Y-%m-%d") for item in blocks] == [
        "2018-01-01", "2019-01-01", "2020-01-01", "2021-01-01", "2022-01-01"]
    assert blocks[0]["forecast_start"] == pd.Timestamp("2018-01-01")
    assert blocks[0]["forecast_end"] == pd.Timestamp("2018-12-31")
    assert blocks[1]["forecast_start"] == pd.Timestamp("2019-01-01")
    assert blocks[1]["forecast_end"] == pd.Timestamp("2019-12-31")
    assert blocks[-1]["forecast_start"] == pd.Timestamp("2022-01-01")
    assert blocks[-1]["forecast_end"] == pd.Timestamp("2022-12-30")
    assert len({item["block"] for item in blocks}) == 5
    expected = expected_sessions(pd.Timestamp("2018-01-01").date(),
                                 pd.Timestamp("2022-12-30").date())
    covered = [day for block in blocks for day in expected
               if block["forecast_start"].date() <= day <= block["forecast_end"].date()]
    assert covered == expected


def test_aggregation_uses_two_best_of_five_years_and_frequency_rule():
    blocks = [
        {"block": "2018-01-01_to_2018-12-31", "oos_mse": 0.10, "selected_features": ["b"]},
        {"block": "2019-01-01_to_2019-12-31", "oos_mse": 0.20, "selected_features": ["b"]},
        {"block": "2020-01-01_to_2020-12-31", "oos_mse": 0.30, "selected_features": ["a"]},
        {"block": "2021-01-01_to_2021-12-31", "oos_mse": 0.40, "selected_features": ["a"]},
        {"block": "2022-01-01_to_2022-12-31", "oos_mse": 0.50, "selected_features": ["a"]},
    ]
    result = expanding.aggregate_refit_features(blocks, ["a", "b"])
    assert result["top_year_block_count"] == 2
    assert result["top_year_blocks"] == ["2018-01-01_to_2018-12-31", "2019-01-01_to_2019-12-31"]
    assert result["selected_features"] == ["b"]
    assert result["frequency_threshold_count"] == 1
    assert result["fallback_feature"] is None

    sixteen_blocks = []
    for index in range(16):
        feature = "b" if index < 2 else ("a" if index == 2 else f"other_{index}")
        sixteen_blocks.append({
            "block": f"{2018 + index // 3}-{(index % 3) * 4 + 1:02d}-01_to_{2018 + index // 3}-{(index % 3) * 4 + 4:02d}-30",
            "oos_mse": float(index + 1), "selected_features": [feature]})
    frequency = expanding.aggregate_refit_features(
        sixteen_blocks, ["a", "b", *[f"other_{i}" for i in range(16)]])
    assert frequency["top_year_block_count"] == 4
    assert frequency["frequency_by_feature"]["b"] == 2
    assert frequency["selected_features"] == ["b"]


def test_block_aggregation_ties_and_empty_fallback_use_chronology_and_registry_order():
    blocks = [
        {"block": "2019-01-01_to_2019-12-31", "oos_mse": 0.1, "selected_features": ["b"]},
        {"block": "2018-01-01_to_2018-12-31", "oos_mse": 0.1, "selected_features": ["a"]},
    ]
    result = expanding.aggregate_refit_features(blocks, ["a", "b"], top_fraction=0.5)
    assert result["top_year_blocks"] == ["2018-01-01_to_2018-12-31"]
    assert result["selected_features"] == ["a"]

    fallback = expanding.aggregate_refit_features([
        {"block": f"2018-0{i}-01_to_2018-0{i}-30", "oos_mse": float(i), "selected_features": [feature]}
        for i, feature in enumerate(["a", "b", "c", "d"], start=1)],
        ["d", "c", "b", "a"], top_fraction=1.0)
    assert fallback["selected_features"] == ["d"]
    assert fallback["fallback_feature"] == "d"


def test_selection_resume_cache_requires_exact_fold_counts_and_weighted_mse():
    folds = [{"validation": pd.DataFrame({"target": [1, 2]})},
             {"validation": pd.DataFrame({"target": [1]})}]
    valid = [{"features": ["a"], "fold_mse": [1.0, 4.0],
              "fold_validation_counts": [2, 1], "pooled_mse": 2.0}]
    expanding._validate_selection_cache(valid, folds, ["a"])
    for bad in (
            [{**valid[0], "fold_validation_counts": [2, 2]}],
            [{**valid[0], "fold_mse": [float("nan"), 4.0]}],
            [{**valid[0], "fold_mse": [-1.0, 4.0]}],
            [{**valid[0], "pooled_mse": 1.0}],
    ):
        with pytest.raises(ValueError, match="SFFS cache"):
            expanding._validate_selection_cache(bad, folds, ["a"])


class _MeanModel:
    def __init__(self, value):
        self.value = float(value)

    def predict(self, frame):
        return np.full(len(frame), self.value)


def _mean_fit(features, target, config):
    return _MeanModel(np.mean(target)), []


def test_pilot_writes_run_scoped_oos_final_fit_and_exploratory_provenance(monkeypatch, tmp_path):
    rows = _business_observations(end="2018-05-04")
    tmp_path.mkdir(exist_ok=True)
    (tmp_path / "historical_snapshot.csv").write_text("synthetic close snapshot")
    monkeypatch.setattr(expanding, "_load_expanding_snapshot_pair", lambda *args, **kwargs: (
        pd.DataFrame(), {"snapshot_id": "close", "start_date": "2008-01-01",
                         "end_date": "2022-12-30", "versioned_directory": None,
                         "price_convention": "auto_adjust=True",
                         "verified_point_in_time_evidence": {"verified": False}},
        {"versioned_directory": None}, {}))
    monkeypatch.setattr(expanding, "_snapshot_fingerprints", lambda *args: {
        "close_snapshot_id": "close", "close_sha256": "synthetic",
        "ohlc_snapshot_id": None, "ohlc_sha256": None})
    monkeypatch.setattr(expanding, "_build_expanding_observations", lambda *args, **kwargs: (rows, pd.DataFrame()))
    monkeypatch.setattr(expanding, "candidate_registry", lambda **kwargs: ())
    run_id = str(uuid.uuid4())
    report, predictions, result_dir = expanding.run_expanding_cv(
        snapshot_dir=tmp_path, output_root=tmp_path / "runs", start="2018-01-01",
        end="2018-03-30", inner_years=3, min_train=10, min_validation=5,
        parallel_workers=1, progress=None, fit_fn=_mean_fit,
        run_id=run_id, symbols=("SPY",),
        candidate_features_by_symbol={"SPY": ["lag_1", "f1"]})
    assert report["status"] == "complete"
    assert report["data_mode"] == "exploratory_unverified"
    assert report["point_in_time_limitation"]
    assert report["symbols"]["SPY"]["final_fit"]["model_history_start"] == "2015-01-01"
    assert len(report["symbols"]["SPY"]["annual_block_evaluations"]) == 1
    assert report["symbols"]["SPY"]["annual_block_evaluations"][0]["refit_date"] == "2018-01-01"
    assert set(predictions["block"]) == {"2018-01-01_to_2018-12-31"}
    assert report["outer_window"]["requested_annual_block_count"] == 1
    assert report["schema"] == "annual-expanding-cv-results-v3"
    assert result_dir.name.startswith("expanding-annual-cv-")
    expected = expected_sessions(pd.Timestamp("2018-01-01").date(), pd.Timestamp("2018-03-30").date())
    assert set(pd.to_datetime(predictions["origin_date"]).dt.date) == set(expected)
    assert not predictions.duplicated(["symbol", "origin_date"]).any()
    assert (pd.to_datetime(predictions["target_date"]) <= pd.Timestamp("2022-12-30")).all()
    final_origins = pd.to_datetime(pd.read_csv(result_dir / "final_fit_predictions_in_sample.csv")["origin_date"])
    assert (final_origins >= pd.Timestamp("2015-01-01")).all()
    assert (final_origins <= pd.Timestamp("2018-03-30")).all()
    assert (result_dir / "models" / "SPY.joblib").is_file()
    assert json.loads((result_dir / "checkpoint.json").read_text())["status"] == "completed"
    assert "not an independent test" in report["oos_interpretation"]


def test_bad_run_id_and_nonfinite_aggregation_scores_fail_closed(tmp_path):
    with pytest.raises(ValueError, match="run_id must be a UUID"):
        expanding.run_expanding_cv(output_root=tmp_path, run_id="../unsafe", progress=None)
    with pytest.raises(ValueError, match="finite"):
        expanding.aggregate_refit_features(
            [{"block": "2018-01-01_to_2018-12-31", "oos_mse": float("nan"), "selected_features": ["a"]}],
            ["a"])


def test_missing_mature_targets_leave_incomplete_checkpoint_and_stop_final_fit(monkeypatch, tmp_path):
    rows = _business_observations(end="2018-03-30")
    expected = expected_sessions(pd.Timestamp("2018-01-01").date(), pd.Timestamp("2018-03-30").date())
    seen = set(pd.to_datetime(rows.origin_date).dt.date)
    exclusions = pd.DataFrame([{"symbol": "SPY", "origin_date": day.isoformat(),
                                "reason": "future_target_unavailable", "scope": "observation"}
                               for day in expected if day not in seen])
    source = tmp_path / "snapshot"
    source.mkdir()
    (source / "historical_snapshot.csv").write_text("synthetic close snapshot")
    monkeypatch.setattr(expanding, "_load_expanding_snapshot_pair", lambda *args, **kwargs: (
        pd.DataFrame(), {"snapshot_id": "close", "start_date": "2008-01-01",
                         "end_date": "2018-03-30", "versioned_directory": None,
                         "verified_point_in_time_evidence": {"verified": False}},
        None, {}))
    monkeypatch.setattr(expanding, "_snapshot_fingerprints", lambda *args: {
        "close_snapshot_id": "close", "close_sha256": "synthetic",
        "ohlc_snapshot_id": None, "ohlc_sha256": None})
    monkeypatch.setattr(expanding, "_build_expanding_observations", lambda *args, **kwargs: (rows, exclusions))
    monkeypatch.setattr(expanding, "candidate_registry", lambda **kwargs: ())
    run_id = str(uuid.uuid4())
    output = tmp_path / "runs"
    with pytest.raises(ValueError, match="lacks matured targets"):
        expanding.run_expanding_cv(
            snapshot_dir=source, output_root=output, start="2018-01-01", end="2018-03-30",
            min_train=10, min_validation=5, parallel_workers=1, progress=None,
            fit_fn=_mean_fit, run_id=run_id, symbols=("SPY",),
            candidate_features_by_symbol={"SPY": ["lag_1", "f1"]})
    staging = output / f"expanding-annual-cv-{run_id}.staging"
    checkpoint = json.loads((staging / "checkpoint.json").read_text())
    coverage = json.loads((staging / "coverage.json").read_text())
    assert checkpoint["status"] == "incomplete"
    assert checkpoint["target_maturity_gaps"]
    assert coverage["SPY"]["missing_origin_count"] > 0
    assert coverage["SPY"]["missing_reason_counts"]["future_target_unavailable"] > 0
    assert not checkpoint["completed_final_models"]
