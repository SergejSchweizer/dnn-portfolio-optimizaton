import json

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import pytest

from etf_prices import study
from etf_prices.notebook_sections import NotebookStudy, load_partial_spy_predictions


def _inputs(tmp_path):
    return {
        "root": tmp_path,
        "mlp_data_dir": tmp_path,
        "prices": pd.DataFrame({"SPY": [100.0, 101.0]}),
        "returns": pd.DataFrame({"SPY": [0.01]}, index=[1]),
        "provenance": {"source": "fixture"},
        "mlp_snapshot": pd.DataFrame(),
        "mlp_snapshot_report": {},
    }


def test_no_report_shows_metrics_unavailable_and_never_loads_legacy(monkeypatch, tmp_path, capsys):
    (tmp_path / "experiment_report.json").write_text(json.dumps({"status": "complete"}))
    monkeypatch.setattr(study, "load_saved_experiment",
                        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("report load attempted")))
    paper = NotebookStudy(_inputs(tmp_path))
    paper.render_forecast_design()
    paper.render_held_out_results()
    output = capsys.readouterr().out
    assert "Final extended-run metrics are not available" in output
    assert "forward 25-session compounded simple return (decimal)" in output
    assert "lag_1–lag_30 are trailing 1–30-session compounded simple returns ending at the forecast origin" in output
    assert "not available until the extended SFFS run completes" in output


def test_active_run_uses_only_validated_partial_selection(monkeypatch, tmp_path, capsys):
    (tmp_path / "extended_run_status.json").write_text(json.dumps({"status": "in_progress"}))
    partial = {"status": "in_progress", "run_id": "active", "data_mode": "exploratory_unverified",
               "selections": [{"symbol": "SPY", "mode": "extended", "features": ["return_mean"],
                               "pooled_validation_mse": 0.1},
                              {"symbol": "SPY", "mode": "lag_only", "features": ["lag_2"],
                               "pooled_validation_mse": 0.2}]}
    calls = []
    monkeypatch.setattr(study, "load_partial_extended_selections", lambda _inputs: calls.append("partial") or partial)
    monkeypatch.setattr(study, "load_saved_experiment",
                        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("completed/legacy report loaded")))
    paper = NotebookStudy(_inputs(tmp_path))
    paper.render_forecast_design()
    paper.render_partial_selections()
    paper.render_held_out_results()
    output = capsys.readouterr().out
    assert calls == ["partial"]
    assert "validation only" in output
    assert "process liveness is not verified" in output
    assert "not available until the extended SFFS run completes" in output


def test_completed_report_loads_extended_mode_only(monkeypatch, tmp_path):
    (tmp_path / "extended_experiment_report.json").write_text(json.dumps({"status": "complete"}))
    report = {"run_id": "extended-1", "data_mode": "exploratory_unverified"}
    calls = []
    monkeypatch.setattr(study, "load_saved_experiment",
                        lambda _inputs, *, extended: calls.append(extended) or (report, pd.DataFrame(), tmp_path))
    monkeypatch.setattr(NotebookStudy, "_load_experiment_snapshot",
                        lambda _self: (pd.DataFrame({"SPY": [1.0]}), {"snapshot_id": "ext"}))
    paper = NotebookStudy(_inputs(tmp_path))
    assert paper.experiment is report
    assert calls == [True]


def test_feature_tables_show_all_long_names_for_partial_and_completed_runs(monkeypatch, tmp_path):
    features = [f"registered_feature_{index:03d}_with_a_long_name" for index in range(110)]
    rendered = []
    monkeypatch.setattr("etf_prices.notebook_sections.display", rendered.append)
    partial_rows = [
        {"symbol": "SPY", "mode": "extended", "features": features, "pooled_validation_mse": 0.1},
        {"symbol": "SPY", "mode": "lag_only", "features": ["lag_1"], "pooled_validation_mse": 0.2},
    ]
    (tmp_path / "extended_run_status.json").write_text(json.dumps({"status": "in_progress"}))
    monkeypatch.setattr(study, "load_partial_extended_selections",
                        lambda _inputs: {"status": "in_progress", "selections": partial_rows})
    partial_paper = NotebookStudy(_inputs(tmp_path))
    partial_paper.render_partial_selections()
    partial_table = rendered[0].data
    assert all(feature in partial_table for feature in features)

    report = {"run_id": "extended", "data_mode": "exploratory_unverified"}
    (tmp_path / "extended_run_status.json").unlink()
    (tmp_path / "extended_experiment_report.json").write_text(json.dumps({"status": "complete"}))
    monkeypatch.setattr(study, "load_saved_experiment",
                        lambda *_a, **_k: (report, pd.DataFrame(), tmp_path))
    monkeypatch.setattr(NotebookStudy, "_load_experiment_snapshot",
                        lambda _self: (pd.DataFrame({"SPY": [1.0]}), {"snapshot_id": "ext"}))
    table = pd.DataFrame({
        "extended_features": [features], "lag_only_features": [["lag_1"]],
        "extended_candidate_sets": [110], "extended_selection_fits": [110],
        "extended_validation_mse": [0.1], "lag_only_candidate_sets": [1],
        "lag_only_selection_fits": [1], "lag_only_validation_mse": [0.2],
    }, index=["SPY"])
    monkeypatch.setattr(study, "selection_summary", lambda _report: (table, pd.DataFrame()))
    completed = NotebookStudy(_inputs(tmp_path))
    completed.render_partial_selections()
    completed_table = rendered[-2].data
    assert all(feature in completed_table for feature in features)


def test_partial_results_plot_validation_folds_without_claiming_test_performance(monkeypatch, tmp_path, capsys):
    (tmp_path / "extended_run_status.json").write_text(json.dumps({"status": "in_progress"}))
    partial = {"status": "in_progress", "run_id": "active-compounded",
               "data_mode": "exploratory_unverified", "point_in_time_validated": False,
               "selections": [
                   {"symbol": "SPY", "mode": "extended", "features": ["drawdown_96obs", "volatility_10obs"],
                    "pooled_validation_mse": 0.00087,
                    "fold_validation_mse": [0.0015, None, 0.00027], "subset_count": 31569},
                   {"symbol": "SPY", "mode": "lag_only", "features": ["lag_7"],
                    "pooled_validation_mse": 0.00117,
                    "fold_validation_mse": [0.002, 0.001, 0.0003], "subset_count": 1876},
               ]}
    monkeypatch.setattr(study, "load_partial_extended_selections", lambda _inputs: partial)
    monkeypatch.setattr("etf_prices.notebook_sections.display", lambda *_args, **_kwargs: None)
    paper = NotebookStudy(_inputs(tmp_path))

    paper.render_partial_selections()

    output = capsys.readouterr().out
    assert "Preliminary SFFS results from last saved in-progress compounded run active-compounded" in output
    assert "validation only" in output
    assert "held-out test performance" in output
    figure = paper._plot_partial_validation(partial["selections"], "SPY")
    assert figure is not None
    axis = figure.axes[0]
    assert len(axis.lines) == 4
    assert axis.lines[0].get_color() == axis.lines[1].get_color() == study.FORECAST_COLORS["extended"]
    assert axis.lines[2].get_color() == axis.lines[3].get_color() == study.FORECAST_COLORS["lag_only"]
    assert axis.get_legend().get_title().get_text() == "Model mode (color)"
    np.testing.assert_array_equal(axis.lines[0].get_xdata(), [1, 2, 3])
    assert pd.isna(axis.lines[0].get_ydata()[1])
    assert axis.get_ylabel() == "MSE (squared decimal simple return; lower is better)"
    plt.close(figure)


def test_optional_validation_figures_use_contiguous_instance_scoped_numbers(monkeypatch, tmp_path):
    (tmp_path / "extended_run_status.json").write_text(json.dumps({"status": "in_progress"}))
    selections = [
        {"symbol": symbol, "mode": mode, "features": ["lag_1"],
         "pooled_validation_mse": 0.1, "fold_validation_mse": [0.1]}
        for symbol in ("SPY", "TLT") for mode in ("extended", "lag_only")
    ]
    monkeypatch.setattr(study, "load_partial_extended_selections",
                        lambda _inputs: {"status": "in_progress", "selections": selections})
    rendered = []
    monkeypatch.setattr("etf_prices.notebook_sections.display", rendered.append)
    monkeypatch.setattr(NotebookStudy, "_plot_partial_validation",
                        staticmethod(lambda _selections, _symbol: plt.figure()))
    paper = NotebookStudy(_inputs(tmp_path))

    paper.render_partial_selections()

    captions = [item.data for item in rendered if item.__class__.__name__ == "Markdown"]
    assert len(captions) == 3  # feature-table Markdown plus two figure captions
    assert "Figure 1: SPY SFFS purged validation-fold MSE" in captions[1]
    assert "Figure 2: TLT SFFS purged validation-fold MSE" in captions[2]


def test_partial_spy_predictions_use_current_models_and_snapshot_hashes_only(monkeypatch, tmp_path):
    import hashlib
    from pathlib import Path
    from etf_prices.mlp import dataset, pipeline

    run_id = "active-run-123"
    fingerprint = "current-fingerprint"
    mlp_dir = tmp_path / "mlp"
    pair_dir = mlp_dir / "paired_snapshots" / "pair-1"
    (pair_dir / "close").mkdir(parents=True)
    (pair_dir / "ohlc").mkdir()
    close_path = pair_dir / "close" / "historical_snapshot.csv"
    ohlc_path = pair_dir / "ohlc" / "ohlc_snapshot.csv"
    close_path.write_text("current close snapshot")
    ohlc_path.write_text("current OHLC snapshot")
    input_fingerprints = {
        "close_snapshot_sha256": hashlib.sha256(close_path.read_bytes()).hexdigest(),
        "ohlc_snapshot_sha256": hashlib.sha256(ohlc_path.read_bytes()).hexdigest(),
        "close_snapshot_id": "close-current", "ohlc_snapshot_id": "ohlc-current",
    }
    status = {"status": "in_progress", "run_id": run_id, "run_fingerprint": fingerprint,
              "started_at_utc": "2000-01-01T00:00:00+00:00",
              "snapshot_dir": "paired_snapshots/pair-1", "input_fingerprints": input_fingerprints,
              "configuration": {"hidden_layer_sizes": [32], "activation": "relu", "solver": "adam",
                                "max_iter": 500, "early_stopping": False, "random_state": 42, "tol": 1e-4}}
    mlp_dir.mkdir(exist_ok=True)
    (mlp_dir / "extended_run_status.json").write_text(json.dumps(status))
    staging = mlp_dir / f".extended-experiment-{run_id}-stage"
    models_dir = staging / "models"
    models_dir.mkdir(parents=True)
    model_paths = {"extended": models_dir / "SPY_extended.joblib",
                   "lag_only": models_dir / "SPY_lag_only.joblib"}
    for mode, path in model_paths.items():
        path.write_text(f"trusted current run {mode}")

    pair_report = {"close_sha256": input_fingerprints["close_snapshot_sha256"],
                   "ohlc_sha256": input_fingerprints["ohlc_snapshot_sha256"],
                   "close_snapshot_id": "close-current", "ohlc_snapshot_id": "ohlc-current"}
    monkeypatch.setattr(study, "_paired_snapshot_directory", lambda *_args, **_kwargs: (pair_dir, pair_report))
    monkeypatch.setattr(study, "trusted_point_in_time_keys", lambda: {})
    close_report = {"versioned_directory": "close", "snapshot_id": "close-current"}
    ohlc_report = {"versioned_directory": "ohlc", "snapshot_id": "ohlc-current"}
    monkeypatch.setattr(pipeline, "_extended_snapshot_pair", lambda *_args, **_kwargs:
                        (pd.DataFrame(), close_report, ohlc_report, {}))

    dates = pd.date_range("2018-01-02", periods=3, freq="B")
    observations = pd.DataFrame({"symbol": ["SPY"] * 3, "split": ["test"] * 3,
                                 "origin_date": dates, "target_date": dates + pd.Timedelta(days=1),
                                 "target": [0.01, -0.02, 0.03], "f1": [1., 2., 3.],
                                 "f2": [4., 5., 6.], "lag_7": [7., 8., 9.]})
    monkeypatch.setattr(dataset, "make_observations", lambda *_args, **_kwargs: (observations, pd.DataFrame()))

    class FakeMLP:
        def get_params(self, deep=False):
            return {"hidden_layer_sizes": (32,), "activation": "relu", "solver": "adam",
                    "max_iter": 500, "early_stopping": False, "random_state": 42, "tol": 1e-4}

    class FakeModel:
        def __init__(self, names):
            self.feature_names_in_ = np.array(names)
            self.named_steps = {"mlp": FakeMLP()}

        def predict(self, frame):
            return frame.iloc[:, 0].to_numpy(dtype=float) / 100

    model_map = {str(model_paths["extended"]): FakeModel(["f1", "f2"]),
                 str(model_paths["lag_only"]): FakeModel(["lag_7"])}
    loads = []

    def fake_joblib_load(path):
        loads.append(str(path))
        return model_map[str(path)]

    monkeypatch.setattr("joblib.load", fake_joblib_load)
    partial = {"status": "in_progress", "run_id": run_id, "fingerprint": fingerprint,
               "data_mode": "exploratory_unverified", "selections": [
                   {"symbol": "SPY", "mode": "extended", "features": ["f1", "f2"]},
                   {"symbol": "SPY", "mode": "lag_only", "features": ["lag_7"]},
               ]}

    result = load_partial_spy_predictions({"mlp_data_dir": mlp_dir}, partial)

    assert result["status"] == "available", result
    assert result["manifest"]["source"] == "already-fitted models from the current SFFS run"
    assert result["manifest"]["row_count"] == 6
    assert set(result["predictions"]["model"]) == {"extended", "lag_only"}
    assert len(loads) == 2
    assert result["path"].is_file()
    cached = load_partial_spy_predictions({"mlp_data_dir": mlp_dir}, partial)
    assert cached["status"] == "available"
    assert len(loads) == 2
    original_prediction_bytes = result["path"].read_bytes()
    result["path"].write_bytes(original_prediction_bytes + b"tampered")
    invalid_cache = load_partial_spy_predictions({"mlp_data_dir": mlp_dir}, partial)
    assert invalid_cache["status"] == "unavailable"
    assert "refusing automatic model reload" in invalid_cache["reason"]
    assert len(loads) == 2
    result["path"].write_bytes(original_prediction_bytes)
    status["started_at_utc"] = "2100-01-01T00:00:00+00:00"
    (mlp_dir / "extended_run_status.json").write_text(json.dumps(status))
    stale = load_partial_spy_predictions({"mlp_data_dir": mlp_dir}, partial)
    assert stale["status"] == "unavailable"
    assert "predates the active run" in stale["reason"]

    failure_run_id = "active-run-after-marker-failure"
    status["run_id"] = failure_run_id
    status["run_fingerprint"] = "failure-fingerprint"
    status["started_at_utc"] = "2000-01-01T00:00:00+00:00"
    (mlp_dir / "extended_run_status.json").write_text(json.dumps(status))
    failure_models_dir = mlp_dir / f".extended-experiment-{failure_run_id}-stage" / "models"
    failure_models_dir.mkdir(parents=True)
    failure_model_paths = {"extended": failure_models_dir / "SPY_extended.joblib",
                           "lag_only": failure_models_dir / "SPY_lag_only.joblib"}
    for mode, path in failure_model_paths.items():
        path.write_text(f"trusted current run {mode}")
        model_map[str(path)] = model_map[str(model_paths[mode])]
    failure_partial = {**partial, "run_id": failure_run_id, "fingerprint": "failure-fingerprint"}
    from etf_prices import notebook_sections
    monkeypatch.setattr(notebook_sections, "_atomic_write_csv", lambda *_args, **_kwargs:
                        (_ for _ in ()).throw(OSError("temporary disk error")))
    attempted = load_partial_spy_predictions({"mlp_data_dir": mlp_dir}, failure_partial)
    assert attempted["status"] == "unavailable"
    assert "safety marker remains" in attempted["reason"]
    assert "Recovery:" in attempted["reason"]
    failure_marker = mlp_dir / "interim_predictions" / failure_run_id / "model_load_state.json"
    assert failure_marker.is_file()
    loads_after_attempt = len(loads)
    retry = load_partial_spy_predictions({"mlp_data_dir": mlp_dir}, failure_partial)
    assert retry["status"] == "unavailable"
    assert "automatic model reload is blocked" in retry["reason"]
    assert len(loads) == loads_after_attempt


def test_partial_prediction_plot_handles_missing_data_and_shows_three_series():
    empty = pd.DataFrame()
    assert NotebookStudy._plot_partial_actual_vs_predicted(empty) is None
    predictions = pd.DataFrame({
        "origin_date": pd.date_range("2018-01-02", periods=2, freq="B").repeat(3),
        "actual_target": [0.01, 0.01, 0.01, -0.02, -0.02, -0.02],
        "predicted_target": [0.02, 0.01, 0.03, -0.01, -0.02, -0.015],
        "model": ["extended", "lag_only", "extended", "extended", "lag_only", "lag_only"],
    })
    figure = NotebookStudy._plot_partial_actual_vs_predicted(predictions)
    assert figure is not None
    assert [line.get_label() for line in figure.axes[0].lines[:3]] == [
        "Actual", "Extended SFFS prediction", "Lag-only prediction"]
    assert [line.get_color() for line in figure.axes[0].lines[:3]] == [
        study.FORECAST_COLORS["actual"], study.FORECAST_COLORS["extended"],
        study.FORECAST_COLORS["lag_only"]]
    assert figure.axes[0].lines[3].get_color() == study.FORECAST_COLORS["baseline"]
    assert figure.axes[0].get_title() == "SPY: Actual and Predicted Returns"
    plt.close(figure)


def test_figure_renderer_places_centered_numbered_caption_immediately_after_each_figure(monkeypatch):
    rendered = []
    monkeypatch.setattr("etf_prices.notebook_sections.display", rendered.append)
    paper = NotebookStudy.__new__(NotebookStudy)
    figure = plt.figure()
    paper._show_figures([figure], [("Return dependence", "Correlations are dimensionless.")])
    assert rendered[0] is figure
    assert rendered[1].__class__.__name__ == "Markdown"
    assert '<div align="center"><strong>Figure 1: Return dependence</strong></div>' in rendered[1].data
    assert "Correlations are dimensionless." in rendered[1].data
    assert not plt.fignum_exists(figure.number)

    rerendered_figure = plt.figure()
    paper._show_figures([rerendered_figure], [("Return dependence", "Updated description.")])
    assert '<div align="center"><strong>Figure 1: Return dependence</strong></div>' in rendered[3].data
    assert not plt.fignum_exists(rerendered_figure.number)

    another_figure = plt.figure()
    paper._show_figures([another_figure], [("Second", "Description.")])
    assert '<div align="center"><strong>Figure 2: Second</strong></div>' in rendered[5].data
    assert not plt.fignum_exists(another_figure.number)

    rerun_paper = NotebookStudy.__new__(NotebookStudy)
    rerun_figure = plt.figure()
    rerun_paper._show_figures([rerun_figure], [("Return dependence", "Correlations are dimensionless.")])
    assert '<div align="center"><strong>Figure 1: Return dependence</strong></div>' in rendered[7].data
    assert not plt.fignum_exists(rerun_figure.number)

    other = plt.figure()
    with pytest.raises(ValueError, match="exactly one caption"):
        paper._show_figures([other], [])
    plt.close(other)


def test_discussion_compares_and_reports_extended_report_snapshot(monkeypatch, tmp_path):
    import etf_prices.mlp.snapshot as snapshot_module

    (tmp_path / "extended_experiment_report.json").write_text(json.dumps({"status": "complete"}))
    fingerprints = {"close_snapshot_id": "extended-id", "close_snapshot_sha256": "extended-hash",
                    "ohlc_snapshot_sha256": "ohlc-hash"}
    report = {"run_id": "extended", "data_mode": "exploratory_unverified",
              "snapshot_dir": "paired_snapshots/pair-1", "input_fingerprints": fingerprints}
    source_snapshot = pd.DataFrame({"date": [pd.Timestamp("2020-01-01")], "symbol": ["SPY"],
                                    "adjusted_close": [222.0]})
    source_report = {"snapshot_id": "extended-id", "snapshot_sha256": "extended-hash"}
    monkeypatch.setattr(study, "load_saved_experiment", lambda *_a, **_k: (report, pd.DataFrame(), tmp_path))
    monkeypatch.setattr(study, "_paired_snapshot_directory", lambda *_a, **_k: (
        tmp_path / "pair-1", {"close_sha256": "extended-hash", "ohlc_sha256": "ohlc-hash"}))
    monkeypatch.setattr(snapshot_module, "load_snapshot", lambda *_a, **_k: (source_snapshot, source_report))
    summary = pd.DataFrame({"extended_MAE": [0.1]}, index=["SPY"])
    figure = plt.figure()
    monkeypatch.setattr(study, "test_summary_and_figures", lambda *_a: (summary, [figure]))
    comparison_inputs = []
    monkeypatch.setattr(study, "compare_price_snapshots",
                        lambda prices, snapshot: comparison_inputs.append(snapshot.copy()) or {"overlap_count": 0})
    interpretation_inputs = []
    monkeypatch.setattr(study, "interpret_results", lambda *_args: interpretation_inputs.append(_args[3]) or "ok")
    monkeypatch.setattr("etf_prices.notebook_sections.display", lambda *_args: None)

    paper = NotebookStudy(_inputs(tmp_path))
    paper.render_discussion()

    assert comparison_inputs[0].loc[pd.Timestamp("2020-01-01"), "SPY"] == 222.0
    assert interpretation_inputs == [source_report]
    assert not plt.fignum_exists(figure.number)


def test_default_loader_is_cache_only_and_never_fits_or_downloads(monkeypatch, tmp_path):
    inputs = _inputs(tmp_path)
    calls = []

    def cached(*, full_rerun, start_dir):
        calls.append((full_rerun, start_dir))
        return inputs

    monkeypatch.setattr(study, "load_study_inputs", cached)
    monkeypatch.setattr(study, "download_price_panel",
                        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("download attempted")))
    monkeypatch.setattr(study, "run_full_experiment",
                        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("legacy fit attempted")))
    monkeypatch.setattr(study, "run_extended_full_experiment",
                        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("extended fit attempted")))
    paper = NotebookStudy.from_cached(start_dir=tmp_path)
    assert paper.inputs is inputs
    assert calls == [(False, tmp_path)]
