import hashlib
import json
from pathlib import Path

import pytest

from etf_prices import study
import pandas as pd


def _selection(feature):
    return {
        "feature_count": 1,
        "set_count": 1,
        "fit_count": 3,
        "selected_features": [feature],
        "selected_pooled_mse": 0.1,
        "final_candidate_features": [[feature]],
        "best_pooled_mse_by_size": [0.1],
        "steps": [{"stage": 1, "forward_selected_added_feature": feature,
                   "forward_selected_features": [feature], "conditional_exclusions": [],
                   "subset_size_after_forward": 1, "forward_selected_pooled_mse": 0.1}],
    }


def _complete_report():
    from etf_prices.mlp.config import RETURN_DEFINITION
    symbols = {}
    for symbol in study.SYMBOLS:
        symbols[symbol] = {
            "extended_selection": _selection("lag_1"),
            "lag_only_selection": _selection("lag_1"),
            "extended_training": {"training_observations": 100, "selected_features": ["lag_1"]},
            "lag_only_training": {"training_observations": 100, "selected_features": ["lag_1"]},
            "extended_in_sample_metrics": {"count": 100, "mae": 0.08, "rmse": 0.1, "r2": 0.4},
            "lag_only_in_sample_metrics": {"count": 100, "mae": 0.18, "rmse": 0.2, "r2": 0.3},
            "extended_test_metrics": {"count": 2, "mae": 0.1, "rmse": 0.1, "r2": 0.1},
            "lag_only_test_metrics": {"count": 2, "mae": 0.2, "rmse": 0.2, "r2": 0.2},
            "zero_baseline_test_metrics": {"count": 2, "mae": 0.3, "rmse": 0.3, "r2": 0.3},
        }
    return {
        "status": "complete",
        "return_definition": RETURN_DEFINITION,
        "data_mode": "verified_point_in_time",
        "point_in_time_validated": True,
        "point_in_time_evidence": {
            name: {"status": "verified", "verified": True}
            for name in ("close", "ohlc")
        },
        "validation_years": [2015, 2016, 2017],
        "symbols": symbols,
        "total_selection_fit_count": len(study.SYMBOLS) * 2 * 3,
        "final_fit_count": len(study.SYMBOLS) * 2,
    }


def test_extended_report_requires_complete_search_and_verified_pit_evidence():
    report = _complete_report()
    assert study.validate_completed_experiment(report, extended=True)
    for unsupported in (None, "legacy_log_return_v1", "unknown"):
        report["return_definition"] = unsupported
        with pytest.raises(ValueError, match="return definition"):
            study.validate_completed_experiment(report, extended=True)
    report.pop("return_definition")
    with pytest.raises(ValueError, match="return definition"):
        study.validate_completed_experiment(report, extended=True)
    report["return_definition"] = study.RETURN_DEFINITION
    assert study.validate_completed_experiment(report, extended=True)
    # OHLC is optional: without its own valid evidence, the pipeline records
    # the excluded candidate family while verified close remains sufficient.
    report["point_in_time_evidence"]["ohlc"] = {"status": "unavailable", "verified": False}
    assert study.validate_completed_experiment(report, extended=True)
    report["point_in_time_evidence"]["close"]["verified"] = False
    with pytest.raises(ValueError, match="verified PIT mode"):
        study.validate_completed_experiment(report, extended=True)


def test_notebook_documents_50_session_warmup_and_other_extended_warmups():
    import nbformat

    path = Path(__file__).resolve().parents[1] / "notebooks/etf_study.ipynb"
    notebook = nbformat.read(path, as_version=4)
    markdown = "\n".join(cell.source for cell in notebook.cells if cell.cell_type == "markdown")
    assert "50-session compounded-return feature requires 51 consecutive closes" in markdown
    assert "other extended transforms can have longer warm-ups" in markdown
    assert "longest 30-session trailing compounded-return feature requires 31" not in markdown


def test_exploratory_report_is_valid_but_never_claims_verified_point_in_time():
    report = _complete_report()
    report.update({
        "data_mode": "exploratory_unverified",
        "point_in_time_validated": False,
        "point_in_time_limitation": "Yahoo history does not prove first availability.",
        "point_in_time_evidence": {
            "close": {"status": "unavailable", "verified": False},
            "ohlc": {"status": "unavailable", "verified": False},
        },
    })
    assert study.validate_completed_experiment(report, extended=True)
    report["point_in_time_evidence"]["close"] = {"status": "verified", "verified": True}
    assert study.validate_completed_experiment(report, extended=True)
    report["point_in_time_evidence"]["close"] = {"status": "unavailable", "verified": False}
    report["point_in_time_evidence"]["ohlc"] = {"status": "verified", "verified": True}
    assert study.validate_completed_experiment(report, extended=True)
    report["point_in_time_validated"] = True
    with pytest.raises(ValueError, match="must state"):
        study.validate_completed_experiment(report, extended=True)


def test_verified_close_without_ohlc_does_not_claim_verified_ohlc():
    report = _complete_report()
    report["point_in_time_evidence"]["ohlc"] = {"status": "unavailable", "verified": False}
    report.update({"run_id": "run-1", "finished_at_utc": "2026-01-01T00:00:00Z",
                   "elapsed_seconds": 1, "total_selection_fit_count": 30, "final_fit_count": 10})
    summary = pd.DataFrame([{
        "extended_MAE": 0.1, "lag_only_MAE": 0.2, "zero_MAE": 0.3,
        "extended_RMSE": 0.1, "lag_only_RMSE": 0.2, "zero_RMSE": 0.3,
    }], index=["SPY"])
    text = study.interpret_results(
        summary, report, {"run_id": "eda-1", "source": "signed"},
        {"snapshot_id": "snapshot-1", "source": "signed"},
        {"overlap_count": 1, "first_overlap": "2020-01-01", "last_overlap": "2020-01-01",
         "changed_count_abs_gt_tolerance": 0, "tolerance": 1e-8,
         "max_relative_difference": 0.0, "max_absolute_difference": 0.0},
    )
    assert "Verified point-in-time evidence: close" in text
    assert "OHLC evidence unavailable or unverified" in text
    assert "OHLC `verified`" not in text


def test_extended_cache_read_does_not_fetch_or_write_ohlc(monkeypatch, tmp_path):
    report = _complete_report()
    report["input_fingerprints"] = {
        "close_snapshot_id": "close-id", "ohlc_snapshot_id": None,
        "close_snapshot_sha256": "close-hash", "ohlc_snapshot_sha256": None,
    }
    (tmp_path / "extended_experiment_report.json").write_text(json.dumps(report))
    loaded_artifacts = tmp_path / "results"
    monkeypatch.setattr(study, "_load_verified_extended_artifacts",
                        lambda *_: (loaded_artifacts, pd.DataFrame()))
    writes = []

    class ReadOnlyPath:
        def __truediv__(self, _):
            return self
        def is_file(self):
            return False
        def exists(self):
            return False
        def write_text(self, *args, **kwargs):
            writes.append((args, kwargs))

    close_report = {"snapshot_id": "close-id", "snapshot_sha256": "close-hash"}
    monkeypatch.setattr(study, "trusted_point_in_time_keys", lambda: {"key": "pem"})
    from etf_prices.mlp import snapshot as snapshot_module
    from etf_prices.mlp import pipeline as pipeline_module
    monkeypatch.setattr(snapshot_module, "load_snapshot",
                        lambda *a, **k: (pd.DataFrame(), close_report))
    monkeypatch.setattr(snapshot_module, "load_ohlc_snapshot",
                        lambda *a, **k: (_ for _ in ()).throw(FileNotFoundError("no OHLC")))
    monkeypatch.setattr(pipeline_module, "fetch_ohlc_snapshot",
                        lambda *a, **k: pytest.fail("cache read attempted OHLC fetch"))
    monkeypatch.setattr(pipeline_module, "_extended_snapshot_pair",
                        lambda *a, **k: pytest.fail("cache read called training input loader"))

    loaded_study = {"mlp_data_dir": tmp_path}
    _, _, result_dir = study.load_saved_experiment(loaded_study, extended=True)
    assert result_dir == loaded_artifacts
    assert writes == []


def test_extended_cache_validates_snapshots_from_reported_pair_directory(monkeypatch, tmp_path):
    pair_id = "pair-1"
    pair_dir = tmp_path / "paired_snapshots" / pair_id
    pair_dir.mkdir(parents=True)
    (pair_dir / "paired_snapshot_report.json").write_text(json.dumps({
        "pair_id": pair_id, "close_snapshot_id": pair_id, "ohlc_snapshot_id": pair_id,
        "close_sha256": "close-hash", "ohlc_sha256": "ohlc-hash",
    }))
    report = _complete_report()
    report["snapshot_dir"] = str(pair_dir)
    report["input_fingerprints"] = {
        "close_snapshot_id": pair_id, "ohlc_snapshot_id": pair_id,
        "close_snapshot_sha256": "close-hash", "ohlc_snapshot_sha256": "ohlc-hash",
    }
    (tmp_path / "extended_experiment_report.json").write_text(json.dumps(report))
    monkeypatch.setattr(study, "_load_verified_extended_artifacts",
                        lambda *_: (tmp_path / "results", pd.DataFrame()))
    monkeypatch.setattr(study, "trusted_point_in_time_keys", lambda: {"key": "pem"})
    from etf_prices.mlp import snapshot as snapshot_module
    loaded_from = []
    monkeypatch.setattr(snapshot_module, "load_snapshot", lambda directory, **_: (
        loaded_from.append(Path(directory)) or pd.DataFrame(),
        {"snapshot_id": pair_id, "snapshot_sha256": "close-hash"}))
    monkeypatch.setattr(snapshot_module, "load_ohlc_snapshot", lambda directory, **_: (
        loaded_from.append(Path(directory)) or pd.DataFrame(),
        {"snapshot_id": pair_id, "snapshot_sha256": "ohlc-hash"}))

    study.load_saved_experiment({"mlp_data_dir": tmp_path}, extended=True)
    assert loaded_from == [pair_dir.resolve(), pair_dir.resolve()]


def test_extended_cache_rejects_pair_directory_outside_mlp_root(tmp_path, monkeypatch):
    outside = tmp_path.parent / "outside-pair"
    outside.mkdir()
    report = _complete_report()
    report["snapshot_dir"] = str(outside)
    report["input_fingerprints"] = {}
    (tmp_path / "extended_experiment_report.json").write_text(json.dumps(report))
    monkeypatch.setattr(study, "_load_verified_extended_artifacts",
                        lambda *_: (tmp_path / "results", pd.DataFrame()))
    with pytest.raises(ValueError, match="outside the approved snapshot locations"):
        study.load_saved_experiment({"mlp_data_dir": tmp_path}, extended=True)


def test_exploratory_interpretation_displays_availability_limitation():
    report = _complete_report()
    report.update({
        "data_mode": "exploratory_unverified",
        "point_in_time_validated": False,
        "point_in_time_limitation": "Yahoo history does not prove first availability.",
        "run_id": "run-1", "finished_at_utc": "2026-01-01T00:00:00Z",
        "elapsed_seconds": 1, "total_selection_fit_count": 30, "final_fit_count": 10,
    })
    summary = pd.DataFrame([{
        "extended_MAE": 0.1, "lag_only_MAE": 0.2, "zero_MAE": 0.3,
        "extended_RMSE": 0.1, "lag_only_RMSE": 0.2, "zero_RMSE": 0.3,
    }], index=["SPY"])
    text = study.interpret_results(
        summary, report, {"run_id": "eda-1", "source": "Yahoo"},
        {"snapshot_id": "snapshot-1", "source": "Yahoo"},
        {"overlap_count": 1, "first_overlap": "2020-01-01", "last_overlap": "2020-01-01",
         "changed_count_abs_gt_tolerance": 0, "tolerance": 1e-8,
         "max_relative_difference": 0.0, "max_absolute_difference": 0.0},
    )
    assert "Exploratory only; not point-in-time validated" in text
    assert "does not prove first availability" in text
    assert "Verified point-in-time evidence" not in text


def test_extended_report_summary_and_metrics_include_both_models():
    report = _complete_report()
    summary, path = study.selection_summary(report)
    assert set(summary.index) == set(study.SYMBOLS)
    assert {"extended_features", "lag_only_features"} <= set(summary.columns)
    assert (summary["extended_train_rmse"] == 0.1).all()
    assert (summary["lag_only_train_rmse"] == 0.2).all()
    training_figure = study.plot_training_metrics(summary)
    expected_training_colors = [study.FORECAST_COLORS["extended"],
                                study.FORECAST_COLORS["lag_only"]]
    for container, color in zip(training_figure.axes[0].containers, expected_training_colors):
        expected = tuple(int(color[i:i + 2], 16) / 255 for i in (1, 3, 5))
        assert tuple(container.patches[0].get_facecolor()[:3]) == pytest.approx(expected)
    study.plt.close(training_figure)
    assert set(path["model"]) == {"extended", "lag_only"}
    metrics, figures = study.test_summary_and_figures(
        report,
        __import__("pandas").DataFrame(
            [{"symbol": symbol, "model": model, "split": split,
              "origin_date": "2020-01-01", "target_date": "2020-02-01",
              "actual_target": 0.2, "predicted_target": 0.1,
              "baseline_prediction": 0.0}
             for symbol in study.SYMBOLS
             for model in ("extended", "lag_only")
             for split in ("test",)]
        ),
    )
    assert len(metrics) == len(study.SYMBOLS)
    assert len(figures) >= 1
    metric_axis = figures[0].axes[0]
    expected_forecast_colors = [study.FORECAST_COLORS["extended"],
                                study.FORECAST_COLORS["lag_only"],
                                study.FORECAST_COLORS["baseline"]]
    for container, color in zip(metric_axis.containers, expected_forecast_colors):
        expected = tuple(int(color[i:i + 2], 16) / 255 for i in (1, 3, 5))
        assert tuple(container.patches[0].get_facecolor()[:3]) == pytest.approx(expected)


def test_trusted_key_environment_must_be_valid_json_map(monkeypatch):
    monkeypatch.setenv("ETF_POINT_IN_TIME_PUBLIC_KEYS", "[]")
    with pytest.raises(ValueError, match="JSON object"):
        study.trusted_point_in_time_keys()
    monkeypatch.setenv("ETF_POINT_IN_TIME_PUBLIC_KEYS", json.dumps({"key-1": "PEM"}))
    assert study.trusted_point_in_time_keys() == {"key-1": "PEM"}


def test_extended_cache_checks_archived_report_hash_and_every_documented_group(tmp_path):
    report = _complete_report()
    report["result_directory"] = "extended_experiment-run"
    rows = []
    for symbol in study.SYMBOLS:
        report["symbols"][symbol]["sample"] = {"development": 1, "test": 1}
        report["symbols"][symbol]["extended_in_sample_metrics"]["count"] = 1
        report["symbols"][symbol]["lag_only_in_sample_metrics"]["count"] = 1
        for key in ("extended_test_metrics", "lag_only_test_metrics", "zero_baseline_test_metrics"):
            report["symbols"][symbol][key]["count"] = 1
        for model in ("extended", "lag_only"):
            for split in ("train", "test"):
                rows.append({"symbol": symbol, "model": model, "split": split,
                             "origin_date": "2017-01-03" if split == "train" else "2020-01-03",
                             "target_date": "2017-02-03" if split == "train" else "2020-02-03",
                             "actual_target": 0.1, "predicted_target": 0.05,
                             "baseline_prediction": 0.0})
    result_directory = tmp_path / report["result_directory"]
    result_directory.mkdir()
    predictions_path = result_directory / "predictions.csv"
    predictions = pd.DataFrame(rows)
    predictions.to_csv(predictions_path, index=False)
    report["artifacts"] = {"predictions": {
        "path": "predictions.csv",
        "sha256": hashlib.sha256(predictions_path.read_bytes()).hexdigest(),
        "row_count": len(predictions),
    }}
    for path in (tmp_path / "extended_experiment_report.json",
                 tmp_path / "extended_experiment_results.json",
                 result_directory / "extended_experiment_results.json"):
        path.write_text(json.dumps(report), encoding="utf-8")

    archived_path = result_directory / "extended_experiment_results.json"
    archived_path.write_text(json.dumps({**report, "status": "in_progress"}), encoding="utf-8")
    with pytest.raises(ValueError, match="archived report disagree"):
        study._load_verified_extended_artifacts(tmp_path, report)
    archived_path.write_text(json.dumps(report), encoding="utf-8")

    loaded_directory, loaded = study._load_verified_extended_artifacts(tmp_path, report)
    assert loaded_directory == result_directory
    assert len(loaded) == len(study.SYMBOLS) * 4

    # Keep global ETF/model/split sets intact while removing only SPY's test
    # group; exact documented group counts must reject this partial cache.
    predictions = predictions.loc[~((predictions.symbol == "SPY")
                                    & (predictions.model == "extended")
                                    & (predictions.split == "test"))]
    predictions.to_csv(predictions_path, index=False)
    report["artifacts"]["predictions"]["sha256"] = hashlib.sha256(predictions_path.read_bytes()).hexdigest()
    report["artifacts"]["predictions"]["row_count"] = len(predictions)
    for path in (tmp_path / "extended_experiment_report.json",
                 tmp_path / "extended_experiment_results.json",
                 result_directory / "extended_experiment_results.json"):
        path.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError, match="ETF/model/split"):
        study._load_verified_extended_artifacts(tmp_path, report)
