import hashlib
import json
import re
from datetime import date
from pathlib import Path

import exchange_calendars as xcals
import nbformat
import numpy as np
import pandas as pd
import pytest
from etf_prices import study


class ZeroPredictionModel:
    def predict(self, frame):
        return np.zeros(len(frame))


def test_study_notebook_has_narrative_and_saved_helper_outputs():
    path = Path(__file__).resolve().parents[1] / "notebooks/etf_study.ipynb"
    notebook = nbformat.read(path, as_version=4)
    markdown_cells = [cell.source for cell in notebook.cells if cell.cell_type == "markdown"]
    markdown = "\n".join(markdown_cells)
    assert "## Abstract" in markdown
    assert "**Contents**" in markdown
    assert re.findall(r"^# Step [12] —", markdown, flags=re.MULTILINE) == ["# Step 1 —", "# Step 2 —"]
    links = re.findall(r"\]\(#([^)]+)\)", markdown)
    anchors = set(re.findall(r'<a id="([^"]+)"></a>', markdown))
    assert links and set(links) <= anchors

    code_cells = [cell for cell in notebook.cells if cell.cell_type == "code"]
    assert code_cells and all(cell.execution_count is not None for cell in code_cells)
    assert all(len(cell.source.splitlines()) <= 35 for cell in code_cells)
    source = "\n".join(cell.source for cell in code_cells)
    assert "FULL_RERUN = False" in source
    assert "study.run_full_experiment(" in source
    assert "study.load_study_inputs(" in source
    assert "MLPRegressor" not in source and "def " not in source
    outputs = [output for cell in code_cells for output in cell.outputs]
    assert not [output for output in outputs if output.output_type == "error"]
    assert any("image/png" in output.get("data", {}) for output in outputs)
    assert any("text/html" in output.get("data", {}) for output in outputs)
    assert "UV_PROJECT_ENVIRONMENT=.venv-etf uv sync --python 3.14 --extra notebook" in markdown
    assert "helper modules from the project package in `src/etf_prices`" in markdown
    adf_cell = next(cell.source for cell in code_cells if "adf_results = study.adf_diagnostics" in cell.source)
    for field in ("effective_observations", "used_lag", "critical_values"):
        assert field in adf_cell
    folds_cell = next(cell.source for cell in code_cells if "folds_by_symbol = study.folds_by_symbol" in cell.source)
    assert '{"symbol": symbol, **fold["metadata"]}' in folds_cell


def test_root_falls_back_to_cwd_and_missing_cache_is_actionable(tmp_path):
    start = tmp_path / "not-a-repo"
    assert study.locate_project_root(start) == start.resolve()
    project = tmp_path / "repo"
    project.mkdir()
    (project / "pyproject.toml").write_text("")
    assert study.locate_project_root(project / "child") == project
    with pytest.raises(FileNotFoundError, match="FULL_RERUN=True"):
        study.load_cached_inputs(tmp_path / "missing-data", tmp_path / "missing-mlp")


def test_adf_marks_nonfinite_statistics_and_invalid_pvalues_unavailable():
    for statistic, p_value, message in [
        (float("nan"), 0.01, "non-finite statistic"),
        (-3.0, float("inf"), "non-finite or out-of-range p-value"),
        (-3.0, 1.1, "non-finite or out-of-range p-value"),
    ]:
        def fake_adfuller(*args, **kwargs):
            return statistic, p_value, 1, 10, {"1%": -3.4, "5%": -2.8}, None, None, None
        result = study.adf_diagnostics(pd.DataFrame({"SPY": [0.01, -0.02, 0.03]}), fake_adfuller)
        assert result.loc["SPY", "outcome"] == "unavailable"
        assert message in result.loc["SPY", "error"]


def test_observations_and_purged_folds_are_deterministic_and_leakage_free():
    sessions = xcals.get_calendar("XNYS").sessions_in_range("2012-01-01", "2018-12-31")
    dates = pd.DatetimeIndex(sessions).tz_localize(None)
    rng = np.random.default_rng(7)
    prices = pd.DataFrame(index=dates)
    for symbol in study.SYMBOLS:
        prices[symbol] = 100 * np.exp(np.cumsum(rng.normal(0.0001, 0.01, len(dates))))
    observations, exclusions = study.make_forecast_observations(prices)
    assert set(observations.split) == {"development", "test"}
    assert not exclusions.empty
    folds = study.build_purged_expanding_folds(observations[observations.symbol == "SPY"])
    assert [fold["year"] for fold in folds] == [2015, 2016, 2017]
    for fold in folds:
        first_validation_origin = pd.to_datetime(fold["validation"].origin_date).min()
        assert (pd.to_datetime(fold["train"].target_date) < first_validation_origin).all()
        assert (pd.to_datetime(fold["validation"].target_date) < study.TEST_START).all()


def _cached_fixture(tmp_path):
    sessions = [date(2018, 1, 2), date(2018, 1, 3)]
    data_dir, mlp_dir = tmp_path / "data", tmp_path / "data/mlp"
    output, version_dir = mlp_dir / "saved-run", mlp_dir / "snapshots/saved-snapshot"
    output.mkdir(parents=True)
    version_dir.mkdir(parents=True)
    eda_rows, mlp_rows = [], []
    for symbol_index, symbol in enumerate(study.SYMBOLS):
        for day_index, session in enumerate(sessions):
            value = 100.0 + symbol_index * 10 + day_index
            eda_rows.append({"date": session, "symbol": symbol, "adjusted_close": value, "run_id": "eda-run"})
            mlp_rows.append({"date": session, "symbol": symbol, "adjusted_close": value + 0.01,
                             "snapshot_id": "saved-snapshot"})
    eda_csv = output / "eda_snapshot.csv"
    eda_csv.write_text(pd.DataFrame(eda_rows).to_csv(index=False))
    (output / "eda_report.json").write_text(json.dumps({
        "run_id": "eda-run", "status": "complete", "sample_role": "test"
    }))
    history_csv = version_dir / "historical_snapshot.csv"
    history_csv.write_text(pd.DataFrame(mlp_rows).to_csv(index=False))
    (version_dir / "snapshot_report.json").write_text(json.dumps({
        "snapshot_id": "saved-snapshot", "quality_status": "complete",
        "snapshot_sha256": hashlib.sha256(history_csv.read_bytes()).hexdigest()
    }))
    (mlp_dir / "study_latest.json").write_text(json.dumps({
        "study_run_id": "saved-run", "eda_run_id": "eda-run",
        "eda_snapshot_path": str(eda_csv.relative_to(mlp_dir)),
        "eda_snapshot_sha256": hashlib.sha256(eda_csv.read_bytes()).hexdigest(),
        "eda_report_path": str((output / "eda_report.json").relative_to(mlp_dir)),
        "mlp_snapshot_id": "saved-snapshot"
    }))
    return data_dir, mlp_dir, eda_rows, mlp_rows, version_dir, sessions


def test_cached_inputs_validate_identity_and_hashes(tmp_path):
    data_dir, mlp_dir, eda_rows, mlp_rows, version_dir, sessions = _cached_fixture(tmp_path)
    prices, provenance, history, report, loaded_dir, manifest = study.load_cached_inputs(
        data_dir, mlp_dir, (sessions[0], sessions[-1]), (sessions[0], sessions[-1]))
    assert provenance["run_id"] == manifest["eda_run_id"] == "eda-run"
    assert report["snapshot_id"] == manifest["mlp_snapshot_id"] == "saved-snapshot"
    assert prices.shape == (2, 5) and len(history) == 10 and loaded_dir == version_dir

    eda_csv = mlp_dir / manifest["eda_snapshot_path"]
    wrong_id = pd.DataFrame(eda_rows).assign(run_id="wrong")
    wrong_id.to_csv(eda_csv, index=False)
    manifest["eda_snapshot_sha256"] = hashlib.sha256(eda_csv.read_bytes()).hexdigest()
    (mlp_dir / "study_latest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="run_id"):
        study.load_cached_inputs(data_dir, mlp_dir, (sessions[0], sessions[-1]), (sessions[0], sessions[-1]))

    pd.DataFrame(eda_rows).to_csv(eda_csv, index=False)
    (mlp_dir / "study_latest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="SHA-256"):
        study.load_cached_inputs(data_dir, mlp_dir, (sessions[0], sessions[-1]), (sessions[0], sessions[-1]))


def test_small_synthetic_elimination_and_metrics():
    rng = np.random.default_rng(9)
    lags = ["lag_1", "lag_2", "lag_3"]
    folds = []
    for _ in range(2):
        train = pd.DataFrame(rng.normal(size=(24, 3)), columns=lags)
        train["target"] = 0.4 * train.lag_1 - 0.2 * train.lag_3 + rng.normal(0, 0.05, len(train))
        valid = pd.DataFrame(rng.normal(size=(8, 3)), columns=lags)
        valid["target"] = 0.4 * valid.lag_1 - 0.2 * valid.lag_3
        folds.append({"train": train, "validation": valid})
    result = study.backward_select(folds, lag_columns=lags)
    assert result["set_count"] == 6 and result["fit_count"] == 12
    assert len(result["final_candidate_lags"]) == 3
    assert result["selected_lags"]
    assert study.calculate_metrics([0.0, 1.0], [0.0, 0.5])["count"] == 2


def test_synthetic_full_run_publishes_coherent_cache_for_next_invocation(tmp_path, monkeypatch):
    sessions = [date(2018, 1, 2), date(2018, 1, 3)]
    mlp_dir = tmp_path / "data/mlp"
    version_dir = mlp_dir / "snapshots/synthetic-snapshot"
    version_dir.mkdir(parents=True)
    symbols = study.SYMBOLS
    history_rows, eda_rows = [], []
    for symbol_index, symbol in enumerate(symbols):
        for day_index, session in enumerate(sessions):
            value = 100.0 + symbol_index * 10 + day_index
            history_rows.append({"date": session, "symbol": symbol,
                                 "adjusted_close": value, "snapshot_id": "synthetic-snapshot"})
            eda_rows.append({"date": session, "symbol": symbol,
                             "adjusted_close": value + 0.02, "run_id": "synthetic-eda"})
    history = pd.DataFrame(history_rows)
    source_path = version_dir / "historical_snapshot.csv"
    source_path.write_text(history.to_csv(index=False))
    snapshot_report = {
        "snapshot_id": "synthetic-snapshot", "quality_status": "complete",
        "snapshot_sha256": hashlib.sha256(source_path.read_bytes()).hexdigest(),
        "retrieved_at_utc": "history-time", "source": "synthetic fixture",
    }
    (version_dir / "snapshot_report.json").write_text(json.dumps(snapshot_report))
    provenance = {
        "run_id": "synthetic-eda", "status": "complete", "sample_role": "test",
        "retrieved_at_utc": "eda-time", "source": "synthetic fixture",
    }
    observations = []
    for symbol in symbols:
        for split, timestamp in [("development", pd.Timestamp("2017-01-03")),
                                 ("test", pd.Timestamp("2018-01-02"))]:
            row = {"symbol": symbol, "split": split, "origin_date": timestamp,
                   "target_date": timestamp + pd.Timedelta(days=25), "target": 0.01}
            row.update({f"lag_{lag}": float(lag) / 100 for lag in range(1, 26)})
            observations.append(row)
    observations = pd.DataFrame(observations)

    selection = {
        "fit_count": 975, "set_count": 325, "selected_lags": [1],
        "selected_pooled_mse": 0.1, "selected_set_size": 1,
        "convergence_warning_fit_count": 0, "convergence_warnings": [],
        "elimination": [{"selected_removed_lag": lag, "selected_lags": list(range(1, 26-lag)),
                         "selected_pooled_mse": 0.1, "tie_count": 1} for lag in range(1, 25)],
        "evaluations": [],
    }
    monkeypatch.setattr(study, "backward_select", lambda folds, progress=None: selection)
    monkeypatch.setattr(study, "fit_mlp", lambda features, target: (ZeroPredictionModel(), []))
    study_context = {
        "mlp_data_dir": mlp_dir, "mlp_snapshot_report": snapshot_report,
        "mlp_snapshot": history, "version_dir": version_dir,
        "provenance": provenance, "eda_long": pd.DataFrame(eda_rows),
        "study_manifest": None,
    }
    report, predictions, result_dir = study.run_full_experiment(
        study_context, observations, {symbol: [] for symbol in symbols})
    assert report["selection_fit_count"] == 4875 and report["final_fit_count"] == 5
    assert len(predictions) == 10
    pointer = json.loads((mlp_dir / "study_latest.json").read_text())
    assert pointer["study_run_id"] == report["run_id"]
    assert pointer["eda_run_id"] == report["eda_run_id"]
    assert hashlib.sha256((result_dir / "historical_snapshot.csv").read_bytes()).hexdigest() == \
        report["snapshot_archive"]["sha256"]

    prices, eda_report, loaded_history, loaded_snapshot_report, loaded_version, manifest = \
        study.load_cached_inputs(tmp_path / "data", mlp_dir, (sessions[0], sessions[-1]),
                                 (sessions[0], sessions[-1]))
    assert eda_report["run_id"] == manifest["eda_run_id"] == report["eda_run_id"]
    assert loaded_snapshot_report["snapshot_id"] == manifest["mlp_snapshot_id"] == report["snapshot_id"]
    assert loaded_version == version_dir and prices.shape == (2, 5) and len(loaded_history) == 10

    study_context.update({"mlp_data_dir": mlp_dir, "version_dir": loaded_version,
                          "mlp_snapshot_report": loaded_snapshot_report,
                          "study_manifest": manifest, "provenance": eda_report})
    loaded_report, loaded_predictions, _ = study.load_saved_experiment(study_context)
    assert loaded_report["run_id"] == report["run_id"]
    assert len(loaded_predictions) == 10
