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
    stale_report_cells = {"paper.render_forecast_design()"}
    stale_report_cells |= {
        'print("Annual selected feature sets and their validation summaries are represented by the verified annual results above; no other experiment is loaded.")',
        'print("Final full-history model fit is distinct from the five plotted annual refits; in-sample fit diagnostics are not shown here.")',
        'print("The exact completed annual walk-forward results are rendered above; no other saved experiment is used.")',
        'print("Discussion is limited to the validated pinned annual run shown above.")',
    }
    assert code_cells
    assert all(cell.execution_count is not None for cell in code_cells
               if cell.source not in stale_report_cells
               and "paper = NotebookStudy.from_cached()" not in cell.source)
    initialization = next(cell for cell in code_cells if "paper = NotebookStudy.from_cached()" in cell.source)
    cleared_cells = [cell for cell in code_cells if cell.source in stale_report_cells]
    assert {cell.source for cell in cleared_cells} == stale_report_cells
    assert initialization.outputs == []
    assert all(cell.outputs == [] and cell.execution_count is None for cell in cleared_cells)
    outputs_json = json.dumps([output for cell in notebook.cells for output in cell.get("outputs", [])])
    assert "89a5930c-1c2d-418d-95fb-b879286d55fd" not in outputs_json
    stale_cells = [cell for cell in code_cells if cell.source in stale_report_cells]
    assert stale_cells
    stale_output = "\n".join(
        "\n".join(
            ["".join(output.get("text", [])) if output.output_type == "stream" else "",
             output.get("data", {}).get("text/markdown", ""),
             output.get("data", {}).get("text/plain", "")]
        )
        for cell in stale_cells for output in cell.outputs
    )
    assert "preliminary sffs results from last saved in-progress compounded run" not in stale_output.lower()
    assert "test-period preview from models already fitted" not in stale_output.lower()
    assert "no legacy experiment is loaded" not in stale_output.lower()
    assert not re.search(r"(?:SPY|TLT)\s+lag_\d+", stale_output)
    assert all(len(cell.source.splitlines()) <= 35 for cell in code_cells)
    source = "\n".join(cell.source for cell in code_cells)
    assert "NotebookStudy.from_cached()" in source
    assert "paper.render_annual_expanding_results()" in source
    assert "paper.render_calendar_return_means()" in source
    assert "paper.render_weekday_seasonality()" not in source
    assert "paper.render_monthly_seasonality()" not in source
    assert "run_full_experiment(" not in source
    assert "EXPERIMENT_MODE" not in source
    assert "MLPRegressor" not in source and "def " not in source
    outputs = [output for cell in code_cells for output in cell.outputs]
    assert not [output for output in outputs if output.output_type == "error"]
    assert any("image/png" in output.get("data", {}) for output in outputs)
    assert any("text/html" in output.get("data", {}) for output in outputs)
    visible_figures = []
    for cell in code_cells:
        for index, output in enumerate(cell.outputs):
            if "image/png" not in output.get("data", {}):
                continue
            assert index + 1 < len(cell.outputs)
            caption_output = cell.outputs[index + 1]
            caption = caption_output.get("data", {}).get("text/markdown", "")
            assert caption_output.output_type == "display_data"
            assert "<div align=\"center\"><strong>Figure " in caption
            assert "</strong></div>\n\n" in caption
            visible_figures.append(caption)
    assert len(visible_figures) == 8
    assert [int(re.search(r"Figure (\d+):", caption).group(1)) for caption in visible_figures] == list(range(1, 9))
    assert "deepest plotted drawdown" in visible_figures[0]
    assert "highest annualized volatility" in visible_figures[1]
    assert "largest forward-return standard deviation" in visible_figures[3]
    assert "largest daily sample standard deviation" in visible_figures[4]
    assert "Pairwise sample counts can vary" in visible_figures[4]
    assert "highest for TLT–SHY" in visible_figures[6]
    assert "All five annual OOS R² values are below zero" in visible_figures[7]
    saved_streams = "\n".join("".join(out.get("text", [])) for cell in notebook.cells
                              for out in cell.get("outputs", []) if out.output_type == "stream")
    assert "FutureWarning" not in saved_streams
    assert "Daily simple return = 100 ×" not in saved_streams
    assert "UV_PROJECT_ENVIRONMENT=.venv-etf uv sync --python 3.14 --extra notebook" in markdown
    assert "helper modules from the project package in `src/etf_prices`" in markdown
    assert "25 XNYS-session simple returns" in markdown
    assert "rolling correlations use complete paired windows" in markdown
    assert "day of month" in markdown
    assert "calendar figure reports mean daily log returns" in markdown
    assert "mean daily log returns by weekday" in markdown
    assert "forward 25-XNYS-session compounded simple return" in markdown
    assert "seeded synthetic iid log-return simulation" not in markdown
    assert "This overlap theory describes additive iid log-return sums only" not in markdown
    target_cell = next(cell for cell in code_cells if cell.source == "paper.render_descriptive_statistics()")
    target_outputs_text = "\n".join(
        "".join(output.get("text", []))
        + output.get("data", {}).get("text/markdown", "")
        + output.get("data", {}).get("text/plain", "")
        for output in target_cell.outputs
    )
    assert "ACF panel" not in target_outputs_text
    assert "250,000 observations" not in target_outputs_text
    assert "Forward 25-Session Returns" in target_outputs_text
    assert "daily simple return in percent" in markdown
    assert "price-level dependence summaries are omitted" in markdown.lower()
    assert "KDE curves" in markdown
    assert "Group counts differ" in markdown
    adf_cell = (path.parents[1] / "src/etf_prices/notebook_sections.py").read_text()
    for field in ("effective_observations", "used_lag", "critical_values", "return_mean",
                  "return_std", "return_skewness", "return_excess_kurtosis"):
        assert field in adf_cell
    assert "price_stats" not in source
    assert "return_joint_analysis" in adf_cell
    assert "price_joint" not in source
    assert "plot_return_joint_matrix(self.returns)" in adf_cell
    assert "pd.plotting.scatter_matrix" not in adf_cell
    notebook_source = "\n".join(cell.source for cell in notebook.cells)
    assert "paper.render_daily_returns()" not in notebook_source
    assert "Observed return counts by weekday and ETF" not in notebook_source
    assert "Observed return counts by month" not in notebook_source
    assert "Observed return counts by weekday and ETF" not in "\n".join(
        str(output) for cell in code_cells for output in cell.outputs
    )
    assert "Observed return counts by month" not in "\n".join(
        str(output) for cell in code_cells for output in cell.outputs
    )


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


def test_adf_includes_return_distribution_statistics_even_when_adf_fails():
    values = np.array([-0.02, -0.01, 0.0, 0.01, 0.04])
    def failing_adf(*args, **kwargs):
        raise ValueError("short series")
    result = study.adf_diagnostics(pd.DataFrame({"SPY": values}), failing_adf).loc["SPY"]
    assert result["observation_count"] == len(values)
    assert result["return_mean"] == pytest.approx(values.mean())
    assert result["return_std"] == pytest.approx(values.std(ddof=1))
    assert result["return_skewness"] == pytest.approx(pd.Series(values).skew())
    assert result["return_excess_kurtosis"] == pytest.approx(pd.Series(values).kurt())
    assert result["outcome"] == "unavailable"


def test_adf_insight_summarizes_decisions_and_unavailable_rows():
    from etf_prices.notebook_sections import _adf_result_insight

    results = pd.DataFrame({
        "p_value": [0.01, 0.20, np.nan, 0.8],
        "significance_threshold": [0.05, 0.05, 0.05, 0.05],
        "outcome": ["reject_unit_root", "do_not_reject", "unavailable", "reject_unit_root"],
    }, index=["SPY", "TLT", "SHY", "GLD"])
    insight = _adf_result_insight(results)
    assert "unit-root null is rejected for SPY" in insight
    assert "not rejected for TLT" in insight
    assert "unavailable for SHY, GLD" in insight
    assert "not proof of general stationarity" in insight
    assert "0 of 1 ETFs" in _adf_result_insight(results.iloc[2:3].assign(outcome="unavailable"))


def test_adf_renderer_places_data_insight_after_table(monkeypatch):
    from etf_prices.notebook_sections import NotebookStudy
    from etf_prices import notebook_sections

    paper = object.__new__(NotebookStudy)
    paper.returns = pd.DataFrame({"SPY": [0.01, -0.02, 0.03]})
    results = pd.DataFrame({
        "observation_count": [3], "return_mean": [0.0], "return_std": [0.02],
        "return_skewness": [0.0], "return_excess_kurtosis": [0.0], "used_lag": [0],
        "effective_observations": [2], "regression": ["c"], "autolag": ["AIC"],
        "statistic": [-3.0], "p_value": [0.01], "critical_values": [{"5%": -2.8}],
        "significance_threshold": [0.05], "outcome": ["reject_unit_root"],
        "interpretation": ["evidence"], "error": [None],
    }, index=["SPY"])
    events = []
    monkeypatch.setattr(notebook_sections.study, "adf_diagnostics", lambda *_: results)
    monkeypatch.setattr(notebook_sections, "display", lambda value: events.append(value))
    paper.render_adf_diagnostics()
    assert len(events) == 2
    assert "unit-root null is rejected for SPY" in str(events[1].data)


def test_21_session_volatility_and_drawdown_plots_use_sample_history():
    dates = pd.date_range("2020-01-01", periods=25, freq="B")
    returns = pd.DataFrame({symbol: np.arange(25, dtype=float) / 1000 for symbol in study.SYMBOLS}, index=dates)
    volatility = study.rolling_return_volatility(returns, window=21)
    assert volatility.iloc[:20].isna().all().all()
    annualization = np.sqrt(252)
    assert volatility.iloc[20, 0] == pytest.approx(returns.iloc[:21, 0].std(ddof=1) * annualization)
    assert volatility.iloc[-1, 0] == pytest.approx(returns.iloc[-21:, 0].std(ddof=1) * annualization)
    assert study.rolling_return_volatility(returns, window=21).equals(volatility)

    prices = pd.DataFrame({symbol: [100.0, 110.0, 99.0, 121.0] + [120.0] * 21
                           for symbol in study.SYMBOLS}, index=pd.date_range("2020-01-01", periods=25, freq="B"))
    figures = study.plot_price_and_return_series(prices, returns)
    assert len(figures) == 1
    axes = figures[0].axes
    assert len(axes) == 15
    for index, symbol in enumerate(study.SYMBOLS):
        price_axis, drawdown_axis, return_axis = axes[3 * index:3 * index + 3]
        assert all(symbol in axis.get_ylabel() for axis in (price_axis, drawdown_axis, return_axis))
        assert price_axis.get_position().y0 > drawdown_axis.get_position().y0
        assert drawdown_axis.get_position().y0 > return_axis.get_position().y0
        assert price_axis.get_position().x0 == pytest.approx(drawdown_axis.get_position().x0)
        assert price_axis.get_shared_x_axes().joined(price_axis, drawdown_axis)
        assert price_axis.get_shared_x_axes().joined(price_axis, return_axis)
        np.testing.assert_allclose(return_axis.lines[0].get_ydata(), returns[symbol].to_numpy())
    assert axes[1].lines[0].get_ydata()[2] == pytest.approx(-0.1)
    for figure in figures:
        study.plt.close(figure)


def test_return_distribution_plot_uses_density_and_skips_degenerate_kde():
    dates = pd.date_range("2020-01-01", periods=40, freq="B")
    rng = np.random.default_rng(42)
    returns = pd.DataFrame({symbol: rng.normal(0, .01, len(dates)) for symbol in study.SYMBOLS}, index=dates)
    returns.iloc[0, 1] = np.inf
    returns.iloc[:, 2] = 0.0
    figures = study.plot_return_distributions(returns)
    assert len(figures) == 1
    axes = figures[0].axes
    assert len(axes) == len(study.SYMBOLS)
    figures[0].canvas.draw()
    for index, ax in enumerate(axes):
        assert ax.get_legend().get_window_extent().x0 >= ax.get_window_extent().x1
        if index:
            assert axes[index - 1].get_position().y0 > ax.get_position().y0
    assert len(axes[0].patches) == 100
    assert len(axes[0].lines[0].get_xdata()) == 1024
    assert all(patch.get_height() >= 0 for patch in axes[0].patches)
    assert axes[0].lines
    assert not axes[2].lines
    assert axes[2].patches
    finite_spy = pd.Series(returns["SPY"].to_numpy(dtype=float))
    legend_text = {text.get_text() for text in axes[0].get_legend().get_texts()}
    assert f"N: {len(finite_spy):.5g}" in legend_text
    assert f"Mean: {finite_spy.mean():.5g}" in legend_text
    assert f"Std (sample): {finite_spy.std(ddof=1):.5g}" in legend_text
    assert f"Skewness: {finite_spy.skew():.5g}" in legend_text
    assert f"Excess kurtosis: {finite_spy.kurt():.5g}" in legend_text
    assert "N: 39" in {text.get_text() for text in axes[1].get_legend().get_texts()}
    for figure in figures:
        study.plt.close(figure)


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
    spy_prices = prices["SPY"].to_numpy()
    first = observations.loc[observations.symbol == "SPY"].sort_values("origin_date").iloc[0]
    first_origin_index = dates.get_loc(pd.Timestamp(first.origin_date))
    for window in (1, 10, 25, 30):
        assert first[f"lag_{window}"] == pytest.approx(
            spy_prices[first_origin_index] / spy_prices[first_origin_index - window] - 1)
    assert first.target == pytest.approx(
        spy_prices[first_origin_index + study.HORIZON] / spy_prices[first_origin_index] - 1)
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
    result = study.sffs_select(folds, lag_columns=lags)
    assert result["feature_count"] == 3
    assert result["set_count"] >= 6 and result["fit_count"] == result["set_count"] * len(folds)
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
            row.update({f"lag_{lag}": float(lag) / 100 for lag in range(1, 31)})
            observations.append(row)
    observations = pd.DataFrame(observations)

    selection = {
        "fit_count": 1395, "set_count": 465, "selected_lags": [1],
        "selected_pooled_mse": 0.1, "selected_set_size": 1,
        "convergence_warning_fit_count": 0, "convergence_warnings": [],
        "feature_count": 30, "selection_method": "Sequential Forward Floating Selection (SFFS)",
        "best_pooled_mse_by_size": [0.1] * 30,
        "final_candidate_lags": [[lag] for lag in range(1, 31)],
        "steps": [{"stage": lag, "subset_size_after_forward": lag,
                   "forward_selected_added_lag": lag, "forward_selected_lags": list(range(1, lag + 1)),
                   "forward_selected_pooled_mse": 0.1, "conditional_exclusions": []}
                  for lag in range(1, 31)],
        "evaluations": [],
    }
    monkeypatch.setattr(study, "sffs_select", lambda folds, progress=None, **kwargs: selection)
    monkeypatch.setattr(study, "fit_mlp", lambda features, target: (ZeroPredictionModel(), []))
    study_context = {
        "mlp_data_dir": mlp_dir, "mlp_snapshot_report": snapshot_report,
        "mlp_snapshot": history, "version_dir": version_dir,
        "provenance": provenance, "eda_long": pd.DataFrame(eda_rows),
        "study_manifest": None,
    }
    report, predictions, result_dir = study.run_full_experiment(
        study_context, observations, {symbol: [] for symbol in symbols})
    assert report["selection_fit_count"] == 6975 and report["final_fit_count"] == 5
    assert report["selection_method"] == "Sequential Forward Floating Selection (SFFS)"
    assert len(predictions) == 10
    summary, path_table = study.selection_summary(report)
    assert summary.loc["SPY", "selected_lags"] == [1]
    assert len(path_table) == 150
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


def test_descriptive_captions_fall_back_when_windows_or_targets_are_unavailable(monkeypatch):
    from etf_prices.notebook_sections import NotebookStudy
    from etf_prices import notebook_sections

    sessions = pd.DatetimeIndex(xcals.get_calendar("XNYS").sessions_in_range("2020-01-02", "2020-01-15")).tz_localize(None)
    prices = pd.DataFrame({symbol: np.full(len(sessions), 100.0) for symbol in study.SYMBOLS}, index=sessions)
    paper = object.__new__(NotebookStudy)
    paper.prices = prices
    paper.returns = np.log(prices / prices.shift(1)).iloc[1:]
    rendered = []
    monkeypatch.setattr(notebook_sections, "display", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(paper, "_show_figures", lambda figures, captions: (
        rendered.extend(captions), [study.plt.close(fig) for fig in figures]), raising=False)

    paper.render_descriptive_statistics()
    rolling_description = rendered[2][1]
    target_description = rendered[3][1]
    assert "No complete 25-session volatility windows" in rolling_description
    assert "No finite 25-session SPY correlations" in rolling_description
    assert "No complete 25-session target distributions" in target_description


def test_dependence_caption_handles_constant_series_without_finite_correlations(monkeypatch):
    from etf_prices.notebook_sections import NotebookStudy
    from etf_prices import notebook_sections

    dates = pd.date_range("2020-01-01", periods=30, freq="B")
    paper = object.__new__(NotebookStudy)
    paper.returns = pd.DataFrame(0.0, index=dates, columns=study.SYMBOLS)
    captions = []
    monkeypatch.setattr(notebook_sections, "display", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(paper, "_show_figures", lambda figures, specs: (
        captions.extend(specs), [study.plt.close(fig) for fig in figures]), raising=False)
    paper.render_return_dependence()
    assert "No finite off-diagonal Pearson correlations" in captions[0][1]


def test_risk_growth_caption_handles_one_return_without_sample_volatility(monkeypatch):
    from etf_prices.notebook_sections import NotebookStudy
    from etf_prices import notebook_sections

    sessions = pd.DatetimeIndex(xcals.get_calendar("XNYS").sessions_in_range("2020-01-02", "2020-01-03")).tz_localize(None)
    prices = pd.DataFrame({symbol: [100.0, 101.0] for symbol in study.SYMBOLS}, index=sessions)
    paper = object.__new__(NotebookStudy)
    paper.prices = prices
    paper.returns = np.log(prices / prices.shift(1)).iloc[1:]
    captions = []
    monkeypatch.setattr(notebook_sections, "display", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(paper, "_show_figures", lambda figures, specs: (
        captions.extend(specs), [study.plt.close(fig) for fig in figures]), raising=False)
    paper.render_descriptive_statistics()
    assert "Annualized volatility is unavailable for all ETFs" in captions[1][1]


def test_normalized_price_caption_compares_only_the_latest_shared_valid_date():
    import matplotlib.pyplot as plt
    from etf_prices.notebook_sections import _normalized_price_plot_insight

    dates = pd.to_datetime(["2020-01-02", "2020-01-03", "2020-01-06"])
    figure, axes = plt.subplots(2, 1)
    for index, symbol in enumerate(study.SYMBOLS):
        values = np.array([100.0, 110.0 + index, 125.0 + index])
        if symbol == "SPY":
            values[-1] = np.nan
        axes[0].plot(dates, values, label=symbol)
        axes[1].plot(dates, np.array([0.0, -index, -2.0 * index]), label=symbol)
    caption = _normalized_price_plot_insight(figure, "2020-01-02")
    plt.close(figure)
    assert "latest shared valid close (2020-01-03)" in caption
    assert "final plotted session" not in caption
