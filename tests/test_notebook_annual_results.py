import hashlib
import json
import uuid
from pathlib import Path

import exchange_calendars as xcals
import numpy as np
import pandas as pd
import pytest

from etf_prices.notebook_sections import NotebookStudy, load_annual_parallel_oos
import etf_prices.notebook_sections as sections
from etf_prices.mlp.config import SYMBOLS

RUN_ID = "11111111-2222-4333-8444-555555555555"


def _hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def make_run(root):
    mlp = root / "data/mlp"
    run = mlp / "expanding-parallel-runs" / f"expanding-annual-parallel-{RUN_ID}"
    snap = mlp / "paired_snapshots" / "snapshot-1"
    (snap / "close").mkdir(parents=True)
    (snap / "ohlc").mkdir(parents=True)
    close_csv, ohlc_csv = snap / "close/historical_snapshot.csv", snap / "ohlc/ohlc_snapshot.csv"
    close_csv.write_text("date,symbol,adjusted_close\n", encoding="utf-8")
    ohlc_csv.write_text("date,symbol,open,high,low,close\n", encoding="utf-8")
    close_report = {"versioned_directory": "close", "requested_start": "2008-01-01", "requested_end": "2023-02-15"}
    ohlc_report = {"versioned_directory": "ohlc"}
    _write_json(snap / "snapshot_report.json", close_report)
    _write_json(snap / "ohlc_snapshot_report.json", ohlc_report)
    _write_json(snap / "paired_snapshot_report.json", {"snapshot_id": "snapshot-1"})
    snapshot_hashes = {
        "snapshot_report.json": _hash(snap / "snapshot_report.json"),
        "ohlc_snapshot_report.json": _hash(snap / "ohlc_snapshot_report.json"),
        "paired_snapshot_report.json": _hash(snap / "paired_snapshot_report.json"),
        "selected:historical_snapshot.csv": _hash(close_csv),
        "selected:ohlc_snapshot.csv": _hash(ohlc_csv),
    }
    snapshot = {"close_snapshot_id": "snapshot-1", "ohlc_snapshot_id": "snapshot-1",
                "close_sha256": snapshot_hashes["selected:historical_snapshot.csv"],
                "ohlc_sha256": snapshot_hashes["selected:ohlc_snapshot.csv"], "sha256_by_file": snapshot_hashes}
    sessions = pd.DatetimeIndex(xcals.get_calendar("XNYS").sessions_in_range("2018-01-01", "2023-02-15")).tz_localize(None).normalize()
    origins = sessions[(sessions >= pd.Timestamp("2018-01-01")) & (sessions <= pd.Timestamp("2022-12-30"))]
    states = {}
    for symbol in SYMBOLS:
        child_id = str(uuid.uuid5(uuid.UUID(RUN_ID), f"annual-expanding:{symbol}"))
        child_dir = run / "symbols" / symbol / f"child-{symbol}"
        child_dir.mkdir(parents=True)
        rows = []
        for origin in origins:
            index = sessions.get_loc(origin)
            rows.append({"symbol": symbol, "block": f"{origin.year}-01-01_to_{origin.year}-12-31",
                         "refit_date": f"{origin.year}-01-01", "origin_date": origin.strftime("%Y-%m-%d"),
                         "target_date": sessions[index + 25].strftime("%Y-%m-%d"),
                         "actual_target": .01, "predicted_target": .02})
        prediction = child_dir / "annual_block_predictions.csv"
        pd.DataFrame(rows).to_csv(prediction, index=False)
        child_report = {
            "schema": "annual-expanding-cv-results-v3", "run_id": child_id, "status": "complete",
            "data_mode": "exploratory_unverified", "point_in_time_validated": False,
            "snapshot_fingerprints": {"close_snapshot_id": "snapshot-1", "close_sha256": snapshot["close_sha256"], "ohlc_sha256": snapshot["ohlc_sha256"]},
            "artifacts": {"annual_block_predictions": "annual_block_predictions.csv"},
            "outer_window": {"coverage_by_symbol": {symbol: {"expected_origin_count": len(origins), "predicted_origin_count": len(origins), "missing_origin_count": 0}}},
            "symbols": {symbol: {"annual_block_evaluations": [{"block": f"{year}-01-01_to_{year}-12-31"} for year in range(2018, 2023)],
                                  "feature_aggregation": {"selected_features": ["lag_1"]}}},
        }
        _write_json(child_dir / "report.json", child_report)
        inv = {"annual_block_predictions.csv": _hash(prediction), "report.json": _hash(child_dir / "report.json")}
        states[symbol] = {"status": "complete", "run_id": child_id,
                          "report_path": str((child_dir / "report.json").relative_to(root)),
                          "report_sha256": inv["report.json"], "artifacts_sha256": inv}
    parent = {"schema": "annual-expanding-parallel-orchestrator-v1", "run_id": RUN_ID, "status": "complete",
              "symbols": list(SYMBOLS), "start": "2018-01-01", "end": "2022-12-30", "snapshot": snapshot,
              "symbols_state": states}
    _write_json(run / "orchestrator.json", parent)
    return run


def test_pinned_annual_run_loads_all_symbols_with_exact_mature_origins(tmp_path):
    make_run(tmp_path)
    result = load_annual_parallel_oos(tmp_path, run_id=RUN_ID)
    assert all(len(frame) == 1259 for frame in result["predictions"].values())
    assert result["predictions"]["SPY"].iloc[-1].target_date.strftime("%Y-%m-%d") == "2023-02-07"
    assert result["features"]["SPY"] == ["lag_1"]
    frame = result["predictions"]["SPY"]
    actual, predicted = frame.actual_target.to_numpy(), frame.predicted_target.to_numpy()
    assert np.mean(np.abs(actual - predicted)) * 100 == pytest.approx(1.0)
    assert np.sqrt(np.mean((actual - predicted) ** 2)) * 100 == pytest.approx(1.0)


def test_annual_loader_rejects_artifact_hash_tampering(tmp_path):
    run = make_run(tmp_path)
    report = json.loads((run / "orchestrator.json").read_text())
    state = report["symbols_state"]["SPY"]
    csv_path = tmp_path / state["report_path"].replace("report.json", "annual_block_predictions.csv")
    csv_path.write_text(csv_path.read_text() + "\n")
    with pytest.raises(ValueError, match="artifact hash mismatch"):
        load_annual_parallel_oos(tmp_path, run_id=RUN_ID)


def test_annual_loader_requires_prediction_hash_in_child_inventory(tmp_path):
    run = make_run(tmp_path)
    parent_path = run / "orchestrator.json"
    parent = json.loads(parent_path.read_text())
    parent["symbols_state"]["SPY"]["artifacts_sha256"].pop("annual_block_predictions.csv")
    _write_json(parent_path, parent)
    with pytest.raises(ValueError, match="inventory is incomplete"):
        load_annual_parallel_oos(tmp_path, run_id=RUN_ID)


def test_annual_loader_rejects_non_deterministic_child_identity(tmp_path):
    run = make_run(tmp_path)
    parent_path = run / "orchestrator.json"
    parent = json.loads(parent_path.read_text())
    parent["symbols_state"]["SPY"]["run_id"] = str(uuid.uuid4())
    _write_json(parent_path, parent)
    with pytest.raises(ValueError, match="Child run is not complete"):
        load_annual_parallel_oos(tmp_path, run_id=RUN_ID)


@pytest.mark.parametrize("mutation, message", [("duplicate", "origins"), ("target", "Target date"),
                                                ("refit", "Annual refit block")])
def test_annual_loader_rejects_duplicate_origins_and_wrong_maturity(tmp_path, mutation, message):
    run = make_run(tmp_path)
    parent_path = run / "orchestrator.json"
    parent = json.loads(parent_path.read_text())
    state = parent["symbols_state"]["SPY"]
    report_path = tmp_path / state["report_path"]
    csv_path = report_path.parent / "annual_block_predictions.csv"
    frame = pd.read_csv(csv_path)
    if mutation == "duplicate":
        frame.loc[1, "origin_date"] = frame.loc[0, "origin_date"]
    elif mutation == "target":
        frame.loc[0, "target_date"] = "2023-02-15"
    else:
        frame.loc[0, "refit_date"] = "2018-12-31"
    frame.to_csv(csv_path, index=False)
    state["artifacts_sha256"]["annual_block_predictions.csv"] = _hash(csv_path)
    _write_json(parent_path, parent)
    with pytest.raises(ValueError, match=message):
        load_annual_parallel_oos(tmp_path, run_id=RUN_ID)


def test_annual_result_renderer_metrics_match_exact_figure_rows(tmp_path, monkeypatch):
    make_run(tmp_path)
    paper = object.__new__(NotebookStudy)
    paper.root = tmp_path
    paper._annual_run_id = RUN_ID
    paper._figure_counter = 0
    paper._figure_numbers_by_title = {}
    displays, figures, captions = [], [], []
    monkeypatch.setattr(sections, "display", displays.append)
    def show(rendered, specs):
        figures.extend(rendered)
        captions.extend(specs)
    monkeypatch.setattr(paper, "_show_figures", show, raising=False)
    paper.render_annual_expanding_results()
    metrics = next(value for value in displays if isinstance(value, pd.DataFrame))
    assert len(figures) == len(captions) == 1
    assert metrics.loc["SPY", "N"] == 1259
    assert metrics.loc["SPY", "Annual OOS MAE (%)"] == pytest.approx(1.0)
    assert metrics.loc["SPY", "Annual OOS RMSE (%)"] == pytest.approx(1.0)
    plot_axes = [axis for axis in figures[0].axes if axis.lines]
    metric_axes = [axis for axis in figures[0].axes if axis.texts]
    assert len(plot_axes) == 5 and len(metric_axes) == 5
    assert all(len(axis.lines) == 2 for axis in plot_axes)
    assert all(np.allclose(axis.lines[0].get_ydata(), 1.0) for axis in plot_axes)
    assert all(np.allclose(axis.lines[1].get_ydata(), 2.0) for axis in plot_axes)
    assert all("Annual OOS metrics" in axis.texts[0].get_text() for axis in metric_axes)
    assert all("RMSE  1.00%" in axis.texts[0].get_text() for axis in metric_axes)
    assert all(figures[0].axes[0].get_shared_x_axes().joined(figures[0].axes[0], axis)
               for axis in plot_axes[1:])
    assert "not point-in-time validated" in captions[0][1]
    assert "not an independent validation" in captions[0][1]
    assert "not the final full-history fit" in captions[0][1]
    assert "All five annual OOS R² values are below zero" not in captions[0][1]
    for figure in figures:
        import matplotlib.pyplot as plt
        plt.close(figure)
