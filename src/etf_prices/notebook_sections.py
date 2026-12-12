"""Rendering and cached orchestration for the scientific ETF study notebook.

The notebook is intentionally a thin paper: its code cells only create this
session and call ``render_*`` methods. Cached execution never starts training
or downloads data. An active run may produce a separate run-scoped preview by
inference through already-fitted models.
"""

from __future__ import annotations

import json
import hashlib
import math
import os
from pathlib import Path
import hashlib
import tempfile
import uuid

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from IPython.display import Markdown, display

from . import study
from .mlp.config import SYMBOLS, HORIZON


def _read_stable_json(path):
    before = path.stat()
    content = path.read_bytes()
    after = path.stat()
    if (before.st_ino != after.st_ino or before.st_size != after.st_size
            or len(content) != after.st_size):
        raise ValueError(f"File changed during read: {path.name}")
    return json.loads(content)


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _atomic_write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def _atomic_write_csv(path, frame):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(fd)
    try:
        frame.to_csv(temporary, index=False)
        with open(temporary, "rb") as stream:
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def load_partial_spy_predictions(inputs, partial):
    """Use current run's already-fitted SPY artifacts to cache preview predictions.

    This performs inference only. It refuses completed/stale runs and verifies
    the active run identity, paired input hashes, selected columns, and model
    configuration before it writes a separate run-scoped preview artifact.
    Joblib uses pickle deserialization, so loading is restricted to regular
    model files in the exact local run staging directory. A timestamp check is
    only a sanity check; after one load, a run-scoped marker prevents future
    automatic model deserialization if the preview cache is lost or invalid.
    """
    model_load_state_path = None
    try:
        if partial.get("status") != "in_progress":
            return {"status": "unavailable", "reason": "No in-progress SFFS checkpoint is available."}
        selections = {item.get("mode"): item for item in partial.get("selections", [])
                      if item.get("symbol") == "SPY"}
        if not {"extended", "lag_only"} <= set(selections):
            return {"status": "unavailable", "reason": "Both completed SPY selections are required."}

        mlp_dir = Path(inputs["mlp_data_dir"]).resolve()
        status_path = mlp_dir / "extended_run_status.json"
        status = _read_stable_json(status_path)
        run_id = partial.get("run_id")
        fingerprint = partial.get("fingerprint")
        if (status.get("status") != "in_progress" or status.get("run_id") != run_id
                or status.get("run_fingerprint") != fingerprint):
            return {"status": "unavailable", "reason": "Active run identity changed since selection validation."}

        snapshot_dir, pair_report = study._paired_snapshot_directory(mlp_dir, status.get("snapshot_dir"))
        from .mlp import pipeline
        snapshot, close_report, ohlc_report, _ = pipeline._extended_snapshot_pair(
            snapshot_dir, study.trusted_point_in_time_keys(), allow_ohlc_fetch=False)
        close_path = (snapshot_dir / close_report["versioned_directory"] / "historical_snapshot.csv")
        ohlc_path = (snapshot_dir / ohlc_report["versioned_directory"] / "ohlc_snapshot.csv")
        fingerprints = {
            "close_snapshot_sha256": _sha256(close_path),
            "ohlc_snapshot_sha256": _sha256(ohlc_path),
            "close_snapshot_id": close_report["snapshot_id"],
            "ohlc_snapshot_id": ohlc_report["snapshot_id"],
        }
        if (fingerprints != status.get("input_fingerprints")
                or pair_report.get("close_sha256") != fingerprints["close_snapshot_sha256"]
                or pair_report.get("ohlc_sha256") != fingerprints["ohlc_snapshot_sha256"]
                or pair_report.get("close_snapshot_id") != fingerprints["close_snapshot_id"]
                or pair_report.get("ohlc_snapshot_id") != fingerprints["ohlc_snapshot_id"]):
            raise ValueError("Current paired snapshot hashes or IDs do not match the active SFFS run.")

        staging_candidates = list(mlp_dir.glob(f".extended-experiment-{run_id}-*"))
        if len(staging_candidates) != 1 or not staging_candidates[0].is_dir():
            raise FileNotFoundError("Current run's temporary model directory is unavailable or ambiguous.")
        staging = staging_candidates[0].resolve()
        if staging.parent != mlp_dir or not staging.name.startswith(f".extended-experiment-{run_id}-"):
            raise ValueError("Current run model directory is outside the expected staging location.")

        models_dir = staging / "models"
        if models_dir.resolve().parent != staging:
            raise ValueError("Current run's model directory resolves outside its staging directory.")
        model_paths = {mode: models_dir / f"SPY_{mode}.joblib"
                       for mode in ("extended", "lag_only")}
        if any(path.is_symlink() or path.resolve().parent != models_dir.resolve()
               for path in model_paths.values()):
            raise ValueError("Current run model files must be local regular artifacts inside its model directory.")
        started_at = pd.to_datetime(status.get("started_at_utc"), utc=True, errors="coerce")
        if pd.isna(started_at):
            raise ValueError("Active run has no valid start time for staging-model provenance.")
        if any(path.stat().st_mtime < started_at.timestamp() for path in model_paths.values()):
            raise ValueError("Staging model predates the active run; possible resumed-run artifact ambiguity.")
        model_hashes = {mode: _sha256(path) for mode, path in model_paths.items()}
        selected_features = {mode: list(selections[mode].get("features", []))
                             for mode in ("extended", "lag_only")}
        artifact_root = mlp_dir / "interim_predictions"
        artifact_dir = artifact_root / run_id
        if artifact_dir.resolve().parent != artifact_root.resolve():
            raise ValueError("SPY preview artifact path resolves outside the run-scoped cache directory.")
        prediction_path = artifact_dir / "spy_actual_vs_predicted.csv"
        manifest_path = artifact_dir / "manifest.json"
        model_load_state_path = artifact_dir / "model_load_state.json"
        cache_identity = {"run_id": run_id, "run_fingerprint": fingerprint,
                          "input_fingerprints": fingerprints, "model_sha256": model_hashes,
                          "selected_features": selected_features,
                          "data_mode": partial.get("data_mode")}
        if manifest_path.is_file() and prediction_path.is_file():
            manifest = _read_stable_json(manifest_path)
            if (manifest.get("status") == "preliminary_inference_only"
                    and manifest.get("source") == "already-fitted models from the current SFFS run"
                    and manifest.get("target_definition") == "forward 25-session compounded simple return (decimal)"
                    and all(manifest.get(key) == value for key, value in cache_identity.items())
                    and manifest.get("prediction_sha256") == _sha256(prediction_path)):
                cached = pd.read_csv(prediction_path, parse_dates=["origin_date", "target_date"])
                if (manifest.get("row_count") == len(cached) and not cached.empty
                        and set(cached.get("symbol", [])) == {"SPY"}
                        and set(cached.get("model", [])) == {"extended", "lag_only"}
                        and set(cached.get("split", [])) == {"test"}):
                    if not model_load_state_path.is_file():
                        _atomic_write_json(model_load_state_path, {
                            **cache_identity, "status": "preview-cache-validated",
                            "model_deserialization_trust": "local current-run cache and run-scoped model hashes",
                        })
                    return {"status": "available", "predictions": cached,
                            "manifest": manifest, "path": prediction_path}

        if model_load_state_path.exists():
            raise ValueError("The one-time model preview was already validated; refusing automatic model reload because its preview cache is unavailable or invalid.")

        # A run can finish and move its staging directory while this helper is
        # preparing data. Check again before loading those current-run models.
        current_status = _read_stable_json(status_path)
        if (current_status.get("status") != "in_progress"
                or current_status.get("run_id") != run_id
                or current_status.get("run_fingerprint") != fingerprint):
            return {"status": "unavailable", "reason": "Active run changed before preview inference."}

        _atomic_write_json(model_load_state_path, {
            **cache_identity, "status": "one-time-current-run-model-load-authorized",
            "model_deserialization_trust": "current local run-id staging files; run, input, feature and config checks passed",
        })

        import joblib
        models = {}
        run_config = current_status.get("configuration", {})
        for mode, path in model_paths.items():
            before = path.stat()
            model = joblib.load(path)
            after = path.stat()
            if (before.st_ino != after.st_ino or before.st_size != after.st_size
                    or before.st_mtime_ns != after.st_mtime_ns):
                raise ValueError(f"Current {mode} model changed while being loaded.")
            feature_names = list(getattr(model, "feature_names_in_", ()))
            if feature_names != selected_features[mode]:
                raise ValueError(f"Current {mode} model columns do not match the validated SFFS selection.")
            if not hasattr(model, "named_steps") or "mlp" not in model.named_steps:
                raise ValueError(f"Current {mode} model does not have the expected fitted MLP pipeline.")
            mlp = model.named_steps["mlp"]
            expected_params = {"hidden_layer_sizes": tuple(run_config.get("hidden_layer_sizes", ())),
                               "activation": run_config.get("activation"),
                               "solver": run_config.get("solver"),
                               "max_iter": run_config.get("max_iter"),
                               "early_stopping": run_config.get("early_stopping"),
                               "random_state": run_config.get("random_state"),
                               "tol": run_config.get("tol")}
            actual_params = mlp.get_params(deep=False)
            if any(actual_params.get(key) != value for key, value in expected_params.items()):
                raise ValueError(f"Current {mode} model configuration differs from the active run.")
            models[mode] = model

        from .mlp.dataset import make_observations
        observations, _ = make_observations(snapshot, include_features=True)
        test = observations.loc[(observations["symbol"] == "SPY")
                                & (observations["split"] == "test")].copy()
        if test.empty:
            return {"status": "unavailable", "reason": "No validated SPY held-out observations are available."}
        test = test.sort_values("origin_date")
        prediction_frames = []
        for mode, model in models.items():
            columns = selected_features[mode]
            if not set(columns) <= set(test.columns):
                raise ValueError(f"Current SPY test sample lacks selected {mode} features.")
            prediction = model.predict(test[columns])
            frame = test[["symbol", "split", "origin_date", "target_date", "target"]].copy()
            frame = frame.rename(columns={"target": "actual_target"})
            frame["predicted_target"] = prediction
            frame["model"] = mode
            if not all(math.isfinite(float(value)) for value in frame["predicted_target"]):
                raise ValueError(f"Current {mode} model produced non-finite preview predictions.")
            prediction_frames.append(frame)
        predictions = pd.concat(prediction_frames, ignore_index=True)
        final_status = _read_stable_json(status_path)
        if (final_status.get("status") != "in_progress"
                or final_status.get("run_id") != run_id
                or final_status.get("run_fingerprint") != fingerprint
                or any(_sha256(model_paths[mode]) != model_hashes[mode]
                       for mode in model_paths)):
            return {"status": "unavailable", "reason": "Current SFFS run or model artifacts changed during preview inference."}
        _atomic_write_csv(prediction_path, predictions)
        manifest = {**cache_identity, "status": "preliminary_inference_only",
                    "source": "already-fitted models from the current SFFS run",
                    "model_deserialization_trust": "local run-id staging model files only; code/config/input identity verified",
                    "target_definition": "forward 25-session compounded simple return (decimal)",
                    "row_count": int(len(predictions)),
                    "prediction_sha256": _sha256(prediction_path)}
        _atomic_write_json(manifest_path, manifest)
        return {"status": "available", "predictions": predictions,
                "manifest": manifest, "path": prediction_path}
    except Exception as exc:
        if model_load_state_path is not None and model_load_state_path.is_file():
            return {"status": "unavailable", "reason": (
                f"The one-time SPY preview could not be completed ({type(exc).__name__}: {exc}). "
                f"The safety marker remains at {model_load_state_path}; automatic model reload is blocked. "
                "Recovery: wait for the full SFFS run to publish its predictions, or independently verify "
                "the active run ID/fingerprint, paired snapshot hashes, selected features, model hashes, "
                "and configuration; only then remove this marker and rerun the preview."
            )}
        return {"status": "unavailable", "reason": f"Current-run SPY predictions withheld: {exc}"}


def _annual_safe_file(root, relative):
    root = Path(root).resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError(f"Artifact path is missing or escapes its run directory: {relative}")
    return path


def load_annual_parallel_oos(project_root, *, run_id):
    """Load only the pinned annual run after validating its provenance chain."""
    from .mlp.config import SYMBOLS
    import exchange_calendars as xcals

    root = Path(project_root).resolve()
    data_root = (root / "data/mlp").resolve()
    run_root = (data_root / "expanding-parallel-runs" /
                f"expanding-annual-parallel-{run_id}").resolve()
    if not run_root.is_relative_to(data_root):
        raise ValueError("Pinned run directory is outside the approved annual-run location")
    parent = _read_stable_json(_annual_safe_file(run_root, "orchestrator.json"))
    if (parent.get("schema") != "annual-expanding-parallel-orchestrator-v1"
            or parent.get("run_id") != run_id or parent.get("status") != "complete"
            or parent.get("symbols") != list(SYMBOLS)
            or parent.get("start") != "2018-01-01" or parent.get("end") != "2022-12-30"):
        raise ValueError("Pinned parent run identity, status, symbols, or window does not match")

    snapshot = parent.get("snapshot", {})
    snapshot_id = snapshot.get("close_snapshot_id")
    snapshot_archive = (data_root / "paired_snapshots").resolve()
    if not snapshot_id or snapshot.get("ohlc_snapshot_id") != snapshot_id:
        raise ValueError("Paired snapshot identity is absent or inconsistent")
    snapshot_root = (snapshot_archive / snapshot_id).resolve()
    if not snapshot_root.is_relative_to(snapshot_archive):
        raise ValueError("Snapshot path escapes the approved snapshot archive")
    snapshot_reports = {}
    for name, expected in snapshot.get("sha256_by_file", {}).items():
        if name.startswith("selected:"):
            filename = name.split(":", 1)[1]
            report_name = "snapshot_report.json" if filename == "historical_snapshot.csv" else "ohlc_snapshot_report.json"
            snap_report = snapshot_reports.get(report_name)
            if snap_report is None:
                report_path = _annual_safe_file(snapshot_root, report_name)
                snap_report = _read_stable_json(report_path)
                snapshot_reports[report_name] = snap_report
            rel_dir = snap_report.get("versioned_directory")
            rel = f"{rel_dir}/{filename}" if rel_dir else filename
            selected = _annual_safe_file(snapshot_root, rel)
        else:
            selected = _annual_safe_file(snapshot_root, name)
            if name.endswith(".json"):
                snapshot_reports[name] = _read_stable_json(selected)
        if _sha256(selected) != expected:
            raise ValueError(f"Snapshot provenance hash mismatch for {name}")
    if (snapshot.get("close_sha256") != snapshot.get("sha256_by_file", {}).get("selected:historical_snapshot.csv")
            or snapshot.get("ohlc_sha256") != snapshot.get("sha256_by_file", {}).get("selected:ohlc_snapshot.csv")):
        raise ValueError("Paired snapshot hashes are inconsistent")

    sessions = pd.DatetimeIndex(xcals.get_calendar("XNYS").sessions_in_range(
        "2018-01-01", "2023-02-15")).tz_localize(None).normalize()
    origins = sessions[(sessions >= pd.Timestamp("2018-01-01")) & (sessions <= pd.Timestamp("2022-12-30"))]
    expected_origins = origins.strftime("%Y-%m-%d").tolist()
    session_positions = {day.strftime("%Y-%m-%d"): i for i, day in enumerate(sessions)}
    predictions, features = {}, {}
    for symbol in SYMBOLS:
        state = parent.get("symbols_state", {}).get(symbol, {})
        expected_child_id = str(uuid.uuid5(uuid.UUID(run_id), f"annual-expanding:{symbol}"))
        if state.get("status") != "complete" or state.get("run_id") != expected_child_id:
            raise ValueError(f"Child run is not complete for {symbol}")
        report_path = _annual_safe_file(root, state.get("report_path", ""))
        child_root = report_path.parent.resolve()
        expected_child_root = (run_root / "symbols" / symbol).resolve()
        if not child_root.is_relative_to(expected_child_root):
            raise ValueError(f"Child report path escapes the assigned {symbol} directory")
        if _sha256(report_path) != state.get("report_sha256"):
            raise ValueError(f"Child report hash mismatch for {symbol}")
        child = _read_stable_json(report_path)
        fingerprints = child.get("snapshot_fingerprints", {})
        if (child.get("schema") != "annual-expanding-cv-results-v3"
                or child.get("run_id") != state["run_id"] or child.get("status") != "complete"
                or child.get("data_mode") != "exploratory_unverified"
                or child.get("point_in_time_validated") is not False
                or fingerprints.get("close_snapshot_id") != snapshot_id
                or fingerprints.get("close_sha256") != snapshot.get("close_sha256")
                or fingerprints.get("ohlc_sha256") != snapshot.get("ohlc_sha256")):
            raise ValueError(f"Child identity, snapshot, or exploratory provenance mismatch for {symbol}")
        inventory = state.get("artifacts_sha256", {})
        if (inventory.get("report.json") != state.get("report_sha256")
                or not inventory.get("annual_block_predictions.csv")):
            raise ValueError(f"Child artifact inventory is incomplete for {symbol}")
        for relative, expected_hash in inventory.items():
            artifact = _annual_safe_file(child_root, relative)
            if _sha256(artifact) != expected_hash:
                raise ValueError(f"Child artifact hash mismatch for {symbol}: {relative}")
        pred_name = child.get("artifacts", {}).get("annual_block_predictions")
        if pred_name != "annual_block_predictions.csv":
            raise ValueError(f"Unexpected annual prediction artifact for {symbol}")
        frame = pd.read_csv(_annual_safe_file(child_root, pred_name))
        required = {"symbol", "block", "refit_date", "origin_date", "target_date", "actual_target", "predicted_target"}
        if not required <= set(frame.columns) or len(frame) != len(expected_origins):
            raise ValueError(f"Prediction schema or coverage count mismatch for {symbol}")
        frame["origin_date"] = pd.to_datetime(frame["origin_date"], errors="coerce").dt.strftime("%Y-%m-%d")
        frame["target_date"] = pd.to_datetime(frame["target_date"], errors="coerce").dt.strftime("%Y-%m-%d")
        if (frame["symbol"].ne(symbol).any() or frame["origin_date"].isna().any()
                or frame["origin_date"].duplicated().any()
                or frame["origin_date"].tolist() != expected_origins):
            raise ValueError(f"Prediction origins contain missing, duplicate, reordered, or foreign rows for {symbol}")
        values = frame[["actual_target", "predicted_target"]].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"Non-finite prediction values for {symbol}")
        for row in frame.itertuples(index=False):
            pos = session_positions.get(row.origin_date)
            if pos is None or pos + HORIZON >= len(sessions) or sessions[pos + HORIZON].strftime("%Y-%m-%d") != row.target_date:
                raise ValueError(f"Target date is not the 25th following XNYS session for {symbol}")
            year = int(row.origin_date[:4])
            if (row.block != f"{year}-01-01_to_{year}-12-31"
                    or row.refit_date != f"{year}-01-01"):
                raise ValueError(f"Annual refit block does not match origin year for {symbol}")
        annual = child["symbols"][symbol].get("annual_block_evaluations", [])
        if len(annual) != 5 or {int(item["block"][:4]) for item in annual} != set(range(2018, 2023)):
            raise ValueError(f"Expected five unique annual refits for {symbol}")
        coverage = child.get("outer_window", {}).get("coverage_by_symbol", {}).get(symbol, {})
        if (coverage.get("expected_origin_count") != len(expected_origins)
                or coverage.get("predicted_origin_count") != len(frame)
                or coverage.get("missing_origin_count") != 0):
            raise ValueError(f"Reported origin coverage does not match prediction rows for {symbol}")
        frame["origin_date"] = pd.to_datetime(frame["origin_date"])
        frame["target_date"] = pd.to_datetime(frame["target_date"])
        features[symbol] = child["symbols"][symbol].get("feature_aggregation", {}).get("selected_features", [])
        predictions[symbol] = frame
    # Parent-level coverage is independently checked rather than inferred only
    # from the child reports.
    expected_coverage = parent.get("coverage_by_symbol", {})
    for symbol in SYMBOLS:
        summary = expected_coverage.get(symbol)
        if summary is None or summary.get("expected_origin_count") != len(expected_origins) or summary.get("predicted_origin_count") != len(expected_origins) or summary.get("missing_origin_count") != 0:
            # Some schema revisions nest coverage in a parent summary; the
            # child coverage was already checked above in that case.
            if expected_coverage:
                raise ValueError(f"Parent origin coverage mismatch for {symbol}")
    close_report = snapshot_reports.get("snapshot_report.json", {})
    return {"predictions": predictions, "features": features, "snapshot_id": snapshot_id,
            "snapshot_start": close_report.get("requested_start", close_report.get("start_date", "2008-01-01")),
            "snapshot_end": close_report.get("requested_end", close_report.get("end_date", "")), "run_id": run_id}


def _normalized_price_plot_insight(figure, start_date):
    """Summarize endpoints only at a genuinely shared last valid date."""
    by_symbol = {}
    if figure is not None and figure.axes:
        for line in figure.axes[0].lines:
            symbol = line.get_label()
            if symbol not in SYMBOLS:
                continue
            dates = pd.DatetimeIndex(pd.to_datetime(line.get_xdata(), errors="coerce")).normalize()
            values = np.asarray(line.get_ydata(), dtype=float)
            by_symbol[symbol] = {date: float(value) for date, value in zip(dates, values)
                                 if pd.notna(date) and np.isfinite(value)}
    shared_dates = set.intersection(*(set(by_symbol.get(symbol, {})) for symbol in SYMBOLS)) if all(
        symbol in by_symbol for symbol in SYMBOLS) else set()
    if shared_dates:
        endpoint = max(shared_dates)
        endpoints = {symbol: by_symbol[symbol][endpoint] for symbol in SYMBOLS}
        high, low = max(endpoints, key=endpoints.get), min(endpoints, key=endpoints.get)
        endpoint_text = (f"At the latest shared valid close ({endpoint.date()}), {high} has the highest "
                         f"normalized level ({endpoints[high]:.0f}) and {low} the lowest ({endpoints[low]:.0f}).")
    else:
        endpoint_text = "No shared valid endpoint is available for comparing normalized closing levels."
    drawdown_mins = {}
    if figure is not None and len(figure.axes) > 1:
        for line in figure.axes[1].lines:
            symbol = line.get_label()
            values = np.asarray(line.get_ydata(), dtype=float)
            values = values[np.isfinite(values)]
            if symbol in SYMBOLS and values.size:
                drawdown_mins[symbol] = float(values.min())
    drawdown_text = ""
    if drawdown_mins:
        deepest = min(drawdown_mins, key=drawdown_mins.get)
        drawdown_text = f" {deepest} has the deepest plotted drawdown ({drawdown_mins[deepest]:.0f}%)."
    return f"{endpoint_text}{drawdown_text} Prices are rebased to 100 at {start_date}."


def _adf_result_insight(results):
    """Summarize valid ADF decisions without turning missing tests into rejections."""
    if results is None or results.empty:
        return "No ADF outcomes are available for this sample."

    outcomes = results.get("outcome", pd.Series(index=results.index, dtype=object))
    p_values = pd.to_numeric(results.get("p_value", pd.Series(np.nan, index=results.index)), errors="coerce")
    thresholds = pd.to_numeric(results.get("significance_threshold", pd.Series(np.nan, index=results.index)), errors="coerce")
    valid = (outcomes.isin(["reject_unit_root", "do_not_reject"])
             & np.isfinite(p_values) & p_values.between(0, 1)
             & np.isfinite(thresholds) & thresholds.between(0, 1))
    # Keep the summary consistent with the displayed p-values and thresholds;
    # malformed or internally inconsistent rows are treated as unavailable.
    consistent = (((outcomes == "reject_unit_root") & (p_values < thresholds))
                  | ((outcomes == "do_not_reject") & (p_values >= thresholds)))
    valid &= consistent
    rejected = [str(symbol) for symbol in results.index[valid & outcomes.eq("reject_unit_root")]]
    not_rejected = [str(symbol) for symbol in results.index[valid & outcomes.eq("do_not_reject")]]
    unavailable = [str(symbol) for symbol in results.index[~valid]]
    if not valid.any():
        return f"No valid ADF outcomes are available (0 of {len(results)} ETFs); see the table for details."

    valid_thresholds = np.unique(thresholds[valid].to_numpy(dtype=float))
    if len(valid_thresholds) == 1:
        threshold_text = f"{valid_thresholds[0]:.0%}"
        lead = f"At the reported {threshold_text} threshold"
    else:
        lead = "At their reported thresholds"
    clauses = []
    if rejected:
        clauses.append(f"the unit-root null is rejected for {', '.join(rejected)}")
    if not_rejected:
        clauses.append(f"not rejected for {', '.join(not_rejected)}")
    if unavailable:
        clauses.append(f"unavailable for {', '.join(unavailable)}")
    return (f"{lead}, " + "; ".join(clauses) +
            ". Rejection is evidence against this null under the stated test, not proof of general stationarity.")


class NotebookStudy:
    """Cached data and paper-section renderers for ``etf_study.ipynb``."""

    def __init__(self, inputs, *, start_dir=None):
        self.inputs = inputs
        self._figure_counter = 0
        self._figure_numbers_by_title = {}
        self.prices = inputs["prices"]
        self.returns = inputs["returns"]
        self.root = Path(start_dir or inputs["root"])
        self.experiment = None
        self.partial = None
        self.partial_predictions = None
        self.predictions = None
        self.result_directory = None
        self.experiment_snapshot = None
        self.experiment_snapshot_report = None
        self.report_error = None
        data_dir = Path(inputs["mlp_data_dir"])
        active_path = data_dir / "extended_run_status.json"
        active = False
        if active_path.is_file():
            try:
                active = json.loads(active_path.read_text(encoding="utf-8")).get("status") == "in_progress"
            except (OSError, ValueError, json.JSONDecodeError):
                self.report_error = "The active-run status file could not be read; saved results are withheld."

        if active:
            self.partial = study.load_partial_extended_selections(inputs)
            self.partial_predictions = load_partial_spy_predictions(inputs, self.partial)
        elif self.report_error is None:
            report_path = data_dir / "extended_experiment_report.json"
            if report_path.is_file():
                try:
                    pointer = json.loads(report_path.read_text(encoding="utf-8"))
                    if pointer.get("status") == "complete":
                        self.experiment, self.predictions, self.result_directory = study.load_saved_experiment(
                            inputs, extended=True)
                        self.experiment_snapshot, self.experiment_snapshot_report = self._load_experiment_snapshot()
                    else:
                        self.report_error = "The saved extended SFFS report is not complete."
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    self.experiment = None
                    self.predictions = None
                    self.result_directory = None
                    self.experiment_snapshot = None
                    self.experiment_snapshot_report = None
                    self.report_error = f"The saved extended SFFS report failed validation: {exc}"
            else:
                self.report_error = "No completed extended SFFS report is available."

    @classmethod
    def from_cached(cls, start_dir=None):
        """Load validated cached input panels only; never fetch or fit models."""
        inputs = study.load_study_inputs(full_rerun=False, start_dir=start_dir)
        return cls(inputs, start_dir=start_dir)

    def _load_experiment_snapshot(self):
        """Read the exact validated close snapshot named by the extended report."""
        from .mlp.snapshot import load_snapshot

        mlp_data_dir = Path(self.inputs["mlp_data_dir"]).resolve()
        snapshot_ref = self.experiment.get("snapshot_dir")
        if snapshot_ref:
            resolved = Path(snapshot_ref)
            if not resolved.is_absolute():
                resolved = mlp_data_dir / resolved
            if "paired_snapshots" in resolved.parts:
                snapshot_dir, pair = study._paired_snapshot_directory(mlp_data_dir, snapshot_ref)
                fingerprints = self.experiment.get("input_fingerprints", {})
                if (pair.get("close_sha256") != fingerprints.get("close_snapshot_sha256")
                        or pair.get("ohlc_sha256") != fingerprints.get("ohlc_snapshot_sha256")):
                    raise ValueError("Extended report hashes do not match its paired snapshot provenance.")
            elif resolved.resolve() == mlp_data_dir:
                snapshot_dir = mlp_data_dir
            else:
                raise ValueError("Extended report points outside the approved snapshot locations.")
        else:
            snapshot_dir = mlp_data_dir
        require_pit = self.experiment.get("data_mode") == "verified_point_in_time"
        snapshot, report = load_snapshot(
            snapshot_dir, require_point_in_time=require_pit,
            trusted_public_keys=study.trusted_point_in_time_keys() if require_pit else None)
        fingerprints = self.experiment.get("input_fingerprints", {})
        if (fingerprints.get("close_snapshot_id") != report.get("snapshot_id")
                or fingerprints.get("close_snapshot_sha256") != report.get("snapshot_sha256")):
            raise ValueError("Extended report does not match the loaded close snapshot.")
        return study.wide_prices(snapshot), report

    def _show_figures(self, figures, captions):
        figures = list(figures)
        captions = list(captions)
        if len(figures) != len(captions):
            raise ValueError("Every rendered figure must have exactly one caption specification")
        if not hasattr(self, "_figure_counter"):
            self._figure_counter = 0
        if not hasattr(self, "_figure_numbers_by_title"):
            self._figure_numbers_by_title = {}
        for figure, (title, description) in zip(figures, captions):
            # Notebook cells are often re-executed individually. Reuse the
            # assigned number for a figure title so rerunning a cell does not
            # shift the numbering of figures rendered later in the notebook.
            if title not in self._figure_numbers_by_title:
                self._figure_counter += 1
                self._figure_numbers_by_title[title] = self._figure_counter
            number = self._figure_numbers_by_title[title]
            display(figure)
            display(Markdown(
                f"<div align=\"center\"><strong>Figure {number}: {title}</strong></div>\n\n"
                f"{description}"))
            plt.close(figure)

    @staticmethod
    def _render_feature_table(rows):
        """Render feature IDs as untruncated Markdown cell content."""
        lines = ["| ETF | Extended SFFS features | Lag-only features |",
                 "| --- | --- | --- |"]
        for symbol, extended, lag_only in rows:
            escape = lambda values: ", ".join(str(value).replace("|", "\\|") for value in values)
            lines.append(f"| {symbol} | {escape(extended)} | {escape(lag_only)} |")
        display(Markdown("\n".join(lines)))

    @staticmethod
    def _plot_partial_validation(selections, symbol):
        """Plot cached purged-fold MSE only; interim checkpoints have no test metrics."""
        figure, axis = plt.subplots(figsize=(8, 4.5))
        plotted = False
        ticks = set()
        for row in selections:
            if row.get("symbol") != symbol:
                continue
            values = []
            for value in row.get("fold_validation_mse", []):
                try:
                    numeric = float(value)
                except (TypeError, ValueError):
                    numeric = math.nan
                values.append(numeric if math.isfinite(numeric) and numeric >= 0 else math.nan)
            if values and any(math.isfinite(value) for value in values):
                folds = range(1, len(values) + 1)
                ticks.update(folds)
                mode = row["mode"]
                color = study.FORECAST_COLORS.get(mode, study._NEUTRAL)
                axis.plot(folds, values, marker="o", color=color,
                          label=f"{mode} fold MSE")
                try:
                    pooled = float(row["pooled_validation_mse"])
                except (KeyError, TypeError, ValueError):
                    pooled = math.nan
                if math.isfinite(pooled) and pooled >= 0:
                    axis.axhline(pooled, color=color, linestyle="--", alpha=0.7,
                                 label=f"{mode} pooled MSE")
                plotted = True
        if not plotted:
            plt.close(figure)
            return None
        axis.set(title=f"{symbol}: Validation MSE",
                 xlabel="Purged expanding validation fold",
                 ylabel="MSE (squared decimal simple return; lower is better)")
        axis.set_xticks(sorted(ticks))
        axis.grid(axis="y", alpha=0.25)
        axis.legend(title="Model mode (color)", frameon=False)
        figure.tight_layout()
        return figure

    @staticmethod
    def _plot_partial_actual_vs_predicted(predictions):
        """Plot preliminary test targets against predictions from current-run models."""
        required = {"origin_date", "actual_target", "predicted_target", "model"}
        if predictions.empty or not required.issubset(predictions.columns):
            return None
        data = predictions.copy()
        for column in ("actual_target", "predicted_target"):
            data[column] = pd.to_numeric(data[column], errors="coerce")
        data["origin_date"] = pd.to_datetime(data["origin_date"], errors="coerce")
        data = data.dropna(subset=["origin_date", "actual_target", "predicted_target"])
        if data.empty:
            return None
        figure, axis = plt.subplots(figsize=(11, 5))
        actual = data.drop_duplicates("origin_date").sort_values("origin_date")
        axis.plot(actual["origin_date"], actual["actual_target"] * 100,
                  color=study.FORECAST_COLORS["actual"], linewidth=1.5, label="Actual")
        labels = {"extended": "Extended SFFS prediction", "lag_only": "Lag-only prediction"}
        for mode, group in data.groupby("model", sort=True):
            group = group.sort_values("origin_date")
            axis.plot(group["origin_date"], group["predicted_target"] * 100,
                      color=study.FORECAST_COLORS.get(mode, study.FORECAST_COLORS["extended"]),
                      linewidth=1, alpha=0.85, label=labels.get(mode, str(mode)))
        axis.axhline(0, color=study.FORECAST_COLORS["baseline"], linewidth=0.8, alpha=0.6)
        axis.set(title="SPY: Actual and Predicted Returns",
                 xlabel="Forecast origin", ylabel="25-session compounded return (%)")
        axis.grid(axis="y", alpha=0.25)
        axis.legend(frameon=False, ncol=3)
        figure.autofmt_xdate()
        figure.tight_layout()
        return figure

    def render_initialization(self):
        mode = "completed extended experiment" if self.experiment else (
            "saved extended SFFS checkpoint (last saved status: in_progress; process liveness is not verified)"
            if self.partial and self.partial.get("status") == "in_progress"
            else "descriptive analysis only")
        print("Cached execution: no downloads or model fits are performed.")
        print(f"Forecast results source: {mode}.")
        print(f"Descriptive observations: {len(self.prices)} price sessions; {len(self.returns)} return sessions.")

    def render_data_availability(self):
        """Show cached notebook-input coverage before return summaries and plots."""
        report = self.inputs.get("mlp_snapshot_report", {})
        print("This plot describes the notebook's cached historical input snapshot; it may differ from the snapshot used by an active extended SFFS run.")
        print(f"Snapshot ID: {report.get('snapshot_id', 'unknown')}; interval: {report.get('start_date', 'unknown')} to {report.get('end_date', 'unknown')}.")
        print("Availability uses expected XNYS sessions; missing sessions mean no valid close in this snapshot, not an inferred listing date.")
        summary, figure = study.plot_data_availability(self.inputs["mlp_snapshot"], report)
        display(summary)
        self._show_figures([figure], [("Historical data availability by ETF",
            "Colored segments identify instruments and show valid adjusted-close records on expected XNYS sessions. Red markers indicate missing valid records; hatched regions are before the first observation and do not infer listing dates." )])

    def render_descriptive_statistics(self):
        summary = study.summary_statistics(self.returns)
        print("Daily log returns (dimensionless): count, mean, median, sample standard deviation, min, 5th/95th percentiles and max")
        display(summary.round(6))
        metadata, figure = study.plot_normalized_price_and_drawdowns(self.prices)
        print(f"Normalized price comparison uses common first valid XNYS session {metadata['common_start_date']}; each ETF is set to 100 on that date.")
        price_insight = _normalized_price_plot_insight(figure, metadata["common_start_date"])
        self._show_figures([figure], [("Normalized adjusted closes and drawdowns", price_insight)])
        risk_metadata, figure = study.plot_return_distribution_risk_growth(self.prices)
        print(f"Risk–growth comparison uses common endpoints {risk_metadata['common_start_date']} to {risk_metadata['common_end_date']} ({risk_metadata['elapsed_calendar_days']} elapsed calendar days).")
        print("Daily simple returns use adjacent adjusted closes without filling; annualized volatility uses sample SD × √252, and CAGR uses common endpoints and elapsed calendar time.")
        print("Internal price gaps remain missing; daily-return counts may differ by ETF.")
        display(risk_metadata["summary"].round(3))
        risk = risk_metadata["summary"]
        valid_risk_vol = risk["Annualized volatility (%)"].dropna()
        if valid_risk_vol.empty:
            volatility_summary = "Annualized volatility is unavailable for all ETFs in this short sample."
        else:
            highest_vol, lowest_vol = valid_risk_vol.idxmax(), valid_risk_vol.idxmin()
            volatility_summary = (f"{highest_vol} has the highest annualized volatility "
                                  f"({valid_risk_vol[highest_vol]:.1f}%) and {lowest_vol} the lowest "
                                  f"({valid_risk_vol[lowest_vol]:.1f}%).")
        cagr = risk["CAGR (%)"]
        negative_cagr = ", ".join(cagr.index[cagr < 0]) or "none"
        self._show_figures([figure], [("Daily simple-return distributions and risk–growth profile",
            f"From {risk_metadata['common_start_date']} to {risk_metadata['common_end_date']}, {volatility_summary} Negative endpoint-based CAGR: {negative_cagr}. Metrics are in percent." )])
        rolling_metadata, figure = study.plot_rolling_volatility_and_spy_correlations(self.prices)
        print(f"Rolling panels: {rolling_metadata['volatility_window_sessions']} XNYS-session annualized volatility and {rolling_metadata['correlation_window_sessions']}-session Pearson correlation with SPY.")
        print("Both use unfilled daily simple returns; incomplete volatility and paired-correlation windows remain unavailable.")
        volatility = rolling_metadata["annualized_volatility"]
        correlations = rolling_metadata["spy_correlations"].stack().dropna()
        valid_volatility = volatility.stack().dropna()
        if valid_volatility.empty:
            volatility_insight = "No complete 25-session volatility windows are available for this sample."
        else:
            peak_date, peak_symbol = valid_volatility.idxmax()
            volatility_insight = (f"The highest 25-session annualized volatility is "
                                  f"{valid_volatility.loc[(peak_date, peak_symbol)]:.1f}% for {peak_symbol} "
                                  f"on {peak_date.date()}.")
        if correlations.empty:
            corr_insight = "No finite 25-session SPY correlations are available for this sample."
        else:
            corr_min_pair, corr_max_pair = correlations.idxmin(), correlations.idxmax()
            corr_insight = (f"Rolling SPY correlations range from {correlations.min():.2f} ({corr_min_pair[1]}) "
                            f"to {correlations.max():.2f} ({corr_max_pair[1]}).")
        rolling_insight = f"{volatility_insight} {corr_insight}"
        self._show_figures([figure], [("Rolling volatility and SPY correlations",
            f"{rolling_insight} Correlation is dimensionless; incomplete windows are omitted." )])
        target_metadata, figure = study.plot_forward_target_returns(self.prices)
        target_counts = ", ".join(
            f"{symbol}: {entry['valid_target_count']} targets ({entry['first_valid_origin']} to {entry['last_valid_origin']})"
            for symbol, entry in target_metadata["target_summary_by_symbol"].items())
        print(f"Observed forward 25-XNYS-session compounded simple returns; cached price period {target_metadata['target_origin_start']} to {target_metadata['target_origin_end']}; {target_counts}. Descriptive outcomes, not model inputs.")
        print("No missing prices are filled; each target needs every close from origin through the 25-session target. The final 25 XNYS origins have no future target in this cached sample and are omitted.")
        target_std = target_metadata["target_simple_returns"].std(axis=0, ddof=1)
        valid_target_std = target_std.dropna()
        if valid_target_std.empty:
            target_insight = "No complete 25-session target distributions are available in this sample."
        else:
            widest, narrowest = valid_target_std.idxmax(), valid_target_std.idxmin()
            target_insight = (f"{widest} has the largest forward-return standard deviation "
                              f"({valid_target_std[widest] * 100:.1f}%) and {narrowest} the smallest "
                              f"({valid_target_std[narrowest] * 100:.1f}%).")
        target_period = f"Cached price period {target_metadata['target_origin_start']} to {target_metadata['target_origin_end']}"
        self._show_figures([figure], [("Forward 25-Session Returns",
            f"{target_period}; valid origin ranges and counts are listed above. {target_insight} Incomplete 25-session paths are excluded without imputation." )])

    def render_distributions(self):
        summary, figure = study.plot_return_joint_matrix(self.returns)
        print("Statistics directly above each diagonal density panel report finite daily log-return counts and marginal moments; return moments are in percent except skewness and excess kurtosis.")
        valid_sd = summary["sample_std"].dropna()
        if valid_sd.empty:
            dispersion_insight = "Marginal sample standard deviations are unavailable for this sample."
        else:
            highest_sd, lowest_sd = valid_sd.idxmax(), valid_sd.idxmin()
            dispersion_insight = (f"{highest_sd} has the largest daily sample standard deviation "
                                  f"({valid_sd[highest_sd]:.2f}%) and {lowest_sd} the smallest "
                                  f"({valid_sd[lowest_sd]:.3f}%).")
        pair_counts = []
        numeric_returns = self.returns.reindex(columns=list(SYMBOLS)).apply(pd.to_numeric, errors="coerce")
        for left, symbol in enumerate(SYMBOLS):
            for other in SYMBOLS[left + 1:]:
                pair_counts.append(int(np.isfinite(numeric_returns[[symbol, other]].to_numpy(dtype=float)).all(axis=1).sum()))
        if pair_counts and min(pair_counts) == max(pair_counts):
            pair_count_note = (f"Pairwise sample counts can vary with missing returns; all pairs in this sample "
                               f"use {pair_counts[0]:,} aligned finite observations.")
        elif pair_counts:
            pair_count_note = f"Pairwise sample counts range from {min(pair_counts):,} to {max(pair_counts):,}."
        else:
            pair_count_note = "No off-diagonal pairs are available."
        self._show_figures([figure], [(
            "Daily log-return distributions and pairwise relationships",
            f"{dispersion_insight} {pair_count_note} Marginal moments are descriptive." )])

    def render_monthly_seasonality(self):
        self.render_calendar_return_means()

    def render_calendar_return_means(self):
        metadata, figure = study.plot_calendar_return_means(self.returns)
        print("Calendar means use only observed finite daily log-return rows and are shown in percent; missing dates and empty groups are not filled with zero. Empty groups have no bar.")
        print(f"Observed return dates: {metadata['observed_date_start']} to {metadata['observed_date_end']}. Group sizes vary by ETF and calendar category; results are descriptive, not evidence of seasonal recurrence.")
        display(metadata["sample_summary"])
        means = metadata["group_means_percent"]["day_of_month"]
        finite_means = means.stack().dropna()
        if finite_means.empty:
            calendar_insight = "No finite grouped means are available for this sample."
        else:
            peak_day, peak_symbol = finite_means.abs().idxmax()
            calendar_insight = (f"The largest absolute grouped mean occurs for {peak_symbol} on day {peak_day}.")
        self._show_figures([figure], [("Mean daily log returns by calendar grouping",
            f"{calendar_insight} This sample grouping is descriptive; it does not establish seasonality.")])

    def render_weekday_seasonality(self):
        self.render_calendar_return_means()

    def render_daily_returns(self):
        print("Observed daily log returns by trading date and ETF")
        self._show_figures([study.daily_return_analysis(self.returns)], [(
            "Observed daily log returns by ETF",
            "Bars show observed daily log returns (dimensionless) on their trading dates. Missing return rows remain absent; this is a descriptive time series, not a forecast.")])

    def render_adf_diagnostics(self):
        results = study.adf_diagnostics(self.returns)
        display(results[["observation_count", "return_mean", "return_std", "return_skewness",
                         "return_excess_kurtosis", "used_lag", "effective_observations", "regression",
                         "autolag", "statistic", "p_value", "critical_values",
                         "significance_threshold", "outcome", "interpretation", "error"]])
        display(Markdown(_adf_result_insight(results)))

    def render_return_dependence(self):
        result, figures, insights = study.return_joint_analysis(self.returns)
        print(f"Complete aligned rows: {result['observation_count']}; pairwise estimates use finite aligned returns.")
        print("Daily log-return covariance (squared-return units)")
        display(result["covariance"].round(8))
        for insight in insights:
            display(Markdown(insight))
        pearson_upper = result["correlation"].where(
            np.triu(np.ones(result["correlation"].shape, dtype=bool), k=1)).stack().dropna()
        if pearson_upper.empty:
            correlation_insight = "No finite off-diagonal Pearson correlations are available for this sample."
        else:
            max_pair, min_pair = pearson_upper.idxmax(), pearson_upper.idxmin()
            correlation_insight = (f"Pearson correlation is highest for {max_pair[0]}–{max_pair[1]} "
                                   f"({pearson_upper[max_pair]:.2f}) and lowest for {min_pair[0]}–{min_pair[1]} "
                                   f"({pearson_upper[min_pair]:.2f}).")
        self._show_figures(figures, [
            ("Pearson and Spearman correlations of daily log returns",
             f"{correlation_insight} Correlations are dimensionless; covariance above is in squared log-return units.")])

    def render_forecast_design(self):
        source = self.inputs["provenance"].get("source", "saved descriptive snapshot")
        print(f"Descriptive data source: {source}.")
        print("Forecast target: forward 25-session compounded simple return (decimal); lag_1–lag_30 are trailing 1–30-session compounded simple returns ending at the forecast origin.")
        if self.experiment:
            report = self.experiment
            qualifier = "point-in-time verified" if report.get("data_mode") == "verified_point_in_time" else "exploratory; not point-in-time validated"
            print(f"Validated completed extended run {report['run_id']} ({qualifier}).")
        elif self.partial and self.partial.get("status") == "in_progress":
            print(f"Last saved status: in_progress; process liveness is not verified. Run {self.partial.get('run_id')} ({self.partial.get('data_mode', 'exploratory')}).")
            print("Interim rows below are validation-only; final held-out metrics are not available until the run completes.")
        else:
            print(f"Final extended-run metrics are not available. {self.report_error or ''}")

    def render_annual_expanding_results(self):
        """Render the single explicitly pinned, hash-validated annual run.

        This path reads reports and CSVs only. It never loads serialized models,
        starts a fit, or falls back to another experiment.
        """
        run_id = getattr(self, "_annual_run_id", "10f9058a-5e1b-4447-947d-96065e565c2d")
        try:
            data = load_annual_parallel_oos(self.root, run_id=run_id)
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
            print(f"Pinned annual expanding run {run_id} is unavailable: {exc}")
            return
        print(f"Validated annual expanding run {run_id}; parent and all five instrument runs are complete.")
        print(f"Paired snapshot {data['snapshot_id']}: {data['snapshot_start']} to {data['snapshot_end']}. Yahoo availability dates are unverified; results are exploratory.")
        print("The plots show five annual OOS refits, not the separate final full-history fit. Targets overlap, and these OOS scores informed retrospective feature aggregation.")
        summary = []
        for symbol in SYMBOLS:
            frame = data["predictions"][symbol]
            actual = frame["actual_target"].to_numpy(dtype=float)
            predicted = frame["predicted_target"].to_numpy(dtype=float)
            summary.append({
                "ETF": symbol,
                "N": len(frame),
                "Annual OOS MAE (%)": float(np.mean(np.abs(actual - predicted)) * 100),
                "Annual OOS RMSE (%)": float(np.sqrt(np.mean((actual - predicted) ** 2)) * 100),
                "Annual OOS R²": float(1 - np.sum((actual - predicted) ** 2) /
                            np.sum((actual - actual.mean()) ** 2)) if np.var(actual) > 0 else np.nan,
                "Final aggregated features": ", ".join(data["features"][symbol]) or "(none)",
            })
        summary_frame = pd.DataFrame(summary).set_index("ETF")
        valid_r2 = summary_frame["Annual OOS R²"].dropna()
        all_negative_r2 = len(valid_r2) == len(SYMBOLS) and bool((valid_r2 < 0).all())
        print("Annual OOS metrics use the exact plotted rows; they do not measure the final full-history fit. RMSE and MAE are in percentage points of compounded simple return.")
        display(summary_frame)
        figure = plt.figure(figsize=(13, 12), constrained_layout=True)
        grid = figure.add_gridspec(len(SYMBOLS), 2, width_ratios=(8.6, 1.7),
                                   hspace=0.12, wspace=0.04)
        axes, metric_axes = [], []
        for index, symbol in enumerate(SYMBOLS):
            frame = data["predictions"][symbol]
            axis = figure.add_subplot(grid[index, 0], sharex=axes[0] if axes else None)
            metric_axis = figure.add_subplot(grid[index, 1])
            axes.append(axis)
            metric_axes.append(metric_axis)
            color = study.etf_color(symbol)
            axis.plot(frame["origin_date"], frame["actual_target"] * 100, color=color,
                      linewidth=1.0, alpha=.72, label="Actual")
            axis.plot(frame["origin_date"], frame["predicted_target"] * 100, color=color,
                      linewidth=1.15, linestyle="--", label="Annual walk-forward prediction")
            axis.set_ylabel(f"{symbol}\nReturn (%)")
            if index == 0:
                axis.legend(loc="upper left", frameon=True, ncol=2)
            if index < len(SYMBOLS) - 1:
                axis.tick_params(axis="x", labelbottom=False)
            else:
                axis.set_xlabel("Forecast origin")
            axis.xaxis.set_major_locator(mdates.YearLocator())
            axis.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
            actual = frame["actual_target"].to_numpy(dtype=float)
            predicted = frame["predicted_target"].to_numpy(dtype=float)
            residual_sum = float(np.sum((actual - predicted) ** 2))
            total_sum = float(np.sum((actual - actual.mean()) ** 2))
            r_squared = 1 - residual_sum / total_sum if total_sum > 0 else np.nan
            rmse_decimal = float(np.sqrt(np.mean((actual - predicted) ** 2)))
            r2_label = f"{r_squared:.3f}" if np.isfinite(r_squared) else "n/a (constant actual)"
            metric_axis.set_axis_off()
            metric_axis.text(.04, .5,
                f"Annual OOS metrics\nR²  {r2_label}\nRMSE  {rmse_decimal * 100:.2f}%\n({rmse_decimal:.4f} decimal)",
                transform=metric_axis.transAxes, ha="left", va="center", fontsize=9,
                color="#243447", bbox={"boxstyle": "round,pad=0.5", "facecolor": "#F5F7FA",
                                       "edgecolor": "#DCE3EA"})
        figure.suptitle("Annual Walk-Forward Forecasts", fontsize=14, fontweight="bold")
        study._style_figure(figure)
        observation = "All five annual OOS R² values are below zero. " if all_negative_r2 else ""
        caption = ("Annual walk-forward forecasts",
            f"{observation}Each panel’s R² and RMSE is computed from its plotted forward 25-session compounded simple returns for 1,259 origins per ETF (2018–2022); RMSE is shown in percent and decimal units. These metrics describe annual refits, not the final full-history fit. Targets overlap, and the OOS scores informed retrospective feature aggregation, so they are not an independent validation of the final model. Yahoo availability dates are unverified; results are exploratory and not point-in-time validated.")
        self._show_figures([figure], [caption])

    def render_partial_selections(self):
        if self.experiment:
            table, _ = study.selection_summary(self.experiment)
            print("Selected features per ETF from the completed extended SFFS run; lag-only features are from the same run.")
            self._render_feature_table((symbol, row["extended_features"], row["lag_only_features"])
                                       for symbol, row in table.iterrows())
            print("SFFS validation and candidate search summary")
            display(table[["extended_candidate_sets", "extended_selection_fits", "extended_validation_mse",
                           "lag_only_candidate_sets", "lag_only_selection_fits", "lag_only_validation_mse"]])
            return
        selections = (self.partial or {}).get("selections", [])
        if selections:
            print(f"Preliminary SFFS results from last saved in-progress compounded run {self.partial.get('run_id', 'unknown')}; only fully completed selection pairs are shown.")
            print("Last saved status is in_progress; process liveness is not verified.")
            print("These checkpoint results are validation only; they contain no held-out test performance and are not final study results.")
            extended = {row["symbol"]: row["features"] for row in selections if row["mode"] == "extended"}
            lag_only = {row["symbol"]: row["features"] for row in selections if row["mode"] == "lag_only"}
            self._render_feature_table((symbol, extended[symbol], lag_only[symbol])
                                       for symbol in extended if symbol in lag_only)
            summary = pd.DataFrame(selections)
            visible_columns = [column for column in ("symbol", "mode", "features",
                               "pooled_validation_mse", "fold_validation_mse", "subset_count")
                               if column in summary]
            display(summary[visible_columns])
            for symbol in sorted(set(summary["symbol"])):
                figure = self._plot_partial_validation(selections, symbol)
                if figure is not None:
                    self._show_figures([figure], [(
                        f"{symbol} SFFS purged validation-fold MSE",
                        "Points show available expanding-validation-fold MSE values in squared decimal-return units; dashed lines show pooled validation MSE for each model mode. Missing folds stay blank. This is validation performance, not held-out test performance." )])
            if self.partial_predictions and self.partial_predictions.get("status") == "available":
                print("Preliminary SPY test-period preview from models already fitted in this SFFS run; no new model fit was performed. The 2018–2022 period was previously explored in descriptive analysis and is not an untouched holdout; forecast targets overlap. Yahoo inputs are exploratory and not point-in-time validated.")
                figure = self._plot_partial_actual_vs_predicted(self.partial_predictions["predictions"])
                if figure is not None:
                    self._show_figures([figure], [("Preliminary SPY actual and predicted returns",
                        "Observed and model-predicted forward 25-session compounded simple returns are shown in percent for a previously explored period. Targets overlap, and this period is not an untouched holdout; this conditional preview is not a final study result." )])
            elif self.partial_predictions:
                print(self.partial_predictions.get("reason", "SPY actual-vs-predicted preview is not available."))
        elif self.partial and self.partial.get("status") == "unavailable":
            print(self.partial.get("reason", "Partial checkpoint is unavailable."))
        else:
            print("No fully completed instrument/selection pairs are available yet.")
        print("Final selected subsets and held-out metrics are not available until the extended run completes.")

    def render_selection_path(self):
        if not self.experiment:
            print("SFFS path diagnostics require a completed extended experiment; no legacy experiment is loaded.")
            return
        _, path = study.selection_summary(self.experiment)
        display(path)

    def render_training_summary(self):
        if not self.experiment:
            print("Final-model training summaries are not available before the extended run completes.")
            return
        table, _ = study.selection_summary(self.experiment)
        display(table[["extended_train_rmse", "lag_only_train_rmse"]])
        self._show_figures([study.plot_training_metrics(table)], [(
            "Final-model in-sample RMSE",
            "Bars compare extended and lag-only model RMSE in decimal-return units on their training samples; lower values indicate smaller in-sample errors. These are not held-out metrics." )])

    def render_held_out_results(self):
        if not self.experiment:
            print("Final held-out summary metrics are not available until the extended SFFS run completes. Any preliminary SPY test-period preview above is not a final study result.")
            return
        summary, figures = study.test_summary_and_figures(self.experiment, self.predictions)
        print("Held-out metrics from the completed extended run; lag-only comparison uses the same run and input snapshots.")
        display(summary)
        self._show_figures(figures, [
            ("Held-out forecast error metrics",
             "Grouped bars compare extended, lag-only, and zero-baseline MAE and RMSE in decimal-return units on the validated held-out sample; lower values indicate smaller errors."),
            ("Held-out actual and predicted returns by ETF",
             "Panels compare actual and predicted forward 25-session compounded simple returns in decimal units for each ETF. Forecast targets overlap, so observations are dependent.")])

    def render_discussion(self):
        if not self.experiment:
            display(Markdown("The extended SFFS experiment has not completed, so final model comparisons and performance conclusions are not available. Interim checkpoint output is limited to completed validation selections. The descriptive return analysis above remains available."))
            return
        summary, figures = study.test_summary_and_figures(self.experiment, self.predictions)
        for figure in figures:
            plt.close(figure)
        price_comparison = study.compare_price_snapshots(self.prices, self.experiment_snapshot)
        discussion = study.interpret_results(summary, self.experiment, self.inputs["provenance"],
                                             self.experiment_snapshot_report, price_comparison)
        display(Markdown(discussion))
