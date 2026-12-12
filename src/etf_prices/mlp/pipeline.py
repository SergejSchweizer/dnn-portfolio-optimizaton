"""Reproducible full five-ETF SFFS, training and evaluation pipeline."""
from datetime import datetime, timezone
import hashlib
import inspect
import json
import marshal
import os
from pathlib import Path
import shutil
import tempfile
import time
import uuid

import joblib
import numpy as np
import pandas as pd
import sklearn
import yfinance

from .config import (MLPConfig, OUTPUT_DIR, RETURN_DEFINITION, RETURN_DEFINITION_METADATA,
                     SEED, SYMBOLS, VALIDATION_YEARS,
                     MIN_TRAIN_OBSERVATIONS, MIN_VALIDATION_OBSERVATIONS, TEST_START)
from .dataset import LAG_COLUMNS, make_observations
from .features import candidate_registry
from .evaluation import evaluate_test_model, calculate_metrics
from .folds import build_folds
from .selection import select_lags, select_features
from .model import fit_model
from .snapshot import fetch_ohlc_snapshot, load_snapshot, load_ohlc_snapshot
from .training import train_final_model


def _json_default(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        value = float(value)
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if hasattr(value, "isoformat"):
        return value.isoformat()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Not JSON serializable: {type(value).__name__}")


def _write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(value, file, indent=2, default=_json_default, allow_nan=False)
        file.write("\n")
        file.flush()
        os.fsync(file.fileno())


def run_experiment(snapshot_dir=OUTPUT_DIR, output_root=OUTPUT_DIR, config=None, progress=print,
                   selection_years=VALIDATION_YEARS, min_train=MIN_TRAIN_OBSERVATIONS,
                   min_validation=MIN_VALIDATION_OBSERVATIONS, fit_fn=None):
    config = config or MLPConfig()
    fit_fn = fit_fn or fit_model
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    run_id = str(uuid.uuid4())
    report_path = output_root / "experiment_report.json"
    marker = {"run_id": run_id, "status": "in_progress", "started_at_utc": datetime.now(timezone.utc).isoformat(),
              "snapshot_dir": str(snapshot_dir), "seed": SEED, "configuration": config.as_dict()}
    _write_json(report_path, marker)
    staging = Path(tempfile.mkdtemp(prefix=f".experiment-{run_id}-", dir=output_root))
    started = time.monotonic()
    try:
        snapshot, snapshot_report = load_snapshot(snapshot_dir)
        source_snapshot = (Path(snapshot_dir) / snapshot_report["versioned_directory"] / "historical_snapshot.csv"
                           if snapshot_report.get("versioned_directory") else Path(snapshot_dir) / "historical_snapshot.csv")
        snapshot_archive = staging / "provenance" / "historical_snapshot.csv"
        snapshot_archive.parent.mkdir(parents=True, exist_ok=True)
        if source_snapshot.is_file():
            snapshot_bytes = source_snapshot.read_bytes()
        else:
            snapshot.to_csv(snapshot_archive, index=False, date_format="%Y-%m-%d")
            snapshot_bytes = snapshot_archive.read_bytes()
        snapshot_hash = hashlib.sha256(snapshot_bytes).hexdigest()
        snapshot_archive.write_bytes(snapshot_bytes)
        observations, exclusions = make_observations(snapshot)
        symbols_results = {}
        all_predictions = []
        selection_fit_total = 0
        final_fit_total = 0
        fold_info = {}
        for symbol in SYMBOLS:
            if progress:
                progress(f"[{symbol}] 30-feature SFFS selection begins")
            symbol_rows = observations.loc[observations["symbol"] == symbol].copy()
            folds = build_folds(symbol_rows, years=selection_years, min_train=min_train, min_validation=min_validation)
            fold_info[symbol] = [fold["metadata"] for fold in folds]
            last_progress = [0]

            def update_progress(done, total, fit_count):
                if progress and done != last_progress[0]:
                    last_progress[0] = done
                    progress(f"[{symbol}] unique candidate subsets {done}; fold fits completed {fit_count}")

            selection = select_lags(folds, config, fit_fn=fit_fn, progress=update_progress)
            selection_fit_total += selection["fit_count"]
            model, train_predictions, train_warnings, train_metadata = train_final_model(
                symbol_rows, selection["selected_lags"], config, fit_fn=fit_fn
            )
            final_fit_total += 1
            test_predictions, test_metrics, baseline_metrics = evaluate_test_model(
                symbol_rows, model, selection["selected_lags"]
            )
            train_metrics = calculate_metrics(train_predictions["actual_target"], train_predictions["predicted_target"])
            train_predictions["symbol"] = symbol
            test_predictions["symbol"] = symbol
            all_predictions.extend([train_predictions, test_predictions])
            model_path = staging / "models" / f"{symbol}.joblib"
            model_path.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(model, model_path)
            symbols_results[symbol] = {
                "selection": selection,
                "training": train_metadata,
                "in_sample_metrics": train_metrics,
                "test_metrics": test_metrics,
                "zero_baseline_test_metrics": baseline_metrics,
                "final_convergence_warnings": train_warnings,
                "model_artifact": f"models/{symbol}.joblib",
                "test_observations": len(test_predictions),
            }
            # Keep per-ETF checkpoints in staging so progress survives the full expensive run.
            _write_json(staging / f"{symbol}_selection.json", selection)
            if progress:
                progress(f"[{symbol}] complete: {selection['set_count']} sets / {selection['fit_count']} selection fits; final lags {selection['selected_lags']}")
        candidate_counts = {symbol: symbols_results[symbol]["selection"]["set_count"] for symbol in SYMBOLS}
        expected_selection_fits = selection_fit_total
        if selection_fit_total <= 0 or final_fit_total != len(SYMBOLS):
            raise AssertionError(f"Expected completed SFFS selection and {len(SYMBOLS)} final fits; got {selection_fit_total}+{final_fit_total}")
        predictions = pd.concat(all_predictions, ignore_index=True)
        predictions.to_csv(staging / "predictions.csv", index=False)
        exclusions.to_csv(staging / "exclusions.csv", index=False)
        report = {
            **marker, "status": "complete", "finished_at_utc": datetime.now(timezone.utc).isoformat(),
            "elapsed_seconds": time.monotonic() - started,
            "snapshot_id": snapshot_report["snapshot_id"], "source": snapshot_report["source"],
            "source_version": snapshot_report["source_version"], "price_convention": snapshot_report["price_convention"],
            "snapshot_interval": {"start": snapshot_report["start_date"], "end": snapshot_report["end_date"]},
            "snapshot_archive": {"path": "provenance/historical_snapshot.csv", "sha256": snapshot_hash,
                                 "snapshot_id": snapshot_report["snapshot_id"]},
            "python_version": __import__("platform").python_version(), "sklearn_version": sklearn.__version__, "yfinance_version": yfinance.__version__,
            "lag_count": len(LAG_COLUMNS), "horizon_sessions": 25,
            "selection_method": "Sequential Forward Floating Selection (SFFS)",
            "selection_set_count_by_etf": candidate_counts, "validation_years": list(selection_years),
            "expected_selection_fit_count": expected_selection_fits,
            "selection_fit_count": selection_fit_total, "final_fit_count": final_fit_total,
            "total_mlp_fit_count": selection_fit_total + final_fit_total,
            "exclusion_counts": exclusions.groupby("reason").size().to_dict() if "reason" in exclusions else {},
            "folds": fold_info, "symbols": symbols_results,
            "artifacts": {"predictions": "predictions.csv", "exclusions": "exclusions.csv", "models_dir": "models",
                          "snapshot_archive": "provenance/historical_snapshot.csv"},
        }
        _write_json(staging / "experiment_results.json", report)
        destination = output_root / f"experiment-{run_id}"
        os.replace(staging, destination)
        report["result_directory"] = destination.name
        _write_json(report_path, report)
        return report, pd.read_csv(destination / "predictions.csv"), destination
    except BaseException as exc:
        shutil.rmtree(staging, ignore_errors=True)
        failed = {**marker, "status": "incomplete", "finished_at_utc": datetime.now(timezone.utc).isoformat(),
                  "elapsed_seconds": time.monotonic() - started, "error": f"{type(exc).__name__}: {exc}"}
        _write_json(report_path, failed)
        raise


def _atomic_json_replace(path, value):
    """Atomically publish a resumable checkpoint or run status document."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as file:
            json.dump(value, file, indent=2, default=_json_default, allow_nan=False)
            file.write("\n")
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def _callable_fingerprint(callable_object):
    """Fingerprint executable fit code, including its defining module source."""
    target = callable_object
    if not hasattr(target, "__code__"):
        target = getattr(target, "__call__", target)
    code = getattr(target, "__code__", None)
    code_digest = hashlib.sha256(marshal.dumps(code)).hexdigest() if code is not None else None
    module = inspect.getmodule(target)
    module_path = Path(module.__file__) if module and getattr(module, "__file__", None) else None
    module_digest = hashlib.sha256(module_path.read_bytes()).hexdigest() if module_path and module_path.is_file() else None
    def immutable_value(value):
        if value is None or isinstance(value, (str, int, float, bool)):
            return True
        if isinstance(value, tuple):
            return all(immutable_value(item) for item in value)
        if isinstance(value, frozenset):
            return all(immutable_value(item) for item in value)
        return False

    def json_value(value):
        if isinstance(value, tuple):
            return [json_value(item) for item in value]
        if isinstance(value, frozenset):
            return sorted((json_value(item) for item in value), key=repr)
        return value

    defaults = getattr(target, "__defaults__", None) or ()
    keyword_defaults = getattr(target, "__kwdefaults__", None) or {}
    closure = getattr(target, "__closure__", None) or ()
    closure_values = []
    stable_state = (all(immutable_value(value) for value in defaults)
                    and all(immutable_value(value) for value in keyword_defaults.values()))
    if stable_state:
        for cell in closure:
            try:
                value = cell.cell_contents
            except ValueError:
                stable_state = False
                break
            if not immutable_value(value):
                stable_state = False
                break
            closure_values.append(value)
    # Only Python functions expose their full closure/default state here.
    # Callable instances, bound methods, partials, and built-ins can carry
    # state outside these fields, so they cannot safely reuse checkpoints.
    stable_state = bool(stable_state and inspect.isfunction(callable_object)
                        and not getattr(callable_object, "__dict__", {}))
    stable_values = ({"defaults": json_value(defaults),
                      "keyword_defaults": {key: json_value(keyword_defaults[key])
                                           for key in sorted(keyword_defaults)},
                      "closure": json_value(closure_values)} if stable_state else None)
    # Arbitrary callbacks may depend on module globals that cannot be captured
    # safely here. Persistent resume is therefore restricted to the repository's
    # built-in fit function; caller callbacks can still run with resume=False.
    resumable = bool(stable_state and callable_object is fit_model)
    return {"module": getattr(target, "__module__", type(target).__module__),
            "qualname": getattr(target, "__qualname__", type(target).__qualname__),
            "module_source_sha256": module_digest, "code_sha256": code_digest,
            "captured_state": stable_values, "state_fingerprintable": stable_state,
            "resumable": resumable}


def _implementation_fingerprints():
    """Hash implementation files that affect features, rows, folds, and fits."""
    source_dir = Path(__file__).resolve().parent
    filenames = ("pipeline.py", "features.py", "dataset.py", "folds.py", "selection.py", "model.py")
    return {name: hashlib.sha256((source_dir / name).read_bytes()).hexdigest()
            for name in filenames}


def _extended_snapshot_pair(snapshot_dir, trusted_public_keys, *, allow_ohlc_fetch=False):
    """Load integrity-checked inputs; use unsigned Yahoo history exploratorily."""
    try:
        close, close_report = load_snapshot(
            snapshot_dir, require_point_in_time=True, trusted_public_keys=trusted_public_keys)
    except (OSError, ValueError, KeyError) as close_evidence_error:
        # A missing signed availability manifest does not block exploratory
        # analysis. Diagnostic loading still enforces the snapshot hash,
        # required schema, complete close panel, and valid positive prices.
        close, close_report = load_snapshot(
            snapshot_dir, require_point_in_time=False, trusted_public_keys=trusted_public_keys)
        close_report = dict(close_report)
        close_report.pop("verified_point_in_time_evidence", None)
        close_report["point_in_time_verification_error"] = str(close_evidence_error)
    ohlc, ohlc_report, ohlc_reason = None, None, None
    ohlc_report_path = Path(snapshot_dir) / "ohlc_snapshot_report.json"
    try:
        ohlc, ohlc_report = load_ohlc_snapshot(
            snapshot_dir, require_point_in_time=True, trusted_public_keys=trusted_public_keys)
    except (OSError, ValueError, KeyError) as strict_error:
        fetch_error = None
        # A missing archive gets one fetch attempt only, and only after the
        # signed close input has already passed its PIT gate. Never replace or
        # bypass an existing (even if invalid) OHLC report/archive.
        if (allow_ohlc_fetch and isinstance(strict_error, FileNotFoundError)
                and not ohlc_report_path.exists()):
            try:
                close_dates = pd.to_datetime(close["date"]).dt.date.drop_duplicates().tolist()
                fetch_ohlc_snapshot(snapshot_dir, close_snapshot=close, evidence=None,
                                    trusted_public_keys=trusted_public_keys, sessions=close_dates)
            except Exception as exc:
                fetch_error = f"OHLC fetch failed: {type(exc).__name__}: {exc}"
            else:
                try:
                    ohlc, ohlc_report = load_ohlc_snapshot(
                        snapshot_dir, require_point_in_time=True, trusted_public_keys=trusted_public_keys)
                except (OSError, ValueError, KeyError) as fetch_load_error:
                    strict_error = fetch_load_error
        if ohlc is not None:
            return close, close_report, ohlc_report, {}
        # Try diagnostic loading after a PIT failure. Hash/schema/data validation
        # still apply; successful unsigned Yahoo history is allowed in the
        # explicitly exploratory mode recorded in the report.
        try:
            ohlc, diagnostic = load_ohlc_snapshot(snapshot_dir, require_point_in_time=False)
            if ohlc.empty:
                raise ValueError("ETF OHLC snapshot is empty")
            ohlc_reason = fetch_error or (strict_error.args[0] if strict_error.args
                                          else "OHLC evidence was not verified")
            ohlc_report = dict(diagnostic)
            ohlc_report.pop("verified_point_in_time_evidence", None)
            ohlc_report["point_in_time_verification_error"] = str(ohlc_reason)
            ohlc_reason = None
        except (OSError, ValueError, KeyError) as diagnostic_error:
            ohlc = None
            detail = fetch_error or f"OHLC data unavailable or invalid: {diagnostic_error}"
            ohlc_reason = detail
            ohlc_report = {"training_eligibility": "blocked",
                           "verified_point_in_time_evidence": {"status": "unavailable", "verified": False,
                                                               "reason": ohlc_reason}}
    if close.duplicated(["symbol", "date"]).any():
        raise ValueError("Training blocked: duplicate rows in verified close snapshot")
    close["date"] = pd.to_datetime(close["date"])
    if ohlc is None:
        return close, close_report, ohlc_report, {symbol: ohlc_reason for symbol in close["symbol"].unique()}
    if ohlc.duplicated(["symbol", "date"]).any():
        reason = "OHLC snapshot has duplicate rows"
        return close, close_report, {**ohlc_report, "training_eligibility": "blocked"}, {
            symbol: reason for symbol in close["symbol"].unique()}
    ohlc["date"] = pd.to_datetime(ohlc["date"])
    paired = close.merge(ohlc[["date", "symbol", "adjusted_open", "adjusted_high", "adjusted_low", "adjusted_close"]],
                         on=["date", "symbol"], how="left", suffixes=("", "_ohlc"), validate="one_to_one")
    source_close = pd.to_numeric(paired["adjusted_close"], errors="coerce").to_numpy(dtype=float)
    ohlc_close = pd.to_numeric(paired["adjusted_close_ohlc"], errors="coerce").to_numpy(dtype=float)
    has_ohlc = np.isfinite(ohlc_close)
    mismatch = has_ohlc & ~np.isclose(source_close, ohlc_close, rtol=1e-8, atol=1e-10)
    reason_by_symbol = {}
    development_rows = pd.to_datetime(paired["date"]).dt.date < TEST_START
    development_mismatch = mismatch & development_rows.to_numpy()
    test_mismatch = mismatch & ~development_rows.to_numpy()
    if development_mismatch.any():
        bad_symbols = set(paired.loc[development_mismatch, "symbol"])
        for symbol in bad_symbols:
            reason_by_symbol[symbol] = "Signed OHLC Close differs from signed close snapshot"
            rows = paired["symbol"] == symbol
            paired.loc[rows, ["adjusted_open", "adjusted_high", "adjusted_low"]] = np.nan
    # Test-period mismatches invalidate only their own bars. They cannot change
    # whether the ETF's candidate family is available during development.
    for row_index in paired.index[test_mismatch]:
        paired.loc[row_index, ["adjusted_open", "adjusted_high", "adjusted_low"]] = np.nan
    paired = paired.drop(columns=["adjusted_close_ohlc"])
    for symbol in set(paired["symbol"]):
        rows = (paired["symbol"] == symbol) & development_rows
        if not np.isfinite(paired.loc[rows, ["adjusted_open", "adjusted_high", "adjusted_low"]].to_numpy(dtype=float)).all():
            reason_by_symbol.setdefault(symbol, "OHLC history is partial or invalid for this ETF")
    return paired, close_report, ohlc_report, reason_by_symbol


def _fold_fingerprint(folds):
    return [{"metadata": fold.get("metadata", {}),
             "train_rows": int(len(fold["train"])),
             "validation_rows": int(len(fold["validation"]))} for fold in folds]


def _fit_selected_columns(rows, selected_features, model_type, symbol, config, fit_fn):
    """Fit one final model and return train/test predictions and metrics."""
    train = rows.loc[(rows["split"] == "development") &
                     (pd.to_datetime(rows["target_date"]) < pd.Timestamp("2018-01-01"))].copy()
    test = rows.loc[rows["split"] == "test"].copy()
    if train.empty or test.empty:
        raise ValueError(f"No final training or test observations for {symbol}/{model_type}")
    train = train.sort_values("origin_date")
    test = test.sort_values("origin_date")
    model, warnings_seen = fit_fn(train[list(selected_features)], train["target"].to_numpy(dtype=float), config)
    train_pred = model.predict(train[list(selected_features)])
    test_pred = model.predict(test[list(selected_features)])
    train_result = train[["symbol", "split", "origin_date", "target_date", "target"]].copy()
    train_result["actual_target"] = train_result.pop("target")
    train_result["predicted_target"] = train_pred
    train_result["baseline_prediction"] = 0.0
    test_result = test[["symbol", "split", "origin_date", "target_date", "target"]].copy()
    test_result["actual_target"] = test_result.pop("target")
    test_result["predicted_target"] = test_pred
    test_result["baseline_prediction"] = 0.0
    test_metrics = calculate_metrics(test_result["actual_target"], test_result["predicted_target"])
    in_sample_metrics = calculate_metrics(train_result["actual_target"], train_result["predicted_target"])
    baseline_metrics = calculate_metrics(test_result["actual_target"], test_result["baseline_prediction"])
    metadata = {"training_observations": int(len(train)),
                "origin_start": pd.to_datetime(train.origin_date).min().date().isoformat(),
                "origin_end": pd.to_datetime(train.origin_date).max().date().isoformat(),
                "target_end": pd.to_datetime(train.target_date).max().date().isoformat(),
                "selected_features": list(selected_features), "configuration": config.as_dict(),
                "convergence_warnings": warnings_seen}
    return model, train_result, test_result, in_sample_metrics, test_metrics, baseline_metrics, metadata


def run_extended_experiment(snapshot_dir=OUTPUT_DIR, output_root=OUTPUT_DIR, config=None,
                            progress=print, selection_years=VALIDATION_YEARS,
                            min_train=MIN_TRAIN_OBSERVATIONS,
                            min_validation=MIN_VALIDATION_OBSERVATIONS, fit_fn=None,
                            trusted_public_keys=None, parallel_workers=None, resume=True):
    """Run full extended and matched lag-only SFFS for each ETF.

    Signed point-in-time evidence is verified when available and produces a
    verified run only when the required close and applicable OHLC snapshots
    pass their evidence checks. Unsigned Yahoo Finance history is permitted in
    explicitly exploratory mode and the report records that limitation. An
    interrupted SFFS run resumes only from an atomically written checkpoint
    with the same full input, feature, fold, model, code, and dependency fingerprint.
    """
    config = config or MLPConfig()
    fit_fn = fit_fn or fit_model
    fit_callable_fingerprint = _callable_fingerprint(fit_fn)
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    run_id = str(uuid.uuid4())
    report_path = output_root / "extended_experiment_report.json"
    status_path = output_root / "extended_run_status.json"
    marker = {"run_id": run_id, "status": "in_progress",
              "started_at_utc": datetime.now(timezone.utc).isoformat(),
              "snapshot_dir": str(snapshot_dir), "seed": SEED,
              "configuration": config.as_dict(), "point_in_time_validated": False}
    _atomic_json_replace(status_path, marker)
    staging = Path(tempfile.mkdtemp(prefix=f".extended-experiment-{run_id}-", dir=output_root))
    started = time.monotonic()
    try:
        # Verify signed evidence when supplied; unsigned Yahoo history remains
        # eligible only as an explicitly exploratory run before observations,
        # model fitting, or any SFFS callback can run.
        snapshot, close_report, ohlc_report, ohlc_exclusion_reasons = _extended_snapshot_pair(
            snapshot_dir, trusted_public_keys or {}, allow_ohlc_fetch=True)
        if resume and not fit_callable_fingerprint["resumable"]:
            raise ValueError("Checkpoint resume requires a fit callable with stable immutable captured state; use resume=False")
        close_path = (Path(snapshot_dir) / close_report["versioned_directory"] / "historical_snapshot.csv")
        ohlc_path = (Path(snapshot_dir) / ohlc_report["versioned_directory"] / "ohlc_snapshot.csv"
                     if ohlc_report.get("versioned_directory") else None)
        input_fingerprints = {
            "close_snapshot_sha256": hashlib.sha256(close_path.read_bytes()).hexdigest(),
            "ohlc_snapshot_sha256": hashlib.sha256(ohlc_path.read_bytes()).hexdigest() if ohlc_path else None,
            "close_snapshot_id": close_report["snapshot_id"],
            "ohlc_snapshot_id": ohlc_report.get("snapshot_id"),
        }
        observations, exclusions = make_observations(snapshot, include_features=True)
        feature_ids_by_symbol = observations.attrs.get("feature_ids_by_symbol", {})
        ohlc_definitions = tuple(item for item in candidate_registry(ohlc_available=True)
                                  if item.requires_ohlc)
        ohlc_feature_ids = {item.feature_id for item in ohlc_definitions}
        # Replace dataset-level family summaries with an explicit row for each
        # unavailable OHLC candidate and each ETF, retaining the precise reason.
        if "scope" in exclusions.columns:
            aggregate = ((exclusions["scope"] == "candidate") &
                         (exclusions.get("feature_id", pd.Series(index=exclusions.index, dtype=object)).astype(str)
                          .str.contains("OHLC|high_low_range|intraday_return|overnight_gap|stoch_|donchian_", regex=True)))
            source_reasons = exclusions.loc[aggregate].copy()
            exclusions = exclusions.loc[~aggregate].copy()
        else:
            source_reasons = pd.DataFrame()
        extra_exclusions = []
        for symbol in SYMBOLS:
            active = set(feature_ids_by_symbol.get(symbol, ()))
            omitted = sorted(ohlc_feature_ids - active)
            if not omitted:
                continue
            symbol_source = source_reasons.loc[source_reasons.get("symbol", pd.Series(dtype=object)) == symbol]
            detail = ohlc_exclusion_reasons.get(symbol) if ohlc_exclusion_reasons else None
            if not detail and not symbol_source.empty:
                detail = str(symbol_source.iloc[0].get("detail", "OHLC data unavailable or invalid"))
            detail = detail or "No valid point-in-time OHLC data available for this ETF"
            extra_exclusions.extend({"symbol": symbol, "origin_date": None,
                                     "reason": "ohlc_candidate_family_unavailable", "feature_id": feature_id,
                                     "scope": "candidate", "detail": detail}
                                    for feature_id in omitted)
        if extra_exclusions:
            exclusions = pd.concat([exclusions, pd.DataFrame(extra_exclusions)], ignore_index=True)
        symbols_results, predictions = {}, []
        selection_fit_total = 0
        final_fit_total = 0
        fold_info = {}
        candidate_ids_by_symbol = {}
        all_folds = {}
        for symbol in SYMBOLS:
            feature_ids = tuple(feature_ids_by_symbol.get(symbol, ()))
            if not feature_ids:
                raise ValueError(f"No extra candidate features are available for {symbol}")
            symbol_rows = observations.loc[observations["symbol"] == symbol].copy()
            if symbol_rows.empty:
                raise ValueError(f"No common sample rows for {symbol}")
            feature_columns = tuple(LAG_COLUMNS) + feature_ids
            missing = sorted(set(feature_columns) - set(symbol_rows.columns))
            if missing:
                raise ValueError(f"Missing candidate columns for {symbol}: {missing}")
            # Observations are stored in one union-schema frame because OHLC
            # candidate availability can differ by ETF. Restrict fold inputs
            # to this ETF's registry before validation; columns owned only by
            # another ETF can be all-NaN here and must not block its folds.
            fold_columns = ["symbol", "origin_date", "target_date", "target", "split", *feature_columns]
            fold_rows = symbol_rows.loc[:, fold_columns]
            folds = build_folds(fold_rows, years=selection_years, min_train=min_train,
                                min_validation=min_validation)
            all_folds[symbol] = folds
            fold_info[symbol] = [fold["metadata"] for fold in folds]
            candidate_ids_by_symbol[symbol] = list(feature_columns)

        close_verified = close_report.get("verified_point_in_time_evidence", {}).get("verified") is True
        ohlc_verified = ohlc_report.get("verified_point_in_time_evidence", {}).get("verified") is True
        uses_ohlc_features = any(
            definition.requires_ohlc and any(definition.feature_id in feature_ids_by_symbol.get(symbol, ())
                                             for symbol in SYMBOLS)
            for definition in candidate_registry(ohlc_available=True))
        point_in_time_validated = bool(close_verified and (ohlc_verified or not uses_ohlc_features))
        data_mode = "verified_point_in_time" if point_in_time_validated else "exploratory_unverified"
        limitation = None if point_in_time_validated else (
            "Yahoo Finance historical prices do not establish when observations first became available; "
            "this result is exploratory and is not a point-in-time validated finding.")

        fingerprint_payload = {
            "schema": "extended-sffs-run-v1", "inputs": input_fingerprints,
            "return_definition": RETURN_DEFINITION,
            "return_definition_metadata": RETURN_DEFINITION_METADATA,
            "point_in_time_validation": {"data_mode": data_mode,
                                          "close_verified": close_verified,
                                          "ohlc_verified": ohlc_verified,
                                          "ohlc_features_used": uses_ohlc_features},
            "candidates": candidate_ids_by_symbol,
            "feature_definitions": {item.feature_id: {"family": item.family,
                                                        "parameters": list(item.parameters),
                                                        "requires_ohlc": item.requires_ohlc}
                                    for item in candidate_registry(ohlc_available=True)},
            "implementation_sha256": _implementation_fingerprints(),
            "fit_callable": fit_callable_fingerprint,
            "folds": {symbol: _fold_fingerprint(folds)
                                                               for symbol, folds in all_folds.items()},
            "configuration": config.as_dict(), "seed": SEED,
            "selection_years": list(selection_years), "min_train": min_train,
            "min_validation": min_validation, "selection_algorithm": "sffs-feature-id-v1",
            "python": __import__("platform").python_version(),
            "sklearn": sklearn.__version__, "yfinance": yfinance.__version__,
        }
        fingerprint = hashlib.sha256(json.dumps(fingerprint_payload, sort_keys=True,
                                                 separators=(",", ":"), default=_json_default).encode()).hexdigest()
        checkpoint_name = f"{fingerprint}.json" if resume else f"{fingerprint}-{run_id}.json"
        checkpoint_path = output_root / "extended_checkpoints" / checkpoint_name
        checkpoint = {"schema": "extended-sffs-checkpoint-v2", "fingerprint": fingerprint,
                      "fingerprint_components": fingerprint_payload,
                      "run_id": run_id, "status": "in_progress", "evaluations": {}}
        if resume and checkpoint_path.exists():
            checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
            if (checkpoint.get("schema") != "extended-sffs-checkpoint-v2"
                    or checkpoint.get("fingerprint") != fingerprint
                    or checkpoint.get("fingerprint_components") != fingerprint_payload):
                raise ValueError("Incompatible extended SFFS checkpoint fingerprint")
            if not isinstance(checkpoint.get("evaluations"), dict):
                raise ValueError("Invalid extended SFFS checkpoint evaluation map")
            if checkpoint.get("status") == "completed":
                result_directory = checkpoint.get("result_directory")
                if not result_directory:
                    raise ValueError("Completed checkpoint has no result directory")
                completed_dir = output_root / result_directory
                completed_report_path = completed_dir / "extended_experiment_results.json"
                if not completed_report_path.is_file():
                    raise ValueError("Completed checkpoint result directory is missing")
                completed_report = json.loads(completed_report_path.read_text(encoding="utf-8"))
                if (completed_report.get("status") != "complete"
                        or completed_report.get("run_fingerprint") != fingerprint
                        or completed_report.get("return_definition") != RETURN_DEFINITION
                        or not isinstance(completed_report.get("point_in_time_validated"), bool)
                        or completed_report.get("data_mode") not in {
                            "verified_point_in_time", "exploratory_unverified"}):
                    raise ValueError("Completed checkpoint result does not match its fingerprint")
                completed_predictions = pd.read_csv(completed_dir / "predictions.csv")
                _atomic_json_replace(report_path, completed_report)
                _atomic_json_replace(output_root / "extended_experiment_results.json", completed_report)
                _atomic_json_replace(status_path, completed_report)
                shutil.rmtree(staging, ignore_errors=True)
                return completed_report, completed_predictions, completed_dir
            run_id = checkpoint.get("run_id") or run_id
            marker["run_id"] = run_id
        _atomic_json_replace(checkpoint_path, checkpoint)
        close_evidence = close_report.get("verified_point_in_time_evidence") or {
            "status": "unverified", "verified": False,
            "reason": close_report.get("point_in_time_verification_error",
                                       "No signed historical availability evidence was verified")}
        ohlc_evidence = ohlc_report.get("verified_point_in_time_evidence") or {
            "status": "unverified" if uses_ohlc_features else "unavailable", "verified": False,
            "reason": ohlc_report.get("point_in_time_verification_error",
                                      ohlc_report.get("training_eligibility_reason", ohlc_exclusion_reasons))}
        marker.update({"input_fingerprints": input_fingerprints, "run_fingerprint": fingerprint,
                       "checkpoint_path": str(checkpoint_path), "point_in_time_validated": point_in_time_validated,
                       "data_mode": data_mode, "study_eligibility": data_mode,
                       "point_in_time_limitation": limitation,
                       "point_in_time_evidence": {"close": close_evidence, "ohlc": ohlc_evidence}})
        _atomic_json_replace(status_path, marker)

        for symbol in SYMBOLS:
            symbol_rows = observations.loc[observations["symbol"] == symbol].copy()
            folds = all_folds[symbol]
            feature_ids = tuple(feature_ids_by_symbol[symbol])
            extended_columns = {feature_id: feature_id for feature_id in (*LAG_COLUMNS, *feature_ids)}
            lag_columns = {feature_id: feature_id for feature_id in LAG_COLUMNS}
            results = {}
            for mode, columns in (("extended", extended_columns), ("lag_only", lag_columns)):
                key = f"{symbol}:{mode}"

                def save_evaluations(items, cache_key=key):
                    checkpoint["evaluations"][cache_key] = items
                    checkpoint["status"] = "in_progress"
                    _atomic_json_replace(checkpoint_path, checkpoint)

                selection = select_features(
                    folds, columns, config=config, fit_fn=fit_fn,
                    feature_order=(lambda feature_id: int(feature_id.removeprefix("lag_")))
                    if mode == "lag_only" else None,
                    progress=(lambda done, total, fit_count, s=symbol, m=mode:
                              progress(f"[{s}/{m}] {done} subsets; {fit_count} fold fits")) if progress else None,
                    cached_evaluations=checkpoint["evaluations"].get(key),
                    checkpoint=save_evaluations, parallel_workers=parallel_workers)
                selection_fit_total += int(selection["fit_count"])
                results[mode] = selection
            symbol_result = {
                "extended_selection": results["extended"],
                "lag_only_selection": results["lag_only"],
                "sample": {"observations": int(len(symbol_rows)),
                           "development": int((symbol_rows["split"] == "development").sum()),
                           "test": int((symbol_rows["split"] == "test").sum()),
                           "candidate_features": list(candidate_ids_by_symbol[symbol])},
                "folds": fold_info[symbol],
            }
            for mode in ("extended", "lag_only"):
                selected = results[mode]["selected_features"]
                model, train_result, test_result, train_metrics, test_metrics, baseline, metadata = _fit_selected_columns(
                    symbol_rows, selected, mode, symbol, config, fit_fn)
                final_fit_total += 1
                train_result["split"] = "train"
                test_result["split"] = "test"
                for frame in (train_result, test_result):
                    frame["model"] = mode
                predictions.extend([train_result, test_result])
                model_path = staging / "models" / f"{symbol}_{mode}.joblib"
                model_path.parent.mkdir(parents=True, exist_ok=True)
                joblib.dump(model, model_path)
                symbol_result[f"{mode}_training"] = metadata
                symbol_result[f"{mode}_in_sample_metrics"] = train_metrics
                symbol_result[f"{mode}_test_metrics"] = test_metrics
                symbol_result[f"{mode}_model_artifact"] = f"models/{symbol}_{mode}.joblib"
                if mode == "extended":
                    symbol_result["zero_baseline_test_metrics"] = baseline
                if progress:
                    progress(f"[{symbol}/{mode}] selected {selected}; test RMSE={test_metrics['rmse']:.6g}")
            symbols_results[symbol] = symbol_result

        if final_fit_total != 2 * len(SYMBOLS):
            raise AssertionError(f"Expected two final model fits per ETF, got {final_fit_total}")
        predictions_frame = pd.concat(predictions, ignore_index=True)
        predictions_frame.to_csv(staging / "predictions.csv", index=False)
        exclusions.to_csv(staging / "exclusions.csv", index=False)
        report = {
            **marker, "status": "complete", "finished_at_utc": datetime.now(timezone.utc).isoformat(),
            "return_definition": RETURN_DEFINITION,
            "return_definition_metadata": RETURN_DEFINITION_METADATA,
            "elapsed_seconds": time.monotonic() - started,
            "snapshot_interval": {"start": close_report["start_date"], "end": close_report["end_date"]},
            "price_convention": close_report["price_convention"],
            "ohlc_price_convention": ohlc_report.get("price_convention", "unavailable; OHLC candidates excluded"),
            "symbols": symbols_results, "folds": fold_info,
            "excluded_ohlc_candidates": exclusions.loc[
                exclusions.get("reason", pd.Series(index=exclusions.index, dtype=object)) ==
                "ohlc_candidate_family_unavailable"].to_dict("records") if not exclusions.empty else [],
            "selection_method": "Sequential Forward Floating Selection (SFFS)",
            "selection_fit_count_by_etf": {symbol: sum(symbols_results[symbol][f"{mode}_selection"]["fit_count"]
                                                       for mode in ("extended", "lag_only"))
                                            for symbol in SYMBOLS},
            "total_selection_fit_count": selection_fit_total,
            "final_fit_count": final_fit_total,
            "artifacts": {"predictions": {"path": "predictions.csv",
                                           "sha256": hashlib.sha256((staging / "predictions.csv").read_bytes()).hexdigest(),
                                           "row_count": int(len(predictions_frame))},
                          "exclusions": "exclusions.csv", "models_dir": "models"},
        }
        checkpoint["run_fingerprint"] = fingerprint
        _write_json(staging / "extended_experiment_results.json", report)
        destination = output_root / f"extended_experiment-{run_id}"
        os.replace(staging, destination)
        report["result_directory"] = destination.name
        _atomic_json_replace(destination / "extended_experiment_results.json", report)
        _atomic_json_replace(checkpoint_path, {**checkpoint, "status": "completed",
                                                "result_directory": destination.name})
        _atomic_json_replace(report_path, report)
        _atomic_json_replace(output_root / "extended_experiment_results.json", report)
        _atomic_json_replace(status_path, report)
        return report, predictions_frame, destination
    except BaseException as exc:
        shutil.rmtree(staging, ignore_errors=True)
        failed = {**marker, "status": "incomplete",
                  "finished_at_utc": datetime.now(timezone.utc).isoformat(),
                  "elapsed_seconds": time.monotonic() - started,
                  "error": f"{type(exc).__name__}: {exc}"}
        _atomic_json_replace(status_path, failed)
        raise
