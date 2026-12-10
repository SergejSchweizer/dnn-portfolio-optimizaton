"""Reproducible full five-ETF backward selection, training and evaluation."""
from datetime import datetime, timezone
import hashlib
import json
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

from .config import (MLPConfig, OUTPUT_DIR, SEED, SYMBOLS, VALIDATION_YEARS,
                     MIN_TRAIN_OBSERVATIONS, MIN_VALIDATION_OBSERVATIONS)
from .dataset import LAG_COLUMNS, make_observations
from .evaluation import evaluate_test_model, calculate_metrics
from .folds import build_folds
from .selection import select_lags
from .model import fit_model
from .snapshot import load_snapshot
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
                progress(f"[{symbol}] backward selection begins (325 sets, 975 fits)")
            symbol_rows = observations.loc[observations["symbol"] == symbol].copy()
            folds = build_folds(symbol_rows, years=selection_years, min_train=min_train, min_validation=min_validation)
            fold_info[symbol] = [fold["metadata"] for fold in folds]
            last_progress = [0]

            def update_progress(done, total, fit_count):
                if progress and done != last_progress[0]:
                    last_progress[0] = done
                    progress(f"[{symbol}] candidate sets {done}/{total}; fits {fit_count}/{total * 3}")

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
        expected_selection_fits = 325 * len(selection_years) * len(SYMBOLS)
        if selection_fit_total != expected_selection_fits or final_fit_total != len(SYMBOLS):
            raise AssertionError(f"Expected {expected_selection_fits} selection + {len(SYMBOLS)} final fits; got {selection_fit_total}+{final_fit_total}")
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
            "selection_set_count_per_etf": 325, "validation_years": list(selection_years),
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
