"""Annual nested, purged expanding-window SFFS study.

This is deliberately separate from the historical annual-validation pipeline.
Each outer annual block performs its own inner SFFS using only labels matured
before the year's refit date. The 2018--2022 outer scores are
exploratory because the final feature set is aggregated retrospectively from
those same annual block scores.
"""
from datetime import date, datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time
import uuid

import joblib
import numpy as np
import pandas as pd

from .config import (MLPConfig, OUTPUT_DIR, RETURN_DEFINITION,
                     RETURN_DEFINITION_METADATA, SYMBOLS, TEST_END,
                     TEST_START, MIN_TRAIN_OBSERVATIONS,
                     MIN_VALIDATION_OBSERVATIONS)
from .dataset import LAG_COLUMNS
from .features import build_features, candidate_registry
from .model import fit_model
from .snapshot import expected_sessions, load_ohlc_snapshot, load_snapshot
from .dataset import _validated_ohlc
from .selection import select_features, _available_cpu_count

MODEL_HISTORY_START = pd.Timestamp("2015-01-01")
_BUILTIN_FIT_MODEL = fit_model

AGGREGATION_RULE = {
    "rank": "annual outer OOS MSE ascending, then year chronologically",
    "top_fraction": 0.25,
    "top_year_block_count": "max(1, ceil(top_fraction * evaluated_year_count))",
    "feature_frequency_threshold": 0.5,
    "frequency_count": "ceil(threshold * top_year_block_count)",
    "empty_set_fallback": "most frequent feature among the top year blocks",
    "fallback_tie_break": "canonical candidate registry order",
}


def _json_default(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        value = float(value)
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, (date, datetime, pd.Timestamp)):
        return value.isoformat()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Not JSON serializable: {type(value).__name__}")


def _atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(value, stream, indent=2, default=_json_default, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _hash_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_joblib(path, model):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(fd)
    try:
        joblib.dump(model, temporary)
        with open(temporary, "rb") as stream:
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def build_inner_purged_folds(rows, outer_cutoff, *, years_back=3,
                             min_train=MIN_TRAIN_OBSERVATIONS,
                             min_validation=MIN_VALIDATION_OBSERVATIONS):
    """Build annual expanding validation folds strictly before outer cutoff.

    The 3 prior calendar years are always represented when available; the
    current partial year is also included for later block refits. All labels
    must mature before the outer cutoff, and each fold's training labels must
    mature before its first validation origin.
    """
    required = {"origin_date", "target_date", "target"}
    missing = required - set(rows.columns)
    if missing:
        raise ValueError(f"Rows missing required columns: {sorted(missing)}")
    cutoff = pd.Timestamp(outer_cutoff)
    eligible = rows.copy()
    eligible["origin_date"] = pd.to_datetime(eligible["origin_date"], errors="coerce")
    eligible["target_date"] = pd.to_datetime(eligible["target_date"], errors="coerce")
    eligible["target"] = pd.to_numeric(eligible["target"], errors="coerce")
    if eligible[["origin_date", "target_date", "target"]].isna().any().any():
        raise ValueError("Inner-CV rows contain missing dates or targets")
    if not eligible["target_date"].gt(eligible["origin_date"]).all():
        raise ValueError("Every target date must follow its forecast origin")
    # Purge labels that are not known at the outer refit time.
    eligible = eligible.loc[(eligible["origin_date"] >= MODEL_HISTORY_START) &
                            (eligible["target_date"] < cutoff)].sort_values("origin_date")
    if eligible.empty:
        raise ValueError("No labels matured before the outer refit cutoff")
    # Keep every eligible inner validation year since the model-history start;
    # years_back is a minimum warmup requirement, not a rolling-window width.
    first_year = MODEL_HISTORY_START.year
    folds = []
    for year in range(first_year, cutoff.year + 1):
        validation = eligible.loc[eligible["origin_date"].dt.year == year].copy()
        # The model history starts in 2015. Reserve its first three quarters
        # as training warmup so the first inner validation fold still has
        # strictly prior, matured observations without training on pre-2015 rows.
        if year == 2015:
            validation = validation.loc[validation["origin_date"] >= pd.Timestamp("2015-10-01")]
        if validation.empty:
            continue
        first_origin = validation["origin_date"].min()
        train = eligible.loc[eligible["target_date"] < first_origin].copy()
        if len(train) < min_train or len(validation) < min_validation:
            continue
        if not (train["target_date"] < first_origin).all():
            raise AssertionError("Inner training target overlaps validation origin")
        if not (validation["target_date"] < cutoff).all():
            raise AssertionError("Inner validation target reaches outer refit cutoff")
        folds.append({
            "year": year,
            "train": train,
            "validation": validation,
            "metadata": {
                "fold": year,
                "train_origin_start": train["origin_date"].min().date().isoformat(),
                "train_origin_end": train["origin_date"].max().date().isoformat(),
                "train_target_end": train["target_date"].max().date().isoformat(),
                "validation_origin_start": first_origin.date().isoformat(),
                "validation_origin_end": validation["origin_date"].max().date().isoformat(),
                "validation_target_end": validation["target_date"].max().date().isoformat(),
                "purged_training_origins": int(((eligible["origin_date"] < first_origin) &
                                                 (eligible["target_date"] >= first_origin)).sum()),
                "training_observations": int(len(train)),
                "validation_observations": int(len(validation)),
            },
        })
    if len([fold for fold in folds if fold["year"] < cutoff.year]) < years_back:
        raise ValueError(f"Need {years_back} complete prior-year inner folds before {cutoff.date()}; "
                         f"got {[fold['year'] for fold in folds]}")
    return folds


def aggregate_refit_features(blocks, feature_order, *, top_fraction=0.25,
                             frequency_threshold=0.5):
    """Aggregate block SFFS sets by top-block OOS MSE deterministically."""
    if not blocks:
        raise ValueError("Cannot aggregate an empty set of refit-block evaluations")
    if not 0 < top_fraction <= 1 or not 0 < frequency_threshold <= 1:
        raise ValueError("top_fraction and frequency_threshold must be in (0, 1]")
    ordered_registry = list(feature_order)
    if len(set(ordered_registry)) != len(ordered_registry):
        raise ValueError("Feature registry order contains duplicate IDs")
    registry_position = {feature: index for index, feature in enumerate(ordered_registry)}
    normalized = []
    for item in blocks:
        block = str(item["block"])
        mse = float(item["oos_mse"])
        features = list(item["selected_features"])
        if not np.isfinite(mse):
            raise ValueError(f"Block OOS MSE must be finite: {block}")
        if len(set(features)) != len(features) or not set(features) <= set(registry_position):
            raise ValueError(f"Unknown or duplicate selected feature in {block}")
        normalized.append({**item, "block": block, "oos_mse": mse,
                           "selected_features": features})
    normalized.sort(key=lambda item: (item["oos_mse"], item["block"]))
    top_count = max(1, int(np.ceil(top_fraction * len(normalized))))
    top = normalized[:top_count]
    counts = {feature: sum(feature in item["selected_features"] for item in top)
              for feature in ordered_registry}
    threshold = int(np.ceil(frequency_threshold * top_count))
    selected = [feature for feature in ordered_registry if counts[feature] >= threshold]
    fallback = None
    if not selected:
        highest = max(counts.values(), default=0)
        if highest == 0:
            raise ValueError("Top refit-block feature sets are empty; no feature can be aggregated")
        fallback = [feature for feature in ordered_registry if counts[feature] == highest][0]
        selected = [fallback]
    return {
        "selected_features": selected,
        "frequency_by_feature": counts,
        "top_year_block_count": top_count,
        "frequency_threshold_count": threshold,
        "top_year_blocks": [item["block"] for item in top],
        "fallback_feature": fallback,
        "rule": dict(AGGREGATION_RULE),
    }


def _validate_selection_cache(evaluations, folds, feature_columns, *, tolerance=1e-12):
    """Reject cached SFFS scores unless they exactly describe current folds."""
    if not isinstance(evaluations, list):
        raise ValueError("Invalid SFFS cache: evaluations must be a list")
    expected_counts = [len(fold["validation"]) for fold in folds]
    available = set(feature_columns)
    seen = set()
    for item in evaluations:
        if not isinstance(item, dict):
            raise ValueError("Invalid SFFS cache: candidate evaluation must be an object")
        features = item.get("features")
        if (not isinstance(features, list) or not features or len(set(features)) != len(features)
                or not set(features) <= available):
            raise ValueError("Invalid SFFS cache: invalid candidate feature IDs")
        feature_key = frozenset(features)
        if feature_key in seen:
            raise ValueError("Invalid SFFS cache: duplicate candidate subset")
        seen.add(feature_key)
        fold_mse = item.get("fold_mse")
        fold_counts = item.get("fold_validation_counts")
        pooled = item.get("pooled_mse")
        if (not isinstance(fold_mse, list) or len(fold_mse) != len(folds)
                or fold_counts != expected_counts):
            raise ValueError("Invalid SFFS cache: fold count/validation counts do not match current folds")
        values = np.asarray(fold_mse, dtype=float)
        try:
            pooled = float(pooled)
        except (TypeError, ValueError) as exc:
            raise ValueError("Invalid SFFS cache: pooled MSE is not numeric") from exc
        if not np.isfinite(values).all() or (values < 0).any() or not np.isfinite(pooled) or pooled < 0:
            raise ValueError("Invalid SFFS cache: MSE values must be finite and nonnegative")
        reconstructed = float(np.average(values, weights=expected_counts))
        if not np.isclose(pooled, reconstructed, rtol=1e-10, atol=tolerance):
            raise ValueError("Invalid SFFS cache: pooled MSE does not match fold-weighted MSE")


def _coverage_by_symbol(observations, exclusions, predictions, symbols, start, end,
                        target_limit):
    """Compare each ETF's predicted origins with every expected XNYS session."""
    expected = [item.isoformat() for item in expected_sessions(
        start=pd.Timestamp(start).date(), end=pd.Timestamp(end).date())]
    coverage = {}
    maturity_gaps = []
    for symbol in symbols:
        predicted = {item["origin_date"] for item in predictions if item["symbol"] == symbol}
        observed = observations.loc[observations["symbol"] == symbol].copy()
        observed_origins = {pd.Timestamp(value).date().isoformat(): pd.Timestamp(target).date().isoformat()
                            for value, target in zip(observed["origin_date"], observed["target_date"])}
        symbol_exclusions = exclusions.loc[exclusions.get(
            "symbol", pd.Series(index=exclusions.index, dtype=object)) == symbol].copy()
        exclusion_by_date = {}
        if "origin_date" in symbol_exclusions and "reason" in symbol_exclusions:
            for _, item in symbol_exclusions.iterrows():
                if pd.isna(item["origin_date"]):
                    continue
                key = pd.Timestamp(item["origin_date"]).date().isoformat()
                exclusion_by_date.setdefault(key, []).append({
                    "reason": str(item["reason"]),
                    "feature_id": item.get("feature_id"),
                    "scope": item.get("scope"),
                })
        missed = []
        reason_counts = {}
        for origin in expected:
            if origin in predicted:
                continue
            reasons = exclusion_by_date.get(origin, [])
            if origin in observed_origins and not reasons:
                reasons = [{"reason": "outer_prediction_missing_after_valid_observation"}]
            if not reasons:
                reasons = [{"reason": "no_observation_recorded"}]
            for reason in reasons:
                reason_counts[reason["reason"]] = reason_counts.get(reason["reason"], 0) + 1
            target_unavailable = any(item["reason"] == "future_target_unavailable" for item in reasons)
            if origin in observed_origins:
                target_unavailable = pd.Timestamp(observed_origins[origin]) > pd.Timestamp(target_limit)
            if target_unavailable:
                maturity_gaps.append({"symbol": symbol, "origin_date": origin,
                                      "reason": "25-session target not mature by snapshot end"})
            missed.append({"origin_date": origin, "reasons": reasons})
        coverage[symbol] = {
            "expected_origin_count": len(expected),
            "predicted_origin_count": len(predicted),
            "missing_origin_count": len(missed),
            "unexpected_origins": sorted(predicted - set(expected)),
            "missing_reason_counts": reason_counts,
            "missing_origins": missed,
        }
    return coverage, maturity_gaps


def _annual_refit_blocks(start, end):
    """Return Jan 1 refits and inclusive calendar-year OOS blocks."""
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    blocks = []
    for year in range(start.year, end.year + 1):
        refit = pd.Timestamp(year=year, month=1, day=1)
        full_block_end = pd.Timestamp(year=year, month=12, day=31)
        block_start = max(start, refit)
        block_end = min(end, full_block_end)
        if block_start <= block_end and refit <= end:
            blocks.append({"block": f"{refit.date().isoformat()}_to_{full_block_end.date().isoformat()}",
                           "refit_date": refit,
                           "forecast_start": block_start,
                           "forecast_end": block_end})
    return blocks


def _snapshot_fingerprints(snapshot_dir, close_report, ohlc_report):
    root = Path(snapshot_dir)
    close_rel = close_report.get("versioned_directory")
    close_file = root / close_rel / "historical_snapshot.csv" if close_rel else root / "historical_snapshot.csv"
    close_hash = _hash_file(close_file)
    ohlc_hash = None
    ohlc_rel = (ohlc_report or {}).get("versioned_directory")
    if ohlc_rel:
        ohlc_file = root / ohlc_rel / "ohlc_snapshot.csv"
        if ohlc_file.is_file():
            ohlc_hash = _hash_file(ohlc_file)
    return {"close_snapshot_id": close_report["snapshot_id"],
            "close_sha256": close_hash,
            "ohlc_snapshot_id": (ohlc_report or {}).get("snapshot_id"),
            "ohlc_sha256": ohlc_hash}


def _load_expanding_snapshot_pair(snapshot_dir, trusted_public_keys):
    """Load a hash-validated pair over the archive's declared whole interval.

    Passing explicit sessions is essential for extended archives ending in
    2023: the legacy loader default intentionally validates only through 2022.
    No network fetch or legacy pointer replacement occurs here.
    """
    root = Path(snapshot_dir)
    close_pointer = json.loads((root / "snapshot_report.json").read_text(encoding="utf-8"))
    start = close_pointer.get("start_date")
    end = close_pointer.get("end_date")
    if not start or not end:
        raise ValueError("Snapshot report must declare start_date and end_date")
    sessions = expected_sessions(start=date.fromisoformat(start), end=date.fromisoformat(end))
    close_verified, close_error = True, None
    try:
        close, close_report = load_snapshot(root, sessions=sessions, require_point_in_time=True,
                                            trusted_public_keys=trusted_public_keys)
    except (OSError, ValueError, KeyError) as exc:
        close_verified, close_error = False, str(exc)
        close, close_report = load_snapshot(root, sessions=sessions, require_point_in_time=False,
                                            trusted_public_keys=trusted_public_keys)
    ohlc, ohlc_report, ohlc_verified, ohlc_error = None, None, False, None
    try:
        ohlc, ohlc_report = load_ohlc_snapshot(root, sessions=sessions, require_point_in_time=True,
                                               trusted_public_keys=trusted_public_keys)
        ohlc_verified = True
    except (OSError, ValueError, KeyError) as exc:
        ohlc_error = str(exc)
        try:
            ohlc, ohlc_report = load_ohlc_snapshot(root, sessions=sessions, require_point_in_time=False)
        except (OSError, ValueError, KeyError):
            ohlc, ohlc_report = None, None
    close_report = dict(close_report)
    if close_verified:
        close_report["verified_point_in_time_evidence"] = {"verified": True}
    else:
        close_report["verified_point_in_time_evidence"] = {"verified": False}
        close_report["point_in_time_verification_error"] = close_error
    if ohlc_report is not None:
        ohlc_report = dict(ohlc_report)
        if ohlc_verified:
            ohlc_report["verified_point_in_time_evidence"] = {"verified": True}
        else:
            ohlc_report["verified_point_in_time_evidence"] = {"verified": False}
            ohlc_report["point_in_time_verification_error"] = ohlc_error
    if ohlc is None:
        return close, close_report, ohlc_report, {}
    if close.duplicated(["symbol", "date"]).any() or ohlc.duplicated(["symbol", "date"]).any():
        raise ValueError("Close/OHLC snapshot contains duplicate symbol/date rows")
    close["date"] = pd.to_datetime(close["date"])
    ohlc["date"] = pd.to_datetime(ohlc["date"])
    paired = close.merge(ohlc[["date", "symbol", "adjusted_open", "adjusted_high", "adjusted_low", "adjusted_close"]],
                         on=["date", "symbol"], how="left", suffixes=("", "_ohlc"), validate="one_to_one")
    source_close = pd.to_numeric(paired["adjusted_close"], errors="coerce").to_numpy(dtype=float)
    ohlc_close = pd.to_numeric(paired["adjusted_close_ohlc"], errors="coerce").to_numpy(dtype=float)
    mismatch = np.isfinite(ohlc_close) & ~np.isclose(source_close, ohlc_close, rtol=1e-8, atol=1e-10)
    mismatch_rows = pd.to_datetime(paired["date"]).dt.date < TEST_START
    reasons = {}
    for symbol in SYMBOLS:
        bad_development = mismatch & mismatch_rows.to_numpy() & (paired["symbol"].to_numpy() == symbol)
        if bad_development.any():
            reasons[symbol] = "OHLC adjusted-close differs from close snapshot before 2018; family unavailable"
            paired.loc[paired["symbol"] == symbol,
                       ["adjusted_open", "adjusted_high", "adjusted_low"]] = np.nan
        bad_later = mismatch & ~mismatch_rows.to_numpy() & (paired["symbol"].to_numpy() == symbol)
        paired.loc[paired.index[bad_later],
                   ["adjusted_open", "adjusted_high", "adjusted_low"]] = np.nan
    return paired.drop(columns=["adjusted_close_ohlc"]), close_report, ohlc_report, reasons


def _build_expanding_observations(snapshot):
    """Build all horizon-valid origins, without the legacy 2018 split cut."""
    required = {"date", "symbol", "adjusted_close"}
    if not required <= set(snapshot.columns):
        raise ValueError(f"Snapshot missing columns: {sorted(required - set(snapshot.columns))}")
    frame = snapshot.copy()
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    frame["adjusted_close"] = pd.to_numeric(frame["adjusted_close"], errors="coerce")
    if frame["date"].isna().any() or frame["adjusted_close"].isna().any():
        raise ValueError("Snapshot has missing dates or adjusted closes")
    if frame.duplicated(["symbol", "date"]).any():
        raise ValueError("Snapshot has duplicate symbol/date rows")
    wide = frame.pivot(index="date", columns="symbol", values="adjusted_close").sort_index()
    if set(wide.columns) != set(SYMBOLS) or wide.isna().any().any():
        raise ValueError("Snapshot must contain a complete aligned close history for all ETFs")
    sessions = expected_sessions(wide.index.min().date(), wide.index.max().date())
    if list(wide.index.date) != sessions:
        raise ValueError("Snapshot omits expected trading sessions")
    records, exclusions = [], []
    ids_by_symbol = {}
    date_values = list(wide.index)
    for symbol in SYMBOLS:
        close = wide[symbol].astype(float)
        symbol_frame = frame.loc[frame["symbol"] == symbol].set_index("date").reindex(wide.index)
        dev_mask = wide.index < pd.Timestamp(TEST_START)
        ohlc, ohlc_error = _validated_ohlc(symbol_frame, wide.index, frame.columns,
                                           development_mask=dev_mask)
        definitions = candidate_registry(ohlc_available=ohlc is not None)
        feature_ids = tuple(item.feature_id for item in definitions if item.family != "return_lag")
        ids_by_symbol[symbol] = feature_ids
        built = build_features(close, **(ohlc or {}))
        candidates = built.loc[:, list(feature_ids)]
        prices = close.to_numpy(dtype=float)
        if ohlc is None and any(item.requires_ohlc for item in candidate_registry(ohlc_available=True)):
            exclusions.append({"symbol": symbol, "origin_date": None,
                               "reason": "ohlc_candidate_family_unavailable",
                               "feature_id": "OHLC", "scope": "candidate",
                               "detail": ohlc_error})
        for origin_idx, origin in enumerate(date_values):
            target_idx = origin_idx + 25
            if origin_idx < len(LAG_COLUMNS):
                continue
            if target_idx >= len(date_values):
                exclusions.append({"symbol": symbol, "origin_date": origin.date().isoformat(),
                                   "reason": "future_target_unavailable", "scope": "observation"})
                continue
            values = candidates.iloc[origin_idx].to_numpy(dtype=float)
            if not np.isfinite(values).all():
                exclusions.append({"symbol": symbol, "origin_date": origin.date().isoformat(),
                                   "reason": "missing_common_candidate_feature",
                                   "feature_id": "|".join(candidates.columns[~np.isfinite(values)]),
                                   "scope": "observation"})
                continue
            target_date = date_values[target_idx]
            row = {"symbol": symbol, "origin_date": origin, "target_date": target_date,
                   "target": float(prices[target_idx] / prices[origin_idx] - 1.0)}
            for lag in range(1, len(LAG_COLUMNS) + 1):
                row[f"lag_{lag}"] = float(prices[origin_idx] / prices[origin_idx - lag] - 1.0)
            row.update(dict(zip(candidates.columns, values)))
            records.append(row)
    observations = pd.DataFrame(records)
    observations.attrs["feature_ids_by_symbol"] = ids_by_symbol
    return observations, pd.DataFrame(exclusions)


def run_expanding_cv(snapshot_dir=OUTPUT_DIR, output_root=OUTPUT_DIR, *, config=None,
                     progress=print, start=TEST_START, end=TEST_END,
                     inner_years=3, min_train=MIN_TRAIN_OBSERVATIONS,
                     min_validation=MIN_VALIDATION_OBSERVATIONS,
                     parallel_workers=None, trusted_public_keys=None,
                     fit_fn=None, run_id=None, resume=False,
                     symbols=None, candidate_features_by_symbol=None):
    """Run annual inner-SFFS/OOS fits and a retrospective aggregate final fit.

    Resumption is explicit: pass the run ID of an existing `.staging` folder.
    Only the repository ``fit_model`` is permitted with resume because custom
    callbacks can capture un-fingerprinted model state. ``symbols`` and
    ``candidate_features_by_symbol`` support deterministic small pilots/tests;
    omit them for the production five-instrument full registry workflow.
    """
    config = config or MLPConfig()
    fit_fn = fit_fn or fit_model
    if isinstance(inner_years, bool) or not isinstance(inner_years, int) or inner_years < 1:
        raise ValueError("inner_years must be a positive integer")
    if min_train < 1 or min_validation < 1:
        raise ValueError("min_train and min_validation must be positive")
    if resume and fit_fn is not _BUILTIN_FIT_MODEL:
        raise ValueError("Safe checkpoint resume is restricted to the built-in fit_model")
    symbols = tuple(symbols or SYMBOLS)
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    run_id = str(run_id or uuid.uuid4())
    try:
        run_id = str(uuid.UUID(run_id))
    except (ValueError, AttributeError) as exc:
        raise ValueError("run_id must be a UUID") from exc
    # Versioned namespace prevents this annual run from adopting older monthly
    # or four-month results and their checkpoints.
    staging = output_root / f"expanding-annual-cv-{run_id}.staging"
    destination = output_root / f"expanding-annual-cv-{run_id}"
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite completed run: {destination}")
    if staging.exists() and not resume:
        raise FileExistsError(f"Staging run exists; pass resume=True and its run_id: {staging}")
    staging.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    started_at = datetime.now(timezone.utc)
    state_path = staging / "checkpoint.json"
    try:
        snapshot, close_report, ohlc_report, ohlc_reasons = _load_expanding_snapshot_pair(
            snapshot_dir, trusted_public_keys or {})
        fingerprints = _snapshot_fingerprints(snapshot_dir, close_report, ohlc_report)
        provenance = staging / "provenance"
        provenance.mkdir(parents=True, exist_ok=True)
        close_source_dir = close_report.get("versioned_directory")
        close_source = (Path(snapshot_dir) / close_source_dir / "historical_snapshot.csv"
                        if close_source_dir else Path(snapshot_dir) / "historical_snapshot.csv")
        (provenance / "historical_snapshot.csv").write_bytes(close_source.read_bytes())
        ohlc_source_dir = (ohlc_report or {}).get("versioned_directory")
        if ohlc_source_dir:
            ohlc_source = Path(snapshot_dir) / ohlc_source_dir / "ohlc_snapshot.csv"
            if ohlc_source.is_file():
                (provenance / "ohlc_snapshot.csv").write_bytes(ohlc_source.read_bytes())
        for report_name in ("snapshot_report.json", "ohlc_snapshot_report.json",
                            "paired_snapshot_report.json"):
            source_report = Path(snapshot_dir) / report_name
            if source_report.is_file():
                (provenance / report_name).write_bytes(source_report.read_bytes())
        provenance_hashes = {path.name: _hash_file(path) for path in provenance.iterdir() if path.is_file()}
        observations, exclusions = _build_expanding_observations(snapshot)
        available_by_symbol = observations.attrs.get("feature_ids_by_symbol", {})
        registry_order = [item.feature_id for item in candidate_registry(ohlc_available=True)]
        features_by_symbol = {}
        for symbol in symbols:
            default_ids = list(LAG_COLUMNS) + list(available_by_symbol.get(symbol, ()))
            if candidate_features_by_symbol and symbol in candidate_features_by_symbol:
                requested = list(candidate_features_by_symbol[symbol])
                if not requested or len(set(requested)) != len(requested):
                    raise ValueError(f"Candidate feature override for {symbol} must be non-empty and unique")
                unknown = set(requested) - set(default_ids)
                if unknown:
                    raise ValueError(f"Unknown candidate features for {symbol}: {sorted(unknown)}")
                default_ids = requested
            features_by_symbol[symbol] = default_ids
        blocks = _annual_refit_blocks(start, end)
        if not blocks:
            raise ValueError("The configured outer interval contains no annual refit blocks")
        run_spec = {
            "schema": "annual-expanding-sffs-v3", "snapshot": fingerprints,
            "start": pd.Timestamp(start).date().isoformat(),
            "end": pd.Timestamp(end).date().isoformat(), "inner_years": inner_years,
            "refit_blocks": [{"block": block["block"],
                               "refit_date": block["refit_date"].date().isoformat(),
                               "forecast_start": block["forecast_start"].date().isoformat(),
                               "forecast_end": block["forecast_end"].date().isoformat()}
                              for block in blocks],
            "min_train": min_train, "min_validation": min_validation,
            "features_by_symbol": features_by_symbol,
            "feature_registry_order": registry_order,
            "configuration": config.as_dict(), "return_definition": RETURN_DEFINITION,
            "fit_callable": f"{getattr(fit_fn, '__module__', '')}.{getattr(fit_fn, '__qualname__', type(fit_fn).__name__)}",
            "close_point_in_time_verified": close_report.get("verified_point_in_time_evidence", {}).get("verified") is True,
            "implementation_sha256": {
                name: _hash_file(Path(__file__).with_name(name))
                for name in ("expanding.py", "dataset.py", "features.py", "selection.py", "model.py", "snapshot.py")
            },
        }
        fingerprint = hashlib.sha256(json.dumps(run_spec, sort_keys=True,
                                                 separators=(",", ":"), default=_json_default).encode()).hexdigest()
        if state_path.exists():
            if not resume:
                raise FileExistsError("Existing checkpoint requires explicit resume=True")
            state = json.loads(state_path.read_text(encoding="utf-8"))
            if (state.get("schema") != "annual-expanding-checkpoint-v3"
                    or state.get("fingerprint") != fingerprint or state.get("run_id") != run_id):
                raise ValueError("Checkpoint fingerprint/run ID mismatch; refusing resume")
        else:
            if resume:
                raise FileNotFoundError(f"No checkpoint to resume in {staging}")
            state = {"schema": "annual-expanding-checkpoint-v3", "run_id": run_id,
                     "fingerprint": fingerprint, "run_spec": run_spec,
                     "status": "in_progress", "completed_blocks": {},
                     "completed_final_models": {}}
            _atomic_json(state_path, state)

        close_verified = close_report.get("verified_point_in_time_evidence", {}).get("verified") is True
        ohlc_verified = (ohlc_report or {}).get("verified_point_in_time_evidence", {}).get("verified") is True
        uses_ohlc_features = any(
            definition.requires_ohlc and any(definition.feature_id in features_by_symbol.get(symbol, ())
                                             for symbol in symbols)
            for definition in candidate_registry(ohlc_available=True))
        point_in_time_validated = bool(close_verified and (ohlc_verified or not uses_ohlc_features))
        data_mode = "verified_point_in_time" if point_in_time_validated else "exploratory_unverified"
        limitation = None if point_in_time_validated else (
            "Yahoo Finance history does not prove when values first became available; "
            "this is exploratory and not a point-in-time validated finding.")
        all_block_results = {symbol: [] for symbol in symbols}
        missing_blocks = {symbol: [] for symbol in symbols}
        all_oos_predictions = []
        target_limit = pd.Timestamp(close_report["end_date"])
        for symbol in symbols:
            rows = observations.loc[observations["symbol"] == symbol].copy()
            columns = features_by_symbol[symbol]
            missing = set(columns) - set(rows.columns)
            if missing:
                raise ValueError(f"Missing feature columns for {symbol}: {sorted(missing)}")
            for block_info in blocks:
                block = block_info["block"]
                refit_date = block_info["refit_date"]
                block_start = block_info["forecast_start"]
                block_end = block_info["forecast_end"]
                key = f"{symbol}:{block}"
                block_dir = staging / "annual_blocks"
                block_path = block_dir / f"{symbol}_{block}.json"
                selection_cache_path = staging / "annual_block_checkpoints" / f"{symbol}_{block}.json"
                if key in state["completed_blocks"]:
                    checkpoint_entry = state["completed_blocks"][key]
                    if (checkpoint_entry.get("path") != f"annual_blocks/{block_path.name}"
                            or not block_path.is_file()
                            or _hash_file(block_path) != checkpoint_entry.get("sha256")):
                        raise ValueError(f"Completed refit-block artifact failed identity/hash check: {key}")
                    saved = json.loads(block_path.read_text(encoding="utf-8"))
                    result = saved.get("result", {})
                    block_predictions = saved.get("predictions", [])
                    if (result.get("symbol") != symbol or result.get("block") != block
                            or result.get("refit_date") != refit_date.date().isoformat()
                            or result.get("oos_observations") != checkpoint_entry.get("row_count")
                            or len(block_predictions) != checkpoint_entry.get("row_count")
                            or result.get("oos_mse") != checkpoint_entry.get("oos_mse")
                            or any(row.get("symbol") != symbol or row.get("block") != block
                                   or pd.Timestamp(row["target_date"]) > pd.Timestamp(close_report["end_date"])
                                   or not (block_start <= pd.Timestamp(row["origin_date"]) <= block_end)
                                   or pd.Timestamp(row["target_date"]) <= pd.Timestamp(row["origin_date"])
                                   for row in block_predictions)):
                        raise ValueError(f"Completed refit-block artifact failed schema/range/count checks: {key}")
                    all_block_results[symbol].append(saved["result"])
                    all_oos_predictions.extend(block_predictions)
                    continue
                cutoff = refit_date
                train_rows = rows.loc[(pd.to_datetime(rows["origin_date"]) >= MODEL_HISTORY_START) &
                                      (pd.to_datetime(rows["target_date"]) < cutoff)].copy()
                test_rows = rows.loc[(pd.to_datetime(rows["origin_date"]) >= block_start) &
                                     (pd.to_datetime(rows["origin_date"]) <= block_end) &
                                     (pd.to_datetime(rows["origin_date"]) <= pd.Timestamp(end)) &
                                     (pd.to_datetime(rows["target_date"]) <= target_limit)].copy()
                if test_rows.empty:
                    missing_blocks[symbol].append({
                        "block": block,
                        "refit_date": refit_date.date().isoformat(),
                        "reason": "no fully matured 25-session targets available by snapshot end",
                        "snapshot_end": target_limit.date().isoformat(),
                    })
                    continue
                folds = build_inner_purged_folds(
                    rows, cutoff, years_back=inner_years,
                    min_train=min_train, min_validation=min_validation)
                if train_rows.empty:
                    raise ValueError(f"No matured training observations for {symbol} at {refit_date.date()}")
                cache_items = None
                if selection_cache_path.exists():
                    cached = json.loads(selection_cache_path.read_text(encoding="utf-8"))
                    if cached.get("fingerprint") != fingerprint or cached.get("block_key") != key:
                        raise ValueError(f"Incompatible SFFS cache for block {key}")
                    cache_items = cached.get("evaluations", [])
                    _validate_selection_cache(cache_items, folds, columns)

                def save_selection(items, target=selection_cache_path, cache_key=key):
                    _atomic_json(target, {"fingerprint": fingerprint, "block_key": cache_key,
                                          "evaluations": items})

                def report_selection_progress(done, total, fit_count, current_symbol=symbol,
                                              current_block=block):
                    if progress:
                        progress(f"[{current_symbol} block {current_block}] inner SFFS subsets {done}/{total}; fold fits {fit_count}")

                feature_columns = {feature: feature for feature in columns}
                order_index = {feature: i for i, feature in enumerate(registry_order)}
                selection = select_features(
                    folds, feature_columns, config=config, fit_fn=fit_fn,
                    cached_evaluations=cache_items, checkpoint=save_selection,
                    parallel_workers=parallel_workers,
                    progress=report_selection_progress if progress else None,
                    feature_order=lambda feature: order_index.get(feature, len(order_index)))
                selected = selection["selected_features"]
                block_model, fit_warnings = fit_fn(
                    train_rows[selected], train_rows["target"].to_numpy(dtype=float), config)
                prediction = np.asarray(block_model.predict(test_rows[selected]), dtype=float)
                actual = test_rows["target"].to_numpy(dtype=float)
                if (not np.isfinite(prediction).all() or not np.isfinite(actual).all()):
                    raise ValueError(f"Non-finite complete-case OOS values for {key}")
                mse = float(np.mean((actual - prediction) ** 2))
                prediction_records = []
                for (_, row), predicted in zip(test_rows.iterrows(), prediction):
                    prediction_records.append({
                        "symbol": symbol, "block": block,
                        "refit_date": refit_date.date().isoformat(),
                        "block_start": block_start.date().isoformat(),
                        "block_end": block_end.date().isoformat(),
                        "origin_date": pd.Timestamp(row["origin_date"]).date().isoformat(),
                        "target_date": pd.Timestamp(row["target_date"]).date().isoformat(),
                        "actual_target": float(row["target"]),
                        "predicted_target": float(predicted),
                    })
                result = {
                    "symbol": symbol, "block": block,
                    "refit_date": refit_date.date().isoformat(),
                    "block_start": block_start.date().isoformat(),
                    "block_end": block_end.date().isoformat(),
                    "training_observations": int(len(train_rows)),
                    "training_target_end": pd.to_datetime(train_rows["target_date"]).max().date().isoformat(),
                    "oos_observations": int(len(test_rows)), "oos_mse": mse,
                    "selected_features": selected,
                    "selection_artifact": f"annual_block_checkpoints/{selection_cache_path.name}",
                    "selection_artifact_sha256": _hash_file(selection_cache_path),
                    "inner_fold_metadata": [fold["metadata"] for fold in folds],
                    "sffs_set_count": int(selection["set_count"]),
                    "sffs_fit_count": int(selection["fit_count"]),
                    "sffs_parallel_workers": int(selection["parallel_workers"]),
                    "sffs_parallel_backend": selection["parallel_backend"],
                    "block_fit_warnings": list(fit_warnings),
                }
                _atomic_json(block_path, {"result": result, "predictions": prediction_records})
                state["completed_blocks"][key] = {
                    "path": f"annual_blocks/{block_path.name}", "sha256": _hash_file(block_path),
                    "oos_mse": mse, "row_count": len(prediction_records),
                    "first_origin": prediction_records[0]["origin_date"],
                    "last_origin": prediction_records[-1]["origin_date"],
                    "last_target": prediction_records[-1]["target_date"],
                }
                state["status"] = "in_progress"
                _atomic_json(state_path, state)
                all_block_results[symbol].append(result)
                all_oos_predictions.extend(prediction_records)
                if progress:
                    progress(f"[{symbol} block {block}] selected {selected}; OOS MSE={mse:.6g}")

        coverage_report, maturity_gaps = _coverage_by_symbol(
            observations, exclusions, all_oos_predictions, symbols, start, end, target_limit)
        _atomic_json(staging / "coverage.json", coverage_report)
        state["coverage"] = coverage_report
        if maturity_gaps:
            state.update({"status": "incomplete",
                          "failure_reason": "Outer 25-session targets are not mature for every requested origin",
                          "target_maturity_gaps": maturity_gaps})
            _atomic_json(state_path, state)
            raise ValueError(f"OOS window lacks matured targets for {len(maturity_gaps)} forecast origins; "
                             f"see {staging / 'coverage.json'}")

        symbols_report = {}
        final_fit_count = 0
        final_train_predictions = []
        for symbol in symbols:
            block_results = sorted(all_block_results[symbol], key=lambda item: item["block"])
            if not block_results:
                raise ValueError(f"No outer refit block produced predictions for {symbol}")
            aggregation = aggregate_refit_features(block_results,
                                                    features_by_symbol[symbol])
            final_features = aggregation["selected_features"]
            rows = observations.loc[observations["symbol"] == symbol].copy()
            matured = rows.loc[(pd.to_datetime(rows["origin_date"]) >= MODEL_HISTORY_START) &
                               (pd.to_datetime(rows["origin_date"]) <= pd.Timestamp(end)) &
                               (pd.to_datetime(rows["target_date"]) <= target_limit)].copy()
            if matured.empty:
                raise ValueError(f"No matured labels available for final fit: {symbol}")
            model_path = staging / "models" / f"{symbol}.joblib"
            # Do not deserialize checkpointed pickle/joblib artifacts on resume.
            # Refit the small set of final models deterministically instead.
            model, warnings_seen = fit_fn(matured[final_features],
                                          matured["target"].to_numpy(dtype=float), config)
            _atomic_joblib(model_path, model)
            final_metadata = {
                "selected_features": final_features,
                "training_observations": int(len(matured)),
                "model_history_start": MODEL_HISTORY_START.date().isoformat(),
                "origin_start": pd.to_datetime(matured["origin_date"]).min().date().isoformat(),
                "origin_end": pd.to_datetime(matured["origin_date"]).max().date().isoformat(),
                "target_end": pd.to_datetime(matured["target_date"]).max().date().isoformat(),
                "available_after": pd.to_datetime(matured["target_date"]).max().date().isoformat(),
                "configuration": config.as_dict(), "fit_warnings": list(warnings_seen),
                "model_artifact": f"models/{symbol}.joblib",
                "model_sha256": _hash_file(model_path),
            }
            state["completed_final_models"][symbol] = final_metadata
            _atomic_json(state_path, state)
            final_fit_count += 1
            fitted = np.asarray(model.predict(matured[final_features]), dtype=float)
            for (_, row), predicted in zip(matured.iterrows(), fitted):
                final_train_predictions.append({"symbol": symbol,
                                                "origin_date": pd.Timestamp(row["origin_date"]).date().isoformat(),
                                                "target_date": pd.Timestamp(row["target_date"]).date().isoformat(),
                                                "actual_target": float(row["target"]),
                                                "predicted_target": float(predicted)})
            symbols_report[symbol] = {
                "candidate_features": features_by_symbol[symbol],
                "annual_block_evaluations": block_results,
                "missing_annual_blocks": missing_blocks[symbol],
                "feature_aggregation": aggregation,
                "final_fit": final_metadata,
            }
        if not state["completed_final_models"] or set(state["completed_final_models"]) != set(symbols):
            raise AssertionError("Not all final instrument models were fitted and checkpointed")

        pd.DataFrame(all_oos_predictions).to_csv(staging / "annual_block_predictions.csv", index=False)
        if pd.DataFrame(all_oos_predictions).duplicated(["symbol", "origin_date"]).any():
            raise AssertionError("An outer forecast origin was predicted more than once")
        pd.DataFrame(final_train_predictions).to_csv(staging / "final_fit_predictions_in_sample.csv", index=False)
        exclusions.to_csv(staging / "exclusions.csv", index=False)
        unscorable_end_origins = {}
        if {"symbol", "origin_date", "reason"} <= set(exclusions.columns):
            origin_dates = pd.to_datetime(exclusions["origin_date"], errors="coerce")
            end_mask = ((exclusions["reason"] == "future_target_unavailable") &
                        origin_dates.between(pd.Timestamp(start), pd.Timestamp(end), inclusive="both"))
            for symbol in symbols:
                unscorable_end_origins[symbol] = int(((exclusions["symbol"] == symbol) & end_mask).sum())
        else:
            unscorable_end_origins = {symbol: 0 for symbol in symbols}
        report = {
            "run_id": run_id,
            "schema": "annual-expanding-cv-results-v3",
            "status": "complete" if all(
                value["missing_origin_count"] == 0 and not value["unexpected_origins"]
                for value in coverage_report.values()) else "incomplete",
            "run_fingerprint": fingerprint,
            "started_at_utc": started_at.isoformat(),
            "finished_at_utc": datetime.now(timezone.utc).isoformat(),
            "elapsed_seconds": time.monotonic() - started,
            "snapshot_interval": {"start": close_report.get("start_date"),
                                  "end": close_report.get("end_date")},
            "snapshot_fingerprints": fingerprints,
            "provenance_archive_sha256": provenance_hashes,
            "data_mode": data_mode, "point_in_time_validated": point_in_time_validated,
            "point_in_time_evidence": {"close_verified": close_verified,
                                       "ohlc_verified": ohlc_verified,
                                       "ohlc_features_used": uses_ohlc_features},
            "point_in_time_limitation": limitation,
            "return_definition": RETURN_DEFINITION,
            "return_definition_metadata": RETURN_DEFINITION_METADATA,
            "outer_window": {"start": pd.Timestamp(start).date().isoformat(),
                             "end": pd.Timestamp(end).date().isoformat(),
                             "target_maturity_end": target_limit.date().isoformat(),
                             "annual_refit_schedule": "One refit on Jan 1; each fit predicts all valid origins through Dec 31",
                             "requested_annual_block_count": len(blocks),
                             "annual_blocks": [{"block": block["block"],
                                               "refit_date": block["refit_date"].date().isoformat(),
                                               "forecast_start": block["forecast_start"].date().isoformat(),
                                               "forecast_end": block["forecast_end"].date().isoformat()}
                                              for block in blocks],
                             "coverage_status": ("complete" if all(
                                 value["missing_origin_count"] == 0 and not value["unexpected_origins"]
                                 for value in coverage_report.values()) else "incomplete"),
                             "coverage_by_symbol": coverage_report,
                             "unscorable_origins_near_end_by_symbol": unscorable_end_origins,
                             "evaluated_annual_block_count_by_symbol": {
                                 symbol: len(all_block_results[symbol]) for symbol in symbols},
                             "last_available_forecast_origin": max(
                                 (item["origin_date"] for item in all_oos_predictions), default=None),
                             "last_target_date": max(
                                 (item["target_date"] for item in all_oos_predictions), default=None),
                             "final_fit_available_after": max(
                                 (result["final_fit"]["available_after"] for result in symbols_report.values()),
                                 default=None),
                             "note": "Origins near the data end are omitted unless all 25 future sessions exist."},
            "inner_validation": {"method": "all annual expanding folds since 2015 plus available current-year history",
                                 "minimum_prior_years": inner_years,
                                 "model_history_start": MODEL_HISTORY_START.date().isoformat(),
                                 "first_2015_validation_origin": "2015-10-01 (first three quarters are training warmup)",
                                 "purge_rule": "train target_date < validation first origin; every inner target_date < outer refit cutoff"},
            "outer_metric_summary": {
                "equal_weighted_mean_annual_block_oos_mse_by_symbol": {
                    symbol: float(np.mean([item["oos_mse"] for item in all_block_results[symbol]]))
                    for symbol in symbols},
                "weighting": "one equally weighted score per evaluated annual block; annual block MSE uses all finite valid origins in that year"},
            "feature_aggregation_rule": AGGREGATION_RULE,
            "oos_interpretation": "Annual outer scores are not an independent test of the retrospective top-year-block feature aggregation.",
            "compute": {"model": "sklearn MLPRegressor + StandardScaler", "device": "This workflow has no GPU implementation; no CPU/GPU speed benchmark was run.",
                        "parallelism": "one instrument at a time; SFFS candidate/fold fits use the memory- and CPU-limited worker pool; no nested pools",
                        "available_cpu_count": _available_cpu_count(),
                        "requested_parallel_workers": parallel_workers},
            "selection_method": "annual inner purged expanding-window SFFS",
            "final_fit_count": final_fit_count,
            "symbols": symbols_report,
            "artifacts": {"annual_block_predictions": "annual_block_predictions.csv",
                          "final_fit_predictions_in_sample": "final_fit_predictions_in_sample.csv",
                          "exclusions": "exclusions.csv", "models_dir": "models",
                          "annual_block_checkpoints_dir": "annual_block_checkpoints",
                          "annual_blocks_dir": "annual_blocks",
                          "provenance": "provenance", "coverage": "coverage.json"},
            "caveats": [
                "Yahoo historical snapshots do not establish original availability time unless a trusted signed PIT attestation is present.",
                "The 2018-2022 annual outer OOS scores inform retrospective feature aggregation and therefore are not independent validation of that aggregated set.",
                "Overlapping 25-session targets make adjacent forecast errors statistically dependent.",
                "The final models use origins from 2015-01-01 through the configured origin end; labels must mature by the snapshot end. Saved in-sample predictions are not generalization estimates.",
                "All annual-block SFFS/training and final-fit origins begin on 2015-01-01; earlier prices are only causal feature warmup.",
            ],
        }
        _atomic_json(staging / "report.json", report)
        state["status"] = "completed" if report["outer_window"]["coverage_status"] == "complete" else "coverage_incomplete"
        state["report_sha256"] = _hash_file(staging / "report.json")
        _atomic_json(state_path, state)
        os.replace(staging, destination)
        return report, pd.read_csv(destination / "annual_block_predictions.csv"), destination
    except BaseException as exc:
        if staging.exists():
            state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {}
            state.update({"status": "incomplete", "last_error": f"{type(exc).__name__}: {exc}"})
            _atomic_json(state_path, state)
        raise
