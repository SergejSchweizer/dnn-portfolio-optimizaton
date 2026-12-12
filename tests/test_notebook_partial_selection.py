import hashlib
import itertools
import json
from pathlib import Path

import pandas as pd
import pytest

from etf_prices import study
from etf_prices.mlp import config as mlp_config
from etf_prices.mlp import dataset, pipeline


def _cached(candidates, validation_count=2):
    rows = []
    for size in range(1, len(candidates) + 1):
        for features in itertools.combinations(candidates, size):
            value = 0.001 / size
            rows.append({"features": list(features), "fold_mse": [value],
                         "pooled_mse": value, "fold_validation_counts": [validation_count],
                         "warnings": [], "warning_fit_count": 0})
    return rows


def _fixture(monkeypatch, tmp_path):
    symbols = ("SPY", "TLT")
    columns = ("lag_1", "lag_2")
    monkeypatch.setattr(mlp_config, "SYMBOLS", symbols)
    monkeypatch.setattr(mlp_config, "VALIDATION_YEARS", (2015,))
    monkeypatch.setattr(mlp_config, "MIN_TRAIN_OBSERVATIONS", 1)
    monkeypatch.setattr(mlp_config, "MIN_VALIDATION_OBSERVATIONS", 1)
    monkeypatch.setattr(dataset, "LAG_COLUMNS", list(columns))
    monkeypatch.setattr(dataset, "make_observations", lambda *_a, **_k: (observations.copy(), pd.DataFrame()))
    monkeypatch.setattr("etf_prices.mlp.features.candidate_registry", lambda **_k: [])

    observations = pd.DataFrame([
        {"symbol": symbol, "origin_date": pd.Timestamp("2015-01-02") + pd.Timedelta(days=i),
         "target_date": pd.Timestamp("2015-01-05") + pd.Timedelta(days=i), "target": 0.1,
         "split": "development", "lag_1": 1. + i, "lag_2": 2. + i, "extra": 3. + i}
        for symbol in symbols for i in range(2)
    ])
    observations.attrs["feature_ids_by_symbol"] = {symbol: ("extra",) for symbol in symbols}

    def folds(frame, **_kwargs):
        return [{"train": frame.iloc[:1].copy(), "validation": frame.iloc[:2].copy(),
                 "metadata": {"fold": 2015, "train_rows": 1, "validation_rows": 2}}]
    monkeypatch.setattr("etf_prices.mlp.folds.build_folds", folds)

    snapshot_dir = tmp_path / "paired_snapshots" / "pair-1"
    close_dir, ohlc_dir = snapshot_dir / "close", snapshot_dir / "ohlc"
    close_dir.mkdir(parents=True)
    ohlc_dir.mkdir(parents=True)
    (close_dir / "historical_snapshot.csv").write_text("close")
    (ohlc_dir / "ohlc_snapshot.csv").write_text("ohlc")
    close_hash = hashlib.sha256(b"close").hexdigest()
    ohlc_hash = hashlib.sha256(b"ohlc").hexdigest()
    close = {"snapshot_id": "pair-1", "versioned_directory": "close",
             "verified_point_in_time_evidence": {"verified": False}}
    ohlc = {"snapshot_id": "pair-1", "versioned_directory": "ohlc",
            "verified_point_in_time_evidence": {"verified": False}}
    monkeypatch.setattr(study, "_paired_snapshot_directory", lambda *_a, **_k:
                        (snapshot_dir, {"pair_id": "pair-1", "close_snapshot_id": "pair-1",
                         "ohlc_snapshot_id": "pair-1", "close_sha256": close_hash,
                         "ohlc_sha256": ohlc_hash}))
    monkeypatch.setattr(pipeline, "_extended_snapshot_pair",
                        lambda *_a, **_k: (pd.DataFrame(), close, ohlc, {}))

    config = mlp_config.MLPConfig()
    all_folds = {symbol: folds(observations.loc[observations.symbol == symbol]) for symbol in symbols}
    candidates = {symbol: [*columns, "extra"] for symbol in symbols}
    components = {
        "schema": "extended-sffs-run-v1",
        "return_definition": mlp_config.RETURN_DEFINITION,
        "return_definition_metadata": mlp_config.RETURN_DEFINITION_METADATA,
        "inputs": {"close_snapshot_sha256": close_hash, "ohlc_snapshot_sha256": ohlc_hash,
                   "close_snapshot_id": "pair-1", "ohlc_snapshot_id": "pair-1"},
        "point_in_time_validation": {"data_mode": "exploratory_unverified",
                                      "close_verified": False, "ohlc_verified": False,
                                      "ohlc_features_used": False},
        "candidates": candidates, "feature_definitions": {},
        "implementation_sha256": pipeline._implementation_fingerprints(),
        "fit_callable": pipeline._callable_fingerprint(pipeline.fit_model),
        "folds": {symbol: pipeline._fold_fingerprint(value) for symbol, value in all_folds.items()},
        "configuration": config.as_dict(), "seed": mlp_config.SEED,
        "selection_years": [2015], "min_train": 1, "min_validation": 1,
        "selection_algorithm": "sffs-feature-id-v1", "python": __import__("platform").python_version(),
        "sklearn": pipeline.sklearn.__version__, "yfinance": pipeline.yfinance.__version__,
    }
    fingerprint = hashlib.sha256(json.dumps(
        components, sort_keys=True, separators=(",", ":"),
        default=pipeline._json_default).encode()).hexdigest()
    checkpoint_path = tmp_path / "extended_checkpoints" / f"{fingerprint}.json"
    checkpoint_path.parent.mkdir()
    run_id = "run-1"
    checkpoint = {"schema": "extended-sffs-checkpoint-v2", "fingerprint": fingerprint,
                  "fingerprint_components": components, "run_id": run_id,
                  "status": "in_progress", "evaluations": {
                      "SPY:extended": _cached([*columns, "extra"]),
                      "SPY:lag_only": _cached(list(columns)),
                      "TLT:extended": [],
                  }}
    checkpoint_path.write_text(json.dumps(checkpoint))
    status_path = tmp_path / "extended_run_status.json"
    status_path.write_text(json.dumps({"status": "in_progress", "run_id": run_id,
                                       "run_fingerprint": fingerprint,
                                       "checkpoint_path": str(checkpoint_path),
                                       "snapshot_dir": str(snapshot_dir)}))
    monkeypatch.setattr(study, "trusted_point_in_time_keys", lambda: {})
    return {"mlp_data_dir": tmp_path}, checkpoint_path, checkpoint, status_path


def test_partial_selection_replays_only_completed_pair_without_fitting_or_writing(monkeypatch, tmp_path):
    inputs, checkpoint_path, _, status_path = _fixture(monkeypatch, tmp_path)
    before = {path: path.read_bytes() for path in (checkpoint_path, status_path)}
    monkeypatch.setattr(pipeline, "run_extended_experiment", lambda *_a, **_k: pytest.fail("runner called"))

    result = study.load_partial_extended_selections(inputs)

    assert result["status"] == "in_progress"
    assert result["data_mode"] == "exploratory_unverified"
    assert [row["symbol"] for row in result["selections"]] == ["SPY", "SPY"]
    assert [row["mode"] for row in result["selections"]] == ["extended", "lag_only"]
    assert result["selections"][0]["features"]
    assert {path: path.read_bytes() for path in before} == before


def test_partial_selection_fails_closed_when_cached_subset_is_missing(monkeypatch, tmp_path):
    inputs, checkpoint_path, checkpoint, _ = _fixture(monkeypatch, tmp_path)
    checkpoint["evaluations"]["SPY:extended"].pop()
    checkpoint_path.write_text(json.dumps(checkpoint))

    result = study.load_partial_extended_selections(inputs)

    assert result["status"] == "unavailable"
    assert "Cache miss" in result["reason"]
    assert result.get("selections", []) == []


@pytest.mark.parametrize("tamper", ["fingerprint", "run_id", "snapshot_hash", "fold_metrics"])
def test_partial_selection_rejects_tampered_checkpoint(monkeypatch, tmp_path, tamper):
    inputs, checkpoint_path, checkpoint, status_path = _fixture(monkeypatch, tmp_path)
    if tamper == "fingerprint":
        checkpoint["fingerprint_components"]["configuration"]["max_iter"] += 1
    elif tamper == "run_id":
        checkpoint["run_id"] = "different-run"
    elif tamper == "snapshot_hash":
        checkpoint["fingerprint_components"]["inputs"]["close_snapshot_sha256"] = "bad-hash"
    else:
        checkpoint["evaluations"]["SPY:extended"][0]["fold_validation_counts"] = [99]
    checkpoint_path.write_text(json.dumps(checkpoint))

    result = study.load_partial_extended_selections(inputs)

    assert result["status"] == "unavailable"
    assert "withheld" in result["reason"]


def test_partial_selection_does_not_show_current_unfinished_etf(monkeypatch, tmp_path):
    inputs, checkpoint_path, checkpoint, _ = _fixture(monkeypatch, tmp_path)
    checkpoint["evaluations"].pop("TLT:extended")
    checkpoint_path.write_text(json.dumps(checkpoint))

    result = study.load_partial_extended_selections(inputs)

    assert result["status"] == "in_progress"
    assert result["selections"] == []


def test_every_notebook_code_cell_compiles():
    import nbformat

    notebook_path = Path(__file__).resolve().parents[1] / "notebooks/etf_study.ipynb"
    notebook = nbformat.read(notebook_path, as_version=4)
    for index, cell in enumerate(notebook.cells):
        if cell.cell_type == "code":
            compile(cell.source, f"{notebook_path}:cell-{index}", "exec")
