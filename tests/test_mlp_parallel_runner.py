import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from etf_prices.mlp.parallel_runner import (
    _snapshot_identity,
    _validate_child_destination,
    calculate_resource_plan,
    run_parallel_expanding_cv,
)


def _write_child_report(snapshot_dir, symbol, child_output, child_id, start, end):
    destination = Path(child_output) / f"expanding-annual-cv-{child_id}"
    (destination / "models").mkdir(parents=True, exist_ok=True)
    (destination / "annual_blocks").mkdir()
    (destination / "annual_block_checkpoints").mkdir()
    for name in ("annual_block_predictions.csv", "final_fit_predictions_in_sample.csv",
                 "exclusions.csv", "coverage.json"):
        (destination / name).write_text("artifact")
    model_path = destination / "models" / f"{symbol}.joblib"
    model_path.write_bytes(b"trusted-test-model")
    completed_blocks = {}
    annual_block_evaluations = []
    for year in range(2018, 2023):
        block_name = f"{year}-01-01_to_{year}-12-31"
        block = f"{symbol}:{block_name}"
        selection_rel = f"annual_block_checkpoints/{symbol}_{block_name}.json"
        block_rel = f"annual_blocks/{symbol}_{block_name}.json"
        selection_path = destination / selection_rel
        selection_path.write_text("selection")
        block_path = destination / block_rel
        block_path.write_text("block")
        annual_block_evaluations.append({
            "block": block_name, "selection_artifact": selection_rel,
            "selection_artifact_sha256": hashlib.sha256(selection_path.read_bytes()).hexdigest(),
        })
        completed_blocks[block] = {
            "path": block_rel, "sha256": hashlib.sha256(block_path.read_bytes()).hexdigest(),
        }
    report = {
        "schema": "annual-expanding-cv-results-v3", "run_id": child_id,
        "status": "complete", "snapshot_fingerprints": {
            "close_snapshot_id": None,
            "close_sha256": _snapshot_identity(snapshot_dir)["close_sha256"],
            "ohlc_snapshot_id": None, "ohlc_sha256": None,
        },
        "artifacts": {"annual_block_predictions": "annual_block_predictions.csv",
                      "final_fit_predictions_in_sample": "final_fit_predictions_in_sample.csv",
                      "exclusions": "exclusions.csv", "coverage": "coverage.json",
                      "models_dir": "models"},
        "outer_window": {"start": start, "end": end, "coverage_status": "complete",
                          "coverage_by_symbol": {symbol: {"missing_origin_count": 0,
                                                           "unexpected_origins": []}}},
        "symbols": {symbol: {"final_fit": {
            "model_artifact": f"models/{symbol}.joblib",
            "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
        }, "annual_block_evaluations": annual_block_evaluations}},
    }
    report_path = destination / "report.json"
    report_path.write_text(json.dumps(report))
    (destination / "checkpoint.json").write_text(json.dumps({
        "run_id": child_id, "status": "completed",
        "report_sha256": hashlib.sha256(report_path.read_bytes()).hexdigest(),
        "completed_blocks": completed_blocks,
        "completed_final_models": {symbol: {
            "model_artifact": f"models/{symbol}.joblib",
            "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
        }},
    }))
    return report_path


def test_resource_plan_shares_cpu_and_memory_budget():
    plan = calculate_resource_plan(
        cpu_count=20, memory_budget_bytes=12_000,
        symbol_count=5, worker_memory_bytes=1_000,
        run_overhead_bytes=1_000, safety_fraction=0.0,
    )
    assert plan["concurrent_symbols"] == 5
    assert plan["parallel_workers_per_symbol"] == 1
    assert plan["estimated_total_cpu_processes"] <= 20
    assert plan["estimated_total_memory_bytes"] <= 12_000


def test_parallel_runner_isolates_children_and_resume_skips_verified_complete(tmp_path):
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    (snapshot / "historical_snapshot.csv").write_text("date,symbol,adjusted_close\n")
    calls = []

    def fake_worker(symbol, snapshot_dir, child_output, child_id, workers,
                    start, end, resume, features=None, inner_years=3,
                    min_train=100, min_validation=20):
        calls.append((symbol, child_output, workers, resume))
        report_path = _write_child_report(snapshot_dir, symbol, child_output, child_id, start, end)
        return {"report_path": str(report_path),
                "report_sha256": hashlib.sha256(report_path.read_bytes()).hexdigest(),
                "run_id": child_id, "status": "complete"}

    parent = run_parallel_expanding_cv(
        snapshot, tmp_path / "out", run_id="8c18c19d-b9a2-4c48-9ae3-2d13d42f4896",
        symbols=("SPY", "TLT"), cpu_count=8, memory_budget_bytes=20_000,
        worker_memory_bytes=1_000, run_overhead_bytes=1_000, worker_fn=fake_worker,
        executor_factory=ThreadPoolExecutor, progress=None,
    )
    assert {item[0] for item in calls} == {"SPY", "TLT"}
    assert len({item[1] for item in calls}) == 2
    manifest = json.loads(parent.read_text())
    assert manifest["status"] == "complete"
    assert manifest["resource_plan"]["estimated_total_cpu_processes"] <= 8

    calls.clear()
    resumed = run_parallel_expanding_cv(
        snapshot, tmp_path / "out", run_id="8c18c19d-b9a2-4c48-9ae3-2d13d42f4896",
        symbols=("SPY", "TLT"), cpu_count=8, memory_budget_bytes=20_000,
        worker_memory_bytes=1_000, run_overhead_bytes=1_000, worker_fn=fake_worker,
        executor_factory=ThreadPoolExecutor, resume=True, progress=None,
    )
    assert resumed == parent
    assert calls == []
    manifest = json.loads(parent.read_text())
    child_report = Path(manifest["symbols_state"]["SPY"]["report_path"])
    (child_report.parent / "annual_block_predictions.csv").write_text("tampered")
    with pytest.raises(ValueError, match="Completed child artifact validation failed"):
        run_parallel_expanding_cv(
            snapshot, tmp_path / "out", run_id="8c18c19d-b9a2-4c48-9ae3-2d13d42f4896",
            symbols=("SPY", "TLT"), cpu_count=8, memory_budget_bytes=20_000,
            worker_memory_bytes=1_000, run_overhead_bytes=1_000, worker_fn=fake_worker,
            executor_factory=ThreadPoolExecutor, resume=True, progress=None,
        )


def test_parallel_runner_records_failure_and_resumes_only_failed_child(tmp_path):
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    calls = []

    def worker(symbol, snapshot_dir, child_output, child_id, workers,
               start, end, resume, features=None, inner_years=3,
               min_train=100, min_validation=20):
        calls.append((symbol, resume))
        if symbol == "TLT" and not resume:
            (Path(child_output) / f"expanding-annual-cv-{child_id}.staging").mkdir(
                parents=True, exist_ok=True)
            raise RuntimeError("synthetic failure")
        report = _write_child_report(snapshot_dir, symbol, child_output, child_id, start, end)
        return {"report_path": str(report),
                "report_sha256": hashlib.sha256(report.read_bytes()).hexdigest(),
                "run_id": child_id, "status": "complete"}

    args = dict(
        snapshot_dir=snapshot, output_root=tmp_path / "out",
        run_id="aa207eca-fefa-4af0-9945-1f00b5f00742", symbols=("SPY", "TLT"),
        cpu_count=8, memory_budget_bytes=20_000, worker_memory_bytes=1_000,
        run_overhead_bytes=1_000, worker_fn=worker, executor_factory=ThreadPoolExecutor,
        progress=None,
    )
    with pytest.raises(RuntimeError, match="resume with run_id"):
        run_parallel_expanding_cv(**args)
    assert sorted(calls) == [("SPY", False), ("TLT", False)]
    calls.clear()
    run_parallel_expanding_cv(**args, resume=True)
    assert calls == [("TLT", True)]


def test_parent_recovers_valid_child_completed_before_manifest_update(tmp_path):
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    (snapshot / "historical_snapshot.csv").write_text("csv")
    calls = []

    def worker(symbol, snapshot_dir, child_output, child_id, workers,
               start, end, resume, features=None, inner_years=3,
               min_train=100, min_validation=20):
        calls.append((symbol, resume))
        report = _write_child_report(snapshot_dir, symbol, child_output, child_id, start, end)
        if not resume:
            raise RuntimeError("crash after child committed")
        return {"report_path": str(report),
                "report_sha256": hashlib.sha256(report.read_bytes()).hexdigest(),
                "run_id": child_id, "status": "complete"}

    args = dict(
        snapshot_dir=snapshot, output_root=tmp_path / "out",
        run_id="577286f7-81cf-4ba7-90de-46df4f91b593", symbols=("SPY",),
        cpu_count=4, memory_budget_bytes=20_000, worker_memory_bytes=1_000,
        run_overhead_bytes=1_000, worker_fn=worker, executor_factory=ThreadPoolExecutor,
        progress=None,
    )
    with pytest.raises(RuntimeError, match="resume with run_id"):
        run_parallel_expanding_cv(**args)
    calls.clear()
    manifest = run_parallel_expanding_cv(**args, resume=True)
    assert calls == []
    assert json.loads(manifest.read_text())["status"] == "complete"


def test_parent_checkpoint_rejects_snapshot_change_on_resume(tmp_path):
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()

    def worker(symbol, snapshot_dir, child_output, child_id, workers,
               start, end, resume, features=None, inner_years=3,
               min_train=100, min_validation=20):
        report = _write_child_report(snapshot_dir, symbol, child_output, child_id, start, end)
        return {"report_path": str(report),
                "report_sha256": hashlib.sha256(report.read_bytes()).hexdigest(),
                "run_id": child_id, "status": "complete"}

    args = dict(snapshot_dir=snapshot, output_root=tmp_path / "out",
                run_id="e462b44a-19c5-498f-b071-f1ed489a92ab", symbols=("SPY",),
                cpu_count=4, memory_budget_bytes=10_000, worker_memory_bytes=1_000,
                run_overhead_bytes=1_000, worker_fn=worker,
                executor_factory=ThreadPoolExecutor, progress=None)
    run_parallel_expanding_cv(**args)
    (snapshot / "historical_snapshot.csv").write_text("changed")
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        run_parallel_expanding_cv(**args, resume=True)


def test_resource_plan_fails_closed_when_cpu_or_memory_budget_is_too_small():
    with pytest.raises(ValueError, match="At least three CPUs"):
        calculate_resource_plan(cpu_count=2, memory_budget_bytes=10_000)
    with pytest.raises(ValueError, match="memory budget"):
        calculate_resource_plan(cpu_count=8, memory_budget_bytes=1_000,
                                worker_memory_bytes=1_000, run_overhead_bytes=1_000,
                                safety_fraction=0.0)


@pytest.mark.parametrize("corruption", ["missing", "duplicate"])
def test_child_validation_requires_exactly_five_unique_annual_blocks(tmp_path, corruption):
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    (snapshot / "historical_snapshot.csv").write_text("close")
    run_id = "4455788e-6cc0-40b5-9415-98cd392818b1"
    report_path = _write_child_report(snapshot, "SPY", tmp_path / "child", run_id,
                                      "2018-01-01", "2022-12-30")
    report = json.loads(report_path.read_text())
    evaluations = report["symbols"]["SPY"]["annual_block_evaluations"]
    evaluations.pop() if corruption == "missing" else evaluations.append(evaluations[0].copy())
    report_path.write_text(json.dumps(report))
    checkpoint_path = report_path.parent / "checkpoint.json"
    checkpoint = json.loads(checkpoint_path.read_text())
    checkpoint["report_sha256"] = hashlib.sha256(report_path.read_bytes()).hexdigest()
    checkpoint_path.write_text(json.dumps(checkpoint))
    assert _validate_child_destination(
        report_path, symbol="SPY", expected_run_id=run_id,
        start="2018-01-01", end="2022-12-30",
        snapshot=_snapshot_identity(snapshot),
    ) is False
