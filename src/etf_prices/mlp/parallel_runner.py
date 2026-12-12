"""Run the annual expanding study in isolated per-instrument workers.

Each instrument owns a normal ``run_expanding_cv`` staging directory and
checkpoint. The parent manifest coordinates those children but never adopts
checkpoints from other run schemas or older experiments.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile
import uuid

from .config import OUTPUT_DIR, SYMBOLS
from .expanding import run_expanding_cv
from .selection import _available_cpu_count
from threadpoolctl import threadpool_limits

SCHEMA = "annual-expanding-parallel-orchestrator-v1"
CHILD_SCHEMA = "annual-expanding-cv-results-v3"
MIB = 1024 ** 2
DEFAULT_WORKER_MEMORY = 512 * MIB
DEFAULT_RUN_OVERHEAD = 768 * MIB


def _atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(value, stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _available_memory_bytes():
    """Best-effort memory available to this workload (cgroup-aware)."""
    try:
        limit = Path("/sys/fs/cgroup/memory.max").read_text().strip()
        current = int(Path("/sys/fs/cgroup/memory.current").read_text().strip())
        if limit != "max":
            return max(0, int(limit) - current)
    except (OSError, ValueError):
        pass
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return 4 * 1024 ** 3


def calculate_resource_plan(*, cpu_count=None, memory_budget_bytes=None,
                            symbol_count=5, worker_memory_bytes=DEFAULT_WORKER_MEMORY,
                            run_overhead_bytes=DEFAULT_RUN_OVERHEAD,
                            safety_fraction=0.2):
    """Allocate one shared CPU/memory budget across instrument processes.

    A child process is counted as one coordinator plus its SFFS fit workers.
    The memory estimate is deliberately configurable; each child additionally
    applies the existing fold-size memory cap before creating its fit pool.
    """
    if isinstance(symbol_count, bool) or not isinstance(symbol_count, int) or symbol_count < 1:
        raise ValueError("symbol_count must be a positive integer")
    cpus = int(cpu_count if cpu_count is not None else _available_cpu_count())
    if cpus < 3:
        raise ValueError("At least three CPUs are required for orchestration, instrument coordination, and a fit worker")
    if worker_memory_bytes < 1 or run_overhead_bytes < 0:
        raise ValueError("memory estimates must be positive/nonnegative")
    if not 0 <= safety_fraction < 1:
        raise ValueError("safety_fraction must be in [0, 1)")
    # Reserve one CPU for each active orchestration process. On small hosts,
    # reduce the number of simultaneous instruments rather than oversubscribe.
    slots = min(symbol_count, max(1, (cpus - 1) // 2))
    workers_per_symbol = max(1, (cpus - 1) // slots - 1)
    memory = int(memory_budget_bytes if memory_budget_bytes is not None else _available_memory_bytes())
    usable_memory = int(memory * (1 - safety_fraction))
    minimum_memory = run_overhead_bytes + worker_memory_bytes
    if usable_memory < minimum_memory:
        raise ValueError("Shared memory budget cannot provide one instrument coordinator and fit worker")
    max_slots_by_memory = usable_memory // max(1, run_overhead_bytes + worker_memory_bytes)
    if max_slots_by_memory < 1:
        raise ValueError("Shared memory budget cannot provide one instrument coordinator and fit worker")
    slots = min(slots, int(max_slots_by_memory))
    workers_by_memory = (usable_memory // slots - run_overhead_bytes) // worker_memory_bytes
    workers_per_symbol = max(1, min(workers_per_symbol, int(workers_by_memory)))
    return {
        "cpu_count": cpus,
        "memory_budget_bytes": memory,
        "memory_usable_bytes": usable_memory,
        "concurrent_symbols": slots,
        "parallel_workers_per_symbol": workers_per_symbol,
        "estimated_total_cpu_processes": slots * (workers_per_symbol + 1) + 1,
        "estimated_total_memory_bytes": slots * (run_overhead_bytes + workers_per_symbol * worker_memory_bytes),
        "worker_memory_estimate_bytes": worker_memory_bytes,
        "run_overhead_estimate_bytes": run_overhead_bytes,
        "safety_fraction": safety_fraction,
    }


def _sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _snapshot_identity(snapshot_dir):
    directory = Path(snapshot_dir).resolve()
    files = {}
    reports = {}
    for name in ("snapshot_report.json", "ohlc_snapshot_report.json", "paired_snapshot_report.json"):
        path = directory / name
        if path.is_file():
            files[name] = _sha256_file(path)
            reports[name] = json.loads(path.read_text(encoding="utf-8"))
    close_report = reports.get("snapshot_report.json", {})
    ohlc_report = reports.get("ohlc_snapshot_report.json", {})
    close_rel = close_report.get("versioned_directory")
    ohlc_rel = ohlc_report.get("versioned_directory")
    selected_files = {
        "historical_snapshot.csv": directory / close_rel / "historical_snapshot.csv" if close_rel
        else directory / "historical_snapshot.csv",
    }
    if ohlc_report:
        selected_files["ohlc_snapshot.csv"] = (directory / ohlc_rel / "ohlc_snapshot.csv"
                                                if ohlc_rel else directory / "ohlc_snapshot.csv")
    for name, path in selected_files.items():
        if path.is_file():
            files[f"selected:{name}"] = _sha256_file(path)
    return {"directory": str(directory), "sha256_by_file": files,
            "close_snapshot_id": close_report.get("snapshot_id"),
            "ohlc_snapshot_id": ohlc_report.get("snapshot_id"),
            "close_sha256": files.get("selected:historical_snapshot.csv"),
            "ohlc_sha256": files.get("selected:ohlc_snapshot.csv")}


def _date_text(value):
    return datetime.fromisoformat(str(value)).date().isoformat()


def _child_run(symbol, snapshot_dir, child_output, child_run_id, parallel_workers,
               start, end, resume, candidate_features=None, inner_years=3,
               min_train=100, min_validation=20):
    with threadpool_limits(limits=1):
        _, report_frame, destination = run_expanding_cv(
            snapshot_dir=snapshot_dir, output_root=child_output,
            symbols=(symbol,), parallel_workers=parallel_workers,
            run_id=child_run_id, resume=resume, start=start, end=end,
            candidate_features_by_symbol=({symbol: candidate_features}
                                          if candidate_features is not None else None),
            inner_years=inner_years, min_train=min_train, min_validation=min_validation,
        )
    del report_frame
    report_path = Path(destination) / "report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report.get("schema") != CHILD_SCHEMA or report.get("run_id") != child_run_id:
        raise ValueError(f"Child run identity/schema mismatch for {symbol}")
    if report.get("status") != "complete":
        raise RuntimeError(f"Child run is not complete for {symbol}: {report.get('status')}")
    return {"report_path": str(report_path), "report_sha256": _sha256_file(report_path),
            "run_id": child_run_id, "status": report["status"]}


def _inventory(directory):
    return {str(path.relative_to(directory)): _sha256_file(path)
            for path in sorted(Path(directory).rglob("*")) if path.is_file()}


def _validate_child_destination(report_path, *, symbol, expected_run_id, start, end,
                                snapshot, stored_state=None):
    try:
        report_path = Path(report_path)
        if not report_path.is_file():
            return False
        report_bytes = report_path.read_bytes()
        report = json.loads(report_bytes)
        if (report.get("schema") != CHILD_SCHEMA or report.get("run_id") != expected_run_id
                or report.get("status") != "complete"
                or list(report.get("symbols", {})) != [symbol]
                or report.get("outer_window", {}).get("start") != str(start)
                or report.get("outer_window", {}).get("end") != str(end)
                or report.get("outer_window", {}).get("coverage_status") != "complete"):
            return False
        coverage = report["outer_window"].get("coverage_by_symbol", {}).get(symbol, {})
        if coverage.get("missing_origin_count") != 0 or coverage.get("unexpected_origins"):
            return False
        expected_blocks = [f"{year}-01-01_to_{year}-12-31"
                           for year in range(int(start[:4]), int(end[:4]) + 1)]
        run_snapshot = report.get("snapshot_fingerprints", {})
        if (run_snapshot.get("close_snapshot_id") != snapshot.get("close_snapshot_id")
                or run_snapshot.get("close_sha256") != snapshot.get("close_sha256")
                or run_snapshot.get("ohlc_snapshot_id") != snapshot.get("ohlc_snapshot_id")
                or run_snapshot.get("ohlc_sha256") != snapshot.get("ohlc_sha256")):
            return False
        root = report_path.parent
        checkpoint_path = root / "checkpoint.json"
        checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        if (checkpoint.get("run_id") != expected_run_id
                or checkpoint.get("status") != "completed"
                or checkpoint.get("report_sha256") != hashlib.sha256(report_bytes).hexdigest()):
            return False
        artifacts = report.get("artifacts", {})
        required = ["annual_block_predictions", "final_fit_predictions_in_sample", "exclusions",
                    "coverage", "models_dir"]
        if any(name not in artifacts for name in required):
            return False
        artifact_paths = ["annual_block_predictions.csv", "final_fit_predictions_in_sample.csv",
                          "exclusions.csv", "coverage.json"]
        symbol_report = report["symbols"][symbol]
        model_meta = symbol_report["final_fit"]
        artifact_paths.append(model_meta["model_artifact"])
        if _sha256_file(root / model_meta["model_artifact"]) != model_meta["model_sha256"]:
            return False
        blocks = symbol_report.get("annual_block_evaluations", [])
        block_ids = [item.get("block") for item in blocks]
        expected_checkpoint_keys = {f"{symbol}:{block}" for block in expected_blocks}
        if (block_ids != expected_blocks
                or set(checkpoint.get("completed_blocks", {})) != expected_checkpoint_keys):
            return False
        for block in blocks:
            selection_path = block["selection_artifact"]
            if _sha256_file(root / selection_path) != block["selection_artifact_sha256"]:
                return False
            block_path = root / "annual_blocks" / f"{symbol}_{block['block']}.json"
            if not block_path.is_file():
                return False
            checkpoint_block = checkpoint.get("completed_blocks", {}).get(
                f"{symbol}:{block['block']}", {})
            if (checkpoint_block.get("path") != str(Path("annual_blocks") / block_path.name)
                    or checkpoint_block.get("sha256") != _sha256_file(block_path)):
                return False
            artifact_paths.extend((selection_path, str(block_path.relative_to(root))))
        final_checkpoint = checkpoint.get("completed_final_models", {}).get(symbol, {})
        if (final_checkpoint.get("model_sha256") != model_meta["model_sha256"]
                or final_checkpoint.get("model_artifact") != model_meta["model_artifact"]):
            return False
        for relative in artifact_paths:
            if not (root / relative).is_file():
                return False
        inventory = _inventory(root)
        if stored_state is not None:
            return (stored_state.get("report_sha256") == _sha256_file(report_path)
                    and stored_state.get("artifacts_sha256") == inventory)
        return {"report_path": str(report_path), "report_sha256": _sha256_file(report_path),
                "artifacts_sha256": inventory, "run_id": expected_run_id, "status": "complete"}
    except (OSError, ValueError, KeyError, TypeError):
        return False


def _child_is_valid(symbol_state, child_output, expected_run_id, *, symbol, start, end, snapshot):
    report_path = Path(symbol_state.get("report_path", ""))
    if report_path.parent != Path(child_output) / f"expanding-annual-cv-{expected_run_id}":
        return False
    return bool(_validate_child_destination(
        report_path, symbol=symbol, expected_run_id=expected_run_id, start=start, end=end,
        snapshot=snapshot, stored_state=symbol_state))


def run_parallel_expanding_cv(snapshot_dir, output_root=OUTPUT_DIR, *, run_id=None,
                              symbols=None, start="2018-01-01", end="2022-12-30",
                              resume=False, cpu_count=None, memory_budget_bytes=None,
                              worker_memory_bytes=DEFAULT_WORKER_MEMORY,
                              run_overhead_bytes=DEFAULT_RUN_OVERHEAD,
                              candidate_features_by_symbol=None,
                              inner_years=3, min_train=100, min_validation=20,
                              worker_fn=None, executor_factory=ProcessPoolExecutor,
                              progress=print):
    """Coordinate isolated per-symbol annual studies under one resource plan."""
    symbols = tuple(symbols or SYMBOLS)
    if not symbols or len(set(symbols)) != len(symbols):
        raise ValueError("symbols must be a non-empty sequence without duplicates")
    unknown_symbols = set(symbols) - set(SYMBOLS)
    if unknown_symbols:
        raise ValueError(f"Unsupported symbols: {sorted(unknown_symbols)}")
    start, end = _date_text(start), _date_text(end)
    if start > end:
        raise ValueError("start must not follow end")
    candidate_features_by_symbol = candidate_features_by_symbol or {}
    if set(candidate_features_by_symbol) - set(symbols):
        raise ValueError("candidate_features_by_symbol keys must be selected symbols")
    for symbol, features in candidate_features_by_symbol.items():
        if not features or len(set(features)) != len(features):
            raise ValueError(f"Candidate features for {symbol} must be non-empty and unique")
    parent_run_id = str(run_id or uuid.uuid4())
    parent_run_id = str(uuid.UUID(parent_run_id))
    output_root = Path(output_root)
    run_dir = output_root / f"expanding-annual-parallel-{parent_run_id}"
    if run_dir.exists() and not resume:
        raise FileExistsError(f"Parallel run already exists; pass resume=True: {run_dir}")
    if not run_dir.exists() and resume:
        raise FileNotFoundError(f"No parallel run to resume: {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = run_dir / "orchestrator.json"
    snapshot = _snapshot_identity(snapshot_dir)
    plan = calculate_resource_plan(
        cpu_count=cpu_count, memory_budget_bytes=memory_budget_bytes,
        symbol_count=len(symbols), worker_memory_bytes=worker_memory_bytes,
        run_overhead_bytes=run_overhead_bytes,
    )
    current_plan = plan
    run_spec = {"schema": SCHEMA, "run_id": parent_run_id, "symbols": list(symbols),
                "snapshot": snapshot, "start": str(start), "end": str(end),
                "candidate_features_by_symbol": candidate_features_by_symbol,
                "inner_years": inner_years, "min_train": min_train,
                "min_validation": min_validation, "resource_plan": plan}
    # Detected capacities can change between invocations. They affect only
    # scheduling, so checkpoint identity uses the requested study inputs and
    # snapshot, while resume retains the original resource plan below.
    identity_spec = {key: value for key, value in run_spec.items() if key != "resource_plan"}
    fingerprint = hashlib.sha256(json.dumps(identity_spec, sort_keys=True).encode()).hexdigest()
    if manifest_path.exists():
        if not resume:
            raise FileExistsError(f"Existing parent manifest requires resume=True: {manifest_path}")
        state = json.loads(manifest_path.read_text(encoding="utf-8"))
        if state.get("schema") != SCHEMA or state.get("fingerprint") != fingerprint:
            raise ValueError("Parent checkpoint fingerprint mismatch; refusing resume")
        original_plan = state["resource_plan"]
        current_plan = calculate_resource_plan(
            cpu_count=cpu_count, memory_budget_bytes=memory_budget_bytes,
            symbol_count=len(symbols),
            worker_memory_bytes=original_plan["worker_memory_estimate_bytes"],
            run_overhead_bytes=original_plan["run_overhead_estimate_bytes"])
        plan = {**original_plan}
        plan["concurrent_symbols"] = min(original_plan["concurrent_symbols"],
                                         current_plan["concurrent_symbols"])
        plan["parallel_workers_per_symbol"] = min(
            original_plan["parallel_workers_per_symbol"],
            current_plan["parallel_workers_per_symbol"])
        plan["estimated_total_cpu_processes"] = plan["concurrent_symbols"] * (
            plan["parallel_workers_per_symbol"] + 1) + 1
        plan["estimated_total_memory_bytes"] = plan["concurrent_symbols"] * (
            plan["run_overhead_estimate_bytes"] + plan["parallel_workers_per_symbol"] *
            plan["worker_memory_estimate_bytes"])
        plan["memory_budget_bytes"] = current_plan["memory_budget_bytes"]
        plan["memory_usable_bytes"] = current_plan["memory_usable_bytes"]
    else:
        if resume:
            raise FileNotFoundError(f"No parent manifest to resume: {manifest_path}")
        state = {**run_spec, "fingerprint": fingerprint, "status": "in_progress",
                 "started_at_utc": datetime.now(timezone.utc).isoformat(),
                 "symbols_state": {symbol: {"status": "pending"} for symbol in symbols}}
        _atomic_json(manifest_path, state)

    child_fn = worker_fn or _child_run
    pending = []
    for symbol in symbols:
        child_id = str(uuid.uuid5(uuid.UUID(parent_run_id), f"annual-expanding:{symbol}"))
        child_output = run_dir / "symbols" / symbol
        symbol_state = state["symbols_state"].get(symbol, {})
        destination = child_output / f"expanding-annual-cv-{child_id}"
        report_path = destination / "report.json"
        if resume:
            valid = _child_is_valid(symbol_state, child_output, child_id,
                                    symbol=symbol, start=start, end=end, snapshot=snapshot)
            if valid:
                continue
            if symbol_state.get("status") == "complete":
                raise ValueError(f"Completed child artifact validation failed for {symbol}; refusing re-hash/adoption")
            recovered = _validate_child_destination(
                report_path, symbol=symbol, expected_run_id=child_id, start=start,
                end=end, snapshot=snapshot)
            if recovered:
                state["symbols_state"][symbol] = recovered
                _atomic_json(manifest_path, state)
                continue
            staging = child_output / f"expanding-annual-cv-{child_id}.staging"
            if destination.exists() and not report_path.is_file():
                raise ValueError(f"Ambiguous completed child for {symbol}; refusing unsafe resume: {destination}")
            child_resume = staging.is_dir()
        else:
            child_resume = False
        state["symbols_state"][symbol] = {"status": "in_progress", "run_id": child_id}
        _atomic_json(manifest_path, state)
        pending.append((symbol, child_id, child_output, child_resume))

    failures = {}
    slots = min(plan["concurrent_symbols"], max(1, len(pending)))
    if pending:
        with executor_factory(max_workers=slots) as executor:
            futures = {}
            for symbol, child_id, child_output, child_resume in pending:
                args = (symbol, str(snapshot_dir), str(child_output), child_id,
                        plan["parallel_workers_per_symbol"], str(start), str(end), child_resume,
                        candidate_features_by_symbol.get(symbol), inner_years,
                        min_train, min_validation)
                future = (executor.submit(child_fn, *args) if worker_fn is None
                          else executor.submit(child_fn, *args))
                futures[future] = symbol
            for future in as_completed(futures):
                symbol = futures[future]
                try:
                    result = future.result()
                    state["symbols_state"][symbol] = {"status": "complete", **result,
                                                       "artifacts_sha256": _inventory(
                                                           Path(result["report_path"]).parent)}
                    if progress:
                        progress(f"{symbol}: complete")
                except Exception as exc:  # retain successes and checkpoint explicit failures
                    failures[symbol] = f"{type(exc).__name__}: {exc}"
                    state["symbols_state"][symbol] = {
                        "status": "failed", "run_id": str(uuid.uuid5(
                            uuid.UUID(parent_run_id), f"annual-expanding:{symbol}")),
                        "error": failures[symbol],
                    }
                _atomic_json(manifest_path, state)

    state["status"] = "failed" if failures else "complete"
    state["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
    state["failures"] = failures
    _atomic_json(manifest_path, state)
    if failures:
        raise RuntimeError(f"Parallel study failed for {sorted(failures)}; resume with run_id={parent_run_id}")
    return manifest_path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot-dir", required=True)
    parser.add_argument("--output-root", default=OUTPUT_DIR)
    parser.add_argument("--run-id")
    parser.add_argument("--symbols", nargs="+", default=list(SYMBOLS))
    parser.add_argument("--start", default="2018-01-01")
    parser.add_argument("--end", default="2022-12-30")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--features", nargs="+",
                        help="Optional same candidate feature subset for every selected symbol (pilot use)")
    parser.add_argument("--memory-budget-gib", type=float)
    parser.add_argument("--worker-memory-mib", type=int, default=DEFAULT_WORKER_MEMORY // MIB)
    parser.add_argument("--run-overhead-mib", type=int, default=DEFAULT_RUN_OVERHEAD // MIB)
    args = parser.parse_args(argv)
    memory_budget = (None if args.memory_budget_gib is None
                     else int(args.memory_budget_gib * 1024 ** 3))
    path = run_parallel_expanding_cv(
        args.snapshot_dir, args.output_root, run_id=args.run_id, symbols=args.symbols,
        start=args.start, end=args.end, resume=args.resume,
        candidate_features_by_symbol=({symbol: args.features for symbol in args.symbols}
                                      if args.features else None),
        memory_budget_bytes=memory_budget,
        worker_memory_bytes=args.worker_memory_mib * MIB,
        run_overhead_bytes=args.run_overhead_mib * MIB,
    )
    print(path)


if __name__ == "__main__":
    main()
