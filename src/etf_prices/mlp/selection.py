"""Sequential forward floating feature selection with purged expanding folds."""
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import contextmanager
import os
import pickle
import math

import numpy as np
from threadpoolctl import threadpool_limits

from .config import MLPConfig
from .dataset import LAG_COLUMNS
from .model import fit_model

_PROCESS_FOLDS = None
_PROCESS_NAME_BY_ID = None
_PROCESS_CONFIG = None
_PROCESS_FIT_FN = None
_PROCESS_THREAD_LIMITER = None


def _init_process_worker(folds, name_by_id, config, fit_fn):
    """Initialize process-local fold/model state and cap numeric inner threads."""
    global _PROCESS_FOLDS, _PROCESS_NAME_BY_ID, _PROCESS_CONFIG, _PROCESS_FIT_FN
    global _PROCESS_THREAD_LIMITER
    _PROCESS_FOLDS = folds
    _PROCESS_NAME_BY_ID = name_by_id
    _PROCESS_CONFIG = config
    _PROCESS_FIT_FN = fit_fn
    _PROCESS_THREAD_LIMITER = threadpool_limits(limits=1)


def _process_fit_task(task):
    """Fit one candidate/fold pair in an isolated worker process."""
    candidate_index, fold_index, feature_ids = task
    fold = _PROCESS_FOLDS[fold_index]
    columns = [_PROCESS_NAME_BY_ID[feature_id] for feature_id in feature_ids]
    x_train = fold["train"][columns]
    y_train = fold["train"]["target"].to_numpy(dtype=float)
    x_valid = fold["validation"][columns]
    y_valid = fold["validation"]["target"].to_numpy(dtype=float)
    model, fit_warnings = _PROCESS_FIT_FN(x_train, y_train, _PROCESS_CONFIG)
    prediction = model.predict(x_valid)
    mse = float(np.mean((y_valid - prediction) ** 2))
    return candidate_index, fold_index, mse, list(fit_warnings)


@contextmanager
def _selection_executor(worker_count, process_safe_fit, folds, name_by_id, config, fit_fn):
    if process_safe_fit:
        thread_env = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                      "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS")
        previous = {key: os.environ.get(key) for key in thread_env}
        try:
            for key in thread_env:
                os.environ[key] = "1"
            with ProcessPoolExecutor(max_workers=worker_count, initializer=_init_process_worker,
                                     initargs=(folds, name_by_id, config, fit_fn)) as executor:
                yield executor
        finally:
            for key, value in previous.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
    else:
        # Local test doubles and user-supplied closures are not process-picklable.
        with threadpool_limits(limits=1), ThreadPoolExecutor(max_workers=worker_count) as executor:
            yield executor


def _evaluate_set(folds, feature_names, config, fit_fn):
    fold_mse, warnings_seen = [], []
    warning_fit_count = 0
    for fold in folds:
        x_train = fold["train"][feature_names]
        y_train = fold["train"]["target"].to_numpy(dtype=float)
        x_valid = fold["validation"][feature_names]
        y_valid = fold["validation"]["target"].to_numpy(dtype=float)
        model, fit_warnings = fit_fn(x_train, y_train, config)
        prediction = model.predict(x_valid)
        fold_mse.append(float(np.mean((y_valid - prediction) ** 2)))
        warnings_seen.extend(fit_warnings)
        warning_fit_count += bool(fit_warnings)
    sizes = [len(fold["validation"]) for fold in folds]
    pooled = float(sum(mse * size for mse, size in zip(fold_mse, sizes)) / sum(sizes))
    return {"fold_mse": fold_mse, "pooled_mse": pooled,
            "fold_validation_counts": sizes,
            "warnings": sorted(set(warnings_seen)),
            "warning_fit_count": int(warning_fit_count)}


def _available_cpu_count():
    """Return usable CPUs, respecting process affinity and cgroup CPU quota."""
    try:
        affinity_count = max(1, len(os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        affinity_count = max(1, os.cpu_count() or 1)
    # cgroup v2 quota may be lower than the host/affinity CPU count. A fractional
    # quota still needs one worker; ceil permits using the full fractional share.
    try:
        quota, period = open("/sys/fs/cgroup/cpu.max", encoding="ascii").read().split()
        if quota != "max":
            affinity_count = min(affinity_count, max(1, math.ceil(int(quota) / int(period))))
    except (OSError, ValueError, ZeroDivisionError):
        pass
    return affinity_count


def _memory_limited_worker_count(folds, max_workers):
    """Avoid multiplying fold data beyond the memory visible to this process."""
    try:
        limit_text = open("/sys/fs/cgroup/memory.max", encoding="ascii").read().strip()
        current_text = open("/sys/fs/cgroup/memory.current", encoding="ascii").read().strip()
        if limit_text == "max":
            return max_workers
        available = max(0, int(limit_text) - int(current_text))
        reserve = min(int(limit_text) // 5, 512 * 1024 * 1024)
    except (OSError, ValueError):
        try:
            available = os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
            reserve = 512 * 1024 * 1024
        except (ValueError, OSError, AttributeError):
            return max_workers
    fold_bytes = 0
    for fold in folds:
        for split in ("train", "validation"):
            fold_bytes += int(fold[split].memory_usage(index=True, deep=True).sum())
    # Allow for serialization, selected feature matrices, model state and allocator
    # overhead. The floor keeps a single worker possible in a small container.
    per_worker = max(64 * 1024 * 1024, fold_bytes * 3)
    usable = max(0, available - reserve)
    return max(1, min(max_workers, usable // per_worker if usable else 1))


def _evaluate_candidates_parallel(folds, candidates, name_by_id, config, fit_fn, executor):
    """Fit independent candidate/fold pairs concurrently, reduce in stable order."""
    if isinstance(executor, ProcessPoolExecutor):
        tasks = [(candidate_index, fold_index, tuple(lags))
                 for candidate_index, lags in enumerate(candidates)
                 for fold_index in range(len(folds))]
        results = list(executor.map(_process_fit_task, tasks))
    else:
        tasks = []
        for candidate_index, lags in enumerate(candidates):
            columns = [name_by_id[feature_id] for feature_id in lags]
            for fold_index, fold in enumerate(folds):
                tasks.append((candidate_index, fold_index, columns, fold))

        def fit_task(task):
            candidate_index, fold_index, columns, fold = task
            x_train = fold["train"][columns]
            y_train = fold["train"]["target"].to_numpy(dtype=float)
            x_valid = fold["validation"][columns]
            y_valid = fold["validation"]["target"].to_numpy(dtype=float)
            model, fit_warnings = fit_fn(x_train, y_train, config)
            prediction = model.predict(x_valid)
            mse = float(np.mean((y_valid - prediction) ** 2))
            return candidate_index, fold_index, mse, list(fit_warnings)

        results = list(executor.map(fit_task, tasks))
    fold_mse = [[None] * len(folds) for _ in candidates]
    fold_warnings = [[None] * len(folds) for _ in candidates]
    for candidate_index, fold_index, mse, fit_warnings in results:
        fold_mse[candidate_index][fold_index] = mse
        fold_warnings[candidate_index][fold_index] = fit_warnings

    output = []
    validation_sizes = [len(fold["validation"]) for fold in folds]
    for index, lags in enumerate(candidates):
        metrics = fold_mse[index]
        pooled = float(sum(mse * size for mse, size in zip(metrics, validation_sizes))
                       / sum(validation_sizes))
        warnings_seen = sorted({warning for values in fold_warnings[index] for warning in values})
        warning_fit_count = sum(bool(values) for values in fold_warnings[index])
        output.append({"features": list(lags), "fold_mse": metrics, "pooled_mse": pooled,
                       "fold_validation_counts": validation_sizes,
                       "warnings": warnings_seen,
                       "warning_fit_count": warning_fit_count})
    return output


def _lags(feature_names):
    try:
        pairs = [(int(name.removeprefix("lag_")), name) for name in feature_names]
    except (AttributeError, TypeError, ValueError) as exc:
        raise ValueError("SFFS feature names must be lag_<positive integer> columns.") from exc
    if any(not isinstance(name, str) or not name.startswith("lag_") for _, name in pairs):
        raise ValueError("SFFS feature names must be lag_<positive integer> columns.")
    return tuple(pairs)


def _feature_mapping(feature_columns):
    """Normalize an ordered ID->column mapping or a sequence of identical IDs/columns."""
    if hasattr(feature_columns, "items"):
        pairs = list(feature_columns.items())
    else:
        pairs = [(name, name) for name in feature_columns]
    if not pairs:
        raise ValueError("SFFS requires at least one feature.")
    if any(not isinstance(pair, (tuple, list)) or len(pair) != 2 for pair in pairs):
        raise ValueError("SFFS feature IDs and column names must be non-empty strings.")
    if any(not isinstance(key, str) or not key or not isinstance(column, str) or not column
           for key, column in pairs):
        raise ValueError("SFFS feature IDs and column names must be non-empty strings.")
    ids = [key for key, _ in pairs]
    columns = [column for _, column in pairs]
    if len(set(ids)) != len(ids):
        raise ValueError("SFFS feature IDs must be unique.")
    if len(set(columns)) != len(columns):
        raise ValueError("SFFS feature columns must be unique.")
    return dict(pairs)


def _feature_sort_key(feature_id):
    """Order generic stable IDs lexicographically."""
    return feature_id


def _lag_feature_sort_key(feature_id):
    """Keep the historic numeric order for the lag-only adapter."""
    return int(feature_id[4:])


def _prefer(candidate, incumbent, tolerance, sort_key=_feature_sort_key):
    """Order candidate subsets by MSE, then deterministic ascending ID tuple."""
    if incumbent is None:
        return True
    delta = candidate["pooled_mse"] - incumbent["pooled_mse"]
    if delta < -tolerance:
        return True
    if abs(delta) <= tolerance:
        return tuple(map(sort_key, candidate["features"])) < tuple(map(sort_key, incumbent["features"]))
    return False


def _best(candidates, tolerance, sort_key=_feature_sort_key):
    if not candidates:
        raise ValueError("SFFS requires at least one candidate subset.")
    minimum = min(item["pooled_mse"] for item in candidates)
    tied = [item for item in candidates if item["pooled_mse"] <= minimum + tolerance]
    return min(tied, key=lambda item: tuple(map(sort_key, item["features"]))), len(tied)


def select_lags(folds, config=None, fit_fn=fit_model, progress=None, feature_names=LAG_COLUMNS,
                cached_evaluations=None, checkpoint=None, parallel_workers=None):
    """Backward-compatible numeric lag API over the generic feature selector."""
    pairs = _lags(tuple(feature_names))
    lag_ids = [lag for lag, _ in pairs]
    if len(set(lag_ids)) != len(lag_ids) or min(lag_ids, default=0) < 1:
        raise ValueError("SFFS requires unique positive lag features.")
    ordered = [name for _, name in sorted(pairs)]
    columns = {name: name for name in ordered}
    cache = None
    if cached_evaluations is not None:
        cache = []
        for item in cached_evaluations:
            translated = dict(item)
            translated["features"] = [f"lag_{lag}" for lag in item.get("lags", ())]
            cache.append(translated)

    def save_checkpoint(items):
        if checkpoint:
            checkpoint([{**item, "lags": [int(value.removeprefix("lag_")) for value in item["features"]]}
                        for item in items])

    result = select_features(folds, columns, config=config, fit_fn=fit_fn, progress=progress,
                             cached_evaluations=cache,
                             checkpoint=save_checkpoint if checkpoint else None,
                             parallel_workers=parallel_workers,
                             feature_order=_lag_feature_sort_key)
    return _lag_result(result)


def _lag_result(result):
    """Translate generic feature IDs to the historic lag result schema."""
    def lag_list(items):
        return [int(value.removeprefix("lag_")) for value in items]

    output = dict(result)
    output["selected_lags"] = lag_list(result["selected_features"])
    output["final_candidate_lags"] = [lag_list(items) for items in result["final_candidate_features"]]
    output["steps"] = []
    for step in result["steps"]:
        translated = dict(step)
        translated["base_lags"] = lag_list(step["base_features"])
        translated["forward_candidates"] = [lag_list(items) for items in step["forward_candidates"]]
        translated["forward_selected_added_lag"] = int(step["forward_selected_added_feature"].removeprefix("lag_"))
        translated["forward_selected_lags"] = lag_list(step["forward_selected_features"])
        translated["current_lags_after_floating"] = lag_list(step["current_features_after_floating"])
        for exclusion in translated["conditional_exclusions"]:
            exclusion["starting_lags"] = lag_list(exclusion["starting_features"])
            exclusion["candidate_lags"] = [lag_list(items) for items in exclusion["candidate_features"]]
            exclusion["selected_removed_lags"] = lag_list(exclusion["selected_removed_features"])
            exclusion["candidate_best_lags"] = lag_list(exclusion["candidate_best_features"])
        output["steps"].append(translated)
    output["evaluations"] = [{**item, "lags": lag_list(item["features"])} for item in result["evaluations"]]
    output["final_tie_rule"] = "within absolute tolerance; fewest lags, then lexicographic ascending lag list"
    return output


def select_features(folds, feature_columns, config=None, fit_fn=fit_model, progress=None,
                    cached_evaluations=None, checkpoint=None, parallel_workers=None,
                    feature_order=None):
    """Run SFFS over stable feature IDs mapped to columns in each fold dataframe.

    Feature IDs are sorted lexicographically for deterministic candidate order and
    tie-breaking. `feature_columns` may be a mapping of IDs to dataframe columns or
    a sequence whose names serve as both IDs and columns.
    """
    config = config or MLPConfig()
    sort_key = feature_order or _feature_sort_key
    name_by_id = _feature_mapping(feature_columns)
    available_features = tuple(sorted(name_by_id, key=sort_key))
    evaluations = []
    evaluated = {}
    for cached in cached_evaluations or []:
        features = tuple(cached.get("features", ()))
        if (len(features) == 0 or len(set(features)) != len(features)
                or not set(features) <= set(available_features)
                or len(cached.get("fold_mse", [])) != len(folds)):
            raise ValueError("Invalid SFFS checkpoint: candidate or fold metrics do not match available features.")
        features = tuple(sorted(features, key=sort_key))
        if features in evaluated:
            raise ValueError("Invalid SFFS checkpoint: duplicate candidate subsets.")
        item = dict(cached)
        item["features"] = list(features)
        evaluations.append(item)
        evaluated[features] = item

    new_evaluations = 0
    fit_count = len(evaluations) * len(folds)
    tolerance = config.selection_tie_tolerance
    feature_count = len(available_features)
    max_evaluations = 2 ** feature_count - 1
    available_workers = _available_cpu_count()
    if parallel_workers is not None and (isinstance(parallel_workers, bool)
                                          or not isinstance(parallel_workers, int)
                                          or parallel_workers < 1):
        raise ValueError("parallel_workers must be a positive integer.")
    max_independent_tasks = max(1, feature_count * len(folds))
    worker_count = min(available_workers, parallel_workers or available_workers, max_independent_tasks)
    worker_count = _memory_limited_worker_count(folds, worker_count)
    try:
        pickle.dumps(fit_fn)
        process_safe_fit = True
    except (pickle.PicklingError, AttributeError, TypeError):
        process_safe_fit = False
    parallel_backend = "process" if process_safe_fit else "thread"

    def evaluate_many(feature_sets, executor):
        nonlocal fit_count, new_evaluations
        requested = [tuple(sorted(features, key=sort_key)) for features in feature_sets]
        missing = list(dict.fromkeys(features for features in requested if features not in evaluated))
        results = (_evaluate_candidates_parallel(folds, missing, name_by_id, config, fit_fn, executor)
                   if missing else [])
        # Commit completed candidate batches in canonical order after all folds fit.
        for features, result in zip(missing, results):
            evaluations.append(result)
            evaluated[features] = result
            fit_count += len(folds)
            new_evaluations += 1
            if progress and (len(evaluations) % 25 == 0 or len(evaluations) == 1):
                progress(len(evaluations), max_evaluations, fit_count)
            if checkpoint and new_evaluations % 25 == 0:
                checkpoint(evaluations)
        return [evaluated[features] for features in requested]

    best_by_size = {0: {"features": [], "pooled_mse": float("inf")}}
    steps = []
    current = ()
    with _selection_executor(worker_count, process_safe_fit, folds, name_by_id, config, fit_fn) as executor:
        while len(current) < feature_count:
            base = current
            forward_candidates = evaluate_many(
                [(*base, feature_id) for feature_id in available_features if feature_id not in base], executor)
            forward_choice, forward_tie_count = _best(forward_candidates, tolerance, sort_key)
            current = tuple(forward_choice["features"])
            stage_size = len(current)
            previous_best = best_by_size.get(stage_size)
            if _prefer(forward_choice, previous_best, tolerance, sort_key):
                best_by_size[stage_size] = forward_choice
            stage = {"stage": len(steps) + 1, "subset_size_after_forward": stage_size,
                     "base_features": list(base),
                     "forward_candidates": [item["features"] for item in forward_candidates],
                     "forward_selected_added_feature": next(item for item in current if item not in base),
                     "forward_selected_features": list(current),
                     "forward_selected_pooled_mse": forward_choice["pooled_mse"],
                     "forward_tie_count": forward_tie_count,
                     "forward_tie_rule": "absolute MSE tolerance; lexicographically smallest sorted feature ID list",
                     "conditional_exclusions": []}
            while len(current) > 1:
                exclusion_candidates = evaluate_many(
                    [tuple(feature for feature in current if feature != remove)
                     for remove in current], executor)
                exclusion_choice, exclusion_tie_count = _best(exclusion_candidates, tolerance, sort_key)
                cardinality = len(current) - 1
                old_best = best_by_size.get(cardinality)
                improvement = (old_best is None or
                               exclusion_choice["pooled_mse"] < old_best["pooled_mse"] - tolerance)
                exclusion = {"starting_features": list(current),
                             "candidate_features": [item["features"] for item in exclusion_candidates],
                             "selected_removed_features": sorted(set(current) - set(exclusion_choice["features"])),
                             "candidate_best_features": exclusion_choice["features"],
                             "candidate_best_pooled_mse": exclusion_choice["pooled_mse"],
                             "previous_best_pooled_mse": None if old_best is None else old_best["pooled_mse"],
                             "accepted": improvement, "tie_count": exclusion_tie_count,
                             "tie_rule": "absolute MSE tolerance; lexicographically smallest sorted feature ID list",
                             "acceptance_rule": "accept only if MSE improves previous best at this size by more than tolerance"}
                stage["conditional_exclusions"].append(exclusion)
                if not improvement:
                    break
                best_by_size[cardinality] = exclusion_choice
                current = tuple(exclusion_choice["features"])
            stage["current_features_after_floating"] = list(current)
            stage["current_pooled_mse_after_floating"] = evaluate_many([current], executor)[0]["pooled_mse"]
            steps.append(stage)

    visited_sets = [best_by_size[size] for size in range(1, feature_count + 1)]
    global_min = min(item["pooled_mse"] for item in visited_sets)
    tied_sets = [item for item in visited_sets if item["pooled_mse"] <= global_min + tolerance]
    chosen = min(tied_sets, key=lambda item: (len(item["features"]),
                                               tuple(map(sort_key, item["features"]))))
    if not steps or len(current) != feature_count or fit_count != len(evaluations) * len(folds):
        raise AssertionError(f"Incomplete SFFS run: stages={len(steps)}, current_size={len(current)}, sets={len(evaluations)}, fits={fit_count}")
    if checkpoint:
        checkpoint(evaluations)
    warnings_unique = sorted({warning for item in evaluations for warning in item["warnings"]})
    return {
        "selected_features": chosen["features"],
        "selected_pooled_mse": chosen["pooled_mse"],
        "selected_fold_mse": chosen["fold_mse"],
        "selected_set_size": len(chosen["features"]),
        "tie_tolerance": tolerance,
        "final_tie_rule": "within absolute tolerance; fewest features, then lexicographic ascending feature ID list",
        "final_candidate_features": [item["features"] for item in visited_sets],
        "best_pooled_mse_by_size": [item["pooled_mse"] for item in visited_sets],
        "steps": steps,
        "selection_method": "Sequential Forward Floating Selection (SFFS)",
        "feature_count": feature_count,
        "parallel_workers": worker_count,
        "parallel_backend": parallel_backend,
        "termination_rule": f"Continue forward from the reached subset until all {feature_count} features are selected; each floating loop stops when no conditional exclusion improves the best subset at that size by more than tolerance.",
        "evaluated_subset_count_upper_bound": max_evaluations,
        "evaluations": evaluations,
        "set_count": len(evaluations),
        "fit_count": fit_count,
        "convergence_warnings": warnings_unique,
        "convergence_warning_fit_count": sum(item["warning_fit_count"] for item in evaluations),
        "configuration": config.as_dict(),
    }
