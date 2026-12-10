"""Complete backward feature elimination using purged expanding folds."""
import numpy as np

from .config import MLPConfig
from .dataset import LAG_COLUMNS
from .model import fit_model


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


def select_lags(folds, config=None, fit_fn=fit_model, progress=None):
    """Evaluate all 325 sets; final ties prefer fewer, then lexicographic lags."""
    config = config or MLPConfig()
    initial = tuple(range(1, len(LAG_COLUMNS) + 1))
    evaluations = []
    fit_count = 0

    def evaluate(lags):
        nonlocal fit_count
        result = _evaluate_set(folds, [f"lag_{lag}" for lag in lags], config, fit_fn)
        fit_count += len(folds)
        result["lags"] = list(lags)
        evaluations.append(result)
        if progress and (len(evaluations) % 25 == 0 or len(evaluations) == 1):
            progress(len(evaluations), 325, fit_count)
        return result

    full = evaluate(initial)
    current = list(initial)
    elimination = []
    while len(current) > 1:
        candidates = []
        for remove_lag in current:
            candidate = tuple(lag for lag in current if lag != remove_lag)
            result = evaluate(candidate)
            candidates.append({"removed_lag": remove_lag, **result})
        best_mse = min(item["pooled_mse"] for item in candidates)
        tied = [item for item in candidates if item["pooled_mse"] <= best_mse + config.selection_tie_tolerance]
        winner = min(tied, key=lambda item: item["removed_lag"])
        elimination.append({"starting_lags": current.copy(), "candidates": candidates,
                            "selected_removed_lag": winner["removed_lag"],
                            "selected_lags": winner["lags"],
                            "selected_pooled_mse": winner["pooled_mse"],
                            "tie_count": len(tied), "tie_rule": "within absolute 1e-12; smallest removed lag"})
        current = winner["lags"]
    # Final selection considers the full set and the one selected set at each
    # elimination step. Branch candidates were evaluated to choose each step,
    # but were not visited sizes on the selected backward-elimination path.
    visited_lags = [initial, *(step["selected_lags"] for step in elimination)]
    visited_sets = [next(item for item in evaluations if item["lags"] == list(lags))
                    for lags in visited_lags]
    global_min = min(item["pooled_mse"] for item in visited_sets)
    tied_sets = [item for item in visited_sets
                 if item["pooled_mse"] <= global_min + config.selection_tie_tolerance]
    chosen = min(tied_sets, key=lambda item: (len(item["lags"]), tuple(item["lags"])))
    if len(evaluations) != 325 or fit_count != 325 * len(folds):
        raise AssertionError(f"Incomplete backward selection: sets={len(evaluations)}, fits={fit_count}")
    warnings_unique = sorted({warning for item in evaluations for warning in item["warnings"]})
    return {
        "selected_lags": chosen["lags"],
        "selected_pooled_mse": chosen["pooled_mse"],
        "selected_fold_mse": chosen["fold_mse"],
        "selected_set_size": len(chosen["lags"]),
        "tie_tolerance": config.selection_tie_tolerance,
        "final_tie_rule": "within absolute tolerance; fewest lags, then lexicographic ascending lag list",
        "final_candidate_lags": [list(lags) for lags in visited_lags],
        "elimination": elimination,
        "evaluations": evaluations,
        "set_count": len(evaluations),
        "fit_count": fit_count,
        "convergence_warnings": warnings_unique,
        "convergence_warning_fit_count": sum(item["warning_fit_count"] for item in evaluations),
        "configuration": config.as_dict(),
    }
