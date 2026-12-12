"""Expanding development folds purged by actual target dates."""
import numpy as np
import pandas as pd

from .config import MIN_TRAIN_OBSERVATIONS, MIN_VALIDATION_OBSERVATIONS, VALIDATION_YEARS


def build_folds(observations, years=VALIDATION_YEARS, min_train=MIN_TRAIN_OBSERVATIONS, min_validation=MIN_VALIDATION_OBSERVATIONS):
    required = {"origin_date", "target_date", "target", "split"}
    missing = required - set(observations.columns)
    if missing:
        raise ValueError(f"Observations missing required columns: {sorted(missing)}")
    identity = ["symbol", "origin_date"] if "symbol" in observations else ["origin_date"]
    if observations.duplicated(identity).any():
        raise ValueError("Observations contain duplicate symbol/origin rows")
    development = observations.loc[observations["split"] == "development"].copy()
    development["origin_date"] = pd.to_datetime(development["origin_date"])
    development["target_date"] = pd.to_datetime(development["target_date"])
    development["target"] = pd.to_numeric(development["target"], errors="coerce")
    if development[["origin_date", "target_date", "target"]].isna().any().any():
        raise ValueError("Development observations contain missing dates or targets")
    if not development["target_date"].gt(development["origin_date"]).all():
        raise ValueError("Every forecast target date must follow its origin date")
    metadata = {"symbol", "origin_date", "target_date", "target", "split", "snapshot_id"}
    feature_columns = [column for column in development.columns if column not in metadata]
    if not feature_columns:
        raise ValueError("Observations must include at least one feature column")
    for column in feature_columns:
        values = pd.to_numeric(development[column], errors="coerce")
        if values.isna().any() or not np.isfinite(values.to_numpy(dtype=float)).all():
            raise ValueError(f"Feature {column} contains missing or non-finite development values")
        development[column] = values
    folds = []
    for year in years:
        validation = development.loc[development["origin_date"].dt.year == year].sort_values("origin_date")
        if validation.empty:
            raise ValueError(f"Validation fold {year} has no observations")
        first_validation_origin = validation["origin_date"].min()
        train = development.loc[development["target_date"] < first_validation_origin].sort_values("origin_date")
        if len(train) < min_train or len(validation) < min_validation:
            raise ValueError(f"Fold {year} too small: train={len(train)}, validation={len(validation)}")
        if not (train["target_date"] < first_validation_origin).all():
            raise AssertionError("Fold training targets overlap validation origin")
        if not (validation["target_date"] < pd.Timestamp("2018-01-01")).all():
            raise ValueError(f"Validation fold {year} has a target entering the test period")
        folds.append({
            "year": year,
            "train": train,
            "validation": validation,
            "metadata": {
                "fold": year,
                "train_origin_start": train.origin_date.min().date().isoformat(),
                "train_origin_end": train.origin_date.max().date().isoformat(),
                "train_target_end": train.target_date.max().date().isoformat(),
                "validation_origin_start": validation.origin_date.min().date().isoformat(),
                "validation_origin_end": validation.origin_date.max().date().isoformat(),
                "validation_target_end": validation.target_date.max().date().isoformat(),
                "purged_training_origins": int(((development.target_date >= first_validation_origin) & (development.origin_date < first_validation_origin)).sum()),
                "training_observations": int(len(train)),
                "validation_observations": int(len(validation)),
            },
        })
    return folds
