import json
import types

import numpy as np
import pandas as pd
import pytest

import etf_prices.mlp.pipeline as pipeline


class MeanModel:
    def __init__(self, value):
        self.value = float(value)

    def predict(self, frame):
        return np.full(len(frame), self.value)


def _stable_mean_fit(x, y, config):
    return MeanModel(np.mean(y)), []


def _stable_alternate_fit(x, y, config):
    return MeanModel(np.mean(y) + 0.01), []


def _synthetic_observations():
    rows = []
    dates = pd.to_datetime(["2015-01-02", "2015-01-05", "2015-01-06", "2015-01-07",
                            "2018-01-02", "2018-01-03", "2018-01-04"])
    for i, origin in enumerate(dates):
        split = "development" if origin.year < 2018 else "test"
        target = origin + pd.Timedelta(days=1)
        rows.append({"symbol": "SPY", "origin_date": origin, "target_date": target,
                     "target": float(i) / 10, "split": split,
                     "lag_1": float(i), "lag_2": float(i % 2), "extra": float(i + 1)})
    frame = pd.DataFrame(rows)
    # Mimic the union schema produced when OHLC features exist for one ETF but
    # are unavailable for another: this ETF has no values for that other set.
    frame["ohlc_feature_for_other_etf"] = np.nan
    frame.attrs["feature_ids_by_symbol"] = {"SPY": ("extra",)}
    return frame, pd.DataFrame(columns=["symbol", "origin_date", "reason"])


def _install_small_study(monkeypatch, tmp_path, *, fail_first_final_fit=False):
    monkeypatch.setattr(pipeline, "SYMBOLS", ("SPY",))
    monkeypatch.setattr(pipeline, "LAG_COLUMNS", ("lag_1", "lag_2"))
    close_id = "close1"
    version_dir = tmp_path / "snapshots" / close_id
    version_dir.mkdir(parents=True)
    close_path = version_dir / "historical_snapshot.csv"
    close_path.write_text("date,symbol,adjusted_close\n2015-01-02,SPY,10\n")
    close_report = {
        "training_eligibility": "eligible", "snapshot_id": close_id,
        "versioned_directory": f"snapshots/{close_id}", "snapshot_sha256": "sha-close",
        "start_date": "2015-01-02", "end_date": "2018-01-04",
        "price_convention": "signed synthetic fixture",
        "verified_point_in_time_evidence": {"status": "verified", "verified": True, "key_id": "fixture"},
    }
    seen_gate = []

    def fake_close_loader(directory, *, require_point_in_time, trusted_public_keys):
        seen_gate.append(("close", require_point_in_time, trusted_public_keys))
        assert require_point_in_time is True
        return pd.DataFrame([{"date": "2015-01-02", "symbol": "SPY", "adjusted_close": 10.}]), close_report

    def fake_ohlc_loader(directory, sessions=None, *, require_point_in_time=True, trusted_public_keys=None):
        seen_gate.append(("ohlc", require_point_in_time, trusted_public_keys))
        if require_point_in_time:
            raise ValueError("Training blocked: no signed OHLC evidence")
        return pd.DataFrame(), {"training_eligibility": "blocked", "snapshot_id": "ohlc1"}

    monkeypatch.setattr(pipeline, "load_snapshot", fake_close_loader)
    monkeypatch.setattr(pipeline, "load_ohlc_snapshot", fake_ohlc_loader)
    monkeypatch.setattr(pipeline, "make_observations", lambda *args, **kwargs: _synthetic_observations())

    def folds(rows, **kwargs):
        train = rows.loc[rows["split"] == "development"].iloc[:2].copy()
        validation = rows.loc[rows["split"] == "development"].iloc[2:4].copy()
        return [{"year": 2015, "train": train, "validation": validation,
                 "metadata": {"fold": 2015, "train_rows": len(train), "validation_rows": len(validation)}}]

    monkeypatch.setattr(pipeline, "build_folds", folds)
    calls = {"selection": 0, "final": 0}

    def fit_fn(x, y, config):
        if len(x) >= 4:
            calls["final"] += 1
            if fail_first_final_fit and calls["final"] == 1:
                raise RuntimeError("synthetic interruption after completed selections")
        else:
            calls["selection"] += 1
        return MeanModel(np.mean(y)), []

    return fit_fn, calls, seen_gate


def test_extended_pipeline_runs_matched_full_selections_and_records_optional_ohlc(monkeypatch, tmp_path):
    fit_fn, calls, seen_gate = _install_small_study(monkeypatch, tmp_path)
    report, predictions, destination = pipeline.run_extended_experiment(
        snapshot_dir=tmp_path, output_root=tmp_path / "results", fit_fn=fit_fn,
        trusted_public_keys={"fixture": "trusted-pem"}, parallel_workers=1,
        selection_years=(2015,), min_train=1, min_validation=1, progress=None, resume=False)
    assert report["status"] == "complete"
    assert report["return_definition"] == pipeline.RETURN_DEFINITION
    assert report["return_definition_metadata"]["lag_features"]["window"] == "t-n+1..t, inclusive of forecast origin"
    assert report["return_definition_metadata"]["target"]["window"] == "t+1..t+25, excludes forecast origin"
    assert report["point_in_time_validated"] is True
    assert report["point_in_time_evidence"]["close"]["verified"] is True
    assert report["point_in_time_evidence"]["ohlc"]["verified"] is False
    assert "ohlc_candidate_family_unavailable" in set(pd.read_csv(destination / "exclusions.csv")["reason"])
    assert report["symbols"]["SPY"]["sample"]["observations"] == 7
    assert report["symbols"]["SPY"]["extended_selection"]["feature_count"] == 3
    assert "ohlc_feature_for_other_etf" not in report["symbols"]["SPY"]["sample"]["candidate_features"]
    assert report["symbols"]["SPY"]["lag_only_selection"]["feature_count"] == 2
    assert report["symbols"]["SPY"]["extended_in_sample_metrics"]["count"] == 4
    assert report["symbols"]["SPY"]["lag_only_in_sample_metrics"]["count"] == 4
    excluded = report["excluded_ohlc_candidates"]
    assert len(excluded) == 14
    assert {item["feature_id"] for item in excluded} >= {"high_low_range_1obs", "stoch_k_14", "donchian_breakout_down"}
    assert report["final_fit_count"] == 2
    assert set(predictions["model"]) == {"extended", "lag_only"}
    prediction_artifact = report["artifacts"]["predictions"]
    assert prediction_artifact["path"] == "predictions.csv"
    assert prediction_artifact["sha256"] == __import__("hashlib").sha256(
        (destination / prediction_artifact["path"]).read_bytes()).hexdigest()
    assert prediction_artifact["row_count"] == len(predictions)
    assert {item[:2] for item in seen_gate} == {("close", True), ("ohlc", True), ("ohlc", False)}
    assert calls["selection"] > 0


@pytest.mark.parametrize("resume_status", [None, "incomplete", "legacy_incomplete"])
def test_extended_study_reuses_existing_paired_snapshot_for_run_or_resume(
        monkeypatch, tmp_path, resume_status):
    from etf_prices import study as study_module
    from etf_prices.mlp import snapshot as snapshot_module

    pair_id = "pair-existing"
    pair_dir = tmp_path / "paired_snapshots" / pair_id
    pair_dir.mkdir(parents=True)
    (pair_dir / "paired_snapshot_report.json").write_text(json.dumps({
        "pair_id": pair_id, "close_snapshot_id": pair_id,
        "ohlc_snapshot_id": pair_id, "retrieved_at_utc": "2026-12-10T00:00:00Z",
    }))
    if resume_status:
        (tmp_path / "extended_run_status.json").write_text(json.dumps({
            "status": "incomplete", "snapshot_dir": str(tmp_path if resume_status == "legacy_incomplete" else pair_dir),
        }))
    monkeypatch.setattr(snapshot_module, "fetch_paired_snapshot",
                        lambda **_: pytest.fail("existing paired snapshot should be reused"))
    captured = {}

    def fake_run(**kwargs):
        captured.update(kwargs)
        return {"status": "complete"}, pd.DataFrame(), tmp_path / "result"

    monkeypatch.setattr(pipeline, "run_extended_experiment", fake_run)
    monkeypatch.setattr(study_module, "validate_completed_experiment", lambda *a, **k: True)
    report, _, _ = study_module.run_extended_full_experiment(
        {"mlp_data_dir": tmp_path}, progress=None, trusted_public_keys={})

    assert report["status"] == "complete"
    assert captured["snapshot_dir"] == pair_dir.resolve()
    assert captured["output_root"] == tmp_path.resolve()


def test_missing_ohlc_archive_gets_one_fetch_attempt_and_failure_is_reported(monkeypatch, tmp_path):
    fit_fn, _, _ = _install_small_study(monkeypatch, tmp_path)
    events = []
    original_close_loader = pipeline.load_snapshot

    def close_loader(*args, **kwargs):
        events.append("close_gate")
        return original_close_loader(*args, **kwargs)

    def missing_ohlc_loader(directory, sessions=None, *, require_point_in_time=True, trusted_public_keys=None):
        events.append("ohlc_strict_gate" if require_point_in_time else "ohlc_diagnostic")
        raise FileNotFoundError("no OHLC archive")

    def failed_fetch(*args, **kwargs):
        events.append("ohlc_fetch")
        raise RuntimeError("network unavailable")

    def tracked_fit(x, y, config):
        events.append("fit")
        return fit_fn(x, y, config)

    monkeypatch.setattr(pipeline, "load_snapshot", close_loader)
    monkeypatch.setattr(pipeline, "load_ohlc_snapshot", missing_ohlc_loader)
    monkeypatch.setattr(pipeline, "fetch_ohlc_snapshot", failed_fetch)

    report, _, _ = pipeline.run_extended_experiment(
        snapshot_dir=tmp_path, output_root=tmp_path / "ohlc-fetch-failure", fit_fn=tracked_fit,
        trusted_public_keys={"fixture": "trusted-pem"}, parallel_workers=1,
        selection_years=(2015,), min_train=1, min_validation=1, progress=None, resume=False)

    assert events.count("ohlc_fetch") == 1
    assert events.index("close_gate") < events.index("ohlc_fetch") < events.index("fit")
    excluded = report["excluded_ohlc_candidates"]
    assert len(excluded) == 14
    assert all("OHLC fetch failed: RuntimeError: network unavailable" in item["detail"]
               for item in excluded)


def test_missing_ohlc_fetch_is_loaded_but_remains_exploratory_without_evidence(monkeypatch, tmp_path):
    fit_fn, _, _ = _install_small_study(monkeypatch, tmp_path)
    fetched = {"available": False, "calls": 0}
    feature_id = "high_low_range_1obs"
    ohlc = pd.DataFrame([{"date": "2015-01-02", "symbol": "SPY", "adjusted_open": 9.5,
                          "adjusted_high": 10.5, "adjusted_low": 9., "adjusted_close": 10.}])
    ohlc_report = {"training_eligibility": "blocked", "snapshot_id": "fetched-yahoo-ohlc",
                   "price_convention": "Yahoo auto_adjust=True; adjusted OHLC"}

    def ohlc_loader(directory, sessions=None, *, require_point_in_time=True, trusted_public_keys=None):
        if not fetched["available"]:
            raise FileNotFoundError("no OHLC archive")
        if require_point_in_time:
            raise ValueError("Training blocked: no signed OHLC availability evidence")
        return ohlc.copy(), ohlc_report

    def fake_fetch(*args, **kwargs):
        fetched["calls"] += 1
        fetched["available"] = True
        return ohlc.copy(), ohlc_report

    observations, exclusions = _synthetic_observations()
    observations[feature_id] = 0.1
    observations.attrs["feature_ids_by_symbol"] = {"SPY": (feature_id,)}
    monkeypatch.setattr(pipeline, "load_ohlc_snapshot", ohlc_loader)
    monkeypatch.setattr(pipeline, "fetch_ohlc_snapshot", fake_fetch)
    monkeypatch.setattr(pipeline, "make_observations", lambda *args, **kwargs:
                        (observations.copy(), exclusions.copy()))

    report, _, _ = pipeline.run_extended_experiment(
        snapshot_dir=tmp_path, output_root=tmp_path / "fetched-yahoo-ohlc", fit_fn=fit_fn,
        trusted_public_keys={"fixture": "trusted-pem"}, parallel_workers=1,
        selection_years=(2015,), min_train=1, min_validation=1, progress=None, resume=False)

    assert fetched["calls"] == 1
    assert feature_id in report["symbols"]["SPY"]["sample"]["candidate_features"]
    assert report["data_mode"] == "exploratory_unverified"
    assert report["point_in_time_validated"] is False


def test_existing_ohlc_report_is_not_replaced_or_refetched(monkeypatch, tmp_path):
    fit_fn, _, _ = _install_small_study(monkeypatch, tmp_path)
    report_path = tmp_path / "ohlc_snapshot_report.json"
    original_bytes = b'{"snapshot_id":"preserve-existing"}\n'
    report_path.write_bytes(original_bytes)
    fetches = []

    def missing_ohlc_loader(*args, **kwargs):
        raise FileNotFoundError("referenced OHLC archive is missing")

    monkeypatch.setattr(pipeline, "load_ohlc_snapshot", missing_ohlc_loader)
    monkeypatch.setattr(pipeline, "fetch_ohlc_snapshot", lambda *a, **k: fetches.append((a, k)))

    report, _, _ = pipeline.run_extended_experiment(
        snapshot_dir=tmp_path, output_root=tmp_path / "preserve-ohlc-report", fit_fn=fit_fn,
        trusted_public_keys={"fixture": "trusted-pem"}, parallel_workers=1,
        selection_years=(2015,), min_train=1, min_validation=1, progress=None, resume=False)

    assert fetches == []
    assert report_path.read_bytes() == original_bytes
    assert len(report["excluded_ohlc_candidates"]) == 14


def test_extended_pipeline_runs_unverified_close_as_exploratory(monkeypatch, tmp_path):
    fit_fn, calls, _ = _install_small_study(monkeypatch, tmp_path)
    report_without_evidence = {
        "training_eligibility": "blocked", "snapshot_id": "close1",
        "versioned_directory": "snapshots/close1", "snapshot_sha256": "sha-close",
        "start_date": "2015-01-02", "end_date": "2018-01-04",
        "price_convention": "Yahoo adjusted historical prices",
    }

    def close_loader(directory, *, require_point_in_time, trusted_public_keys):
        if require_point_in_time:
            raise ValueError("Training blocked: no signed historical availability manifest")
        return pd.DataFrame([{"date": "2015-01-02", "symbol": "SPY", "adjusted_close": 10.}]), report_without_evidence

    monkeypatch.setattr(pipeline, "load_snapshot", close_loader)
    report, _, _ = pipeline.run_extended_experiment(
        snapshot_dir=tmp_path, output_root=tmp_path / "exploratory", fit_fn=fit_fn,
        trusted_public_keys={"fixture": "trusted-pem"}, parallel_workers=1,
        selection_years=(2015,), min_train=1, min_validation=1, progress=None, resume=False)

    assert report["status"] == "complete"
    assert report["data_mode"] == "exploratory_unverified"
    assert report["study_eligibility"] == "exploratory_unverified"
    assert report["point_in_time_validated"] is False
    assert "Yahoo Finance historical prices do not establish when" in report["point_in_time_limitation"]
    assert report["point_in_time_evidence"]["close"]["verified"] is False
    assert calls["selection"] > 0


def test_unverified_but_validated_yahoo_ohlc_is_used_only_as_exploratory(monkeypatch, tmp_path):
    fit_fn, _, _ = _install_small_study(monkeypatch, tmp_path)
    close_row = {"date": "2015-01-02", "symbol": "SPY", "adjusted_close": 10.}
    ohlc = pd.DataFrame([{"date": "2015-01-02", "symbol": "SPY", "adjusted_open": 9.5,
                          "adjusted_high": 10.5, "adjusted_low": 9., "adjusted_close": 10.}])
    ohlc_report = {"training_eligibility": "blocked", "snapshot_id": "yahoo-ohlc",
                   "price_convention": "Yahoo auto_adjust=True; adjusted OHLC"}

    def ohlc_loader(directory, sessions=None, *, require_point_in_time=True, trusted_public_keys=None):
        if require_point_in_time:
            raise ValueError("Training blocked: no signed OHLC availability evidence")
        return ohlc.copy(), ohlc_report

    observations, exclusions = _synthetic_observations()
    feature_id = "high_low_range_1obs"
    observations[feature_id] = 0.1
    observations.attrs["feature_ids_by_symbol"] = {"SPY": (feature_id,)}
    monkeypatch.setattr(pipeline, "load_ohlc_snapshot", ohlc_loader)
    monkeypatch.setattr(pipeline, "make_observations", lambda *args, **kwargs:
                        (observations.copy(), exclusions.copy()))

    report, _, _ = pipeline.run_extended_experiment(
        snapshot_dir=tmp_path, output_root=tmp_path / "unverified-yahoo-ohlc", fit_fn=fit_fn,
        trusted_public_keys={"fixture": "trusted-pem"}, parallel_workers=1,
        selection_years=(2015,), min_train=1, min_validation=1, progress=None, resume=False)

    assert feature_id in report["symbols"]["SPY"]["sample"]["candidate_features"]
    assert report["data_mode"] == "exploratory_unverified"
    assert report["point_in_time_validated"] is False
    assert report["point_in_time_evidence"]["ohlc"]["verified"] is False
    assert report["point_in_time_limitation"]


def test_completed_selection_checkpoint_resumes_without_repeating_selection_fits(monkeypatch, tmp_path):
    _install_small_study(monkeypatch, tmp_path)
    original_final_fit = pipeline._fit_selected_columns
    fail_once = [True]

    def interrupt_first_final_fit(*args, **kwargs):
        if fail_once[0]:
            fail_once[0] = False
            raise RuntimeError("synthetic interruption after completed selections")
        return original_final_fit(*args, **kwargs)

    original_select = pipeline.select_features
    evaluated_fit_counts = []

    def count_selection_fits(*args, **kwargs):
        cached_count = len(kwargs.get("cached_evaluations") or ())
        result = original_select(*args, **kwargs)
        evaluated_fit_counts.append(result["set_count"] - cached_count)
        return result

    monkeypatch.setattr(pipeline, "_fit_selected_columns", interrupt_first_final_fit)
    monkeypatch.setattr(pipeline, "select_features", count_selection_fits)
    args = {"snapshot_dir": tmp_path, "output_root": tmp_path / "results",
            "config": pipeline.MLPConfig(max_iter=2),
            "trusted_public_keys": {"fixture": "trusted-pem"}, "parallel_workers": 1,
            "selection_years": (2015,), "min_train": 1, "min_validation": 1, "progress": None}
    with pytest.raises(RuntimeError, match="synthetic interruption"):
        pipeline.run_extended_experiment(**args)
    selection_calls_after_interrupt = len(evaluated_fit_counts)
    first_selection_fit_count = sum(evaluated_fit_counts)
    assert first_selection_fit_count > 0
    checkpoint_files = list((tmp_path / "results" / "extended_checkpoints").glob("*.json"))
    assert len(checkpoint_files) == 1
    checkpoint = json.loads(checkpoint_files[0].read_text())
    assert checkpoint["status"] == "in_progress"
    assert set(checkpoint["evaluations"]) == {"SPY:extended", "SPY:lag_only"}
    report, _, _ = pipeline.run_extended_experiment(**args)
    assert report["status"] == "complete"
    assert len(evaluated_fit_counts) > selection_calls_after_interrupt
    assert sum(evaluated_fit_counts[selection_calls_after_interrupt:]) == 0
    completed_calls = len(evaluated_fit_counts)
    repeated_report, _, repeated_dir = pipeline.run_extended_experiment(**args)
    assert repeated_report["result_directory"] == report["result_directory"]
    assert repeated_dir.name == report["result_directory"]
    assert len(evaluated_fit_counts) == completed_calls


def test_extended_pipeline_rejects_tampered_checkpoint_fingerprint(monkeypatch, tmp_path):
    _install_small_study(monkeypatch, tmp_path)
    args = {"snapshot_dir": tmp_path, "output_root": tmp_path / "results",
            "config": pipeline.MLPConfig(max_iter=2),
            "trusted_public_keys": {"fixture": "trusted-pem"}, "parallel_workers": 1,
            "selection_years": (2015,), "min_train": 1, "min_validation": 1, "progress": None}
    pipeline.run_extended_experiment(**args)
    checkpoint_path = next((tmp_path / "results" / "extended_checkpoints").glob("*.json"))
    checkpoint = json.loads(checkpoint_path.read_text())
    checkpoint["fingerprint"] = "tampered"
    checkpoint_path.write_text(json.dumps(checkpoint))
    with pytest.raises(ValueError, match="fingerprint"):
        pipeline.run_extended_experiment(**args)


def test_failed_new_run_does_not_replace_previous_complete_report_pointer(monkeypatch, tmp_path):
    _install_small_study(monkeypatch, tmp_path)
    original_final_fit = pipeline._fit_selected_columns
    fail_once = [True]

    def interrupt_first_final_fit(*args, **kwargs):
        if fail_once[0]:
            fail_once[0] = False
            raise RuntimeError("synthetic interruption after completed selections")
        return original_final_fit(*args, **kwargs)

    monkeypatch.setattr(pipeline, "_fit_selected_columns", interrupt_first_final_fit)
    output = tmp_path / "results"
    output.mkdir()
    previous = {"status": "complete", "run_id": "previous", "result_directory": "previous-dir"}
    report_pointer = output / "extended_experiment_report.json"
    results_pointer = output / "extended_experiment_results.json"
    report_pointer.write_text(json.dumps(previous))
    results_pointer.write_text(json.dumps(previous))
    args = {"snapshot_dir": tmp_path, "output_root": output, "fit_fn": _stable_mean_fit,
            "trusted_public_keys": {"fixture": "trusted-pem"}, "parallel_workers": 1,
            "selection_years": (2015,), "min_train": 1, "min_validation": 1, "progress": None,
            "resume": False}
    with pytest.raises(RuntimeError, match="synthetic interruption"):
        pipeline.run_extended_experiment(**args)
    assert json.loads(report_pointer.read_text()) == previous
    assert json.loads(results_pointer.read_text()) == previous
    status = json.loads((output / "extended_run_status.json").read_text())
    assert status["status"] == "incomplete"


def test_fit_callable_implementation_is_part_of_checkpoint_fingerprint(monkeypatch, tmp_path):
    _install_small_study(monkeypatch, tmp_path)
    args = {"snapshot_dir": tmp_path, "output_root": tmp_path / "results",
            "trusted_public_keys": {"fixture": "trusted-pem"}, "parallel_workers": 1,
            "selection_years": (2015,), "min_train": 1, "min_validation": 1, "progress": None,
            "resume": False}
    pipeline.run_extended_experiment(fit_fn=_stable_mean_fit, **args)
    pipeline.run_extended_experiment(fit_fn=_stable_alternate_fit, **args)
    checkpoints = list((tmp_path / "results" / "extended_checkpoints").glob("*.json"))
    assert len(checkpoints) == 2
    components = [json.loads(path.read_text())["fingerprint_components"] for path in checkpoints]
    assert components[0]["fit_callable"] != components[1]["fit_callable"]
    assert all(component["return_definition"] == pipeline.RETURN_DEFINITION for component in components)
    assert components[0]["return_definition_metadata"] == pipeline.RETURN_DEFINITION_METADATA


def test_return_definition_change_uses_a_separate_checkpoint_without_mutating_old_one(monkeypatch, tmp_path):
    _install_small_study(monkeypatch, tmp_path)
    monkeypatch.setattr(pipeline, "fit_model", _stable_mean_fit)
    args = {"snapshot_dir": tmp_path, "output_root": tmp_path / "results",
            "trusted_public_keys": {"fixture": "trusted-pem"}, "parallel_workers": 1,
            "selection_years": (2015,), "min_train": 1, "min_validation": 1,
            "progress": None}
    pipeline.run_extended_experiment(**args)
    old_path = next((tmp_path / "results" / "extended_checkpoints").glob("*.json"))
    old_bytes = old_path.read_bytes()
    old_fingerprint = json.loads(old_bytes)["fingerprint"]

    monkeypatch.setattr(pipeline, "RETURN_DEFINITION", "compounded_simple_v2")
    report, _, _ = pipeline.run_extended_experiment(**args)

    checkpoints = list((tmp_path / "results" / "extended_checkpoints").glob("*.json"))
    assert len(checkpoints) == 2
    new_checkpoint = next(path for path in checkpoints if path != old_path)
    new_components = json.loads(new_checkpoint.read_text())["fingerprint_components"]
    assert new_components["return_definition"] == "compounded_simple_v2"
    assert json.loads(new_checkpoint.read_text())["fingerprint"] != old_fingerprint
    assert report["return_definition"] == "compounded_simple_v2"
    assert old_path.read_bytes() == old_bytes


def test_resume_rejects_mutable_fit_callable_closure(monkeypatch, tmp_path):
    fit_fn, _, _ = _install_small_study(monkeypatch, tmp_path)
    with pytest.raises(ValueError, match="stable immutable captured state"):
        pipeline.run_extended_experiment(
            snapshot_dir=tmp_path, output_root=tmp_path / "unstable-fit", fit_fn=fit_fn,
            trusted_public_keys={"fixture": "trusted-pem"}, parallel_workers=1,
            selection_years=(2015,), min_train=1, min_validation=1, progress=None)


def test_non_resumable_run_keeps_prior_fingerprint_checkpoint(monkeypatch, tmp_path):
    fit_fn, _, _ = _install_small_study(monkeypatch, tmp_path)
    args = {"snapshot_dir": tmp_path, "output_root": tmp_path / "non-resumable",
            "fit_fn": fit_fn, "trusted_public_keys": {"fixture": "trusted-pem"},
            "parallel_workers": 1, "selection_years": (2015,), "min_train": 1,
            "min_validation": 1, "progress": None, "resume": False}

    pipeline.run_extended_experiment(**args)
    checkpoint_paths = sorted((tmp_path / "non-resumable" / "extended_checkpoints").glob("*.json"))
    assert len(checkpoint_paths) == 1
    previous_checkpoint_path = checkpoint_paths[0]
    previous_checkpoint = previous_checkpoint_path.read_bytes()
    assert json.loads(previous_checkpoint)["status"] == "completed"

    pipeline.run_extended_experiment(**args)

    checkpoint_paths = sorted((tmp_path / "non-resumable" / "extended_checkpoints").glob("*.json"))
    assert len(checkpoint_paths) == 2
    assert previous_checkpoint_path.read_bytes() == previous_checkpoint


def test_keyword_only_defaults_are_included_in_callable_fingerprint():
    def fit_with_alpha(x, y, config, *, alpha=1):
        return MeanModel(float(np.mean(y)) + alpha), []

    alpha_one = types.FunctionType(fit_with_alpha.__code__, fit_with_alpha.__globals__,
                                   fit_with_alpha.__name__, fit_with_alpha.__defaults__,
                                   fit_with_alpha.__closure__)
    alpha_one.__kwdefaults__ = {"alpha": 1}
    alpha_two = types.FunctionType(fit_with_alpha.__code__, fit_with_alpha.__globals__,
                                   fit_with_alpha.__name__, fit_with_alpha.__defaults__,
                                   fit_with_alpha.__closure__)
    alpha_two.__kwdefaults__ = {"alpha": 2}
    first = pipeline._callable_fingerprint(alpha_one)
    second = pipeline._callable_fingerprint(alpha_two)

    assert first["code_sha256"] == second["code_sha256"]
    assert first["captured_state"] != second["captured_state"]
    assert first["state_fingerprintable"] is True
    assert first["resumable"] is False


def test_mutable_keyword_only_default_is_not_fingerprintable_for_resume():
    def fit_with_mutable_default(x, y, config, *, options=None):
        return MeanModel(float(np.mean(y))), []

    fit_with_mutable_default.__kwdefaults__ = {"options": {"alpha": 1}}
    fingerprint = pipeline._callable_fingerprint(fit_with_mutable_default)

    assert fingerprint["state_fingerprintable"] is False
    assert fingerprint["resumable"] is False
    assert fingerprint["captured_state"] is None


def test_ohlc_close_mismatch_excludes_only_affected_etf(monkeypatch, tmp_path):
    dates = pd.to_datetime(["2017-01-02"])
    close = pd.DataFrame([{"date": dates[0], "symbol": symbol, "adjusted_close": 10.}
                          for symbol in ("SPY", "SHY")])
    report = {"training_eligibility": "eligible", "snapshot_id": "c", "verified_point_in_time_evidence": {"verified": True}}
    ohlc = pd.DataFrame([
        {"date": dates[0], "symbol": "SPY", "adjusted_open": 9., "adjusted_high": 11.,
         "adjusted_low": 8., "adjusted_close": 10.},
        {"date": dates[0], "symbol": "SHY", "adjusted_open": 9., "adjusted_high": 12.,
         "adjusted_low": 8., "adjusted_close": 11.},
    ])
    ohlc_report = {"training_eligibility": "eligible", "snapshot_id": "o",
                   "verified_point_in_time_evidence": {"verified": True}}
    monkeypatch.setattr(pipeline, "load_snapshot", lambda *a, **k: (close.copy(), report))
    monkeypatch.setattr(pipeline, "load_ohlc_snapshot", lambda *a, **k: (ohlc.copy(), ohlc_report))
    paired, _, _, reasons = pipeline._extended_snapshot_pair(tmp_path, {"trusted": "pem"})
    assert reasons == {"SHY": "Signed OHLC Close differs from signed close snapshot"}
    assert paired.loc[paired.symbol == "SPY", "adjusted_high"].notna().all()
    assert paired.loc[paired.symbol == "SHY", ["adjusted_open", "adjusted_high", "adjusted_low"]].isna().all().all()


def test_test_period_ohlc_close_mismatch_preserves_development_candidate_data(monkeypatch, tmp_path):
    dates = pd.to_datetime(["2017-01-02", "2018-01-02"])
    close = pd.DataFrame([{"date": date, "symbol": "SPY", "adjusted_close": 10.}
                          for date in dates])
    report = {"training_eligibility": "eligible", "snapshot_id": "c",
              "verified_point_in_time_evidence": {"verified": True}}
    ohlc = pd.DataFrame([
        {"date": dates[0], "symbol": "SPY", "adjusted_open": 9., "adjusted_high": 11.,
         "adjusted_low": 8., "adjusted_close": 10.},
        {"date": dates[1], "symbol": "SPY", "adjusted_open": 9., "adjusted_high": 12.,
         "adjusted_low": 8., "adjusted_close": 11.},
    ])
    ohlc_report = {"training_eligibility": "eligible", "snapshot_id": "o",
                   "verified_point_in_time_evidence": {"verified": True}}
    monkeypatch.setattr(pipeline, "load_snapshot", lambda *a, **k: (close.copy(), report))
    monkeypatch.setattr(pipeline, "load_ohlc_snapshot", lambda *a, **k: (ohlc.copy(), ohlc_report))

    paired, _, _, reasons = pipeline._extended_snapshot_pair(tmp_path, {"trusted": "pem"})

    development_row = paired.loc[paired.date == dates[0]].iloc[0]
    test_row = paired.loc[paired.date == dates[1]].iloc[0]
    assert development_row[["adjusted_open", "adjusted_high", "adjusted_low"]].notna().all()
    assert test_row[["adjusted_open", "adjusted_high", "adjusted_low"]].isna().all()
    assert reasons == {}


def test_test_period_ohlc_mismatch_does_not_remove_candidates_in_pipeline(monkeypatch, tmp_path):
    fit_fn, _, _ = _install_small_study(monkeypatch, tmp_path)
    dates = pd.to_datetime(["2017-01-02", "2018-01-02"])
    close = pd.DataFrame([{"date": date, "symbol": "SPY", "adjusted_close": 10.}
                          for date in dates])
    close_report = {"training_eligibility": "eligible", "snapshot_id": "close1",
                    "versioned_directory": "snapshots/close1", "snapshot_sha256": "sha-close",
                    "start_date": "2015-01-02", "end_date": "2018-01-04",
                    "price_convention": "signed synthetic fixture",
                    "verified_point_in_time_evidence": {"status": "verified", "verified": True}}
    ohlc = pd.DataFrame([
        {"date": dates[0], "symbol": "SPY", "adjusted_open": 9., "adjusted_high": 11.,
         "adjusted_low": 8., "adjusted_close": 10.},
        {"date": dates[1], "symbol": "SPY", "adjusted_open": 9., "adjusted_high": 12.,
         "adjusted_low": 8., "adjusted_close": 11.},
    ])
    ohlc_report = {"training_eligibility": "eligible", "snapshot_id": "ohlc1",
                   "price_convention": "signed synthetic fixture",
                   "verified_point_in_time_evidence": {"status": "verified", "verified": True}}
    monkeypatch.setattr(pipeline, "load_snapshot", lambda *a, **k: (close.copy(), close_report))
    monkeypatch.setattr(pipeline, "load_ohlc_snapshot", lambda *a, **k: (ohlc.copy(), ohlc_report))
    observed_pair = []

    def observations(snapshot, **kwargs):
        observed_pair.append(snapshot.copy())
        return _synthetic_observations()

    monkeypatch.setattr(pipeline, "make_observations", observations)

    report, _, _ = pipeline.run_extended_experiment(
        snapshot_dir=tmp_path, output_root=tmp_path / "ohlc-pipeline", fit_fn=fit_fn,
        trusted_public_keys={"fixture": "trusted-pem"}, parallel_workers=1,
        selection_years=(2015,), min_train=1, min_validation=1, progress=None, resume=False)

    assert report["status"] == "complete"
    passed_to_dataset = observed_pair[0]
    assert passed_to_dataset.loc[passed_to_dataset.date == dates[0], "adjusted_high"].notna().all()
    assert passed_to_dataset.loc[passed_to_dataset.date == dates[1], "adjusted_high"].isna().all()
    assert report["symbols"]["SPY"]["extended_selection"]["feature_count"] == 3


def test_lag_only_sffs_uses_numeric_order_for_tied_lags(monkeypatch, tmp_path):
    fit_fn, _, _ = _install_small_study(monkeypatch, tmp_path)
    monkeypatch.setattr(pipeline, "LAG_COLUMNS", ("lag_2", "lag_10"))
    observations, exclusions = _synthetic_observations()
    observations = observations.drop(columns=["lag_1", "lag_2"]).assign(lag_2=1., lag_10=1.)
    observations.attrs["feature_ids_by_symbol"] = {"SPY": ("extra",)}
    monkeypatch.setattr(pipeline, "make_observations", lambda *args, **kwargs:
                        (observations.copy(), exclusions.copy()))

    report, _, _ = pipeline.run_extended_experiment(
        snapshot_dir=tmp_path, output_root=tmp_path / "numeric-lags", fit_fn=fit_fn,
        trusted_public_keys={"fixture": "trusted-pem"}, parallel_workers=1,
        selection_years=(2015,), min_train=1, min_validation=1, progress=None, resume=False)

    selected = report["symbols"]["SPY"]["lag_only_selection"]["selected_features"]
    assert selected == ["lag_2"]
