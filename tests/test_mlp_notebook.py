import hashlib
from datetime import datetime
from pathlib import Path

import nbformat
import numpy as np
import pandas as pd

from etf_prices.mlp.config import SYMBOLS
from etf_prices.mlp.snapshot import expected_sessions


class ConstantModel:
    def predict(self, frame):
        return np.zeros(len(frame))


def test_synthetic_end_to_end_saves_models_predictions_metrics_and_provenance(tmp_path, monkeypatch):
    from etf_prices.mlp import pipeline
    sessions = expected_sessions(datetime(2014, 1, 1).date(), datetime(2018, 3, 30).date())
    records = []
    for fund_index, symbol in enumerate(SYMBOLS):
        for i, d in enumerate(sessions):
            value = 100. + fund_index * 10 + i * (0.02 + fund_index * .001) + 2 * np.sin(i / 11 + fund_index)
            records.append({"snapshot_id": "synthetic", "date": pd.Timestamp(d), "symbol": symbol, "adjusted_close": value})
    snapshot = pd.DataFrame(records)
    report = {"snapshot_id": "synthetic", "source": "fixture", "source_version": "test", "price_convention": "adjusted", "start_date": "2014-01-01", "end_date": "2018-03-30"}
    monkeypatch.setattr(pipeline, "load_snapshot", lambda _: (snapshot, report))
    result, predictions, result_dir = pipeline.run_experiment(
        snapshot_dir=tmp_path, output_root=tmp_path / "out", selection_years=(2017,),
        min_train=100, min_validation=20,
        fit_fn=lambda x, y, config: (ConstantModel(), []), progress=None,
    )
    assert result["status"] == "complete"
    assert result["selection_method"] == "Sequential Forward Floating Selection (SFFS)"
    assert result["selection_fit_count"] == sum(result["symbols"][symbol]["selection"]["fit_count"] for symbol in SYMBOLS)
    assert result["final_fit_count"] == 5
    assert result["total_mlp_fit_count"] == result["selection_fit_count"] + 5
    assert all(result["symbols"][symbol]["selection"]["feature_count"] == 30 for symbol in SYMBOLS)
    assert set(predictions.split) == {"train", "test"}
    assert set(predictions.symbol) == set(SYMBOLS)
    assert len(list((result_dir / "models").glob("*.joblib"))) == 5
    assert (result_dir / "predictions.csv").is_file()
    archive = result_dir / "provenance/historical_snapshot.csv"
    assert archive.is_file()
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == result["snapshot_archive"]["sha256"]
    assert (tmp_path / "out/experiment_report.json").read_text().find('"status": "complete"') >= 0


def test_study_notebook_has_linked_steps_and_delegates_to_render_helpers():
    path = Path(__file__).resolve().parents[1] / "notebooks/etf_study.ipynb"
    notebook = nbformat.read(path, as_version=4)
    markdown = "\n".join(cell.source for cell in notebook.cells if cell.cell_type == "markdown")
    assert "**Contents**" in markdown
    assert "# Step 1 —" in markdown and "# Step 2 —" in markdown
    code = "\n".join(cell.source for cell in notebook.cells if cell.cell_type == "code")
    assert "paper.render_annual_expanding_results()" in code
    helpers = Path(__file__).resolve().parents[1].joinpath("src/etf_prices/notebook_sections.py").read_text()
    assert "load_annual_parallel_oos" in helpers
    assert "annual_block_predictions.csv" in helpers
    assert '"Annual OOS RMSE (%)"' in helpers
    assert "final full-history fit" in helpers


def test_failed_notebook_execution_does_not_replace_previous_and_cleans_temp(tmp_path):
    from etf_prices.notebook_runner import publish_notebook
    import pytest
    path = tmp_path / "notebooks/etf_study.ipynb"
    path.parent.mkdir(parents=True)
    notebook = nbformat.v4.new_notebook(cells=[nbformat.v4.new_code_cell("raise RuntimeError('intentional')")])
    nbformat.write(notebook, path)
    before = path.read_bytes()
    with pytest.raises(Exception, match="intentional"):
        publish_notebook(path, tmp_path, timeout=60)
    assert path.read_bytes() == before
    assert not list(path.parent.glob(".etf_study.executing.*.ipynb"))
