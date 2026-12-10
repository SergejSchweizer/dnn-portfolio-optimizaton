import csv
import json
import nbformat
import numpy as np
import pytest
import shutil
from datetime import datetime, timezone
from pathlib import Path

from etf_prices.notebook_runner import publish_notebook
from etf_prices.calendar import expected_sessions
from etf_prices.config import END_DATE, FUNDS, START_DATE


def test_failed_clean_kernel_execution_preserves_saved_notebook_and_cleans_temps(tmp_path):
    notebook_dir = tmp_path / "notebooks"
    notebook_dir.mkdir()
    target = notebook_dir / "etf_eda.ipynb"
    target.write_text("previous successful notebook")
    stale = notebook_dir / ".etf_eda.executing.stale.ipynb"
    stale.write_text("stale temporary output")
    source = nbformat.v4.new_notebook(cells=[nbformat.v4.new_code_cell("raise RuntimeError('deliberate test failure')")])
    nbformat.write(source, target)
    before = target.read_bytes()

    with pytest.raises(Exception, match="deliberate test failure"):
        publish_notebook(target, tmp_path)

    assert target.read_bytes() == before
    assert not list(notebook_dir.glob(".etf_eda.executing.*.ipynb"))


def test_saved_notebook_has_executed_outputs_and_required_analysis(tmp_path):
    source = Path(__file__).resolve().parents[1] / "notebooks/etf_eda.ipynb"
    path = tmp_path / "notebooks" / "etf_eda.ipynb"
    path.parent.mkdir(parents=True)
    shutil.copy2(source, path)
    root = tmp_path / "fixture-project"
    (root / "notebooks").mkdir(parents=True)
    (root / "pyproject.toml").write_text("[project]\nname='fixture'\n")
    sample_dir = root / "data/test"
    sample_dir.mkdir(parents=True)
    sessions = expected_sessions()
    run_id = "hermetic-notebook-fixture"
    with (sample_dir / "etf_adjusted_close.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["run_id", "date", "symbol", "adjusted_close"])
        writer.writeheader()
        for fund_index, symbol in enumerate(FUNDS):
            for i, session in enumerate(sessions):
                price = 100.0 + fund_index * 7.0 + i * (0.008 + fund_index * 0.001) + 2.5 * np.sin(i / 17 + fund_index) + 1.2 * np.cos(i / 71 + fund_index)
                writer.writerow({"run_id": run_id, "date": session.isoformat(), "symbol": symbol, "adjusted_close": f"{price:.8f}"})
    (sample_dir / "etf_collection_report.json").write_text(json.dumps({
        "run_id": run_id, "status": "complete", "sample_role": "test",
        "requested_interval": {"start": START_DATE.isoformat(), "end_inclusive": END_DATE.isoformat()},
        "source": "Yahoo Finance via yfinance", "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "adjustment_convention": "auto_adjust=True; adjusted close", "symbols": FUNDS,
    }))
    publish_notebook(path, root)
    notebook = nbformat.read(path, as_version=4)
    code_cells = [cell for cell in notebook.cells if cell.cell_type == "code"]
    outputs = [out for cell in code_cells for out in cell.get("outputs", [])]
    text = "\n".join(cell.source for cell in notebook.cells)
    assert code_cells and all(cell.execution_count is not None for cell in code_cells)
    assert notebook.metadata["kernelspec"]["name"] == "python3"
    assert sum(out.output_type == "display_data" and "image/png" in out.data for out in outputs) >= 9
    assert "ADF" in text and "covariance" in text and "seasonality" in text and "weekday" in text.lower() and "spearman" in text.lower() and "pearson" in text.lower()
    streams = [out.text for out in outputs if out.output_type == "stream"]
    assert any("1258" in text for text in streams)
    assert any("Return observation counts supporting each weekday mean" in text for text in streams)
    assert any("mean weekday averages range" in text and "descriptive" in text for text in streams)
    assert any("Pearson and Spearman differ most" in text for text in streams)
    assert any("Price-level correlations may reflect shared trends and nonstationary price-level movement" in text for text in streams)
    assert any("Pearson and Spearman" in text for text in streams)
