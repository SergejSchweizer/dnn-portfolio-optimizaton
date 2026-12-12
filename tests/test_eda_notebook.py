from pathlib import Path

import nbformat
import pytest

from etf_prices.notebook_runner import publish_notebook


def test_failed_clean_kernel_execution_preserves_saved_notebook_and_cleans_temps(tmp_path):
    notebook_dir = tmp_path / "notebooks"
    notebook_dir.mkdir()
    target = notebook_dir / "etf_study.ipynb"
    target.write_text("previous successful notebook")
    stale = notebook_dir / ".etf_study.executing.stale.ipynb"
    stale.write_text("stale temporary output")
    source = nbformat.v4.new_notebook(cells=[nbformat.v4.new_code_cell("raise RuntimeError('deliberate test failure')")])
    nbformat.write(source, target)
    before = target.read_bytes()

    with pytest.raises(Exception, match="deliberate test failure"):
        publish_notebook(target, tmp_path)

    assert target.read_bytes() == before
    assert not list(notebook_dir.glob(".etf_study.executing.*.ipynb"))


def test_saved_study_notebook_is_executed_and_runner_defaults_to_it():
    root = Path(__file__).resolve().parents[1]
    path = root / "notebooks/etf_study.ipynb"
    notebook = nbformat.read(path, as_version=4)
    code_cells = [cell for cell in notebook.cells if cell.cell_type == "code"]
    outputs = [out for cell in code_cells for out in cell.get("outputs", [])]
    markdown = "\n".join(cell.source for cell in notebook.cells if cell.cell_type == "markdown")
    conditionally_unrendered = {
        "from etf_prices.notebook_sections import NotebookStudy\npaper = NotebookStudy.from_cached()\npaper.render_initialization()",
        "paper.render_forecast_design()",
        'print("Final full-history model fit is distinct from the five plotted annual refits; in-sample fit diagnostics are not shown here.")',
        'print("Annual selected feature sets and their validation summaries are represented by the verified annual results above; no other experiment is loaded.")',
        'print("The exact completed annual walk-forward results are rendered above; no other saved experiment is used.")',
        'print("Discussion is limited to the validated pinned annual run shown above.")',
    }
    assert code_cells
    assert all(
        ((cell.execution_count is None and not cell.outputs)
         or (cell.execution_count is not None and bool(cell.outputs))) if cell.source in conditionally_unrendered
        else (cell.execution_count is not None and bool(cell.outputs))
        for cell in code_cells
    )
    assert not [out for out in outputs if out.output_type == "error"]
    assert any(out.output_type == "display_data" and "image/png" in out.data for out in outputs)
    assert "etf_study.ipynb" in (root / "src/etf_prices/notebook_runner.py").read_text()
    assert "etf_eda.ipynb" not in markdown and "etf_mlp.ipynb" not in markdown
