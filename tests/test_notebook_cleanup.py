import ast
import json
from pathlib import Path

import nbformat


NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks/etf_study.ipynb"


def test_notebook_code_cells_only_initialize_and_render_helper_sections():
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    code_cells = [cell for cell in notebook.cells if cell.cell_type == "code"]
    assert len(code_cells) >= 10
    for cell in code_cells:
        assert len(cell.source.splitlines()) <= 3
        tree = ast.parse(cell.source)
        for node in ast.walk(tree):
            if isinstance(node, (ast.If, ast.For, ast.While, ast.Try, ast.With, ast.FunctionDef)):
                raise AssertionError(f"Notebook cell contains orchestration logic: {cell.source}")
    code = "\n".join(cell.source for cell in code_cells)
    assert "NotebookStudy.from_cached()" in code
    assert "EXPERIMENT_MODE" not in code
    assert "RETRAIN_" not in code
    assert "run_full_experiment" not in code
    assert "run_extended_full_experiment" not in code


def test_notebook_contains_no_legacy_experiment_results_or_controls():
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    text = "\n".join(cell.source for cell in notebook.cells)
    outputs = json.dumps([output for cell in notebook.cells for output in cell.get("outputs", [])])
    for forbidden in ("load_saved_experiment(study_inputs, extended=False)",
                      "run_full_experiment(", "RETRAIN_SFFS", "EXPERIMENT_MODE = \"legacy\""):
        assert forbidden not in text
    assert "paper.render_annual_expanding_results()" in text
    assert "final full-history model" in text.lower()
    assert "89a5930c-1c2d-418d-95fb-b879286d55fd" not in outputs


def test_all_code_cells_compile_and_saved_outputs_are_present():
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    code_cells = [cell for cell in notebook.cells if cell.cell_type == "code"]
    conditionally_unrendered = {
        "from etf_prices.notebook_sections import NotebookStudy\npaper = NotebookStudy.from_cached()\npaper.render_initialization()",
        "paper.render_forecast_design()",
        'print("Final full-history model fit is distinct from the five plotted annual refits; in-sample fit diagnostics are not shown here.")',
        'print("Annual selected feature sets and their validation summaries are represented by the verified annual results above; no other experiment is loaded.")',
        'print("The exact completed annual walk-forward results are rendered above; no other saved experiment is used.")',
        'print("Discussion is limited to the validated pinned annual run shown above.")',
    }
    for index, cell in enumerate(code_cells):
        compile(cell.source, f"notebook-cell-{index}", "exec")
        if cell.source in conditionally_unrendered:
            assert ((cell.execution_count is None and not cell.outputs)
                    or (cell.execution_count is not None and cell.outputs))
        else:
            assert cell.execution_count is not None
            assert cell.outputs
    assert any("image/png" in output.get("data", {})
               for cell in code_cells for output in cell.outputs)
