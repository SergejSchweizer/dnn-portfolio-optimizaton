import json
from pathlib import Path


def test_study_notebook_uses_extended_only_cached_helper():
    notebook_path = Path(__file__).parents[1] / "notebooks" / "etf_study.ipynb"
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    source = "\n".join("".join(cell.get("source", [])) for cell in notebook["cells"])
    helper = notebook_path.parents[1] / "src" / "etf_prices" / "notebook_sections.py"
    study = notebook_path.parents[1] / "src" / "etf_prices" / "study.py"
    renderer = helper.read_text(encoding="utf-8")
    study_source = study.read_text(encoding="utf-8")
    source += renderer
    assert 'EXPERIMENT_MODE = "legacy"' not in source
    assert "study.run_full_experiment" not in source
    assert "study.run_extended_full_experiment" not in source
    assert "load_saved_experiment(" in source
    assert "extended=False" not in source
    assert "def from_cached" in source
    assert "full_rerun=False" in source
    assert "extended=True" in source
    assert "ETF_POINT_IN_TIME_PUBLIC_KEYS" in study_source
    assert "Yahoo historical data does not establish when each value first became available" in study_source
    assert "exploratory" in source.lower()
    assert "Final extended-run metrics are not available" in source
    assert "Final selected subsets and held-out metrics are not available" in source
