import re
from pathlib import Path

import nbformat


NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks/etf_study.ipynb"


def test_notebook_uses_scientific_paper_sections_and_citations():
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    markdown = "\n".join(cell.source for cell in notebook.cells if cell.cell_type == "markdown")
    for heading in (
        "## Abstract", "## 1. Introduction", "## 2.1 Sample and data sources",
        "# Step 1 — Data and Descriptive Analysis", "# Step 2 — Forecast Design and Results",
        "# 4. Discussion", "# 5. Limitations and Reproducibility",
        "# 6. Conclusion", "# 7. References",
    ):
        assert heading in markdown
    for citation in ("Pudil et al., 1994", "Dickey & Fuller, 1979", "Pedregosa et al., 2011",
                     "Yahoo Finance, n.d.", "yfinance project, n.d."):
        assert citation in markdown
    assert "LIRN Library was not consulted" in markdown
    assert "do not establish point-in-time availability" in markdown
    assert "Five annual SFFS refits" in markdown
    assert "not independent validation" in markdown
    links = re.findall(r"\]\(#([^)]+)\)", markdown)
    anchors = set(re.findall(r'<a id="([^"]+)"></a>', markdown))
    assert links and set(links) <= anchors


def test_notebook_authored_text_and_saved_outputs_are_english():
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    cells = [cell for cell in notebook.cells if cell.cell_type == "markdown"]
    cells += [cell for cell in notebook.cells if cell.cell_type == "code"]
    authored = "\n".join(cell.source for cell in cells)
    german_phrases = ("Zuletzt gespeicherte", "Abgeschlossene ETF-Auswahl", "Prozess-Liveness",
                      "Angezeigt wird", "Explorativ:", "Auswahlpaare")
    assert not any(phrase in authored for phrase in german_phrases)
    saved_text = []
    for cell in notebook.cells:
        for output in cell.get("outputs", []):
            if output.output_type == "stream":
                saved_text.append("".join(output.text))
            elif output.output_type in {"display_data", "execute_result"}:
                for mime in ("text/plain", "text/markdown", "text/html"):
                    if mime in output.get("data", {}):
                        value = output.data[mime]
                        saved_text.append("".join(value) if isinstance(value, list) else str(value))
    rendered = "\n".join(saved_text)
    assert not any(phrase in rendered for phrase in german_phrases)
    assert "Latest saved SFFS selections" not in rendered
    assert "donchian_breakout_down" in rendered
    assert "10f9058a-5e1b-4447-947d-96065e565c2d" in rendered
    assert "forward 25-XNYS-session compounded simple return" in authored
    assert "trailing $n$-session compounded simple return" in authored


def test_discussion_output_precedes_limitations_and_references_are_last_section():
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    cells = list(notebook.cells)
    discussion = next(i for i, c in enumerate(cells)
                      if c.cell_type == "markdown" and '<a id="discussion"></a>' in c.source)
    annual_results = next(i for i, c in enumerate(cells)
                          if c.cell_type == "code" and "paper.render_annual_expanding_results()" in c.source)
    limitations = next(i for i, c in enumerate(cells)
                       if c.cell_type == "markdown" and '<a id="limitations-and-reproducibility"></a>' in c.source)
    conclusion = next(i for i, c in enumerate(cells)
                      if c.cell_type == "markdown" and '<a id="conclusion"></a>' in c.source)
    references = next(i for i, c in enumerate(cells)
                      if c.cell_type == "markdown" and '<a id="references"></a>' in c.source)
    assert annual_results < discussion < limitations < conclusion < references
    assert not any(c.cell_type == "markdown" for c in cells[references + 1:])
    assert "not an independent evaluation" in cells[conclusion].source
    assert "active extended search remains interim" not in cells[conclusion].source


def test_all_code_cells_compile_and_are_thin_helper_calls():
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    code_cells = [cell for cell in notebook.cells if cell.cell_type == "code"]
    for index, cell in enumerate(code_cells):
        compile(cell.source, f"notebook-cell-{index}", "exec")
    assert all(len(cell.source.splitlines()) <= 3 for cell in code_cells)
    code = "\n".join(cell.source for cell in code_cells)
    assert "paper.render_annual_expanding_results()" in code
    assert "paper.render_held_out_results()" not in code
    assert "run_full_experiment" not in code


def test_abstract_and_methods_describe_retrospective_annual_feature_aggregation():
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    abstract = next(c.source for c in notebook.cells if c.cell_type == "markdown"
                    and "## Abstract" in c.source)
    methods = next(c.source for c in notebook.cells if c.cell_type == "markdown"
                   and "## 3.2 Feature Selection and Model Training" in c.source)
    assert "Five annual SFFS refits" in abstract
    assert "(currently SPY)" not in abstract
    assert "two best annual blocks by OOS MSE" in methods
    assert "do not independently validate" in methods


def test_key_equations_are_standalone_display_blocks_and_saved_adf_output_is_clean():
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    sources = "\n".join(cell.source for cell in notebook.cells if cell.cell_type == "markdown")
    for token in (r"r_t = \ln", r"R_t = 100", r"y_t = \prod", r"x_t^{(n)} = \prod",
                  r"\hat{\sigma}_{t,25}=\sqrt{252}"):
        assert token in sources
    assert "\x0c" not in sources and "\r" not in sources
    for block in re.findall(r"\$\$(.*?)\$\$", sources, flags=re.DOTALL):
        assert block.strip()
    adf = notebook.cells[10]
    rendered = "\n".join("".join(out.get("text", [])) for out in adf.outputs)
    assert "FutureWarning" not in rendered
    assert any("observation_count" in out.get("data", {}).get("text/plain", "")
               for out in adf.outputs)
    adf_insight = ["".join(out.get("data", {}).get("text/markdown", [])) for out in adf.outputs
                   if out.get("data", {}).get("text/markdown")]
    assert adf_insight and "unit-root null is rejected for SPY, TLT, SHY, GLD, DBO" in adf_insight[-1]
    assert "In this sample, all five ADF p-values" not in notebook.cells[11].source
