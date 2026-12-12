import matplotlib.pyplot as plt
import pandas as pd
import pytest

from etf_prices import study
from etf_prices.study import SYMBOLS, plot_data_availability


def test_availability_uses_xnys_sessions_and_distinguishes_pre_first_from_gaps():
    snapshot = pd.DataFrame([
        {"date": "2020-01-02", "symbol": "SPY", "adjusted_close": 100.0},
        {"date": "2020-01-06", "symbol": "SPY", "adjusted_close": 101.0},
        {"date": "2020-01-03", "symbol": "TLT", "adjusted_close": 50.0},
        {"date": "2020-01-06", "symbol": "SHY", "adjusted_close": float("nan")},
    ])
    report = {"start_date": "2020-01-01", "end_date": "2020-01-07"}
    summary, figure = plot_data_availability(snapshot, report)
    try:
        assert list(summary.index) == list(SYMBOLS)
        # New Year's Day and the weekend are not expected trading sessions.
        assert summary.loc["SPY", "Expected XNYS sessions"] == 4
        assert summary.loc["SPY", "Valid close records"] == 2
        assert summary.loc["SPY", "Missing expected sessions"] == 2
        assert summary.loc["SPY", "Sessions before first observation"] == 0
        assert summary.loc["TLT", "Sessions before first observation"] == 1
        assert summary.loc["TLT", "Missing expected sessions"] == 2
        assert summary.loc["SHY", "Availability"] == "no valid observations"
        assert summary.loc["GLD", "Valid close records"] == 0
        assert len(figure.axes) == 1
        assert figure.axes[0].get_xlabel().startswith("Calendar date")
        assert figure.legends and figure.legends[0]._loc == 6  # outside, center left
        legend = figure.legends[0]
        labels = [text.get_text() for text in legend.get_texts()]
        assert labels[:len(SYMBOLS)] == list(SYMBOLS)
        assert "Expected XNYS session with no valid close" in labels
        for handle, symbol in zip(legend.get_lines(), SYMBOLS):
            assert handle.get_color() == study.etf_color(symbol)
    finally:
        plt.close(figure)


def test_availability_rejects_duplicate_instrument_date_records():
    snapshot = pd.DataFrame([
        {"date": "2020-01-02", "symbol": "SPY", "adjusted_close": 100.0},
        {"date": "2020-01-02", "symbol": "SPY", "adjusted_close": 101.0},
    ])
    with pytest.raises(ValueError, match="duplicate"):
        plot_data_availability(snapshot, {"start_date": "2020-01-01", "end_date": "2020-01-03"})


def test_notebook_section_renders_plot_and_summary(monkeypatch, tmp_path):
    from etf_prices.notebook_sections import NotebookStudy

    rendered = []
    monkeypatch.setattr("etf_prices.notebook_sections.display", rendered.append)
    inputs = {
        "root": tmp_path, "mlp_data_dir": tmp_path,
        "prices": pd.DataFrame({"SPY": [1.0]}),
        "returns": pd.DataFrame({"SPY": [0.0]}),
        "mlp_snapshot": pd.DataFrame([
            {"date": "2020-01-02", "symbol": "SPY", "adjusted_close": 1.0},
        ]),
        "mlp_snapshot_report": {"start_date": "2020-01-01", "end_date": "2020-01-03"},
    }
    paper = NotebookStudy(inputs)
    monkeypatch.setattr(paper, "_show_figures", lambda figs, _captions: rendered.extend(figs))
    paper.render_data_availability()
    assert len(rendered) == 2
    assert isinstance(rendered[0], pd.DataFrame)
    assert rendered[1]._suptitle.get_text() == "ETF Data Coverage"
    plt.close(rendered[1])


def test_notebook_omits_availability_plot():
    import json
    from pathlib import Path

    path = Path(__file__).parents[1] / "notebooks" / "etf_study.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8"))
    code = ["".join(cell.get("source", [])) for cell in notebook["cells"]
            if cell.get("cell_type") == "code"]
    assert "paper.render_data_availability()" not in code
