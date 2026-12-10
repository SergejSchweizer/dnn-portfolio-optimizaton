from datetime import date

import pandas as pd

from etf_prices.download import download_prices


def test_download_requests_adjusted_closes_with_exclusive_end(monkeypatch):
    seen = []

    def fake_download(symbol, **kwargs):
        seen.append((symbol, kwargs))
        return pd.DataFrame({"Close": [12.5]}, index=pd.to_datetime(["2022-12-30"]))

    monkeypatch.setattr("etf_prices.download.yf.download", fake_download)
    results, issues = download_prices(["SPY", "TLT"])
    assert list(results) == ["SPY", "TLT"]
    assert results["SPY"][0]["adjusted_close"] == 12.5
    assert issues == []
    assert seen[0][0] == "SPY"
    assert seen[0][1]["start"] == "2018-01-01"
    assert seen[0][1]["end"] == "2022-12-31"
    assert seen[0][1]["auto_adjust"] is True
    assert seen[0][1]["keepna"] is True
    assert seen[0][1]["multi_level_index"] is False


def test_download_supports_multiindex_columns(monkeypatch):
    columns = pd.MultiIndex.from_product([["Close", "Volume"], ["SPY"]])
    frame = pd.DataFrame([[8.0, 100]], columns=columns, index=pd.to_datetime(["2018-01-02"]))
    monkeypatch.setattr("etf_prices.download.yf.download", lambda *a, **k: frame)
    data, issues = download_prices(["SPY"])
    assert data["SPY"][0]["date"] == date(2018, 1, 2)
    assert data["SPY"][0]["adjusted_close"] == 8.0
    assert not issues
