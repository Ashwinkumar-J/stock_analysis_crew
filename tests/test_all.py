from pathlib import Path
from types import SimpleNamespace as NS

import anthropic
import numpy as np
import openai
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import analysis
import charts
import crew
import market
import report

APP = str(Path(__file__).parents[1] / "app.py")
MATCH = {"symbol": "ABC.NS", "name": "ABC", "exchange": "NSI"}


def history(n=800):
    close = 100 + np.arange(n) * 0.1 + np.sin(np.arange(n))
    return pd.DataFrame({"Open": close, "High": close + 1, "Low": close - 1, "Close": close, "Volume": 1000},
                        index=pd.bdate_range("2022-01-03", periods=n))


def data():
    return {"symbol": "ABC.NS", "history": history(), "profile": {"longName": "ABC Ltd"},
            "news": [{"title": "T", "date": "2026-01-01", "url": "https://x.test"}],
            "financials": pd.DataFrame({"Total Revenue": [1.0], "Net Income": [0.5]}, index=["2025"])}


class Ticker:
    rows = 300
    info = {"longName": "ABC", "junk": 1}
    news = [{"content": {"title": "N", "canonicalUrl": {"url": "javascript:x"}}}, {"content": {}}]
    income_stmt = pd.DataFrame({"2025": [2.0]}, index=["Total Revenue"])

    def __init__(self, symbol):
        self.symbol = symbol

    def history(self, **_):
        return history(self.rows)


def test_search(monkeypatch):
    quotes = [{"symbol": "A", "quoteType": "EQUITY", "shortname": "Acme"}, {"symbol": "B", "quoteType": "INDEX"}]
    monkeypatch.setattr(market.yf, "Search", lambda *a, **k: NS(quotes=quotes))
    assert market.search(" acme ") == [{"symbol": "A", "name": "Acme", "exchange": ""}]
    assert market.search("  ") == []


def test_load(monkeypatch):
    monkeypatch.setattr(market.yf, "Ticker", Ticker)
    out = market.load("A")
    assert out["profile"] == {"longName": "ABC"}
    assert out["news"] == [{"title": "N", "date": "", "url": ""}]
    assert list(out["financials"].columns) == ["Total Revenue"]
    monkeypatch.setattr(Ticker, "rows", 50)
    with pytest.raises(ValueError):
        market.load("A")


def test_optional_data_failures():
    assert market._safe(lambda: 1 / 0, "d") == "d"
    assert market.financials(pd.DataFrame()).empty
    assert market.parse_news(None) == []


def test_analysis():
    df = analysis.indicators(history())
    m = analysis.metrics(df)
    assert 0 <= m["rsi"] <= 100 and m["max_drawdown"] <= 0 and m["return_3y"] > 0
    assert analysis.metrics(analysis.indicators(history(250)))["return_3y"] is None
    cone = analysis.price_range(m)
    assert (cone["low"] < m["price"]).all() and (cone["high"] > m["price"]).all()
    assert len(analysis.buy_plan(m)) == 4 and len(analysis.checklist(m)) == 5


def test_flat_prices_give_neutral_rsi():
    flat = history()
    flat["Close"] = 100.0
    assert analysis.indicators(flat)["RSI"].iloc[-1] == 50


@pytest.mark.parametrize("passed, label", [(5, "favourable"), (3, "Mixed"), (1, "weak")])
def test_verdict(passed, label):
    score, text = analysis.verdict({str(i): i < passed for i in range(5)})
    assert score == passed and label in text


def test_charts():
    df = analysis.indicators(history())
    assert len(charts.price(df).data) == 4
    assert charts.line(df, ["RSI"], "t").data
    assert charts.score_gauge(3).data[0].value == 3
    assert charts.range_cone(analysis.price_range(analysis.metrics(df))).data
    assert charts.financial_bars(data()["financials"]).data
    assert "1 of 2 passed" in charts.flowchart({"a": True, "b": False})


def test_crew_has_five_agents():
    built = crew.build_crew(crew.LLM(model="openai/gpt-4o-mini", api_key="fake"))
    assert len(built.agents) == 5 and len(built.tasks[-1].context) == 4


@pytest.mark.parametrize("provider", list(crew.PREFIXES))
def test_run_and_models(monkeypatch, provider):
    seen = {}
    monkeypatch.setattr(crew, "LLM", lambda **k: seen.update(k))
    monkeypatch.setattr(crew, "build_crew", lambda llm: NS(kickoff=lambda inputs: NS(raw="ok")))
    assert crew.run(provider, "k", "m", {}, []) == "ok"
    assert seen["model"].endswith("/m")
    fake = lambda **k: NS(models=NS(list=lambda: [NS(id="models/m1")]))
    monkeypatch.setattr(anthropic, "Anthropic", fake)
    monkeypatch.setattr(openai, "OpenAI", fake)
    assert crew.list_models(provider, "k") == ["m1"]


def test_pdf():
    df = analysis.indicators(history())
    m = analysis.metrics(df)
    pdf = report.build_pdf("A & B", "Me", df, m, analysis.buy_plan(m), "# Head\n\n**<b>** ₹5")
    assert pdf.startswith(b"%PDF")


def boom(*_):
    raise RuntimeError("x")


def click(at, label):
    next(b for b in at.button if b.label == label).click().run(timeout=60)


def page(monkeypatch, key=True):
    monkeypatch.setattr(market, "search", lambda q: [MATCH])
    monkeypatch.setattr(market, "load", lambda s: data())
    monkeypatch.setattr(crew, "list_models", lambda p, k: ["m1"])
    monkeypatch.setattr(crew, "run", lambda *a: "## Summary ![x](http://e)")
    at = AppTest.from_file(APP).run(timeout=60)
    if key:
        at.text_input(key="key_Anthropic").input("fake").run()
        click(at, "Load models")
    click(at, "Find stock")
    return at


def test_full_page_flow(monkeypatch):
    at = page(monkeypatch)
    click(at, "Analyse")
    assert not at.exception and not at.error
    assert "ABC Ltd" in at.header[0].value
    assert at.session_state["result"]["text"] == "## Summary "


def test_page_needs_key(monkeypatch):
    at = page(monkeypatch, key=False)
    click(at, "Analyse")
    assert at.warning


@pytest.mark.parametrize("error", [ValueError("short history"), RuntimeError("x")])
def test_page_analysis_errors(monkeypatch, error):
    at = page(monkeypatch)

    def fail(_):
        raise error
    monkeypatch.setattr(market, "load", fail)
    click(at, "Analyse")
    assert at.error and not at.exception


def test_page_search_and_key_errors(monkeypatch):
    at = page(monkeypatch)
    monkeypatch.setattr(market, "search", lambda q: [])
    click(at, "Find stock")
    assert at.warning
    monkeypatch.setattr(market, "search", boom)
    monkeypatch.setattr(crew, "list_models", boom)
    click(at, "Find stock")
    assert at.error
    click(at, "Load models")
    assert at.error and not at.exception
