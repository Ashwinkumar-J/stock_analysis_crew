"""Market data from Yahoo Finance (unofficial, may be delayed or incomplete)."""
import pandas as pd
import yfinance as yf

FIELDS = ["longName", "sector", "industry", "currency", "marketCap", "trailingPE", "forwardPE",
          "priceToBook", "returnOnEquity", "debtToEquity", "dividendYield", "profitMargins",
          "revenueGrowth", "targetMeanPrice"]

def search(query):
    """Match a company name, ISIN or symbol to listed shares."""
    query = query.strip()
    if not query:
        return []
    quotes = yf.Search(query, max_results=10).quotes
    return [{"symbol": q["symbol"], "name": q.get("longname") or q.get("shortname") or q["symbol"],
             "exchange": q.get("exchange", "")}
            for q in quotes if q.get("quoteType") in ("EQUITY", "ETF")]

def parse_news(items):
    news = []
    for item in items or []:
        content = item.get("content") or item
        url = (content.get("canonicalUrl") or {}).get("url") or content.get("link", "")
        if content.get("title"):
            news.append({"title": content["title"], "date": str(content.get("pubDate", ""))[:10],
                         "url": url if url.startswith("https://") else ""})
    return news[:10]

def _safe(getter, default):
    """Optional data must not stop the analysis."""
    try:
        return getter()
    except Exception:  # yfinance raises many unrelated types
        return default

def financials(statement):
    rows = [r for r in ("Total Revenue", "Net Income") if r in statement.index]
    if not rows:
        return pd.DataFrame()
    return statement.loc[rows].T.sort_index().dropna()

def load(symbol):
    ticker = yf.Ticker(symbol)
    history = ticker.history(period="max", auto_adjust=True)
    if len(history) < 200:
        raise ValueError("Need at least 200 trading days of price history.")
    info = _safe(lambda: ticker.info, {})
    return {"symbol": symbol, "history": history,
            "profile": {k: info[k] for k in FIELDS if info.get(k) is not None},
            "news": _safe(lambda: parse_news(ticker.news), []),
            "financials": _safe(lambda: financials(ticker.income_stmt), pd.DataFrame())}
