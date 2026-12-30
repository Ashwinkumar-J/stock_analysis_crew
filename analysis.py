"""All arithmetic lives here, so the AI never calculates."""
import numpy as np
import pandas as pd

TRADING_DAYS = 252
DISCLAIMER = ("Educational analysis, not investment advice. Data may be delayed or wrong. "
              "Consult a SEBI-registered or other licensed adviser before investing.")

def indicators(history):
    df = history.copy()
    close = df["Close"]
    df["SMA50"] = close.rolling(50).mean()
    df["SMA200"] = close.rolling(200).mean()
    change = close.diff()
    gain = change.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-change.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    df["RSI"] = (100 * gain / (gain + loss)).fillna(50)
    df["MACD"] = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
    df["Signal"] = df["MACD"].ewm(span=9, adjust=False).mean()
    df["Drawdown"] = (close / close.cummax() - 1) * 100
    return df

def _return(close, days):
    return round(float(close.iloc[-1] / close.iloc[-days - 1] - 1) * 100, 1) if len(close) > days else None

def metrics(df):
    close, last = df["Close"], df.iloc[-1]
    year = close.tail(TRADING_DAYS)
    return {"price": round(float(last["Close"]), 2),
            "return_1m": _return(close, 21), "return_1y": _return(close, TRADING_DAYS),
            "return_3y": _return(close, 3 * TRADING_DAYS),
            "volatility": round(float(close.pct_change().tail(TRADING_DAYS).std() * np.sqrt(TRADING_DAYS) * 100), 1),
            "max_drawdown": round(float(df["Drawdown"].min()), 1),
            "high_52w": round(float(year.max()), 2), "low_52w": round(float(year.min()), 2),
            "sma50": round(float(last["SMA50"]), 2), "sma200": round(float(last["SMA200"]), 2),
            "rsi": round(float(last["RSI"]), 1),
            "macd_above_signal": bool(last["MACD"] > last["Signal"])}

def checklist(m):
    return {"Price above 200-day average": m["price"] > m["sma200"],
            "50-day average above 200-day": m["sma50"] > m["sma200"],
            "RSI below 70 (not overbought)": m["rsi"] < 70,
            "MACD above signal line": m["macd_above_signal"],
            "Positive 1-year return": (m["return_1y"] or 0) > 0}

def verdict(checks):
    score = sum(checks.values())
    if score >= 4:
        return score, "Trend conditions favourable"
    if score >= 2:
        return score, "Mixed: wait for confirmation"
    return score, "Trend conditions weak"

def buy_plan(m):
    """Price levels to watch, from fixed technical rules."""
    return [("Pullback to 50-day average", m["sma50"], "Watch whether the price holds and turns up"),
            ("Long-term support (200-day)", m["sma200"], "A clear close below weakens the trend"),
            ("Breakout above 52-week high", m["high_52w"], "Look for higher than usual volume"),
            ("52-week low", m["low_52w"], "A break below suggests waiting")]

def price_range(m, days=TRADING_DAYS):
    """Rough 80% range from past volatility with no assumed direction. Not a forecast."""
    steps = np.arange(1, days + 1)
    width = 1.2816 * m["volatility"] / 100 * np.sqrt(steps / TRADING_DAYS)
    return pd.DataFrame({"day": steps, "low": m["price"] * np.exp(-width), "high": m["price"] * np.exp(width)})
