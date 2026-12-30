"""Forecast the log return over the next `horizon` trading days, tested on unseen data."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from analysis import indicators

HORIZONS = {"1 week": 5, "1 month": 21, "3 months": 63}
MIN_ROWS = 750
BASELINE = "Baseline (training average)"
SEED = 42

class MeanModel:
    def fit(self, _, y):
        self.mean_ = float(np.mean(y))
        return self

    def predict(self, x):
        return np.full(len(x), self.mean_)

def models():
    return {BASELINE: MeanModel(),
            "Ridge regression": make_pipeline(StandardScaler(), Ridge(alpha=10.0)),
            "Random forest": RandomForestRegressor(n_estimators=100, min_samples_leaf=20, max_features=0.5,
                                                   random_state=SEED),
            "Gradient boosting": HistGradientBoostingRegressor(max_depth=3, learning_rate=0.03, max_iter=150,
                                                               min_samples_leaf=40, l2_regularization=1.0,
                                                               early_stopping=False, random_state=SEED)}

def features(history):
    """Every value on a row uses only that day and earlier."""
    df = indicators(history)
    close = df["Close"]
    daily = np.log(close).diff()
    out = pd.DataFrame(index=df.index)
    for days in (1, 5, 21, 63, 252):
        out[f"return_{days}"] = np.log(close / close.shift(days))
    out["vol_21"] = daily.rolling(21).std()
    out["vol_63"] = daily.rolling(63).std()
    out["vs_sma50"] = close / df["SMA50"] - 1
    out["vs_sma200"] = close / df["SMA200"] - 1
    out["rsi"] = df["RSI"] / 100
    out["macd"] = (df["MACD"] - df["Signal"]) / close
    out["volume_ratio"] = df["Volume"] / df["Volume"].rolling(63).mean()
    return out.replace([np.inf, -np.inf], np.nan)

def dataset(history, horizon):
    x = features(history)
    y = np.log(history["Close"].shift(-horizon) / history["Close"])
    keep = x.notna().all(axis=1)
    return x[keep & y.notna()], y[keep & y.notna()], x[keep].tail(1)

def walk_forward(model, x, y, horizon):
    """Train on the past, predict the next block; the gap stops targets overlapping."""
    errors = []
    for train, test in TimeSeriesSplit(n_splits=5, gap=horizon).split(x):
        model.fit(x.iloc[train], y.iloc[train])
        errors.extend(np.abs(y.iloc[test] - model.predict(x.iloc[test])))
    return float(np.mean(errors))

def forecast(history, horizon=21):
    """Pick a model on the first 80%, then judge it once on the last 20%."""
    if len(history) < MIN_ROWS:
        return None
    x, y, latest = dataset(history, horizon)
    cut = int(len(x) * 0.8)
    train_end = cut - horizon
    candidates = models()
    cv = {n: walk_forward(m, x.iloc[:train_end], y.iloc[:train_end], horizon) for n, m in candidates.items()}
    best = min(cv, key=cv.get)
    table, predictions = [], {}
    for name, model in models().items():
        model.fit(x.iloc[:train_end], y.iloc[:train_end])
        predicted = model.predict(x.iloc[cut:])
        predictions[name] = predicted
        table.append({"Model": name, "Selection error": round(cv[name], 4),
                      "Holdout error": round(float(np.mean(np.abs(y.iloc[cut:] - predicted))), 4),
                      "Direction hit %": round(float(np.mean((predicted > 0) == (y.iloc[cut:] > 0)) * 100), 1)})
    errors = {row["Model"]: row["Holdout error"] for row in table}
    residuals = y.iloc[cut:] - predictions[best]
    point = float(models()[best].fit(x, y).predict(latest)[0])
    price = float(history["Close"].iloc[-1])
    low, high = (price * np.exp(point + np.quantile(residuals, q)) for q in (0.1, 0.9))
    test = pd.DataFrame({"actual %": np.expm1(y.iloc[cut:]) * 100,
                         "predicted %": np.expm1(predictions[best]) * 100}, index=x.index[cut:])
    return {"model": best, "horizon": horizon, "expected_return_pct": round(float(np.expm1(point)) * 100, 1),
            "price": round(price * float(np.exp(point)), 2), "low": round(float(low), 2),
            "high": round(float(high), 2), "has_edge": has_edge(best, errors),
            "up_rate_pct": round(float((y.iloc[cut:] > 0).mean() * 100), 1), "table": table, "test": test,
            "rows": len(x)}

def has_edge(best, errors):
    """Require at least 2% lower holdout error than the baseline."""
    return best != BASELINE and errors[best] < errors[BASELINE] * 0.98

def summary(result):
    if result is None:
        return f"ML forecast unavailable: fewer than {MIN_ROWS} trading days of history."
    edge = ("It beat the baseline on unseen data." if result["has_edge"]
            else "No reliable edge over the baseline, so do not rely on this forecast.")
    return (f"ML forecast ({result['model']}, {result['horizon']} trading days): {result['expected_return_pct']}% "
            f"to {result['price']}, likely range {result['low']} to {result['high']}. {edge}")
