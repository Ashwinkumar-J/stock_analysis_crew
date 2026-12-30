import numpy as np
import pandas as pd
import pytest

import ml
from test_all import click, history, page


def noisy(n=900, seed=1):
    rng = np.random.default_rng(seed)
    frame = history(n)
    frame["Close"] = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    frame["Volume"] = rng.integers(1000, 2000, n)
    return frame


def test_no_lookahead():
    frame = noisy()
    changed = frame.copy()
    changed.iloc[600:, changed.columns.get_loc("Close")] *= 5
    pd.testing.assert_frame_equal(ml.features(frame).iloc[:600], ml.features(changed).iloc[:600])


def test_target_is_future_return():
    frame = noisy()
    x, y, latest = ml.dataset(frame, 5)
    position = frame.index.get_loc(x.index[0])
    expected = np.log(frame["Close"].iloc[position + 5] / frame["Close"].iloc[position])
    assert y.iloc[0] == pytest.approx(expected)
    assert latest.index[0] == frame.index[-1] and len(x) == len(y)


def test_walk_forward_trains_only_on_the_past():
    seen = []

    class Spy(ml.MeanModel):
        def fit(self, x, y):
            seen.append(x.index.max())
            return super().fit(x, y)

        def predict(self, x):
            assert x.index.min() > seen[-1] + pd.offsets.BDay(5)
            return super().predict(x)

    x, y, _ = ml.dataset(noisy(), 5)
    assert ml.walk_forward(Spy(), x, y, 5) > 0 and len(seen) == 5


@pytest.mark.parametrize("horizon", ml.HORIZONS.values())
def test_forecast_output(horizon):
    out = ml.forecast(noisy(), horizon)
    assert out["model"] in ml.models() and out["horizon"] == horizon
    assert out["low"] < out["high"] and len(out["table"]) == 4
    assert all(0 <= row["Direction hit %"] <= 100 for row in out["table"])


def test_forecast_is_repeatable():
    assert ml.forecast(noisy())["price"] == ml.forecast(noisy())["price"]


def test_short_history():
    assert ml.forecast(noisy(300)) is None
    assert "unavailable" in ml.summary(None)


@pytest.mark.parametrize("best, error, edge", [("Ridge regression", 0.5, True), ("Ridge regression", 0.99, False),
                                               (ml.BASELINE, 1.0, False)])
def test_edge_rule(best, error, edge):
    assert ml.has_edge(best, {ml.BASELINE: 1.0, best: error}) is edge


@pytest.mark.parametrize("edge, words", [(True, "beat the baseline"), (False, "No reliable edge")])
def test_summary(edge, words):
    result = dict(model="m", horizon=5, expected_return_pct=1, price=2, low=1, high=3, has_edge=edge)
    assert words in ml.summary(result)


@pytest.mark.parametrize("rows, edge", [(300, False), (900, True), (900, False)])
def test_page_shows_forecast(monkeypatch, rows, edge):
    result = ml.forecast(noisy(rows))
    if result:
        result["has_edge"] = edge
    monkeypatch.setattr(ml, "forecast", lambda *a: result)
    at = page(monkeypatch)
    click(at, "Analyse")
    assert not at.exception
    assert at.info if edge else at.warning
