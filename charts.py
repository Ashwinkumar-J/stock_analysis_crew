import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

TEMPLATE, ACCENT = "plotly_dark", "#00c2a8"

def _style(fig, title, height=420):
    fig.update_layout(template=TEMPLATE, title=title, height=height)
    return fig

def price(df):
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.75, 0.25])
    fig.add_trace(go.Candlestick(x=df.index, open=df["Open"], high=df["High"], low=df["Low"],
                                 close=df["Close"], name="Price"), 1, 1)
    for col in ("SMA50", "SMA200"):
        fig.add_trace(go.Scatter(x=df.index, y=df[col], name=col), 1, 1)
    fig.add_trace(go.Bar(x=df.index, y=df["Volume"], name="Volume", marker_color=ACCENT), 2, 1)
    fig.update_layout(xaxis_rangeslider_visible=False)
    return _style(fig, "Price, averages and volume", 560)

def line(df, columns, title):
    return _style(px.line(df, y=columns), title, 320)

def score_gauge(score):
    fig = go.Figure(go.Indicator(mode="gauge+number", value=score,
                                 gauge={"axis": {"range": [0, 5]}, "bar": {"color": ACCENT}}))
    return _style(fig, "Trend checks passed (of 5)", 280)

def range_cone(cone):
    return _style(px.line(cone, x="day", y=["low", "high"]), "80% price range from past volatility (not a forecast)")

def financial_bars(table):
    return _style(px.bar(table, barmode="group"), "Revenue and net income")

def flowchart(checks):
    """Graphviz source showing how the checks lead to the result."""
    lines = ["digraph {", "rankdir=LR; node [shape=box, style=filled, fontcolor=white];"]
    for i, (name, passed) in enumerate(checks.items()):
        colour = "#0f7b6c" if passed else "#a33a3a"
        lines.append(f'c{i} [label="{name}: {"yes" if passed else "no"}", fillcolor="{colour}"]; c{i} -> score;')
    lines.append(f'score [label="{sum(checks.values())} of {len(checks)} passed", fillcolor="#24435c"]; }}')
    return "\n".join(lines)
