import re

import streamlit as st

import analysis
import charts
import crew
import market
import ml
import report

AUTHOR = "Ashwinkumar Jagan"

st.set_page_config(page_title=f"Stock Analysis Crew by {AUTHOR}", page_icon="📈", layout="wide")
st.title("📈 Stock Analysis Crew")
st.markdown(f"**Built by {AUTHOR}** · [GitHub](https://github.com/Ashwinkumar-J)")
st.caption(analysis.DISCLAIMER)

with st.sidebar:
    provider = st.selectbox("AI provider", list(crew.PREFIXES))
    key = st.text_input("API key", type="password", key=f"key_{provider}")
    if st.button("Load models") and key:
        try:
            st.session_state[f"models_{provider}"] = crew.list_models(provider, key)
        except Exception:
            st.error("Could not load models. Check your key.")
    model = st.selectbox("Model", st.session_state.get(f"models_{provider}", []))
    horizon = st.selectbox("Forecast horizon", list(ml.HORIZONS), index=1)
    query = st.text_input("Company name, ISIN or symbol (e.g. RELIANCE.NS)")
    if st.button("Find stock"):
        try:
            st.session_state.matches = market.search(query)
            if not st.session_state.matches:
                st.warning("No match. Try the exchange symbol.")
        except Exception:
            st.error("Search failed. Try again shortly.")
    matches = st.session_state.get("matches", [])
    choice = st.selectbox("Listing", matches, format_func=lambda m: f"{m['symbol']} · {m['name']} ({m['exchange']})")
    go_clicked = st.button("Analyse", type="primary", disabled=not choice)

def analyse(symbol):
    data = market.load(symbol)
    df = analysis.indicators(data["history"]).tail(5 * analysis.TRADING_DAYS)
    predicted = ml.forecast(data["history"], ml.HORIZONS[horizon])
    m = analysis.metrics(df)
    checks = analysis.checklist(m)
    plan = analysis.buy_plan(m)
    facts = {"symbol": symbol, "profile": data["profile"], "metrics": m, "checks": checks,
             "buy_levels": plan, "ml_forecast": ml.summary(predicted), "financials": data["financials"].to_dict("index")}
    text = crew.run(provider, key, model, facts, data["news"])
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", text)  # no remote images from model output
    pdf = report.build_pdf(f"{symbol} analysis", AUTHOR, df, m, plan, f"{text}\n\n## Model forecast\n{ml.summary(predicted)}")
    return {**data, "df": df, "metrics": m, "checks": checks, "plan": plan, "text": text, "pdf": pdf, "forecast": predicted}

if go_clicked:
    if not (key and model):
        st.warning("Add your API key, load models and pick one.")
    else:
        st.session_state.pop("result", None)
        try:
            with st.spinner("Five agents are working. This can take a few minutes."):
                st.session_state.result = analyse(choice["symbol"])
        except ValueError as error:
            st.error(str(error))
        except Exception as error:
            st.error(f"Analysis failed ({type(error).__name__}). Check your key, model and connection.")

def show(r):
    m = r["metrics"]
    score, label = analysis.verdict(r["checks"])
    st.header(f"{r['profile'].get('longName', r['symbol'])}: {label}")
    for column, (name, value) in zip(st.columns(4), [("Price", m["price"]), ("1-year %", m["return_1y"]),
                                                     ("Volatility %", m["volatility"]), ("RSI", m["rsi"])]):
        column.metric(name, "n/a" if value is None else value)
    st.download_button("Download PDF", r["pdf"], f"{r['symbol']}_analysis.pdf", "application/pdf")
    tabs = st.tabs(["AI report", "Charts", "When to buy", "Future range", "Company", "News", "ML forecast"])
    with tabs[0]:
        st.markdown(r["text"])
    with tabs[1]:
        st.plotly_chart(charts.price(r["df"]))
        st.plotly_chart(charts.line(r["df"], ["RSI"], "RSI"))
        st.plotly_chart(charts.line(r["df"], ["MACD", "Signal"], "MACD"))
        st.plotly_chart(charts.line(r["df"], ["Drawdown"], "Drawdown %"))
    with tabs[2]:
        st.plotly_chart(charts.score_gauge(score))
        st.graphviz_chart(charts.flowchart(r["checks"]))
        st.table([{"Trigger": a, "Level": b, "What to check": c} for a, b, c in r["plan"]])
    with tabs[3]:
        st.plotly_chart(charts.range_cone(analysis.price_range(m)))
    with tabs[4]:
        st.json(r["profile"])
        if not r["financials"].empty:
            st.plotly_chart(charts.financial_bars(r["financials"]))
    with tabs[6]:
        show_forecast(r["forecast"])
    with tabs[5]:
        for item in r["news"]:
            st.write(f"{item['date']} · {item['title']}")
            if item["url"]:
                st.link_button("Read", item["url"])

def show_forecast(result):
    if result is None or not result["has_edge"]:
        st.warning(ml.summary(result))
    else:
        st.info(ml.summary(result))
    if result is None:
        return
    st.table(result["table"])
    st.caption(f"Shares rose in {result['up_rate_pct']}% of test periods. Compare direction hit rates with that.")
    st.plotly_chart(charts.line(result["test"], ["actual %", "predicted %"], "Unseen data: actual vs predicted"))

if "result" in st.session_state:
    show(st.session_state.result)
