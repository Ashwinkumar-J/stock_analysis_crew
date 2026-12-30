# Code Guide: Stock Analysis Crew

## Flow
```mermaid
flowchart TD
  U[Name / ISIN / symbol] --> S[market.search] --> L[market.load]
  L --> A[analysis: indicators and rules]
  L --> M[ml.forecast]
  A --> C[crew: 5 agents]
  M --> C
  C --> P[app: tabs and charts]
  C --> R[report: PDF]
```

## Files
| File | What it does |
|---|---|
| `app.py` | Streamlit page. `analyse` runs the pipeline, `show` draws the tabs, `show_forecast` draws the ML results. |
| `market.py` | `search` finds listings. `load` gets all available daily history, company fields, news and income statement. Optional data may fail without stopping the run. |
| `analysis.py` | Indicators, five trend checks, verdict, buy levels and a volatility range. |
| `ml.py` | Features, models, testing and forecast. |
| `charts.py` | Plotly figures and the Graphviz decision flowchart. |
| `crew.py` | Provider selection and the five sequential CrewAI agents. |
| `report.py` | PDF built with ReportLab and matplotlib. |

## Indicators and rules
- **SMA50 / SMA200:** average close over 50 or 200 days; shows trend direction.
- **RSI (14):** strength of recent gains against losses, 0 to 100. Above 70 is often called overbought.
- **MACD:** 12-day minus 26-day exponential average; its 9-day average is the signal line.
- **Drawdown:** fall from the highest earlier close.
- **Verdict:** 4-5 checks passed is favourable, 2-3 mixed, 0-1 weak. These are fixed rules, not learned.
- **Range:** `price × exp(±1.2816 × volatility × √time)`, an approximate 80% band that assumes no drift.

## Agents
Research Analyst → News Analyst → Data Collator → Investment Analyst → Presentation Writer. Each receives the earlier outputs. They interpret numbers that Python calculated. News analysis uses headlines only. Agent wording can differ between runs.

## Machine learning
### Target
The log return over the next 5, 21 or 63 trading days. Returns are used because tree models cannot predict prices beyond the range they trained on.

### Features
Returns over 1, 5, 21, 63 and 252 days; volatility over 21 and 63 days; distance from both averages; RSI; MACD minus signal relative to price; volume against its 63-day average. Each uses only past and same-day data.

### Models
- **Baseline:** always predicts the average training return. A useful model must beat it.
- **Ridge regression:** a linear model on scaled features. A penalty keeps weights small, which limits overfitting.
- **Random forest:** averages 100 decision trees, each built on a random sample with random feature choices. Captures non-linear patterns; large leaves reduce noise fitting.
- **Gradient boosting:** adds shallow trees one at a time, each correcting earlier errors. A low learning rate and penalty slow overfitting.

Settings are fixed, not tuned. Neural networks such as LSTMs are left out: one stock gives a few thousand overlapping rows, which is little data for them.

### Testing
1. The first 80% of rows chooses the model using five walk-forward folds: train on the past, test on the next block.
2. A gap of one horizon stops training targets overlapping test periods.
3. The chosen model is judged on the last 20%, which played no part in choosing it.
4. It is then refitted on all labelled rows to forecast from the latest day.

### Reading the results
- **Error:** mean absolute error of the log return. Lower is better.
- **Direction hit %:** how often up or down was right. Compare with how often the share rose.
- **Edge:** shown only if holdout error is at least 2% below the baseline. This is a chosen threshold, not a statistical proof.
- **Range:** forecast plus the 10th to 90th percentile of holdout errors. Future coverage may differ.

### Limits
Stock returns are mostly noise, so often no model has an edge. Overlapping targets mean there is less independent evidence than the row count suggests. Trying horizons until one looks good is itself overfitting. News, earnings and macro data are not model inputs. Shares with under 750 days get no forecast.

## Tests
`tests/test_all.py` covers data, rules, charts, agents, PDF and page flows with fakes. `tests/test_ml.py` checks for look-ahead, target alignment, fold order, repeatability, short history, the edge rule and the page display. No test proves that forecasts will be accurate.

```
pip install -r requirements.txt
python -m pytest --cov --cov-report=term-missing --cov-report=xml
streamlit run app.py
```
