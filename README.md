# Stock Analysis Crew

Built by **Ashwinkumar Jagan**. Five CrewAI agents turn market data into a stock report with charts and PDF export.
Educational use only, not investment advice.

```mermaid
flowchart LR
  I[Name / ISIN / symbol] --> D[Yahoo data] --> C[Python metrics]
  C --> R[Research] --> N[News] --> L[Collator] --> A[Analyst] --> P[Writer] --> U[Page + PDF]
```

## Run (Python 3.12 recommended)
```
pip install -r requirements.txt
python -m pytest --cov --cov-report=term-missing --cov-report=xml
streamlit run app.py
```

## Limits
- Yahoo Finance data is unofficial. Some ISINs do not resolve; use the symbol.
- News analysis uses headlines only. Price ranges are based on past volatility and are not forecasts.
- The PDF uses a basic font, so non-Latin characters may not display.

See [GUIDE.md](GUIDE.md) for how the code and models work.
