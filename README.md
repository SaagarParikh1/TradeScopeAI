# TradeScope AI: Stock & Options Intelligence Dashboard

TradeScope AI is a production-style Streamlit analytics platform for stock and options research. It is built as a decision-support dashboard, not a trading bot. It never places trades automatically and never claims guaranteed profits.

## Features

- Search US stock tickers such as `AAPL`, `NVDA`, `TSLA`, `SOFI`, `HOOD`, `AMD`, `META`, `PLTR`, and `AMZN`
- Fast scan mode for quicker ticker changes using price and technical data before slower deep intelligence calls
- Composite `Strong Buy`, `Buy`, `Hold`, `Sell`, or `Avoid` rating with 0-100 confidence
- Interactive Plotly candlestick or line chart with clean and full-detail chart modes
- Share P/L forecaster for entry price, share count, estimated cost, live P/L, stop risk, target reward, reward/risk, and scenario outcomes
- Technical analysis engine with RSI, MACD, ATR, ADX, OBV, relative volume, volatility, moving average distance, and trend classification
- Support/resistance engine using rolling swing highs/lows, local pivots, price clustering, multi-touch strength scoring, breakout zones, and breakdown zones
- Fundamental scoring for growth, margins, valuation, debt, ROE, free cash flow, institutional ownership, and dividends
- News and sentiment analysis using public Yahoo Finance data and RSS fallback
- Live options-chain analytics from `yfinance`
- Call, put, bull call spread, and bear put spread idea generation
- Cash-secured put screening with premium, annualized return, downside buffer, assignment price, support comparison, and safety rating
- Covered-call screening with OTM strikes, premium, effective exit price, yield, capped upside, resistance comparison, and liquidity scoring
- Risk report with warnings for overbought RSI, weak volume, high IV, meme volatility, wide spreads, breakdown risk, high debt, negative free cash flow, assignment risk, and options expiration risk
- AI-style reasoning reports generated from the scoring engines and detected market structure

## Tech Stack

- Python
- Streamlit
- pandas
- numpy
- Plotly
- yfinance
- scipy
- scikit-learn
- requests
- BeautifulSoup
- ta

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
streamlit run app.py
```

Open the local URL Streamlit prints in the terminal, usually `http://localhost:8501`.

## Project Architecture

```text
app.py
requirements.txt
README.md
.streamlit/
  config.toml
assets/
  tradescope.css
data/
  .gitkeep
src/
  market_data.py
  technicals.py
  fundamentals.py
  options_analysis.py
  news_sentiment.py
  scoring_model.py
  risk_engine.py
  support_resistance.py
  strategy_engine.py
  visualizations.py
  ai_reasoning.py
  utils.py
```

## Engine Overview

- `market_data.py` fetches price history, company metadata, option expirations, and option chains from public Yahoo Finance endpoints through `yfinance`.
- `technicals.py` calculates indicators and creates a technical score from trend, momentum, volume, and overextension conditions.
- `support_resistance.py` detects swing highs/lows, clusters nearby price levels with scipy, ranks multi-touch zones, and creates entry/stop/target levels.
- `fundamentals.py` scores quality and valuation using available Yahoo Finance fundamentals.
- `news_sentiment.py` pulls public headlines and applies a lexicon-based sentiment and catalyst/risk classifier.
- `options_analysis.py` annotates option chains, estimates Greeks with Black-Scholes, scores liquidity with normalized volume/open-interest/spread features, and generates stock-option strategy candidates.
- `risk_engine.py` converts technical, fundamental, sentiment, option, and position-size risk into warnings and a risk quality score.
- `scoring_model.py` combines component scores using the requested weights: technicals 35%, fundamentals 30%, options 20%, sentiment 10%, and risk adjustment 5%.
- `strategy_engine.py` translates the final rating, risk tolerance, trading style, and preferred strategy into actionable decision-support scenarios.
- `ai_reasoning.py` generates the final narrative reasoning summaries.

## Limitations

- Public market data can be delayed, incomplete, rate-limited, or unavailable.
- `yfinance` is useful for portfolio projects, but it is not a guaranteed institutional data feed.
- Options Greeks are estimated with Black-Scholes using available implied volatility. Real broker platforms may calculate Greeks differently.
- The app does not know your full portfolio, tax situation, margin rules, broker fees, or investment objectives.
- News sentiment is heuristic and should be treated as a screening layer, not ground truth.
- Earnings dates and fundamentals can be missing or stale depending on the ticker.

## Safety

This project is for education, research, and portfolio demonstration only. It is not financial advice. It does not place trades. It does not automate trading. It does not guarantee profits. Options are risky, can expire worthless, and short options can create assignment risk. Always verify pricing, liquidity, and risk with your broker before making any trading decision.

## Future Improvements

- Add authenticated premium market-data provider support
- Add earnings calendar and implied-move analysis
- Add volatility rank and IV percentile
- Add unusual options activity using a dedicated flow API
- Add portfolio import and exposure aggregation
- Add saved watchlists and ticker comparison
- Add backtesting for technical setups
- Add PDF export for the AI intelligence report
- Add broker-agnostic paper trade journaling without order execution
