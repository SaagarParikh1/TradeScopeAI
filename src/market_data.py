from __future__ import annotations

import math
from datetime import datetime
from typing import Any

import pandas as pd
import yfinance as yf

from .utils import first_valid, safe_float, safe_int


def get_ticker(ticker: str) -> yf.Ticker:
    return yf.Ticker(ticker)


def resolve_ticker_query(query: str) -> dict[str, Any]:
    cleaned = " ".join(str(query or "").replace("$", "").split())
    fallback = cleaned.upper()
    if not cleaned:
        return {"symbol": "", "name": "", "query": cleaned, "resolved": False, "quote": {}}

    try:
        search = yf.Search(cleaned, max_results=8)
        quotes = getattr(search, "quotes", []) or []
    except Exception:
        quotes = []

    allowed_types = {"EQUITY", "ETF"}
    preferred_exchanges = {"NMS", "NYQ", "NCM", "NGM", "ASE", "PCX", "ARCX", "BTS", "BATS"}
    candidates = [quote for quote in quotes if quote.get("symbol") and quote.get("quoteType") in allowed_types]
    if not candidates:
        return {"symbol": fallback, "name": fallback, "query": cleaned, "resolved": False, "quote": {}}

    def rank(quote: dict[str, Any]) -> tuple[int, int, float]:
        symbol = str(quote.get("symbol", "")).upper()
        exchange = str(quote.get("exchange", "")).upper()
        exact = int(symbol == fallback)
        us_exchange = int(exchange in preferred_exchanges)
        score = safe_float(quote.get("score"), 0)
        return exact, us_exchange, score

    best = sorted(candidates, key=rank, reverse=True)[0]
    symbol = str(best.get("symbol", fallback)).upper()
    name = first_valid(best.get("longname"), best.get("shortname"), symbol)
    return {"symbol": symbol, "name": name, "query": cleaned, "resolved": True, "quote": best}


def fetch_price_history(ticker: str, period: str = "1y", interval: str = "1d") -> pd.DataFrame:
    stock = get_ticker(ticker)
    try:
        history = stock.history(period=period, interval=interval, auto_adjust=False, actions=False)
    except Exception:
        return pd.DataFrame()

    if history is None or history.empty:
        return pd.DataFrame()

    history = history.copy()
    history.index = pd.to_datetime(history.index)
    history = history.rename(columns={col: col.title().replace(" ", "") for col in history.columns})

    expected = ["Open", "High", "Low", "Close", "Volume"]
    for column in expected:
        if column not in history.columns:
            history[column] = math.nan
    return history[expected].dropna(subset=["Close"])


def fetch_company_info(ticker: str) -> dict[str, Any]:
    try:
        info = get_ticker(ticker).get_info()
    except Exception:
        info = {}
    return info or {}


def fetch_fast_info(ticker: str) -> dict[str, Any]:
    try:
        fast = get_ticker(ticker).fast_info
    except Exception:
        return {}

    def read_fast(key: str) -> Any:
        try:
            if hasattr(fast, "get"):
                return fast.get(key)
            return fast[key]
        except Exception:
            return None

    return {
        "currentPrice": read_fast("last_price"),
        "regularMarketPrice": read_fast("last_price"),
        "previousClose": read_fast("previous_close"),
        "marketCap": read_fast("market_cap"),
        "volume": read_fast("last_volume"),
        "averageVolume": first_valid(read_fast("ten_day_average_volume"), read_fast("three_month_average_volume")),
        "fiftyTwoWeekHigh": read_fast("year_high"),
        "fiftyTwoWeekLow": read_fast("year_low"),
        "currency": read_fast("currency"),
        "exchange": read_fast("exchange"),
        "shortName": ticker,
        "longName": ticker,
    }


def build_quote_snapshot(ticker: str, history: pd.DataFrame, info: dict[str, Any]) -> dict[str, Any]:
    if history.empty:
        return {"ticker": ticker, "valid": False}

    latest = history.iloc[-1]
    prior = history.iloc[-2] if len(history) > 1 else latest
    current_price = safe_float(first_valid(info.get("currentPrice"), info.get("regularMarketPrice"), latest["Close"]))
    previous_close = safe_float(first_valid(info.get("previousClose"), prior["Close"]))
    daily_change = current_price - previous_close if previous_close else math.nan
    daily_change_pct = daily_change / previous_close if previous_close else math.nan
    avg_volume = safe_float(first_valid(info.get("averageVolume"), history["Volume"].tail(20).mean()))
    volume = safe_int(first_valid(info.get("volume"), latest["Volume"]))
    rel_volume = volume / avg_volume if avg_volume else math.nan

    return {
        "ticker": ticker,
        "valid": True,
        "short_name": first_valid(info.get("shortName"), info.get("longName"), ticker),
        "long_name": first_valid(info.get("longName"), info.get("shortName"), ticker),
        "current_price": current_price,
        "previous_close": previous_close,
        "daily_change": daily_change,
        "daily_change_pct": daily_change_pct,
        "market_cap": safe_float(info.get("marketCap")),
        "volume": volume,
        "avg_volume": avg_volume,
        "relative_volume": rel_volume,
        "beta": safe_float(info.get("beta")),
        "sector": first_valid(info.get("sector"), "N/A"),
        "industry": first_valid(info.get("industry"), "N/A"),
        "fifty_two_week_high": safe_float(first_valid(info.get("fiftyTwoWeekHigh"), history["High"].tail(252).max())),
        "fifty_two_week_low": safe_float(first_valid(info.get("fiftyTwoWeekLow"), history["Low"].tail(252).min())),
        "day_high": safe_float(first_valid(info.get("dayHigh"), latest["High"])),
        "day_low": safe_float(first_valid(info.get("dayLow"), latest["Low"])),
        "currency": first_valid(info.get("currency"), "USD"),
        "exchange": first_valid(info.get("exchange"), info.get("fullExchangeName"), "N/A"),
        "earnings_timestamp": first_valid(info.get("earningsTimestamp"), info.get("earningsTimestampStart")),
        "last_updated": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }


def fetch_option_expirations(ticker: str) -> list[str]:
    try:
        expirations = get_ticker(ticker).options
    except Exception:
        expirations = []
    return list(expirations or [])


def fetch_option_chain(ticker: str, expiration: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not expiration:
        return pd.DataFrame(), pd.DataFrame()
    try:
        chain = get_ticker(ticker).option_chain(expiration)
    except Exception:
        return pd.DataFrame(), pd.DataFrame()

    calls = chain.calls.copy() if chain is not None and chain.calls is not None else pd.DataFrame()
    puts = chain.puts.copy() if chain is not None and chain.puts is not None else pd.DataFrame()
    return calls, puts
