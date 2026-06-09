from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .utils import clamp, safe_float


@dataclass
class TechnicalAnalysis:
    score: float
    trend: str
    latest: dict
    signals: list[str]
    warnings: list[str]
    moving_average_distances: dict[str, float]


def calculate_indicators(history: pd.DataFrame) -> pd.DataFrame:
    data = history.copy()
    if data.empty:
        return data

    close = data["Close"].astype(float)
    high = data["High"].astype(float)
    low = data["Low"].astype(float)
    volume = data["Volume"].fillna(0).astype(float)

    data["SMA20"] = close.rolling(20, min_periods=5).mean()
    data["SMA50"] = close.rolling(50, min_periods=10).mean()
    data["SMA200"] = close.rolling(200, min_periods=30).mean()
    data["EMA9"] = close.ewm(span=9, adjust=False).mean()
    data["EMA21"] = close.ewm(span=21, adjust=False).mean()

    rolling_std = close.rolling(20, min_periods=5).std()
    data["BB_MID"] = data["SMA20"]
    data["BB_UPPER"] = data["BB_MID"] + (rolling_std * 2)
    data["BB_LOWER"] = data["BB_MID"] - (rolling_std * 2)

    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    data["RSI14"] = 100 - (100 / (1 + rs))

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    data["MACD"] = ema12 - ema26
    data["MACD_SIGNAL"] = data["MACD"].ewm(span=9, adjust=False).mean()
    data["MACD_HIST"] = data["MACD"] - data["MACD_SIGNAL"]

    tr_components = pd.concat(
        [(high - low), (high - close.shift()).abs(), (low - close.shift()).abs()],
        axis=1,
    )
    true_range = tr_components.max(axis=1)
    data["ATR14"] = true_range.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()

    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    atr = data["ATR14"].replace(0, np.nan)
    plus_di = 100 * pd.Series(plus_dm, index=data.index).ewm(alpha=1 / 14, adjust=False).mean() / atr
    minus_di = 100 * pd.Series(minus_dm, index=data.index).ewm(alpha=1 / 14, adjust=False).mean() / atr
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    data["ADX14"] = dx.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    data["+DI14"] = plus_di
    data["-DI14"] = minus_di

    direction = np.sign(close.diff()).fillna(0)
    data["OBV"] = (direction * volume).cumsum()
    data["REL_VOLUME"] = volume / volume.rolling(20, min_periods=5).mean()
    data["VOLATILITY_20D"] = close.pct_change().rolling(20, min_periods=10).std() * math.sqrt(252)
    data["DAILY_RETURN"] = close.pct_change()
    return data


def classify_trend(data: pd.DataFrame) -> str:
    if data.empty:
        return "Unknown"
    latest = data.iloc[-1]
    price = safe_float(latest.get("Close"))
    sma20 = safe_float(latest.get("SMA20"))
    sma50 = safe_float(latest.get("SMA50"))
    sma200 = safe_float(latest.get("SMA200"))
    macd_hist = safe_float(latest.get("MACD_HIST"), 0)
    adx = safe_float(latest.get("ADX14"), 0)
    rsi = safe_float(latest.get("RSI14"), 50)

    if price > sma20 > sma50 > sma200 and macd_hist > 0 and adx >= 20:
        return "Strong Uptrend"
    if price > sma50 and price > sma200 and macd_hist >= 0:
        return "Uptrend"
    if price < sma200 and macd_hist < 0 and adx >= 20:
        return "Downtrend"
    if price < sma50 and price < sma200:
        return "Breakdown Risk"
    if price > sma50 and 45 <= rsi <= 65 and macd_hist > 0:
        return "Breakout Setup"
    if price < sma50:
        return "Weakness"
    return "Sideways"


def build_technical_analysis(data: pd.DataFrame) -> TechnicalAnalysis:
    if data.empty:
        return TechnicalAnalysis(0, "Unknown", {}, [], ["No price history available."], {})

    latest = data.iloc[-1].to_dict()
    price = safe_float(latest.get("Close"))
    sma50 = safe_float(latest.get("SMA50"))
    sma200 = safe_float(latest.get("SMA200"))
    macd = safe_float(latest.get("MACD"))
    macd_signal = safe_float(latest.get("MACD_SIGNAL"))
    macd_hist = safe_float(latest.get("MACD_HIST"))
    adx = safe_float(latest.get("ADX14"))
    rsi = safe_float(latest.get("RSI14"))
    rel_volume = safe_float(latest.get("REL_VOLUME"))

    score = 50
    signals: list[str] = []
    warnings: list[str] = []

    if price > sma50:
        score += 10
        signals.append("Price is above the 50-day moving average.")
    else:
        score -= 8
        warnings.append("Price is below the 50-day moving average.")

    if price > sma200:
        score += 10
        signals.append("Price is above the 200-day moving average.")
    else:
        score -= 15
        warnings.append("Price is below the 200-day moving average.")

    if sma50 > sma200:
        score += 10
        signals.append("50-day moving average is above the 200-day moving average.")
    else:
        score -= 6
        warnings.append("50-day moving average has not confirmed long-term strength.")

    if macd > macd_signal:
        score += 8
        signals.append("MACD is above its signal line.")
    else:
        score -= 8
        warnings.append("MACD is below its signal line.")

    if macd_hist > 0:
        score += 4
    elif macd_hist < 0:
        score -= 4

    if adx >= 25:
        score += 5
        signals.append("ADX confirms a meaningful trend.")
    elif adx < 15:
        score -= 3
        warnings.append("ADX suggests a low-conviction trend.")

    if 40 <= rsi <= 68:
        score += 5
        signals.append("RSI is constructive without being severely overbought.")
    elif rsi > 70:
        score -= 7
        warnings.append("RSI is overbought; short-term pullback risk is elevated.")
    elif rsi < 35:
        score -= 5
        warnings.append("RSI is weak; sellers still have control.")

    if rel_volume >= 1.2 and price > safe_float(data.iloc[-2].get("Close"), price):
        score += 3
        signals.append("Up move is supported by above-average volume.")
    elif rel_volume < 0.75:
        score -= 2
        warnings.append("Recent move is occurring on weak relative volume.")

    obv_window = data["OBV"].dropna().tail(20)
    if len(obv_window) > 5:
        obv_slope = np.polyfit(range(len(obv_window)), obv_window, 1)[0]
        if obv_slope > 0:
            score += 4
            signals.append("OBV accumulation trend is positive.")
        else:
            score -= 4
            warnings.append("OBV accumulation trend is negative.")

    trend = classify_trend(data)
    if trend in {"Strong Uptrend", "Breakout Setup"}:
        score += 5
    if trend in {"Downtrend", "Breakdown Risk"}:
        score -= 8

    moving_average_distances = {}
    for column in ("SMA20", "SMA50", "SMA200", "EMA9", "EMA21"):
        value = safe_float(latest.get(column))
        moving_average_distances[column] = (price - value) / value if value else math.nan

    return TechnicalAnalysis(
        score=round(clamp(score), 1),
        trend=trend,
        latest=latest,
        signals=signals,
        warnings=warnings,
        moving_average_distances=moving_average_distances,
    )

