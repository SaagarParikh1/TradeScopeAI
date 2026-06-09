from __future__ import annotations

import math
from typing import Any

from .utils import format_currency, pct, safe_float


def generate_market_summary(ticker: str, technicals, fundamentals, sentiment, score) -> str:
    latest = technicals.latest or {}
    rsi = safe_float(latest.get("RSI14"))
    trend = technicals.trend.lower()
    valuation = fundamentals.valuation_label.lower()
    quality = fundamentals.quality_label.lower()
    sentiment_label = sentiment.label.lower()
    overextension = "though elevated RSI suggests short-term pullback risk" if rsi > 70 else "with momentum conditions not severely extended"
    return (
        f"{ticker} screens as {score.rating} with {score.confidence:.0f}% model confidence. "
        f"The stock is in a {trend} technical state, fundamentals screen as {quality} quality with {valuation} valuation, "
        f"and recent news sentiment is {sentiment_label}, {overextension}."
    )


def generate_chart_explanation(ticker: str, data, support_resistance: dict[str, Any], technicals, options_summary: dict[str, Any]) -> str:
    latest = technicals.latest or {}
    price = safe_float(latest.get("Close"))
    sma50 = safe_float(latest.get("SMA50"))
    sma200 = safe_float(latest.get("SMA200"))
    rsi = safe_float(latest.get("RSI14"))
    macd_hist = safe_float(latest.get("MACD_HIST"))
    supports = support_resistance.get("supports", [])
    resistances = support_resistance.get("resistances", [])
    nearest_support = supports[0].price if supports else math.nan
    nearest_resistance = resistances[0].price if resistances else math.nan
    entry_low, entry_high = support_resistance.get("entry_zone", (math.nan, math.nan))

    trend_phrase = "bullish trend structure" if price > sma50 and price > sma200 else "fragile trend structure"
    momentum = "bullish" if macd_hist > 0 else "bearish or cooling"
    extension = "extended" if rsi > 70 else "not severely extended" if rsi >= 45 else "technically weak"
    entry_quality = "near a reasonable entry zone" if entry_low <= price <= entry_high * 1.02 else "away from the cleanest entry zone"
    options_text = (
        "Options liquidity and IV are attractive enough to evaluate defined-risk structures."
        if options_summary.get("options_score", 0) >= 60
        else "Options should be handled carefully because liquidity, spread width, or IV is not ideal."
    )

    return (
        f"{ticker} remains in {trend_phrase}: price is {'above' if price > sma50 else 'below'} the 50-day average and "
        f"{'above' if price > sma200 else 'below'} the 200-day average. RSI is {rsi:.1f}, so the stock is {extension}. "
        f"Nearest support sits near {format_currency(nearest_support)} and nearest resistance sits near {format_currency(nearest_resistance)}. "
        f"MACD momentum is {momentum}; the current price is {entry_quality}. {options_text}"
    )


def generate_final_report(ticker: str, snapshot: dict[str, Any], score, technicals, fundamentals, sentiment, risk_report, strategy) -> str:
    price = safe_float(snapshot.get("current_price"))
    rel_volume = safe_float(snapshot.get("relative_volume"))
    daily_change = safe_float(snapshot.get("daily_change_pct"))
    return (
        f"{ticker} is trading near {format_currency(price)} with daily performance of {pct(daily_change, signed=True)} "
        f"and relative volume of {rel_volume:.2f}x. The composite model assigns a {score.rating} rating because "
        f"technicals score {score.components['Technicals']:.0f}, fundamentals score {score.components['Fundamentals']:.0f}, "
        f"options attractiveness scores {score.components['Options']:.0f}, and sentiment scores {score.components['News Sentiment']:.0f}. "
        f"The strongest bullish factor is: {strategy.bullish_factor} The biggest bearish factor is: {strategy.bearish_factor} "
        f"Risk is currently {risk_report.risk_level.lower()}, so the best decision-support plan is {strategy.preferred_action}"
    )

