from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from .utils import clamp, safe_float


MEME_VOLATILITY_TICKERS = {"AMC", "GME", "BBBY", "HOOD", "SOFI", "PLTR", "TSLA", "MARA", "RIOT", "CVNA"}


@dataclass
class RiskReport:
    risk_quality_score: float
    risk_level: str
    warnings: list[str]
    position_sizing: dict[str, Any]
    risk_notes: list[str]


def assess_risk(
    ticker: str,
    snapshot: dict[str, Any],
    technicals,
    fundamentals,
    sentiment,
    options_summary: dict[str, Any],
    support_resistance: dict,
    account_size: float,
    max_risk_per_trade: float,
) -> RiskReport:
    warnings: list[str] = []
    notes: list[str] = []
    penalty = 0

    latest = technicals.latest or {}
    price = safe_float(snapshot.get("current_price"))
    rsi = safe_float(latest.get("RSI14"))
    rel_volume = safe_float(snapshot.get("relative_volume"))
    volatility = safe_float(latest.get("VOLATILITY_20D"))
    debt_to_equity = safe_float(fundamentals.metrics.get("Debt/Equity"))
    fcf = safe_float(fundamentals.metrics.get("Free Cash Flow"))
    avg_iv = safe_float(options_summary.get("avg_iv"))
    avg_spread = safe_float(options_summary.get("avg_spread_pct"))

    if rsi > 70:
        warnings.append("Overbought RSI increases short-term pullback risk.")
        penalty += 8
    if rel_volume < 0.75:
        warnings.append("Weak relative volume lowers breakout conviction.")
        penalty += 5
    if avg_iv > 0.8:
        warnings.append("High implied volatility can make long options expensive.")
        penalty += 8
    if avg_spread > 0.2:
        warnings.append("Wide option spreads can create poor fills and hidden slippage.")
        penalty += 8
    if ticker.upper() in MEME_VOLATILITY_TICKERS or volatility > 0.55:
        warnings.append("Meme-stock or high-volatility behavior can cause fast reversals.")
        penalty += 8
    if technicals.trend in {"Downtrend", "Breakdown Risk"}:
        warnings.append("Technical structure shows breakdown risk.")
        penalty += 10
    if debt_to_equity > 200:
        warnings.append("High debt/equity increases balance-sheet risk.")
        penalty += 7
    if fcf < 0:
        warnings.append("Negative free cash flow reduces fundamental quality.")
        penalty += 7
    if sentiment.label in {"Bearish", "Hype Risk"}:
        warnings.append(f"News sentiment is flagged as {sentiment.label}.")
        penalty += 6
    if options_summary.get("available"):
        warnings.append("Options can expire worthless; assignment and liquidity risks must be managed.")
    else:
        warnings.append("Options-chain data is unavailable or thin for this ticker/expiration.")
        penalty += 4

    entry_low, entry_high = support_resistance.get("entry_zone", (math.nan, math.nan))
    stop_loss = safe_float(support_resistance.get("stop_loss"))
    take_profit = safe_float(support_resistance.get("take_profit"))
    max_dollar_risk = account_size * (max_risk_per_trade / 100)
    per_share_risk = price - stop_loss if price and stop_loss and price > stop_loss else math.nan
    share_size = math.floor(max_dollar_risk / per_share_risk) if per_share_risk and per_share_risk > 0 else 0
    notional = share_size * price if share_size else 0

    if price and stop_loss and take_profit:
        reward = take_profit - price
        rr_ratio = reward / per_share_risk if per_share_risk and per_share_risk > 0 else math.nan
        if rr_ratio < 1.5:
            warnings.append("Reward/risk is below 1.5 based on detected stop and target zones.")
            penalty += 5
        notes.append(f"Detected entry zone is {entry_low:.2f}-{entry_high:.2f}, with stop near {stop_loss:.2f} and target near {take_profit:.2f}.")
    else:
        rr_ratio = math.nan

    risk_quality = round(clamp(100 - penalty), 1)
    if risk_quality >= 78:
        risk_level = "Low"
    elif risk_quality >= 60:
        risk_level = "Moderate"
    elif risk_quality >= 42:
        risk_level = "Elevated"
    else:
        risk_level = "High"

    return RiskReport(
        risk_quality_score=risk_quality,
        risk_level=risk_level,
        warnings=list(dict.fromkeys(warnings)),
        position_sizing={
            "account_size": account_size,
            "max_risk_per_trade_pct": max_risk_per_trade,
            "max_dollar_risk": max_dollar_risk,
            "per_share_risk": per_share_risk,
            "suggested_share_size": share_size,
            "estimated_notional": notional,
            "reward_risk_ratio": rr_ratio,
        },
        risk_notes=notes,
    )

