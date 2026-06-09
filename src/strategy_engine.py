from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import pandas as pd

from .utils import format_currency, safe_float


@dataclass
class StrategyPlan:
    best_stock_strategy: str
    best_options_strategy: str
    best_csp_setup: str
    best_covered_call_setup: str
    bullish_factor: str
    bearish_factor: str
    entry_zone: str
    stop_loss: str
    take_profit: str
    bullish_scenario: str
    bearish_scenario: str
    preferred_action: str


def _first_or_default(items: list[str], default: str) -> str:
    return items[0] if items else default


def build_strategy_plan(
    ticker: str,
    rating: str,
    risk_tolerance: str,
    trading_style: str,
    preferred_strategy: str,
    technicals,
    fundamentals,
    sentiment,
    support_resistance: dict[str, Any],
    call_ideas: list,
    put_ideas: list,
    csp_frame: pd.DataFrame,
    covered_call_frame: pd.DataFrame,
) -> StrategyPlan:
    entry_low, entry_high = support_resistance.get("entry_zone", (math.nan, math.nan))
    stop_loss = safe_float(support_resistance.get("stop_loss"))
    take_profit = safe_float(support_resistance.get("take_profit"))
    entry_zone_text = f"{format_currency(entry_low)} - {format_currency(entry_high)}"

    if rating == "Strong Buy":
        stock_strategy = "Shares on constructive pullbacks or staged entries near support."
        options_strategy = "Bull call spreads or conservative ITM calls, sized so the debit is fully risk-defined."
        action = "Offense allowed, but still wait for liquidity and entry quality."
    elif rating == "Buy":
        stock_strategy = "Shares on pullback, cash-secured puts below support, or smaller starter positions."
        options_strategy = "ATM calls for swing setups; CSPs if premium compensates for assignment risk."
        action = "Selective bullish exposure."
    elif rating == "Hold":
        stock_strategy = "Hold existing shares, wait for a better setup, or sell covered calls against owned stock."
        options_strategy = "Covered calls and defined-risk spreads only."
        action = "Patience; avoid forcing directional trades."
    elif rating == "Sell":
        stock_strategy = "Reduce exposure, avoid new long share entries until structure improves."
        options_strategy = "Protective puts or bear put spreads only for defined-risk bearish exposure."
        action = "Defensive posture."
    else:
        stock_strategy = "No new stock trade."
        options_strategy = "No trade; avoid premium buying or selling until risk improves."
        action = "Stand aside."

    if preferred_strategy == "Cash-Secured Puts" and rating in {"Strong Buy", "Buy", "Hold"}:
        options_strategy = "Prioritize cash-secured puts below support with adequate annualized return and assignment capacity."
    elif preferred_strategy == "Covered Calls" and rating in {"Hold", "Sell"}:
        options_strategy = "Prioritize covered calls near resistance to harvest premium while respecting upside cap risk."
    elif preferred_strategy == "Puts" and rating in {"Sell", "Avoid"}:
        options_strategy = "Use bearish put spreads instead of naked long puts when IV is elevated."
    elif preferred_strategy == "Spreads":
        options_strategy = "Use defined-risk vertical spreads to control debit and reduce volatility exposure."

    if risk_tolerance == "Conservative":
        options_strategy += " Favor ITM or spread structures over far OTM contracts."
    elif risk_tolerance == "Aggressive":
        options_strategy += " Aggressive contracts still require tight spread, volume, and a clear invalidation level."

    best_call = call_ideas[0].name if call_ideas else "No liquid bullish contract selected."
    best_put = put_ideas[0].name if put_ideas else "No liquid bearish contract selected."
    if rating in {"Strong Buy", "Buy"}:
        best_options = best_call
    elif rating in {"Sell", "Avoid"}:
        best_options = best_put
    else:
        best_options = options_strategy

    if not csp_frame.empty:
        csp = csp_frame.iloc[0]
        csp_setup = f"{csp['strike']:.2f} put expiring with {csp['Premium']:.2f} premium; safety rating {csp['SafetyRating']}."
    else:
        csp_setup = "No qualifying cash-secured put setup found for this expiration."

    if not covered_call_frame.empty:
        cc = covered_call_frame.iloc[0]
        covered_setup = f"{cc['strike']:.2f} call with {cc['Premium']:.2f} premium and {cc['Yield'] * 100:.2f}% static yield."
    else:
        covered_setup = "No qualifying covered call setup found for this expiration."

    bullish_factor = _first_or_default(technicals.signals, _first_or_default(fundamentals.positives, "No dominant bullish factor detected."))
    bearish_factor = _first_or_default(technicals.warnings, _first_or_default(fundamentals.concerns, "No dominant bearish factor detected."))

    bullish_scenario = (
        f"{ticker} holds above the detected entry zone, momentum remains aligned with {technicals.trend}, "
        f"and price pushes toward {format_currency(take_profit)}."
    )
    bearish_scenario = (
        f"{ticker} loses {format_currency(stop_loss)} or breaks support while sentiment or fundamentals weaken, "
        "invalidating the setup."
    )

    return StrategyPlan(
        best_stock_strategy=stock_strategy,
        best_options_strategy=best_options if isinstance(best_options, str) else options_strategy,
        best_csp_setup=csp_setup,
        best_covered_call_setup=covered_setup,
        bullish_factor=bullish_factor,
        bearish_factor=bearish_factor,
        entry_zone=entry_zone_text,
        stop_loss=format_currency(stop_loss),
        take_profit=format_currency(take_profit),
        bullish_scenario=bullish_scenario,
        bearish_scenario=bearish_scenario,
        preferred_action=f"{action} Profile: {trading_style}, {risk_tolerance.lower()} risk.",
    )

