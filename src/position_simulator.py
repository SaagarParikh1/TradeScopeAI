from __future__ import annotations

import math

import pandas as pd

from .utils import safe_float


def build_share_planner(
    entry_price: float,
    shares: int,
    live_price: float,
    stop_loss: float,
    take_profit: float,
    supports: list,
    resistances: list,
) -> dict:
    entry = safe_float(entry_price)
    current = safe_float(live_price)
    stop = safe_float(stop_loss)
    target = safe_float(take_profit)
    share_count = max(int(shares or 0), 0)

    notional = entry * share_count if entry > 0 else math.nan
    live_pl = (current - entry) * share_count if entry > 0 and current > 0 else math.nan
    live_pl_pct = (current - entry) / entry if entry > 0 and current > 0 else math.nan
    stop_risk = (entry - stop) * share_count if entry > 0 and stop > 0 else math.nan
    target_reward = (target - entry) * share_count if entry > 0 and target > 0 else math.nan
    reward_risk = target_reward / stop_risk if stop_risk and stop_risk > 0 else math.nan

    nearest_support = supports[0].price if supports else math.nan
    nearest_resistance = resistances[0].price if resistances else math.nan

    scenarios = [
        ("Live price", current),
        ("-5% move", entry * 0.95 if entry > 0 else math.nan),
        ("-2% move", entry * 0.98 if entry > 0 else math.nan),
        ("Nearest support", nearest_support),
        ("Stop-loss", stop),
        ("+2% move", entry * 1.02 if entry > 0 else math.nan),
        ("Nearest resistance", nearest_resistance),
        ("Take-profit", target),
        ("+5% move", entry * 1.05 if entry > 0 else math.nan),
    ]

    rows = []
    for scenario, price in scenarios:
        price_value = safe_float(price)
        if math.isnan(price_value) or entry <= 0:
            pl = math.nan
            pl_pct = math.nan
        else:
            pl = (price_value - entry) * share_count
            pl_pct = (price_value - entry) / entry
        rows.append({"Scenario": scenario, "Price": price_value, "P/L": pl, "P/L %": pl_pct})

    return {
        "entry_price": entry,
        "shares": share_count,
        "notional": notional,
        "live_pl": live_pl,
        "live_pl_pct": live_pl_pct,
        "stop_risk": stop_risk,
        "target_reward": target_reward,
        "reward_risk": reward_risk,
        "scenario_frame": pd.DataFrame(rows),
    }

