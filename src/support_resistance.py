from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fclusterdata

from .utils import clamp, distance_pct, safe_float


@dataclass
class PriceLevel:
    price: float
    kind: str
    touches: int
    strength: float
    last_touch_index: int
    distance_pct: float


def _find_swings(data: pd.DataFrame, window: int = 5) -> list[dict]:
    swings: list[dict] = []
    if len(data) < window * 2 + 1:
        return swings

    highs = data["High"].astype(float)
    lows = data["Low"].astype(float)
    for idx in range(window, len(data) - window):
        high_slice = highs.iloc[idx - window : idx + window + 1]
        low_slice = lows.iloc[idx - window : idx + window + 1]
        if highs.iloc[idx] == high_slice.max():
            swings.append({"price": highs.iloc[idx], "kind": "resistance", "idx": idx})
        if lows.iloc[idx] == low_slice.min():
            swings.append({"price": lows.iloc[idx], "kind": "support", "idx": idx})
    return swings


def _cluster_levels(swings: list[dict], current_price: float, total_rows: int) -> list[PriceLevel]:
    if not swings:
        return []

    prices = np.array([[safe_float(item["price"])] for item in swings if safe_float(item["price"]) > 0])
    if len(prices) == 0:
        return []

    tolerance = max(current_price * 0.0125, float(np.nanstd(prices)) * 0.1, 0.01)
    if len(prices) == 1:
        clusters = np.array([1])
    else:
        clusters = fclusterdata(prices, t=tolerance, criterion="distance", method="single")

    grouped: dict[int, list[dict]] = {}
    for label, swing in zip(clusters, swings):
        grouped.setdefault(int(label), []).append(swing)

    levels: list[PriceLevel] = []
    for grouped_swings in grouped.values():
        price_values = [safe_float(item["price"]) for item in grouped_swings]
        level_price = float(np.nanmedian(price_values))
        support_count = sum(1 for item in grouped_swings if item["kind"] == "support")
        resistance_count = len(grouped_swings) - support_count
        kind = "support" if support_count >= resistance_count else "resistance"
        touches = len(grouped_swings)
        last_touch = max(int(item["idx"]) for item in grouped_swings)
        recency = last_touch / max(total_rows - 1, 1)
        proximity = 1 - min(abs(distance_pct(current_price, level_price)), 0.2) / 0.2
        strength = clamp((touches * 18) + (recency * 22) + (proximity * 18), 0, 100)
        levels.append(
            PriceLevel(
                price=level_price,
                kind=kind,
                touches=touches,
                strength=round(strength, 1),
                last_touch_index=last_touch,
                distance_pct=distance_pct(current_price, level_price),
            )
        )
    return levels


def detect_support_resistance(data: pd.DataFrame, current_price: float, atr: float | None = None) -> dict:
    if data.empty or not current_price:
        return {
            "supports": [],
            "resistances": [],
            "breakout_level": math.nan,
            "breakdown_level": math.nan,
            "entry_zone": (math.nan, math.nan),
            "stop_loss": math.nan,
            "take_profit": math.nan,
        }

    swings = _find_swings(data.tail(420), window=5)
    levels = _cluster_levels(swings, current_price=current_price, total_rows=len(data.tail(420)))

    supports = [level for level in levels if level.price < current_price * 1.005]
    resistances = [level for level in levels if level.price > current_price * 0.995]

    supports = sorted(supports, key=lambda item: (item.strength, -abs(item.distance_pct)), reverse=True)[:6]
    resistances = sorted(resistances, key=lambda item: (item.strength, -abs(item.distance_pct)), reverse=True)[:6]

    nearest_supports = sorted(supports, key=lambda item: abs(item.price - current_price))[:3]
    nearest_resistances = sorted(resistances, key=lambda item: abs(item.price - current_price))[:3]

    if not nearest_supports:
        low_quantiles = data["Low"].tail(120).quantile([0.2, 0.35, 0.5]).tolist()
        nearest_supports = [
            PriceLevel(float(level), "support", 1, 35, len(data) - 1, distance_pct(current_price, float(level)))
            for level in low_quantiles
            if level < current_price
        ]
    if not nearest_resistances:
        high_quantiles = data["High"].tail(120).quantile([0.5, 0.65, 0.8]).tolist()
        nearest_resistances = [
            PriceLevel(float(level), "resistance", 1, 35, len(data) - 1, distance_pct(current_price, float(level)))
            for level in high_quantiles
            if level > current_price
        ]

    nearest_supports = sorted(nearest_supports, key=lambda item: abs(item.price - current_price))[:3]
    nearest_resistances = sorted(nearest_resistances, key=lambda item: abs(item.price - current_price))[:3]

    atr_value = safe_float(atr if atr is not None else data.iloc[-1].get("ATR14"), current_price * 0.025)
    nearest_support = nearest_supports[0].price if nearest_supports else current_price - atr_value * 2
    nearest_resistance = nearest_resistances[0].price if nearest_resistances else current_price + atr_value * 2

    entry_low = max(nearest_support, current_price - atr_value)
    entry_high = min(current_price + atr_value * 0.35, nearest_resistance)
    stop_loss = nearest_support - atr_value * 0.65
    take_profit = nearest_resistance if nearest_resistance > current_price else current_price + atr_value * 2.5

    breakout_level = nearest_resistance if nearest_resistance > current_price else math.nan
    breakdown_level = nearest_support if nearest_support < current_price else math.nan

    return {
        "supports": nearest_supports,
        "resistances": nearest_resistances,
        "breakout_level": breakout_level,
        "breakdown_level": breakdown_level,
        "entry_zone": (entry_low, entry_high),
        "stop_loss": stop_loss,
        "take_profit": take_profit,
    }


def levels_to_frame(levels: list[PriceLevel]) -> pd.DataFrame:
    rows = []
    for index, level in enumerate(levels, start=1):
        rows.append(
            {
                "Rank": index,
                "Level": level.price,
                "Touches": level.touches,
                "Strength": level.strength,
                "Distance": level.distance_pct,
            }
        )
    return pd.DataFrame(rows)

