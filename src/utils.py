from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any


TIMEFRAME_PERIODS = {
    "1M": "1mo",
    "3M": "3mo",
    "6M": "6mo",
    "1Y": "1y",
    "2Y": "2y",
    "5Y": "5y",
}


def normalize_ticker(ticker: str) -> str:
    return (ticker or "").strip().upper().replace("$", "")


def safe_float(value: Any, default: float = math.nan) -> float:
    try:
        if value is None:
            return default
        number = float(value)
        if math.isinf(number):
            return default
        return number
    except (TypeError, ValueError):
        return default


def safe_int(value: Any, default: int = 0) -> int:
    try:
        if value is None or (isinstance(value, float) and math.isnan(value)):
            return default
        return int(value)
    except (TypeError, ValueError):
        return default


def is_number(value: Any) -> bool:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return False
    return not math.isnan(number) and not math.isinf(number)


def clamp(value: float, lower: float = 0, upper: float = 100) -> float:
    if not is_number(value):
        return lower
    return max(lower, min(upper, float(value)))


def pct(value: Any, decimals: int = 2, signed: bool = False) -> str:
    number = safe_float(value)
    if math.isnan(number):
        return "N/A"
    prefix = "+" if signed and number > 0 else ""
    return f"{prefix}{number * 100:.{decimals}f}%"


def format_currency(value: Any, decimals: int = 2, compact: bool = False) -> str:
    number = safe_float(value)
    if math.isnan(number):
        return "N/A"
    if compact:
        return f"${format_large_number(number)}"
    return f"${number:,.{decimals}f}"


def format_large_number(value: Any) -> str:
    number = safe_float(value)
    if math.isnan(number):
        return "N/A"
    abs_number = abs(number)
    if abs_number >= 1_000_000_000_000:
        return f"{number / 1_000_000_000_000:.2f}T"
    if abs_number >= 1_000_000_000:
        return f"{number / 1_000_000_000:.2f}B"
    if abs_number >= 1_000_000:
        return f"{number / 1_000_000:.2f}M"
    if abs_number >= 1_000:
        return f"{number / 1_000:.2f}K"
    return f"{number:,.0f}"


def format_number(value: Any, decimals: int = 2) -> str:
    number = safe_float(value)
    if math.isnan(number):
        return "N/A"
    return f"{number:,.{decimals}f}"


def rating_color(rating: str) -> str:
    colors = {
        "Strong Buy": "#5eeaa9",
        "Buy": "#bef264",
        "Hold": "#f2c14e",
        "Sell": "#f59e0b",
        "Avoid": "#fb7185",
    }
    return colors.get(rating, "#94a3b8")


def score_color(score: Any) -> str:
    number = safe_float(score, 0)
    if number >= 80:
        return "#5eeaa9"
    if number >= 65:
        return "#bef264"
    if number >= 50:
        return "#f2c14e"
    if number >= 35:
        return "#f59e0b"
    return "#fb7185"


def label_from_score(score: float, labels: tuple[str, str, str] = ("Weak", "Average", "Strong")) -> str:
    if score >= 70:
        return labels[2]
    if score >= 45:
        return labels[1]
    return labels[0]


def unix_to_date(value: Any) -> str:
    timestamp = safe_float(value)
    if math.isnan(timestamp):
        return "N/A"
    return datetime.fromtimestamp(timestamp, tz=timezone.utc).strftime("%Y-%m-%d")


def annualized_return(premium: float, collateral: float, dte: int) -> float:
    if premium <= 0 or collateral <= 0 or dte <= 0:
        return math.nan
    return (premium / collateral) * (365 / dte)


def distance_pct(price: float, level: float) -> float:
    if not is_number(price) or price == 0 or not is_number(level):
        return math.nan
    return (level - price) / price


def first_valid(*values: Any, default: Any = math.nan) -> Any:
    for value in values:
        if value is not None:
            if isinstance(value, float) and math.isnan(value):
                continue
            return value
    return default


def clean_text(value: Any) -> str:
    if value is None:
        return ""
    return " ".join(str(value).strip().split())


def css_class_for_delta(value: Any) -> str:
    number = safe_float(value, 0)
    if number > 0:
        return "positive"
    if number < 0:
        return "negative"
    return "neutral"
