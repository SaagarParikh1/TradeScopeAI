from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime
from typing import Literal

import numpy as np
import pandas as pd
from scipy.stats import norm

try:
    from sklearn.preprocessing import MinMaxScaler
except Exception:  # pragma: no cover - fallback is used only when sklearn is unavailable.
    MinMaxScaler = None

from .utils import annualized_return, clamp, safe_float, safe_int


OptionSide = Literal["call", "put"]


@dataclass
class OptionIdea:
    name: str
    side: str
    strike: float
    expiration: str
    premium: float
    breakeven: float
    max_loss: str
    max_reward: str
    risk_reward: str
    confidence: float
    rationale: str
    best_case: str
    worst_case: str


def days_to_expiration(expiration: str) -> int:
    try:
        exp_date = datetime.strptime(expiration, "%Y-%m-%d").date()
    except Exception:
        return 0
    return max((exp_date - datetime.utcnow().date()).days, 0)


def _black_scholes_greeks(side: OptionSide, stock_price: float, strike: float, dte: int, iv: float, rate: float = 0.045) -> dict[str, float]:
    if stock_price <= 0 or strike <= 0 or dte <= 0:
        return {"Delta": math.nan, "Gamma": math.nan, "Theta": math.nan, "Vega": math.nan}
    sigma = safe_float(iv, 0.3)
    if sigma <= 0 or sigma > 5:
        sigma = 0.3
    t = max(dte / 365, 1 / 365)
    d1 = (math.log(stock_price / strike) + (rate + 0.5 * sigma**2) * t) / (sigma * math.sqrt(t))
    d2 = d1 - sigma * math.sqrt(t)

    if side == "call":
        delta = norm.cdf(d1)
        theta = (-(stock_price * norm.pdf(d1) * sigma) / (2 * math.sqrt(t)) - rate * strike * math.exp(-rate * t) * norm.cdf(d2)) / 365
    else:
        delta = norm.cdf(d1) - 1
        theta = (-(stock_price * norm.pdf(d1) * sigma) / (2 * math.sqrt(t)) + rate * strike * math.exp(-rate * t) * norm.cdf(-d2)) / 365

    gamma = norm.pdf(d1) / (stock_price * sigma * math.sqrt(t))
    vega = stock_price * norm.pdf(d1) * math.sqrt(t) / 100
    return {"Delta": delta, "Gamma": gamma, "Theta": theta, "Vega": vega}


def _liquidity_scores(frame: pd.DataFrame) -> pd.Series:
    if frame.empty:
        return pd.Series(dtype=float)

    volume = frame["volume"].fillna(0).clip(lower=0)
    oi = frame["openInterest"].fillna(0).clip(lower=0)
    spread_pct = frame["SpreadPct"].replace([np.inf, -np.inf], np.nan).fillna(1).clip(0, 1)

    raw = pd.DataFrame(
        {
            "Volume": np.log1p(volume),
            "OpenInterest": np.log1p(oi),
            "TightSpread": 1 - spread_pct,
        }
    )
    if len(raw) > 1 and MinMaxScaler is not None:
        scaled = MinMaxScaler().fit_transform(raw)
        scores = scaled[:, 0] * 35 + scaled[:, 1] * 40 + scaled[:, 2] * 25
        return pd.Series(scores, index=frame.index).clip(0, 100)

    fallback = (raw["Volume"] * 8 + raw["OpenInterest"] * 7 + raw["TightSpread"] * 25).clip(0, 100)
    return fallback


def annotate_chain(frame: pd.DataFrame, side: OptionSide, current_price: float, expiration: str) -> pd.DataFrame:
    if frame.empty:
        return frame

    data = frame.copy()
    dte = days_to_expiration(expiration)
    for column in ["bid", "ask", "lastPrice", "strike", "volume", "openInterest", "impliedVolatility"]:
        if column not in data.columns:
            data[column] = np.nan
        data[column] = pd.to_numeric(data[column], errors="coerce")

    data["DTE"] = dte
    data["OptionType"] = side.title()
    data["Mid"] = np.where(
        (data["bid"] > 0) & (data["ask"] > 0),
        (data["bid"] + data["ask"]) / 2,
        data["lastPrice"],
    )
    data["Spread"] = (data["ask"] - data["bid"]).clip(lower=0)
    data["SpreadPct"] = data["Spread"] / data["Mid"].replace(0, np.nan)
    data["MoneynessPct"] = (data["strike"] - current_price) / current_price
    if side == "call":
        data["Moneyness"] = np.select(
            [data["strike"] < current_price * 0.98, data["strike"].between(current_price * 0.98, current_price * 1.02)],
            ["ITM", "ATM"],
            default="OTM",
        )
        data["BreakEven"] = data["strike"] + data["Mid"]
    else:
        data["Moneyness"] = np.select(
            [data["strike"] > current_price * 1.02, data["strike"].between(current_price * 0.98, current_price * 1.02)],
            ["ITM", "ATM"],
            default="OTM",
        )
        data["BreakEven"] = data["strike"] - data["Mid"]

    greeks = data.apply(
        lambda row: _black_scholes_greeks(side, current_price, safe_float(row["strike"]), dte, safe_float(row["impliedVolatility"])),
        axis=1,
    )
    greek_frame = pd.DataFrame(list(greeks), index=data.index)
    data = pd.concat([data, greek_frame], axis=1)
    data["LiquidityScore"] = _liquidity_scores(data).round(1)
    return data.sort_values("strike")


def analyze_options_chain(calls: pd.DataFrame, puts: pd.DataFrame, current_price: float, expiration: str) -> dict:
    call_df = annotate_chain(calls, "call", current_price, expiration)
    put_df = annotate_chain(puts, "put", current_price, expiration)

    call_volume = safe_int(call_df["volume"].sum()) if not call_df.empty else 0
    put_volume = safe_int(put_df["volume"].sum()) if not put_df.empty else 0
    call_oi = safe_int(call_df["openInterest"].sum()) if not call_df.empty else 0
    put_oi = safe_int(put_df["openInterest"].sum()) if not put_df.empty else 0
    all_options = pd.concat([call_df, put_df], ignore_index=True) if not call_df.empty or not put_df.empty else pd.DataFrame()
    avg_iv = safe_float(all_options["impliedVolatility"].replace([np.inf, -np.inf], np.nan).median()) if not all_options.empty else math.nan
    avg_liquidity = safe_float(all_options["LiquidityScore"].mean()) if not all_options.empty else 0
    avg_spread = safe_float(all_options["SpreadPct"].replace([np.inf, -np.inf], np.nan).median()) if not all_options.empty else math.nan

    options_score = 45
    if avg_liquidity >= 65:
        options_score += 20
    elif avg_liquidity >= 40:
        options_score += 10
    else:
        options_score -= 8
    if not math.isnan(avg_spread):
        if avg_spread <= 0.08:
            options_score += 12
        elif avg_spread >= 0.25:
            options_score -= 12
    if not math.isnan(avg_iv):
        if 0.22 <= avg_iv <= 0.65:
            options_score += 8
        elif avg_iv > 1.0:
            options_score -= 10
    if call_volume + put_volume > 1_000:
        options_score += 5

    return {
        "calls": call_df,
        "puts": put_df,
        "summary": {
            "expiration": expiration,
            "dte": days_to_expiration(expiration),
            "call_volume": call_volume,
            "put_volume": put_volume,
            "call_oi": call_oi,
            "put_oi": put_oi,
            "put_call_volume_ratio": put_volume / call_volume if call_volume else math.nan,
            "put_call_oi_ratio": put_oi / call_oi if call_oi else math.nan,
            "avg_iv": avg_iv,
            "avg_liquidity": avg_liquidity,
            "avg_spread_pct": avg_spread,
            "options_score": round(clamp(options_score), 1),
            "available": not all_options.empty,
        },
    }


def _pick_candidate(frame: pd.DataFrame, filters: list[pd.Series], fallback: pd.DataFrame) -> pd.Series | None:
    if frame.empty:
        return None
    mask = pd.Series(True, index=frame.index)
    for condition in filters:
        mask &= condition.reindex(frame.index, fill_value=False)
    candidates = frame[mask].copy()
    if candidates.empty:
        candidates = fallback.copy()
    if candidates.empty:
        return None
    candidates["SelectionScore"] = candidates["LiquidityScore"].fillna(0) - candidates["SpreadPct"].fillna(1) * 30
    return candidates.sort_values("SelectionScore", ascending=False).iloc[0]


def generate_call_ideas(call_df: pd.DataFrame, current_price: float, expiration: str) -> list[OptionIdea]:
    if call_df.empty:
        return []

    ideas: list[OptionIdea] = []
    conservative = _pick_candidate(
        call_df,
        [call_df["strike"] < current_price, call_df["Delta"].between(0.55, 0.85, inclusive="both")],
        call_df[call_df["strike"] < current_price].tail(8),
    )
    balanced = _pick_candidate(
        call_df,
        [call_df["strike"].between(current_price * 0.97, current_price * 1.03)],
        call_df.iloc[(call_df["strike"] - current_price).abs().argsort()].head(8),
    )
    aggressive = _pick_candidate(
        call_df,
        [call_df["strike"] > current_price, call_df["Delta"].between(0.2, 0.45, inclusive="both")],
        call_df[call_df["strike"] > current_price].head(12),
    )

    mapping = [
        ("Conservative ITM Call", conservative, "Lower extrinsic risk and higher delta for directional exposure."),
        ("Balanced ATM Call", balanced, "A balanced premium and delta profile for a clean bullish swing setup."),
        ("Aggressive OTM Call", aggressive, "Cheaper upside exposure, but the stock must move quickly."),
    ]
    for name, row, rationale in mapping:
        if row is None:
            continue
        premium = safe_float(row["Mid"])
        strike = safe_float(row["strike"])
        ideas.append(
            OptionIdea(
                name=name,
                side="Call",
                strike=strike,
                expiration=expiration,
                premium=premium,
                breakeven=safe_float(row["BreakEven"]),
                max_loss=f"${premium * 100:,.0f} per contract",
                max_reward="Theoretically uncapped above break-even",
                risk_reward="Defined loss, open-ended upside",
                confidence=round(clamp(safe_float(row["LiquidityScore"]) * 0.55 + abs(safe_float(row["Delta"], 0.4)) * 60), 1),
                rationale=rationale,
                best_case=f"Shares rally above {row['BreakEven']:.2f} before expiration.",
                worst_case="Shares stall or fall and the option loses value from direction and theta decay.",
            )
        )

    spread = build_vertical_spread(call_df, current_price, expiration, "call")
    if spread:
        ideas.append(spread)
    return ideas


def generate_put_ideas(put_df: pd.DataFrame, current_price: float, expiration: str) -> list[OptionIdea]:
    if put_df.empty:
        return []

    ideas: list[OptionIdea] = []
    conservative = _pick_candidate(
        put_df,
        [put_df["strike"] > current_price, put_df["Delta"].abs().between(0.55, 0.85, inclusive="both")],
        put_df[put_df["strike"] > current_price].head(8),
    )
    balanced = _pick_candidate(
        put_df,
        [put_df["strike"].between(current_price * 0.97, current_price * 1.03)],
        put_df.iloc[(put_df["strike"] - current_price).abs().argsort()].head(8),
    )
    aggressive = _pick_candidate(
        put_df,
        [put_df["strike"] < current_price, put_df["Delta"].abs().between(0.2, 0.45, inclusive="both")],
        put_df[put_df["strike"] < current_price].tail(12),
    )

    mapping = [
        ("Conservative ITM Put", conservative, "Higher delta bearish exposure with less dependence on a large immediate drop."),
        ("Balanced ATM Put", balanced, "Balanced downside exposure for a clean bearish swing setup."),
        ("Aggressive OTM Put", aggressive, "Lower premium bearish exposure, but the move must happen quickly."),
    ]
    for name, row, rationale in mapping:
        if row is None:
            continue
        premium = safe_float(row["Mid"])
        strike = safe_float(row["strike"])
        ideas.append(
            OptionIdea(
                name=name,
                side="Put",
                strike=strike,
                expiration=expiration,
                premium=premium,
                breakeven=safe_float(row["BreakEven"]),
                max_loss=f"${premium * 100:,.0f} per contract",
                max_reward=f"Substantial if shares fall below {row['BreakEven']:.2f}",
                risk_reward="Defined loss, downside leverage",
                confidence=round(clamp(safe_float(row["LiquidityScore"]) * 0.55 + abs(safe_float(row["Delta"], 0.4)) * 60), 1),
                rationale=rationale,
                best_case=f"Shares fall below {row['BreakEven']:.2f} before expiration.",
                worst_case="Shares hold support or rally and the option loses value from direction and theta decay.",
            )
        )

    spread = build_vertical_spread(put_df, current_price, expiration, "put")
    if spread:
        ideas.append(spread)
    return ideas


def build_vertical_spread(frame: pd.DataFrame, current_price: float, expiration: str, side: OptionSide) -> OptionIdea | None:
    if frame.empty:
        return None
    if side == "call":
        long_candidates = frame[frame["strike"].between(current_price * 0.98, current_price * 1.04)].copy()
        if long_candidates.empty:
            return None
        long_leg = long_candidates.iloc[(long_candidates["strike"] - current_price).abs().argsort()].iloc[0]
        short_candidates = frame[frame["strike"] > long_leg["strike"]].head(8)
    else:
        long_candidates = frame[frame["strike"].between(current_price * 0.96, current_price * 1.02)].copy()
        if long_candidates.empty:
            return None
        long_leg = long_candidates.iloc[(long_candidates["strike"] - current_price).abs().argsort()].iloc[0]
        short_candidates = frame[frame["strike"] < long_leg["strike"]].tail(8)
    if short_candidates.empty:
        return None

    short_leg = short_candidates.sort_values("LiquidityScore", ascending=False).iloc[0]
    debit = max(safe_float(long_leg["Mid"]) - safe_float(short_leg["Mid"]), 0)
    width = abs(safe_float(short_leg["strike"]) - safe_float(long_leg["strike"]))
    if debit <= 0 or width <= 0:
        return None
    max_profit = max(width - debit, 0)
    breakeven = safe_float(long_leg["strike"]) + debit if side == "call" else safe_float(long_leg["strike"]) - debit
    confidence = clamp((safe_float(long_leg["LiquidityScore"]) + safe_float(short_leg["LiquidityScore"])) / 2)
    label = "Bull Call Spread" if side == "call" else "Bear Put Spread"
    return OptionIdea(
        name=label,
        side="Call Spread" if side == "call" else "Put Spread",
        strike=safe_float(long_leg["strike"]),
        expiration=expiration,
        premium=debit,
        breakeven=breakeven,
        max_loss=f"${debit * 100:,.0f} per spread",
        max_reward=f"${max_profit * 100:,.0f} per spread",
        risk_reward=f"Pay {debit:.2f} to target up to {max_profit:.2f}",
        confidence=round(confidence, 1),
        rationale="Defined-risk spread improves capital efficiency and reduces premium outlay versus a naked long option.",
        best_case=f"Spread finishes fully in the money between strikes {long_leg['strike']:.2f} and {short_leg['strike']:.2f}.",
        worst_case="Directional thesis fails and the debit paid is at risk.",
    )


def generate_csp_opportunities(
    put_df: pd.DataFrame,
    current_price: float,
    support_levels: list,
    account_size: float,
    risk_tolerance: str,
) -> pd.DataFrame:
    if put_df.empty:
        return pd.DataFrame()

    nearest_support = min((safe_float(level.price) for level in support_levels), default=current_price * 0.95, key=lambda level: abs(current_price - level))
    data = put_df[(put_df["strike"] < current_price) & (put_df["Mid"] > 0)].copy()
    data = data[data["DTE"].between(1, 75)]
    if data.empty:
        return pd.DataFrame()

    data["Premium"] = data["Mid"]
    data["AnnualizedReturn"] = data.apply(lambda row: annualized_return(row["Premium"], row["strike"], safe_int(row["DTE"])), axis=1)
    data["DownsideBuffer"] = (current_price - data["strike"]) / current_price
    data["AssignmentPrice"] = data["strike"] - data["Premium"]
    data["SupportComparison"] = data["strike"] - nearest_support
    data["Collateral"] = data["strike"] * 100
    data["AccountFit"] = data["Collateral"] <= account_size
    tolerance_bonus = {"Conservative": 8, "Moderate": 4, "Aggressive": 0}.get(risk_tolerance, 4)
    data["OpportunityScore"] = (
        data["LiquidityScore"].fillna(0) * 0.35
        + data["AnnualizedReturn"].fillna(0).clip(0, 0.5) * 80
        + data["DownsideBuffer"].fillna(0).clip(0, 0.25) * 100
        + np.where(data["strike"] <= nearest_support, 18, -8)
        + tolerance_bonus
        - data["SpreadPct"].fillna(0.5).clip(0, 0.5) * 35
    )
    labels = []
    for score, account_fit in zip(data["OpportunityScore"], data["AccountFit"]):
        if not account_fit:
            labels.append("Avoid")
        elif score >= 72:
            labels.append("Great CSP")
        elif score >= 55:
            labels.append("Good CSP")
        elif score >= 40:
            labels.append("Risky CSP")
        else:
            labels.append("Avoid")
    data["SafetyRating"] = labels
    return data.sort_values("OpportunityScore", ascending=False).head(10)


def generate_covered_call_opportunities(
    call_df: pd.DataFrame,
    current_price: float,
    resistance_levels: list,
    shares_owned: int = 100,
) -> pd.DataFrame:
    if call_df.empty or shares_owned < 100:
        return pd.DataFrame()

    nearest_resistance = min((safe_float(level.price) for level in resistance_levels), default=current_price * 1.05, key=lambda level: abs(current_price - level))
    data = call_df[(call_df["strike"] > current_price) & (call_df["Mid"] > 0)].copy()
    data = data[data["DTE"].between(1, 75)]
    if data.empty:
        return pd.DataFrame()

    data["Premium"] = data["Mid"]
    data["EffectiveExitPrice"] = data["strike"] + data["Premium"]
    data["Yield"] = data["Premium"] / current_price
    data["UpsideCapped"] = data["strike"] - current_price
    data["ResistanceComparison"] = data["strike"] - nearest_resistance
    data["OpportunityScore"] = (
        data["LiquidityScore"].fillna(0) * 0.38
        + data["Yield"].fillna(0).clip(0, 0.1) * 220
        + np.where(data["strike"] >= nearest_resistance, 10, -4)
        + data["UpsideCapped"].fillna(0).clip(0, current_price * 0.15) / current_price * 70
        - data["SpreadPct"].fillna(0.5).clip(0, 0.5) * 35
    )
    return data.sort_values("OpportunityScore", ascending=False).head(10)

