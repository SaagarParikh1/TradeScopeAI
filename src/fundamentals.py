from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from .utils import clamp, first_valid, pct, safe_float


@dataclass
class FundamentalAnalysis:
    score: float
    valuation_label: str
    quality_label: str
    metrics: dict[str, Any]
    positives: list[str]
    concerns: list[str]


def _valuation_label(pe: float, forward_pe: float, peg: float) -> str:
    valuation_points = []
    for value in (pe, forward_pe):
        if not math.isnan(value):
            valuation_points.append(value)
    avg_pe = sum(valuation_points) / len(valuation_points) if valuation_points else math.nan

    if not math.isnan(avg_pe) and avg_pe < 16 and (math.isnan(peg) or peg < 1.4):
        return "Cheap"
    if not math.isnan(avg_pe) and avg_pe <= 32 and (math.isnan(peg) or peg <= 2.5):
        return "Fair"
    if (not math.isnan(avg_pe) and avg_pe > 70) or (not math.isnan(peg) and peg > 4):
        return "Extremely Expensive"
    return "Expensive"


def analyze_fundamentals(info: dict[str, Any]) -> FundamentalAnalysis:
    revenue_growth = safe_float(info.get("revenueGrowth"))
    earnings_growth = safe_float(first_valid(info.get("earningsGrowth"), info.get("earningsQuarterlyGrowth")))
    profit_margins = safe_float(info.get("profitMargins"))
    operating_margins = safe_float(info.get("operatingMargins"))
    pe = safe_float(info.get("trailingPE"))
    forward_pe = safe_float(info.get("forwardPE"))
    peg = safe_float(info.get("pegRatio"))
    debt_to_equity = safe_float(info.get("debtToEquity"))
    roe = safe_float(info.get("returnOnEquity"))
    free_cash_flow = safe_float(info.get("freeCashflow"))
    eps_growth = earnings_growth
    institutional_ownership = safe_float(info.get("heldPercentInstitutions"))
    dividend_yield = safe_float(info.get("dividendYield"))
    gross_margins = safe_float(info.get("grossMargins"))

    score = 50
    positives: list[str] = []
    concerns: list[str] = []

    if revenue_growth > 0.15:
        score += 12
        positives.append(f"Revenue growth is strong at {pct(revenue_growth)}.")
    elif revenue_growth > 0:
        score += 6
        positives.append(f"Revenue growth is positive at {pct(revenue_growth)}.")
    elif not math.isnan(revenue_growth):
        score -= 10
        concerns.append(f"Revenue growth is negative at {pct(revenue_growth)}.")

    if earnings_growth > 0.15:
        score += 12
        positives.append(f"Earnings growth is strong at {pct(earnings_growth)}.")
    elif earnings_growth > 0:
        score += 5
        positives.append(f"Earnings growth is positive at {pct(earnings_growth)}.")
    elif not math.isnan(earnings_growth):
        score -= 12
        concerns.append(f"Earnings growth is negative at {pct(earnings_growth)}.")

    if profit_margins > 0.18:
        score += 10
        positives.append(f"Profit margins are healthy at {pct(profit_margins)}.")
    elif profit_margins > 0.04:
        score += 4
    elif not math.isnan(profit_margins):
        score -= 8
        concerns.append("Profit margins are thin.")

    if free_cash_flow > 0:
        score += 8
        positives.append("Free cash flow is positive.")
    elif not math.isnan(free_cash_flow):
        score -= 10
        concerns.append("Free cash flow is negative.")

    if roe > 0.18:
        score += 8
        positives.append(f"ROE is strong at {pct(roe)}.")
    elif roe > 0:
        score += 3
    elif not math.isnan(roe):
        score -= 7
        concerns.append("ROE is negative.")

    if debt_to_equity > 200:
        score -= 10
        concerns.append("Debt/equity is high.")
    elif debt_to_equity < 80 or math.isnan(debt_to_equity):
        score += 4

    valuation = _valuation_label(pe, forward_pe, peg)
    if valuation == "Cheap":
        score += 8
        positives.append("Valuation screens as cheap relative to available metrics.")
    elif valuation == "Fair":
        score += 3
    elif valuation == "Extremely Expensive":
        if revenue_growth > 0.25 and earnings_growth > 0.2:
            concerns.append("Valuation is very high, but growth partly supports the premium.")
            score -= 5
        else:
            score -= 14
            concerns.append("Valuation appears extremely expensive without enough growth support.")
    else:
        score -= 6
        concerns.append("Valuation appears expensive.")

    quality_score = 0
    quality_score += 1 if profit_margins > 0.1 else 0
    quality_score += 1 if free_cash_flow > 0 else 0
    quality_score += 1 if roe > 0.12 else 0
    quality_score += 1 if revenue_growth > 0 else 0
    quality_score += 1 if math.isnan(debt_to_equity) or debt_to_equity < 120 else 0
    quality_label = "Strong" if quality_score >= 4 else "Average" if quality_score >= 2 else "Weak"

    metrics = {
        "Revenue Growth": revenue_growth,
        "Earnings Growth": earnings_growth,
        "Profit Margins": profit_margins,
        "Operating Margins": operating_margins,
        "PE Ratio": pe,
        "Forward PE": forward_pe,
        "PEG Ratio": peg,
        "Debt/Equity": debt_to_equity,
        "ROE": roe,
        "Free Cash Flow": free_cash_flow,
        "EPS Growth": eps_growth,
        "Institutional Ownership": institutional_ownership,
        "Dividend Yield": dividend_yield,
        "Gross Margins": gross_margins,
    }

    return FundamentalAnalysis(
        score=round(clamp(score), 1),
        valuation_label=valuation,
        quality_label=quality_label,
        metrics=metrics,
        positives=positives,
        concerns=concerns,
    )

