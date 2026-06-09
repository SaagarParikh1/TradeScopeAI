from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .utils import clamp


@dataclass
class CompositeScore:
    final_score: float
    rating: str
    confidence: float
    components: dict[str, float]
    explanation: str


def rating_from_score(score: float) -> str:
    if score >= 80:
        return "Strong Buy"
    if score >= 65:
        return "Buy"
    if score >= 50:
        return "Hold"
    if score >= 35:
        return "Sell"
    return "Avoid"


def build_composite_score(
    technical_score: float,
    fundamental_score: float,
    options_score: float,
    sentiment_score: float,
    risk_quality_score: float,
    data_completeness: float,
) -> CompositeScore:
    components = {
        "Technicals": round(clamp(technical_score), 1),
        "Fundamentals": round(clamp(fundamental_score), 1),
        "Options": round(clamp(options_score), 1),
        "News Sentiment": round(clamp(sentiment_score), 1),
        "Risk Adjustment": round(clamp(risk_quality_score), 1),
    }
    final = (
        components["Technicals"] * 0.35
        + components["Fundamentals"] * 0.30
        + components["Options"] * 0.20
        + components["News Sentiment"] * 0.10
        + components["Risk Adjustment"] * 0.05
    )
    final = round(clamp(final), 1)
    rating = rating_from_score(final)

    values = np.array(list(components.values()), dtype=float)
    agreement = 100 - min(float(np.nanstd(values)) * 1.8, 45)
    decisiveness = min(abs(final - 50) * 1.35, 35)
    confidence = round(clamp(data_completeness * 0.38 + agreement * 0.37 + decisiveness + 10), 1)

    explanation = (
        f"{rating} rating because technicals contribute {components['Technicals']:.0f}/100, "
        f"fundamentals contribute {components['Fundamentals']:.0f}/100, options attractiveness contributes "
        f"{components['Options']:.0f}/100, sentiment contributes {components['News Sentiment']:.0f}/100, "
        f"and the risk engine contributes {components['Risk Adjustment']:.0f}/100."
    )
    return CompositeScore(final_score=final, rating=rating, confidence=confidence, components=components, explanation=explanation)

