from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any

import requests
from bs4 import BeautifulSoup
import yfinance as yf

from .utils import clamp, clean_text, unix_to_date


POSITIVE_TERMS = {
    "beat",
    "beats",
    "upgrade",
    "upgraded",
    "growth",
    "record",
    "surge",
    "partnership",
    "contract",
    "launch",
    "profit",
    "margin",
    "raises",
    "bullish",
    "outperform",
    "strong",
    "expansion",
    "buyback",
    "dividend",
}

NEGATIVE_TERMS = {
    "miss",
    "misses",
    "downgrade",
    "downgraded",
    "lawsuit",
    "probe",
    "investigation",
    "decline",
    "slump",
    "layoff",
    "layoffs",
    "warning",
    "weak",
    "bearish",
    "underperform",
    "debt",
    "fraud",
    "recall",
    "guidance cut",
    "regulatory",
}

HYPE_TERMS = {"ai", "artificial intelligence", "meme", "short squeeze", "crypto", "quantum", "mania"}
EARNINGS_TERMS = {"earnings", "eps", "revenue", "guidance", "quarter", "results"}
MACRO_TERMS = {"fed", "rates", "inflation", "tariff", "recession", "yield", "macro"}


@dataclass
class SentimentAnalysis:
    score: float
    label: str
    summary: str
    catalysts: list[str]
    risks: list[str]
    news_items: list[dict[str, Any]]
    hype_risk: bool


def _parse_yfinance_news(raw_item: dict[str, Any]) -> dict[str, Any] | None:
    content = raw_item.get("content") if isinstance(raw_item, dict) else None
    if isinstance(content, dict):
        title = clean_text(content.get("title"))
        publisher = clean_text((content.get("provider") or {}).get("displayName"))
        published = clean_text(content.get("pubDate"))
        url = ((content.get("clickThroughUrl") or {}).get("url") or (content.get("canonicalUrl") or {}).get("url") or "")
        summary = clean_text(content.get("summary") or content.get("description"))
    else:
        title = clean_text(raw_item.get("title"))
        publisher = clean_text(raw_item.get("publisher"))
        published = unix_to_date(raw_item.get("providerPublishTime"))
        url = raw_item.get("link") or ""
        summary = clean_text(raw_item.get("summary"))
    if not title:
        return None
    return {"Title": title, "Publisher": publisher or "Yahoo Finance", "Published": published, "URL": url, "Summary": summary}


def fetch_news(ticker: str, max_items: int = 12) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    try:
        raw_news = yf.Ticker(ticker).news or []
        for raw_item in raw_news:
            parsed = _parse_yfinance_news(raw_item)
            if parsed:
                items.append(parsed)
    except Exception:
        items = []

    if items:
        return items[:max_items]

    url = f"https://feeds.finance.yahoo.com/rss/2.0/headline?s={ticker}&region=US&lang=en-US"
    try:
        response = requests.get(url, timeout=8, headers={"User-Agent": "TradeScopeAI/1.0"})
        response.raise_for_status()
        soup = BeautifulSoup(response.text, "xml")
        for item in soup.find_all("item")[:max_items]:
            items.append(
                {
                    "Title": clean_text(item.title.text if item.title else ""),
                    "Publisher": "Yahoo Finance RSS",
                    "Published": clean_text(item.pubDate.text if item.pubDate else datetime.utcnow().strftime("%Y-%m-%d")),
                    "URL": clean_text(item.link.text if item.link else ""),
                    "Summary": clean_text(item.description.text if item.description else ""),
                }
            )
    except Exception:
        return []
    return items[:max_items]


def analyze_sentiment(news_items: list[dict[str, Any]]) -> SentimentAnalysis:
    if not news_items:
        return SentimentAnalysis(
            score=50,
            label="Neutral",
            summary="No recent public headlines were available, so sentiment is treated as neutral.",
            catalysts=[],
            risks=["Headline coverage unavailable or limited."],
            news_items=[],
            hype_risk=False,
        )

    score = 50
    catalysts: list[str] = []
    risks: list[str] = []
    hype_hits = 0
    earnings_hits = 0
    macro_hits = 0

    for item in news_items:
        text = f"{item.get('Title', '')} {item.get('Summary', '')}".lower()
        positive_hits = sum(1 for term in POSITIVE_TERMS if term in text)
        negative_hits = sum(1 for term in NEGATIVE_TERMS if term in text)
        hype = sum(1 for term in HYPE_TERMS if term in text)
        earnings = sum(1 for term in EARNINGS_TERMS if term in text)
        macro = sum(1 for term in MACRO_TERMS if term in text)

        score += positive_hits * 3.5
        score -= negative_hits * 4.0
        hype_hits += hype
        earnings_hits += earnings
        macro_hits += macro

        title = item.get("Title", "")
        if positive_hits > negative_hits and title:
            catalysts.append(title)
        elif negative_hits > positive_hits and title:
            risks.append(title)

    hype_risk = hype_hits >= 3 and score >= 58
    if hype_risk:
        score -= 5
    if earnings_hits:
        catalysts.append("Recent coverage is focused on earnings, guidance, or revenue.")
    if macro_hits:
        risks.append("Macro-sensitive headlines mention rates, inflation, tariffs, yields, or recession risk.")

    score = round(clamp(score), 1)
    if hype_risk:
        label = "Hype Risk"
    elif score >= 60:
        label = "Bullish"
    elif score <= 42:
        label = "Bearish"
    else:
        label = "Neutral"

    catalysts = list(dict.fromkeys(catalysts))[:5]
    risks = list(dict.fromkeys(risks))[:5]
    summary = f"Headline sentiment screens as {label.lower()} with a {score:.0f}/100 score."
    if catalysts:
        summary += f" Main catalyst: {catalysts[0]}"
    if risks:
        summary += f" Key risk: {risks[0]}"

    return SentimentAnalysis(
        score=score,
        label=label,
        summary=summary,
        catalysts=catalysts,
        risks=risks,
        news_items=news_items,
        hype_risk=hype_risk,
    )

