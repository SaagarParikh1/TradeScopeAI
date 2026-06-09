from __future__ import annotations

import math
from html import escape
from pathlib import Path

import pandas as pd
import streamlit as st

from src.ai_reasoning import generate_chart_explanation, generate_final_report, generate_market_summary
from src.fundamentals import analyze_fundamentals
from src.market_data import (
    build_quote_snapshot,
    fetch_company_info,
    fetch_fast_info,
    fetch_option_chain,
    fetch_option_expirations,
    fetch_price_history,
    resolve_ticker_query,
)
from src.news_sentiment import analyze_sentiment, fetch_news
from src.options_analysis import (
    generate_call_ideas,
    generate_covered_call_opportunities,
    generate_csp_opportunities,
    generate_put_ideas,
    analyze_options_chain,
)
from src.position_simulator import build_share_planner
from src.risk_engine import assess_risk
from src.scoring_model import build_composite_score
from src.strategy_engine import build_strategy_plan
from src.support_resistance import detect_support_resistance, levels_to_frame
from src.technicals import build_technical_analysis, calculate_indicators
from src.utils import (
    TIMEFRAME_PERIODS,
    css_class_for_delta,
    format_currency,
    format_large_number,
    format_number,
    normalize_ticker,
    pct,
    rating_color,
    safe_float,
    score_color,
)
from src.visualizations import make_component_radar, make_price_chart, make_score_bar


st.set_page_config(
    page_title="TradeScope AI",
    page_icon="TS",
    layout="wide",
    initial_sidebar_state="collapsed",
)


ASSET_DIR = Path(__file__).parent / "assets"


def load_css() -> None:
    css_path = ASSET_DIR / "tradescope.css"
    if css_path.exists():
        st.markdown(f"<style>{css_path.read_text()}</style>", unsafe_allow_html=True)


@st.cache_data(ttl=900, show_spinner=False)
def resolve_search_context(query: str) -> dict:
    return resolve_ticker_query(query)


@st.cache_data(ttl=900, show_spinner=False)
def load_price_context(ticker: str, period: str) -> tuple[pd.DataFrame, dict, dict]:
    history = fetch_price_history(ticker, period=period)
    fast_info = fetch_fast_info(ticker)
    snapshot = build_quote_snapshot(ticker, history, fast_info)
    return history, fast_info, snapshot


@st.cache_data(ttl=3600, show_spinner=False)
def load_company_context(ticker: str) -> dict:
    return fetch_company_info(ticker)


@st.cache_data(ttl=1800, show_spinner=False)
def load_news_context(ticker: str) -> list[dict]:
    return fetch_news(ticker)


@st.cache_data(ttl=1800, show_spinner=False)
def load_expiration_context(ticker: str) -> list[str]:
    return fetch_option_expirations(ticker)


@st.cache_data(ttl=1800, show_spinner=False)
def load_options_context(ticker: str, expiration: str, current_price: float) -> dict:
    calls, puts = fetch_option_chain(ticker, expiration)
    return analyze_options_chain(calls, puts, current_price, expiration)


def badge(text: str, color: str) -> str:
    safe_text = escape(str(text))
    safe_color = escape(str(color))
    return (
        f"<span class='badge' style='border-color:{safe_color}66;background:{safe_color}1f;color:{safe_color};'>"
        f"{safe_text}</span>"
    )


def render_html(html: str) -> None:
    if hasattr(st, "html"):
        st.html(html)
    else:
        st.markdown(html, unsafe_allow_html=True)


def metric_card(label: str, value: str, note: str = "", delta: float | None = None) -> None:
    delta_html = ""
    if delta is not None and not math.isnan(delta):
        delta_html = f"<div class='metric-note {css_class_for_delta(delta)}'>{pct(delta, signed=True)}</div>"
    elif note:
        delta_html = f"<div class='metric-note'>{note}</div>"
    st.markdown(
        f"""
        <div class="metric-card">
          <div class="metric-label">{label}</div>
          <div class="metric-value">{value}</div>
          {delta_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_title(title: str) -> None:
    st.markdown(f"<div class='section-title'>{title}</div>", unsafe_allow_html=True)


def render_ai_panel(text: str) -> None:
    st.markdown(f"<div class='ai-panel'>{text}</div>", unsafe_allow_html=True)


def render_warning_panel(warnings: list[str]) -> None:
    if not warnings:
        st.success("No major warnings detected by the risk engine.")
        return
    items = "".join(f"<li>{warning}</li>" for warning in warnings)
    st.markdown(f"<div class='warning-panel'><ul>{items}</ul></div>", unsafe_allow_html=True)


def format_metric_value(metric: str, value: float) -> str:
    if metric in {
        "Revenue Growth",
        "Earnings Growth",
        "Profit Margins",
        "Operating Margins",
        "ROE",
        "EPS Growth",
        "Institutional Ownership",
        "Dividend Yield",
        "Gross Margins",
    }:
        return pct(value)
    if metric == "Free Cash Flow":
        return format_currency(value, compact=True)
    if metric == "Debt/Equity":
        return format_number(value, 1)
    return format_number(value, 2)


def option_table(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return frame
    columns = [
        "contractSymbol",
        "strike",
        "bid",
        "ask",
        "Mid",
        "SpreadPct",
        "volume",
        "openInterest",
        "impliedVolatility",
        "Delta",
        "Gamma",
        "Theta",
        "Vega",
        "BreakEven",
        "LiquidityScore",
        "Moneyness",
    ]
    available = [column for column in columns if column in frame.columns]
    table = frame[available].copy()
    table = table.rename(
        columns={
            "contractSymbol": "Contract",
            "strike": "Strike",
            "bid": "Bid",
            "ask": "Ask",
            "volume": "Volume",
            "openInterest": "Open Interest",
            "impliedVolatility": "IV",
            "SpreadPct": "Spread %",
            "BreakEven": "Break-even",
            "LiquidityScore": "Liquidity",
        }
    )
    for column in table.select_dtypes(include=["number"]).columns:
        table[column] = table[column].round(4)
    if "IV" in table:
        table["IV"] = (table["IV"] * 100).round(2)
    if "Spread %" in table:
        table["Spread %"] = (table["Spread %"] * 100).round(2)
    return table


def ideas_to_frame(ideas: list) -> pd.DataFrame:
    rows = []
    for idea in ideas:
        rows.append(
            {
                "Idea": idea.name,
                "Side": idea.side,
                "Strike": idea.strike,
                "Expiration": idea.expiration,
                "Premium": idea.premium,
                "Break-even": idea.breakeven,
                "Max Loss": idea.max_loss,
                "Max Reward": idea.max_reward,
                "Confidence": idea.confidence,
                "Why Selected": idea.rationale,
                "Best Scenario": idea.best_case,
                "Worst Scenario": idea.worst_case,
            }
        )
    return pd.DataFrame(rows)


def csp_table(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return frame
    table = frame[
        [
            "strike",
            "DTE",
            "Premium",
            "AnnualizedReturn",
            "DownsideBuffer",
            "AssignmentPrice",
            "SupportComparison",
            "LiquidityScore",
            "SafetyRating",
        ]
    ].copy()
    table = table.rename(
        columns={
            "strike": "Strike",
            "AnnualizedReturn": "Annualized Return",
            "DownsideBuffer": "Downside Buffer",
            "AssignmentPrice": "Assignment Price",
            "SupportComparison": "Strike vs Support",
            "LiquidityScore": "Liquidity",
            "SafetyRating": "Safety Rating",
        }
    )
    for column in ["Annualized Return", "Downside Buffer"]:
        table[column] = (table[column] * 100).round(2)
    for column in ["Strike", "Premium", "Assignment Price", "Strike vs Support", "Liquidity"]:
        table[column] = table[column].round(2)
    return table


def covered_call_table(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return frame
    table = frame[
        [
            "strike",
            "DTE",
            "Premium",
            "EffectiveExitPrice",
            "Yield",
            "UpsideCapped",
            "ResistanceComparison",
            "LiquidityScore",
        ]
    ].copy()
    table = table.rename(
        columns={
            "strike": "Strike",
            "EffectiveExitPrice": "Effective Exit Price",
            "Yield": "Yield",
            "UpsideCapped": "Upside Capped",
            "ResistanceComparison": "Strike vs Resistance",
            "LiquidityScore": "Liquidity",
        }
    )
    table["Yield"] = (table["Yield"] * 100).round(2)
    for column in ["Strike", "Premium", "Effective Exit Price", "Upside Capped", "Strike vs Resistance", "Liquidity"]:
        table[column] = table[column].round(2)
    return table


def planner_table(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return frame
    table = frame.copy()
    table["Price"] = table["Price"].apply(format_currency)
    table["P/L"] = table["P/L"].apply(format_currency)
    table["P/L %"] = table["P/L %"].apply(lambda value: pct(value, signed=True) if not math.isnan(safe_float(value)) else "N/A")
    return table


def data_completeness(history: pd.DataFrame, fundamentals, options_summary: dict, sentiment) -> float:
    score = 0
    if not history.empty and len(history) >= 30:
        score += 30
    usable_fundamentals = sum(1 for value in fundamentals.metrics.values() if not math.isnan(safe_float(value)))
    score += min(25, usable_fundamentals / max(len(fundamentals.metrics), 1) * 25)
    if options_summary.get("available"):
        score += 20
    if sentiment.news_items:
        score += 15
    score += 10
    return min(score, 100)


def render_strategy_panels(strategy) -> None:
    col1, col2 = st.columns(2)
    with col1:
        st.markdown(
            f"""
            <div class="strategy-panel">
              <div class="metric-label">Best Stock Strategy</div>
              <div class="metric-value" style="font-size:1rem;">{strategy.best_stock_strategy}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            f"""
            <div class="strategy-panel">
              <div class="metric-label">Best Options Strategy</div>
              <div class="metric-value" style="font-size:1rem;">{strategy.best_options_strategy}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


load_css()

st.markdown(
    """
    <div class="identity-shell">
      <div class="logo-cluster">
        <div class="logo-mark">TS</div>
        <div>
          <div class="brand-title"><span>TradeScope</span><em>AI</em></div>
          <div class="brand-subtitle">Stock & Options Intelligence Dashboard</div>
        </div>
      </div>
      <div class="identity-note">Analytics only. No automated trading. No guaranteed profits.</div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown("<div class='control-kicker'>Command Deck</div>", unsafe_allow_html=True)
with st.form("analysis_controls", clear_on_submit=False, border=False):
    search_query = st.text_input(
        "Search ticker or company",
        value="NVDA",
        help="Enter a ticker or company name, such as AAPL, Apple, NVIDIA, Tesla, Bank of America, or Meta Platforms.",
        key="ticker_input",
    )

    action_cols = st.columns([1.1, 0.9, 1.0])
    data_mode = action_cols[0].selectbox(
        "Data mode",
        ["Fast scan", "Full intelligence"],
        help="Fast scan loads price and technicals first. Full intelligence also pulls slower fundamentals, news, and options chains.",
        key="data_mode_select",
    )
    chart_detail = action_cols[1].selectbox("Chart detail", ["Clean", "Full"], key="chart_detail_select")
    action_cols[2].markdown("<div class='analyze-button-spacer compact'></div>", unsafe_allow_html=True)
    action_cols[2].form_submit_button("Analyze", type="primary", width="stretch")

    with st.expander("Analysis Settings", expanded=False):
        control_cols = st.columns([0.8, 0.8, 1.05, 0.9, 1.05])
        timeframe = control_cols[0].selectbox("Timeframe", list(TIMEFRAME_PERIODS.keys()), index=3, key="timeframe_select")
        chart_type = control_cols[1].selectbox("Chart", ["Candlestick", "Line"], key="chart_type_select")
        trading_style = control_cols[2].selectbox(
            "Style",
            ["Swing Trader", "Long-Term Investor", "Options Seller", "Momentum Trader"],
            key="trading_style_select",
        )
        risk_tolerance = control_cols[3].selectbox(
            "Risk",
            ["Conservative", "Moderate", "Aggressive"],
            index=1,
            key="risk_tolerance_select",
        )
        preferred_strategy = control_cols[4].selectbox(
            "Strategy",
            ["Shares", "Calls", "Puts", "Spreads", "Cash-Secured Puts", "Covered Calls"],
            key="preferred_strategy_select",
        )

        position_cols = st.columns([1.0, 1.0, 1.0])
        account_size = position_cols[0].number_input(
            "Account size",
            min_value=1_000.0,
            max_value=10_000_000.0,
            value=25_000.0,
            step=1_000.0,
            key="account_size_input",
        )
        max_risk_per_trade = position_cols[1].slider(
            "Max risk",
            min_value=0.25,
            max_value=10.0,
            value=2.0,
            step=0.25,
            format="%.2f%%",
            key="max_risk_slider",
        )
        shares_owned = position_cols[2].number_input(
            "Shares owned",
            min_value=0,
            max_value=1_000_000,
            value=100,
            step=100,
            help="Used for covered-call analysis.",
            key="shares_owned_input",
        )

    st.markdown(
        "<div class='inline-risk-note command-note'>Analyze applies the current settings in one run, avoiding unnecessary market-data pulls while you adjust inputs.</div>",
        unsafe_allow_html=True,
    )

if not search_query.strip():
    st.error("Enter a ticker or company name to begin.")
    st.stop()

resolution = resolve_search_context(search_query)
ticker = normalize_ticker(resolution.get("symbol", search_query))
resolved_name = str(resolution.get("name") or ticker)
resolved_quote = resolution.get("quote", {}) or {}

period = TIMEFRAME_PERIODS[timeframe]
full_intelligence = data_mode == "Full intelligence"

with st.spinner(f"Loading fast price scan for {ticker}..."):
    history, fast_info, snapshot = load_price_context(ticker, period)

fast_info = dict(fast_info)
if resolved_name and resolved_name != ticker:
    fast_info["longName"] = resolved_name
    fast_info["shortName"] = resolved_name
if resolved_quote:
    fast_info["sector"] = resolved_quote.get("sector") or resolved_quote.get("sectorDisp") or fast_info.get("sector")
    fast_info["industry"] = resolved_quote.get("industry") or resolved_quote.get("industryDisp") or fast_info.get("industry")
    fast_info["exchange"] = resolved_quote.get("exchange") or fast_info.get("exchange")
    snapshot = build_quote_snapshot(ticker, history, fast_info)

if history.empty or not snapshot.get("valid"):
    st.error(f"No price history was returned for `{search_query}`. Resolved symbol: `{ticker}`. Try another ticker, company name, or timeframe.")
    st.stop()

indicator_data = calculate_indicators(history)
technicals = build_technical_analysis(indicator_data)
support_resistance = detect_support_resistance(
    indicator_data,
    safe_float(snapshot.get("current_price")),
    safe_float(technicals.latest.get("ATR14")) if technicals.latest else None,
)

info = dict(fast_info)
if full_intelligence:
    with st.spinner("Loading fundamentals, profile data, news, and options..."):
        company_info = load_company_context(ticker)
        info.update(company_info)
        snapshot = build_quote_snapshot(ticker, history, info)
        news_items = load_news_context(ticker)
        sentiment = analyze_sentiment(news_items)
        expirations = load_expiration_context(ticker)
else:
    fundamentals_notice = (
        "Fast scan mode is using price and technical data only. Switch Data mode to Full intelligence for "
        "fundamentals, news sentiment, and options chains."
    )
    news_items = []
    sentiment = analyze_sentiment([])
    expirations = []

fundamentals = analyze_fundamentals(info if full_intelligence else {})

if expirations:
    preferred_index = min(2, len(expirations) - 1)
    expiry_cols = st.columns([1.2, 3.8])
    selected_expiration = expiry_cols[0].selectbox("Options expiration", expirations, index=preferred_index, key="expiration_select")
    expiry_cols[1].markdown(
        "<div class='inline-risk-note expiry-note'>Expiration controls are integrated here because they refresh after the selected ticker resolves.</div>",
        unsafe_allow_html=True,
    )
else:
    selected_expiration = ""
    if full_intelligence:
        st.info("No listed options expirations were returned.")

if selected_expiration:
    options_context = load_options_context(ticker, selected_expiration, safe_float(snapshot.get("current_price")))
else:
    options_context = {
        "calls": pd.DataFrame(),
        "puts": pd.DataFrame(),
        "summary": {"available": False, "options_score": 40, "expiration": "N/A", "dte": 0},
    }

calls = options_context["calls"]
puts = options_context["puts"]
options_summary = options_context["summary"]
call_ideas = generate_call_ideas(calls, safe_float(snapshot.get("current_price")), selected_expiration) if not calls.empty else []
put_ideas = generate_put_ideas(puts, safe_float(snapshot.get("current_price")), selected_expiration) if not puts.empty else []
csp_opportunities = generate_csp_opportunities(
    puts,
    safe_float(snapshot.get("current_price")),
    support_resistance.get("supports", []),
    account_size,
    risk_tolerance,
)
covered_call_opportunities = generate_covered_call_opportunities(
    calls,
    safe_float(snapshot.get("current_price")),
    support_resistance.get("resistances", []),
    shares_owned=shares_owned,
)
risk_report = assess_risk(
    ticker,
    snapshot,
    technicals,
    fundamentals,
    sentiment,
    options_summary,
    support_resistance,
    account_size,
    max_risk_per_trade,
)
composite = build_composite_score(
    technicals.score,
    fundamentals.score,
    options_summary.get("options_score", 40),
    sentiment.score,
    risk_report.risk_quality_score,
    data_completeness(history, fundamentals, options_summary, sentiment),
)
strategy = build_strategy_plan(
    ticker,
    composite.rating,
    risk_tolerance,
    trading_style,
    preferred_strategy,
    technicals,
    fundamentals,
    sentiment,
    support_resistance,
    call_ideas,
    put_ideas,
    csp_opportunities,
    covered_call_opportunities,
)

company_label = str(snapshot.get("long_name", ticker) or ticker)
show_ticker_suffix = company_label.upper() != ticker
ticker_suffix = f" <span>{ticker}</span>" if show_ticker_suffix else ""
sector = str(snapshot.get("sector", "N/A") or "N/A")
industry = str(snapshot.get("industry", "N/A") or "N/A")
profile_line = f"{sector} / {industry}" if sector != "N/A" or industry != "N/A" else "Fast scan profile pending"
searched_text = str(resolution.get("query") or search_query).strip()
resolution_line = ""
if searched_text and searched_text.upper() != ticker:
    resolution_line = f"<div class='resolution-line'>Matched {escape(searched_text)} to {ticker}</div>"

render_html(
    f"""
    <div class="market-brief">
      <div class="market-brief-main">
        <div class="snapshot-title">{escape(company_label)}{ticker_suffix}</div>
        <div class="brand-subtitle">{escape(profile_line)}</div>
        {resolution_line}
        <div class="brief-badges">
          {badge(composite.rating, rating_color(composite.rating))}
          {badge(f"{composite.confidence:.0f}% Confidence", score_color(composite.confidence))}
          {badge(f"{technicals.trend}", score_color(technicals.score))}
        </div>
      </div>
      <div class="market-brief-price">
        <div class="metric-label">Current Price</div>
        <div class="brief-price">{format_currency(snapshot.get("current_price"))}</div>
        <div class="metric-note {css_class_for_delta(snapshot.get("daily_change_pct"))}">{pct(snapshot.get("daily_change_pct"), signed=True)}</div>
      </div>
      <div class="brief-stat">
        <div class="metric-label">Volume</div>
        <div class="brief-stat-value">{format_large_number(snapshot.get("volume"))}</div>
        <div class="metric-note">Rel Vol {format_number(snapshot.get("relative_volume"))}x</div>
      </div>
      <div class="brief-stat">
        <div class="metric-label">Mode</div>
        <div class="brief-stat-value">{escape(data_mode)}</div>
        <div class="metric-note">{timeframe} / {chart_detail}</div>
      </div>
    </div>
    """
)

with st.expander("Key Metrics", expanded=False):
    summary_cols = st.columns(5)
    with summary_cols[0]:
        metric_card("Market Cap", format_currency(snapshot.get("market_cap"), compact=True), snapshot.get("exchange", ""))
    with summary_cols[1]:
        metric_card("Beta", format_number(snapshot.get("beta")), f"{snapshot.get('sector', 'N/A')}")
    with summary_cols[2]:
        high_low = f"{format_currency(snapshot.get('fifty_two_week_low'))} / {format_currency(snapshot.get('fifty_two_week_high'))}"
        metric_card("52-Week Low / High", high_low)
    with summary_cols[3]:
        metric_card("Technical Score", f"{technicals.score:.0f}/100", technicals.trend)
    with summary_cols[4]:
        metric_card("Risk Level", risk_report.risk_level, f"{risk_report.risk_quality_score:.0f}/100 quality")

    score_cols = st.columns(4)
    with score_cols[0]:
        metric_card("Fundamental Score", f"{fundamentals.score:.0f}/100", f"{fundamentals.quality_label} quality")
    with score_cols[1]:
        metric_card("Options Score", f"{options_summary.get('options_score', 0):.0f}/100", f"{options_summary.get('dte', 0)} DTE")
    with score_cols[2]:
        metric_card("Sentiment Score", f"{sentiment.score:.0f}/100", sentiment.label)
    with score_cols[3]:
        metric_card("Account Risk", format_currency(account_size * (max_risk_per_trade / 100)), f"{max_risk_per_trade:.2f}% max")

render_section_title("Price Workspace")
st.plotly_chart(
    make_price_chart(indicator_data, ticker, chart_type, support_resistance, chart_detail),
    width="stretch",
    key="primary_chart_workspace",
)

render_section_title("Position Planner")
planner_input_cols = st.columns([1.1, 1.0, 1.0, 1.0, 1.0])
entry_price_input = planner_input_cols[0].number_input(
    "Entry/current price",
    min_value=0.01,
    value=float(max(safe_float(snapshot.get("current_price"), 1), 0.01)),
    step=0.01,
    key=f"planner_entry_price_{ticker}",
)
shares_to_buy = planner_input_cols[1].number_input(
    "Shares to buy",
    min_value=0,
    max_value=10_000_000,
    value=int(shares_owned or 100),
    step=1,
    key=f"planner_share_count_{ticker}",
)
share_plan = build_share_planner(
    entry_price_input,
    shares_to_buy,
    safe_float(snapshot.get("current_price")),
    safe_float(support_resistance.get("stop_loss")),
    safe_float(support_resistance.get("take_profit")),
    support_resistance.get("supports", []),
    support_resistance.get("resistances", []),
)
with planner_input_cols[2]:
    metric_card("Estimated Cost", format_currency(share_plan["notional"]))
with planner_input_cols[3]:
    metric_card("Stop Risk", format_currency(share_plan["stop_risk"]))
with planner_input_cols[4]:
    metric_card("Target Reward", format_currency(share_plan["target_reward"]), f"R/R {format_number(share_plan['reward_risk'])}")

forecast_cols = st.columns([0.38, 0.62])
with forecast_cols[0]:
    live_note = pct(share_plan["live_pl_pct"], signed=True) if not math.isnan(safe_float(share_plan["live_pl_pct"])) else "N/A"
    metric_card("Live P/L vs Entry", format_currency(share_plan["live_pl"]), live_note)
    st.markdown(
        "<div class='small-muted'>Scenario math is educational decision support only and assumes share positions without fees, slippage, tax impact, or margin effects.</div>",
        unsafe_allow_html=True,
    )
with forecast_cols[1]:
    st.dataframe(planner_table(share_plan["scenario_frame"]), width="stretch", hide_index=True)

if not full_intelligence:
    st.info(fundamentals_notice)

render_section_title("AI Market Summary")
render_ai_panel(generate_market_summary(ticker, technicals, fundamentals, sentiment, composite))

tab_names = [
    "Overview",
    "Chart Analysis",
    "Technicals",
    "Fundamentals",
    "Options Flow",
    "Call Opportunities",
    "Put Opportunities",
    "Cash-Secured Puts",
    "Covered Calls",
    "News & Sentiment",
    "Risk Report",
    "AI Trading Intelligence Report",
]
render_section_title("Analysis Workspace")
report_section = st.selectbox("Report section", tab_names, key="report_section_select")

if report_section == "Overview":
    col1, col2 = st.columns([0.42, 0.58])
    with col1:
        render_section_title("Composite Model")
        st.plotly_chart(make_component_radar(composite.components, composite.rating), width="stretch", key="component_radar")
    with col2:
        render_section_title("Why This Rating")
        render_ai_panel(composite.explanation)
        render_section_title("Strategy Snapshot")
        render_strategy_panels(strategy)
    render_section_title("Support & Resistance Rankings")
    s_col, r_col = st.columns(2)
    with s_col:
        st.caption("Strongest nearby support levels")
        st.dataframe(levels_to_frame(support_resistance.get("supports", [])), width="stretch", hide_index=True)
    with r_col:
        st.caption("Strongest nearby resistance levels")
        st.dataframe(levels_to_frame(support_resistance.get("resistances", [])), width="stretch", hide_index=True)

if report_section == "Chart Analysis":
    render_section_title("Chart Intelligence")
    render_ai_panel(generate_chart_explanation(ticker, indicator_data, support_resistance, technicals, options_summary))
    levels_col1, levels_col2, levels_col3 = st.columns(3)
    entry_low, entry_high = support_resistance.get("entry_zone", (math.nan, math.nan))
    with levels_col1:
        metric_card("Entry Zone", f"{format_currency(entry_low)} - {format_currency(entry_high)}")
    with levels_col2:
        metric_card("Stop-Loss Zone", strategy.stop_loss)
    with levels_col3:
        metric_card("Take-Profit Zone", strategy.take_profit)
    st.plotly_chart(
        make_price_chart(indicator_data, ticker, chart_type, support_resistance, chart_detail),
        width="stretch",
        key="chart_analysis_workspace",
    )

if report_section == "Technicals":
    render_section_title("Technical Indicators")
    latest = technicals.latest
    tech_rows = [
        {"Indicator": "SMA 20", "Value": latest.get("SMA20"), "Distance": technicals.moving_average_distances.get("SMA20")},
        {"Indicator": "SMA 50", "Value": latest.get("SMA50"), "Distance": technicals.moving_average_distances.get("SMA50")},
        {"Indicator": "SMA 200", "Value": latest.get("SMA200"), "Distance": technicals.moving_average_distances.get("SMA200")},
        {"Indicator": "EMA 9", "Value": latest.get("EMA9"), "Distance": technicals.moving_average_distances.get("EMA9")},
        {"Indicator": "EMA 21", "Value": latest.get("EMA21"), "Distance": technicals.moving_average_distances.get("EMA21")},
        {"Indicator": "RSI 14", "Value": latest.get("RSI14"), "Distance": math.nan},
        {"Indicator": "MACD", "Value": latest.get("MACD"), "Distance": math.nan},
        {"Indicator": "MACD Signal", "Value": latest.get("MACD_SIGNAL"), "Distance": math.nan},
        {"Indicator": "ATR 14", "Value": latest.get("ATR14"), "Distance": math.nan},
        {"Indicator": "ADX 14", "Value": latest.get("ADX14"), "Distance": math.nan},
        {"Indicator": "OBV", "Value": latest.get("OBV"), "Distance": math.nan},
        {"Indicator": "Relative Volume", "Value": latest.get("REL_VOLUME"), "Distance": math.nan},
        {"Indicator": "20D Volatility", "Value": latest.get("VOLATILITY_20D"), "Distance": math.nan},
    ]
    tech_table = pd.DataFrame(tech_rows)
    tech_table["Value"] = tech_table["Value"].apply(lambda value: format_number(value, 3))
    tech_table["Distance"] = tech_table["Distance"].apply(lambda value: pct(value) if not math.isnan(safe_float(value)) else "N/A")
    st.dataframe(tech_table, width="stretch", hide_index=True)
    col1, col2 = st.columns(2)
    with col1:
        render_section_title("Bullish Signals")
        st.write(technicals.signals or ["No bullish technical signals detected."])
    with col2:
        render_section_title("Technical Warnings")
        st.write(technicals.warnings or ["No technical warnings detected."])
    st.plotly_chart(make_score_bar("Technical Score", technicals.score), width="stretch", key="technical_score_bar")

if report_section == "Fundamentals":
    render_section_title("Fundamental Analysis")
    fund_rows = [{"Metric": key, "Value": format_metric_value(key, value)} for key, value in fundamentals.metrics.items()]
    st.dataframe(pd.DataFrame(fund_rows), width="stretch", hide_index=True)
    f_col1, f_col2, f_col3 = st.columns(3)
    with f_col1:
        metric_card("Valuation Label", fundamentals.valuation_label)
    with f_col2:
        metric_card("Quality Label", fundamentals.quality_label)
    with f_col3:
        metric_card("Fundamental Score", f"{fundamentals.score:.0f}/100")
    col1, col2 = st.columns(2)
    with col1:
        render_section_title("Fundamental Positives")
        st.write(fundamentals.positives or ["No major fundamental positives detected from available data."])
    with col2:
        render_section_title("Fundamental Concerns")
        st.write(fundamentals.concerns or ["No major fundamental concerns detected from available data."])

if report_section == "Options Flow":
    render_section_title("Options Chain Intelligence")
    if not options_summary.get("available"):
        st.warning("No options-chain data was available for this ticker or expiration.")
    else:
        o_cols = st.columns(6)
        with o_cols[0]:
            metric_card("Expiration", selected_expiration, f"{options_summary.get('dte')} DTE")
        with o_cols[1]:
            metric_card("Call Volume", format_large_number(options_summary.get("call_volume")))
        with o_cols[2]:
            metric_card("Put Volume", format_large_number(options_summary.get("put_volume")))
        with o_cols[3]:
            metric_card("Put/Call Vol", format_number(options_summary.get("put_call_volume_ratio")))
        with o_cols[4]:
            metric_card("Median IV", pct(options_summary.get("avg_iv")))
        with o_cols[5]:
            metric_card("Avg Liquidity", format_number(options_summary.get("avg_liquidity")))
        chain_tab1, chain_tab2 = st.tabs(["Calls", "Puts"])
        with chain_tab1:
            st.dataframe(option_table(calls), width="stretch", height=440, hide_index=True)
        with chain_tab2:
            st.dataframe(option_table(puts), width="stretch", height=440, hide_index=True)

if report_section == "Call Opportunities":
    render_section_title("Call Opportunities")
    if call_ideas:
        st.dataframe(ideas_to_frame(call_ideas), width="stretch", hide_index=True)
        for idea in call_ideas:
            with st.expander(f"{idea.name} | Strike {idea.strike:.2f} | Premium {idea.premium:.2f}"):
                st.write(f"**Why selected:** {idea.rationale}")
                st.write(f"**Break-even:** {format_currency(idea.breakeven)}")
                st.write(f"**Risk:** {idea.max_loss}")
                st.write(f"**Reward:** {idea.max_reward}")
                st.write(f"**Best scenario:** {idea.best_case}")
                st.write(f"**Worst scenario:** {idea.worst_case}")
                st.write(f"**Confidence:** {idea.confidence:.0f}/100")
    else:
        st.warning("No call opportunities were generated from the selected expiration.")

if report_section == "Put Opportunities":
    render_section_title("Put Opportunities")
    if put_ideas:
        st.dataframe(ideas_to_frame(put_ideas), width="stretch", hide_index=True)
        for idea in put_ideas:
            with st.expander(f"{idea.name} | Strike {idea.strike:.2f} | Premium {idea.premium:.2f}"):
                st.write(f"**Why selected:** {idea.rationale}")
                st.write(f"**Break-even:** {format_currency(idea.breakeven)}")
                st.write(f"**Risk:** {idea.max_loss}")
                st.write(f"**Reward:** {idea.max_reward}")
                st.write(f"**Best scenario:** {idea.best_case}")
                st.write(f"**Worst scenario:** {idea.worst_case}")
                st.write(f"**Confidence:** {idea.confidence:.0f}/100")
    else:
        st.warning("No put opportunities were generated from the selected expiration.")

if report_section == "Cash-Secured Puts":
    render_section_title("Cash-Secured Put Opportunities")
    if csp_opportunities.empty:
        st.warning("No qualifying CSP setups were found for the selected expiration, account size, and support structure.")
    else:
        st.dataframe(csp_table(csp_opportunities), width="stretch", hide_index=True)
        top_csp = csp_opportunities.iloc[0]
        render_ai_panel(
            f"Best CSP candidate is the {top_csp['strike']:.2f} put. It offers {top_csp['Premium']:.2f} premium, "
            f"{top_csp['DownsideBuffer'] * 100:.2f}% downside buffer, and an assignment price near "
            f"{format_currency(top_csp['AssignmentPrice'])}. Safety rating: {top_csp['SafetyRating']}."
        )

if report_section == "Covered Calls":
    render_section_title("Covered Call Opportunities")
    if covered_call_opportunities.empty:
        st.warning("No qualifying covered-call setups were found. Make sure shares owned is at least 100 and the chain is liquid.")
    else:
        st.dataframe(covered_call_table(covered_call_opportunities), width="stretch", hide_index=True)
        top_cc = covered_call_opportunities.iloc[0]
        render_ai_panel(
            f"Best covered call candidate is the {top_cc['strike']:.2f} call. Premium is {top_cc['Premium']:.2f}, "
            f"effective exit is {format_currency(top_cc['EffectiveExitPrice'])}, and static yield is "
            f"{top_cc['Yield'] * 100:.2f}%. Upside is capped above the strike."
        )

if report_section == "News & Sentiment":
    render_section_title("News & Sentiment")
    s_cols = st.columns(3)
    with s_cols[0]:
        metric_card("Sentiment Label", sentiment.label)
    with s_cols[1]:
        metric_card("Sentiment Score", f"{sentiment.score:.0f}/100")
    with s_cols[2]:
        metric_card("Hype Risk", "Yes" if sentiment.hype_risk else "No")
    render_ai_panel(sentiment.summary)
    if sentiment.news_items:
        news_frame = pd.DataFrame(sentiment.news_items)
        st.dataframe(news_frame[["Title", "Publisher", "Published", "URL"]], width="stretch", hide_index=True)
    col1, col2 = st.columns(2)
    with col1:
        render_section_title("Key Catalysts")
        st.write(sentiment.catalysts or ["No specific catalysts detected from headlines."])
    with col2:
        render_section_title("Key Risks")
        st.write(sentiment.risks or ["No specific headline risks detected."])

if report_section == "Risk Report":
    render_section_title("Risk Report")
    r_cols = st.columns(4)
    sizing = risk_report.position_sizing
    with r_cols[0]:
        metric_card("Risk Level", risk_report.risk_level)
    with r_cols[1]:
        metric_card("Max $ Risk", format_currency(sizing.get("max_dollar_risk")))
    with r_cols[2]:
        metric_card("Suggested Shares", format_large_number(sizing.get("suggested_share_size")))
    with r_cols[3]:
        metric_card("Reward/Risk", format_number(sizing.get("reward_risk_ratio")))
    render_warning_panel(risk_report.warnings)
    render_section_title("Position Sizing")
    st.dataframe(
        pd.DataFrame(
            [
                {"Metric": "Account Size", "Value": format_currency(sizing.get("account_size"))},
                {"Metric": "Max Risk Per Trade", "Value": pct(sizing.get("max_risk_per_trade_pct") / 100)},
                {"Metric": "Max Dollar Risk", "Value": format_currency(sizing.get("max_dollar_risk"))},
                {"Metric": "Per-Share Risk", "Value": format_currency(sizing.get("per_share_risk"))},
                {"Metric": "Suggested Share Size", "Value": format_large_number(sizing.get("suggested_share_size"))},
                {"Metric": "Estimated Notional", "Value": format_currency(sizing.get("estimated_notional"))},
            ]
        ),
        width="stretch",
        hide_index=True,
    )

if report_section == "AI Trading Intelligence Report":
    render_section_title("AI Trading Intelligence Report")
    final_report = generate_final_report(ticker, snapshot, composite, technicals, fundamentals, sentiment, risk_report, strategy)
    render_ai_panel(final_report)
    report_cols = st.columns(3)
    with report_cols[0]:
        metric_card("Final Rating", composite.rating)
        metric_card("Confidence Score", f"{composite.confidence:.0f}/100")
        metric_card("Best Entry Zone", strategy.entry_zone)
    with report_cols[1]:
        metric_card("Stop-Loss Zone", strategy.stop_loss)
        metric_card("Take-Profit Zone", strategy.take_profit)
        metric_card("Best CSP Setup", strategy.best_csp_setup)
    with report_cols[2]:
        metric_card("Best Covered Call", strategy.best_covered_call_setup)
        metric_card("Biggest Bullish Factor", strategy.bullish_factor)
        metric_card("Biggest Bearish Factor", strategy.bearish_factor)
    render_section_title("Bullish Scenario")
    st.write(strategy.bullish_scenario)
    render_section_title("Bearish Scenario")
    st.write(strategy.bearish_scenario)
    render_section_title("Mandatory Risk Notes")
    st.write(
        [
            "This dashboard is analytics and decision support only.",
            "It is not financial advice and never guarantees profits.",
            "It never places trades automatically.",
            "Options can expire worthless and short options can create assignment risk.",
            "Validate all pricing and liquidity with your broker before making decisions.",
        ]
    )

st.markdown(
    "<div class='divider'></div><div class='small-muted'>TradeScope AI is not a trading bot, not financial advice, and does not place trades. Data may be delayed, incomplete, or unavailable from public sources.</div>",
    unsafe_allow_html=True,
)
