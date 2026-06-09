from __future__ import annotations

import math

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .utils import rating_color, score_color, safe_float


CHART_TEMPLATE = "plotly_dark"
EMERALD = "#5eeaa9"
LIME = "#bef264"
VIOLET = "#c084fc"
AMBER = "#f2c14e"
ROSE = "#fb7185"
PLUM_PAPER = "#0d0712"
PLUM_PLOT = "#140b1e"


def make_price_chart(data: pd.DataFrame, ticker: str, chart_type: str, support_resistance: dict, detail_mode: str = "Clean") -> go.Figure:
    clean_mode = detail_mode == "Clean"
    rows = 2 if clean_mode else 5
    row_heights = [0.78, 0.22] if clean_mode else [0.48, 0.12, 0.15, 0.15, 0.10]
    fig = make_subplots(
        rows=rows,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.025,
        row_heights=row_heights,
        specs=[[{"secondary_y": False}] for _ in range(rows)],
    )

    if data.empty:
        fig.update_layout(template=CHART_TEMPLATE, height=780, title=f"{ticker} price data unavailable")
        return fig

    price_name = "Candles" if chart_type == "Candlestick" else "Close"
    if chart_type == "Candlestick":
        fig.add_trace(
            go.Candlestick(
                x=data.index,
                open=data["Open"],
                high=data["High"],
                low=data["Low"],
                close=data["Close"],
                name=price_name,
                increasing_line_color=EMERALD,
                decreasing_line_color=ROSE,
            ),
            row=1,
            col=1,
        )
    else:
        fig.add_trace(go.Scatter(x=data.index, y=data["Close"], mode="lines", line=dict(color=LIME, width=2), name="Close"), row=1, col=1)

    overlays = [("SMA50", VIOLET, 1.4), ("SMA200", "#f59e0b", 1.6)]
    if not clean_mode:
        overlays = [
            ("SMA20", AMBER, 1.2),
            ("SMA50", VIOLET, 1.4),
            ("SMA200", "#f59e0b", 1.6),
            ("EMA9", LIME, 1),
            ("EMA21", EMERALD, 1),
            ("BB_UPPER", "rgba(216,180,254,0.45)", 1),
            ("BB_LOWER", "rgba(216,180,254,0.45)", 1),
        ]
    for column, color, width in overlays:
        if column in data.columns:
            fig.add_trace(go.Scatter(x=data.index, y=data[column], mode="lines", line=dict(color=color, width=width), name=column), row=1, col=1)

    volume_colors = [EMERALD if close >= open_ else ROSE for close, open_ in zip(data["Close"], data["Open"])]
    fig.add_trace(go.Bar(x=data.index, y=data["Volume"], marker_color=volume_colors, name="Volume", opacity=0.45), row=2, col=1)

    if not clean_mode:
        fig.add_trace(go.Scatter(x=data.index, y=data["RSI14"], line=dict(color=AMBER, width=1.5), name="RSI 14"), row=3, col=1)
        fig.add_hline(y=70, line_dash="dot", line_color=ROSE, opacity=0.75, row=3, col=1)
        fig.add_hline(y=30, line_dash="dot", line_color=EMERALD, opacity=0.75, row=3, col=1)

        fig.add_trace(go.Scatter(x=data.index, y=data["MACD"], line=dict(color=VIOLET, width=1.3), name="MACD"), row=4, col=1)
        fig.add_trace(go.Scatter(x=data.index, y=data["MACD_SIGNAL"], line=dict(color=AMBER, width=1.3), name="Signal"), row=4, col=1)
        hist_colors = [EMERALD if value >= 0 else ROSE for value in data["MACD_HIST"].fillna(0)]
        fig.add_trace(go.Bar(x=data.index, y=data["MACD_HIST"], marker_color=hist_colors, name="MACD Hist", opacity=0.4), row=4, col=1)

        fig.add_trace(go.Scatter(x=data.index, y=data["ATR14"], line=dict(color="#f3f0ff", width=1.2), name="ATR 14"), row=5, col=1)

    latest_x = data.index[-1]
    for idx, level in enumerate(support_resistance.get("supports", [])[:3], start=1):
        fig.add_hline(
            y=level.price,
            line_dash="dash",
            line_color=EMERALD,
            opacity=0.78,
            annotation_text="" if clean_mode else f"Support {idx}",
            annotation_position="bottom right",
            row=1,
            col=1,
        )
    for idx, level in enumerate(support_resistance.get("resistances", [])[:3], start=1):
        fig.add_hline(
            y=level.price,
            line_dash="dash",
            line_color=AMBER,
            opacity=0.78,
            annotation_text="" if clean_mode else f"Resistance {idx}",
            annotation_position="top right",
            row=1,
            col=1,
        )

    entry_low, entry_high = support_resistance.get("entry_zone", (math.nan, math.nan))
    stop_loss = safe_float(support_resistance.get("stop_loss"))
    take_profit = safe_float(support_resistance.get("take_profit"))
    if not math.isnan(entry_low) and not math.isnan(entry_high):
        fig.add_hrect(y0=entry_low, y1=entry_high, fillcolor=EMERALD, opacity=0.12, line_width=0, row=1, col=1)
    if not math.isnan(stop_loss):
        fig.add_hline(y=stop_loss, line_dash="dot", line_color=ROSE, annotation_text="Stop", row=1, col=1)
    if not math.isnan(take_profit):
        fig.add_hline(y=take_profit, line_dash="dot", line_color=VIOLET, annotation_text="Target", row=1, col=1)

    breakout = safe_float(support_resistance.get("breakout_level"))
    breakdown = safe_float(support_resistance.get("breakdown_level"))
    if not math.isnan(breakout):
        fig.add_hrect(y0=breakout * 0.995, y1=breakout * 1.015, fillcolor=VIOLET, opacity=0.08, line_width=0, row=1, col=1)
    if not math.isnan(breakdown):
        fig.add_hrect(y0=breakdown * 0.985, y1=breakdown * 1.005, fillcolor=ROSE, opacity=0.08, line_width=0, row=1, col=1)

    fig.update_layout(
        template=CHART_TEMPLATE,
        height=620 if clean_mode else 820,
        margin=dict(l=24, r=24, t=42, b=20),
        title=f"{ticker} Clean Price Workspace" if clean_mode else f"{ticker} Technical Workspace",
        paper_bgcolor=PLUM_PAPER,
        plot_bgcolor=PLUM_PLOT,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0),
        xaxis_rangeslider_visible=False,
    )
    fig.update_yaxes(gridcolor="rgba(216,180,254,0.16)", zeroline=False)
    fig.update_xaxes(gridcolor="rgba(190,242,100,0.08)")
    fig.add_annotation(
        x=latest_x,
        y=data["Close"].iloc[-1],
        text="Last",
        showarrow=True,
        arrowhead=2,
        arrowcolor="#f3f0ff",
        font=dict(color="#f3f0ff"),
        row=1,
        col=1,
    )
    return fig


def make_score_bar(title: str, score: float) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=[score],
            y=[title],
            orientation="h",
            marker_color=score_color(score),
            text=[f"{score:.0f}"],
            textposition="inside",
            insidetextanchor="middle",
        )
    )
    fig.update_layout(
        template=CHART_TEMPLATE,
        height=92,
        margin=dict(l=6, r=6, t=8, b=8),
        xaxis=dict(range=[0, 100], visible=False),
        yaxis=dict(visible=False),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        showlegend=False,
    )
    return fig


def make_component_radar(components: dict[str, float], rating: str) -> go.Figure:
    labels = list(components.keys())
    values = list(components.values())
    labels.append(labels[0])
    values.append(values[0])
    fig = go.Figure(
        data=[
            go.Scatterpolar(
                r=values,
                theta=labels,
                fill="toself",
                line_color=rating_color(rating),
                fillcolor=rating_color(rating).replace(")", ",0.2)") if rating_color(rating).startswith("rgba") else "rgba(192,132,252,0.18)",
                name="Composite",
            )
        ]
    )
    fig.update_layout(
        template=CHART_TEMPLATE,
        height=360,
        margin=dict(l=24, r=24, t=24, b=24),
        paper_bgcolor="rgba(0,0,0,0)",
        polar=dict(radialaxis=dict(visible=True, range=[0, 100], gridcolor="rgba(216,180,254,0.16)")),
        showlegend=False,
    )
    return fig
