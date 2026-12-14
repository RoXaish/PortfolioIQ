"""Reusable Plotly figure builders for PortfolioIQ.

Charts are constructed here without any Streamlit dependency. Functions accept
validated financial data and return ``plotly.graph_objects.Figure`` objects with
consistent typography, restrained colours, and explicit handling of undefined
(``NaN``) values.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

PRIMARY = "#1B365D"
ACCENT = "#4C78A8"
POSITIVE = "#1E8449"
NEGATIVE = "#C0392B"
MUTED = "#6B7280"
GRID = "#E5E7EB"
PALETTE = (
    "#1B365D",
    "#4C78A8",
    "#6A9FB5",
    "#7A8B99",
    "#9AA5B1",
    "#5B7C99",
    "#8C6D62",
    "#6B8E6B",
    "#A17C8C",
    "#7F8C8D",
)
FONT_FAMILY = "Inter, Arial, sans-serif"


def _base_layout(
    figure: go.Figure,
    *,
    title: str,
    height: int = 380,
    showlegend: bool = False,
    hovermode: str = "x unified",
    x_title: str | None = None,
    y_title: str | None = None,
) -> go.Figure:
    """Apply the shared restrained chart layout."""
    figure.update_layout(
        template="plotly_white",
        font={"family": FONT_FAMILY, "size": 12, "color": "#1E293B"},
        title={
            "text": title,
            "x": 0.0,
            "xanchor": "left",
            "font": {"size": 15, "color": PRIMARY},
        },
        margin={"l": 12, "r": 12, "t": 52, "b": 12},
        height=height,
        hovermode=hovermode,
        showlegend=showlegend,
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "left",
            "x": 0.0,
            "font": {"size": 11},
        },
        paper_bgcolor="white",
        plot_bgcolor="white",
    )
    figure.update_xaxes(
        title_text=x_title,
        showgrid=False,
        zeroline=False,
        linecolor=GRID,
    )
    figure.update_yaxes(
        title_text=y_title,
        gridcolor=GRID,
        zeroline=False,
    )
    return figure


def _series(values: pd.Series | pd.Index) -> pd.Series:
    """Coerce a Series-like object to a float Series without hiding NaN values."""
    return pd.Series(values, dtype="float64")


def portfolio_wealth_figure(
    wealth: pd.Series,
    *,
    title: str = "Portfolio Wealth Index (Base = 100)",
) -> go.Figure:
    """Build an interactive portfolio wealth index line chart."""
    series = _series(wealth)
    figure = go.Figure(
        go.Scatter(
            x=series.index,
            y=series.to_numpy(dtype=float),
            mode="lines",
            name="Portfolio",
            line={"color": PRIMARY, "width": 2},
            hovertemplate=(
                "%{x|%Y-%m-%d}<br>"
                "Wealth index: %{y:,.2f}<extra></extra>"
            ),
        )
    )
    return _base_layout(
        figure,
        title=title,
        y_title="Wealth index (base 100)",
    )


def normalised_assets_figure(
    prices: pd.DataFrame,
    *,
    title: str = "Normalised Asset Performance (Base = 100)",
) -> go.Figure:
    """Build a normalised-at-100 performance chart for each asset column."""
    if not isinstance(prices, pd.DataFrame) or prices.shape[1] == 0:
        raise ValueError("prices must be a non-empty DataFrame.")
    frame = prices.copy()
    if "Date" in frame.columns:
        parsed = pd.to_datetime(frame["Date"], errors="coerce", format="mixed")
        frame = frame.drop(columns=["Date"])
        frame.index = pd.DatetimeIndex(parsed)
    numeric = frame.apply(pd.to_numeric, errors="coerce").astype("float64")
    if numeric.shape[1] == 0:
        raise ValueError("prices must contain at least one asset column.")
    if len(numeric) == 0:
        raise ValueError("prices must contain at least one observation.")
    normalised = numeric / numeric.iloc[0] * 100.0

    figure = go.Figure()
    for position, asset in enumerate(normalised.columns):
        figure.add_trace(
            go.Scatter(
                x=normalised.index,
                y=normalised[asset].to_numpy(dtype=float),
                mode="lines",
                name=str(asset),
                line={"color": PALETTE[position % len(PALETTE)], "width": 1.8},
                hovertemplate=(
                    f"{asset}<br>%{{x|%Y-%m-%d}}<br>"
                    "Index: %{y:,.2f}<extra></extra>"
                ),
            )
        )
    return _base_layout(
        figure,
        title=title,
        showlegend=True,
        y_title="Index (base 100)",
    )


def drawdown_figure(
    drawdown: pd.Series,
    *,
    title: str = "Portfolio Drawdown",
) -> go.Figure:
    """Build an interactive drawdown chart (percent points, negative or zero)."""
    series = _series(drawdown) * 100.0
    figure = go.Figure(
        go.Scatter(
            x=series.index,
            y=series.to_numpy(dtype=float),
            mode="lines",
            name="Drawdown",
            line={"color": NEGATIVE, "width": 1.6},
            fill="tozeroy",
            fillcolor="rgba(192, 57, 43, 0.14)",
            hovertemplate=(
                "%{x|%Y-%m-%d}<br>Drawdown: %{y:.2f}%<extra></extra>"
            ),
        )
    )
    figure = _base_layout(figure, title=title, y_title="Drawdown (%)")
    figure.update_yaxes(ticksuffix="%")
    return figure


def return_distribution_figure(
    returns: pd.Series,
    *,
    title: str = "Daily Portfolio Return Distribution",
) -> go.Figure:
    """Build an interactive histogram of daily portfolio returns."""
    series = _series(returns) * 100.0
    figure = go.Figure(
        go.Histogram(
            x=series.to_numpy(dtype=float),
            nbinsx=50,
            marker={"color": ACCENT, "line": {"width": 0}},
            hovertemplate="Return: %{x:.2f}%<br>Count: %{y}<extra></extra>",
        )
    )
    figure = _base_layout(
        figure,
        title=title,
        hovermode="closest",
        x_title="Daily return (%)",
        y_title="Frequency",
    )
    figure.update_xaxes(ticksuffix="%")
    return figure


def investment_value_figure(
    values: pd.Series,
    *,
    currency_symbol: str = "₹",
    title: str = "Hypothetical Investment Value",
) -> go.Figure:
    """Build an interactive simulated investment-value chart."""
    series = _series(values)
    figure = go.Figure(
        go.Scatter(
            x=series.index,
            y=series.to_numpy(dtype=float),
            mode="lines",
            name="Simulated value",
            line={"color": PRIMARY, "width": 2},
            fill="tozeroy",
            fillcolor="rgba(27, 54, 93, 0.08)",
            hovertemplate=(
                "%{x|%Y-%m-%d}<br>"
                f"{currency_symbol}%{{y:,.0f}}<extra></extra>"
            ),
        )
    )
    figure = _base_layout(
        figure,
        title=title,
        y_title=f"Simulated value ({currency_symbol})",
    )
    figure.update_yaxes(tickprefix=currency_symbol)
    return figure


def allocation_donut_figure(
    weights: pd.Series,
    *,
    title: str = "Portfolio Allocation",
) -> go.Figure:
    """Build an allocation donut chart for validated long-only weights."""
    series = _series(weights)
    colours = [PALETTE[index % len(PALETTE)] for index in range(len(series))]
    figure = go.Figure(
        go.Pie(
            labels=[str(label) for label in series.index],
            values=series.to_numpy(dtype=float),
            hole=0.55,
            sort=False,
            direction="clockwise",
            textinfo="label+percent",
            textposition="inside",
            marker={"colors": colours, "line": {"color": "white", "width": 1}},
            hovertemplate="%{label}<br>Weight: %{percent}<extra></extra>",
        )
    )
    return _base_layout(figure, title=title, height=360, showlegend=True)


def risk_contribution_figure(
    contributions: pd.DataFrame,
    *,
    title: str = "Percentage Risk Contribution",
) -> go.Figure:
    """Build a horizontal risk-contribution bar chart (negative values preserved)."""
    if "percent_risk_contribution" not in contributions.columns:
        raise ValueError("contributions must include 'percent_risk_contribution'.")
    values = pd.to_numeric(
        contributions["percent_risk_contribution"], errors="coerce"
    ).to_numpy(dtype=float) * 100.0
    labels = [str(label) for label in contributions.index]
    customdata = ["N/A" if np.isnan(value) else f"{value:.2f}%" for value in values]
    colours = [
        "rgba(0, 0, 0, 0)" if np.isnan(value) else (NEGATIVE if value < 0 else POSITIVE)
        for value in values
    ]
    figure = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker={"color": colours},
            customdata=customdata,
            hovertemplate="%{y}<br>Risk contribution: %{customdata}<extra></extra>",
        )
    )
    figure = _base_layout(
        figure,
        title=title,
        hovermode="closest",
        x_title="Risk contribution (%)",
    )
    figure.update_xaxes(ticksuffix="%")
    return figure


def weight_vs_risk_figure(
    contributions: pd.DataFrame,
    *,
    title: str = "Weight vs Risk Contribution",
) -> go.Figure:
    """Build a grouped bar chart comparing allocation weight and risk contribution."""
    for column in ("weight", "percent_risk_contribution"):
        if column not in contributions.columns:
            raise ValueError(f"contributions must include '{column}'.")
    labels = [str(label) for label in contributions.index]
    weights = pd.to_numeric(contributions["weight"], errors="coerce").to_numpy(float) * 100.0
    risk = (
        pd.to_numeric(contributions["percent_risk_contribution"], errors="coerce")
        .to_numpy(dtype=float)
        * 100.0
    )
    risk_colours = [
        "rgba(0, 0, 0, 0)" if np.isnan(value) else (NEGATIVE if value < 0 else POSITIVE)
        for value in risk
    ]
    figure = go.Figure(
        [
            go.Bar(
                name="Weight",
                x=labels,
                y=weights,
                marker={"color": ACCENT},
                hovertemplate="%{x}<br>Weight: %{y:.2f}%<extra></extra>",
            ),
            go.Bar(
                name="Risk contribution",
                x=labels,
                y=risk,
                marker={"color": risk_colours},
                hovertemplate="%{x}<br>Risk contribution: %{y:.2f}%<extra></extra>",
            ),
        ]
    )
    figure.update_layout(barmode="group")
    figure = _base_layout(
        figure,
        title=title,
        showlegend=True,
        hovermode="closest",
        y_title="Percent (%)",
    )
    figure.update_yaxes(ticksuffix="%")
    return figure


def correlation_heatmap_figure(
    correlation: pd.DataFrame,
    *,
    title: str = "Pearson Correlation Matrix",
) -> go.Figure:
    """Build a fixed -1..+1 diverging correlation heatmap.

    Undefined correlations remain blank cells and are labelled ``N/A``; they are
    never replaced with zero.
    """
    if not isinstance(correlation, pd.DataFrame) or correlation.shape[0] == 0:
        raise ValueError("correlation must be a non-empty DataFrame.")
    labels = [str(label) for label in correlation.columns]
    values = correlation.to_numpy(dtype=float)
    text = [
        ["N/A" if np.isnan(value) else f"{value:.2f}" for value in row] for row in values
    ]
    figure = go.Figure(
        go.Heatmap(
            z=values,
            x=labels,
            y=labels,
            zmin=-1.0,
            zmax=1.0,
            zmid=0.0,
            colorscale="RdBu",
            text=text,
            texttemplate="%{text}",
            textfont={"size": 10},
            hovertemplate="%{y} vs %{x}<br>Correlation: %{text}<extra></extra>",
            colorbar={
                "title": "Correlation",
                "tickformat": ".2f",
                "len": 0.8,
            },
        )
    )
    figure = _base_layout(figure, title=title, height=430, hovermode="closest")
    figure.update_xaxes(side="bottom", showgrid=False)
    figure.update_yaxes(autorange="reversed", showgrid=False)
    return figure
