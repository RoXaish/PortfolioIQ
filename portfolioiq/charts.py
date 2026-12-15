"""Reusable Plotly figure builders for PortfolioIQ.

Charts are constructed here without any Streamlit dependency. Functions accept
validated financial data and return ``plotly.graph_objects.Figure`` objects with
consistent typography, restrained colours, and explicit handling of undefined
(``NaN``) values.
"""

from __future__ import annotations

from collections.abc import Mapping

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


def efficient_frontier_figure(
    frontier: pd.DataFrame,
    *,
    random_portfolios: pd.DataFrame | None = None,
    highlights: Mapping[str, tuple[float, float]] | None = None,
    title: str = "Efficient Frontier",
) -> go.Figure:
    """Build an efficient-frontier chart with optional cloud and highlighted points.

    ``frontier`` must contain finite ``expected_return`` and ``volatility`` columns in
    decimal annual units. Random portfolios with non-finite statistics are omitted,
    never plotted as zero.
    """
    required = {"expected_return", "volatility"}
    if not isinstance(frontier, pd.DataFrame) or not required.issubset(frontier.columns):
        raise ValueError("frontier must include 'expected_return' and 'volatility'.")
    if len(frontier) == 0:
        raise ValueError("frontier must contain at least one point.")
    returns = pd.to_numeric(frontier["expected_return"], errors="coerce").to_numpy(
        dtype=float
    )
    volatility = pd.to_numeric(frontier["volatility"], errors="coerce").to_numpy(
        dtype=float
    )
    if not np.isfinite(returns).all() or not np.isfinite(volatility).all():
        raise ValueError("frontier points must have finite risk and return values.")

    figure = go.Figure()
    if random_portfolios is not None:
        if not required.issubset(random_portfolios.columns):
            raise ValueError(
                "random_portfolios must include 'expected_return' and 'volatility'."
            )
        cloud_returns = pd.to_numeric(
            random_portfolios["expected_return"], errors="coerce"
        ).to_numpy(dtype=float)
        cloud_volatility = pd.to_numeric(
            random_portfolios["volatility"], errors="coerce"
        ).to_numpy(dtype=float)
        valid = np.isfinite(cloud_returns) & np.isfinite(cloud_volatility)
        if valid.any():
            figure.add_trace(
                go.Scatter(
                    x=cloud_volatility[valid] * 100.0,
                    y=cloud_returns[valid] * 100.0,
                    mode="markers",
                    name="Random portfolios",
                    marker={"color": MUTED, "size": 4, "opacity": 0.35},
                    hovertemplate=(
                        "Volatility: %{x:.2f}%<br>"
                        "Expected return: %{y:.2f}%<extra></extra>"
                    ),
                )
            )

    figure.add_trace(
        go.Scatter(
            x=volatility * 100.0,
            y=returns * 100.0,
            mode="lines+markers",
            name="Efficient frontier",
            line={"color": PRIMARY, "width": 2},
            marker={"color": PRIMARY, "size": 5},
            hovertemplate=(
                "Volatility: %{x:.2f}%<br>"
                "Expected return: %{y:.2f}%<extra></extra>"
            ),
        )
    )

    symbols = ("diamond", "circle", "square", "triangle-up")
    if highlights:
        for position, (label, point) in enumerate(highlights.items()):
            if len(point) != 2:
                raise ValueError("each highlighted point must be (volatility, return).")
            point_volatility, point_return = float(point[0]), float(point[1])
            if not np.isfinite(point_volatility) or not np.isfinite(point_return):
                raise ValueError("highlighted points must have finite risk and return.")
            colour = PALETTE[(position + 1) % len(PALETTE)]
            figure.add_trace(
                go.Scatter(
                    x=[point_volatility * 100.0],
                    y=[point_return * 100.0],
                    mode="markers",
                    name=str(label),
                    marker={
                        "color": colour,
                        "size": 11,
                        "symbol": symbols[position % len(symbols)],
                        "line": {"color": "white", "width": 1},
                    },
                    hovertemplate=(
                        f"{label}<br>Volatility: %{{x:.2f}}%<br>"
                        "Expected return: %{y:.2f}%<extra></extra>"
                    ),
                )
            )

    figure = _base_layout(
        figure,
        title=title,
        height=430,
        showlegend=True,
        hovermode="closest",
        x_title="Annualised volatility (%)",
        y_title="Annualised expected return (%)",
    )
    figure.update_xaxes(ticksuffix="%")
    figure.update_yaxes(ticksuffix="%")
    return figure


def allocation_comparison_figure(
    allocations: pd.DataFrame,
    *,
    title: str = "Current vs Optimised Allocation",
) -> go.Figure:
    """Build grouped bars comparing one or more allocation columns."""
    if not isinstance(allocations, pd.DataFrame) or allocations.shape[1] == 0:
        raise ValueError("allocations must be a non-empty DataFrame.")
    if len(allocations) == 0:
        raise ValueError("allocations must contain at least one asset.")
    numeric = allocations.apply(pd.to_numeric, errors="coerce").astype("float64")
    values = numeric.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("allocations must contain finite weights only.")
    labels = [str(label) for label in numeric.index]
    figure = go.Figure()
    for position, column in enumerate(numeric.columns):
        figure.add_trace(
            go.Bar(
                name=str(column),
                x=labels,
                y=numeric[column].to_numpy(dtype=float) * 100.0,
                marker={"color": PALETTE[position % len(PALETTE)]},
                hovertemplate=(
                    f"{column}<br>%{{x}}<br>Weight: %{{y:.2f}}%<extra></extra>"
                ),
            )
        )
    figure.update_layout(barmode="group")
    figure = _base_layout(
        figure,
        title=title,
        showlegend=True,
        hovermode="closest",
        y_title="Portfolio weight (%)",
    )
    figure.update_yaxes(ticksuffix="%")
    return figure


def _aligned_series_pair(
    first: pd.Series,
    second: pd.Series,
) -> tuple[pd.Series, pd.Series]:
    """Align two chart series by index without filling missing observations."""
    first_series = _series(first)
    second_series = _series(second)
    if first_series.index.equals(second_series.index):
        return first_series, second_series
    common = first_series.index[first_series.index.isin(second_series.index)]
    if len(common) == 0:
        raise ValueError("chart series must share at least one index label.")
    return first_series.loc[common], second_series.loc[common]


def benchmark_wealth_figure(
    portfolio_wealth: pd.Series,
    benchmark_wealth: pd.Series,
    *,
    benchmark_label: str = "Benchmark",
    title: str | None = None,
) -> go.Figure:
    """Build a base-100 portfolio-versus-benchmark wealth comparison."""
    portfolio, benchmark = _aligned_series_pair(portfolio_wealth, benchmark_wealth)
    if len(portfolio) == 0:
        raise ValueError("wealth series must contain at least one observation.")
    chart_title = title or f"Portfolio vs {benchmark_label} Wealth (Base = 100)"
    figure = go.Figure()
    for name, series, colour in (
        ("Portfolio", portfolio, PRIMARY),
        (benchmark_label, benchmark, ACCENT),
    ):
        figure.add_trace(
            go.Scatter(
                x=series.index,
                y=series.to_numpy(dtype=float),
                mode="lines",
                name=str(name),
                line={"color": colour, "width": 2},
                hovertemplate=(
                    f"{name}<br>%{{x|%Y-%m-%d}}<br>"
                    "Wealth index: %{y:,.2f}<extra></extra>"
                ),
            )
        )
    return _base_layout(
        figure,
        title=chart_title,
        showlegend=True,
        y_title="Wealth index (base 100)",
    )


def relative_wealth_figure(
    relative_wealth: pd.Series,
    *,
    benchmark_label: str = "Benchmark",
    title: str | None = None,
) -> go.Figure:
    """Build a relative-wealth chart in percent with an explicit zero line."""
    series = _series(relative_wealth) * 100.0
    chart_title = title or f"Relative Wealth vs {benchmark_label}"
    figure = go.Figure(
        go.Scatter(
            x=series.index,
            y=series.to_numpy(dtype=float),
            mode="lines",
            name="Relative wealth",
            line={"color": PRIMARY, "width": 2},
            hovertemplate=(
                "%{x|%Y-%m-%d}<br>Relative wealth: %{y:.2f}%<extra></extra>"
            ),
        )
    )
    figure.add_hline(
        y=0.0,
        line={"color": MUTED, "width": 1, "dash": "dash"},
        annotation_text="Equal wealth",
        annotation_position="bottom right",
        annotation_font={"size": 10, "color": MUTED},
    )
    figure = _base_layout(
        figure,
        title=chart_title,
        y_title="Relative wealth (%)",
    )
    figure.update_yaxes(ticksuffix="%")
    return figure


def comparative_drawdown_figure(
    portfolio_drawdown: pd.Series,
    benchmark_drawdown: pd.Series,
    *,
    benchmark_label: str = "Benchmark",
    title: str = "Portfolio vs Benchmark Drawdowns",
) -> go.Figure:
    """Build comparative drawdown paths in percent without filling gaps."""
    portfolio, benchmark = _aligned_series_pair(
        portfolio_drawdown, benchmark_drawdown
    )
    figure = go.Figure()
    for name, series, colour, dash in (
        ("Portfolio", portfolio, NEGATIVE, None),
        (benchmark_label, benchmark, ACCENT, "dot"),
    ):
        figure.add_trace(
            go.Scatter(
                x=series.index,
                y=series.to_numpy(dtype=float) * 100.0,
                mode="lines",
                name=str(name),
                line={"color": colour, "width": 1.8, "dash": dash},
                hovertemplate=(
                    f"{name}<br>%{{x|%Y-%m-%d}}<br>"
                    "Drawdown: %{y:.2f}%<extra></extra>"
                ),
            )
        )
    figure = _base_layout(
        figure,
        title=title,
        showlegend=True,
        y_title="Drawdown (%)",
    )
    figure.update_yaxes(ticksuffix="%")
    return figure


def rolling_benchmark_figure(
    rolling: pd.DataFrame,
    *,
    metric: str = "beta",
    benchmark_label: str = "Benchmark",
    title: str | None = None,
) -> go.Figure:
    """Build a rolling benchmark statistic chart with a reference line."""
    from portfolioiq.benchmark import ROLLING_METRIC_COLUMNS, ROLLING_METRIC_LABELS

    if not isinstance(rolling, pd.DataFrame) or metric not in rolling.columns:
        raise ValueError(
            f"rolling must be a DataFrame containing the '{metric}' column."
        )
    if metric not in ROLLING_METRIC_COLUMNS:
        raise ValueError(f"Unsupported rolling metric: {metric!r}.")
    percent_metric = metric == "tracking_error"
    series = _series(rolling[metric])
    values = series.to_numpy(dtype=float) * (100.0 if percent_metric else 1.0)
    chart_title = title or f"{ROLLING_METRIC_LABELS[metric]} vs {benchmark_label}"
    figure = go.Figure(
        go.Scatter(
            x=series.index,
            y=values,
            mode="lines",
            name=ROLLING_METRIC_LABELS[metric],
            line={"color": PRIMARY, "width": 2},
            connectgaps=False,
            hovertemplate=(
                "%{x|%Y-%m-%d}<br>"
                + ROLLING_METRIC_LABELS[metric]
                + (": %{y:.2f}%<extra></extra>" if percent_metric else ": %{y:.3f}<extra></extra>")
            ),
        )
    )
    reference = 1.0 if metric == "beta" else 0.0
    reference_label = "Beta = 1" if metric == "beta" else "Zero"
    figure.add_hline(
        y=reference,
        line={"color": MUTED, "width": 1, "dash": "dash"},
        annotation_text=reference_label,
        annotation_position="bottom right",
        annotation_font={"size": 10, "color": MUTED},
    )
    y_title = (
        "Tracking error (%)"
        if percent_metric
        else ROLLING_METRIC_LABELS[metric]
    )
    figure = _base_layout(
        figure,
        title=chart_title,
        y_title=y_title,
    )
    if percent_metric:
        figure.update_yaxes(ticksuffix="%")
    return figure


def stress_contribution_figure(
    contributions: pd.Series,
    *,
    title: str = "Asset-Level Shock Contribution",
) -> go.Figure:
    """Build a horizontal bar chart of hypothetical shock contributions."""
    series = _series(contributions)
    if len(series) == 0:
        raise ValueError("contributions must contain at least one asset.")
    values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float) * 100.0
    labels = [str(label) for label in series.index]
    customdata = [
        "N/A" if np.isnan(value) else f"{value:+.2f}%" for value in values
    ]
    colours = [
        "rgba(0, 0, 0, 0)"
        if np.isnan(value)
        else (NEGATIVE if value < 0 else POSITIVE)
        for value in values
    ]
    figure = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker={"color": colours},
            customdata=customdata,
            hovertemplate=(
                "%{y}<br>Shock contribution: %{customdata}<extra></extra>"
            ),
        )
    )
    figure.add_vline(
        x=0.0,
        line={"color": MUTED, "width": 1, "dash": "dash"},
    )
    figure = _base_layout(
        figure,
        title=title,
        hovermode="closest",
        x_title="Portfolio impact contribution (%)",
    )
    figure.update_xaxes(ticksuffix="%")
    return figure


def risk_contribution_comparison_figure(
    current: pd.DataFrame,
    optimised: pd.DataFrame,
    *,
    title: str = "Current vs Optimised Risk Contribution",
) -> go.Figure:
    """Build grouped bars comparing percentage risk contribution across allocations."""
    for contributions in (current, optimised):
        if "percent_risk_contribution" not in contributions.columns:
            raise ValueError("contributions must include 'percent_risk_contribution'.")
    labels = [str(label) for label in current.index]
    current_values = pd.to_numeric(
        current["percent_risk_contribution"], errors="coerce"
    ).to_numpy(dtype=float)
    optimised_values = (
        pd.to_numeric(optimised["percent_risk_contribution"], errors="coerce")
        .reindex(current.index)
        .to_numpy(dtype=float)
    )
    figure = go.Figure()
    for position, (name, values) in enumerate(
        (("Current", current_values), ("Optimised", optimised_values))
    ):
        customdata = ["N/A" if np.isnan(value) else f"{value * 100.0:.2f}%" for value in values]
        colours = [
            "rgba(0, 0, 0, 0)"
            if np.isnan(value)
            else PALETTE[position % len(PALETTE)]
            for value in values
        ]
        figure.add_trace(
            go.Bar(
                name=name,
                x=labels,
                y=values * 100.0,
                marker={"color": colours},
                customdata=customdata,
                hovertemplate=(
                    f"{name}<br>%{{x}}<br>"
                    "Risk contribution: %{customdata}<extra></extra>"
                ),
            )
        )
    figure.update_layout(barmode="group")
    figure = _base_layout(
        figure,
        title=title,
        showlegend=True,
        hovermode="closest",
        y_title="Risk contribution (%)",
    )
    figure.update_yaxes(ticksuffix="%")
    return figure
