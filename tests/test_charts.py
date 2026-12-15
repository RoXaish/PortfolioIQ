"""Tests for Phase 03 Plotly chart builders."""

from __future__ import annotations

import ast
import inspect
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest

from portfolioiq import charts


def _dates() -> pd.DatetimeIndex:
    return pd.to_datetime(
        ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"]
    )


def _contributions() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "weight": [0.5, 0.3, 0.2],
            "annualised_volatility": [0.2, 0.3, 0.25],
            "marginal_risk_contribution": [0.1, 0.2, -0.05],
            "component_risk_contribution": [0.05, 0.06, -0.01],
            "percent_risk_contribution": [0.5, 0.6, -0.1],
        },
        index=pd.Index(["AAA", "BBB", "CCC"], name="asset"),
    )


def test_charts_module_has_no_streamlit_dependency() -> None:
    source = Path(inspect.getfile(charts)).read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported_modules: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported_modules.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            imported_modules.append(node.module)
    assert not any(
        module == "streamlit" or module.startswith("streamlit.")
        for module in imported_modules
    )


def test_portfolio_wealth_figure_builds_line_chart() -> None:
    wealth = pd.Series([100.0, 101.5, 99.0], index=_dates()[:3])

    figure = charts.portfolio_wealth_figure(wealth)

    assert isinstance(figure, go.Figure)
    assert len(figure.data) == 1
    trace = figure.data[0]
    assert trace.type == "scatter"
    assert trace.mode == "lines"
    assert np.allclose(trace.y, wealth.to_numpy())
    assert "%{x|%Y-%m-%d}" in trace.hovertemplate
    assert "Wealth index" in trace.hovertemplate
    assert figure.layout.height == 380
    assert figure.layout.plot_bgcolor == "white"


def test_normalised_assets_figure_normalises_each_asset() -> None:
    prices = pd.DataFrame(
        {
            "Date": _dates(),
            "AAA": [100.0, 110.0, 90.0, 95.0],
            "BBB": [50.0, 55.0, 52.5, 60.0],
        }
    )

    figure = charts.normalised_assets_figure(prices)

    assert len(figure.data) == 2
    assert list(figure.data[0].x) == list(_dates())
    assert np.allclose(figure.data[0].y, [100.0, 110.0, 90.0, 95.0])
    assert np.allclose(figure.data[1].y, [100.0, 110.0, 105.0, 120.0])
    assert figure.data[0].name == "AAA"
    assert figure.layout.showlegend is True


def test_normalised_assets_figure_rejects_empty_frame() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        charts.normalised_assets_figure(pd.DataFrame())


def test_normalised_assets_figure_rejects_date_only_frame() -> None:
    with pytest.raises(ValueError, match="at least one asset"):
        charts.normalised_assets_figure(pd.DataFrame({"Date": _dates()}))


def test_normalised_assets_figure_rejects_zero_rows() -> None:
    with pytest.raises(ValueError, match="at least one observation"):
        charts.normalised_assets_figure(
            pd.DataFrame({"AAA": pd.Series([], dtype="float64")})
        )


def test_drawdown_figure_uses_percent_units() -> None:
    drawdown = pd.Series([0.0, -0.05, -0.12], index=_dates()[:3])

    figure = charts.drawdown_figure(drawdown)

    assert np.allclose(figure.data[0].y, [0.0, -5.0, -12.0])
    assert figure.data[0].fill == "tozeroy"
    assert figure.layout.yaxis.ticksuffix == "%"
    assert "Drawdown" in figure.data[0].hovertemplate


def test_return_distribution_figure_uses_percent_histogram() -> None:
    returns = pd.Series([0.01, -0.02, 0.015, 0.0], index=_dates())

    figure = charts.return_distribution_figure(returns)

    assert figure.data[0].type == "histogram"
    assert np.allclose(figure.data[0].x, [1.0, -2.0, 1.5, 0.0])
    assert figure.data[0].nbinsx == 50
    assert figure.layout.xaxis.ticksuffix == "%"


def test_investment_value_figure_preserves_values() -> None:
    values = pd.Series([100000.0, 105000.0, 98000.0], index=_dates()[:3])

    figure = charts.investment_value_figure(values)

    assert np.allclose(figure.data[0].y, values.to_numpy())
    assert figure.data[0].fill == "tozeroy"
    assert figure.layout.yaxis.tickprefix == "₹"
    assert "₹%{y" in figure.data[0].hovertemplate


def test_allocation_donut_figure_uses_pie_with_hole() -> None:
    weights = pd.Series({"AAA": 0.5, "BBB": 0.3, "CCC": 0.2})

    figure = charts.allocation_donut_figure(weights)

    trace = figure.data[0]
    assert trace.type == "pie"
    assert list(trace.labels) == ["AAA", "BBB", "CCC"]
    assert np.allclose(trace.values, [0.5, 0.3, 0.2])
    assert trace.hole == 0.55
    assert trace.sort is False


def test_risk_contribution_figure_preserves_negative_and_missing() -> None:
    contributions = _contributions()
    contributions.loc["CCC", "percent_risk_contribution"] = np.nan

    figure = charts.risk_contribution_figure(contributions)

    trace = figure.data[0]
    assert trace.type == "bar"
    assert trace.orientation == "h"
    assert np.isclose(trace.x[0], 50.0)
    assert np.isnan(trace.x[2])
    assert list(trace.customdata) == ["50.00%", "60.00%", "N/A"]
    assert trace.marker.color[0] == charts.POSITIVE
    assert trace.marker.color[2] == "rgba(0, 0, 0, 0)"


def test_risk_contribution_figure_marks_negative_contribution() -> None:
    figure = charts.risk_contribution_figure(_contributions())

    trace = figure.data[0]
    assert trace.marker.color[2] == charts.NEGATIVE
    assert trace.customdata[2] == "-10.00%"


def test_risk_contribution_figure_rejects_missing_column() -> None:
    with pytest.raises(ValueError, match="percent_risk_contribution"):
        charts.risk_contribution_figure(pd.DataFrame({"weight": [1.0]}))


def test_weight_vs_risk_figure_compares_two_bars() -> None:
    figure = charts.weight_vs_risk_figure(_contributions())

    assert len(figure.data) == 2
    assert figure.data[0].name == "Weight"
    assert figure.data[1].name == "Risk contribution"
    assert np.allclose(figure.data[0].y, [50.0, 30.0, 20.0])
    assert np.allclose(figure.data[1].y, [50.0, 60.0, -10.0])
    assert figure.layout.barmode == "group"


def test_weight_vs_risk_figure_rejects_missing_columns() -> None:
    with pytest.raises(ValueError, match="weight"):
        charts.weight_vs_risk_figure(
            pd.DataFrame({"percent_risk_contribution": [1.0]})
        )


def test_correlation_heatmap_uses_fixed_diverging_scale() -> None:
    correlation = pd.DataFrame(
        [[1.0, -0.4, np.nan], [-0.4, 1.0, 0.25], [np.nan, 0.25, 1.0]],
        index=["AAA", "BBB", "CCC"],
        columns=["AAA", "BBB", "CCC"],
    )

    figure = charts.correlation_heatmap_figure(correlation)

    trace = figure.data[0]
    assert trace.type == "heatmap"
    assert trace.zmin == -1.0
    assert trace.zmax == 1.0
    assert trace.zmid == 0.0
    assert trace.colorscale is not None
    assert list(trace.x) == ["AAA", "BBB", "CCC"]
    assert list(trace.y) == ["AAA", "BBB", "CCC"]
    assert trace.text[0][2] == "N/A"
    assert trace.text[2][0] == "N/A"
    assert trace.text[0][1] == "-0.40"
    assert figure.layout.yaxis.autorange == "reversed"
    assert "%{text}" in trace.hovertemplate


def test_correlation_heatmap_rejects_empty_frame() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        charts.correlation_heatmap_figure(pd.DataFrame())


def test_chart_builders_do_not_mutate_inputs() -> None:
    wealth = pd.Series([100.0, 102.0, 101.0], index=_dates()[:3])
    wealth_snapshot = wealth.copy()
    contributions = _contributions()
    contributions_snapshot = contributions.copy()
    correlation = pd.DataFrame(
        [[1.0, 0.2], [0.2, 1.0]], index=["AAA", "BBB"], columns=["AAA", "BBB"]
    )
    correlation_snapshot = correlation.copy()

    charts.portfolio_wealth_figure(wealth)
    charts.risk_contribution_figure(contributions)
    charts.weight_vs_risk_figure(contributions)
    charts.correlation_heatmap_figure(correlation)

    pd.testing.assert_series_equal(wealth, wealth_snapshot)
    pd.testing.assert_frame_equal(contributions, contributions_snapshot)
    pd.testing.assert_frame_equal(correlation, correlation_snapshot)


def test_efficient_frontier_figure_plots_curve_cloud_and_highlights() -> None:
    frontier = pd.DataFrame(
        {
            "expected_return": [0.08, 0.10, 0.12],
            "volatility": [0.10, 0.13, 0.18],
            "target_return": [0.08, 0.10, 0.12],
            "sharpe_ratio": [0.6, 0.7, 0.5],
        }
    )
    cloud = pd.DataFrame(
        {
            "expected_return": [0.09, np.nan, 0.11],
            "volatility": [0.12, 0.14, np.inf],
            "sharpe_ratio": [0.5, np.nan, np.nan],
        }
    )

    figure = charts.efficient_frontier_figure(
        frontier,
        random_portfolios=cloud,
        highlights={"Current": (0.11, 0.07), "Optimised": (0.12, 0.09)},
    )

    assert len(figure.data) == 4
    assert figure.data[0].name == "Random portfolios"
    assert np.allclose(figure.data[0].x, [12.0])
    assert np.allclose(figure.data[0].y, [9.0])
    assert figure.data[1].name == "Efficient frontier"
    assert np.allclose(figure.data[1].x, [10.0, 13.0, 18.0])
    assert np.allclose(figure.data[1].y, [8.0, 10.0, 12.0])
    assert figure.data[2].name == "Current"
    assert figure.data[3].name == "Optimised"
    assert figure.layout.xaxis.ticksuffix == "%"


def test_efficient_frontier_figure_validates_inputs() -> None:
    with pytest.raises(ValueError, match="frontier"):
        charts.efficient_frontier_figure(pd.DataFrame({"expected_return": [0.1]}))
    with pytest.raises(ValueError, match="at least one point"):
        charts.efficient_frontier_figure(
            pd.DataFrame({"expected_return": [], "volatility": []})
        )
    with pytest.raises(ValueError, match="finite"):
        charts.efficient_frontier_figure(
            pd.DataFrame({"expected_return": [np.nan], "volatility": [0.1]})
        )
    with pytest.raises(ValueError, match="random_portfolios"):
        charts.efficient_frontier_figure(
            pd.DataFrame({"expected_return": [0.1], "volatility": [0.1]}),
            random_portfolios=pd.DataFrame({"expected_return": [0.1]}),
        )
    with pytest.raises(ValueError, match="finite"):
        charts.efficient_frontier_figure(
            pd.DataFrame({"expected_return": [0.1], "volatility": [0.1]}),
            highlights={"Bad": (np.nan, 0.1)},
        )
    with pytest.raises(ValueError, match="each highlighted point"):
        charts.efficient_frontier_figure(
            pd.DataFrame({"expected_return": [0.1], "volatility": [0.1]}),
            highlights={"Bad": (0.1,)},
        )


def test_allocation_comparison_figure_uses_grouped_percent_bars() -> None:
    allocations = pd.DataFrame(
        {"Current": [0.5, 0.3, 0.2], "Optimised": [0.2, 0.5, 0.3]},
        index=["AAA", "BBB", "CCC"],
    )

    figure = charts.allocation_comparison_figure(allocations)

    assert len(figure.data) == 2
    assert figure.data[0].name == "Current"
    assert figure.data[1].name == "Optimised"
    assert np.allclose(figure.data[0].y, [50.0, 30.0, 20.0])
    assert np.allclose(figure.data[1].y, [20.0, 50.0, 30.0])
    assert figure.layout.barmode == "group"
    assert figure.layout.yaxis.ticksuffix == "%"


def test_allocation_comparison_figure_validates_inputs() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        charts.allocation_comparison_figure(pd.DataFrame())
    with pytest.raises(ValueError, match="at least one asset"):
        charts.allocation_comparison_figure(pd.DataFrame({"A": []}))
    with pytest.raises(ValueError, match="finite"):
        charts.allocation_comparison_figure(
            pd.DataFrame({"Current": [0.5, np.nan]}, index=["AAA", "BBB"])
        )


def test_risk_contribution_comparison_figure_preserves_missing_values() -> None:
    current = _contributions()
    optimised = _contributions().copy()
    optimised.loc["CCC", "percent_risk_contribution"] = np.nan

    figure = charts.risk_contribution_comparison_figure(current, optimised)

    assert len(figure.data) == 2
    assert figure.data[0].name == "Current"
    assert np.allclose(figure.data[0].y, [50.0, 60.0, -10.0])
    assert np.isnan(figure.data[1].y[2])
    assert figure.data[1].customdata[2] == "N/A"
    assert figure.data[1].marker.color[2] == "rgba(0, 0, 0, 0)"
    assert figure.layout.barmode == "group"


def test_risk_contribution_comparison_requires_column() -> None:
    with pytest.raises(ValueError, match="percent_risk_contribution"):
        charts.risk_contribution_comparison_figure(
            pd.DataFrame({"weight": [1.0]}),
            _contributions(),
        )


def test_phase04_chart_builders_do_not_mutate_inputs() -> None:
    frontier = pd.DataFrame({"expected_return": [0.1, 0.2], "volatility": [0.1, 0.2]})
    frontier_snapshot = frontier.copy()
    allocations = pd.DataFrame({"Current": [0.5, 0.5]}, index=["AAA", "BBB"])
    allocations_snapshot = allocations.copy()
    current = _contributions()
    current_snapshot = current.copy()

    charts.efficient_frontier_figure(frontier)
    charts.allocation_comparison_figure(allocations)
    charts.risk_contribution_comparison_figure(current, current)

    pd.testing.assert_frame_equal(frontier, frontier_snapshot)
    pd.testing.assert_frame_equal(allocations, allocations_snapshot)
    pd.testing.assert_frame_equal(current, current_snapshot)


def test_benchmark_wealth_figure_plots_portfolio_and_benchmark() -> None:
    portfolio = pd.Series([100.0, 105.0, 103.0], index=_dates()[:3])
    benchmark = pd.Series([100.0, 101.0, 102.0], index=_dates()[:3])

    figure = charts.benchmark_wealth_figure(
        portfolio, benchmark, benchmark_label="Nifty 50 TRI"
    )

    assert len(figure.data) == 2
    assert figure.data[0].name == "Portfolio"
    assert figure.data[1].name == "Nifty 50 TRI"
    assert np.allclose(figure.data[0].y, [100.0, 105.0, 103.0])
    assert np.allclose(figure.data[1].y, [100.0, 101.0, 102.0])
    assert "Wealth index" in figure.data[0].hovertemplate
    assert figure.layout.showlegend is True
    assert "Nifty 50 TRI" in figure.layout.title.text


def test_benchmark_wealth_figure_aligns_series_without_filling() -> None:
    portfolio = pd.Series([100.0, 105.0, 103.0], index=_dates()[:3])
    benchmark = pd.Series([101.0, 102.0], index=_dates()[1:3])

    figure = charts.benchmark_wealth_figure(portfolio, benchmark)

    assert list(figure.data[0].x) == list(_dates()[1:3])
    assert np.allclose(figure.data[0].y, [105.0, 103.0])
    assert np.allclose(figure.data[1].y, [101.0, 102.0])


def test_benchmark_wealth_figure_rejects_no_shared_dates() -> None:
    with pytest.raises(ValueError, match="share at least one"):
        charts.benchmark_wealth_figure(
            pd.Series([100.0, 101.0], index=_dates()[:2]),
            pd.Series([100.0, 101.0], index=_dates()[2:]),
        )


def test_relative_wealth_figure_uses_percent_and_zero_line() -> None:
    relative = pd.Series([0.0, 0.015, -0.02], index=_dates()[:3])

    figure = charts.relative_wealth_figure(relative, benchmark_label="Custom")

    assert np.allclose(figure.data[0].y, [0.0, 1.5, -2.0])
    assert figure.layout.yaxis.ticksuffix == "%"
    assert "Relative wealth" in figure.data[0].hovertemplate
    assert figure.layout.shapes[0].y0 == 0.0
    assert "Custom" in figure.layout.title.text


def test_comparative_drawdown_figure_uses_percent_paths() -> None:
    portfolio = pd.Series([0.0, -0.05, -0.1], index=_dates()[:3])
    benchmark = pd.Series([0.0, -0.02, -0.04], index=_dates()[:3])

    figure = charts.comparative_drawdown_figure(
        portfolio, benchmark, benchmark_label="Benchmark"
    )

    assert len(figure.data) == 2
    assert np.allclose(figure.data[0].y, [0.0, -5.0, -10.0])
    assert np.allclose(figure.data[1].y, [0.0, -2.0, -4.0])
    assert figure.data[1].line.dash == "dot"
    assert figure.layout.yaxis.ticksuffix == "%"


def test_rolling_benchmark_figure_beta_and_tracking_error() -> None:
    rolling = pd.DataFrame(
        {
            "beta": [0.9, 1.1, np.nan],
            "tracking_error": [0.02, 0.03, np.nan],
            "information_ratio": [0.5, 0.4, np.nan],
            "correlation": [0.8, 0.7, np.nan],
        },
        index=_dates()[:3],
    )

    beta_figure = charts.rolling_benchmark_figure(rolling, metric="beta")
    assert np.allclose(beta_figure.data[0].y, [0.9, 1.1, np.nan], equal_nan=True)
    assert beta_figure.data[0].connectgaps is False
    assert beta_figure.layout.shapes[0].y0 == 1.0
    assert "Beta = 1" in beta_figure.layout.annotations[0].text

    te_figure = charts.rolling_benchmark_figure(rolling, metric="tracking_error")
    assert np.allclose(te_figure.data[0].y, [2.0, 3.0, np.nan], equal_nan=True)
    assert te_figure.layout.yaxis.ticksuffix == "%"
    assert te_figure.layout.shapes[0].y0 == 0.0


def test_rolling_benchmark_figure_validates_inputs() -> None:
    with pytest.raises(ValueError, match="DataFrame containing"):
        charts.rolling_benchmark_figure(pd.Series([1.0]), metric="beta")
    with pytest.raises(ValueError, match="DataFrame containing"):
        charts.rolling_benchmark_figure(pd.DataFrame({"other": [1.0]}), metric="beta")
    with pytest.raises(ValueError, match="Unsupported rolling metric"):
        charts.rolling_benchmark_figure(pd.DataFrame({"sharpe": [1.0]}), metric="sharpe")


def test_phase05_chart_builders_do_not_mutate_inputs() -> None:
    portfolio = pd.Series([100.0, 105.0, 103.0], index=_dates()[:3])
    benchmark = pd.Series([100.0, 101.0, 102.0], index=_dates()[:3])
    relative_snapshot = portfolio.copy()
    rolling = pd.DataFrame(
        {
            "beta": [0.9, 1.1],
            "tracking_error": [0.02, 0.03],
            "information_ratio": [0.5, 0.4],
            "correlation": [0.8, 0.7],
        },
        index=_dates()[:2],
    )
    rolling_snapshot = rolling.copy()

    charts.benchmark_wealth_figure(portfolio, benchmark)
    charts.relative_wealth_figure(relative_snapshot)
    charts.comparative_drawdown_figure(portfolio, benchmark)
    charts.rolling_benchmark_figure(rolling, metric="beta")

    pd.testing.assert_series_equal(relative_snapshot, portfolio)
    pd.testing.assert_frame_equal(rolling, rolling_snapshot)


def test_stress_contribution_figure_builds_percent_scaled_bars() -> None:
    contributions = pd.Series(
        {"AAA": -0.12, "BBB": 0.04, "CCC": np.nan},
        name="contribution",
    )

    figure = charts.stress_contribution_figure(contributions)

    assert isinstance(figure, go.Figure)
    trace = figure.data[0]
    assert trace.type == "bar"
    assert trace.orientation == "h"
    assert np.allclose(trace.x, [-12.0, 4.0, np.nan], equal_nan=True)
    assert list(trace.y) == ["AAA", "BBB", "CCC"]
    assert trace.marker.color[0] == charts.NEGATIVE
    assert trace.marker.color[1] == charts.POSITIVE
    assert trace.marker.color[2] == "rgba(0, 0, 0, 0)"
    assert list(trace.customdata) == ["-12.00%", "+4.00%", "N/A"]
    assert figure.layout.xaxis.ticksuffix == "%"
    assert figure.layout.shapes[0].x0 == 0.0
    assert "Shock contribution" in trace.hovertemplate


def test_stress_contribution_figure_rejects_empty_and_does_not_mutate() -> None:
    with pytest.raises(ValueError, match="at least one asset"):
        charts.stress_contribution_figure(pd.Series(dtype="float64"))

    contributions = pd.Series({"AAA": -0.12, "BBB": 0.04})
    snapshot = contributions.copy()
    charts.stress_contribution_figure(contributions, title="Custom title")
    pd.testing.assert_series_equal(contributions, snapshot)
