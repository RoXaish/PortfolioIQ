"""PortfolioIQ — Investment Portfolio & Risk Analyzer (Phase 07 dashboard)."""

from __future__ import annotations

import hashlib
import math

import pandas as pd
import streamlit as st

from portfolioiq.benchmark import (
    ROLLING_METRIC_LABELS,
    ROLLING_WINDOW_OPTIONS,
    BenchmarkError,
    build_benchmark_comparison,
    rolling_benchmark_metrics,
)
from portfolioiq.charts import (
    allocation_comparison_figure,
    allocation_donut_figure,
    benchmark_wealth_figure,
    comparative_drawdown_figure,
    correlation_heatmap_figure,
    drawdown_figure,
    efficient_frontier_figure,
    investment_value_figure,
    normalised_assets_figure,
    portfolio_wealth_figure,
    relative_wealth_figure,
    return_distribution_figure,
    risk_contribution_comparison_figure,
    risk_contribution_figure,
    rolling_benchmark_figure,
    stress_contribution_figure,
    weight_vs_risk_figure,
)
from portfolioiq.data import (
    ASSET_PRICE_TEMPLATE_FILENAME,
    BENCHMARK_LABEL_OPTIONS,
    BENCHMARK_TEMPLATE_FILENAME,
    SYNTHETIC_BENCHMARK_COLUMN,
    SYNTHETIC_SERIES_DESCRIPTIONS,
    DataValidationError,
    PriceDataset,
    asset_price_template_csv,
    benchmark_template_csv,
    load_benchmark_csv,
    load_demo_dataset,
    load_price_csv,
)
from portfolioiq.metrics import (
    MetricError,
    drawdown_series,
    metrics_summary,
)
from portfolioiq.optimization import (
    DEFAULT_FRONTIER_POINTS,
    DEFAULT_RANDOM_PORTFOLIOS,
    OptimizationError,
    compare_portfolio_allocations,
    efficient_frontier,
    estimate_moments,
    generate_random_portfolios,
    maximum_sharpe_portfolio,
    minimum_variance_portfolio,
    target_return_portfolio,
)
from portfolioiq.portfolio import (
    PortfolioAnalysis,
    PortfolioError,
    WeightValidationError,
    build_portfolio_analysis,
    equal_weights,
    validate_weights,
)
from portfolioiq.reports import (
    HISTORICAL_MODE_LABEL,
    HYPOTHETICAL_MODE_LABEL,
    REPORT_FILENAME,
    ZIP_FILENAME,
    OptimisationReportData,
    ReportContext,
    ReportError,
    StressReportData,
    available_csv_filenames,
    build_export_bundle,
    describe_report_contents,
)
from portfolioiq.stress import (
    CUSTOM_SCENARIO_LABEL,
    HYPOTHETICAL_SCENARIO_DESCRIPTIONS,
    HYPOTHETICAL_SCENARIO_LABELS,
    HYPOTHETICAL_SCENARIO_SHOCKS,
    StressError,
    analyze_historical_period,
    apply_hypothetical_shock,
)

PERCENT_METRIC_COLUMNS = (
    "total_return",
    "cagr",
    "annualised_volatility",
    "max_drawdown",
)
RATIO_METRIC_COLUMNS = ("annualised_sharpe",)

COLUMN_LABELS = {
    "total_return": "Total Return",
    "cagr": "CAGR",
    "annualised_volatility": "Annualised Volatility",
    "annualised_sharpe": "Annualised Sharpe",
    "max_drawdown": "Maximum Drawdown",
    "return_observations": "Return Observations",
    "start_date": "Start Date",
    "end_date": "End Date",
}

OPTIMISATION_STRATEGIES = (
    "Minimum variance",
    "Maximum Sharpe",
    "Target return",
)


def _format_metrics(summary: pd.DataFrame) -> pd.DataFrame:
    """Format a decimal-based metrics summary for display (presentation only)."""
    display = pd.DataFrame(index=summary.index)
    for column in summary.columns:
        label = COLUMN_LABELS[column]
        if column in PERCENT_METRIC_COLUMNS:
            display[label] = summary[column].map(
                lambda value: "N/A" if pd.isna(value) else f"{value * 100:.2f}%"
            )
        elif column in RATIO_METRIC_COLUMNS:
            display[label] = summary[column].map(
                lambda value: "N/A" if pd.isna(value) else f"{value:.2f}"
            )
        elif column == "return_observations":
            display[label] = summary[column].astype("int64")
        else:
            display[label] = summary[column].dt.date.astype(str)
    return display


def _format_percent(value: float) -> str:
    """Format a decimal as a percentage or N/A when undefined."""
    return "N/A" if pd.isna(value) else f"{value * 100:.2f}%"


def _format_ratio(value: float) -> str:
    """Format a ratio or N/A when undefined."""
    return "N/A" if pd.isna(value) else f"{value:.2f}"


def _format_decimal(value: float) -> str:
    """Format a decimal volatility contribution or N/A when undefined."""
    return "N/A" if pd.isna(value) else f"{value:.6f}"


def _format_inr(value: float) -> str:
    """Format a simulated INR amount (no currency conversion is implied)."""
    return f"INR {value:,.0f}"


def _format_signed_inr(value: float) -> str:
    """Format a signed simulated INR amount or N/A when undefined."""
    return "N/A" if pd.isna(value) else f"INR {value:+,.0f}"


def _hash_key(*parts: str) -> str:
    """Return a short deterministic key for session-state namespacing."""
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:12]


def _dataset_signature(dataset: PriceDataset) -> str:
    """Return a stable signature so widget state resets when the dataset changes."""
    return _hash_key(
        dataset.source_name,
        str(dataset.start_date),
        str(dataset.end_date),
        ",".join(dataset.asset_names),
        str(dataset.is_synthetic),
    )


def _render_dataset_overview(dataset: PriceDataset) -> None:
    """Render dataset dates, observation count, and available identifiers."""
    col1, col2, col3 = st.columns(3)
    col1.metric("Start Date", dataset.start_date.date().isoformat())
    col2.metric("End Date", dataset.end_date.date().isoformat())
    col3.metric("Observations", f"{dataset.observation_count}")

    st.markdown(f"**Asset identifiers:** {', '.join(dataset.asset_names)}")
    if dataset.benchmark is not None:
        st.caption(
            f"Designated benchmark: `{dataset.benchmark.name}` "
            "(excluded from the investable asset set)."
        )
    else:
        st.caption(
            "No benchmark designated. Benchmark comparison is unavailable until an "
            "in-file column or separate benchmark CSV is supplied."
        )


def _render_disclaimers(dataset: PriceDataset) -> None:
    """Render synthetic/upload disclosure plus frequency and performance caveats."""
    if dataset.is_synthetic:
        st.caption(
            "Synthetic data disclosure: every series in this demo, including "
            f"`{SYNTHETIC_BENCHMARK_COLUMN}`, is a fictional simulated trajectory and "
            "NOT actual Nifty 50 or stock market history."
        )
    else:
        st.caption(
            "Uploaded data disclosure: this application displays the series exactly as "
            "supplied. A designated benchmark is not assumed to be the actual Nifty 50 "
            "or any real index unless you explicitly provided such data."
        )
    st.caption(
        "Daily-frequency assumption: returns are calculated from consecutive daily "
        "observations. Portfolio returns assume constant target weights with daily "
        "rebalancing and exclude transaction costs, taxes, and slippage."
    )
    st.caption(
        "Historical performance—real or synthetic—is not indicative of future results."
    )


def _render_demo_preview(dataset: PriceDataset) -> None:
    """Show a small synthetic preview and the series dictionary without clutter."""
    with st.expander("Synthetic dataset preview (first 10 rows)"):
        st.dataframe(dataset.prices.head(10), width="stretch", hide_index=True)
        if dataset.benchmark is not None:
            benchmark_preview = dataset.benchmark.head(10).rename("Benchmark").reset_index()
            st.dataframe(benchmark_preview, width="stretch", hide_index=True)
        dictionary = pd.DataFrame(
            [
                {"Identifier": name, "Description": description}
                for name, description in SYNTHETIC_SERIES_DESCRIPTIONS.items()
            ]
        )
        st.dataframe(dictionary, width="stretch", hide_index=True)


def _load_uploaded_dataset(
    uploaded_prices, uploaded_benchmark, benchmark_column: str | None
) -> PriceDataset | None:
    """Validate uploaded files and return a dataset, or show errors and return None."""
    try:
        dataset = load_price_csv(uploaded_prices, benchmark_column=benchmark_column)
    except DataValidationError as exc:
        st.error(f"Asset price validation failed: {exc}")
        return None

    if uploaded_benchmark is not None:
        try:
            benchmark_frame = load_benchmark_csv(uploaded_benchmark)
        except DataValidationError as exc:
            st.error(f"Benchmark validation failed: {exc}")
            return None

        benchmark_name = benchmark_frame.columns[1]
        benchmark = benchmark_frame.set_index("Date")[benchmark_name]
        if dataset.benchmark is not None:
            st.info(
                "Both an in-file benchmark column and a separate benchmark CSV were "
                "provided. The separate benchmark file takes precedence."
            )
        dataset = PriceDataset(
            prices=dataset.prices,
            benchmark=benchmark,
            source_name=dataset.source_name,
            is_synthetic=False,
        )
    return dataset


def _render_equal_allocation(selected_assets: list[str]) -> pd.Series:
    """Render equal-weight allocation context and return validated weights."""
    weights = equal_weights(selected_assets)
    per_asset = 100.0 / len(selected_assets)
    st.caption(
        f"Equal weight: {per_asset:.2f}% per asset across {len(selected_assets)} "
        "asset(s)."
    )
    st.caption("Allocation total: 100.00% | Remaining unallocated: 0.00%")
    return weights


def _render_custom_allocation(
    selected_assets: list[str], dataset_signature: str
) -> pd.Series | None:
    """Render the editable custom allocation table and return applied weights."""
    selection_key = _hash_key(dataset_signature, *selected_assets)
    state_key = f"applied_weights_{selection_key}"
    version_key = f"applied_weights_version_{selection_key}"
    version = int(st.session_state.get(version_key, 0))

    applied = st.session_state.get(state_key)
    if applied is not None:
        try:
            base_weights = validate_weights(applied, selected_assets)
        except WeightValidationError:
            st.session_state.pop(state_key, None)
            applied = None
            base_weights = equal_weights(selected_assets)
    else:
        base_weights = equal_weights(selected_assets)

    editor_source = pd.DataFrame(
        {
            "Asset": list(selected_assets),
            "Weight (%)": base_weights.loc[list(selected_assets)].to_numpy(dtype=float)
            * 100.0,
        }
    )
    edited = st.data_editor(
        editor_source,
        hide_index=True,
        width="stretch",
        disabled=["Asset"],
        key=f"weights_editor_{selection_key}_{version}",
        column_config={
            "Weight (%)": st.column_config.NumberColumn(
                min_value=0.0,
                max_value=100.0,
                step=1.0,
                format="%.2f",
            )
        },
    )
    raw_weights = {
        str(row["Asset"]): float(row["Weight (%)"]) for _, row in edited.iterrows()
    }
    total = float(sum(raw_weights.values()))
    remaining = 100.0 - total
    if abs(remaining) < 0.005:
        remaining = 0.0

    col_total, col_remaining = st.columns(2)
    col_total.metric("Allocation total", f"{total:.2f}%")
    col_remaining.metric("Remaining unallocated", f"{remaining:.2f}%")
    if abs(remaining) > 0.005:
        st.warning(
            "Allocation does not total 100%. Adjust the weights before applying; "
            "weights are never silently redistributed."
        )

    apply_col, reset_col = st.columns(2)
    if apply_col.button(
        "Apply custom weights",
        type="primary",
        key=f"apply_weights_{selection_key}_{version}",
    ):
        try:
            validated = validate_weights(
                {asset: value / 100.0 for asset, value in raw_weights.items()},
                selected_assets,
            )
        except WeightValidationError as exc:
            st.error(f"Invalid allocation: {exc}")
            return None
        st.session_state[state_key] = validated.to_dict()
        st.session_state[version_key] = version + 1
        st.rerun()

    if reset_col.button(
        "Reset to equal weights",
        key=f"reset_weights_{selection_key}_{version}",
    ):
        st.session_state[state_key] = equal_weights(selected_assets).to_dict()
        st.session_state[version_key] = version + 1
        st.rerun()

    if applied is None:
        st.info(
            "Enter weights totalling 100% and click Apply custom weights to calculate "
            "portfolio analytics."
        )
        return None

    st.caption("Portfolio analytics use the last applied allocation.")
    return validate_weights(applied, selected_assets)


def _apply_pending_allocation(
    dataset_signature: str, selected_assets: list[str]
) -> None:
    """Apply a requested allocation before allocation widgets are instantiated."""
    pending_key = f"pending_allocation_{dataset_signature}"
    pending = st.session_state.pop(pending_key, None)
    if pending is None:
        return
    mode, weights = pending
    if weights is not None and selected_assets:
        selection_key = _hash_key(dataset_signature, *selected_assets)
        try:
            validated = validate_weights(weights, selected_assets)
        except WeightValidationError:
            return
        state_key = f"applied_weights_{selection_key}"
        version_key = f"applied_weights_version_{selection_key}"
        version = int(st.session_state.get(version_key, 0))
        st.session_state[state_key] = validated.to_dict()
        st.session_state[version_key] = version + 1
    st.session_state[f"allocation_mode_{dataset_signature}"] = mode


def _request_pending_allocation(
    dataset_signature: str, mode: str, weights: dict[str, float] | None = None
) -> None:
    """Queue an explicit allocation change and rerun before widgets are built."""
    st.session_state[f"pending_allocation_{dataset_signature}"] = (mode, weights)
    st.rerun()


def _render_overview(
    dataset: PriceDataset,
    analysis: PortfolioAnalysis,
    *,
    risk_free_rate_pct: float,
    initial_investment: float,
) -> None:
    """Render the overview tab."""
    _render_dataset_overview(dataset)
    _render_disclaimers(dataset)
    if dataset.is_synthetic:
        _render_demo_preview(dataset)

    performance = analysis.performance
    columns = st.columns(5)
    columns[0].metric("Total Return", _format_percent(performance["total_return"]))
    columns[1].metric("CAGR", _format_percent(performance["cagr"]))
    columns[2].metric(
        "Annualised Volatility", _format_percent(performance["annualised_volatility"])
    )
    columns[3].metric(
        "Sharpe Ratio", _format_ratio(performance["annualised_sharpe"])
    )
    columns[4].metric(
        "Maximum Drawdown", _format_percent(performance["max_drawdown"])
    )
    st.caption(
        f"Analysis period: {analysis.start_date.date()} to {analysis.end_date.date()} | "
        f"Risk-free rate: {risk_free_rate_pct:.2f}% (illustrative) | "
        f"Data source: {dataset.source_name} | Rebalancing: daily target weights"
    )

    st.plotly_chart(
        portfolio_wealth_figure(analysis.wealth),
        width="stretch",
        key="overview_wealth_chart",
    )

    left, right = st.columns(2)
    with left:
        st.plotly_chart(
            allocation_donut_figure(analysis.weights),
            width="stretch",
            key="overview_allocation_chart",
        )
    with right:
        allocation_table = pd.DataFrame(
            {
                "Asset": [str(asset) for asset in analysis.weights.index],
                "Target Weight": [
                    f"{value * 100:.2f}%" for value in analysis.weights.to_numpy()
                ],
            }
        )
        st.dataframe(allocation_table, hide_index=True, width="stretch")
        st.caption(
            "Target weights are held constant through daily rebalancing in this "
            "historical simulation."
        )

    investment_values = analysis.wealth / analysis.wealth.iloc[0] * initial_investment
    final_value = float(investment_values.iloc[-1])
    st.info(
        f"Hypothetical simulation: {_format_inr(initial_investment)} invested at the "
        f"start would be {_format_inr(final_value)} at the end of this historical "
        "period. This is a simulation, not an actual investment result."
    )


def _render_performance(
    analysis: PortfolioAnalysis,
    asset_prices: pd.DataFrame,
    initial_investment: float,
) -> None:
    """Render the performance tab."""
    st.caption(
        "Review portfolio wealth, normalised asset performance, drawdowns, the return "
        "distribution, and the simulated investment value over the analysis period."
    )
    st.plotly_chart(
        portfolio_wealth_figure(analysis.wealth),
        width="stretch",
        key="performance_wealth_chart",
    )
    st.plotly_chart(
        normalised_assets_figure(asset_prices),
        width="stretch",
        key="performance_normalised_chart",
    )
    st.plotly_chart(
        drawdown_figure(drawdown_series(analysis.wealth)),
        width="stretch",
        key="performance_drawdown_chart",
    )
    st.plotly_chart(
        return_distribution_figure(analysis.portfolio_returns),
        width="stretch",
        key="performance_distribution_chart",
    )

    investment_values = analysis.wealth / analysis.wealth.iloc[0] * initial_investment
    st.plotly_chart(
        investment_value_figure(investment_values),
        width="stretch",
        key="performance_investment_chart",
    )

    performance = analysis.performance
    columns = st.columns(2)
    columns[0].metric(
        "Historical Arithmetic Annualised Return (estimate)",
        _format_percent(performance["arithmetic_annualised_return"]),
    )
    columns[1].metric(
        "Return Observations", f"{int(performance['return_observations'])}"
    )
    st.caption(
        "The arithmetic estimate is the mean daily portfolio return multiplied by 252. "
        "It is a historical estimate, not a forecast, and differs from CAGR."
    )


def _render_risk(analysis: PortfolioAnalysis) -> None:
    """Render the risk and diversification tab."""
    st.caption(
        "Review annualised covariance, correlation, and risk-contribution statistics for "
        "the current target allocation."
    )
    st.markdown("**Annualised Covariance Matrix**")
    st.dataframe(
        analysis.covariance.map(lambda value: f"{value:.6f}"),
        width="stretch",
    )

    st.plotly_chart(
        correlation_heatmap_figure(analysis.correlation),
        width="stretch",
        key="risk_correlation_chart",
    )

    st.markdown("**Risk Contributions**")
    volatility = analysis.annualised_volatility
    if not math.isfinite(volatility) or volatility <= 0.0:
        st.warning(
            "Portfolio volatility is zero, so marginal and component risk "
            "contributions are undefined (N/A)."
        )
    else:
        st.plotly_chart(
            risk_contribution_figure(analysis.risk_contributions),
            width="stretch",
            key="risk_contribution_chart",
        )
        st.plotly_chart(
            weight_vs_risk_figure(analysis.risk_contributions),
            width="stretch",
            key="risk_weight_vs_risk_chart",
        )

    contributions = analysis.risk_contributions
    formatted = pd.DataFrame(index=contributions.index)
    formatted["Weight"] = [
        _format_percent(value) for value in contributions["weight"].to_numpy()
    ]
    formatted["Annualised Volatility"] = [
        _format_percent(value)
        for value in contributions["annualised_volatility"].to_numpy()
    ]
    formatted["Marginal Risk Contribution"] = [
        _format_decimal(value)
        for value in contributions["marginal_risk_contribution"].to_numpy()
    ]
    formatted["Component Risk Contribution"] = [
        _format_decimal(value)
        for value in contributions["component_risk_contribution"].to_numpy()
    ]
    formatted["Percentage Risk Contribution"] = [
        _format_percent(value)
        for value in contributions["percent_risk_contribution"].to_numpy()
    ]
    st.dataframe(formatted, width="stretch")

    diversification = analysis.diversification_ratio
    concentration = analysis.concentration
    columns = st.columns(3)
    columns[0].metric("Diversification Ratio", _format_ratio(diversification))
    columns[1].metric("HHI", f"{concentration['hhi']:.4f}")
    columns[2].metric(
        "Effective Holdings", f"{concentration['effective_holdings']:.2f}"
    )
    st.caption(
        "Diversification ratio = weighted average asset volatility / portfolio "
        "volatility. HHI and effective holdings measure allocation concentration, "
        "which is distinct from actual risk diversification."
    )
    st.caption(
        "Component contributions sum to portfolio volatility; percentage "
        "contributions sum to 100%. Negative contributions are preserved."
    )


def _render_asset_analysis(
    dataset: PriceDataset,
    *,
    risk_free_rate_pct: float,
    summary: pd.DataFrame | None = None,
    error: str | None = None,
) -> None:
    """Render the preserved Phase 02 asset-level metrics table."""
    if summary is None and error is None:
        try:
            summary = metrics_summary(
                dataset.prices,
                risk_free_rate_annual=risk_free_rate_pct / 100.0,
            )
        except MetricError as exc:
            error = str(exc)
    if error is not None:
        st.error(f"Could not calculate asset metrics: {error}")
        return
    if summary is None:
        st.error("Could not calculate asset metrics.")
        return
    st.caption(
        "Compare total return, CAGR, volatility, Sharpe, drawdown, and observation counts "
        "for each selected asset."
    )
    st.dataframe(_format_metrics(summary), width="stretch")
    st.caption(
        "Asset-level metrics cover all investable assets in the dataset. A designated "
        "benchmark is excluded. Undefined metrics are displayed as N/A."
    )


def _performance_comparison_table(comparison) -> pd.DataFrame:
    """Build the side-by-side risk-return comparison table."""
    rows: list[dict[str, str]] = []
    for label, performance in (
        ("Portfolio", comparison.portfolio.performance),
        (comparison.benchmark_name, comparison.benchmark_performance),
    ):
        rows.append(
            {
                "Series": str(label),
                "Total Return": _format_percent(float(performance["total_return"])),
                "CAGR": _format_percent(float(performance["cagr"])),
                "Annualised Volatility": _format_percent(
                    float(performance["annualised_volatility"])
                ),
                "Annualised Sharpe": _format_ratio(
                    float(performance["annualised_sharpe"])
                ),
                "Maximum Drawdown": _format_percent(
                    float(performance["max_drawdown"])
                ),
            }
        )
    return pd.DataFrame(rows)


def _render_benchmark_comparison(comparison, *, dataset_signature: str) -> None:
    """Render benchmark alignment, relative metrics, charts, and rolling analytics."""
    metrics = comparison.metrics
    source_kind = (
        "synthetic, fictional simulation (not actual Nifty 50 or market history)"
        if comparison.benchmark_is_synthetic
        else "user-supplied series shown exactly as provided"
    )
    st.markdown(f"**Benchmark:** `{comparison.benchmark_name}` — {source_kind}")
    st.caption(
        f"Comparison period: {comparison.start_date.date()} to "
        f"{comparison.end_date.date()} | Aligned price observations: "
        f"{comparison.aligned_price_observations} | Aligned return observations: "
        f"{comparison.return_observations} | Asset-only observations excluded: "
        f"{comparison.excluded_asset_observations} | Benchmark-only observations "
        f"excluded: {comparison.excluded_benchmark_observations}"
    )
    for warning in comparison.warnings:
        st.warning(warning)

    first_row = st.columns(6)
    first_row[0].metric(
        "Portfolio Total Return",
        _format_percent(float(metrics["portfolio_total_return"])),
    )
    first_row[1].metric(
        "Benchmark Total Return",
        _format_percent(float(metrics["benchmark_total_return"])),
    )
    first_row[2].metric(
        "Cumulative Difference",
        _format_percent(float(metrics["cumulative_active_return_difference"])),
    )
    first_row[3].metric(
        "Annualised Active Return",
        _format_percent(float(metrics["annualised_active_return"])),
    )
    first_row[4].metric(
        "Tracking Error", _format_percent(float(metrics["tracking_error"]))
    )
    first_row[5].metric(
        "Information Ratio", _format_ratio(float(metrics["information_ratio"]))
    )

    second_row = st.columns(6)
    second_row[0].metric("Beta", _format_ratio(float(metrics["beta"])))
    second_row[1].metric(
        "Jensen's Alpha", _format_percent(float(metrics["jensen_alpha"]))
    )
    second_row[2].metric("R-squared", _format_ratio(float(metrics["r_squared"])))
    second_row[3].metric(
        "Pearson Correlation", _format_ratio(float(metrics["correlation"]))
    )
    second_row[4].metric(
        "Outperformance Frequency",
        _format_percent(float(metrics["outperformance_frequency"])),
    )
    second_row[5].metric(
        "CAGR Difference", _format_percent(float(metrics["cagr_difference"]))
    )

    st.plotly_chart(
        benchmark_wealth_figure(
            comparison.portfolio_wealth,
            comparison.benchmark_wealth,
            benchmark_label=str(comparison.benchmark_name),
        ),
        width="stretch",
        key=f"benchmark_wealth_chart_{dataset_signature}",
    )
    st.plotly_chart(
        relative_wealth_figure(
            comparison.relative_wealth,
            benchmark_label=str(comparison.benchmark_name),
        ),
        width="stretch",
        key=f"benchmark_relative_wealth_chart_{dataset_signature}",
    )
    st.plotly_chart(
        comparative_drawdown_figure(
            drawdown_series(comparison.portfolio_wealth),
            drawdown_series(comparison.benchmark_wealth),
            benchmark_label=str(comparison.benchmark_name),
        ),
        width="stretch",
        key=f"benchmark_drawdown_chart_{dataset_signature}",
    )

    st.markdown("**Risk-Return Comparison**")
    st.dataframe(
        _performance_comparison_table(comparison),
        hide_index=True,
        width="stretch",
    )
    st.caption(
        "Portfolio and benchmark wealth both start at the same initial wealth on the "
        "first common date. Relative wealth is portfolio wealth divided by benchmark "
        "wealth minus one. Beta is sample covariance divided by sample benchmark "
        "variance; Jensen's alpha is the annualised historical CAPM estimate using the "
        "configured risk-free rate. Undefined statistics are shown as N/A."
    )

    st.markdown("**Rolling Analytics**")
    rolling_window = st.selectbox(
        "Rolling window (observations)",
        options=ROLLING_WINDOW_OPTIONS,
        index=1,
        key=f"benchmark_rolling_window_{dataset_signature}",
    )
    rolling = rolling_benchmark_metrics(
        comparison.portfolio_returns,
        comparison.benchmark_returns,
        window=int(rolling_window),
    )
    if rolling.empty:
        st.info(
            f"A {int(rolling_window)}-observation rolling window requires at least "
            f"{int(rolling_window)} aligned return observations; this comparison has "
            f"{comparison.return_observations}."
        )
        return
    metric = st.selectbox(
        "Rolling metric",
        options=tuple(ROLLING_METRIC_LABELS),
        format_func=lambda key: ROLLING_METRIC_LABELS[key],
        key=f"benchmark_rolling_metric_{dataset_signature}_{int(rolling_window)}",
    )
    st.plotly_chart(
        rolling_benchmark_figure(
            rolling,
            metric=metric,
            benchmark_label=str(comparison.benchmark_name),
        ),
        width="stretch",
        key=(
            f"benchmark_rolling_chart_{dataset_signature}_"
            f"{int(rolling_window)}_{metric}"
        ),
    )
    st.caption(
        "Each rolling observation uses only the trailing window ending on that date, so "
        "there is no look-ahead leakage. Incomplete initial windows are omitted and "
        "undefined windows are left as gaps (N/A), never filled with zero."
    )


def _valid_stored_optimisation(
    dataset_signature: str,
    selected_assets: list[str],
    *,
    risk_free_rate_pct: float,
) -> dict[str, object] | None:
    """Return only an optimisation result that matches the current inputs."""
    stored = st.session_state.get(f"optimisation_result_{dataset_signature}")
    if not isinstance(stored, dict):
        return None
    strategy = st.session_state.get(f"optimisation_strategy_{dataset_signature}")
    max_weight_pct = st.session_state.get(
        f"optimisation_max_weight_{dataset_signature}"
    )
    if strategy not in OPTIMISATION_STRATEGIES or max_weight_pct is None:
        return None
    target_return_pct: float | None = None
    if strategy == "Target return":
        target_return_pct = st.session_state.get(
            f"optimisation_target_return_{dataset_signature}"
        )
        if target_return_pct is None:
            return None
    signature = _optimisation_signature(
        dataset_signature,
        selected_assets,
        risk_free_rate_pct=risk_free_rate_pct,
        max_weight_pct=float(max_weight_pct),
        strategy=str(strategy),
        target_return_pct=target_return_pct,
    )
    if stored.get("signature") != signature:
        return None
    result = stored.get("result")
    if result is None or not hasattr(result, "weights"):
        return None
    return stored


def _render_hypothetical_stress(
    weights: pd.Series,
    *,
    dataset_signature: str,
    selected_assets: list[str],
    initial_investment: float,
    risk_free_rate_pct: float,
) -> StressReportData | None:
    """Render editable hypothetical shocks and their one-time impact."""
    selection_key = _hash_key(dataset_signature, *selected_assets)
    scenario = st.selectbox(
        "Hypothetical scenario",
        options=HYPOTHETICAL_SCENARIO_LABELS,
        key=f"stress_scenario_{selection_key}",
        help=(
            "Preset scenarios apply the same shock to every selected asset. "
            "Custom lets you set each asset shock independently."
        ),
    )
    uniform_shock = HYPOTHETICAL_SCENARIO_SHOCKS.get(scenario)
    if uniform_shock is None:
        st.caption(
            "Custom asset-level scenario: edit any shock below. Values are one-time "
            "percentage changes, not historical returns or forecasts."
        )
        default_shock = 0.0
    else:
        st.caption(HYPOTHETICAL_SCENARIO_DESCRIPTIONS[scenario])
        default_shock = uniform_shock * 100.0
    st.caption(
        "Shock inputs are assumptions about an instantaneous move. They are not "
        "market forecasts and do not imply that such a move is likely."
    )

    editor_source = pd.DataFrame(
        {
            "Asset": list(weights.index),
            "Shock (%)": [default_shock for _ in weights.index],
        }
    )
    edited = st.data_editor(
        editor_source,
        hide_index=True,
        width="stretch",
        disabled=["Asset"],
        key=f"stress_shocks_{selection_key}_{_hash_key(scenario)}",
        column_config={
            "Shock (%)": st.column_config.NumberColumn(
                min_value=-100.0,
                max_value=500.0,
                step=1.0,
                format="%.2f",
            )
        },
    )
    shocks = {
        str(row["Asset"]): float(row["Shock (%)"]) / 100.0
        for _, row in edited.iterrows()
    }
    scenario_name = CUSTOM_SCENARIO_LABEL if uniform_shock is None else scenario
    try:
        result = apply_hypothetical_shock(
            weights,
            shocks,
            initial_investment=initial_investment,
            scenario_name=scenario_name,
        )
    except StressError as exc:
        st.error(f"Hypothetical stress test failed: {exc}")
        return

    metric_columns = st.columns(3)
    metric_columns[0].metric(
        "Estimated Portfolio Change", _format_percent(result.portfolio_impact)
    )
    metric_columns[1].metric(
        "Estimated Gain / Loss", _format_signed_inr(result.monetary_change)
    )
    metric_columns[2].metric(
        "Remaining Portfolio Value", _format_inr(result.remaining_value)
    )
    st.caption(
        f"Starting from a hypothetical {_format_inr(result.initial_investment)} "
        "portfolio. This is a conditional simulation on the current target weights, "
        "not a forecast, guarantee, or historical outcome."
    )

    st.plotly_chart(
        stress_contribution_figure(
            result.asset_contributions,
            title=f"Asset Impact Contribution — {result.scenario_name}",
        ),
        width="stretch",
        key=f"stress_contribution_chart_{selection_key}",
    )

    comparison_rows = []
    for label, shock in HYPOTHETICAL_SCENARIO_SHOCKS.items():
        try:
            scenario_result = apply_hypothetical_shock(
                weights,
                {str(asset): shock for asset in weights.index},
                initial_investment=initial_investment,
                scenario_name=label,
            )
        except StressError:
            continue
        comparison_rows.append(
            {
                "Scenario": label,
                "Portfolio Change": _format_percent(
                    scenario_result.portfolio_impact
                ),
                "Gain / Loss": _format_signed_inr(scenario_result.monetary_change),
                "Remaining Value": _format_inr(scenario_result.remaining_value),
            }
        )
    if comparison_rows:
        st.markdown("**Predefined Scenario Comparison (Uniform Shocks)**")
        st.dataframe(
            pd.DataFrame(comparison_rows),
            hide_index=True,
            width="stretch",
        )

    stress_data = StressReportData(
        mode=HYPOTHETICAL_MODE_LABEL,
        title=result.scenario_name,
        summary=pd.Series(
            {
                "portfolio_impact": result.portfolio_impact,
                "monetary_change": result.monetary_change,
                "remaining_value": result.remaining_value,
                "initial_investment": result.initial_investment,
            }
        ),
        details=pd.DataFrame(
            {
                "Asset": [str(asset) for asset in result.weights.index],
                "Shock": result.shocks.to_numpy(dtype=float),
                "Contribution": result.asset_contributions.to_numpy(dtype=float),
            }
        ),
        warnings=(
            "Hypothetical shocks are deterministic assumptions, not forecasts, "
            "probabilities, or historical outcomes.",
        ),
    )

    stored = _valid_stored_optimisation(
        dataset_signature,
        selected_assets,
        risk_free_rate_pct=risk_free_rate_pct,
    )
    if stored is None:
        st.caption(
            "Run a valid optimisation to compare current and optimised allocations "
            "under the same hypothetical shocks. Stale optimisation results are ignored."
        )
        return stress_data
    optimised_weights = stored["result"].weights
    try:
        optimised_result = apply_hypothetical_shock(
            optimised_weights,
            result.shocks,
            initial_investment=initial_investment,
            scenario_name=result.scenario_name,
        )
    except StressError:
        st.caption(
            "The optimised allocation cannot be compared under this scenario because "
            "its assets do not match the current portfolio."
        )
        return stress_data
    st.markdown("**Current vs Optimised Allocation (Same Shocks)**")
    st.dataframe(
        pd.DataFrame(
            {
                "Allocation": ["Current", "Optimised"],
                "Portfolio Change": [
                    _format_percent(result.portfolio_impact),
                    _format_percent(optimised_result.portfolio_impact),
                ],
                "Gain / Loss": [
                    _format_signed_inr(result.monetary_change),
                    _format_signed_inr(optimised_result.monetary_change),
                ],
                "Remaining Value": [
                    _format_inr(result.remaining_value),
                    _format_inr(optimised_result.remaining_value),
                ],
            }
        ),
        hide_index=True,
        width="stretch",
    )
    st.caption(
        "The optimised allocation is an in-sample model output, not a forecast or "
        "personalised recommendation. It is only compared when a valid optimisation "
        "matches the current dataset, assets, and risk-free rate."
    )
    return stress_data


def _render_historical_stress(
    dataset: PriceDataset,
    weights: pd.Series,
    *,
    dataset_signature: str,
    selected_assets: list[str],
    initial_investment: float,
    risk_free_rate_pct: float,
    benchmark: pd.Series | None,
    benchmark_name: str | None,
) -> StressReportData | None:
    """Render retrospective stress statistics over a selected historical window."""
    date_column = dataset.prices["Date"]
    selected_dates = st.date_input(
        "Historical stress window",
        value=(date_column.iloc[0].date(), date_column.iloc[-1].date()),
        min_value=date_column.iloc[0].date(),
        max_value=date_column.iloc[-1].date(),
        key=f"stress_historical_dates_{dataset_signature}",
        help=(
            "Uses the dataset's actual date range. The range is re-aligned to the "
            "selected assets; missing dates are not filled."
        ),
    )
    if not isinstance(selected_dates, (tuple, list)) or len(selected_dates) != 2:
        st.info("Select both a start and an end date for the historical window.")
        return
    try:
        result = analyze_historical_period(
            dataset.prices[["Date", *selected_assets]],
            weights,
            start_date=pd.Timestamp(selected_dates[0]),
            end_date=pd.Timestamp(selected_dates[1]),
            benchmark=benchmark,
            benchmark_name=benchmark_name,
            initial_investment=initial_investment,
            risk_free_rate_annual=risk_free_rate_pct / 100.0,
        )
    except (StressError, MetricError, PortfolioError) as exc:
        st.error(f"Historical stress analysis failed: {exc}")
        return

    st.caption(
        f"{result.start_date.date()} to {result.end_date.date()} · "
        f"{result.observation_count} aligned price observations"
    )
    metric_columns = st.columns(4)
    metric_columns[0].metric(
        "Portfolio Return", _format_percent(result.portfolio_return)
    )
    metric_columns[1].metric(
        "Maximum Drawdown", _format_percent(result.max_drawdown)
    )
    metric_columns[2].metric(
        "Annualised Volatility", _format_percent(result.annualised_volatility)
    )
    metric_columns[3].metric(
        "Worst Single Return", _format_percent(result.worst_return)
    )
    value_columns = st.columns(3)
    value_columns[0].metric("Starting Value", _format_inr(result.starting_value))
    value_columns[1].metric("Ending Value", _format_inr(result.ending_value))
    value_columns[2].metric(
        "Estimated Change", _format_signed_inr(result.monetary_change)
    )

    st.markdown("**Asset Returns Over the Selected Window**")
    st.dataframe(
        pd.DataFrame(
            {
                "Asset": [str(asset) for asset in result.asset_returns.index],
                "Return": [
                    _format_percent(value)
                    for value in result.asset_returns.to_numpy(dtype=float)
                ],
            }
        ),
        hide_index=True,
        width="stretch",
    )

    st.markdown("**Benchmark Comparison**")
    if result.has_benchmark and result.benchmark_comparison is not None:
        comparison = result.benchmark_comparison
        benchmark_metrics = comparison.metrics
        benchmark_columns = st.columns(3)
        benchmark_columns[0].metric(
            "Benchmark Return", _format_percent(result.benchmark_return)
        )
        benchmark_columns[1].metric(
            "Benchmark Maximum Drawdown",
            _format_percent(float(benchmark_metrics["benchmark_max_drawdown"])),
        )
        benchmark_columns[2].metric(
            "Aligned Price Observations",
            f"{comparison.aligned_price_observations}",
        )
        st.caption(
            f"{result.benchmark_name or (benchmark_name or 'Benchmark')} is compared "
            "only on dates common to the portfolio and benchmark. The benchmark is "
            "displayed as supplied and is not verified against a real index."
        )
        st.caption(
            "Portfolio minus benchmark return over aligned dates: "
            f"{_format_percent(float(benchmark_metrics['cumulative_active_return_difference']))}."
        )
    elif benchmark is not None:
        st.info(
            "Benchmark statistics are unavailable for this window, usually because "
            "there are too few common dates."
        )
    else:
        st.caption(
            "No benchmark is designated, so historical benchmark comparison is skipped."
        )

    stress_summary: dict[str, object] = {
        "portfolio_return": result.portfolio_return,
        "max_drawdown": result.max_drawdown,
        "annualised_volatility": result.annualised_volatility,
        "worst_return": result.worst_return,
        "starting_value": result.starting_value,
        "ending_value": result.ending_value,
        "monetary_change": result.monetary_change,
        "observation_count": result.observation_count,
        "start_date": result.start_date,
        "end_date": result.end_date,
    }
    if result.has_benchmark and result.benchmark_comparison is not None:
        stress_summary.update(
            {
                "benchmark_name": result.benchmark_name,
                "benchmark_return": result.benchmark_return,
                "benchmark_max_drawdown": float(
                    result.benchmark_comparison.metrics["benchmark_max_drawdown"]
                ),
                "benchmark_observations": (
                    result.benchmark_comparison.aligned_price_observations
                ),
            }
        )
    stress_data = StressReportData(
        mode=HISTORICAL_MODE_LABEL,
        title=(
            f"Historical period {result.start_date.date()} to "
            f"{result.end_date.date()}"
        ),
        summary=pd.Series(stress_summary),
        details=pd.DataFrame(
            {
                "Asset": [str(asset) for asset in result.asset_returns.index],
                "Return": result.asset_returns.to_numpy(dtype=float),
            }
        ),
        warnings=result.warnings,
    )

    for warning in result.warnings:
        st.caption(warning)
    st.caption(
        "Retrospective analysis applies today's target weights over the selected period "
        "with daily rebalancing; it is not a replay of past holdings. Past performance "
        "is not indicative of future results, and transaction costs and taxes are excluded."
    )
    return stress_data


def _render_stress(
    dataset: PriceDataset,
    weights: pd.Series,
    *,
    dataset_signature: str,
    selected_assets: list[str],
    initial_investment: float,
    risk_free_rate_pct: float,
    benchmark: pd.Series | None,
    benchmark_name: str | None,
) -> StressReportData | None:
    """Render the Phase 06 stress-testing workflow."""
    st.markdown(
        "**Stress testing** estimates how the current allocation would respond to "
        "assumed shocks or to a past period. Results are conditional analytics, not "
        "forecasts, and no Monte Carlo simulation, VaR, or CVaR is calculated."
    )
    mode = st.radio(
        "Stress-testing mode",
        options=("Hypothetical shock", "Historical period"),
        horizontal=True,
        key=f"stress_mode_{dataset_signature}",
    )
    if mode == HYPOTHETICAL_MODE_LABEL:
        return _render_hypothetical_stress(
            weights,
            dataset_signature=dataset_signature,
            selected_assets=selected_assets,
            initial_investment=initial_investment,
            risk_free_rate_pct=risk_free_rate_pct,
        )
    return _render_historical_stress(
        dataset,
        weights,
        dataset_signature=dataset_signature,
        selected_assets=selected_assets,
        initial_investment=initial_investment,
        risk_free_rate_pct=risk_free_rate_pct,
        benchmark=benchmark,
        benchmark_name=benchmark_name,
    )


def _report_signature(dataset_signature: str, context: ReportContext) -> str:
    """Return a signature that invalidates generated reports when inputs change."""
    parts = [
        dataset_signature,
        f"investment={context.initial_investment:.10f}",
        f"risk_free={context.risk_free_rate_pct:.10f}",
        f"synthetic={context.is_synthetic}",
    ]
    for asset, weight in context.analysis.weights.items():
        parts.append(f"weight:{asset}={float(weight):.12f}")
    comparison = context.benchmark_comparison
    if comparison is None:
        parts.append("benchmark=none")
    else:
        parts.extend(
            [
                "benchmark",
                comparison.benchmark_name,
                str(comparison.benchmark_is_synthetic),
                *(
                    f"{column}={float(value):.12g}"
                    for column, value in comparison.metrics.items()
                ),
            ]
        )
    optimisation = context.optimisation
    if optimisation is None:
        parts.append("optimisation=none")
    else:
        result = optimisation.result
        parts.extend(
            [
                "optimisation",
                result.strategy,
                f"expected={result.expected_return:.12g}",
                f"volatility={result.volatility:.12g}",
                f"sharpe={result.sharpe_ratio:.12g}",
                f"max_weight={result.max_weight:.12g}",
                *(
                    f"optimised:{asset}={float(weight):.12f}"
                    for asset, weight in result.weights.items()
                ),
            ]
        )
    stress = context.stress
    if stress is None:
        parts.append("stress=none")
    else:
        parts.extend(
            [
                "stress",
                stress.mode,
                stress.title,
                stress.summary.to_json(date_format="iso"),
                stress.details.to_json(orient="split", date_format="iso"),
            ]
        )
    return _hash_key(*parts)


def _render_reports(
    dataset: PriceDataset,
    analysis: PortfolioAnalysis,
    *,
    dataset_signature: str,
    initial_investment: float,
    risk_free_rate_pct: float,
    asset_metrics: pd.DataFrame | None,
    asset_metrics_error: str | None,
    benchmark_comparison,
    benchmark_error: str | None,
    optimisation: dict[str, object] | None,
    stress: StressReportData | None,
) -> None:
    """Render explicit report generation and in-memory download controls."""
    st.markdown(
        "**Reports & downloads** package the current analysis into a printable HTML "
        "report, CSV files, or a complete ZIP archive. Exports are created only after "
        "an explicit generation action."
    )
    optimisation_data = None
    if optimisation is not None:
        result = optimisation.get("result")
        optimised_analysis = optimisation.get("optimised_analysis")
        if result is not None and isinstance(optimised_analysis, PortfolioAnalysis):
            optimisation_data = OptimisationReportData(
                result=result,
                optimised_analysis=optimised_analysis,
                warnings=tuple(getattr(result, "warnings", ())),
            )
    context = ReportContext(
        source_name=dataset.source_name,
        is_synthetic=dataset.is_synthetic,
        analysis=analysis,
        initial_investment=initial_investment,
        risk_free_rate_pct=risk_free_rate_pct,
        asset_metrics=asset_metrics,
        benchmark_comparison=benchmark_comparison,
        optimisation=optimisation_data,
        stress=stress,
    )
    signature = _report_signature(dataset_signature, context)
    state_key = f"reports_bundle_{dataset_signature}"
    stored = st.session_state.get(state_key)
    if isinstance(stored, dict) and stored.get("signature") != signature:
        st.session_state.pop(state_key, None)
        stored = None
        st.info(
            "Inputs changed since the last report was generated. Generate the reports "
            "again to download the current analysis."
        )

    st.markdown("**Report contents preview**")
    st.dataframe(
        describe_report_contents(context),
        hide_index=True,
        width="stretch",
    )
    st.caption(
        "Available CSV files: "
        + ", ".join(available_csv_filenames(context))
        + ". Optional sections and files are included only when a valid current result "
        "exists; no stale benchmark or optimisation output is used."
    )
    if optimisation_data is not None:
        st.markdown(
            "**Valid optimisation results** are included because they match the current "
            "dataset, selected assets, and risk-free rate."
        )
    else:
        st.caption(
            "Optimisation results are excluded until a valid, non-stale optimisation "
            "matches the current analysis."
        )
    if asset_metrics_error is not None:
        st.caption(f"Individual asset metrics are unavailable: {asset_metrics_error}")
    if benchmark_error is not None:
        st.caption(f"Benchmark comparison is unavailable: {benchmark_error}")
    st.caption(
        "The HTML report is self-contained and printable through the browser, including "
        "Save as PDF. No PDF library or paid service is used."
    )

    if st.button(
        "Generate Reports & Downloads",
        type="primary",
        key=f"generate_reports_{dataset_signature}",
    ):
        try:
            bundle = build_export_bundle(context)
        except (ReportError, ValueError) as exc:
            st.error(f"Report generation failed: {exc}")
        else:
            st.session_state[state_key] = {
                "signature": signature,
                "bundle": bundle,
            }
            stored = st.session_state[state_key]

    if not isinstance(stored, dict):
        st.info(
            "Click Generate Reports & Downloads to prepare the current analysis for "
            "download. Nothing is written to disk or sent to an external service."
        )
        return

    bundle = stored["bundle"]
    st.success("Reports generated from the current analysis.")
    main_downloads = st.columns(2)
    main_downloads[0].download_button(
        "Download HTML Report",
        data=bundle.html,
        file_name=REPORT_FILENAME,
        mime="text/html",
        key=f"download_report_html_{dataset_signature}",
    )
    main_downloads[1].download_button(
        "Download Complete Analysis ZIP",
        data=bundle.zip_archive,
        file_name=ZIP_FILENAME,
        mime="application/zip",
        key=f"download_report_zip_{dataset_signature}",
    )
    with st.expander("Individual CSV downloads"):
        for filename in available_csv_filenames(context):
            data = bundle.csv_exports.get(filename)
            if data is None:
                continue
            st.download_button(
                filename,
                data=data,
                file_name=filename,
                mime="text/csv",
                key=f"download_{filename}_{dataset_signature}",
            )
    st.caption(
        "Exports are generated entirely in memory. Do not share reports containing "
        "private portfolio data without reviewing the contents first."
    )


def main() -> None:
    """Render the Phase 07 PortfolioIQ dashboard."""
    st.set_page_config(
        page_title="PortfolioIQ — Investment Portfolio & Risk Analyzer",
        layout="wide",
        initial_sidebar_state="auto",
    )

    st.title("PortfolioIQ")
    st.caption("Investment Portfolio & Risk Analyzer")

    st.warning(
        "Educational-Use Disclaimer: PortfolioIQ is an educational analytics application. "
        "It does not provide financial, investment, tax, or legal advice, nor any "
        "personalised investment recommendations. All demonstration series are purely "
        "synthetic."
    )

    with st.expander("How to use PortfolioIQ", expanded=False):
        st.markdown(
            "1. Choose synthetic demo data or upload historical daily prices.\n"
            "2. Select assets and configure equal or custom target weights.\n"
            "3. Explore performance, risk, and diversification.\n"
            "4. Run portfolio optimisation and optionally apply the result.\n"
            "5. Compare against a designated benchmark.\n"
            "6. Simulate a hypothetical shock or a historical stress period.\n"
            "7. Generate and download the analysis report, CSV files, or ZIP archive."
        )

    with st.sidebar:
        st.header("Data Source")
        data_source = st.radio(
            "Select price data source",
            options=("Synthetic Demo Mode", "Upload Historical CSV"),
            index=0,
        )

        risk_free_rate_pct = st.number_input(
            "Annual Risk-Free Rate (%)",
            min_value=0.0,
            max_value=20.0,
            value=6.0,
            step=0.25,
            help=(
                "Illustrative assumption only (default 6%), not a verified current "
                "market rate. Used for the Sharpe ratio."
            ),
        )

        st.divider()
        st.header("Data Format")
        st.caption(
            "CSV with a `Date` column followed by one or more asset price columns. "
            "Prices must be strictly positive; missing prices are rejected, not filled."
        )
        st.download_button(
            "Download example asset-price CSV template",
            data=asset_price_template_csv(),
            file_name=ASSET_PRICE_TEMPLATE_FILENAME,
            mime="text/csv",
            key="asset_price_template_download",
        )

        uploaded_prices = None
        uploaded_benchmark = None
        benchmark_column: str | None = None
        if data_source == "Upload Historical CSV":
            uploaded_prices = st.file_uploader(
                "Asset Prices CSV (Date + asset columns)",
                type=["csv"],
                key="asset_prices_csv",
            )
            benchmark_column = st.text_input(
                "Optional benchmark column in the asset CSV",
                value="",
                help=(
                    "Designate which uploaded column is the benchmark. It is excluded "
                    "from the investable asset set. Leave blank if none."
                ),
            ).strip() or None
            uploaded_benchmark = st.file_uploader(
                "Optional separate benchmark CSV (Date + benchmark column)",
                type=["csv"],
                key="benchmark_csv",
            )
            st.download_button(
                "Download illustrative benchmark CSV template",
                data=benchmark_template_csv(),
                file_name=BENCHMARK_TEMPLATE_FILENAME,
                mime="text/csv",
                key="benchmark_template_download_upload",
            )

    st.info(
        "Phase 07 scope: the full educational analytics workflow, including downloadable "
        "HTML, CSV, and ZIP analysis reports. Reports are generated only on explicit "
        "request and use the current portfolio state."
    )

    if data_source == "Synthetic Demo Mode":
        try:
            dataset = load_demo_dataset()
        except DataValidationError as exc:
            st.error(f"Could not load the synthetic demo dataset: {exc}")
            return
    else:
        if uploaded_prices is None:
            st.subheader("Uploaded Historical Dataset")
            st.info(
                "Upload a daily historical price CSV in the sidebar (`Date` followed by "
                "one or more asset columns) to calculate metrics."
            )
            return
        dataset = _load_uploaded_dataset(uploaded_prices, uploaded_benchmark, benchmark_column)
        if dataset is None:
            return

    if not dataset.asset_names:
        st.error("No investable assets are available in this dataset.")
        return

    dataset_signature = _dataset_signature(dataset)
    with st.sidebar:
        st.divider()
        st.header("Portfolio Setup")
        selected_assets = st.multiselect(
            "Investable assets",
            options=dataset.asset_names,
            default=dataset.asset_names,
            key=f"selected_assets_{dataset_signature}",
        )
        _apply_pending_allocation(dataset_signature, selected_assets)
        allocation_mode = st.radio(
            "Allocation mode",
            options=("Equal weight", "Custom weights"),
            index=0,
            key=f"allocation_mode_{dataset_signature}",
        )
        initial_investment = st.number_input(
            "Hypothetical initial investment (INR)",
            min_value=1.0,
            value=100000.0,
            step=5000.0,
            key=f"initial_investment_{dataset_signature}",
            help=(
                "Used only for the simulated investment-value chart. It does not imply "
                "currency conversion of uploaded asset prices."
            ),
        )
        st.caption(
            "Portfolio analytics assume constant target weights with daily rebalancing "
            "and exclude transaction costs, taxes, and slippage."
        )

        st.divider()
        st.header("Benchmark")
        benchmark_mode = "No benchmark"
        benchmark_name: str | None = None
        if dataset.benchmark is not None:
            benchmark_mode = st.radio(
                "Benchmark comparison",
                options=("Use benchmark", "No benchmark"),
                index=0,
                key=f"benchmark_mode_{dataset_signature}",
                help=(
                    "No-benchmark mode disables the comparison tab. A designated "
                    "benchmark is never assumed to be an actual market index."
                ),
            )
            synthetic_default = BENCHMARK_LABEL_OPTIONS.index("Custom Benchmark")
            label_choice = st.selectbox(
                "Benchmark label",
                options=BENCHMARK_LABEL_OPTIONS,
                index=synthetic_default if dataset.is_synthetic else 0,
                key=f"benchmark_label_{dataset_signature}",
                disabled=benchmark_mode == "No benchmark",
                help=(
                    "Nifty 50 and Nifty 50 TRI are labels only. They do not make the "
                    "supplied series actual index data."
                ),
            )
            if label_choice == "Custom Benchmark":
                custom_label = st.text_input(
                    "Custom benchmark name",
                    value=str(dataset.benchmark.name),
                    key=f"benchmark_custom_label_{dataset_signature}",
                    disabled=benchmark_mode == "No benchmark",
                )
                benchmark_name = custom_label.strip() or str(dataset.benchmark.name)
            else:
                benchmark_name = label_choice
        else:
            st.caption(
                "No benchmark is designated for this dataset. Upload a separate "
                "benchmark CSV or name a benchmark column to enable comparison."
            )

        if dataset.is_synthetic:
            st.caption(
                "Synthetic benchmark disclosure: the demo benchmark is a fictional "
                "Nifty 50-style simulation, NOT actual index history."
            )
        elif dataset.benchmark is not None:
            st.caption(
                "Uploaded benchmark disclosure: the series is displayed exactly as "
                "supplied and is not verified against any real index."
            )

    if not selected_assets:
        st.warning("Select at least one investable asset to build a portfolio.")
        return
    if not math.isfinite(initial_investment) or initial_investment <= 0.0:
        st.error("The hypothetical initial investment must be positive and finite.")
        return

    st.subheader("Portfolio Allocation")
    if allocation_mode == "Equal weight":
        weights = _render_equal_allocation(selected_assets)
    else:
        weights = _render_custom_allocation(selected_assets, dataset_signature)

    if weights is None:
        return

    portfolio_prices = dataset.prices[["Date", *selected_assets]]
    try:
        analysis = build_portfolio_analysis(
            portfolio_prices,
            weights,
            risk_free_rate_annual=risk_free_rate_pct / 100.0,
        )
    except (PortfolioError, MetricError) as exc:
        st.error(f"Could not calculate portfolio analytics: {exc}")
        return

    benchmark_comparison = None
    benchmark_error: str | None = None
    if dataset.benchmark is not None and benchmark_mode == "Use benchmark":
        try:
            benchmark_comparison = build_benchmark_comparison(
                portfolio_prices,
                weights,
                dataset.benchmark,
                benchmark_name=benchmark_name,
                benchmark_is_synthetic=dataset.is_synthetic,
                risk_free_rate_annual=risk_free_rate_pct / 100.0,
            )
        except (BenchmarkError, MetricError, PortfolioError) as exc:
            benchmark_error = str(exc)

    asset_metrics = None
    asset_metrics_error = None
    try:
        asset_metrics = metrics_summary(
            dataset.prices,
            risk_free_rate_annual=risk_free_rate_pct / 100.0,
        )
    except MetricError as exc:
        asset_metrics_error = str(exc)

    (
        overview_tab,
        performance_tab,
        risk_tab,
        optimisation_tab,
        asset_tab,
        benchmark_tab,
        stress_tab,
        reports_tab,
    ) = st.tabs(
        [
            "Overview",
            "Performance",
            "Risk & Diversification",
            "Portfolio Optimisation",
            "Asset Analysis",
            "Benchmark Comparison",
            "Stress Testing",
            "Reports & Downloads",
        ]
    )
    with overview_tab:
        _render_overview(
            dataset,
            analysis,
            risk_free_rate_pct=risk_free_rate_pct,
            initial_investment=initial_investment,
        )
    with performance_tab:
        _render_performance(analysis, portfolio_prices, initial_investment)
    with risk_tab:
        _render_risk(analysis)
    with optimisation_tab:
        _render_optimisation(
            analysis,
            portfolio_prices,
            dataset_signature=dataset_signature,
            selected_assets=selected_assets,
            risk_free_rate_pct=risk_free_rate_pct,
        )
    with asset_tab:
        _render_asset_analysis(
            dataset,
            risk_free_rate_pct=risk_free_rate_pct,
            summary=asset_metrics,
            error=asset_metrics_error,
        )
    with benchmark_tab:
        if dataset.benchmark is None:
            st.info(
                "No benchmark is designated. Upload a separate benchmark CSV or "
                "designate an in-file benchmark column to enable comparison. The "
                "sidebar provides a downloadable illustrative template."
            )
        elif benchmark_mode == "No benchmark":
            st.info(
                "No-benchmark mode is active. Portfolio analytics are fully available, "
                "but relative performance metrics are not calculated."
            )
        elif benchmark_error is not None:
            st.error(f"Benchmark comparison failed: {benchmark_error}")
        else:
            _render_benchmark_comparison(
                benchmark_comparison,
                dataset_signature=dataset_signature,
            )
    stress_data = None
    with stress_tab:
        stress_data = _render_stress(
            dataset,
            weights,
            dataset_signature=dataset_signature,
            selected_assets=selected_assets,
            initial_investment=initial_investment,
            risk_free_rate_pct=risk_free_rate_pct,
            benchmark=(
                dataset.benchmark
                if dataset.benchmark is not None and benchmark_mode == "Use benchmark"
                else None
            ),
            benchmark_name=benchmark_name,
        )
    with reports_tab:
        _render_reports(
            dataset,
            analysis,
            dataset_signature=dataset_signature,
            initial_investment=initial_investment,
            risk_free_rate_pct=risk_free_rate_pct,
            asset_metrics=asset_metrics,
            asset_metrics_error=asset_metrics_error,
            benchmark_comparison=(
                benchmark_comparison
                if benchmark_error is None
                and dataset.benchmark is not None
                and benchmark_mode == "Use benchmark"
                else None
            ),
            benchmark_error=benchmark_error,
            optimisation=_valid_stored_optimisation(
                dataset_signature,
                selected_assets,
                risk_free_rate_pct=risk_free_rate_pct,
            ),
            stress=stress_data,
        )


def _optimisation_signature(
    dataset_signature: str,
    selected_assets: list[str],
    *,
    risk_free_rate_pct: float,
    max_weight_pct: float,
    strategy: str,
    target_return_pct: float | None,
) -> str:
    """Identify one optimisation problem so stale results are never displayed."""
    return _hash_key(
        dataset_signature,
        *selected_assets,
        f"rf={risk_free_rate_pct:.6f}",
        f"cap={max_weight_pct:.6f}",
        f"strategy={strategy}",
        f"target={'' if target_return_pct is None else f'{target_return_pct:.6f}'}",
    )


def _compute_optimisation(
    analysis: PortfolioAnalysis,
    portfolio_prices: pd.DataFrame,
    *,
    strategy: str,
    target_return_annual: float | None,
    max_weight: float,
    risk_free_rate_annual: float,
) -> dict[str, object]:
    """Run the requested optimisation and supporting frontier context."""
    expected_returns, covariance = estimate_moments(analysis.asset_returns)
    frontier = efficient_frontier(
        expected_returns,
        covariance,
        n_points=DEFAULT_FRONTIER_POINTS,
        max_weight=max_weight,
        risk_free_rate_annual=risk_free_rate_annual,
    )
    random_portfolios = generate_random_portfolios(
        expected_returns,
        covariance,
        n_portfolios=DEFAULT_RANDOM_PORTFOLIOS,
        max_weight=max_weight,
        risk_free_rate_annual=risk_free_rate_annual,
    )
    if strategy == "Minimum variance":
        result = minimum_variance_portfolio(
            expected_returns,
            covariance,
            max_weight=max_weight,
            risk_free_rate_annual=risk_free_rate_annual,
        )
    elif strategy == "Maximum Sharpe":
        result = maximum_sharpe_portfolio(
            expected_returns,
            covariance,
            max_weight=max_weight,
            risk_free_rate_annual=risk_free_rate_annual,
        )
    else:
        if target_return_annual is None:
            raise OptimizationError("A target annual return is required.")
        result = target_return_portfolio(
            expected_returns,
            covariance,
            target_return_annual,
            max_weight=max_weight,
            risk_free_rate_annual=risk_free_rate_annual,
        )
    optimised_analysis = build_portfolio_analysis(
        portfolio_prices,
        result.weights,
        risk_free_rate_annual=risk_free_rate_annual,
    )
    return {
        "frontier": frontier,
        "random_portfolios": random_portfolios,
        "result": result,
        "optimised_analysis": optimised_analysis,
    }


def _render_optimisation(
    analysis: PortfolioAnalysis,
    portfolio_prices: pd.DataFrame,
    *,
    dataset_signature: str,
    selected_assets: list[str],
    risk_free_rate_pct: float,
) -> None:
    """Render the Phase 04 optimisation workflow with explicit run and apply actions."""
    st.markdown(
        "**Constrained mean-variance optimisation** uses historical arithmetic expected "
        "returns and the annualised sample covariance matrix. All weights are long-only, "
        "fully invested, and capped by the maximum asset weight."
    )
    control_columns = st.columns(3)
    strategy = control_columns[0].selectbox(
        "Optimisation strategy",
        options=OPTIMISATION_STRATEGIES,
        key=f"optimisation_strategy_{dataset_signature}",
    )
    max_weight_pct = control_columns[1].number_input(
        "Maximum asset weight (%)",
        min_value=1.0,
        max_value=100.0,
        value=100.0,
        step=5.0,
        key=f"optimisation_max_weight_{dataset_signature}",
        help=(
            "Per-asset cap. The problem is infeasible when the number of selected "
            "assets multiplied by this cap is below 100%."
        ),
    )
    target_return_pct: float | None = None
    if strategy == "Target return":
        target_return_pct = control_columns[2].number_input(
            "Target annual return (%)",
            min_value=-100.0,
            max_value=200.0,
            value=10.0,
            step=0.5,
            key=f"optimisation_target_return_{dataset_signature}",
            help="Historical arithmetic target; infeasible targets are reported, never clipped.",
        )

    signature = _optimisation_signature(
        dataset_signature,
        selected_assets,
        risk_free_rate_pct=risk_free_rate_pct,
        max_weight_pct=max_weight_pct,
        strategy=strategy,
        target_return_pct=target_return_pct,
    )
    store_key = f"optimisation_result_{dataset_signature}"
    stored = st.session_state.get(store_key)
    stale = stored is not None and stored.get("signature") != signature
    if stale:
        st.info(
            "Optimisation inputs have changed. Click Run Optimisation to calculate "
            "results for the current inputs."
        )

    if st.button(
        "Run Optimisation",
        type="primary",
        key=f"run_optimisation_{dataset_signature}",
    ):
        try:
            computed = _compute_optimisation(
                analysis,
                portfolio_prices,
                strategy=strategy,
                target_return_annual=(
                    None if target_return_pct is None else target_return_pct / 100.0
                ),
                max_weight=max_weight_pct / 100.0,
                risk_free_rate_annual=risk_free_rate_pct / 100.0,
            )
        except (OptimizationError, PortfolioError, MetricError) as exc:
            st.session_state.pop(store_key, None)
            st.error(f"Optimisation failed: {exc}")
            return
        computed["signature"] = signature
        st.session_state[store_key] = computed
        stored = computed
        stale = False

    if stored is None or stale:
        if stored is None:
            st.info(
                "Configure the strategy and constraints, then click Run Optimisation. "
                "No optimisation runs automatically."
            )
        return

    frontier = stored["frontier"]
    result = stored["result"]
    optimised_analysis = stored["optimised_analysis"]
    random_portfolios = stored["random_portfolios"]

    for warning in frontier.warnings:
        st.warning(warning)
    for warning in result.warnings:
        st.caption(warning)

    performance = analysis.performance
    highlights: dict[str, tuple[float, float]] = {}
    current_return = float(performance["arithmetic_annualised_return"])
    current_volatility = float(performance["annualised_volatility"])
    if math.isfinite(current_return) and math.isfinite(current_volatility):
        highlights["Current portfolio"] = (current_volatility, current_return)
    highlights[f"Optimised ({strategy})"] = (
        result.volatility,
        result.expected_return,
    )
    minimum = frontier.minimum_variance
    highlights["Minimum variance"] = (minimum.volatility, minimum.expected_return)

    st.plotly_chart(
        efficient_frontier_figure(
            frontier.points,
            random_portfolios=random_portfolios.metrics,
            highlights=highlights,
        ),
        width="stretch",
        key=f"optimisation_frontier_chart_{dataset_signature}",
    )

    comparison = compare_portfolio_allocations(
        analysis.asset_returns,
        {"Current": analysis.weights, "Optimised": result.weights},
        risk_free_rate_annual=risk_free_rate_pct / 100.0,
        max_weight=max_weight_pct / 100.0,
    )
    st.markdown("**Current vs Optimised Model Statistics**")
    display = pd.DataFrame(index=comparison.index)
    for column, label in (
        ("expected_return", "Expected Return"),
        ("volatility", "Volatility"),
        ("sharpe_ratio", "Sharpe Ratio"),
        ("cagr", "Historical CAGR"),
        ("max_drawdown", "Maximum Drawdown"),
        ("largest_weight", "Largest Weight"),
    ):
        if column in {"sharpe_ratio"}:
            display[label] = [_format_ratio(value) for value in comparison[column]]
        else:
            display[label] = [_format_percent(value) for value in comparison[column]]
    display["Effective Holdings"] = [
        f"{value:.2f}" for value in comparison["effective_holdings"]
    ]
    display["Constraint Status"] = comparison["status"].astype(str)
    st.dataframe(display, width="stretch")

    allocation_table = pd.DataFrame(
        {
            "Asset": [str(asset) for asset in analysis.weights.index],
            "Current Weight": [
                f"{float(value) * 100.0:.4f}%" for value in analysis.weights.to_numpy()
            ],
            "Optimised Weight": [
                f"{float(value) * 100.0:.4f}%" for value in result.weights.to_numpy()
            ],
            "Change": [
                f"{(float(new) - float(old)) * 100.0:+.4f}%"
                for old, new in zip(
                    analysis.weights.to_numpy(), result.weights.to_numpy(), strict=False
                )
            ],
        }
    )
    st.dataframe(allocation_table, hide_index=True, width="stretch")

    st.plotly_chart(
        allocation_comparison_figure(
            pd.DataFrame(
                {
                    "Current": analysis.weights.to_numpy(dtype=float),
                    "Optimised": result.weights.to_numpy(dtype=float),
                },
                index=analysis.weights.index,
            )
        ),
        width="stretch",
        key=f"optimisation_allocation_chart_{dataset_signature}",
    )

    if (
        analysis.annualised_volatility > 0.0
        and optimised_analysis.annualised_volatility > 0.0
    ):
        st.plotly_chart(
            risk_contribution_comparison_figure(
                analysis.risk_contributions,
                optimised_analysis.risk_contributions,
            ),
            width="stretch",
            key=f"optimisation_risk_chart_{dataset_signature}",
        )
    else:
        st.caption(
            "Risk-contribution comparison is unavailable because one portfolio has "
            "zero volatility."
        )

    st.caption(
        "Optimised weights are model outputs based on in-sample historical estimates. "
        "They are not forecasts or personalised investment recommendations. Applying "
        "is always an explicit action."
    )
    apply_col, reset_col = st.columns(2)
    if apply_col.button(
        "Apply optimised allocation",
        key=f"apply_optimised_{dataset_signature}",
    ):
        _request_pending_allocation(
            dataset_signature,
            "Custom weights",
            {str(asset): float(value) for asset, value in result.weights.items()},
        )
    if reset_col.button(
        "Reset to equal weights",
        key=f"reset_optimised_{dataset_signature}",
    ):
        _request_pending_allocation(
            dataset_signature,
            "Equal weight",
            equal_weights(selected_assets).to_dict(),
        )


if __name__ == "__main__":
    main()
