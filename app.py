"""PortfolioIQ — Investment Portfolio & Risk Analyzer (Phase 02 application)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from portfolioiq.data import (
    SYNTHETIC_BENCHMARK_COLUMN,
    SYNTHETIC_SERIES_DESCRIPTIONS,
    DataValidationError,
    PriceDataset,
    load_benchmark_csv,
    load_demo_dataset,
    load_price_csv,
)
from portfolioiq.metrics import MetricError, metrics_summary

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
            "No benchmark designated. Benchmark comparison will be enabled in a later phase."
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
        "observations. Volatility and Sharpe are annualised with 252 trading periods; "
        "CAGR uses actual elapsed calendar time (365.25 days/year)."
    )
    st.caption(
        "Historical performance—real or synthetic—is not indicative of future results."
    )


def _render_demo_preview(dataset: PriceDataset) -> None:
    """Show a small synthetic preview and the series dictionary without clutter."""
    with st.expander("Synthetic dataset preview (first 10 rows)"):
        st.dataframe(dataset.prices.head(10), use_container_width=True, hide_index=True)
        if dataset.benchmark is not None:
            benchmark_preview = dataset.benchmark.head(10).rename("Benchmark").reset_index()
            st.dataframe(benchmark_preview, use_container_width=True, hide_index=True)
        dictionary = pd.DataFrame(
            [
                {"Identifier": name, "Description": description}
                for name, description in SYNTHETIC_SERIES_DESCRIPTIONS.items()
            ]
        )
        st.dataframe(dictionary, use_container_width=True, hide_index=True)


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


def main() -> None:
    """Render the Phase 02 PortfolioIQ application."""
    st.set_page_config(
        page_title="PortfolioIQ — Investment Portfolio & Risk Analyzer",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.title("PortfolioIQ")
    st.caption("Investment Portfolio & Risk Analyzer")

    st.warning(
        "Educational-Use Disclaimer: PortfolioIQ is an educational analytics application "
        "under active development. It does not provide financial, investment, tax, or legal "
        "advice, nor any personalised investment recommendations. All demonstration series "
        "are purely synthetic."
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

    st.info(
        "Phase 02 scope: validated CSV ingestion and historical per-asset metrics. "
        "Portfolio weighting, optimisation, benchmark comparison, stress testing and "
        "report generation remain planned for later phases."
    )

    if data_source == "Synthetic Demo Mode":
        try:
            dataset = load_demo_dataset()
        except DataValidationError as exc:
            st.error(f"Could not load the synthetic demo dataset: {exc}")
            return

        st.subheader("Synthetic Demo Dataset")
        _render_dataset_overview(dataset)
        _render_disclaimers(dataset)
        _render_demo_preview(dataset)
    else:
        st.subheader("Uploaded Historical Dataset")
        if uploaded_prices is None:
            st.info(
                "Upload a daily historical price CSV in the sidebar (`Date` followed by "
                "one or more asset columns) to calculate metrics."
            )
            return
        dataset = _load_uploaded_dataset(uploaded_prices, uploaded_benchmark, benchmark_column)
        if dataset is None:
            return
        _render_dataset_overview(dataset)
        _render_disclaimers(dataset)

    st.subheader("Historical Asset Metrics")
    try:
        summary = metrics_summary(
            dataset.prices,
            risk_free_rate_annual=risk_free_rate_pct / 100.0,
        )
    except MetricError as exc:
        st.error(f"Could not calculate metrics: {exc}")
        return

    st.caption(
        f"Risk-free rate used for Sharpe: {risk_free_rate_pct:.2f}% annual "
        "(illustrative assumption, not a verified current market rate). "
        "Metrics are shown as decimals internally and formatted as percentages here. "
        "Undefined metrics are displayed as N/A."
    )
    st.dataframe(_format_metrics(summary), use_container_width=True)


if __name__ == "__main__":
    main()
