"""PortfolioIQ — Investment Portfolio & Risk Analyzer (Phase 01 Application Shell)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from portfolioiq.data import (
    DEFAULT_DEMO_CSV_PATH,
    SYNTHETIC_BENCHMARK_COLUMN,
    SYNTHETIC_SERIES_DESCRIPTIONS,
    generate_demo_prices,
    load_demo_prices,
)


def _get_demo_dataframe() -> pd.DataFrame:
    """Load the persisted synthetic demo CSV if present, otherwise generate it in memory."""
    if DEFAULT_DEMO_CSV_PATH.exists():
        return load_demo_prices(DEFAULT_DEMO_CSV_PATH)
    return generate_demo_prices()


def main() -> None:
    """Render the Phase 01 PortfolioIQ Streamlit application shell."""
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

        uploaded_prices = None
        uploaded_benchmark = None
        if data_source == "Upload Historical CSV":
            uploaded_prices = st.file_uploader(
                "Asset Prices CSV (Date + asset columns)",
                type=["csv"],
                key="asset_prices_csv",
            )
            uploaded_benchmark = st.file_uploader(
                "Optional Benchmark CSV (Date + benchmark column)",
                type=["csv"],
                key="benchmark_csv",
            )

        st.divider()
        st.header("Portfolio Settings (Phase 02+)")
        st.number_input(
            "Annual Risk-Free Rate (%)",
            min_value=0.0,
            max_value=20.0,
            value=6.0,
            step=0.25,
            disabled=True,
            help="Configurable in Phase 02 once return and Sharpe calculations are enabled.",
        )
        st.selectbox(
            "Rebalancing Assumption",
            options=("Daily Rebalancing (MVP Default)",),
            index=0,
            disabled=True,
            help="Portfolio weighting and rebalancing analytics will be enabled in Phase 02.",
        )

    st.info(
        "Phase 01 Foundation Shell: Core analytical calculations, visualisations, portfolio "
        "optimisation, benchmark comparisons, stress tests, and report exports are not yet "
        "implemented and will be added in subsequent phases."
    )

    if data_source == "Synthetic Demo Mode":
        st.subheader("Synthetic Demo Dataset Preview")
        st.caption(
            "Mode: Synthetic Demo (Seed = 42). All series, including "
            f"{SYNTHETIC_BENCHMARK_COLUMN}, are fictional simulated trajectories "
            "and NOT actual Nifty 50 or stock market history."
        )

        demo_df = _get_demo_dataframe()
        date_min = demo_df["Date"].min().date()
        date_max = demo_df["Date"].max().date()
        series_count = len(demo_df.columns) - 1
        col1, col2, col3 = st.columns(3)
        col1.metric("Observations (Weekdays)", f"{len(demo_df)}")
        col2.metric("Date Range", f"{date_min} to {date_max}")
        col3.metric("Series Count", f"{series_count} (5 assets + 1 synthetic benchmark)")

        st.dataframe(demo_df.head(25), use_container_width=True, hide_index=True)

        with st.expander("Synthetic Series Dictionary"):
            dict_df = pd.DataFrame(
                [
                    {"Identifier": name, "Description": desc}
                    for name, desc in SYNTHETIC_SERIES_DESCRIPTIONS.items()
                ]
            )
            st.dataframe(dict_df, use_container_width=True, hide_index=True)
    else:
        st.subheader("CSV Upload Preview")
        if uploaded_prices is None:
            st.info(
                "Upload a daily historical price CSV in the sidebar (`Date` column followed by "
                "one column per asset). Full Financial Data Contract validation will be enabled "
                "in Phase 02."
            )
        else:
            raw_df = pd.read_csv(uploaded_prices)
            st.caption(f"Uploaded asset file: `{uploaded_prices.name}` ({len(raw_df)} rows)")
            st.dataframe(raw_df.head(25), use_container_width=True, hide_index=True)

            if uploaded_benchmark is not None:
                bench_df = pd.read_csv(uploaded_benchmark)
                st.caption(
                    f"Uploaded benchmark file: `{uploaded_benchmark.name}` ({len(bench_df)} rows)"
                )
                st.dataframe(bench_df.head(25), use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
