"""Foundation tests for PortfolioIQ Phase 01."""

from __future__ import annotations

import importlib
from pathlib import Path

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from portfolioiq.data import (
    ALL_DEMO_COLUMNS,
    DEFAULT_DEMO_CSV_PATH,
    DEFAULT_START_PRICE,
    SYNTHETIC_BENCHMARK_COLUMN,
    generate_demo_prices,
    load_demo_prices,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_package_modules_importable() -> None:
    """All planned portfolioiq package modules import cleanly."""
    module_names = [
        "portfolioiq",
        "portfolioiq.data",
        "portfolioiq.metrics",
        "portfolioiq.portfolio",
        "portfolioiq.optimization",
        "portfolioiq.benchmark",
        "portfolioiq.stress",
        "portfolioiq.charts",
        "portfolioiq.reports",
    ]
    for name in module_names:
        module = importlib.import_module(name)
        assert module is not None


def test_demo_dataset_reproducibility() -> None:
    """Generating demo prices with the default seed is deterministic and matches the CSV."""
    df_first = generate_demo_prices()
    df_second = generate_demo_prices()
    pd.testing.assert_frame_equal(df_first, df_second)

    assert DEFAULT_DEMO_CSV_PATH.exists(), "data/demo_prices.csv must exist in repository."
    df_csv = load_demo_prices(DEFAULT_DEMO_CSV_PATH)
    pd.testing.assert_frame_equal(df_first, df_csv)


def test_demo_dataset_schema_and_values() -> None:
    """Demo dataset satisfies the Phase 01 data contract."""
    df = load_demo_prices(DEFAULT_DEMO_CSV_PATH)

    expected_columns = ["Date", *ALL_DEMO_COLUMNS]
    assert list(df.columns) == expected_columns
    assert SYNTHETIC_BENCHMARK_COLUMN in df.columns

    # Approximately three years of weekday observations
    assert 750 <= len(df) <= 800
    assert (df["Date"].dt.day_of_week < 5).all()

    # No missing values anywhere
    assert not df.isna().any().any()

    # Unique and strictly chronologically ordered dates
    assert df["Date"].is_unique
    assert df["Date"].is_monotonic_increasing

    # Positive, finite prices with consistent starting price
    price_values = df[list(ALL_DEMO_COLUMNS)].to_numpy(dtype=float)
    assert np.isfinite(price_values).all()
    assert (price_values > 0.0).all()
    assert np.allclose(price_values[0], DEFAULT_START_PRICE)


def test_demo_dataset_contains_simulated_downturn() -> None:
    """Demo dataset includes at least one material simulated market downturn."""
    df = load_demo_prices(DEFAULT_DEMO_CSV_PATH)
    bench = df[SYNTHETIC_BENCHMARK_COLUMN]
    running_max = bench.cummax()
    drawdown = (bench - running_max) / running_max
    # Ensure a meaningful simulated downturn (at least 8% peak-to-trough drop)
    assert drawdown.min() <= -0.08


def test_streamlit_app_startup() -> None:
    """Streamlit application shell starts cleanly without runtime exceptions."""
    app_path = REPO_ROOT / "app.py"
    at = AppTest.from_file(str(app_path))
    at.run(timeout=30)

    assert not at.exception
    assert len(at.title) >= 1
    assert at.title[0].value == "PortfolioIQ"
    assert any("Investment Portfolio & Risk Analyzer" in c.value for c in at.caption)
    assert len(at.dataframe) >= 1


def test_streamlit_phase03_dashboard_sections() -> None:
    """The Phase 03 dashboard renders tabs, KPI cards, and portfolio tables."""
    app_path = REPO_ROOT / "app.py"
    at = AppTest.from_file(str(app_path))
    at.run(timeout=30)

    assert not at.exception
    assert [tab.label for tab in at.tabs] == [
        "Overview",
        "Performance",
        "Risk & Diversification",
        "Portfolio Optimisation",
        "Asset Analysis",
        "Benchmark Comparison",
        "Stress Testing",
        "Reports & Downloads",
    ]
    metric_labels = [metric.label for metric in at.metric]
    for label in (
        "Total Return",
        "CAGR",
        "Annualised Volatility",
        "Sharpe Ratio",
        "Maximum Drawdown",
        "Diversification Ratio",
        "HHI",
        "Effective Holdings",
    ):
        assert label in metric_labels
    assert len(at.dataframe) >= 5


def test_streamlit_custom_allocation_with_applied_weights() -> None:
    """An applied custom allocation renders analytics without runtime errors."""
    import app as app_module
    from portfolioiq.data import load_demo_dataset

    dataset = load_demo_dataset()
    signature = app_module._dataset_signature(dataset)
    selection_key = app_module._hash_key(signature, *dataset.asset_names)
    weights = {asset: 0.0 for asset in dataset.asset_names}
    weights[dataset.asset_names[0]] = 1.0

    at = AppTest.from_file(str(REPO_ROOT / "app.py"))
    at.session_state[f"applied_weights_{selection_key}"] = weights
    at.session_state[f"allocation_mode_{signature}"] = "Custom weights"
    at.run(timeout=30)

    assert not at.exception
    metric_pairs = {metric.label: metric.value for metric in at.metric}
    assert metric_pairs["Allocation total"] == "100.00%"
    assert metric_pairs["Remaining unallocated"] == "0.00%"
    assert "Total Return" in metric_pairs


def test_streamlit_custom_allocation_without_apply_shows_prompt() -> None:
    """Custom mode does not silently calculate before weights are applied."""
    at = AppTest.from_file(str(REPO_ROOT / "app.py"))
    at.run(timeout=30)
    allocation_mode = next(radio for radio in at.radio if radio.label == "Allocation mode")
    allocation_mode.set_value("Custom weights").run(timeout=30)

    assert not at.exception
    assert any(
        "Apply custom weights" in info.value for info in at.info
    )
    metric_labels = [metric.label for metric in at.metric]
    assert "Allocation total" in metric_labels
    assert "Total Return" not in metric_labels


def _demo_signature() -> str:
    import app as app_module
    from portfolioiq.data import load_demo_dataset

    return app_module._dataset_signature(load_demo_dataset())


def test_streamlit_optimisation_requires_explicit_run() -> None:
    """The optimisation tab never computes results before an explicit click."""
    at = AppTest.from_file(str(REPO_ROOT / "app.py"))
    at.run(timeout=30)

    assert not at.exception
    assert any(
        "No optimisation runs automatically" in info.value for info in at.info
    )
    assert "Apply optimised allocation" not in [button.label for button in at.button]


def test_streamlit_optimisation_run_displays_results_and_invalidates_on_change() -> None:
    """A run renders comparison actions; changing a constraint flags results stale."""
    signature = _demo_signature()
    at = AppTest.from_file(str(REPO_ROOT / "app.py"))
    at.run(timeout=30)
    at.button(key=f"run_optimisation_{signature}").click()
    at.run(timeout=60)

    assert not at.exception
    assert "Apply optimised allocation" in [button.label for button in at.button]
    assert "Reset to equal weights" in [button.label for button in at.button]
    assert any("in-sample" in caption.value for caption in at.caption)

    at.number_input(key=f"optimisation_max_weight_{signature}").set_value(50.0)
    at.run(timeout=30)

    assert not at.exception
    assert any(
        "inputs have changed" in info.value for info in at.info
    )
    assert "Apply optimised allocation" not in [button.label for button in at.button]


def test_streamlit_applies_optimised_weights_only_on_click() -> None:
    """Applying optimised weights switches to custom mode and drives analytics."""
    signature = _demo_signature()
    at = AppTest.from_file(str(REPO_ROOT / "app.py"))
    at.run(timeout=30)
    at.button(key=f"run_optimisation_{signature}").click()
    at.run(timeout=60)
    at.button(key=f"apply_optimised_{signature}").click()
    at.run(timeout=60)

    assert not at.exception
    allocation_mode = next(radio for radio in at.radio if radio.label == "Allocation mode")
    assert allocation_mode.value == "Custom weights"
    metric_pairs = {metric.label: metric.value for metric in at.metric}
    assert metric_pairs["Allocation total"] == "100.00%"
    assert metric_pairs["Remaining unallocated"] == "0.00%"
    assert "Total Return" in metric_pairs


def test_streamlit_optimisation_reset_returns_to_equal_mode() -> None:
    """The reset control explicitly returns the allocation mode to equal weight."""
    signature = _demo_signature()
    at = AppTest.from_file(str(REPO_ROOT / "app.py"))
    at.run(timeout=30)
    at.button(key=f"run_optimisation_{signature}").click()
    at.run(timeout=60)
    at.button(key=f"reset_optimised_{signature}").click()
    at.run(timeout=60)

    assert not at.exception
    allocation_mode = next(radio for radio in at.radio if radio.label == "Allocation mode")
    assert allocation_mode.value == "Equal weight"
    metric_pairs = {metric.label: metric.value for metric in at.metric}
    assert "Total Return" in metric_pairs


def test_streamlit_benchmark_tab_renders_relative_metrics() -> None:
    """The synthetic demo renders the Phase 05 benchmark comparison."""
    at = AppTest.from_file(str(REPO_ROOT / "app.py"))
    at.run(timeout=30)

    assert not at.exception
    assert "Benchmark Comparison" in [tab.label for tab in at.tabs]
    metric_labels = [metric.label for metric in at.metric]
    for label in (
        "Portfolio Total Return",
        "Benchmark Total Return",
        "Cumulative Difference",
        "Annualised Active Return",
        "Tracking Error",
        "Information Ratio",
        "Beta",
        "Jensen's Alpha",
        "R-squared",
        "Pearson Correlation",
        "Outperformance Frequency",
        "CAGR Difference",
    ):
        assert label in metric_labels
    assert any(
        "Synthetic benchmark disclosure" in caption.value for caption in at.caption
    )
    rolling_windows = [
        selectbox
        for selectbox in at.selectbox
        if selectbox.label == "Rolling window (observations)"
    ]
    assert rolling_windows and rolling_windows[0].value == 63


def test_streamlit_no_benchmark_mode_hides_relative_metrics() -> None:
    """Selecting no-benchmark mode disables comparison without breaking analytics."""
    at = AppTest.from_file(str(REPO_ROOT / "app.py"))
    at.run(timeout=30)
    benchmark_mode = next(
        radio for radio in at.radio if radio.label == "Benchmark comparison"
    )
    benchmark_mode.set_value("No benchmark")
    at.run(timeout=30)

    assert not at.exception
    assert any("No-benchmark mode is active" in info.value for info in at.info)
    metric_labels = [metric.label for metric in at.metric]
    assert "Beta" not in metric_labels
    assert "Total Return" in metric_labels


def test_streamlit_benchmark_updates_after_allocation_change() -> None:
    """Benchmark relative metrics follow the currently applied allocation."""
    import app as app_module
    from portfolioiq.data import load_demo_dataset

    at = AppTest.from_file(str(REPO_ROOT / "app.py"))
    at.run(timeout=30)
    before = {metric.label: metric.value for metric in at.metric}

    dataset = load_demo_dataset()
    signature = app_module._dataset_signature(dataset)
    selection_key = app_module._hash_key(signature, *dataset.asset_names)
    weights = {asset: 0.0 for asset in dataset.asset_names}
    weights[dataset.asset_names[0]] = 1.0
    at.session_state[f"applied_weights_{selection_key}"] = weights
    at.session_state[f"allocation_mode_{signature}"] = "Custom weights"
    at.run(timeout=30)

    after = {metric.label: metric.value for metric in at.metric}
    assert not at.exception
    assert before["Beta"] != after["Beta"]


def test_streamlit_risk_free_rate_change_updates_benchmark_alpha() -> None:
    """Benchmark alpha recomputes when the risk-free rate changes."""
    at = AppTest.from_file(str(REPO_ROOT / "app.py"))
    at.run(timeout=30)
    before = {metric.label: metric.value for metric in at.metric}

    risk_free = next(
        number_input
        for number_input in at.number_input
        if number_input.label == "Annual Risk-Free Rate (%)"
    )
    risk_free.set_value(2.0)
    at.run(timeout=30)
    after = {metric.label: metric.value for metric in at.metric}

    assert not at.exception
    assert before["Jensen's Alpha"] != after["Jensen's Alpha"]


def test_streamlit_benchmark_label_selection_is_applied() -> None:
    """The selected benchmark label is shown without implying real index data."""
    at = AppTest.from_file(str(REPO_ROOT / "app.py"))
    at.run(timeout=30)
    label_select = next(
        selectbox for selectbox in at.selectbox if selectbox.label == "Benchmark label"
    )
    label_select.set_value("Nifty 50 TRI")
    at.run(timeout=30)

    assert not at.exception
    assert any("Nifty 50 TRI" in markdown.value for markdown in at.markdown)
    assert any(
        "NOT actual index history" in caption.value for caption in at.caption
    )


def test_streamlit_rolling_window_selection_updates_chart() -> None:
    """Changing the rolling window keeps the benchmark tab operational."""
    at = AppTest.from_file(str(REPO_ROOT / "app.py"))
    at.run(timeout=30)
    window_select = next(
        selectbox
        for selectbox in at.selectbox
        if selectbox.label == "Rolling window (observations)"
    )
    window_select.set_value(252)
    at.run(timeout=30)

    assert not at.exception
    window_select = next(
        selectbox
        for selectbox in at.selectbox
        if selectbox.label == "Rolling window (observations)"
    )
    assert window_select.value == 252


def test_streamlit_stress_tab_renders_hypothetical_scenario() -> None:
    """The Phase 06 stress tab renders default shocks and disclosures."""
    at = AppTest.from_file(str(REPO_ROOT / "app.py"))
    at.run(timeout=30)

    assert not at.exception
    assert "Stress Testing" in [tab.label for tab in at.tabs]
    metric_pairs = {metric.label: metric.value for metric in at.metric}
    assert metric_pairs["Estimated Portfolio Change"] == "-10.00%"
    assert metric_pairs["Remaining Portfolio Value"].startswith("INR ")
    assert any(
        "not a forecast" in caption.value for caption in at.caption
    )
    assert any(
        "Predefined Scenario Comparison" in markdown.value
        for markdown in at.markdown
    )


def test_streamlit_stress_historical_mode_renders_retrospective_metrics() -> None:
    """Switching to historical mode uses actual dataset dates and benchmark alignment."""
    at = AppTest.from_file(str(REPO_ROOT / "app.py"))
    at.run(timeout=30)
    mode = next(
        radio for radio in at.radio if radio.label == "Stress-testing mode"
    )
    mode.set_value("Historical period")
    at.run(timeout=30)

    assert not at.exception
    metric_labels = [metric.label for metric in at.metric]
    for label in (
        "Portfolio Return",
        "Maximum Drawdown",
        "Annualised Volatility",
        "Worst Single Return",
        "Starting Value",
        "Ending Value",
        "Estimated Change",
        "Benchmark Return",
        "Aligned Price Observations",
    ):
        assert label in metric_labels
    assert any(
        "Retrospective analysis applies today's target weights" in caption.value
        for caption in at.caption
    )


def test_streamlit_stress_compares_only_valid_optimisation_results() -> None:
    """Hypothetical shocks compare against a valid optimisation, not a stale one."""
    signature = _demo_signature()
    at = AppTest.from_file(str(REPO_ROOT / "app.py"))
    at.run(timeout=30)
    assert any(
        "Run a valid optimisation" in caption.value for caption in at.caption
    )

    at.button(key=f"run_optimisation_{signature}").click()
    at.run(timeout=60)
    assert not at.exception
    assert any(
        "Current vs Optimised Allocation (Same Shocks)" in markdown.value
        for markdown in at.markdown
    )

    at.number_input(key=f"optimisation_max_weight_{signature}").set_value(50.0)
    at.run(timeout=30)
    assert not at.exception
    assert any(
        "Run a valid optimisation" in caption.value for caption in at.caption
    )


def test_streamlit_reports_require_explicit_generation_and_offer_downloads() -> None:
    """The Reports tab previews contents and creates downloads only on request."""
    signature = _demo_signature()
    at = AppTest.from_file(str(REPO_ROOT / "app.py"))
    at.run(timeout=30)

    assert not at.exception
    assert "Reports & Downloads" in [tab.label for tab in at.tabs]
    assert any("Report contents preview" in markdown.value for markdown in at.markdown)
    initial_keys = {button.key for button in at.download_button}
    assert "asset_price_template_download" in initial_keys
    assert not any(key.endswith(signature) for key in initial_keys)
    assert any(
        "Click Generate Reports & Downloads" in info.value for info in at.info
    )

    at.button(key=f"generate_reports_{signature}").click()
    at.run(timeout=60)

    assert not at.exception
    assert any("Reports generated from the current analysis" in item.value for item in at.success)
    download_keys = {button.key for button in at.download_button}
    assert f"download_report_html_{signature}" in download_keys
    assert f"download_report_zip_{signature}" in download_keys
    assert f"download_portfolio_allocation.csv_{signature}" in download_keys
    assert f"download_benchmark_comparison.csv_{signature}" in download_keys
    assert f"download_stress_testing.csv_{signature}" in download_keys
    assert f"download_optimised_allocation.csv_{signature}" not in download_keys


def test_streamlit_reports_generation_invalidates_when_inputs_change() -> None:
    """Generated reports are discarded when the current analysis inputs change."""
    signature = _demo_signature()
    at = AppTest.from_file(str(REPO_ROOT / "app.py"))
    at.run(timeout=30)
    at.button(key=f"generate_reports_{signature}").click()
    at.run(timeout=60)
    assert f"download_report_html_{signature}" in {
        button.key for button in at.download_button
    }

    risk_free = next(
        number_input
        for number_input in at.number_input
        if number_input.label == "Annual Risk-Free Rate (%)"
    )
    risk_free.set_value(2.0)
    at.run(timeout=30)

    assert not at.exception
    assert any("Inputs changed since the last report" in info.value for info in at.info)
    assert f"download_report_html_{signature}" not in {
        button.key for button in at.download_button
    }


def test_streamlit_reports_include_valid_optimisation_after_run() -> None:
    """A valid optimisation adds its CSV only after report regeneration."""
    signature = _demo_signature()
    at = AppTest.from_file(str(REPO_ROOT / "app.py"))
    at.run(timeout=30)
    at.button(key=f"run_optimisation_{signature}").click()
    at.run(timeout=60)
    at.button(key=f"generate_reports_{signature}").click()
    at.run(timeout=60)

    assert not at.exception
    assert f"download_optimised_allocation.csv_{signature}" in {
        button.key for button in at.download_button
    }
    assert any(
        "Valid optimisation results" in markdown.value for markdown in at.markdown
    )


def test_streamlit_onboarding_and_asset_template_are_available() -> None:
    """The final application offers onboarding guidance and a price CSV template."""
    at = AppTest.from_file(str(REPO_ROOT / "app.py"))
    at.run(timeout=30)

    assert not at.exception
    assert any("How to use PortfolioIQ" in expander.label for expander in at.expander)
    template = at.download_button(key="asset_price_template_download")
    assert template.value is not None
