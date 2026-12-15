"""Tests for Phase 05 benchmark alignment, relative metrics, and rolling analytics."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from portfolioiq.benchmark import (
    BENCHMARK_METRIC_COLUMNS,
    MIN_COMPARISON_PRICE_OBSERVATIONS,
    ROLLING_METRIC_COLUMNS,
    ROLLING_WINDOW_OPTIONS,
    BenchmarkError,
    build_benchmark_comparison,
    rolling_benchmark_metrics,
)
from portfolioiq.metrics import (
    InsufficientDataError,
    InvalidInputError,
    annualised_sharpe,
    annualised_volatility,
    cagr,
    max_drawdown,
    total_return,
    wealth_index,
)


def _prices_from_returns(
    returns: list[float] | np.ndarray,
    *,
    start: float = 100.0,
    start_date: str = "2024-01-01",
) -> pd.Series:
    values = np.asarray(returns, dtype=float)
    prices = start * np.cumprod(np.concatenate(([1.0], 1.0 + values)))
    dates = pd.bdate_range(start_date, periods=len(prices))
    return pd.Series(prices, index=dates, name="SERIES")


def _asset_frame(returns: list[float], *, start_date: str = "2024-01-01") -> pd.DataFrame:
    series = _prices_from_returns(returns, start_date=start_date)
    return pd.DataFrame({"Date": series.index, "ASSET": series.to_numpy()})


def _comparison_fixture(*, risk_free_rate_annual: float = 0.0):
    benchmark_returns = np.array([0.01, 0.02, -0.03, 0.04])
    portfolio_returns = 0.005 + 1.2 * benchmark_returns
    asset_prices = _asset_frame(portfolio_returns.tolist())
    benchmark = _prices_from_returns(benchmark_returns.tolist())
    benchmark.name = "BENCH"
    comparison = build_benchmark_comparison(
        asset_prices,
        pd.Series({"ASSET": 1.0}),
        benchmark,
        benchmark_name="Nifty 50 TRI",
        risk_free_rate_annual=risk_free_rate_annual,
    )
    return comparison, portfolio_returns, benchmark_returns


def test_build_benchmark_comparison_relative_metrics_are_numerically_correct() -> None:
    comparison, portfolio_returns, benchmark_returns = _comparison_fixture()
    metrics = comparison.metrics
    active = portfolio_returns - benchmark_returns

    assert list(metrics.index) == list(BENCHMARK_METRIC_COLUMNS)
    assert metrics["beta"] == pytest.approx(1.2)
    assert metrics["correlation"] == pytest.approx(1.0)
    assert metrics["r_squared"] == pytest.approx(1.0)
    assert metrics["annualised_active_return"] == pytest.approx(
        float(np.mean(active)) * 252
    )
    assert metrics["tracking_error"] == pytest.approx(
        float(np.std(active, ddof=1)) * math.sqrt(252)
    )
    assert metrics["information_ratio"] == pytest.approx(
        float(np.mean(active)) / float(np.std(active, ddof=1)) * math.sqrt(252)
    )
    assert metrics["jensen_alpha"] == pytest.approx(
        (float(np.mean(portfolio_returns)) - 1.2 * float(np.mean(benchmark_returns)))
        * 252
    )
    assert metrics["outperformance_frequency"] == pytest.approx(0.75)
    assert metrics["return_observations"] == 4

    portfolio_total = float(np.prod(1.0 + portfolio_returns) - 1.0)
    benchmark_total = float(np.prod(1.0 + benchmark_returns) - 1.0)
    assert metrics["portfolio_total_return"] == pytest.approx(portfolio_total)
    assert metrics["benchmark_total_return"] == pytest.approx(benchmark_total)
    assert metrics["cumulative_active_return_difference"] == pytest.approx(
        portfolio_total - benchmark_total
    )
    assert metrics["relative_wealth"] == pytest.approx(
        (1.0 + portfolio_total) / (1.0 + benchmark_total) - 1.0
    )
    assert metrics["cagr_difference"] == pytest.approx(
        metrics["portfolio_cagr"] - metrics["benchmark_cagr"]
    )

    assert comparison.portfolio_wealth.iloc[0] == pytest.approx(100.0)
    assert comparison.benchmark_wealth.iloc[0] == pytest.approx(100.0)
    assert comparison.relative_wealth.index.equals(comparison.portfolio_wealth.index)
    assert np.allclose(
        comparison.relative_wealth.to_numpy(),
        comparison.portfolio_wealth.to_numpy()
        / comparison.benchmark_wealth.to_numpy()
        - 1.0,
    )
    assert np.allclose(
        comparison.active_returns.to_numpy(),
        comparison.portfolio_returns.to_numpy()
        - comparison.benchmark_returns.to_numpy(),
    )


def test_benchmark_performance_uses_shared_metric_conventions() -> None:
    comparison, _, benchmark_returns = _comparison_fixture()
    performance = comparison.benchmark_performance
    wealth = comparison.benchmark_wealth

    assert performance["total_return"] == pytest.approx(total_return(wealth))
    assert performance["cagr"] == pytest.approx(cagr(wealth))
    assert performance["annualised_volatility"] == pytest.approx(
        annualised_volatility(benchmark_returns)
    )
    assert performance["annualised_sharpe"] == pytest.approx(
        annualised_sharpe(benchmark_returns)
    )
    assert performance["max_drawdown"] == pytest.approx(max_drawdown(wealth))
    assert performance["arithmetic_annualised_return"] == pytest.approx(
        float(np.mean(benchmark_returns)) * 252
    )
    assert performance["return_observations"] == 4
    assert performance.name == "Nifty 50 TRI"
    assert np.allclose(
        wealth.to_numpy(),
        wealth_index(comparison.benchmark_prices).reindex(wealth.index).to_numpy(),
    )


def test_risk_free_rate_changes_jensen_alpha_as_expected() -> None:
    base, portfolio_returns, benchmark_returns = _comparison_fixture()
    with_rate, _, _ = _comparison_fixture(risk_free_rate_annual=0.06)
    daily_rf = (1.06 ** (1 / 252)) - 1.0
    expected_daily_alpha = (
        (float(np.mean(portfolio_returns)) - daily_rf)
        - 1.2 * (float(np.mean(benchmark_returns)) - daily_rf)
    )
    assert with_rate.metrics["jensen_alpha"] == pytest.approx(
        expected_daily_alpha * 252
    )
    assert with_rate.metrics["jensen_alpha"] != pytest.approx(
        base.metrics["jensen_alpha"]
    )


def test_alignment_uses_common_dates_without_forward_filling() -> None:
    asset_series = _prices_from_returns([0.01, 0.02, -0.01, 0.03, 0.01])
    benchmark_series = _prices_from_returns(
        [0.02, -0.01, 0.01, 0.02, 0.03], start_date="2024-01-02"
    )
    asset_prices = pd.DataFrame(
        {"Date": asset_series.index, "ASSET": asset_series.to_numpy()}
    )
    benchmark_series.name = "BENCH"

    comparison = build_benchmark_comparison(
        asset_prices,
        pd.Series({"ASSET": 1.0}),
        benchmark_series,
    )

    common = asset_series.index.intersection(benchmark_series.index)
    assert len(common) == 5
    assert comparison.benchmark_prices.index.equals(common)
    assert comparison.total_asset_observations == 6
    assert comparison.total_benchmark_observations == 6
    assert comparison.excluded_asset_observations == 1
    assert comparison.excluded_benchmark_observations == 1
    assert comparison.start_date == common[0]
    assert comparison.end_date == common[-1]
    assert np.allclose(
        comparison.benchmark_prices.to_numpy(),
        benchmark_series.loc[common].to_numpy(),
    )
    assert any("excluded 1 asset-only" in warning for warning in comparison.warnings)
    assert any("common period" in warning for warning in comparison.warnings)


def test_strictly_different_start_and_end_dates_trigger_period_warning() -> None:
    asset_series = _prices_from_returns([0.01, 0.02, 0.03, 0.01], start_date="2024-03-01")
    benchmark_series = _prices_from_returns(
        [0.02, 0.01, 0.02, 0.03, 0.01], start_date="2024-03-04"
    )
    asset_prices = pd.DataFrame(
        {"Date": asset_series.index, "ASSET": asset_series.to_numpy()}
    )
    benchmark_series.name = "BENCH"

    comparison = build_benchmark_comparison(
        asset_prices, pd.Series({"ASSET": 1.0}), benchmark_series
    )

    assert any("different start or end dates" in warning for warning in comparison.warnings)
    assert len(comparison.portfolio_returns) == 3


def test_irregular_observation_frequency_is_warned() -> None:
    dates = pd.to_datetime(
        ["2024-01-01", "2024-01-10", "2024-01-20", "2024-02-01", "2024-03-01"]
    )
    asset_prices = pd.DataFrame({"Date": dates, "ASSET": [100, 101, 102, 103, 104]})
    benchmark = pd.Series([50, 51, 52, 53, 54], index=dates, name="BENCH")

    comparison = build_benchmark_comparison(
        asset_prices, pd.Series({"ASSET": 1.0}), benchmark
    )

    assert any("non-daily" in warning for warning in comparison.warnings)


def test_insufficient_common_observations_are_rejected() -> None:
    asset_series = _prices_from_returns([0.01, 0.02])
    benchmark_series = _prices_from_returns(
        [0.02, 0.03], start_date="2024-02-01"
    )
    asset_prices = pd.DataFrame(
        {"Date": asset_series.index, "ASSET": asset_series.to_numpy()}
    )
    benchmark_series.name = "BENCH"
    common = asset_series.index.intersection(benchmark_series.index)
    assert len(common) == 0

    with pytest.raises(InsufficientDataError, match="common price observations"):
        build_benchmark_comparison(
            asset_prices, pd.Series({"ASSET": 1.0}), benchmark_series
        )


def test_minimum_common_observations_constant_is_documented() -> None:
    assert MIN_COMPARISON_PRICE_OBSERVATIONS == 3
    assert ROLLING_WINDOW_OPTIONS == (21, 63, 126, 252)


def test_benchmark_name_resolution_prefers_explicit_label() -> None:
    asset_prices = _asset_frame([0.01, 0.02, 0.03])
    benchmark = _prices_from_returns([0.02, 0.01, 0.02])
    benchmark.name = "ORIGINAL"

    named = build_benchmark_comparison(
        asset_prices,
        pd.Series({"ASSET": 1.0}),
        benchmark,
        benchmark_name="  Nifty 50  ",
        benchmark_is_synthetic=True,
    )
    assert named.benchmark_name == "Nifty 50"
    assert named.benchmark_is_synthetic is True

    fallback = build_benchmark_comparison(
        asset_prices,
        {"ASSET": 1.0},
        benchmark,
        benchmark_name="   ",
    )
    assert fallback.benchmark_name == "ORIGINAL"
    assert fallback.benchmark_performance.name == "ORIGINAL"


def test_benchmark_series_without_name_gets_generic_label() -> None:
    asset_prices = _asset_frame([0.01, 0.02, 0.03])
    benchmark = _prices_from_returns([0.02, 0.01, 0.02])
    benchmark.name = None

    comparison = build_benchmark_comparison(
        asset_prices, pd.Series({"ASSET": 1.0}), benchmark
    )

    assert comparison.benchmark_name == "Benchmark"


def test_zero_benchmark_variance_yields_undefined_relative_statistics() -> None:
    asset_prices = _asset_frame([0.01, 0.02, 0.03, 0.01])
    dates = pd.bdate_range("2024-01-01", periods=5)
    benchmark = pd.Series([100, 101, 102.01, 103.0301, 104.060401], index=dates)
    benchmark.name = "FLAT"

    comparison = build_benchmark_comparison(
        asset_prices, pd.Series({"ASSET": 1.0}), benchmark
    )

    assert math.isnan(comparison.metrics["beta"])
    assert math.isnan(comparison.metrics["jensen_alpha"])
    assert math.isnan(comparison.metrics["correlation"])
    assert math.isnan(comparison.metrics["r_squared"])
    assert comparison.metrics["tracking_error"] > 0.0


def test_constant_active_returns_yield_zero_tracking_error_and_undefined_ir() -> None:
    benchmark_returns = np.array([0.01, 0.02, -0.03, 0.04])
    asset_prices = _asset_frame((benchmark_returns + 0.01).tolist())
    benchmark = _prices_from_returns(benchmark_returns.tolist())
    benchmark.name = "BENCH"

    comparison = build_benchmark_comparison(
        asset_prices, pd.Series({"ASSET": 1.0}), benchmark
    )

    assert comparison.metrics["tracking_error"] == pytest.approx(0.0, abs=1e-12)
    assert math.isnan(comparison.metrics["information_ratio"])
    assert comparison.metrics["annualised_active_return"] == pytest.approx(2.52)
    assert comparison.metrics["outperformance_frequency"] == pytest.approx(1.0)


def test_invalid_periods_per_year_rejected() -> None:
    with pytest.raises(BenchmarkError, match="periods_per_year"):
        build_benchmark_comparison(
            _asset_frame([0.01, 0.02, 0.03]),
            {"ASSET": 1.0},
            _prices_from_returns([0.02, 0.01, 0.02]),
            periods_per_year=0,
        )


@pytest.mark.parametrize(
    ("asset_prices", "message"),
    [
        ("not a frame", "pandas DataFrame"),
        (pd.DataFrame(), "at least one asset column"),
        (
            pd.DataFrame(
                {"Date": pd.bdate_range("2024-01-01", periods=3), "A": [1, 2, 3], "A.1": [1, 2, 3]}
            ).set_axis(["Date", "A", "A"], axis=1),
            "unique",
        ),
        (pd.DataFrame({"A": [1, 2, 3]}), "Date"),
        (
            pd.DataFrame({"Date": ["2024-01-01", "bad", "2024-01-03"], "A": [1, 2, 3]}),
            "dates",
        ),
        (
            pd.DataFrame(
                {
                    "Date": pd.to_datetime(["2024-01-01", "2024-01-01", "2024-01-03"]),
                    "A": [1, 2, 3],
                }
            ),
            "unique",
        ),
        (
            pd.DataFrame(
                {
                    "Date": pd.to_datetime(["2024-01-03", "2024-01-01", "2024-01-02"]),
                    "A": [1, 2, 3],
                }
            ),
            "chronological",
        ),
        (
            pd.DataFrame(
                {
                    "Date": pd.bdate_range("2024-01-01", periods=3),
                    "A": [1.0, np.nan, 3.0],
                }
            ),
            "non-finite",
        ),
        (
            pd.DataFrame({"Date": pd.bdate_range("2024-01-01", periods=3), "A": [1.0, 0.0, 3.0]}),
            "positive",
        ),
        (
            pd.DataFrame({"Date": pd.bdate_range("2024-01-01", periods=3)}),
            "at least one asset column",
        ),
    ],
)
def test_invalid_asset_price_inputs_are_rejected(asset_prices, message: str) -> None:
    with pytest.raises(BenchmarkError, match=message):
        build_benchmark_comparison(
            asset_prices,
            {"ASSET": 1.0},
            _prices_from_returns([0.02, 0.01, 0.02]),
        )


@pytest.mark.parametrize(
    ("benchmark", "message"),
    [
        ("not a series", "Series or DataFrame"),
        (pd.DataFrame({"A": [1, 2, 3], "B": [4, 5, 6]}), "exactly one price column"),
        (
            pd.DataFrame(
                {
                    "Date": pd.bdate_range("2024-01-01", periods=3),
                    "A": [1, 2, 3],
                    "B": [4, 5, 6],
                }
            ),
            "exactly one benchmark price column",
        ),
        (
            pd.DataFrame({"A": [1, 2, 3]}),
            "must include a 'Date' column or DatetimeIndex",
        ),
        (pd.Series([1.0, 2.0, 3.0]), "DatetimeIndex"),
        (pd.Series([], dtype=float), "DatetimeIndex"),
        (
            pd.Series(
                [1.0, 2.0, 3.0],
                index=pd.to_datetime(["2024-01-01", "2024-01-01", "2024-01-02"]),
            ),
            "unique",
        ),
        (
            pd.Series(
                [1.0, 2.0, 3.0],
                index=pd.to_datetime(["2024-01-03", "2024-01-01", "2024-01-02"]),
            ),
            "chronological",
        ),
        (
            pd.Series([1.0, np.nan, 3.0], index=pd.bdate_range("2024-01-01", periods=3)),
            "non-finite",
        ),
        (
            pd.Series([1.0, -2.0, 3.0], index=pd.bdate_range("2024-01-01", periods=3)),
            "positive",
        ),
    ],
)
def test_invalid_benchmark_inputs_are_rejected(benchmark, message: str) -> None:
    with pytest.raises(BenchmarkError, match=message):
        build_benchmark_comparison(
            _asset_frame([0.01, 0.02, 0.03]), {"ASSET": 1.0}, benchmark
        )


def test_empty_benchmark_series_is_rejected_explicitly() -> None:
    empty = pd.Series([], index=pd.DatetimeIndex([]), dtype=float, name="BENCH")
    with pytest.raises(BenchmarkError, match="at least one observation"):
        build_benchmark_comparison(_asset_frame([0.01, 0.02, 0.03]), {"ASSET": 1.0}, empty)


def test_benchmark_dataframe_with_date_column_is_supported() -> None:
    dates = pd.bdate_range("2024-01-01", periods=4)
    benchmark_frame = pd.DataFrame({"Date": dates, "BENCH": [100.0, 101.0, 102.0, 103.0]})

    comparison = build_benchmark_comparison(
        _asset_frame([0.01, 0.02, 0.03, 0.01]),
        {"ASSET": 1.0},
        benchmark_frame,
    )

    assert comparison.benchmark_name == "BENCH"
    assert comparison.benchmark_prices.tolist() == [100.0, 101.0, 102.0, 103.0]


def test_asset_prices_with_datetime_index_are_supported() -> None:
    asset_series = _prices_from_returns([0.01, 0.02, 0.03, 0.01])
    asset_prices = pd.DataFrame({"ASSET": asset_series.to_numpy()}, index=asset_series.index)
    benchmark = _prices_from_returns([0.02, 0.01, 0.02, 0.03])
    benchmark.name = "BENCH"

    comparison = build_benchmark_comparison(
        asset_prices, {"ASSET": 1.0}, benchmark
    )

    assert comparison.return_observations == 4


def test_rolling_metrics_match_manual_window_calculation() -> None:
    portfolio_returns = np.array([0.01, 0.02, -0.01, 0.03, 0.00, 0.02])
    benchmark_returns = np.array([0.00, 0.01, 0.01, -0.02, 0.02, 0.01])
    dates = pd.bdate_range("2024-01-01", periods=len(portfolio_returns))

    rolling = rolling_benchmark_metrics(
        pd.Series(portfolio_returns, index=dates),
        pd.Series(benchmark_returns, index=dates),
        window=3,
    )

    assert list(rolling.columns) == list(ROLLING_METRIC_COLUMNS)
    assert len(rolling) == 4
    assert rolling.index[0] == dates[2]
    assert rolling.index[-1] == dates[-1]

    end = 3
    p = portfolio_returns[end - 3 : end]
    b = benchmark_returns[end - 3 : end]
    active = p - b
    expected_beta = float(np.cov(p, b, ddof=1)[0, 1]) / float(np.var(b, ddof=1))
    expected_correlation = float(np.corrcoef(p, b)[0, 1])
    expected_te = float(np.std(active, ddof=1)) * math.sqrt(252)
    expected_ir = float(np.mean(active)) / float(np.std(active, ddof=1)) * math.sqrt(252)
    first = rolling.iloc[0]
    assert first["beta"] == pytest.approx(expected_beta)
    assert first["correlation"] == pytest.approx(expected_correlation)
    assert first["tracking_error"] == pytest.approx(expected_te)
    assert first["information_ratio"] == pytest.approx(expected_ir)


def test_rolling_metrics_have_no_lookahead_leakage() -> None:
    portfolio_returns = np.array([0.01, 0.02, -0.01, 0.03, 0.00, 0.02, 0.01])
    benchmark_returns = np.array([0.00, 0.01, 0.01, -0.02, 0.02, 0.01, -0.01])
    dates = pd.bdate_range("2024-01-01", periods=len(portfolio_returns))
    original = rolling_benchmark_metrics(
        pd.Series(portfolio_returns, index=dates),
        pd.Series(benchmark_returns, index=dates),
        window=3,
    )
    modified_returns = portfolio_returns.copy()
    modified_returns[-1] = 0.5
    modified = rolling_benchmark_metrics(
        pd.Series(modified_returns, index=dates),
        pd.Series(benchmark_returns, index=dates),
        window=3,
    )

    pd.testing.assert_frame_equal(original.iloc[:-1], modified.iloc[:-1])
    assert not np.allclose(original.iloc[-1].to_numpy(), modified.iloc[-1].to_numpy())


def test_rolling_metrics_align_two_datetime_indexes_by_common_dates() -> None:
    dates = pd.bdate_range("2024-01-01", periods=6)
    portfolio = pd.Series([0.01, 0.02, -0.01, 0.03, 0.00, 0.02], index=dates)
    benchmark = pd.Series([0.0, 0.01, 0.01, -0.02, 0.02], index=dates[1:])

    rolling = rolling_benchmark_metrics(portfolio, benchmark, window=2)

    assert rolling.index.equals(dates[2:])
    assert len(rolling) == 4


def test_rolling_metrics_without_common_dates_is_rejected() -> None:
    first = pd.Series([0.01, 0.02, 0.03], index=pd.bdate_range("2024-01-01", periods=3))
    second = pd.Series([0.01, 0.02, 0.03], index=pd.bdate_range("2024-02-01", periods=3))
    with pytest.raises(InsufficientDataError, match="aligned return observations"):
        rolling_benchmark_metrics(first, second, window=2)


def test_rolling_metrics_require_matching_non_datetime_indexes() -> None:
    with pytest.raises(BenchmarkError, match="share an index"):
        rolling_benchmark_metrics(
            pd.Series([0.01, 0.02, 0.03], index=[0, 1, 2]),
            pd.Series([0.01, 0.02, 0.03], index=[1, 2, 3]),
            window=2,
        )


@pytest.mark.parametrize("window", [True, 1, 0, -2, 2.5, "3"])
def test_rolling_window_validation(window) -> None:
    dates = pd.bdate_range("2024-01-01", periods=4)
    with pytest.raises(BenchmarkError, match="window"):
        rolling_benchmark_metrics(
            pd.Series([0.01, 0.02, 0.03, 0.01], index=dates),
            pd.Series([0.0, 0.01, 0.02, 0.01], index=dates),
            window=window,
        )


def test_rolling_invalid_periods_per_year() -> None:
    dates = pd.bdate_range("2024-01-01", periods=4)
    with pytest.raises(BenchmarkError, match="periods_per_year"):
        rolling_benchmark_metrics(
            pd.Series([0.01, 0.02, 0.03, 0.01], index=dates),
            pd.Series([0.0, 0.01, 0.02, 0.01], index=dates),
            window=2,
            periods_per_year=0,
        )


def test_rolling_window_larger_than_history_returns_empty_frame() -> None:
    dates = pd.bdate_range("2024-01-01", periods=4)
    rolling = rolling_benchmark_metrics(
        pd.Series([0.01, 0.02, 0.03, 0.01], index=dates),
        pd.Series([0.0, 0.01, 0.02, 0.01], index=dates),
        window=10,
    )
    assert rolling.empty
    assert list(rolling.columns) == list(ROLLING_METRIC_COLUMNS)


def test_rolling_zero_variance_and_constant_active_are_undefined_not_zero() -> None:
    dates = pd.bdate_range("2024-01-01", periods=4)
    portfolio = pd.Series([0.01, 0.02, 0.03, 0.04], index=dates)
    benchmark = pd.Series([0.0, 0.01, 0.02, 0.03], index=dates)

    rolling = rolling_benchmark_metrics(portfolio, benchmark, window=2)

    assert rolling["tracking_error"].eq(0.0).all()
    assert rolling["information_ratio"].isna().all()
    assert np.allclose(rolling["beta"].to_numpy(), 1.0)
    assert np.allclose(rolling["correlation"].to_numpy(), 1.0)

    flat_benchmark = pd.Series([0.01, 0.01, 0.01, 0.01], index=dates)
    flat = rolling_benchmark_metrics(portfolio, flat_benchmark, window=2)
    assert flat["beta"].isna().all()
    assert flat["correlation"].isna().all()


def test_rolling_rejects_non_finite_returns() -> None:
    dates = pd.bdate_range("2024-01-01", periods=3)
    with pytest.raises(InvalidInputError, match="Portfolio returns"):
        rolling_benchmark_metrics(
            pd.Series([0.01, np.nan, 0.03], index=dates),
            pd.Series([0.0, 0.01, 0.02], index=dates),
            window=2,
        )
    with pytest.raises(InvalidInputError, match="Benchmark returns"):
        rolling_benchmark_metrics(
            pd.Series([0.01, 0.02, 0.03], index=dates),
            pd.Series([0.0, np.inf, 0.02], index=dates),
            window=2,
        )


def test_rolling_accepts_non_series_sequences_with_shared_index_length() -> None:
    rolling = rolling_benchmark_metrics([0.01, 0.02, 0.03], [0.0, 0.01, 0.02], window=2)
    assert len(rolling) == 2
    assert list(rolling.index) == [1, 2]
    assert rolling.to_numpy().dtype == np.float64


def test_aligned_observation_property_matches_price_series() -> None:
    comparison, _, _ = _comparison_fixture()
    assert comparison.aligned_price_observations == len(comparison.benchmark_prices)
    assert comparison.aligned_price_observations == 5


def test_asset_datetime_index_with_missing_date_is_rejected() -> None:
    asset_prices = pd.DataFrame(
        {"ASSET": [1.0, 2.0, 3.0]},
        index=pd.DatetimeIndex(["2024-01-01", "2024-01-02", None]),
    )
    with pytest.raises(BenchmarkError, match="missing dates"):
        build_benchmark_comparison(
            asset_prices,
            {"ASSET": 1.0},
            _prices_from_returns([0.02, 0.01, 0.02]),
        )


def test_benchmark_dataframe_with_duplicate_column_names_is_rejected() -> None:
    benchmark = pd.DataFrame(
        [["2024-01-01", 100.0, 101.0], ["2024-01-02", 101.0, 102.0]],
        columns=["Date", "BENCH", "BENCH"],
    )
    with pytest.raises(BenchmarkError, match="Benchmark column names must be unique"):
        build_benchmark_comparison(
            _asset_frame([0.01, 0.02, 0.03]), {"ASSET": 1.0}, benchmark
        )


def test_benchmark_dataframe_with_invalid_date_is_rejected() -> None:
    benchmark = pd.DataFrame(
        {"Date": ["2024-01-01", "not-a-date", "2024-01-03"], "BENCH": [100, 101, 102]}
    )
    with pytest.raises(BenchmarkError, match="missing or invalid dates"):
        build_benchmark_comparison(
            _asset_frame([0.01, 0.02, 0.03]), {"ASSET": 1.0}, benchmark
        )


def test_benchmark_dataframe_without_date_column_uses_datetime_index() -> None:
    dates = pd.bdate_range("2024-01-01", periods=4)
    benchmark = pd.DataFrame({"BENCH": [100.0, 101.0, 102.0, 103.0]}, index=dates)

    comparison = build_benchmark_comparison(
        _asset_frame([0.01, 0.02, 0.03, 0.01]), {"ASSET": 1.0}, benchmark
    )

    assert comparison.benchmark_name == "BENCH"
    assert comparison.benchmark_prices.index.equals(dates)


def test_benchmark_datetime_index_with_missing_date_is_rejected() -> None:
    benchmark = pd.Series(
        [100.0, 101.0, 102.0],
        index=pd.DatetimeIndex(["2024-01-01", "2024-01-02", None]),
    )
    with pytest.raises(BenchmarkError, match="Benchmark dates contain missing"):
        build_benchmark_comparison(
            _asset_frame([0.01, 0.02, 0.03]), {"ASSET": 1.0}, benchmark
        )
