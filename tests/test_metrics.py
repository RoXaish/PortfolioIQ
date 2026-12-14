"""Tests for the PortfolioIQ financial metrics engine."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from portfolioiq.metrics import (
    InsufficientDataError,
    InvalidInputError,
    InvalidRiskFreeRateError,
    annualised_sharpe,
    annualised_volatility,
    cagr,
    correlation_matrix,
    covariance_matrix,
    cumulative_returns,
    drawdown_series,
    max_drawdown,
    metrics_summary,
    simple_returns,
    total_return,
    wealth_index,
)


def test_simple_returns_known_case() -> None:
    prices = pd.Series([100.0, 110.0, 99.0, 120.0])
    expected = np.array([0.10, -0.10, 120.0 / 99.0 - 1.0])
    np.testing.assert_allclose(simple_returns(prices).to_numpy(), expected, rtol=1e-12)
    assert len(simple_returns(prices)) == len(prices) - 1


def test_total_return_known_case() -> None:
    assert total_return([100.0, 110.0, 99.0, 120.0]) == pytest.approx(0.20, rel=1e-12)


def test_wealth_index_includes_baseline() -> None:
    wealth = wealth_index([100.0, 110.0, 99.0, 120.0])
    np.testing.assert_allclose(wealth.to_numpy(), [100.0, 110.0, 99.0, 120.0])
    assert wealth.iloc[0] == 100.0

    scaled = wealth_index([100.0, 110.0], initial_wealth=50.0)
    assert scaled.iloc[0] == 50.0


def test_cumulative_returns_match_independent_compounding() -> None:
    returns = pd.Series([0.10, -0.10, 120.0 / 99.0 - 1.0])
    expected = np.cumprod(1.0 + returns.to_numpy()) - 1.0
    np.testing.assert_allclose(cumulative_returns(returns).to_numpy(), expected, rtol=1e-12)


def test_drawdown_and_max_drawdown_known_case() -> None:
    wealth = wealth_index([100.0, 110.0, 99.0, 120.0])
    expected = np.array([0.0, 0.0, -0.10, 0.0])
    np.testing.assert_allclose(drawdown_series(wealth).to_numpy(), expected, rtol=1e-12)
    assert max_drawdown(wealth) == pytest.approx(-0.10, rel=1e-12)


def test_exact_recovery_from_drawdown() -> None:
    wealth = wealth_index([100.0, 80.0, 100.0])
    drawdowns = drawdown_series(wealth)
    np.testing.assert_allclose(drawdowns.to_numpy(), [0.0, -0.20, 0.0], rtol=1e-12)
    assert drawdowns.iloc[-1] == pytest.approx(0.0)


def test_monotonically_increasing_series_has_zero_drawdown() -> None:
    assert max_drawdown(wealth_index([100.0, 101.0, 102.0, 103.0])) == pytest.approx(0.0)


def test_monotonically_decreasing_series_drawdown() -> None:
    assert max_drawdown(wealth_index([100.0, 90.0, 80.0])) == pytest.approx(-0.20)


def test_cagr_exact_one_year() -> None:
    dates = pd.to_datetime(["2023-01-01 00:00", "2024-01-01 06:00"])
    assert cagr([100.0, 110.0], dates) == pytest.approx(0.10, rel=1e-10)


def test_cagr_exact_two_years() -> None:
    dates = pd.to_datetime(["2022-01-01 00:00", "2024-01-01 12:00"])
    assert cagr([100.0, 121.0], dates) == pytest.approx(0.10, rel=1e-10)


def test_cagr_uses_elapsed_calendar_time_not_row_count() -> None:
    one_year = cagr([100.0, 110.0], [pd.Timestamp("2023-01-01"), pd.Timestamp("2024-01-01 06:00")])
    two_years = cagr(
        [100.0, 121.0], [pd.Timestamp("2022-01-01"), pd.Timestamp("2024-01-01 12:00")]
    )
    assert one_year == pytest.approx(two_years, rel=1e-10)


def test_cagr_requires_dates() -> None:
    with pytest.raises(InvalidInputError, match="date information"):
        cagr([100.0, 110.0])


def test_cagr_rejects_invalid_dates() -> None:
    with pytest.raises(InvalidInputError, match="invalid"):
        cagr([100.0, 110.0], pd.to_datetime(["2023-01-01", "not-a-date"], errors="coerce"))


def test_cagr_uses_datetime_index() -> None:
    index = pd.DatetimeIndex([pd.Timestamp("2023-01-01"), pd.Timestamp("2024-01-01 06:00")])
    series = pd.Series([100.0, 110.0], index=index)
    assert cagr(series) == pytest.approx(0.10, rel=1e-10)


def test_annualised_volatility_matches_independent_sample_std() -> None:
    returns = np.array([0.01, -0.02, 0.03, 0.00])
    expected = np.std(returns, ddof=1) * math.sqrt(252)
    assert annualised_volatility(returns) == pytest.approx(expected, rel=1e-12)


def test_constant_returns_have_zero_volatility() -> None:
    assert annualised_volatility([0.01] * 5) == pytest.approx(0.0)


def test_annualised_sharpe_with_non_zero_risk_free_rate() -> None:
    returns = np.array([0.01, 0.02, -0.005, 0.015])
    risk_free = 0.06
    daily_risk_free = (1.0 + risk_free) ** (1.0 / 252) - 1.0
    excess = returns - daily_risk_free
    expected = np.mean(excess) / np.std(excess, ddof=1) * math.sqrt(252)
    actual = annualised_sharpe(returns, risk_free_rate_annual=risk_free)
    assert actual == pytest.approx(expected, rel=1e-12)


def test_sharpe_is_nan_for_zero_volatility() -> None:
    assert math.isnan(annualised_sharpe([0.01] * 5, risk_free_rate_annual=0.06))


@pytest.mark.parametrize("rate", [-1.0, -1.5, float("nan"), float("inf")])
def test_invalid_risk_free_rates_rejected(rate: float) -> None:
    with pytest.raises(InvalidRiskFreeRateError):
        annualised_sharpe([0.01, 0.02], risk_free_rate_annual=rate)


def test_covariance_annualisation() -> None:
    returns = pd.DataFrame(
        {
            "x": [0.01, 0.02, -0.01, 0.03],
            "y": [0.02, -0.01, 0.04, 0.00],
        }
    )
    daily = np.cov(returns[["x", "y"]].to_numpy(), rowvar=False, ddof=1)
    np.testing.assert_allclose(
        covariance_matrix(returns, annualise=False).to_numpy(), daily, rtol=1e-12
    )
    np.testing.assert_allclose(
        covariance_matrix(returns, annualise=True).to_numpy(), daily * 252, rtol=1e-12
    )


def test_perfect_positive_correlation() -> None:
    base = np.array([0.01, 0.02, -0.01, 0.03])
    returns = pd.DataFrame({"x": base, "y": base * 2.0})
    corr = correlation_matrix(returns)
    assert corr.loc["x", "y"] == pytest.approx(1.0, rel=1e-12)


def test_perfect_negative_correlation() -> None:
    base = np.array([0.01, 0.02, -0.01, 0.03])
    returns = pd.DataFrame({"x": base, "y": -base})
    corr = correlation_matrix(returns)
    assert corr.loc["x", "y"] == pytest.approx(-1.0, rel=1e-12)


def test_constant_series_correlation_is_undefined() -> None:
    base = np.array([0.01, 0.02, -0.01, 0.03])
    returns = pd.DataFrame({"x": base, "constant": np.zeros_like(base)})
    corr = correlation_matrix(returns)
    assert math.isnan(corr.loc["x", "constant"])


@pytest.mark.parametrize("bad_value", [np.nan, np.inf, -np.inf, 0.0, -1.0])
def test_invalid_price_series_rejected(bad_value: float) -> None:
    with pytest.raises(InvalidInputError):
        simple_returns([100.0, bad_value])


def test_insufficient_data_handling() -> None:
    with pytest.raises(InsufficientDataError):
        simple_returns([100.0])
    with pytest.raises(InsufficientDataError):
        cagr([100.0], pd.to_datetime(["2024-01-01"]))
    with pytest.raises(InsufficientDataError):
        annualised_volatility([0.01])
    with pytest.raises(InsufficientDataError):
        annualised_sharpe([0.01])
    with pytest.raises(InsufficientDataError):
        covariance_matrix(pd.DataFrame({"x": [0.01]}))
    with pytest.raises(InsufficientDataError):
        total_return([])


def test_metrics_summary_known_values() -> None:
    dates = pd.date_range("2024-01-01", periods=4, freq="D")
    prices = pd.DataFrame(
        {
            "Date": dates,
            "A": [100.0, 110.0, 99.0, 120.0],
            "B": [100.0, 100.0, 100.0, 100.0],
        }
    )
    summary = metrics_summary(prices, risk_free_rate_annual=0.06)

    assert summary.index.tolist() == ["A", "B"]
    assert summary.loc["A", "total_return"] == pytest.approx(0.20, rel=1e-12)
    assert summary.loc["A", "max_drawdown"] == pytest.approx(-0.10, rel=1e-12)
    assert summary.loc["A", "return_observations"] == 3
    assert summary.loc["A", "start_date"] == dates[0]
    assert summary.loc["A", "end_date"] == dates[-1]

    assert summary.loc["B", "total_return"] == pytest.approx(0.0)
    assert summary.loc["B", "annualised_volatility"] == pytest.approx(0.0)
    assert math.isnan(summary.loc["B", "annualised_sharpe"])
    assert summary.loc["B", "max_drawdown"] == pytest.approx(0.0)


def test_metrics_summary_insufficient_observations_are_nan() -> None:
    prices = pd.DataFrame({"Date": [pd.Timestamp("2024-01-01")], "A": [100.0]})
    summary = metrics_summary(prices)
    row = summary.loc["A"]
    assert row["return_observations"] == 0
    for column in [
        "total_return",
        "cagr",
        "annualised_volatility",
        "annualised_sharpe",
        "max_drawdown",
    ]:
        assert math.isnan(row[column])


def test_metrics_summary_requires_dates() -> None:
    with pytest.raises(InvalidInputError, match="Date"):
        metrics_summary(pd.DataFrame({"A": [100.0, 101.0]}))


def test_metrics_summary_rejects_unsorted_dates() -> None:
    prices = pd.DataFrame(
        {
            "Date": pd.to_datetime(["2024-01-02", "2024-01-01"]),
            "A": [101.0, 100.0],
        }
    )
    with pytest.raises(InvalidInputError, match="chronological"):
        metrics_summary(prices)


def test_metrics_summary_rejects_invalid_risk_free_rate() -> None:
    prices = pd.DataFrame(
        {
            "Date": pd.date_range("2024-01-01", periods=2),
            "A": [100.0, 101.0],
        }
    )
    with pytest.raises(InvalidRiskFreeRateError):
        metrics_summary(prices, risk_free_rate_annual=-1.0)


def test_metrics_summary_multi_asset_shape_and_columns() -> None:
    dates = pd.date_range("2024-01-01", periods=3)
    prices = pd.DataFrame(
        {
            "Date": dates,
            "A": [100.0, 101.0, 102.0],
            "B": [50.0, 49.0, 48.0],
            "C": [10.0, 10.0, 10.0],
        }
    )
    summary = metrics_summary(prices)
    assert summary.shape == (3, 8)
    assert summary.loc["A", "return_observations"] == 2
    assert summary.loc["C", "max_drawdown"] == pytest.approx(0.0)


def _valid_price_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Date": pd.date_range("2024-01-01", periods=3),
            "A": [100.0, 101.0, 102.0],
        }
    )


def test_return_series_non_finite_rejected() -> None:
    with pytest.raises(InvalidInputError, match="non-finite"):
        annualised_volatility([0.01, np.nan])


def test_return_frame_validation_errors() -> None:
    with pytest.raises(InvalidInputError, match="DataFrame"):
        covariance_matrix([0.01, 0.02])
    with pytest.raises(InvalidInputError, match="at least one column"):
        covariance_matrix(pd.DataFrame(index=[0, 1]))
    duplicate = pd.DataFrame([[0.01, 0.02], [0.03, 0.04]], columns=["x", "x"])
    with pytest.raises(InvalidInputError, match="unique"):
        covariance_matrix(duplicate)
    with pytest.raises(InvalidInputError, match="non-finite"):
        covariance_matrix(pd.DataFrame({"x": [0.01, np.nan], "y": [0.02, 0.03]}))


def test_non_numeric_risk_free_rate_rejected() -> None:
    with pytest.raises(InvalidRiskFreeRateError):
        annualised_sharpe([0.01, 0.02], risk_free_rate_annual="not-a-number")


def test_wealth_index_invalid_initial_wealth() -> None:
    with pytest.raises(InvalidInputError, match="initial_wealth"):
        wealth_index([100.0, 110.0], initial_wealth=0.0)


def test_cagr_date_length_mismatch() -> None:
    dates = [pd.Timestamp("2023-01-01"), pd.Timestamp("2024-01-01")]
    with pytest.raises(InvalidInputError, match="Expected 3 dates"):
        cagr([100.0, 110.0, 120.0], dates)


def test_cagr_unparseable_date_objects() -> None:
    with pytest.raises(InvalidInputError):
        cagr([100.0, 110.0], [pd.Timestamp("2023-01-01"), object()])


def test_cagr_rejects_non_monotonic_dates() -> None:
    dates = [pd.Timestamp("2024-01-01"), pd.Timestamp("2023-01-01")]
    with pytest.raises(InvalidInputError, match="chronological"):
        cagr([100.0, 110.0], dates)


def test_cagr_invalid_days_per_year() -> None:
    dates = [pd.Timestamp("2023-01-01"), pd.Timestamp("2024-01-01")]
    with pytest.raises(InvalidInputError, match="days_per_year"):
        cagr([100.0, 110.0], dates, days_per_year=0.0)


def test_cagr_zero_elapsed_time_returns_nan() -> None:
    same_date = pd.Timestamp("2024-01-01")
    assert math.isnan(cagr([100.0, 110.0], [same_date, same_date]))


def test_periods_per_year_validation() -> None:
    with pytest.raises(InvalidInputError, match="periods_per_year"):
        annualised_volatility([0.01, 0.02], periods_per_year=0)
    with pytest.raises(InvalidInputError, match="periods_per_year"):
        annualised_sharpe([0.01, 0.02], periods_per_year=0)
    with pytest.raises(InvalidInputError, match="periods_per_year"):
        covariance_matrix(pd.DataFrame({"x": [0.01, 0.02]}), periods_per_year=0)
    with pytest.raises(InvalidInputError, match="periods_per_year"):
        metrics_summary(_valid_price_frame(), periods_per_year=0)


def test_correlation_insufficient_observations() -> None:
    with pytest.raises(InsufficientDataError):
        correlation_matrix(pd.DataFrame({"x": [0.01], "y": [0.02]}))


def test_metrics_summary_input_validation() -> None:
    with pytest.raises(InvalidInputError, match="DataFrame"):
        metrics_summary([1, 2, 3])
    with pytest.raises(InvalidInputError, match="at least one asset"):
        metrics_summary(pd.DataFrame())

    invalid_dates = pd.DataFrame({"Date": ["bad", "worse"], "A": [100.0, 101.0]})
    with pytest.raises(InvalidInputError, match="invalid dates"):
        metrics_summary(invalid_dates)

    duplicate_columns = pd.DataFrame(
        [[100.0, 1.0], [101.0, 2.0]],
        columns=["A", "A"],
        index=pd.date_range("2024-01-01", periods=2),
    )
    with pytest.raises(InvalidInputError, match="unique"):
        metrics_summary(duplicate_columns)

    non_finite = pd.DataFrame(
        {"Date": pd.date_range("2024-01-01", periods=2), "A": [100.0, np.nan]}
    )
    with pytest.raises(InvalidInputError, match="non-finite"):
        metrics_summary(non_finite)

    non_positive = pd.DataFrame(
        {"Date": pd.date_range("2024-01-01", periods=2), "A": [100.0, 0.0]}
    )
    with pytest.raises(InvalidInputError, match="strictly positive"):
        metrics_summary(non_positive)


def test_metrics_summary_rejects_missing_index_dates() -> None:
    frame = pd.DataFrame(
        {"A": [100.0, 101.0]},
        index=pd.DatetimeIndex([pd.Timestamp("2024-01-01"), pd.NaT]),
    )
    with pytest.raises(InvalidInputError, match="missing dates"):
        metrics_summary(frame)


def test_metrics_summary_invalid_initial_wealth() -> None:
    with pytest.raises(InvalidInputError, match="initial_wealth"):
        metrics_summary(_valid_price_frame(), initial_wealth=0.0)
