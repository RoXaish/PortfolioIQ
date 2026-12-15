"""Tests for Phase 06 hypothetical and historical stress analysis."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from portfolioiq.metrics import InsufficientDataError
from portfolioiq.portfolio import WeightValidationError
from portfolioiq.stress import (
    CUSTOM_SCENARIO_LABEL,
    DEFAULT_STRESS_INVESTMENT,
    HYPOTHETICAL_SCENARIO_LABELS,
    HYPOTHETICAL_SCENARIO_SHOCKS,
    MIN_HISTORICAL_PRICE_OBSERVATIONS,
    StressError,
    analyze_historical_period,
    apply_hypothetical_shock,
    apply_preset_scenario,
    apply_uniform_shock,
    custom_asset_shocks,
    preset_scenario_shocks,
    uniform_market_shocks,
)


def _prices(returns: list[float], *, start_date: str = "2024-01-01") -> pd.DataFrame:
    values = np.asarray(returns, dtype=float)
    prices = 100.0 * np.cumprod(np.concatenate(([1.0], 1.0 + values)))
    dates = pd.bdate_range(start_date, periods=len(prices))
    return pd.DataFrame({"Date": dates, "ASSET": prices})


def _two_asset_frame() -> pd.DataFrame:
    dates = pd.bdate_range("2024-01-01", periods=2)
    return pd.DataFrame(
        {
            "Date": dates,
            "AAA": [100.0, 120.0],
            "BBB": [200.0, 180.0],
        }
    )


def test_case_a_weighted_custom_shocks() -> None:
    result = apply_hypothetical_shock(
        pd.Series({"AAA": 0.60, "BBB": 0.40}),
        {"AAA": -0.20, "BBB": -0.10},
        initial_investment=100_000.0,
    )

    assert result.portfolio_impact == pytest.approx(-0.16)
    assert result.monetary_change == pytest.approx(-16_000.0)
    assert result.remaining_value == pytest.approx(84_000.0)
    assert result.impacted_value == pytest.approx(84_000.0)
    assert result.asset_contributions["AAA"] == pytest.approx(-0.12)
    assert result.asset_contributions["BBB"] == pytest.approx(-0.04)
    assert result.is_hypothetical is True


def test_case_b_uniform_shock_matches_portfolio_impact() -> None:
    weights = {"AAA": 0.20, "BBB": 0.30, "CCC": 0.50}
    result = apply_uniform_shock(weights, -0.30, initial_investment=75_000.0)

    assert result.portfolio_impact == pytest.approx(-0.30)
    assert result.monetary_change == pytest.approx(-22_500.0)
    assert result.remaining_value == pytest.approx(52_500.0)
    assert (result.shocks == -0.30).all()


def test_case_c_opposing_custom_shocks_net_to_zero() -> None:
    result = apply_hypothetical_shock(
        {"AAA": 0.50, "BBB": 0.50},
        {"AAA": -0.20, "BBB": 0.20},
        initial_investment=100_000.0,
    )

    assert result.portfolio_impact == pytest.approx(0.0)
    assert result.monetary_change == pytest.approx(0.0)
    assert result.remaining_value == pytest.approx(100_000.0)


def test_zero_and_positive_shocks() -> None:
    zero = apply_hypothetical_shock(
        {"AAA": 0.5, "BBB": 0.5}, {"AAA": 0.0, "BBB": 0.0}
    )
    assert zero.portfolio_impact == pytest.approx(0.0)
    assert zero.remaining_value == pytest.approx(DEFAULT_STRESS_INVESTMENT)

    recovery = apply_preset_scenario(
        {"AAA": 0.5, "BBB": 0.5}, "Market recovery", initial_investment=10_000.0
    )
    assert recovery.portfolio_impact == pytest.approx(0.15)
    assert recovery.remaining_value == pytest.approx(11_500.0)


def test_complete_loss_scenario() -> None:
    result = apply_uniform_shock(
        {"AAA": 1.0}, -1.0, initial_investment=12_345.0
    )
    assert result.portfolio_impact == pytest.approx(-1.0)
    assert result.remaining_value == pytest.approx(0.0)
    assert result.monetary_change == pytest.approx(-12_345.0)


def test_single_asset_and_zero_weight_assets() -> None:
    single = apply_hypothetical_shock(
        {"ONLY": 1.0}, {"ONLY": -0.25}, initial_investment=8_000.0
    )
    assert single.portfolio_impact == pytest.approx(-0.25)
    assert single.remaining_value == pytest.approx(6_000.0)

    zero_weight = apply_hypothetical_shock(
        {"AAA": 1.0, "BBB": 0.0}, {"AAA": 0.0, "BBB": -0.50}
    )
    assert zero_weight.portfolio_impact == pytest.approx(0.0)
    assert zero_weight.asset_contributions["BBB"] == pytest.approx(0.0)


def test_reordered_asset_labels_are_aligned_by_label() -> None:
    weights = pd.Series({"AAA": 0.6, "BBB": 0.4})
    shocks = pd.Series({"BBB": -0.10, "AAA": -0.20})

    result = apply_hypothetical_shock(weights, shocks)

    assert result.asset_contributions["AAA"] == pytest.approx(-0.12)
    assert result.asset_contributions["BBB"] == pytest.approx(-0.04)
    assert result.portfolio_impact == pytest.approx(-0.16)


def test_sequence_shocks_align_to_weight_order() -> None:
    result = apply_hypothetical_shock(
        pd.Series({"AAA": 0.6, "BBB": 0.4}), [-0.20, -0.10]
    )
    assert result.portfolio_impact == pytest.approx(-0.16)


@pytest.mark.parametrize(
    ("scenario", "shock"),
    list(HYPOTHETICAL_SCENARIO_SHOCKS.items()),
)
def test_preset_scenarios_are_uniform_and_explicitly_labeled(
    scenario: str, shock: float
) -> None:
    shocks = preset_scenario_shocks(["AAA", "BBB", "CCC"], scenario)
    assert (shocks == shock).all()

    result = apply_preset_scenario({"AAA": 0.5, "BBB": 0.5}, scenario)
    assert result.scenario_name == scenario
    assert result.portfolio_impact == pytest.approx(shock)
    assert result.is_hypothetical is True


def test_scenario_constants_and_custom_label() -> None:
    assert HYPOTHETICAL_SCENARIO_LABELS[-1] == CUSTOM_SCENARIO_LABEL
    assert set(HYPOTHETICAL_SCENARIO_SHOCKS) == {
        "Mild correction",
        "Market correction",
        "Severe crash",
        "Extreme stress",
        "Market recovery",
    }
    assert MIN_HISTORICAL_PRICE_OBSERVATIONS == 2


def test_unknown_preset_scenario_is_rejected() -> None:
    with pytest.raises(StressError, match="Unknown preset scenario"):
        preset_scenario_shocks(["AAA"], CUSTOM_SCENARIO_LABEL)


def test_uniform_and_custom_shock_helpers_validate_names() -> None:
    assert uniform_market_shocks(["AAA", "BBB"], -0.1).tolist() == [-0.1, -0.1]
    assert custom_asset_shocks(["AAA", "BBB"], {"AAA": -0.2, "BBB": 0.1}).tolist() == [
        -0.2,
        0.1,
    ]
    with pytest.raises(StressError, match="unique"):
        uniform_market_shocks(["AAA", "AAA"], -0.1)
    with pytest.raises(StressError, match="non-empty"):
        uniform_market_shocks([], -0.1)
    with pytest.raises(StressError, match="non-empty sequence"):
        uniform_market_shocks("AAA", -0.1)


@pytest.mark.parametrize("shock", [-1.01, -2.0, np.nan, np.inf, -np.inf, True])
def test_invalid_uniform_shock_values_are_rejected(shock) -> None:
    with pytest.raises(StressError, match="finite|below -100%"):
        uniform_market_shocks(["AAA", "BBB"], shock)


@pytest.mark.parametrize(
    ("shocks", "message"),
    [
        ({"AAA": -1.01, "BBB": 0.0}, "below -100%"),
        ({"AAA": np.nan, "BBB": 0.0}, "finite numeric"),
        ({"AAA": np.inf, "BBB": 0.0}, "finite numeric"),
        ({"AAA": -0.1, "UNKNOWN": 0.0}, "Unknown"),
        ({"AAA": -0.1}, "Missing"),
        (["bad", 0.0], "finite numeric"),
    ],
)
def test_invalid_custom_shock_values_are_rejected(shocks, message: str) -> None:
    with pytest.raises(StressError, match=message):
        apply_hypothetical_shock({"AAA": 0.5, "BBB": 0.5}, shocks)


def test_series_shocks_with_unknown_or_missing_labels_are_rejected() -> None:
    unknown = pd.Series([-0.1, -0.2], index=["AAA", "CCC"])
    with pytest.raises(StressError, match="Unknown"):
        apply_hypothetical_shock({"AAA": 0.5, "BBB": 0.5}, unknown)
    missing = pd.Series([-0.1], index=["AAA"])
    with pytest.raises(StressError, match="Missing"):
        apply_hypothetical_shock({"AAA": 0.5, "BBB": 0.5}, missing)


def test_duplicate_sequence_and_label_shocks_are_rejected() -> None:
    with pytest.raises(StressError, match="Expected 2"):
        apply_hypothetical_shock({"AAA": 0.5, "BBB": 0.5}, [-0.1])
    duplicate = pd.Series([-0.1, -0.2], index=["AAA", "AAA"])
    with pytest.raises(StressError, match="unique"):
        apply_hypothetical_shock({"AAA": 0.5, "BBB": 0.5}, duplicate)
    with pytest.raises(StressError, match="mapping, a labelled Series"):
        apply_hypothetical_shock({"AAA": 1.0}, 0.1)


@pytest.mark.parametrize(
    "weights",
    [
        {"AAA": 0.5},
        {"AAA": -0.1, "BBB": 1.1},
        {"AAA": 0.7, "BBB": 0.2},
        {"AAA": np.nan, "BBB": np.nan},
        {"AAA": 1.1, "BBB": -0.1},
    ],
)
def test_invalid_weights_are_rejected_by_existing_validation(weights) -> None:
    with pytest.raises(WeightValidationError):
        apply_hypothetical_shock(weights, {"AAA": -0.1, "BBB": -0.1})


@pytest.mark.parametrize("investment", [0.0, -1.0, np.nan, np.inf, True, "bad"])
def test_invalid_investment_is_rejected(investment) -> None:
    with pytest.raises(StressError, match="Initial investment"):
        apply_hypothetical_shock(
            {"AAA": 1.0}, {"AAA": -0.1}, initial_investment=investment
        )


def test_hypothetical_result_does_not_mutate_inputs() -> None:
    weights = pd.Series({"AAA": 0.6, "BBB": 0.4})
    shocks = pd.Series({"AAA": -0.2, "BBB": -0.1})
    weights_snapshot = weights.copy()
    shocks_snapshot = shocks.copy()

    apply_hypothetical_shock(weights, shocks)

    pd.testing.assert_series_equal(weights, weights_snapshot)
    pd.testing.assert_series_equal(shocks, shocks_snapshot)


def test_historical_full_period_compounding_drawdown_and_values() -> None:
    prices = _prices([0.10, -0.10, 0.10, 0.10])
    result = analyze_historical_period(
        prices,
        {"ASSET": 1.0},
        start_date=prices["Date"].iloc[0],
        end_date=prices["Date"].iloc[-1],
        initial_investment=100_000.0,
    )

    expected_vol = float(np.std([0.10, -0.10, 0.10, 0.10], ddof=1) * math.sqrt(252))
    assert result.portfolio_return == pytest.approx(0.1979)
    assert result.max_drawdown == pytest.approx(-0.10)
    assert result.annualised_volatility == pytest.approx(expected_vol)
    assert result.worst_return == pytest.approx(-0.10)
    assert result.starting_value == pytest.approx(100_000.0)
    assert result.ending_value == pytest.approx(119_790.0)
    assert result.monetary_change == pytest.approx(19_790.0)
    assert result.asset_returns["ASSET"] == pytest.approx(0.1979)
    assert result.observation_count == 5
    assert any("retrospectively" in warning for warning in result.warnings)
    assert result.has_benchmark is False
    assert math.isnan(result.benchmark_return)


def test_historical_subperiod_uses_selected_interval() -> None:
    prices = _prices([0.10, -0.10, 0.10, 0.10])
    dates = prices["Date"]
    result = analyze_historical_period(
        prices,
        {"ASSET": 1.0},
        start_date=dates.iloc[1],
        end_date=dates.iloc[3],
        initial_investment=50_000.0,
    )

    assert result.portfolio_return == pytest.approx(-0.01)
    assert result.max_drawdown == pytest.approx(-0.10)
    assert result.worst_return == pytest.approx(-0.10)
    assert result.ending_value == pytest.approx(49_500.0)
    assert result.observation_count == 3


def test_historical_two_observations_leave_volatility_undefined() -> None:
    prices = _prices([0.10, -0.10, 0.10, 0.10])
    result = analyze_historical_period(
        prices,
        {"ASSET": 1.0},
        start_date=prices["Date"].iloc[0],
        end_date=prices["Date"].iloc[1],
    )

    assert result.portfolio_return == pytest.approx(0.10)
    assert result.observation_count == 2
    assert math.isnan(result.annualised_volatility)


def test_historical_multi_asset_returns_and_portfolio_compounding() -> None:
    prices = _two_asset_frame()
    result = analyze_historical_period(
        prices,
        {"AAA": 0.5, "BBB": 0.5},
        start_date=prices["Date"].iloc[0],
        end_date=prices["Date"].iloc[-1],
    )

    assert result.portfolio_return == pytest.approx(0.05)
    assert result.asset_returns["AAA"] == pytest.approx(0.20)
    assert result.asset_returns["BBB"] == pytest.approx(-0.10)
    assert result.ending_value == pytest.approx(105_000.0)


def test_historical_invalid_period_order_and_bounds() -> None:
    prices = _prices([0.01, 0.02, 0.03])
    with pytest.raises(StressError, match="on or before"):
        analyze_historical_period(
            prices,
            {"ASSET": 1.0},
            start_date="2024-01-03",
            end_date="2024-01-01",
        )
    with pytest.raises(StressError, match="within the available dataset"):
        analyze_historical_period(
            prices,
            {"ASSET": 1.0},
            start_date="2023-12-01",
            end_date="2024-01-03",
        )
    with pytest.raises(StressError, match="within the available dataset"):
        analyze_historical_period(
            prices,
            {"ASSET": 1.0},
            start_date="2024-01-01",
            end_date="2024-02-01",
        )


def test_historical_insufficient_observations_are_rejected() -> None:
    prices = _prices([0.01, 0.02, 0.03])
    with pytest.raises(InsufficientDataError, match="at least 2"):
        analyze_historical_period(
            prices,
            {"ASSET": 1.0},
            start_date=prices["Date"].iloc[0],
            end_date=prices["Date"].iloc[0],
        )


def test_historical_invalid_dates_and_periods_per_year() -> None:
    prices = _prices([0.01, 0.02, 0.03])
    with pytest.raises(StressError, match="Start date"):
        analyze_historical_period(
            prices,
            {"ASSET": 1.0},
            start_date="not-a-date",
            end_date=prices["Date"].iloc[-1],
        )
    with pytest.raises(StressError, match="periods_per_year"):
        analyze_historical_period(
            prices,
            {"ASSET": 1.0},
            start_date=prices["Date"].iloc[0],
            end_date=prices["Date"].iloc[-1],
            periods_per_year=0,
        )


def test_historical_invalid_investment_and_weights() -> None:
    prices = _prices([0.01, 0.02, 0.03])
    with pytest.raises(StressError, match="Initial investment"):
        analyze_historical_period(
            prices,
            {"ASSET": 1.0},
            start_date=prices["Date"].iloc[0],
            end_date=prices["Date"].iloc[-1],
            initial_investment=-1.0,
        )
    with pytest.raises(WeightValidationError):
        analyze_historical_period(
            prices,
            {"ASSET": 0.5},
            start_date=prices["Date"].iloc[0],
            end_date=prices["Date"].iloc[-1],
        )


@pytest.mark.parametrize(
    ("prices", "message"),
    [
        ("not a frame", "pandas DataFrame"),
        (pd.DataFrame(), "at least one asset column"),
        (pd.DataFrame({"ASSET": [1.0, 2.0]}), "Date"),
        (
            pd.DataFrame(
                {"Date": ["2024-01-01", "bad", "2024-01-03"], "ASSET": [1, 2, 3]}
            ),
            "invalid dates",
        ),
        (
            pd.DataFrame(
                {
                    "Date": pd.to_datetime(
                        ["2024-01-01", "2024-01-01", "2024-01-03"]
                    ),
                    "ASSET": [1, 2, 3],
                }
            ),
            "unique",
        ),
        (
            pd.DataFrame(
                {
                    "Date": pd.to_datetime(
                        ["2024-01-03", "2024-01-01", "2024-01-02"]
                    ),
                    "ASSET": [1, 2, 3],
                }
            ),
            "chronological",
        ),
        (
            pd.DataFrame(
                {
                    "Date": pd.bdate_range("2024-01-01", periods=3),
                    "ASSET": [1.0, np.nan, 3.0],
                }
            ),
            "non-finite",
        ),
        (
            pd.DataFrame(
                {
                    "Date": pd.bdate_range("2024-01-01", periods=3),
                    "ASSET": [1.0, 0.0, 3.0],
                }
            ),
            "positive",
        ),
    ],
)
def test_historical_invalid_price_inputs_are_rejected(prices, message: str) -> None:
    start = "2024-01-01"
    end = "2024-01-03"
    with pytest.raises(StressError, match=message):
        analyze_historical_period(
            prices, {"ASSET": 1.0}, start_date=start, end_date=end
        )


def test_historical_accepts_datetime_index_and_does_not_mutate_inputs() -> None:
    prices = _prices([0.01, 0.02, 0.03, 0.04])
    indexed = prices.set_index("Date")
    indexed_snapshot = indexed.copy()

    result = analyze_historical_period(
        indexed,
        {"ASSET": 1.0},
        start_date=indexed.index[0],
        end_date=indexed.index[-1],
    )

    assert result.observation_count == 5
    pd.testing.assert_frame_equal(indexed, indexed_snapshot)


def test_historical_benchmark_alignment_and_performance() -> None:
    prices = _prices([0.10, -0.10, 0.10, 0.10])
    dates = prices["Date"]
    benchmark = pd.Series(
        [100.0, 105.0, 95.0],
        index=pd.DatetimeIndex(dates.iloc[1:4]),
        name="BENCH",
    )

    result = analyze_historical_period(
        prices,
        {"ASSET": 1.0},
        start_date=dates.iloc[0],
        end_date=dates.iloc[-1],
        benchmark=benchmark,
        benchmark_name="Nifty 50 TRI",
    )

    assert result.has_benchmark is True
    assert result.benchmark_name == "Nifty 50 TRI"
    assert result.benchmark_price_observations == 3
    assert result.benchmark_return == pytest.approx(-0.05)
    assert result.benchmark_performance is not None
    assert result.benchmark_performance["total_return"] == pytest.approx(-0.05)
    assert any("common aligned period" in warning for warning in result.warnings)


def test_historical_benchmark_insufficient_overlap_is_disclosed() -> None:
    prices = _prices([0.10, -0.10, 0.10, 0.10])
    dates = prices["Date"]
    benchmark = pd.Series(
        [100.0, 101.0],
        index=pd.DatetimeIndex(dates.iloc[1:3]),
        name="BENCH",
    )

    result = analyze_historical_period(
        prices,
        {"ASSET": 1.0},
        start_date=dates.iloc[0],
        end_date=dates.iloc[-1],
        benchmark=benchmark,
    )

    assert result.has_benchmark is False
    assert math.isnan(result.benchmark_return)
    assert result.benchmark_performance is None
    assert any("insufficient" in warning for warning in result.warnings)


def test_historical_invalid_benchmark_is_disclosed_not_crashed() -> None:
    prices = _prices([0.10, -0.10, 0.10, 0.10])
    dates = prices["Date"]
    benchmark = pd.Series(
        [100.0, -5.0, 95.0],
        index=pd.DatetimeIndex(dates.iloc[1:4]),
        name="BENCH",
    )

    result = analyze_historical_period(
        prices,
        {"ASSET": 1.0},
        start_date=dates.iloc[0],
        end_date=dates.iloc[-1],
        benchmark=benchmark,
    )

    assert result.has_benchmark is False
    assert any("Benchmark performance is unavailable" in warning for warning in result.warnings)


def test_historical_missing_benchmark_is_supported() -> None:
    prices = _prices([0.10, -0.10, 0.10])
    result = analyze_historical_period(
        prices,
        {"ASSET": 1.0},
        start_date=prices["Date"].iloc[0],
        end_date=prices["Date"].iloc[-1],
    )

    assert result.benchmark_name is None
    assert result.benchmark_comparison is None
    assert result.benchmark_price_observations == 0
