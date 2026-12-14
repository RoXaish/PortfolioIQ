"""Tests for Phase 03 portfolio construction and risk analytics."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from portfolioiq.metrics import (
    InsufficientDataError,
    InvalidInputError,
    InvalidRiskFreeRateError,
)
from portfolioiq.portfolio import (
    WEIGHT_TOLERANCE,
    PortfolioError,
    WeightValidationError,
    allocation_concentration,
    asset_risk_contributions,
    build_portfolio_analysis,
    diversification_ratio,
    effective_number_of_holdings,
    equal_weights,
    herfindahl_hirschman_index,
    portfolio_daily_returns,
    portfolio_performance_summary,
    portfolio_variance_from_covariance,
    portfolio_volatility_from_covariance,
    portfolio_wealth,
    validate_weights,
)


def _sample_prices() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Date": pd.to_datetime(
                ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"]
            ),
            "AAA": [100.0, 102.0, 101.0, 104.0, 106.0],
            "BBB": [50.0, 49.0, 50.5, 51.0, 52.0],
        }
    )


def test_equal_weights_sum_to_one() -> None:
    weights = equal_weights(["AAA", "BBB", "CCC"])

    assert list(weights.index) == ["AAA", "BBB", "CCC"]
    assert weights.index.name == "asset"
    assert weights.dtype == np.float64
    assert math.isclose(float(weights.sum()), 1.0, abs_tol=WEIGHT_TOLERANCE)
    assert np.allclose(weights.to_numpy(), [1.0 / 3.0] * 3)


def test_equal_weights_reject_invalid_identifiers() -> None:
    with pytest.raises(WeightValidationError, match="At least one asset"):
        equal_weights([])
    with pytest.raises(WeightValidationError, match="Duplicate"):
        equal_weights(["AAA", "AAA"])
    with pytest.raises(WeightValidationError, match="non-empty"):
        equal_weights(["AAA", " "])


def test_validate_weights_accepts_mapping_series_and_sequence() -> None:
    from_mapping = validate_weights({"BBB": 0.25, "AAA": 0.75}, ["AAA", "BBB"])
    from_series = validate_weights(
        pd.Series({"BBB": 0.25, "AAA": 0.75}), ["AAA", "BBB"]
    )
    from_sequence = validate_weights([0.75, 0.25], ["AAA", "BBB"])

    expected = np.array([0.75, 0.25])
    assert list(from_mapping.index) == ["AAA", "BBB"]
    assert np.allclose(from_mapping.to_numpy(), expected)
    assert np.allclose(from_series.to_numpy(), expected)
    assert np.allclose(from_sequence.to_numpy(), expected)
    assert from_mapping.dtype == np.float64


def test_validate_weights_does_not_mutate_input() -> None:
    original = pd.Series({"AAA": 0.6, "BBB": 0.4})
    snapshot = original.copy()
    validate_weights(original, ["AAA", "BBB"])
    pd.testing.assert_series_equal(original, snapshot)


def test_validate_weights_accepts_within_tolerance() -> None:
    weights = validate_weights({"AAA": 0.5, "BBB": 0.5 + 5e-10}, ["AAA", "BBB"])
    assert abs(float(weights.sum()) - 1.0) <= WEIGHT_TOLERANCE


def test_validate_weights_rejects_invalid_allocations() -> None:
    with pytest.raises(WeightValidationError, match="non-negative"):
        validate_weights({"AAA": 1.2, "BBB": -0.2}, ["AAA", "BBB"])
    with pytest.raises(WeightValidationError, match="exceed 1.0"):
        validate_weights({"AAA": 1.1}, ["AAA"])
    with pytest.raises(WeightValidationError, match="sum to 1"):
        validate_weights({"AAA": 0.5, "BBB": 0.4}, ["AAA", "BBB"])
    with pytest.raises(WeightValidationError, match="Missing"):
        validate_weights({"AAA": 0.5}, ["AAA", "BBB"])
    with pytest.raises(WeightValidationError, match="Unknown"):
        validate_weights({"AAA": 0.5, "CCC": 0.5}, ["AAA", "BBB"])
    with pytest.raises(WeightValidationError, match="finite"):
        validate_weights({"AAA": np.nan, "BBB": 1.0}, ["AAA", "BBB"])
    with pytest.raises(WeightValidationError, match="finite"):
        validate_weights({"AAA": np.inf, "BBB": np.nan}, ["AAA", "BBB"])
    with pytest.raises(WeightValidationError, match="finite numeric"):
        validate_weights({"AAA": "heavy", "BBB": 1.0}, ["AAA", "BBB"])


def test_validate_weights_rejects_bad_shapes_and_labels() -> None:
    with pytest.raises(WeightValidationError, match="asset_names is required"):
        validate_weights([0.5, 0.5])
    with pytest.raises(WeightValidationError, match="Expected 2 weights"):
        validate_weights([0.5, 0.25, 0.25], ["AAA", "BBB"])
    with pytest.raises(WeightValidationError, match="sequence"):
        validate_weights("not-a-weight-vector", ["AAA"])
    with pytest.raises(WeightValidationError, match="sequence"):
        validate_weights("AAA", ["AAA"])
    with pytest.raises(WeightValidationError, match="Duplicate weight labels"):
        validate_weights(pd.Series([0.5, 0.5], index=["AAA", "AAA"]))
    with pytest.raises(ValueError, match="tolerance"):
        validate_weights({"AAA": 0.5, "BBB": 0.5}, ["AAA", "BBB"], tolerance=-1.0)


def test_portfolio_daily_returns_uses_label_alignment() -> None:
    asset_returns = pd.DataFrame(
        {"AAA": [0.10, 0.02], "BBB": [0.00, 0.04]},
        index=pd.to_datetime(["2024-01-02", "2024-01-03"]),
    )
    weights = pd.Series({"BBB": 0.75, "AAA": 0.25})

    result = portfolio_daily_returns(asset_returns, weights)

    assert result.name == "portfolio"
    assert np.allclose(result.to_numpy(), [0.025, 0.035])


def test_portfolio_daily_returns_rejects_invalid_frames() -> None:
    with pytest.raises(InvalidInputError, match="DataFrame"):
        portfolio_daily_returns(pd.Series([0.1]), pd.Series({"AAA": 0.5, "BBB": 0.5}))
    with pytest.raises(InsufficientDataError):
        portfolio_daily_returns(pd.DataFrame(index=[0]), pd.Series({"AAA": 1.0}))
    with pytest.raises(InvalidInputError, match="missing or non-finite"):
        portfolio_daily_returns(
            pd.DataFrame({"AAA": [0.01, np.nan]}), pd.Series({"AAA": 1.0})
        )
    with pytest.raises(WeightValidationError):
        portfolio_daily_returns(
            pd.DataFrame({"AAA": [0.01, 0.02]}), pd.Series({"AAA": 0.5})
        )


def test_portfolio_wealth_compounds_and_keeps_baseline() -> None:
    returns = pd.Series(
        [0.10, -0.10],
        index=pd.to_datetime(["2024-01-02", "2024-01-03"]),
    )
    wealth = portfolio_wealth(returns, baseline_date="2024-01-01")

    assert list(wealth.index) == list(
        pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"])
    )
    assert np.allclose(wealth.to_numpy(), [100.0, 110.0, 99.0])
    assert wealth.name == "wealth"


def test_portfolio_wealth_rejects_invalid_inputs() -> None:
    with pytest.raises(InvalidInputError, match="positive and finite"):
        portfolio_wealth([0.10], initial_wealth=0.0)
    with pytest.raises(InsufficientDataError):
        portfolio_wealth([])
    with pytest.raises(InvalidInputError, match="greater than -100"):
        portfolio_wealth([0.10, -1.0])


def test_portfolio_variance_and_volatility_from_covariance() -> None:
    covariance = pd.DataFrame(
        [[0.04, 0.006], [0.006, 0.09]], index=["AAA", "BBB"], columns=["AAA", "BBB"]
    )
    weights = pd.Series({"AAA": 0.5, "BBB": 0.5})

    variance = portfolio_variance_from_covariance(weights, covariance)
    volatility = portfolio_volatility_from_covariance(weights, covariance)

    assert math.isclose(variance, 0.0355, rel_tol=1e-12)
    assert math.isclose(volatility, math.sqrt(0.0355), rel_tol=1e-12)


def test_covariance_validation_rejects_bad_matrices() -> None:
    weights = pd.Series({"AAA": 0.5, "BBB": 0.5})
    asymmetric = pd.DataFrame(
        [[0.04, 0.01], [0.02, 0.09]], index=["AAA", "BBB"], columns=["AAA", "BBB"]
    )
    mismatched = pd.DataFrame(
        [[0.04, 0.01], [0.01, 0.09]], index=["AAA", "BBB"], columns=["BBB", "AAA"]
    )
    non_finite = pd.DataFrame(
        [[0.04, np.nan], [np.nan, 0.09]], index=["AAA", "BBB"], columns=["AAA", "BBB"]
    )

    with pytest.raises(InvalidInputError, match="symmetric"):
        portfolio_variance_from_covariance(weights, asymmetric)
    with pytest.raises(InvalidInputError, match="match exactly"):
        portfolio_variance_from_covariance(weights, mismatched)
    with pytest.raises(InvalidInputError, match="non-finite"):
        portfolio_variance_from_covariance(weights, non_finite)


def test_asset_risk_contributions_sum_to_volatility() -> None:
    covariance = pd.DataFrame(
        [[0.04, 0.006], [0.006, 0.09]], index=["AAA", "BBB"], columns=["AAA", "BBB"]
    )
    weights = pd.Series({"AAA": 0.6, "BBB": 0.4})
    contributions = asset_risk_contributions(weights, covariance)
    volatility = portfolio_volatility_from_covariance(weights, covariance)

    assert list(contributions.columns) == [
        "weight",
        "annualised_volatility",
        "marginal_risk_contribution",
        "component_risk_contribution",
        "percent_risk_contribution",
    ]
    assert math.isclose(
        float(contributions["component_risk_contribution"].sum()),
        volatility,
        rel_tol=1e-12,
    )
    assert math.isclose(
        float(contributions["percent_risk_contribution"].sum()), 1.0, rel_tol=1e-12
    )
    assert np.allclose(
        contributions["component_risk_contribution"].to_numpy(),
        contributions["weight"].to_numpy()
        * contributions["marginal_risk_contribution"].to_numpy(),
    )


def test_asset_risk_contributions_preserve_negative_values() -> None:
    covariance = pd.DataFrame(
        [[0.04, -0.05], [-0.05, 0.09]], index=["AAA", "BBB"], columns=["AAA", "BBB"]
    )
    weights = pd.Series({"AAA": 0.5, "BBB": 0.5})
    contributions = asset_risk_contributions(weights, covariance)

    assert contributions.loc["AAA", "component_risk_contribution"] < 0.0
    assert contributions.loc["AAA", "percent_risk_contribution"] < 0.0
    assert math.isclose(
        float(contributions["component_risk_contribution"].sum()),
        math.sqrt(0.0075),
        rel_tol=1e-12,
    )


def test_asset_risk_contributions_undefined_for_zero_volatility() -> None:
    covariance = pd.DataFrame(
        [[0.0, 0.0], [0.0, 0.0]], index=["AAA", "BBB"], columns=["AAA", "BBB"]
    )
    weights = pd.Series({"AAA": 0.5, "BBB": 0.5})
    contributions = asset_risk_contributions(weights, covariance)

    assert contributions["marginal_risk_contribution"].isna().all()
    assert contributions["component_risk_contribution"].isna().all()
    assert contributions["percent_risk_contribution"].isna().all()
    assert math.isnan(diversification_ratio(weights, covariance))


def test_diversification_ratio_for_uncorrelated_assets() -> None:
    covariance = pd.DataFrame(
        [[0.04, 0.0], [0.0, 0.04]], index=["AAA", "BBB"], columns=["AAA", "BBB"]
    )
    weights = pd.Series({"AAA": 0.5, "BBB": 0.5})

    ratio = diversification_ratio(weights, covariance)

    assert math.isclose(ratio, 0.2 / math.sqrt(0.02), rel_tol=1e-12)


def test_concentration_metrics() -> None:
    weights = pd.Series({"AAA": 0.25, "BBB": 0.25, "CCC": 0.25, "DDD": 0.25})

    assert math.isclose(herfindahl_hirschman_index(weights), 0.25)
    assert math.isclose(effective_number_of_holdings(weights), 4.0)
    concentration = allocation_concentration(weights)
    assert math.isclose(float(concentration["hhi"]), 0.25)
    assert math.isclose(float(concentration["effective_holdings"]), 4.0)


def test_concentration_accepts_custom_allocation() -> None:
    weights = [0.5, 0.3, 0.2]
    assert math.isclose(herfindahl_hirschman_index(weights), 0.38)
    assert math.isclose(effective_number_of_holdings(weights), 1.0 / 0.38)


def test_portfolio_performance_summary_matches_manual_values() -> None:
    returns = pd.Series(
        [0.10, -0.10],
        index=pd.to_datetime(["2024-01-02", "2024-01-03"]),
    )
    wealth = pd.Series(
        [100.0, 110.0, 99.0],
        index=pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"]),
    )
    summary = portfolio_performance_summary(returns, wealth=wealth)

    assert math.isclose(float(summary["total_return"]), -0.01, rel_tol=1e-12)
    assert math.isclose(float(summary["max_drawdown"]), -0.10, rel_tol=1e-12)
    assert math.isclose(
        float(summary["arithmetic_annualised_return"]), 0.0, abs_tol=1e-15
    )
    assert int(summary["return_observations"]) == 2
    assert summary["start_date"] == pd.Timestamp("2024-01-01")
    assert summary["end_date"] == pd.Timestamp("2024-01-03")
    expected_cagr = (0.99 ** (365.25 / 2.0)) - 1.0
    assert math.isclose(float(summary["cagr"]), expected_cagr, rel_tol=1e-9)


def test_portfolio_performance_summary_handles_insufficient_data() -> None:
    returns = pd.Series([0.01], index=pd.to_datetime(["2024-01-02"]))
    wealth = pd.Series(
        [100.0, 101.0], index=pd.to_datetime(["2024-01-01", "2024-01-02"])
    )
    summary = portfolio_performance_summary(returns, wealth=wealth)

    assert math.isnan(float(summary["annualised_volatility"]))
    assert math.isnan(float(summary["annualised_sharpe"]))


def test_portfolio_performance_summary_rejects_invalid_inputs() -> None:
    with pytest.raises(InvalidRiskFreeRateError):
        portfolio_performance_summary(
            [0.01, 0.02], risk_free_rate_annual=-1.0
        )
    with pytest.raises(InvalidInputError, match="positive integer"):
        portfolio_performance_summary([0.01, 0.02], periods_per_year=0)
    with pytest.raises(InvalidInputError, match="wealth"):
        portfolio_performance_summary([0.01, 0.02], wealth=[100.0])
    with pytest.raises(InvalidInputError, match="strictly positive"):
        portfolio_performance_summary(
            [0.01, 0.02],
            wealth=pd.Series([100.0, 0.0], index=pd.to_datetime(["2024-01-01", "2024-01-02"])),
        )


def test_build_portfolio_analysis_invariants() -> None:
    prices = _sample_prices()
    snapshot = prices.copy()
    weights = pd.Series({"AAA": 0.6, "BBB": 0.4})

    analysis = build_portfolio_analysis(
        prices,
        weights,
        risk_free_rate_annual=0.06,
        initial_wealth=100.0,
    )

    raw_prices = prices[["AAA", "BBB"]].to_numpy(dtype=float)
    raw_returns = raw_prices[1:] / raw_prices[:-1] - 1.0
    expected_portfolio_returns = raw_returns @ np.array([0.6, 0.4])
    expected_wealth = 100.0 * np.concatenate(
        [[1.0], np.cumprod(1.0 + expected_portfolio_returns)]
    )
    expected_covariance = np.cov(raw_returns, rowvar=False, ddof=1) * 252.0
    expected_volatility = math.sqrt(
        np.array([0.6, 0.4]) @ expected_covariance @ np.array([0.6, 0.4])
    )

    pd.testing.assert_frame_equal(prices, snapshot)
    assert list(analysis.weights.index) == ["AAA", "BBB"]
    assert np.allclose(analysis.asset_returns.to_numpy(), raw_returns)
    assert np.allclose(
        analysis.portfolio_returns.to_numpy(), expected_portfolio_returns
    )
    assert np.allclose(analysis.wealth.to_numpy(), expected_wealth)
    assert analysis.wealth.index[0] == prices["Date"].iloc[0]
    assert analysis.start_date == pd.Timestamp("2024-01-01")
    assert analysis.end_date == pd.Timestamp("2024-01-05")
    assert np.allclose(analysis.covariance.to_numpy(), expected_covariance)
    assert math.isclose(
        float(analysis.performance["total_return"]),
        expected_wealth[-1] / 100.0 - 1.0,
        rel_tol=1e-12,
    )
    assert math.isclose(analysis.annualised_volatility, expected_volatility, rel_tol=1e-9)
    assert math.isclose(
        float(analysis.risk_contributions["component_risk_contribution"].sum()),
        expected_volatility,
        rel_tol=1e-9,
    )
    assert math.isclose(float(analysis.concentration["hhi"]), 0.52)
    assert math.isclose(float(analysis.concentration["effective_holdings"]), 1 / 0.52)


def test_build_portfolio_analysis_accepts_datetime_index() -> None:
    prices = _sample_prices().set_index("Date")
    analysis = build_portfolio_analysis(
        prices, {"AAA": 0.5, "BBB": 0.5}, initial_wealth=250.0
    )

    assert analysis.initial_wealth == 250.0
    assert float(analysis.wealth.iloc[0]) == 250.0
    assert list(analysis.asset_returns.columns) == ["AAA", "BBB"]


@pytest.mark.parametrize(
    "mutator, message",
    [
        (lambda frame: frame.drop(columns=["Date"]), "Date"),
        (
            lambda frame: frame.assign(AAA=[100.0, 102.0, 0.0, 104.0, 106.0]),
            "strictly positive",
        ),
        (
            lambda frame: frame.assign(AAA=[100.0, 102.0, np.nan, 104.0, 106.0]),
            "non-finite",
        ),
        (
            lambda frame: frame.iloc[::-1].reset_index(drop=True),
            "chronological",
        ),
    ],
)
def test_build_portfolio_analysis_rejects_invalid_prices(mutator, message: str) -> None:
    prices = mutator(_sample_prices())
    with pytest.raises(InvalidInputError, match=message):
        build_portfolio_analysis(prices, {"AAA": 0.5, "BBB": 0.5})


def test_build_portfolio_analysis_rejects_invalid_weights() -> None:
    with pytest.raises(WeightValidationError):
        build_portfolio_analysis(_sample_prices(), {"AAA": 0.5, "BBB": 0.6})


def test_portfolio_errors_inherit_from_value_error() -> None:
    assert issubclass(PortfolioError, ValueError)
    assert issubclass(WeightValidationError, PortfolioError)


def test_equal_weights_rejects_string_identifier() -> None:
    with pytest.raises(WeightValidationError, match="sequence of identifiers"):
        equal_weights("AAA")


def test_validate_weights_mapping_without_asset_names() -> None:
    weights = validate_weights({"AAA": 0.5, "BBB": 0.5})
    assert list(weights.index) == ["AAA", "BBB"]


def test_validate_weights_series_rejects_unknown_and_missing_labels() -> None:
    with pytest.raises(WeightValidationError, match="Unknown"):
        validate_weights(pd.Series({"AAA": 0.5, "CCC": 0.5}), ["AAA", "BBB"])
    with pytest.raises(WeightValidationError, match="Missing"):
        validate_weights(pd.Series({"AAA": 1.0}), ["AAA", "BBB"])


def test_portfolio_wealth_rejects_non_finite_return() -> None:
    with pytest.raises(InvalidInputError, match="missing or non-finite"):
        portfolio_wealth([0.10, np.nan])


def test_portfolio_daily_returns_rejects_duplicate_columns() -> None:
    asset_returns = pd.DataFrame(
        np.array([[0.10, 0.20]]), columns=["AAA", "AAA"]
    )
    with pytest.raises(InvalidInputError, match="unique"):
        portfolio_daily_returns(asset_returns, {"AAA": 1.0})


def test_portfolio_wealth_infers_baseline_dates() -> None:
    two_returns = pd.Series(
        [0.10, -0.10],
        index=pd.to_datetime(["2024-01-02", "2024-01-03"]),
    )
    one_return = pd.Series([0.10], index=pd.to_datetime(["2024-01-02"]))
    string_index = pd.Series([0.10], index=["2024-01-02"])

    assert portfolio_wealth(two_returns).index[0] == pd.Timestamp("2024-01-01")
    assert portfolio_wealth(one_return).index[0] == pd.Timestamp("2024-01-01")
    assert portfolio_wealth(string_index).index[0] == -1


def test_covariance_must_be_dataframe() -> None:
    with pytest.raises(InvalidInputError, match="DataFrame"):
        portfolio_variance_from_covariance(
            pd.Series({"AAA": 1.0}), np.array([[0.04]])
        )


def test_covariance_must_be_non_empty_square() -> None:
    weights = pd.Series({"AAA": 1.0})
    with pytest.raises(InvalidInputError, match="non-empty square"):
        portfolio_variance_from_covariance(weights, pd.DataFrame())
    with pytest.raises(InvalidInputError, match="non-empty square"):
        portfolio_variance_from_covariance(
            weights, pd.DataFrame([[0.04, 0.01]], index=["AAA"], columns=["AAA", "BBB"])
        )


def test_covariance_labels_must_be_unique() -> None:
    covariance = pd.DataFrame(
        [[0.04, 0.01], [0.01, 0.09]], index=["AAA", "AAA"], columns=["AAA", "AAA"]
    )
    with pytest.raises(InvalidInputError, match="unique"):
        portfolio_variance_from_covariance(pd.Series({"AAA": 1.0}), covariance)


def test_tiny_negative_variance_is_clamped_to_zero() -> None:
    covariance = pd.DataFrame(
        [[0.04, 0.0], [0.0, -1e-13]], index=["AAA", "BBB"], columns=["AAA", "BBB"]
    )
    weights = pd.Series({"AAA": 0.0, "BBB": 1.0})
    assert portfolio_variance_from_covariance(weights, covariance) == 0.0


def test_materially_negative_variance_is_rejected() -> None:
    covariance = pd.DataFrame(
        [[0.04, 0.0], [0.0, -0.01]], index=["AAA", "BBB"], columns=["AAA", "BBB"]
    )
    weights = pd.Series({"AAA": 0.0, "BBB": 1.0})
    with pytest.raises(InvalidInputError, match="negative variance"):
        portfolio_variance_from_covariance(weights, covariance)
    with pytest.raises(InvalidInputError, match="negative variance"):
        asset_risk_contributions(weights, covariance)


def test_portfolio_performance_summary_rejects_bad_wealth() -> None:
    with pytest.raises(InsufficientDataError):
        portfolio_performance_summary(
            [0.01], wealth=pd.Series([100.0], index=pd.to_datetime(["2024-01-01"]))
        )
    with pytest.raises(InvalidInputError, match="non-finite"):
        portfolio_performance_summary(
            [0.01],
            wealth=pd.Series(
                [100.0, np.nan],
                index=pd.to_datetime(["2024-01-01", "2024-01-02"]),
            ),
        )


def test_build_portfolio_analysis_rejects_empty_frame() -> None:
    with pytest.raises(InvalidInputError, match="at least one asset"):
        build_portfolio_analysis(pd.DataFrame(), {"AAA": 1.0})


def test_build_portfolio_analysis_rejects_invalid_dates() -> None:
    prices = pd.DataFrame({"Date": ["not-a-date"], "AAA": [100.0]})
    with pytest.raises(InvalidInputError, match="invalid dates"):
        build_portfolio_analysis(prices, {"AAA": 1.0})


def test_build_portfolio_analysis_rejects_date_only_frame() -> None:
    prices = pd.DataFrame({"Date": pd.to_datetime(["2024-01-01"])})
    with pytest.raises(InvalidInputError, match="at least one asset"):
        build_portfolio_analysis(prices, {"AAA": 1.0})


def test_build_portfolio_analysis_rejects_duplicate_columns() -> None:
    prices = pd.DataFrame(
        [["2024-01-01", 100.0, 101.0]], columns=["Date", "AAA", "AAA"]
    )
    with pytest.raises(InvalidInputError, match="unique"):
        build_portfolio_analysis(prices, {"AAA": 1.0})


def test_build_portfolio_analysis_rejects_missing_index_dates() -> None:
    prices = pd.DataFrame(
        {"AAA": [100.0]}, index=pd.DatetimeIndex([pd.NaT])
    )
    with pytest.raises(InvalidInputError, match="missing dates"):
        build_portfolio_analysis(prices, {"AAA": 1.0})


def test_build_portfolio_analysis_rejects_non_dataframe() -> None:
    with pytest.raises(InvalidInputError, match="DataFrame"):
        build_portfolio_analysis([100.0, 101.0], {"AAA": 1.0})


def test_risk_contributions_clamp_tiny_negative_variance() -> None:
    covariance = pd.DataFrame(
        [[0.04, 0.0], [0.0, -1e-13]], index=["AAA", "BBB"], columns=["AAA", "BBB"]
    )
    weights = pd.Series({"AAA": 0.0, "BBB": 1.0})
    contributions = asset_risk_contributions(weights, covariance)

    assert contributions["component_risk_contribution"].isna().all()
