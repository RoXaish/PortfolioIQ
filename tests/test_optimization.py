"""Tests for Phase 04 constrained portfolio optimisation and efficient frontiers."""

from __future__ import annotations

import math
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from portfolioiq.metrics import InvalidRiskFreeRateError, periodic_risk_free_rate
from portfolioiq.optimization import (
    DEFAULT_RANDOM_SEED,
    RESULT_WARNING,
    SHARPE_WARNING,
    OptimizationConstraintError,
    OptimizationError,
    OptimizationSolverError,
    _clean_solver_weights,
    _make_result,
    _multi_start_weights,
    _negative_sharpe,
    _negative_sharpe_gradient,
    _project_capped_simplex,
    _repair_weights,
    _run_slsqp,
    compare_portfolio_allocations,
    efficient_frontier,
    estimate_moments,
    feasible_return_bounds,
    generate_random_portfolios,
    historical_expected_returns,
    maximum_return_portfolio,
    maximum_sharpe_portfolio,
    minimum_variance_portfolio,
    target_return_portfolio,
    validate_optimization_result,
)

TRADING_DAYS = 252


def _two_asset_problem() -> tuple[pd.Series, pd.DataFrame]:
    expected = pd.Series({"AAA": 0.10, "BBB": 0.15}, dtype=float)
    covariance = pd.DataFrame(
        [[0.04, 0.0], [0.0, 0.09]],
        index=["AAA", "BBB"],
        columns=["AAA", "BBB"],
    )
    return expected, covariance


def _return_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "AAA": [0.010, -0.004, 0.006, 0.002, -0.001, 0.004],
            "BBB": [0.002, 0.003, -0.001, 0.005, 0.001, 0.002],
            "CCC": [-0.003, 0.004, 0.002, -0.002, 0.005, 0.001],
        },
        index=pd.date_range("2024-01-01", periods=6, freq="D"),
    )


def test_historical_expected_returns_and_moments_match_definitions() -> None:
    frame = _return_frame()

    expected = historical_expected_returns(frame)
    moments_expected, covariance = estimate_moments(frame)

    pd.testing.assert_series_equal(expected, moments_expected)
    assert expected.index.tolist() == ["AAA", "BBB", "CCC"]
    assert expected.name == "expected_return"
    np.testing.assert_allclose(
        expected.to_numpy(),
        frame.mean(axis=0).to_numpy() * TRADING_DAYS,
    )
    assert covariance.index.tolist() == ["AAA", "BBB", "CCC"]
    assert covariance.columns.tolist() == ["AAA", "BBB", "CCC"]
    np.testing.assert_allclose(
        covariance.to_numpy(),
        frame.cov(ddof=1).to_numpy() * TRADING_DAYS,
        atol=1e-12,
    )


@pytest.mark.parametrize("periods", [0, -1])
def test_historical_helpers_reject_non_positive_periods(periods: int) -> None:
    with pytest.raises(OptimizationError, match="periods_per_year"):
        historical_expected_returns(_return_frame(), periods_per_year=periods)
    with pytest.raises(OptimizationError, match="periods_per_year"):
        estimate_moments(_return_frame(), periods_per_year=periods)


@pytest.mark.parametrize(
    ("frame", "message"),
    [
        (pd.DataFrame(), "at least one observation"),
        (pd.DataFrame(index=[0], columns=[]), "asset column"),
        (pd.DataFrame(index=[], columns=["AAA"]), "at least one observation"),
        (pd.DataFrame([[0.1, 0.2]], columns=["AAA", "AAA"]), "unique"),
        (pd.DataFrame([[0.1]], columns=[1]), "non-empty strings"),
        (pd.DataFrame([[0.1], [np.nan]], columns=["AAA"]), "missing or non-finite"),
    ],
)
def test_historical_returns_validate_input(frame: pd.DataFrame, message: str) -> None:
    with pytest.raises(OptimizationError, match=message):
        historical_expected_returns(frame)


@pytest.mark.parametrize(
    ("expected", "message"),
    [
        ([0.1, 0.2], "labelled pandas Series or mapping"),
        (pd.Series(dtype=float), "At least one expected return"),
        (pd.Series([0.1, 0.2], index=["A", "A"]), "unique"),
        (pd.Series([0.1], index=[1]), "non-empty strings"),
        (pd.Series([0.1, np.nan], index=["A", "B"]), "finite numeric"),
        ({"A": "not-a-number"}, "finite numeric"),
    ],
)
def test_expected_returns_validate_input(expected, message: str) -> None:
    with pytest.raises(OptimizationError, match=message):
        minimum_variance_portfolio(
            expected,
            pd.DataFrame([[0.04]], index=["A"], columns=["A"]),
        )


@pytest.mark.parametrize(
    ("covariance", "message"),
    [
        ([[0.04]], "pandas DataFrame"),
        (pd.DataFrame(), "square matrix"),
        (pd.DataFrame([[0.04, 0.0]], index=["A"], columns=["A", "B"]), "square matrix"),
        (
            pd.DataFrame(
                [[0.04, 0.0], [0.0, 0.04]],
                index=["A", "A"],
                columns=["A", "B"],
            ),
            "unique",
        ),
        (
            pd.DataFrame([[0.04]], index=["A"], columns=["B"]),
            "must match",
        ),
        (
            pd.DataFrame(
                [[0.04, 0.0], [0.0, np.nan]], index=["A", "B"], columns=["A", "B"]
            ),
            "missing or non-finite",
        ),
        (
            pd.DataFrame(
                [[0.04, 0.01], [0.0, 0.09]], index=["A", "B"], columns=["A", "B"]
            ),
            "symmetric",
        ),
        (
            pd.DataFrame(
                [[0.04, 0.05], [0.05, 0.04]], index=["A", "B"], columns=["A", "B"]
            ),
            "positive semidefinite",
        ),
    ],
)
def test_covariance_validation(covariance, message: str) -> None:
    expected = pd.Series({"A": 0.1, "B": 0.2}) if "B" in str(covariance) else pd.Series(
        {"A": 0.1}
    )
    with pytest.raises(OptimizationError, match=message):
        minimum_variance_portfolio(expected, covariance)


@pytest.mark.parametrize("max_weight", [0.0, -0.1, 1.1, np.inf, np.nan, "bad"])
def test_max_weight_rejects_invalid_values(max_weight) -> None:
    expected, covariance = _two_asset_problem()

    with pytest.raises(OptimizationConstraintError, match="max_weight"):
        minimum_variance_portfolio(expected, covariance, max_weight=max_weight)


def test_three_asset_thirty_percent_cap_is_infeasible() -> None:
    expected = pd.Series({"A": 0.1, "B": 0.11, "C": 0.12})
    covariance = pd.DataFrame(np.eye(3) * 0.04, index=expected.index, columns=expected.index)

    with pytest.raises(OptimizationConstraintError, match="infeasible"):
        minimum_variance_portfolio(expected, covariance, max_weight=0.30)


def test_minimum_variance_matches_analytical_two_asset_solution() -> None:
    expected, covariance = _two_asset_problem()

    result = minimum_variance_portfolio(expected, covariance)

    variance = (0.04 * 0.09) / 0.13
    assert result.strategy == "minimum_variance"
    assert result.success is True
    assert result.target_return is None
    assert result.periods_per_year == TRADING_DAYS
    np.testing.assert_allclose(
        result.weights.to_numpy(),
        [0.09 / 0.13, 0.04 / 0.13],
        atol=1e-7,
    )
    assert math.isclose(result.expected_return, 0.11538461538461539, abs_tol=1e-7)
    assert math.isclose(result.volatility, math.sqrt(variance), abs_tol=1e-7)
    assert RESULT_WARNING in result.warnings
    validate_optimization_result(result, expected, covariance)


def test_minimum_variance_respects_a_binding_cap() -> None:
    expected = pd.Series({"A": 0.10, "B": 0.11, "C": 0.12})
    covariance = pd.DataFrame(
        np.diag([0.04, 0.25, 0.09]),
        index=expected.index,
        columns=expected.index,
    )

    result = minimum_variance_portfolio(expected, covariance, max_weight=0.45)

    assert result.weights.max() <= 0.45 + 1e-7
    assert math.isclose(float(result.weights.sum()), 1.0, abs_tol=1e-9)
    validate_optimization_result(result, expected, covariance, max_weight=0.45)


def test_maximum_return_uses_cap_and_matches_feasible_bounds() -> None:
    expected = pd.Series({"A": 0.30, "B": 0.20, "C": 0.10})
    covariance = pd.DataFrame(np.eye(3) * 0.05, index=expected.index, columns=expected.index)

    result = maximum_return_portfolio(expected, covariance, max_weight=0.60)
    minimum, maximum = feasible_return_bounds(expected, max_weight=0.60)

    assert result.strategy == "maximum_return"
    assert math.isclose(result.expected_return, maximum, abs_tol=1e-7)
    assert math.isclose(minimum, 0.10 * 0.6 + 0.20 * 0.4, abs_tol=1e-9)
    assert result.weights.loc["A"] == pytest.approx(0.6, abs=1e-7)
    assert result.weights.loc["B"] == pytest.approx(0.4, abs=1e-7)
    assert result.weights.loc["C"] == pytest.approx(0.0, abs=1e-7)


def test_maximum_sharpe_matches_analytical_tangency_weights() -> None:
    expected, covariance = _two_asset_problem()
    result = maximum_sharpe_portfolio(
        expected,
        covariance,
        risk_free_rate_annual=(1.0 + 0.02 / TRADING_DAYS) ** TRADING_DAYS - 1.0,
    )

    tangency = np.array([0.08 / 0.04, 0.13 / 0.09])
    tangency = tangency / tangency.sum()
    assert result.strategy == "maximum_sharpe"
    np.testing.assert_allclose(result.weights.to_numpy(), tangency, atol=1e-6)
    assert math.isclose(result.arithmetic_risk_free_hurdle, 0.02, abs_tol=1e-10)
    expected_return = float(tangency @ expected.to_numpy())
    volatility = math.sqrt(float(tangency @ covariance.to_numpy() @ tangency))
    assert math.isclose(result.expected_return, expected_return, abs_tol=1e-7)
    assert math.isclose(result.volatility, volatility, abs_tol=1e-7)
    assert SHARPE_WARNING in result.warnings


def test_maximum_sharpe_respects_sixty_percent_cap() -> None:
    expected = pd.Series({"A": 0.20, "B": 0.10})
    covariance = pd.DataFrame(
        [[0.04, 0.0], [0.0, 0.09]],
        index=expected.index,
        columns=expected.index,
    )
    result = maximum_sharpe_portfolio(
        expected,
        covariance,
        max_weight=0.60,
        risk_free_rate_annual=(1.0 + 0.02 / TRADING_DAYS) ** TRADING_DAYS - 1.0,
    )

    assert result.weights.loc["A"] == pytest.approx(0.60, abs=1e-6)
    assert result.weights.loc["B"] == pytest.approx(0.40, abs=1e-6)
    validate_optimization_result(
        result,
        expected,
        covariance,
        max_weight=0.60,
        risk_free_rate_annual=(1.0 + 0.02 / TRADING_DAYS) ** TRADING_DAYS - 1.0,
    )


def test_maximum_sharpe_rejects_a_zero_variance_universe() -> None:
    expected = pd.Series({"A": 0.10, "B": 0.20})
    covariance = pd.DataFrame(
        np.zeros((2, 2)),
        index=expected.index,
        columns=expected.index,
    )

    with pytest.raises(OptimizationError, match="zero variance"):
        maximum_sharpe_portfolio(expected, covariance)


def test_target_return_matches_analytical_two_asset_solution() -> None:
    expected = pd.Series({"A": 0.08, "B": 0.12})
    covariance = pd.DataFrame(
        [[0.04, 0.0], [0.0, 0.09]],
        index=expected.index,
        columns=expected.index,
    )

    result = target_return_portfolio(expected, covariance, 0.10)

    assert result.strategy == "target_return"
    assert result.target_return == pytest.approx(0.10, abs=1e-12)
    np.testing.assert_allclose(result.weights.to_numpy(), [0.5, 0.5], atol=1e-7)
    assert result.expected_return == pytest.approx(0.10, abs=1e-7)
    validate_optimization_result(
        result, expected, covariance, target_return=0.10
    )


def test_target_return_handles_bounds_and_rejects_outside_targets() -> None:
    expected = pd.Series({"A": 0.08, "B": 0.12})
    covariance = pd.DataFrame(
        [[0.04, 0.0], [0.0, 0.09]],
        index=expected.index,
        columns=expected.index,
    )

    at_maximum = target_return_portfolio(expected, covariance, 0.12)
    at_minimum = target_return_portfolio(expected, covariance, 0.08)
    assert at_maximum.expected_return == pytest.approx(0.12, abs=1e-7)
    assert at_minimum.expected_return == pytest.approx(0.08, abs=1e-7)

    with pytest.raises(OptimizationConstraintError, match="infeasible"):
        target_return_portfolio(expected, covariance, 0.13)
    with pytest.raises(OptimizationConstraintError, match="finite"):
        target_return_portfolio(expected, covariance, float("nan"))


def test_target_return_validates_optional_warm_start() -> None:
    expected, covariance = _two_asset_problem()

    result = target_return_portfolio(
        expected,
        covariance,
        0.12,
        initial_weights=pd.Series({"AAA": 0.5, "BBB": 0.5}),
    )
    assert result.expected_return == pytest.approx(0.12, abs=1e-7)

    result_array = target_return_portfolio(
        expected,
        covariance,
        0.12,
        initial_weights=np.array([0.5, 0.5]),
    )
    assert result_array.expected_return == pytest.approx(0.12, abs=1e-7)

    with pytest.raises(OptimizationConstraintError, match="initial_weights"):
        target_return_portfolio(expected, covariance, 0.12, initial_weights=[1.0])
    with pytest.raises(OptimizationConstraintError, match="maximum-allocation"):
        target_return_portfolio(
            expected,
            covariance,
            0.125,
            max_weight=0.5,
            initial_weights=pd.Series({"AAA": 0.8, "BBB": 0.2}),
        )
    with pytest.raises(OptimizationConstraintError, match="initial_weights"):
        target_return_portfolio(
            expected, covariance, 0.12, initial_weights={"AAA": 1.0, "BBB": 0.0}
        )


def test_efficient_frontier_matches_requested_targets_and_is_monotonic() -> None:
    expected = pd.Series({"A": 0.08, "B": 0.10, "C": 0.12})
    covariance = pd.DataFrame(
        np.diag([0.04, 0.05, 0.09]),
        index=expected.index,
        columns=expected.index,
    )

    frontier = efficient_frontier(expected, covariance, n_points=12)

    assert frontier.complete is True
    assert frontier.requested_points == 12
    assert len(frontier.points) == 12
    assert len(frontier.weights) == 12
    assert frontier.minimum_variance.strategy == "minimum_variance"
    assert frontier.maximum_return == pytest.approx(0.12, abs=1e-7)
    assert frontier.max_weight == pytest.approx(1.0)
    assert frontier.warnings == ()
    np.testing.assert_allclose(
        frontier.points["target_return"].to_numpy(),
        frontier.points["expected_return"].to_numpy(),
        atol=1e-7,
    )
    assert frontier.points["target_return"].iloc[0] == pytest.approx(
        frontier.minimum_variance.expected_return, abs=1e-7
    )
    assert frontier.points["target_return"].iloc[-1] == pytest.approx(0.12, abs=1e-7)
    assert (np.diff(frontier.points["volatility"].to_numpy()) >= -1e-9).all()
    for _, weights in frontier.weights.iterrows():
        assert math.isclose(float(weights.sum()), 1.0, abs_tol=1e-9)
        assert (weights >= -1e-9).all()


def test_efficient_frontier_discloses_excluded_points(monkeypatch) -> None:
    expected = pd.Series({"A": 0.08, "B": 0.10, "C": 0.12})
    covariance = pd.DataFrame(
        np.diag([0.04, 0.05, 0.09]),
        index=expected.index,
        columns=expected.index,
    )
    import portfolioiq.optimization as optimisation

    def fail(*args, **kwargs):
        raise OptimizationSolverError("forced failure")

    monkeypatch.setattr(optimisation, "target_return_portfolio", fail)

    frontier = efficient_frontier(expected, covariance, n_points=5)

    assert frontier.complete is False
    assert any("incomplete" in warning for warning in frontier.warnings)
    assert any("excluded" in warning for warning in frontier.warnings)
    targets = frontier.points["target_return"].tolist()
    assert len(targets) == 2
    assert targets[0] == pytest.approx(frontier.minimum_variance.expected_return)
    assert targets[1] == pytest.approx(0.12)


def test_efficient_frontier_collapses_when_expected_returns_are_equal() -> None:
    expected = pd.Series({"A": 0.10, "B": 0.10})
    covariance = pd.DataFrame(
        [[0.04, 0.0], [0.0, 0.09]],
        index=expected.index,
        columns=expected.index,
    )

    frontier = efficient_frontier(expected, covariance, n_points=7)

    assert frontier.complete is False
    assert len(frontier.points) == 1
    assert len(frontier.weights) == 1
    assert "collapses" in frontier.warnings[0]


@pytest.mark.parametrize("n_points", [0, -1, 501, 3.5, True])
def test_efficient_frontier_rejects_invalid_point_counts(n_points) -> None:
    expected, covariance = _two_asset_problem()

    with pytest.raises(OptimizationError, match="n_points"):
        efficient_frontier(expected, covariance, n_points=n_points)


def test_generate_random_portfolios_is_reproducible_and_feasible() -> None:
    expected = pd.Series({"A": 0.08, "B": 0.10, "C": 0.12})
    covariance = pd.DataFrame(
        np.diag([0.04, 0.05, 0.09]),
        index=expected.index,
        columns=expected.index,
    )

    first = generate_random_portfolios(
        expected, covariance, n_portfolios=200, max_weight=0.60, random_seed=7
    )
    second = generate_random_portfolios(
        expected, covariance, n_portfolios=200, max_weight=0.60, random_seed=7
    )

    assert first.random_seed == 7
    assert first.n_portfolios == 200
    assert first.max_weight == 0.60
    assert RESULT_WARNING in first.warnings
    pd.testing.assert_frame_equal(first.weights, second.weights)
    pd.testing.assert_frame_equal(first.metrics, second.metrics)
    assert (first.weights >= -1e-9).all().all()
    assert (first.weights <= 0.60 + 1e-9).all().all()
    np.testing.assert_allclose(first.weights.sum(axis=1).to_numpy(), 1.0, atol=1e-9)
    np.testing.assert_allclose(
        first.metrics["expected_return"].to_numpy(),
        first.weights.to_numpy() @ expected.to_numpy(),
        atol=1e-12,
    )
    assert first.metrics["volatility"].gt(0.0).all()
    assert np.isfinite(first.metrics["sharpe_ratio"]).all()


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"n_portfolios": 0}, "n_portfolios"),
        ({"n_portfolios": 50_001}, "n_portfolios"),
        ({"n_portfolios": 10.5}, "n_portfolios"),
        ({"random_seed": 1.5}, "random_seed"),
        ({"random_seed": True}, "random_seed"),
    ],
)
def test_generate_random_portfolios_validates_arguments(kwargs, message: str) -> None:
    expected, covariance = _two_asset_problem()

    with pytest.raises(OptimizationError, match=message):
        generate_random_portfolios(expected, covariance, **kwargs)


def test_compare_portfolio_allocations_reports_feasibility_and_statistics() -> None:
    frame = _return_frame()
    comparison = compare_portfolio_allocations(
        frame,
        {
            "Equal": pd.Series({"AAA": 1 / 3, "BBB": 1 / 3, "CCC": 1 / 3}),
            "Concentrated": {"AAA": 0.8, "BBB": 0.1, "CCC": 0.1},
            "Invalid": [0.5, 0.5],
        },
        max_weight=0.40,
    )

    assert comparison.index.tolist() == ["Equal", "Concentrated", "Invalid"]
    assert comparison.loc["Equal", "feasible"]
    assert comparison.loc["Equal", "status"] == "Feasible"
    assert not comparison.loc["Concentrated", "feasible"]
    assert comparison.loc["Concentrated", "status"] == "Outside optimisation constraints"
    assert not comparison.loc["Invalid", "feasible"]
    assert comparison.loc["Invalid", "status"].startswith("Invalid allocation:")
    assert math.isnan(comparison.loc["Invalid", "expected_return"])

    expected, covariance = estimate_moments(frame)
    equal = np.full(3, 1 / 3)
    reference_return = float(equal @ expected.to_numpy())
    reference_volatility = math.sqrt(
        float(equal @ covariance.to_numpy() @ equal)
    )
    assert comparison.loc["Equal", "expected_return"] == pytest.approx(
        reference_return, abs=1e-12
    )
    assert comparison.loc["Equal", "volatility"] == pytest.approx(
        reference_volatility, abs=1e-12
    )
    assert comparison.loc["Equal", "effective_holdings"] == pytest.approx(3.0)


def test_compare_portfolio_allocations_requires_two_observations() -> None:
    with pytest.raises(OptimizationError, match="two return observations"):
        compare_portfolio_allocations(
            _return_frame().iloc[:1],
            {"Equal": [1.0, 0.0, 0.0]},
        )


def test_compare_portfolio_allocations_validates_risk_free_rate() -> None:
    with pytest.raises(InvalidRiskFreeRateError):
        compare_portfolio_allocations(
            _return_frame(),
            {"Equal": [1 / 3, 1 / 3, 1 / 3]},
            risk_free_rate_annual=-1.0,
        )


def test_custom_annualisation_frequency_is_reported_and_validated() -> None:
    expected, covariance = _two_asset_problem()
    monthly_rate = (1.0 + 0.02 / 12) ** 12 - 1.0

    result = minimum_variance_portfolio(
        expected,
        covariance,
        periods_per_year=12,
        risk_free_rate_annual=monthly_rate,
    )

    assert result.periods_per_year == 12
    assert result.arithmetic_risk_free_hurdle == pytest.approx(0.02, abs=1e-12)
    daily = periodic_risk_free_rate(monthly_rate, periods_per_year=12)
    assert result.arithmetic_risk_free_hurdle == pytest.approx(daily * 12, abs=1e-12)
    validate_optimization_result(
        result, expected, covariance, periods_per_year=12, risk_free_rate_annual=monthly_rate
    )


@pytest.mark.parametrize(
    "mutation",
    [
        lambda result: replace(result, success=False),
        lambda result: replace(result, weights=[0.5, 0.5]),
        lambda result: replace(
            result, weights=pd.Series({"BBB": 0.5, "AAA": 0.5})
        ),
        lambda result: replace(result, weights=pd.Series({"AAA": np.nan, "BBB": 1.0})),
        lambda result: replace(result, weights=pd.Series({"AAA": 1.1, "BBB": -0.1})),
        lambda result: replace(result, weights=pd.Series({"AAA": 0.5, "BBB": 0.4})),
        lambda result: replace(result, objective_value=np.inf),
        lambda result: replace(result, expected_return=0.5),
        lambda result: replace(result, volatility=0.5),
        lambda result: replace(result, sharpe_ratio=99.0),
        lambda result: replace(result, max_weight=0.5),
        lambda result: replace(result, risk_free_rate_annual=0.02),
        lambda result: replace(result, arithmetic_risk_free_hurdle=0.02),
        lambda result: replace(result, periods_per_year=12),
    ],
)
def test_validate_optimization_result_detects_tampering(mutation) -> None:
    expected, covariance = _two_asset_problem()
    result = minimum_variance_portfolio(expected, covariance)

    with pytest.raises(OptimizationError):
        validate_optimization_result(mutation(result), expected, covariance)


def test_validate_optimization_result_detects_target_mismatch() -> None:
    expected = pd.Series({"AAA": 0.08, "BBB": 0.12})
    covariance = pd.DataFrame(
        [[0.04, 0.0], [0.0, 0.09]],
        index=expected.index,
        columns=expected.index,
    )
    result = target_return_portfolio(expected, covariance, 0.10)

    with pytest.raises(OptimizationError, match="target-return"):
        validate_optimization_result(
            result, expected, covariance, target_return=0.11
        )


def test_covariance_tolerance_accepts_tiny_negative_eigenvalues() -> None:
    expected = pd.Series({"A": 0.10, "B": 0.11})
    covariance = pd.DataFrame(
        [[0.04, 0.04], [0.04, 0.04 - 1e-14]],
        index=expected.index,
        columns=expected.index,
    )

    result = minimum_variance_portfolio(expected, covariance)

    assert math.isclose(float(result.weights.sum()), 1.0, abs_tol=1e-9)


def test_default_random_seed_constant_is_used() -> None:
    expected, covariance = _two_asset_problem()
    result = generate_random_portfolios(expected, covariance, n_portfolios=5)

    assert result.random_seed == DEFAULT_RANDOM_SEED


def test_historical_returns_reject_non_dataframe_input() -> None:
    with pytest.raises(OptimizationError, match="pandas DataFrame"):
        historical_expected_returns(pd.Series([0.1, 0.2]))


@pytest.mark.parametrize("bad_rate", ["bad", None, np.nan, np.inf])
def test_risk_free_rate_validation(bad_rate) -> None:
    expected, covariance = _two_asset_problem()

    with pytest.raises(OptimizationError, match="risk_free_rate_annual"):
        minimum_variance_portfolio(
            expected, covariance, risk_free_rate_annual=bad_rate
        )


def test_optimisation_rejects_non_positive_periods() -> None:
    expected, covariance = _two_asset_problem()

    with pytest.raises(OptimizationError, match="periods_per_year"):
        minimum_variance_portfolio(expected, covariance, periods_per_year=0)


def test_repair_weights_handles_rounding_and_rejects_invalid_inputs() -> None:
    np.testing.assert_allclose(
        _repair_weights(np.array([0.2, 0.2]), 1.0), [0.5, 0.5], atol=1e-12
    )
    np.testing.assert_allclose(
        _repair_weights(np.array([0.8, 0.8]), 1.0), [0.5, 0.5], atol=1e-12
    )

    with pytest.raises(OptimizationError, match="finite"):
        _repair_weights(np.array([np.nan, 0.5]), 1.0)
    with pytest.raises(OptimizationConstraintError, match="bounds"):
        _repair_weights(np.array([0.5, -0.5]), 1.0)
    with pytest.raises(OptimizationConstraintError, match="bounds"):
        _repair_weights(np.array([0.5, 1.5]), 1.0)


def test_clean_solver_weights_reports_rounding_and_rejects_violations() -> None:
    cleaned, warnings = _clean_solver_weights(np.array([0.5, 0.5 + 5e-8]), 1.0)

    assert math.isclose(float(cleaned.sum()), 1.0, abs_tol=1e-9)
    assert warnings

    with pytest.raises(OptimizationSolverError, match="non-finite"):
        _clean_solver_weights(np.array([np.nan, 1.0]), 1.0)
    with pytest.raises(OptimizationSolverError, match="outside the bounds"):
        _clean_solver_weights(np.array([1.2, -0.2]), 1.0)


def test_run_slsqp_wraps_exceptions_and_rejects_bad_solver_output(monkeypatch) -> None:
    import portfolioiq.optimization as optimisation

    def boom(*args, **kwargs):
        raise RuntimeError("exploded")

    args = (
        lambda weights: float(weights @ weights),
        lambda weights: 2.0 * weights,
        np.array([0.5, 0.5]),
        [(0.0, 1.0), (0.0, 1.0)],
        [{"type": "eq", "fun": lambda weights: float(weights.sum() - 1.0)}],
    )
    monkeypatch.setattr(optimisation, "minimize", boom)
    with pytest.raises(OptimizationSolverError, match="before convergence"):
        _run_slsqp(*args, strategy="test")

    monkeypatch.setattr(
        optimisation,
        "minimize",
        lambda *a, **k: SimpleNamespace(
            success=False, message="nope", x=np.array([1.0, 0.0]), fun=0.0
        ),
    )
    with pytest.raises(OptimizationSolverError, match="did not converge"):
        _run_slsqp(*args, strategy="test")

    monkeypatch.setattr(
        optimisation,
        "minimize",
        lambda *a, **k: SimpleNamespace(
            success=True, message="ok", x=np.array([np.nan, 0.0]), fun=0.0
        ),
    )
    with pytest.raises(OptimizationSolverError, match="invalid weights"):
        _run_slsqp(*args, strategy="test")

    monkeypatch.setattr(
        optimisation,
        "minimize",
        lambda *a, **k: SimpleNamespace(
            success=True, message="ok", x=np.array([1.0, 0.0]), fun=np.inf
        ),
    )
    with pytest.raises(OptimizationSolverError, match="non-finite objective"):
        _run_slsqp(*args, strategy="test")


def test_make_result_rejects_negative_variance_solution() -> None:
    expected = pd.Series({"A": 0.10, "B": 0.11})
    covariance = pd.DataFrame(
        [[-0.04, 0.0], [0.0, 0.09]],
        index=expected.index,
        columns=expected.index,
    )
    solution = SimpleNamespace(
        x=np.array([1.0, 0.0]), fun=0.0, status=0, message="ok", nit=1
    )

    with pytest.raises(OptimizationSolverError, match="negative portfolio variance"):
        _make_result(
            strategy="minimum_variance",
            solution=solution,
            expected_returns=expected,
            covariance=covariance,
            max_weight=1.0,
            risk_free_rate_annual=0.0,
            hurdle=0.0,
            target_return=None,
            periods_per_year=TRADING_DAYS,
        )


def test_validate_result_rejects_sharpe_nan_mismatch_and_nonfinite_target() -> None:
    expected = pd.Series({"A": 0.10, "B": 0.20})
    covariance = pd.DataFrame(
        np.zeros((2, 2)), index=expected.index, columns=expected.index
    )
    result = minimum_variance_portfolio(expected, covariance)
    assert math.isnan(result.sharpe_ratio)

    with pytest.raises(OptimizationError, match="Sharpe ratio"):
        validate_optimization_result(replace(result, sharpe_ratio=1.5), expected, covariance)
    with pytest.raises(OptimizationError, match="Target return must be finite"):
        validate_optimization_result(
            result, expected, covariance, target_return=float("nan")
        )


def test_negative_sharpe_helpers_guard_zero_variance() -> None:
    expected = np.array([0.1, 0.2])
    covariance = np.zeros((2, 2))

    assert _negative_sharpe(np.array([0.5, 0.5]), expected, covariance, 0.0) == 1e12
    np.testing.assert_allclose(
        _negative_sharpe_gradient(np.array([0.5, 0.5]), expected, covariance, 0.0),
        np.zeros(2),
    )


def test_project_capped_simplex_rejects_non_finite_values() -> None:
    with pytest.raises(OptimizationError, match="finite"):
        _project_capped_simplex(np.array([np.nan, 0.5]), 1.0)


def test_multi_start_weights_falls_back_when_all_variances_are_zero() -> None:
    expected = np.array([0.1, 0.2])
    covariance = np.zeros((2, 2))

    starts = _multi_start_weights(expected, covariance, 1.0)

    assert len(starts) >= 4
    for start in starts:
        assert math.isclose(float(start.sum()), 1.0, abs_tol=1e-9)
        assert (start >= 0.0).all()
        assert (start <= 1.0).all()


def test_maximum_sharpe_reports_exhausted_starts(monkeypatch) -> None:
    import portfolioiq.optimization as optimisation

    expected, covariance = _two_asset_problem()

    def fail(*args, **kwargs):
        raise OptimizationSolverError("forced failure")

    monkeypatch.setattr(optimisation, "_run_slsqp", fail)

    with pytest.raises(OptimizationSolverError, match="did not produce a valid result"):
        maximum_sharpe_portfolio(expected, covariance)


def test_maximum_sharpe_skips_undefined_and_failed_candidates(monkeypatch) -> None:
    import portfolioiq.optimization as optimisation

    expected, covariance = _two_asset_problem()
    original = optimisation._make_result
    calls = {"count": 0}

    def flaky(**kwargs):
        calls["count"] += 1
        if calls["count"] == 1:
            return replace(original(**kwargs), sharpe_ratio=float("nan"))
        raise OptimizationError("forced candidate failure")

    monkeypatch.setattr(optimisation, "_make_result", flaky)

    with pytest.raises(OptimizationSolverError, match="did not produce a valid result"):
        maximum_sharpe_portfolio(expected, covariance)


def test_target_return_rejects_non_numeric_and_reports_solver_failure(monkeypatch) -> None:
    expected, covariance = _two_asset_problem()

    with pytest.raises(OptimizationConstraintError, match="finite"):
        target_return_portfolio(expected, covariance, "bad")

    import portfolioiq.optimization as optimisation

    def fail(*args, **kwargs):
        raise OptimizationSolverError("forced failure")

    monkeypatch.setattr(optimisation, "_run_slsqp", fail)
    with pytest.raises(OptimizationSolverError, match="did not produce a valid result"):
        target_return_portfolio(expected, covariance, 0.12)


def test_frontier_rejects_maximum_below_minimum(monkeypatch) -> None:
    import portfolioiq.optimization as optimisation

    expected, covariance = _two_asset_problem()
    real_maximum = optimisation.maximum_return_portfolio

    def low_maximum(*args, **kwargs):
        return replace(real_maximum(*args, **kwargs), expected_return=0.0)

    monkeypatch.setattr(optimisation, "maximum_return_portfolio", low_maximum)

    with pytest.raises(OptimizationError, match="below the minimum-variance return"):
        efficient_frontier(expected, covariance)


def test_frontier_excludes_non_finite_and_duplicate_points(monkeypatch) -> None:
    import portfolioiq.optimization as optimisation

    expected, covariance = _two_asset_problem()
    real_target = optimisation.target_return_portfolio

    def non_finite(*args, **kwargs):
        result = real_target(*args, **kwargs)
        return replace(result, expected_return=float("nan"))

    monkeypatch.setattr(optimisation, "target_return_portfolio", non_finite)
    frontier = efficient_frontier(expected, covariance, n_points=5)
    assert any("non-finite" in warning for warning in frontier.warnings)

    def duplicate(*args, **kwargs):
        kwargs.pop("initial_weights", None)
        return optimisation.minimum_variance_portfolio(*args[:2], **kwargs)

    monkeypatch.setattr(optimisation, "target_return_portfolio", duplicate)
    frontier = efficient_frontier(expected, covariance, n_points=5)
    assert any("Duplicate frontier point" in warning for warning in frontier.warnings)


def test_compare_without_cap_and_with_portfolio_summary_failure() -> None:
    expected, covariance = _two_asset_problem()
    no_cap = compare_portfolio_allocations(
        _return_frame(), {"Equal": [1 / 3, 1 / 3, 1 / 3]}
    )
    assert bool(no_cap.loc["Equal", "feasible"])

    frame = pd.DataFrame({"AAA": [-3.0, 0.01], "BBB": [0.01, 0.02]})
    comparison = compare_portfolio_allocations(frame, {"Equal": [0.5, 0.5]})
    assert math.isnan(comparison.loc["Equal", "cagr"])
    assert math.isnan(comparison.loc["Equal", "max_drawdown"])

