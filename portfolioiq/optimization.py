"""Constrained Markowitz mean-variance portfolio optimisation for PortfolioIQ.

Conventions
-----------
- Expected returns are historical arithmetic estimates: ``mean(daily returns) * 252``.
- The covariance matrix is the annualised sample covariance (``ddof=1``) of aligned
  daily returns.
- Weights are long-only, fully invested, and capped by ``max_weight``. No leverage
  or short selling is permitted.
- The annual risk-free rate is an *effective annual* rate. The optimisation hurdle
  is the geometrically equivalent daily rate multiplied by 252, matching the
  historical Sharpe convention in :mod:`portfolioiq.metrics`.
- Covariance matrices are validated for symmetry and positive semidefiniteness
  within ``COVARIANCE_TOLERANCE``. They are never regularised or inverted.
- SLSQP is used for constrained optimisation. Numerical weight repairs are limited
  to ``SOLVER_TOLERANCE`` and are reported in the result warnings.
- Maximum-Sharpe results come from deterministic multi-start local optimisation;
  global optimality is not guaranteed.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from portfolioiq.metrics import (
    TRADING_PERIODS_PER_YEAR,
    MetricError,
    covariance_matrix,
    periodic_risk_free_rate,
)
from portfolioiq.portfolio import (
    WEIGHT_TOLERANCE,
    WeightValidationError,
    allocation_concentration,
    portfolio_daily_returns,
    portfolio_performance_summary,
    portfolio_wealth,
    validate_weights,
)

DEFAULT_MAX_WEIGHT = 1.0
DEFAULT_FRONTIER_POINTS = 40
DEFAULT_RANDOM_PORTFOLIOS = 1_000
DEFAULT_RANDOM_SEED = 42
MAX_FRONTIER_POINTS = 500
MAX_RANDOM_PORTFOLIOS = 50_000
COVARIANCE_TOLERANCE = 1e-8
CONSTRAINT_TOLERANCE = 1e-8
SOLVER_TOLERANCE = 1e-7
RESULT_TOLERANCE = 1e-7
SOLVER_MAX_ITER = 1_000
SOLVER_FTOL = 1e-12
VARIANCE_TOLERANCE = 1e-12

RESULT_WARNING = (
    "Expected returns are historical arithmetic estimates, not forecasts. "
    "Optimised weights are in-sample and are not investment recommendations."
)
SHARPE_WARNING = (
    "Maximum-Sharpe results use deterministic multi-start local optimisation; "
    "global optimality is not guaranteed."
)


class OptimizationError(ValueError):
    """Base error for invalid optimisation inputs or results."""


class OptimizationConstraintError(OptimizationError):
    """Raised when allocation constraints or target returns are infeasible."""


class OptimizationSolverError(OptimizationError):
    """Raised when the numerical solver fails to produce a valid result."""


@dataclass(frozen=True)
class OptimizationResult:
    """Validated output from a single portfolio optimisation."""

    strategy: str
    weights: pd.Series
    expected_return: float
    volatility: float
    sharpe_ratio: float
    solver_status: str
    solver_message: str
    success: bool
    iterations: int
    objective_value: float
    target_return: float | None
    max_weight: float
    risk_free_rate_annual: float
    arithmetic_risk_free_hurdle: float
    periods_per_year: int
    warnings: tuple[str, ...]


@dataclass(frozen=True)
class EfficientFrontierResult:
    """Constrained efficient-frontier points and the weights that produced them."""

    points: pd.DataFrame
    weights: pd.DataFrame
    requested_points: int
    complete: bool
    warnings: tuple[str, ...]
    minimum_variance: OptimizationResult
    maximum_return: float
    risk_free_rate_annual: float
    max_weight: float


@dataclass(frozen=True)
class RandomPortfolioSet:
    """Reproducible feasible random portfolios and their risk/return statistics."""

    weights: pd.DataFrame
    metrics: pd.DataFrame
    n_portfolios: int
    random_seed: int
    max_weight: float
    warnings: tuple[str, ...]


def _validated_asset_returns(asset_returns: pd.DataFrame) -> pd.DataFrame:
    """Validate a daily asset-return frame with unique string labels."""
    if not isinstance(asset_returns, pd.DataFrame):
        raise OptimizationError("asset_returns must be a pandas DataFrame.")
    if asset_returns.shape[0] == 0:
        raise OptimizationError("asset_returns must contain at least one observation.")
    if asset_returns.shape[1] == 0:
        raise OptimizationError("asset_returns must contain at least one asset column.")
    if not asset_returns.columns.is_unique:
        raise OptimizationError("Asset return column names must be unique.")
    labels = list(asset_returns.columns)
    if any(not isinstance(label, str) or not label.strip() for label in labels):
        raise OptimizationError("Asset identifiers must be non-empty strings.")
    numeric = asset_returns.apply(pd.to_numeric, errors="coerce").astype("float64")
    if not np.isfinite(numeric.to_numpy(dtype=float)).all():
        raise OptimizationError("Asset returns contain missing or non-finite values.")
    return numeric


def _validated_expected_returns(
    expected_returns: pd.Series | Mapping[str, float],
) -> pd.Series:
    """Validate and return finite expected returns as a labelled float Series."""
    if isinstance(expected_returns, pd.Series):
        series = expected_returns
    elif isinstance(expected_returns, Mapping):
        series = pd.Series(dict(expected_returns), dtype="object")
    else:
        raise OptimizationError(
            "expected_returns must be a labelled pandas Series or mapping."
        )
    if len(series) == 0:
        raise OptimizationError("At least one expected return is required.")
    if not series.index.is_unique:
        raise OptimizationError("Expected-return labels must be unique.")
    labels = list(series.index)
    if any(not isinstance(label, str) or not label.strip() for label in labels):
        raise OptimizationError("Expected-return labels must be non-empty strings.")
    numeric = pd.to_numeric(series, errors="coerce").astype("float64")
    if not np.isfinite(numeric.to_numpy(dtype=float)).all():
        raise OptimizationError("Expected returns must be finite numeric values.")
    return pd.Series(
        numeric.to_numpy(dtype=float),
        index=pd.Index(labels, name="asset"),
        dtype="float64",
    )


def _validated_covariance(
    covariance: pd.DataFrame, assets: Sequence[str]
) -> pd.DataFrame:
    """Align and validate a finite, symmetric, positive-semidefinite covariance."""
    if not isinstance(covariance, pd.DataFrame):
        raise OptimizationError("covariance must be a pandas DataFrame.")
    if covariance.shape[0] == 0 or covariance.shape[0] != covariance.shape[1]:
        raise OptimizationError("covariance must be a non-empty square matrix.")
    if not covariance.index.is_unique or not covariance.columns.is_unique:
        raise OptimizationError("Covariance labels must be unique.")

    asset_labels = list(assets)
    if set(covariance.index) != set(asset_labels) or set(covariance.columns) != set(
        asset_labels
    ):
        missing = sorted(set(asset_labels) - set(covariance.index))
        unknown = sorted(set(covariance.index) - set(asset_labels))
        raise OptimizationError(
            "Covariance labels must match expected-return labels exactly; "
            f"missing={missing}, unknown={unknown}."
        )

    aligned = covariance.reindex(index=asset_labels, columns=asset_labels)
    numeric = aligned.apply(pd.to_numeric, errors="coerce").astype("float64")
    values = numeric.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise OptimizationError("Covariance contains missing or non-finite values.")

    scale = max(1.0, float(np.max(np.abs(values))))
    if not np.allclose(
        values, values.T, rtol=COVARIANCE_TOLERANCE, atol=COVARIANCE_TOLERANCE * scale
    ):
        raise OptimizationError("Covariance matrix must be symmetric.")

    eigenvalues = np.linalg.eigvalsh(values)
    if float(np.min(eigenvalues)) < -COVARIANCE_TOLERANCE * scale:
        raise OptimizationError(
            "Covariance matrix must be positive semidefinite within "
            f"tolerance {COVARIANCE_TOLERANCE:g}."
        )
    return numeric


def _validated_max_weight(max_weight: float, n_assets: int) -> float:
    """Validate a per-asset cap and the resulting fully-invested feasibility."""
    try:
        cap = float(max_weight)
    except (TypeError, ValueError) as exc:
        raise OptimizationConstraintError(
            "max_weight must be a finite number in (0, 1]."
        ) from exc
    if not math.isfinite(cap) or cap <= 0.0 or cap > 1.0:
        raise OptimizationConstraintError("max_weight must be in (0, 1].")
    if n_assets * cap < 1.0 - CONSTRAINT_TOLERANCE:
        raise OptimizationConstraintError(
            f"Allocation constraints are infeasible: {n_assets} assets with a "
            f"{cap:.6f} cap cannot sum to 1.0. Require N * max_weight >= 1."
        )
    return cap


def _validated_risk_free_rate(
    risk_free_rate_annual: float, periods_per_year: int
) -> tuple[float, float, float]:
    """Return annual rate, daily geometric rate, and annual arithmetic hurdle."""
    try:
        annual = float(risk_free_rate_annual)
    except (TypeError, ValueError) as exc:
        raise OptimizationError("risk_free_rate_annual must be finite.") from exc
    if not math.isfinite(annual):
        raise OptimizationError("risk_free_rate_annual must be finite.")
    daily = periodic_risk_free_rate(annual, periods_per_year=periods_per_year)
    hurdle = daily * periods_per_year
    return annual, daily, hurdle


def _validated_problem(
    expected_returns: pd.Series | Mapping[str, float],
    covariance: pd.DataFrame,
    *,
    max_weight: float,
    risk_free_rate_annual: float,
    periods_per_year: int,
) -> tuple[pd.Series, pd.DataFrame, float, float, float, int]:
    """Validate a complete optimisation problem and return aligned components."""
    if periods_per_year <= 0:
        raise OptimizationError("periods_per_year must be a positive integer.")
    mu = _validated_expected_returns(expected_returns)
    sigma = _validated_covariance(covariance, mu.index)
    cap = _validated_max_weight(max_weight, len(mu))
    annual, _daily, hurdle = _validated_risk_free_rate(
        risk_free_rate_annual, periods_per_year
    )
    return mu, sigma, cap, annual, hurdle, int(periods_per_year)


def historical_expected_returns(
    asset_returns: pd.DataFrame,
    *,
    periods_per_year: int = TRADING_PERIODS_PER_YEAR,
) -> pd.Series:
    """Return annualised arithmetic mean returns from daily asset returns."""
    if periods_per_year <= 0:
        raise OptimizationError("periods_per_year must be a positive integer.")
    frame = _validated_asset_returns(asset_returns)
    return (frame.mean(axis=0) * float(periods_per_year)).rename("expected_return")


def estimate_moments(
    asset_returns: pd.DataFrame,
    *,
    periods_per_year: int = TRADING_PERIODS_PER_YEAR,
) -> tuple[pd.Series, pd.DataFrame]:
    """Return historical arithmetic expected returns and annualised covariance."""
    if periods_per_year <= 0:
        raise OptimizationError("periods_per_year must be a positive integer.")
    frame = _validated_asset_returns(asset_returns)
    expected = (frame.mean(axis=0) * float(periods_per_year)).rename(
        "expected_return"
    )
    covariance = covariance_matrix(frame, periods_per_year=periods_per_year)
    return expected, covariance


def _extreme_return_weights(
    expected_returns: np.ndarray, max_weight: float, *, highest: bool
) -> np.ndarray:
    """Return the greedy capped extreme-return portfolio."""
    order = (
        np.argsort(-expected_returns, kind="stable")
        if highest
        else np.argsort(expected_returns, kind="stable")
    )
    weights = np.zeros(len(expected_returns), dtype=float)
    remaining = 1.0
    for index in order:
        allocation = min(max_weight, remaining)
        weights[index] = allocation
        remaining -= allocation
        if remaining <= WEIGHT_TOLERANCE:
            break
    return _repair_weights(weights, max_weight)


def feasible_return_bounds(
    expected_returns: pd.Series | Mapping[str, float],
    *,
    max_weight: float = DEFAULT_MAX_WEIGHT,
) -> tuple[float, float]:
    """Return the minimum and maximum expected returns under allocation caps."""
    mu = _validated_expected_returns(expected_returns)
    cap = _validated_max_weight(max_weight, len(mu))
    values = mu.to_numpy(dtype=float)
    minimum = float(_extreme_return_weights(values, cap, highest=False) @ values)
    maximum = float(_extreme_return_weights(values, cap, highest=True) @ values)
    return minimum, maximum


def _repair_weights(
    weights: np.ndarray,
    max_weight: float,
    *,
    tolerance: float = WEIGHT_TOLERANCE,
    sum_tolerance: float = CONSTRAINT_TOLERANCE,
) -> np.ndarray:
    """Clip tiny solver noise and restore an exact fully-invested allocation."""
    array = np.asarray(weights, dtype=float)
    if not np.isfinite(array).all():
        raise OptimizationError("Weights must be finite.")
    if (array < -tolerance).any() or (array > max_weight + tolerance).any():
        raise OptimizationConstraintError(
            "Weights violate the non-negative or maximum-allocation bounds."
        )
    array = np.clip(array, 0.0, max_weight)
    for _ in range(4):
        residual = 1.0 - float(array.sum())
        if abs(residual) <= 1e-12:
            break
        if residual > 0.0:
            room = max_weight - array
            total_room = float(room.sum())
            if total_room <= tolerance:
                raise OptimizationConstraintError(
                    "Weights cannot be repaired to sum to one without violating the cap."
                )
            array = array + residual * room / total_room
        else:
            total = float(array.sum())
            if total <= tolerance:
                raise OptimizationConstraintError(
                    "Weights cannot be repaired to sum to one."
                )
            array = array + residual * array / total
        array = np.clip(array, 0.0, max_weight)
    if abs(float(array.sum()) - 1.0) > sum_tolerance:
        raise OptimizationError("Weights do not sum to one within tolerance.")
    return array


def _clean_solver_weights(
    raw_weights: np.ndarray, max_weight: float
) -> tuple[np.ndarray, tuple[str, ...]]:
    """Clean tiny SLSQP bounds/sum noise, rejecting material violations."""
    array = np.asarray(raw_weights, dtype=float)
    if not np.isfinite(array).all():
        raise OptimizationSolverError("Solver returned non-finite weights.")
    if (array < -SOLVER_TOLERANCE).any() or (array > max_weight + SOLVER_TOLERANCE).any():
        raise OptimizationSolverError("Solver returned weights outside the bounds.")
    cleaned = _repair_weights(
        np.clip(array, 0.0, max_weight),
        max_weight,
        tolerance=SOLVER_TOLERANCE,
        sum_tolerance=SOLVER_TOLERANCE,
    )
    adjustment = float(np.max(np.abs(cleaned - array))) if len(array) else 0.0
    warnings: tuple[str, ...] = ()
    if adjustment > 1e-12:
        warnings = (
            f"Solver weights were adjusted by at most {adjustment:.3e} for numerical "
            "feasibility.",
        )
    return cleaned, warnings


def _weights_series(values: np.ndarray, assets: Sequence[str]) -> pd.Series:
    """Build a labelled weight Series in the expected asset order."""
    return pd.Series(
        np.asarray(values, dtype=float),
        index=pd.Index(list(assets), name="asset"),
        dtype="float64",
    )


def _run_slsqp(
    objective,
    gradient,
    initial: np.ndarray,
    bounds: list[tuple[float, float]],
    constraints: list[dict[str, object]],
    *,
    strategy: str,
):
    """Run SLSQP and raise a structured error for solver failures."""
    try:
        result = minimize(
            objective,
            np.asarray(initial, dtype=float),
            method="SLSQP",
            jac=gradient,
            bounds=bounds,
            constraints=constraints,
            options={"maxiter": SOLVER_MAX_ITER, "ftol": SOLVER_FTOL, "disp": False},
        )
    except Exception as exc:
        raise OptimizationSolverError(
            f"{strategy} optimisation failed before convergence: {exc}"
        ) from exc
    if not bool(result.success):
        message = str(getattr(result, "message", "unknown solver failure"))
        raise OptimizationSolverError(
            f"{strategy} optimisation did not converge: {message}"
        )
    if result.x is None or not np.isfinite(np.asarray(result.x, dtype=float)).all():
        raise OptimizationSolverError(
            f"{strategy} optimisation returned invalid weights."
        )
    if result.fun is None or not math.isfinite(float(result.fun)):
        raise OptimizationSolverError(
            f"{strategy} optimisation returned a non-finite objective value."
        )
    return result


def _sum_constraint() -> dict[str, object]:
    return {
        "type": "eq",
        "fun": lambda weights: float(np.sum(weights) - 1.0),
        "jac": lambda weights: np.ones_like(weights, dtype=float),
    }


def _variance_objective(weights: np.ndarray, covariance: np.ndarray) -> float:
    return float(weights @ covariance @ weights)


def _variance_gradient(weights: np.ndarray, covariance: np.ndarray) -> np.ndarray:
    return 2.0 * (covariance @ weights)


def _make_result(
    *,
    strategy: str,
    solution,
    expected_returns: pd.Series,
    covariance: pd.DataFrame,
    max_weight: float,
    risk_free_rate_annual: float,
    hurdle: float,
    target_return: float | None,
    periods_per_year: int,
    warnings: tuple[str, ...] = (),
) -> OptimizationResult:
    """Validate a raw solver solution and build a structured result."""
    cleaned, repair_warnings = _clean_solver_weights(solution.x, max_weight)
    weights = _weights_series(cleaned, expected_returns.index)
    mu = expected_returns.to_numpy(dtype=float)
    sigma = covariance.to_numpy(dtype=float)
    expected = float(cleaned @ mu)
    variance = float(cleaned @ sigma @ cleaned)
    if variance < -VARIANCE_TOLERANCE:
        raise OptimizationSolverError("Solver produced a negative portfolio variance.")
    volatility = math.sqrt(max(variance, 0.0))
    sharpe = (
        float((expected - hurdle) / volatility)
        if volatility > 0.0 and math.isfinite(volatility)
        else float("nan")
    )
    combined_warnings = tuple(warnings) + repair_warnings + (RESULT_WARNING,)
    if strategy == "maximum_sharpe":
        combined_warnings += (SHARPE_WARNING,)
    result = OptimizationResult(
        strategy=strategy,
        weights=weights,
        expected_return=expected,
        volatility=volatility,
        sharpe_ratio=sharpe,
        solver_status=str(getattr(solution, "status", "unknown")),
        solver_message=str(getattr(solution, "message", "")),
        success=True,
        iterations=int(getattr(solution, "nit", 0)),
        objective_value=float(solution.fun),
        target_return=target_return,
        max_weight=float(max_weight),
        risk_free_rate_annual=float(risk_free_rate_annual),
        arithmetic_risk_free_hurdle=float(hurdle),
        periods_per_year=int(periods_per_year),
        warnings=combined_warnings,
    )
    validate_optimization_result(
        result,
        expected_returns,
        covariance,
        max_weight=max_weight,
        risk_free_rate_annual=risk_free_rate_annual,
        target_return=target_return,
        periods_per_year=periods_per_year,
    )
    return result


def validate_optimization_result(
    result: OptimizationResult,
    expected_returns: pd.Series | Mapping[str, float],
    covariance: pd.DataFrame,
    *,
    max_weight: float = DEFAULT_MAX_WEIGHT,
    risk_free_rate_annual: float = 0.0,
    target_return: float | None = None,
    tolerance: float = RESULT_TOLERANCE,
    periods_per_year: int = TRADING_PERIODS_PER_YEAR,
) -> None:
    """Validate weights, constraints, objectives, and reported risk statistics."""
    mu, sigma, cap, annual, hurdle, _periods = _validated_problem(
        expected_returns,
        covariance,
        max_weight=max_weight,
        risk_free_rate_annual=risk_free_rate_annual,
        periods_per_year=periods_per_year,
    )
    if not result.success:
        raise OptimizationError("Optimisation result is marked unsuccessful.")
    if not isinstance(result.weights, pd.Series):
        raise OptimizationError("Optimisation weights must be a pandas Series.")
    if list(result.weights.index) != list(mu.index):
        raise OptimizationError("Optimisation weights are not aligned to assets.")
    values = result.weights.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise OptimizationError("Optimisation weights must be finite.")
    if (values < -tolerance).any() or (values > cap + tolerance).any():
        raise OptimizationError("Optimisation weights violate allocation bounds.")
    if abs(float(values.sum()) - 1.0) > tolerance:
        raise OptimizationError("Optimisation weights do not sum to one.")
    if not math.isfinite(result.objective_value):
        raise OptimizationError("Optimisation objective must be finite.")

    expected = float(values @ mu.to_numpy(dtype=float))
    variance = float(values @ sigma.to_numpy(dtype=float) @ values)
    if variance < -VARIANCE_TOLERANCE:
        raise OptimizationError("Optimisation result has negative variance.")
    volatility = math.sqrt(max(variance, 0.0))
    sharpe = (
        float((expected - hurdle) / volatility)
        if volatility > 0.0 and math.isfinite(volatility)
        else float("nan")
    )
    if not math.isclose(result.expected_return, expected, abs_tol=tolerance):
        raise OptimizationError("Reported expected return is inconsistent with weights.")
    if not math.isclose(result.volatility, volatility, abs_tol=tolerance):
        raise OptimizationError("Reported volatility is inconsistent with weights.")
    if math.isnan(result.sharpe_ratio) != math.isnan(sharpe):
        raise OptimizationError("Reported Sharpe ratio is inconsistent with weights.")
    if not math.isnan(sharpe) and not math.isclose(
        result.sharpe_ratio, sharpe, abs_tol=tolerance
    ):
        raise OptimizationError("Reported Sharpe ratio is inconsistent with weights.")
    if not math.isclose(result.max_weight, cap, abs_tol=tolerance):
        raise OptimizationError("Reported maximum allocation is inconsistent.")
    if not math.isclose(
        result.risk_free_rate_annual, annual, abs_tol=tolerance
    ):
        raise OptimizationError("Reported risk-free rate is inconsistent.")
    if not math.isclose(
        result.arithmetic_risk_free_hurdle, hurdle, abs_tol=tolerance
    ):
        raise OptimizationError("Reported risk-free hurdle is inconsistent.")
    if int(result.periods_per_year) != int(periods_per_year):
        raise OptimizationError("Reported annualisation frequency is inconsistent.")

    if target_return is not None:
        if not math.isfinite(target_return):
            raise OptimizationError("Target return must be finite.")
        if abs(expected - target_return) > tolerance:
            raise OptimizationError(
                "Optimised portfolio does not satisfy the target-return constraint."
            )


def minimum_variance_portfolio(
    expected_returns: pd.Series | Mapping[str, float],
    covariance: pd.DataFrame,
    *,
    max_weight: float = DEFAULT_MAX_WEIGHT,
    risk_free_rate_annual: float = 0.0,
    periods_per_year: int = TRADING_PERIODS_PER_YEAR,
) -> OptimizationResult:
    """Minimise portfolio variance under long-only, fully-invested constraints."""
    mu, sigma, cap, annual, hurdle, _periods = _validated_problem(
        expected_returns,
        covariance,
        max_weight=max_weight,
        risk_free_rate_annual=risk_free_rate_annual,
        periods_per_year=periods_per_year,
    )
    n_assets = len(mu)
    matrix = sigma.to_numpy(dtype=float)
    initial = np.full(n_assets, 1.0 / n_assets)
    bounds = [(0.0, cap)] * n_assets
    constraints = [_sum_constraint()]
    solution = _run_slsqp(
        lambda weights: _variance_objective(weights, matrix),
        lambda weights: _variance_gradient(weights, matrix),
        initial,
        bounds,
        constraints,
        strategy="minimum-variance",
    )
    return _make_result(
        strategy="minimum_variance",
        solution=solution,
        expected_returns=mu,
        covariance=sigma,
        max_weight=cap,
        risk_free_rate_annual=annual,
        hurdle=hurdle,
        target_return=None,
        periods_per_year=_periods,
    )


def maximum_return_portfolio(
    expected_returns: pd.Series | Mapping[str, float],
    covariance: pd.DataFrame,
    *,
    max_weight: float = DEFAULT_MAX_WEIGHT,
    risk_free_rate_annual: float = 0.0,
    periods_per_year: int = TRADING_PERIODS_PER_YEAR,
) -> OptimizationResult:
    """Maximise the historical arithmetic expected return under allocation caps."""
    mu, sigma, cap, annual, hurdle, _periods = _validated_problem(
        expected_returns,
        covariance,
        max_weight=max_weight,
        risk_free_rate_annual=risk_free_rate_annual,
        periods_per_year=periods_per_year,
    )
    n_assets = len(mu)
    mu_values = mu.to_numpy(dtype=float)
    initial = np.full(n_assets, 1.0 / n_assets)
    bounds = [(0.0, cap)] * n_assets
    constraints = [_sum_constraint()]
    solution = _run_slsqp(
        lambda weights: float(-(weights @ mu_values)),
        lambda weights: -mu_values,
        initial,
        bounds,
        constraints,
        strategy="maximum-return",
    )
    return _make_result(
        strategy="maximum_return",
        solution=solution,
        expected_returns=mu,
        covariance=sigma,
        max_weight=cap,
        risk_free_rate_annual=annual,
        hurdle=hurdle,
        target_return=None,
        periods_per_year=_periods,
    )


def _negative_sharpe(
    weights: np.ndarray,
    expected_returns: np.ndarray,
    covariance: np.ndarray,
    hurdle: float,
) -> float:
    variance = float(weights @ covariance @ weights)
    if variance <= 0.0 or not math.isfinite(variance):
        return 1e12
    return float(-((weights @ expected_returns) - hurdle) / math.sqrt(variance))


def _negative_sharpe_gradient(
    weights: np.ndarray,
    expected_returns: np.ndarray,
    covariance: np.ndarray,
    hurdle: float,
) -> np.ndarray:
    variance = float(weights @ covariance @ weights)
    if variance <= 0.0 or not math.isfinite(variance):
        return np.zeros_like(weights, dtype=float)
    volatility = math.sqrt(variance)
    excess = float(weights @ expected_returns - hurdle)
    return -(expected_returns / volatility) + excess * (covariance @ weights) / (
        volatility**3
    )


def _project_capped_simplex(
    values: np.ndarray, max_weight: float, *, total: float = 1.0
) -> np.ndarray:
    """Project arbitrary values onto the capped simplex by bisection."""
    array = np.asarray(values, dtype=float)
    if not np.isfinite(array).all():
        raise OptimizationError("Random portfolio values must be finite.")
    lower = float(array.min() - max_weight)
    upper = float(array.max())
    projected = np.clip(array - upper, 0.0, max_weight)
    for _ in range(100):
        middle = (lower + upper) / 2.0
        projected = np.clip(array - middle, 0.0, max_weight)
        if abs(float(projected.sum()) - total) <= 1e-12:
            break
        if float(projected.sum()) > total:
            lower = middle
        else:
            upper = middle
    return _repair_weights(projected, max_weight)


def _multi_start_weights(
    expected_returns: np.ndarray, covariance: np.ndarray, max_weight: float
) -> list[np.ndarray]:
    """Return deterministic feasible starts for maximum-Sharpe optimisation."""
    n_assets = len(expected_returns)
    equal = np.full(n_assets, 1.0 / n_assets)
    highest = _extreme_return_weights(expected_returns, max_weight, highest=True)
    lowest = _extreme_return_weights(expected_returns, max_weight, highest=False)
    diagonal = np.diag(covariance).astype(float)
    inverse_volatility = np.zeros(n_assets, dtype=float)
    positive = diagonal > 0.0
    if positive.any():
        inverse_volatility[positive] = 1.0 / np.sqrt(diagonal[positive])
    if float(inverse_volatility.sum()) <= 0.0:
        inverse_volatility = equal.copy()
    inverse_volatility = _project_capped_simplex(inverse_volatility, max_weight)
    starts = [equal, highest, lowest, inverse_volatility]
    generator = np.random.default_rng(DEFAULT_RANDOM_SEED)
    for _ in range(4):
        raw = generator.dirichlet(np.ones(n_assets))
        starts.append(_project_capped_simplex(raw, max_weight))
    return starts


def maximum_sharpe_portfolio(
    expected_returns: pd.Series | Mapping[str, float],
    covariance: pd.DataFrame,
    *,
    max_weight: float = DEFAULT_MAX_WEIGHT,
    risk_free_rate_annual: float = 0.0,
    periods_per_year: int = TRADING_PERIODS_PER_YEAR,
) -> OptimizationResult:
    """Maximise the model Sharpe ratio using deterministic multi-start SLSQP."""
    mu, sigma, cap, annual, hurdle, _periods = _validated_problem(
        expected_returns,
        covariance,
        max_weight=max_weight,
        risk_free_rate_annual=risk_free_rate_annual,
        periods_per_year=periods_per_year,
    )
    matrix = sigma.to_numpy(dtype=float)
    mu_values = mu.to_numpy(dtype=float)
    if float(np.max(np.diag(matrix))) <= COVARIANCE_TOLERANCE:
        raise OptimizationError(
            "Maximum-Sharpe optimisation is undefined because every asset has zero "
            "variance."
        )

    bounds = [(0.0, cap)] * len(mu)
    constraints = [_sum_constraint()]
    failures: list[str] = []
    best: OptimizationResult | None = None
    for initial in _multi_start_weights(mu_values, matrix, cap):
        try:
            solution = _run_slsqp(
                lambda weights: _negative_sharpe(
                    weights, mu_values, matrix, hurdle
                ),
                lambda weights: _negative_sharpe_gradient(
                    weights, mu_values, matrix, hurdle
                ),
                initial,
                bounds,
                constraints,
                strategy="maximum-Sharpe",
            )
            candidate = _make_result(
                strategy="maximum_sharpe",
                solution=solution,
                expected_returns=mu,
                covariance=sigma,
                max_weight=cap,
                risk_free_rate_annual=annual,
                hurdle=hurdle,
                target_return=None,
                periods_per_year=_periods,
            )
        except OptimizationError as exc:
            failures.append(str(exc))
            continue
        if not math.isfinite(candidate.sharpe_ratio):
            failures.append("Maximum-Sharpe candidate had undefined volatility.")
            continue
        if best is None or candidate.objective_value < best.objective_value - 1e-12:
            best = candidate
    if best is None:
        details = "; ".join(failures[:3]) if failures else "all starts failed"
        raise OptimizationSolverError(
            "Maximum-Sharpe optimisation did not produce a valid result: "
            f"{details}"
        )
    return best


def target_return_portfolio(
    expected_returns: pd.Series | Mapping[str, float],
    covariance: pd.DataFrame,
    target_return: float,
    *,
    max_weight: float = DEFAULT_MAX_WEIGHT,
    risk_free_rate_annual: float = 0.0,
    periods_per_year: int = TRADING_PERIODS_PER_YEAR,
    initial_weights: pd.Series | np.ndarray | Sequence[float] | None = None,
) -> OptimizationResult:
    """Minimise variance subject to a target historical expected return.

    ``initial_weights`` is an optional feasible warm start. It is validated and
    never silently replaced when invalid.
    """
    mu, sigma, cap, annual, hurdle, _periods = _validated_problem(
        expected_returns,
        covariance,
        max_weight=max_weight,
        risk_free_rate_annual=risk_free_rate_annual,
        periods_per_year=periods_per_year,
    )
    try:
        target = float(target_return)
    except (TypeError, ValueError) as exc:
        raise OptimizationConstraintError("target_return must be finite.") from exc
    if not math.isfinite(target):
        raise OptimizationConstraintError("target_return must be finite.")

    minimum, maximum = feasible_return_bounds(mu, max_weight=cap)
    if target < minimum - CONSTRAINT_TOLERANCE or target > maximum + CONSTRAINT_TOLERANCE:
        raise OptimizationConstraintError(
            f"Target return {target:.6f} is infeasible under the allocation "
            f"constraints; feasible range is [{minimum:.6f}, {maximum:.6f}]."
        )
    target = min(max(target, minimum), maximum)

    mu_values = mu.to_numpy(dtype=float)
    matrix = sigma.to_numpy(dtype=float)
    span = maximum - minimum
    if span <= CONSTRAINT_TOLERANCE:
        initial = _extreme_return_weights(mu_values, cap, highest=True)
    else:
        highest = _extreme_return_weights(mu_values, cap, highest=True)
        lowest = _extreme_return_weights(mu_values, cap, highest=False)
        alpha = (maximum - target) / span
        initial = (1.0 - alpha) * highest + alpha * lowest
    initial = _repair_weights(initial, cap)

    provided_initial: np.ndarray | None = None
    if initial_weights is not None:
        try:
            if isinstance(initial_weights, pd.Series):
                validated_initial = validate_weights(initial_weights, mu.index)
            elif isinstance(initial_weights, np.ndarray) or (
                isinstance(initial_weights, Sequence)
                and not isinstance(initial_weights, (str, bytes))
            ):
                validated_initial = validate_weights(list(initial_weights), mu.index)
            else:
                raise OptimizationConstraintError(
                    "initial_weights must be a labelled Series or sequence."
                )
        except WeightValidationError as exc:
            raise OptimizationConstraintError(
                f"initial_weights is invalid: {exc}"
            ) from exc
        provided_values = validated_initial.to_numpy(dtype=float)
        if (provided_values > cap + SOLVER_TOLERANCE).any():
            raise OptimizationConstraintError(
                "initial_weights violates the maximum-allocation constraint."
            )
        provided_initial = _repair_weights(
            np.clip(provided_values, 0.0, cap),
            cap,
            tolerance=SOLVER_TOLERANCE,
        )

    bounds = [(0.0, cap)] * len(mu)
    constraints = [
        _sum_constraint(),
        {
            "type": "eq",
            "fun": lambda weights: float(weights @ mu_values - target),
            "jac": lambda weights: mu_values,
        },
    ]
    starts = [provided_initial, initial] if provided_initial is not None else [initial]
    if span > CONSTRAINT_TOLERANCE:
        starts.extend(
            [
                _extreme_return_weights(mu_values, cap, highest=True),
                _extreme_return_weights(mu_values, cap, highest=False),
            ]
        )
    failures: list[str] = []
    for start in starts:
        try:
            solution = _run_slsqp(
                lambda weights: _variance_objective(weights, matrix),
                lambda weights: _variance_gradient(weights, matrix),
                start,
                bounds,
                constraints,
                strategy="target-return",
            )
            result = _make_result(
                strategy="target_return",
                solution=solution,
                expected_returns=mu,
                covariance=sigma,
                max_weight=cap,
                risk_free_rate_annual=annual,
                hurdle=hurdle,
                target_return=target,
                periods_per_year=_periods,
            )
            return result
        except OptimizationError as exc:
            failures.append(str(exc))
    details = "; ".join(failures[:3]) if failures else "all starts failed"
    raise OptimizationSolverError(
        f"Target-return optimisation did not produce a valid result: {details}"
    )


def efficient_frontier(
    expected_returns: pd.Series | Mapping[str, float],
    covariance: pd.DataFrame,
    *,
    n_points: int = DEFAULT_FRONTIER_POINTS,
    max_weight: float = DEFAULT_MAX_WEIGHT,
    risk_free_rate_annual: float = 0.0,
    periods_per_year: int = TRADING_PERIODS_PER_YEAR,
) -> EfficientFrontierResult:
    """Generate a target-return minimum-variance efficient frontier.

    Points run from the global minimum-variance expected return to the maximum
    feasible expected return. Failed solver points are excluded, never replaced or
    smoothed. The frontier is complete only when every requested point succeeded and
    remained distinct.
    """
    if not isinstance(n_points, int) or isinstance(n_points, bool):
        raise OptimizationError("n_points must be an integer.")
    if n_points < 1 or n_points > MAX_FRONTIER_POINTS:
        raise OptimizationError(
            f"n_points must be between 1 and {MAX_FRONTIER_POINTS}."
        )
    mu, sigma, cap, annual, hurdle, _periods = _validated_problem(
        expected_returns,
        covariance,
        max_weight=max_weight,
        risk_free_rate_annual=risk_free_rate_annual,
        periods_per_year=periods_per_year,
    )
    minimum_result = minimum_variance_portfolio(
        mu,
        sigma,
        max_weight=cap,
        risk_free_rate_annual=annual,
        periods_per_year=periods_per_year,
    )
    maximum_result = maximum_return_portfolio(
        mu,
        sigma,
        max_weight=cap,
        risk_free_rate_annual=annual,
        periods_per_year=periods_per_year,
    )
    minimum_target = minimum_result.expected_return
    maximum_target = maximum_result.expected_return
    warnings: list[str] = []

    if maximum_target < minimum_target - CONSTRAINT_TOLERANCE:
        raise OptimizationError(
            "Maximum feasible return is below the minimum-variance return."
        )
    if abs(maximum_target - minimum_target) <= CONSTRAINT_TOLERANCE:
        row = pd.DataFrame(
            [
                {
                    "target_return": minimum_target,
                    "expected_return": minimum_result.expected_return,
                    "volatility": minimum_result.volatility,
                    "sharpe_ratio": minimum_result.sharpe_ratio,
                }
            ]
        )
        weights = pd.DataFrame(
            [minimum_result.weights.to_numpy(dtype=float)],
            columns=minimum_result.weights.index,
        )
        warnings.append(
            "Expected returns are effectively constant; the frontier collapses to a "
            "single achievable return point."
        )
        return EfficientFrontierResult(
            points=row,
            weights=weights,
            requested_points=n_points,
            complete=n_points == 1,
            warnings=tuple(warnings),
            minimum_variance=minimum_result,
            maximum_return=maximum_target,
            risk_free_rate_annual=annual,
            max_weight=cap,
        )

    targets = np.linspace(minimum_target, maximum_target, n_points)
    highest = _extreme_return_weights(
        mu.to_numpy(dtype=float), cap, highest=True
    )
    previous: np.ndarray | None = minimum_result.weights.to_numpy(dtype=float)
    rows: list[dict[str, float]] = []
    weight_rows: list[np.ndarray] = []
    failures = 0

    for position, raw_target in enumerate(targets):
        target = float(raw_target)
        if position == 0:
            result = minimum_result
        elif position == len(targets) - 1:
            result = maximum_result
        else:
            if previous is None:
                alpha = (target - minimum_target) / (
                    maximum_target - minimum_target
                )
                initial = (1.0 - alpha) * minimum_result.weights.to_numpy(
                    dtype=float
                ) + alpha * highest
            else:
                previous_return = float(previous @ mu.to_numpy(dtype=float))
                if target > previous_return + CONSTRAINT_TOLERANCE:
                    alpha = (target - previous_return) / (
                        maximum_target - previous_return
                    )
                    alpha = min(max(alpha, 0.0), 1.0)
                    initial = (1.0 - alpha) * previous + alpha * highest
                else:
                    initial = previous
            try:
                result = target_return_portfolio(
                    mu,
                    sigma,
                    target,
                    max_weight=cap,
                    risk_free_rate_annual=annual,
                    periods_per_year=periods_per_year,
                    initial_weights=initial,
                )
            except OptimizationError as exc:
                failures += 1
                warnings.append(
                    f"Frontier point at target {target:.6f} was excluded: {exc}"
                )
                continue
        if not math.isfinite(result.expected_return) or not math.isfinite(
            result.volatility
        ):
            failures += 1
            warnings.append(
                f"Frontier point at target {target:.6f} had non-finite metrics."
            )
            continue
        if rows:
            last = rows[-1]
            if (
                abs(result.expected_return - last["expected_return"])
                <= CONSTRAINT_TOLERANCE
                and abs(result.volatility - last["volatility"])
                <= CONSTRAINT_TOLERANCE
            ):
                warnings.append(
                    f"Duplicate frontier point at target {target:.6f} was omitted."
                )
                continue
        rows.append(
            {
                "target_return": float(result.target_return)
                if result.target_return is not None
                else target,
                "expected_return": result.expected_return,
                "volatility": result.volatility,
                "sharpe_ratio": result.sharpe_ratio,
            }
        )
        weight_rows.append(result.weights.to_numpy(dtype=float))
        previous = result.weights.to_numpy(dtype=float)

    if not rows:
        raise OptimizationSolverError(
            "Efficient frontier generation did not produce any valid points."
        )
    points = pd.DataFrame(rows)
    order = np.argsort(points["expected_return"].to_numpy(dtype=float), kind="stable")
    points = points.iloc[order].reset_index(drop=True)
    weights = pd.DataFrame(
        [weight_rows[index] for index in order],
        columns=minimum_result.weights.index,
    )
    complete = len(points) == n_points and failures == 0
    if not complete:
        warnings.append(
            "The efficient frontier is incomplete; only successfully solved, "
            "distinct points are displayed."
        )
    return EfficientFrontierResult(
        points=points,
        weights=weights,
        requested_points=n_points,
        complete=complete,
        warnings=tuple(warnings),
        minimum_variance=minimum_result,
        maximum_return=maximum_target,
        risk_free_rate_annual=annual,
        max_weight=cap,
    )


def generate_random_portfolios(
    expected_returns: pd.Series | Mapping[str, float],
    covariance: pd.DataFrame,
    *,
    n_portfolios: int = DEFAULT_RANDOM_PORTFOLIOS,
    max_weight: float = DEFAULT_MAX_WEIGHT,
    risk_free_rate_annual: float = 0.0,
    random_seed: int = DEFAULT_RANDOM_SEED,
    periods_per_year: int = TRADING_PERIODS_PER_YEAR,
) -> RandomPortfolioSet:
    """Generate reproducible feasible random portfolios for frontier context."""
    if not isinstance(n_portfolios, int) or isinstance(n_portfolios, bool):
        raise OptimizationError("n_portfolios must be an integer.")
    if n_portfolios < 1 or n_portfolios > MAX_RANDOM_PORTFOLIOS:
        raise OptimizationError(
            f"n_portfolios must be between 1 and {MAX_RANDOM_PORTFOLIOS}."
        )
    if not isinstance(random_seed, int) or isinstance(random_seed, bool):
        raise OptimizationError("random_seed must be an integer.")
    mu, sigma, cap, annual, hurdle, _periods = _validated_problem(
        expected_returns,
        covariance,
        max_weight=max_weight,
        risk_free_rate_annual=risk_free_rate_annual,
        periods_per_year=periods_per_year,
    )
    generator = np.random.default_rng(random_seed)
    raw = generator.dirichlet(np.ones(len(mu)), size=n_portfolios)
    weights = np.vstack(
        [_project_capped_simplex(row, cap) for row in raw]
    )
    if (
        (weights < -WEIGHT_TOLERANCE).any()
        or (weights > cap + WEIGHT_TOLERANCE).any()
        or not np.allclose(weights.sum(axis=1), 1.0, atol=CONSTRAINT_TOLERANCE)
    ):
        raise OptimizationError("Random portfolio generation produced infeasible weights.")

    mu_values = mu.to_numpy(dtype=float)
    matrix = sigma.to_numpy(dtype=float)
    expected = weights @ mu_values
    variance = np.einsum("ij,jk,ik->i", weights, matrix, weights)
    variance = np.clip(variance, 0.0, None)
    volatility = np.sqrt(variance)
    sharpe = np.full(n_portfolios, np.nan)
    positive = volatility > 0.0
    sharpe[positive] = (expected[positive] - hurdle) / volatility[positive]
    metrics = pd.DataFrame(
        {
            "expected_return": expected,
            "volatility": volatility,
            "sharpe_ratio": sharpe,
        }
    )
    weight_frame = pd.DataFrame(
        weights,
        columns=pd.Index(mu.index, name="asset"),
    )
    return RandomPortfolioSet(
        weights=weight_frame,
        metrics=metrics,
        n_portfolios=n_portfolios,
        random_seed=random_seed,
        max_weight=cap,
        warnings=(RESULT_WARNING,),
    )


def compare_portfolio_allocations(
    asset_returns: pd.DataFrame,
    allocations: Mapping[str, pd.Series | Mapping[str, float] | Sequence[float]],
    *,
    risk_free_rate_annual: float = 0.0,
    max_weight: float | None = None,
    periods_per_year: int = TRADING_PERIODS_PER_YEAR,
) -> pd.DataFrame:
    """Compare model and historical statistics for labelled allocations."""
    frame = _validated_asset_returns(asset_returns)
    if len(frame) < 2:
        raise OptimizationError(
            "Portfolio comparison requires at least two return observations."
        )
    annual, _daily, hurdle = _validated_risk_free_rate(
        risk_free_rate_annual, periods_per_year
    )
    if max_weight is not None:
        cap = _validated_max_weight(max_weight, frame.shape[1])
    else:
        cap = None
    mu, sigma = estimate_moments(frame, periods_per_year=periods_per_year)
    matrix = sigma.to_numpy(dtype=float)
    mu_values = mu.to_numpy(dtype=float)

    rows: list[dict[str, object]] = []
    index: list[str] = []
    for name, allocation in allocations.items():
        index.append(str(name))
        try:
            weights = validate_weights(allocation, frame.columns)
        except WeightValidationError as exc:
            rows.append(
                {
                    "expected_return": float("nan"),
                    "volatility": float("nan"),
                    "sharpe_ratio": float("nan"),
                    "cagr": float("nan"),
                    "max_drawdown": float("nan"),
                    "largest_weight": float("nan"),
                    "effective_holdings": float("nan"),
                    "feasible": False,
                    "status": f"Invalid allocation: {exc}",
                }
            )
            continue

        values = weights.to_numpy(dtype=float)
        expected = float(values @ mu_values)
        variance = float(values @ matrix @ values)
        volatility = math.sqrt(max(variance, 0.0))
        sharpe = (
            float((expected - hurdle) / volatility) if volatility > 0.0 else float("nan")
        )
        try:
            daily_returns = portfolio_daily_returns(frame, weights)
            wealth = portfolio_wealth(daily_returns)
            summary = portfolio_performance_summary(
                daily_returns,
                wealth=wealth,
                risk_free_rate_annual=annual,
                periods_per_year=periods_per_year,
            )
            cagr_value = float(summary["cagr"])
            drawdown = float(summary["max_drawdown"])
        except MetricError:
            cagr_value = float("nan")
            drawdown = float("nan")
        concentration = allocation_concentration(weights)
        feasible = cap is None or float(values.max()) <= cap + CONSTRAINT_TOLERANCE
        status = (
            "Feasible"
            if feasible
            else "Outside optimisation constraints"
        )
        rows.append(
            {
                "expected_return": expected,
                "volatility": volatility,
                "sharpe_ratio": sharpe,
                "cagr": cagr_value,
                "max_drawdown": drawdown,
                "largest_weight": float(values.max()),
                "effective_holdings": float(concentration["effective_holdings"]),
                "feasible": feasible,
                "status": status,
            }
        )
    result = pd.DataFrame(
        rows,
        index=pd.Index(index, name="portfolio"),
        columns=[
            "expected_return",
            "volatility",
            "sharpe_ratio",
            "cagr",
            "max_drawdown",
            "largest_weight",
            "effective_holdings",
            "feasible",
            "status",
        ],
    )
    return result
