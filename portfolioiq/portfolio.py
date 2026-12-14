"""Portfolio construction, performance, and risk analytics for PortfolioIQ.

Conventions
-----------
- Weights are long-only, finite, in ``[0, 1]``, and sum to ``1.0`` within
  ``WEIGHT_TOLERANCE``. Invalid allocations are rejected, never normalised.
- Weights are aligned to asset returns by **label**, never by positional order.
- Portfolio daily return is ``sum(w_i * r_i,t)`` with constant target weights and
  **daily rebalancing**. This excludes transaction costs, taxes, and slippage.
- Wealth starts at ``initial_wealth`` (100 by default) on the first price
  observation and compounds by ``W(t) = W(t-1) * (1 + r_p(t))``.
- Risk contributions use the **annualised sample covariance matrix**.
- Drawdowns are negative (or zero). Undefined metrics are represented as ``NaN``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from portfolioiq.metrics import (
    DEFAULT_INITIAL_WEALTH,
    TRADING_PERIODS_PER_YEAR,
    InsufficientDataError,
    InvalidInputError,
    MetricError,
    annualised_sharpe,
    annualised_volatility,
    cagr,
    correlation_matrix,
    covariance_matrix,
    max_drawdown,
    simple_returns,
)

WEIGHT_TOLERANCE = 1e-9
TARGET_WEIGHT_SUM = 1.0
RISK_CONTRIBUTION_COLUMNS: tuple[str, ...] = (
    "weight",
    "annualised_volatility",
    "marginal_risk_contribution",
    "component_risk_contribution",
    "percent_risk_contribution",
)
PERFORMANCE_COLUMNS: tuple[str, ...] = (
    "total_return",
    "cagr",
    "annualised_volatility",
    "annualised_sharpe",
    "max_drawdown",
    "arithmetic_annualised_return",
    "return_observations",
    "start_date",
    "end_date",
)


class PortfolioError(ValueError):
    """Base error for invalid portfolio inputs."""


class WeightValidationError(PortfolioError):
    """Raised when an allocation violates the long-only, sum-to-one contract."""


def _validated_asset_names(asset_names: Sequence[str]) -> list[str]:
    """Validate and return a list of unique, non-empty asset identifiers."""
    if isinstance(asset_names, (str, bytes)):
        raise WeightValidationError("asset_names must be a sequence of identifiers, not a string.")
    names = list(asset_names)
    if not names:
        raise WeightValidationError("At least one asset is required.")
    if any(not isinstance(name, str) or not name.strip() for name in names):
        raise WeightValidationError("Asset identifiers must be non-empty strings.")
    if len(names) != len(set(names)):
        duplicates = sorted({name for name in names if names.count(name) > 1})
        raise WeightValidationError(f"Duplicate asset identifiers: {duplicates}.")
    return names


def equal_weights(asset_names: Sequence[str]) -> pd.Series:
    """Return equal weights for the supplied assets, summing to one."""
    names = _validated_asset_names(asset_names)
    weight = TARGET_WEIGHT_SUM / len(names)
    return pd.Series(weight, index=pd.Index(names, name="asset"), dtype="float64")


def validate_weights(
    weights: pd.Series | Mapping[str, float] | Sequence[float],
    asset_names: Sequence[str] | None = None,
    *,
    tolerance: float = WEIGHT_TOLERANCE,
) -> pd.Series:
    """Validate long-only weights and align them to ``asset_names``.

    Accepts an explicit mapping, a labelled Series, or a positional sequence
    (in which case ``asset_names`` is required). Missing, duplicate, unknown,
    negative, non-finite, out-of-range, or non-summing weights are rejected.
    Zero weights are permitted. The caller's object is never mutated.
    """
    if not math.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError("tolerance must be a finite, non-negative number.")

    if isinstance(weights, Mapping):
        if asset_names is None:
            names = _validated_asset_names(list(weights.keys()))
        else:
            names = _validated_asset_names(asset_names)
        unknown = [key for key in weights if key not in names]
        missing = [name for name in names if name not in weights]
        if unknown:
            raise WeightValidationError(f"Unknown asset identifiers: {unknown}.")
        if missing:
            raise WeightValidationError(f"Missing weights for assets: {missing}.")
        series = pd.Series({name: weights[name] for name in names}, dtype="object")
    elif isinstance(weights, pd.Series):
        if not weights.index.is_unique:
            duplicates = sorted(
                {str(name) for name in weights.index[weights.index.duplicated()]}
            )
            raise WeightValidationError(f"Duplicate weight labels: {duplicates}.")
        if asset_names is None:
            names = _validated_asset_names(list(weights.index))
        else:
            names = _validated_asset_names(asset_names)
        unknown = [name for name in weights.index if name not in names]
        missing = [name for name in names if name not in weights.index]
        if unknown:
            raise WeightValidationError(f"Unknown asset identifiers: {unknown}.")
        if missing:
            raise WeightValidationError(f"Missing weights for assets: {missing}.")
        series = weights.reindex(names)
    elif isinstance(weights, Sequence) and not isinstance(weights, (str, bytes)):
        if asset_names is None:
            raise WeightValidationError(
                "asset_names is required when weights are provided as a sequence."
            )
        names = _validated_asset_names(asset_names)
        if len(weights) != len(names):
            raise WeightValidationError(
                f"Expected {len(names)} weights but received {len(weights)}."
            )
        series = pd.Series(list(weights), index=names, dtype="object")
    else:
        raise WeightValidationError(
            "Weights must be a mapping, a labelled Series, or a sequence."
        )

    try:
        numeric = pd.to_numeric(series, errors="raise").astype("float64")
    except (TypeError, ValueError) as exc:
        raise WeightValidationError("Weights must be finite numeric values.") from exc

    values = numeric.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise WeightValidationError("Weights must be finite numeric values.")
    if (values < 0.0).any():
        raise WeightValidationError("Weights must be non-negative (long-only).")
    if (values > TARGET_WEIGHT_SUM).any():
        raise WeightValidationError("No single weight may exceed 1.0 (no leverage).")
    total = float(values.sum())
    if abs(total - TARGET_WEIGHT_SUM) > tolerance:
        raise WeightValidationError(
            f"Weights must sum to {TARGET_WEIGHT_SUM:.0f} (received {total:.10f})."
        )
    return pd.Series(values, index=pd.Index(names, name="asset"), dtype="float64")


def _validated_returns(
    returns: pd.Series | Sequence[float],
    *,
    min_observations: int,
) -> pd.Series:
    """Return a finite float Series of periodic returns."""
    if isinstance(returns, pd.Series):
        series = returns
    else:
        series = pd.Series(list(returns), dtype="float64")
    if len(series) < min_observations:
        raise InsufficientDataError(
            f"Returns require at least {min_observations} observations; "
            f"received {len(series)}."
        )
    numeric = pd.to_numeric(series, errors="coerce").astype("float64")
    if not np.isfinite(numeric.to_numpy(dtype=float)).all():
        raise InvalidInputError("Return series contains missing or non-finite values.")
    return numeric


def portfolio_daily_returns(
    asset_returns: pd.DataFrame,
    weights: pd.Series | Mapping[str, float] | Sequence[float],
) -> pd.Series:
    """Calculate daily-rebalanced portfolio returns from aligned asset returns."""
    if not isinstance(asset_returns, pd.DataFrame):
        raise InvalidInputError("asset_returns must be a pandas DataFrame.")
    if asset_returns.shape[1] == 0 or asset_returns.shape[0] == 0:
        raise InsufficientDataError("At least one asset return observation is required.")
    if not asset_returns.columns.is_unique:
        raise InvalidInputError("Asset return column names must be unique.")

    frame = asset_returns.apply(pd.to_numeric, errors="coerce").astype("float64")
    if not np.isfinite(frame.to_numpy(dtype=float)).all():
        raise InvalidInputError("Asset returns contain missing or non-finite values.")

    validated = validate_weights(weights, frame.columns)
    returns = frame.mul(validated, axis=1).sum(axis=1)
    return returns.rename("portfolio")


def portfolio_wealth(
    portfolio_returns: pd.Series | Sequence[float],
    *,
    initial_wealth: float = DEFAULT_INITIAL_WEALTH,
    baseline_date: object | None = None,
) -> pd.Series:
    """Compound portfolio returns into a wealth index that includes the baseline.

    The baseline observation (initial wealth) is placed at ``baseline_date`` when
    supplied; otherwise it is inferred immediately before the first return date.
    """
    if not math.isfinite(initial_wealth) or initial_wealth <= 0.0:
        raise InvalidInputError("initial_wealth must be positive and finite.")
    returns = _validated_returns(portfolio_returns, min_observations=1)
    values = returns.to_numpy(dtype=float)
    if (values <= -1.0).any():
        raise InvalidInputError("Portfolio returns must be greater than -100%.")

    if baseline_date is None:
        if isinstance(returns.index, pd.DatetimeIndex):
            if len(returns.index) >= 2:
                step = returns.index[1] - returns.index[0]
            else:
                step = pd.Timedelta(days=1)
            baseline = returns.index[0] - step
        else:
            try:
                baseline = returns.index[0] - 1
            except TypeError:
                baseline = -1
    else:
        baseline = baseline_date
        if isinstance(returns.index, pd.DatetimeIndex):
            baseline = pd.Timestamp(baseline)

    index = pd.Index([baseline, *list(returns.index)], name=returns.index.name)
    wealth = np.empty(len(values) + 1, dtype=float)
    wealth[0] = float(initial_wealth)
    wealth[1:] = float(initial_wealth) * np.cumprod(1.0 + values)
    return pd.Series(wealth, index=index, name="wealth")


def _validated_covariance(covariance: pd.DataFrame) -> pd.DataFrame:
    """Validate a square, symmetric, finite covariance matrix with matching labels."""
    if not isinstance(covariance, pd.DataFrame):
        raise InvalidInputError("covariance must be a pandas DataFrame.")
    if covariance.shape[0] == 0 or covariance.shape[0] != covariance.shape[1]:
        raise InvalidInputError("covariance must be a non-empty square matrix.")
    if not covariance.index.is_unique or not covariance.columns.is_unique:
        raise InvalidInputError("Covariance labels must be unique.")
    if list(covariance.index) != list(covariance.columns):
        raise InvalidInputError("Covariance index and columns must match exactly.")

    numeric = covariance.apply(pd.to_numeric, errors="coerce").astype("float64")
    values = numeric.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise InvalidInputError("Covariance contains missing or non-finite values.")
    if not np.allclose(values, values.T, rtol=1e-8, atol=1e-12):
        raise InvalidInputError("Covariance matrix must be symmetric.")
    return numeric


def portfolio_variance_from_covariance(
    weights: pd.Series | Mapping[str, float] | Sequence[float],
    covariance: pd.DataFrame,
) -> float:
    """Return ``wᵀ Σ w`` using label-aligned annualised covariance."""
    matrix = _validated_covariance(covariance)
    validated = validate_weights(weights, matrix.index)
    weight_array = validated.to_numpy(dtype=float)
    variance = float(weight_array @ matrix.to_numpy(dtype=float) @ weight_array)
    if variance < 0.0 and variance > -1e-12:
        variance = 0.0
    if variance < 0.0 or not math.isfinite(variance):
        raise InvalidInputError("Covariance produced an invalid negative variance.")
    return variance


def portfolio_volatility_from_covariance(
    weights: pd.Series | Mapping[str, float] | Sequence[float],
    covariance: pd.DataFrame,
) -> float:
    """Return ``sqrt(wᵀ Σ w)`` using label-aligned annualised covariance."""
    return math.sqrt(portfolio_variance_from_covariance(weights, covariance))


def asset_risk_contributions(
    weights: pd.Series | Mapping[str, float] | Sequence[float],
    covariance: pd.DataFrame,
) -> pd.DataFrame:
    """Return marginal, component, and percentage risk contributions per asset.

    ``MRC = Σw / σ_p``, ``CRC_i = w_i * MRC_i`` and ``PRC_i = CRC_i / σ_p``.
    Component contributions sum to portfolio volatility, and percentage
    contributions sum to one. Negative contributions are preserved. A
    zero-volatility portfolio yields ``NaN`` contributions.
    """
    matrix = _validated_covariance(covariance)
    validated = validate_weights(weights, matrix.index)
    weight_array = validated.to_numpy(dtype=float)
    covariance_array = matrix.to_numpy(dtype=float)

    variance = float(weight_array @ covariance_array @ weight_array)
    if variance < 0.0 and variance > -1e-12:
        variance = 0.0
    if variance < 0.0 or not math.isfinite(variance):
        raise InvalidInputError("Covariance produced an invalid negative variance.")

    asset_volatility = np.sqrt(np.clip(np.diag(covariance_array), 0.0, None))
    if variance <= 0.0:
        portfolio_volatility = 0.0
        marginal = np.full(len(weight_array), np.nan)
        component = np.full(len(weight_array), np.nan)
        percentage = np.full(len(weight_array), np.nan)
    else:
        portfolio_volatility = math.sqrt(variance)
        marginal = (covariance_array @ weight_array) / portfolio_volatility
        component = weight_array * marginal
        percentage = component / portfolio_volatility

    return pd.DataFrame(
        {
            "weight": weight_array,
            "annualised_volatility": asset_volatility,
            "marginal_risk_contribution": marginal,
            "component_risk_contribution": component,
            "percent_risk_contribution": percentage,
        },
        index=pd.Index(matrix.index, name="asset"),
    )


def diversification_ratio(
    weights: pd.Series | Mapping[str, float] | Sequence[float],
    covariance: pd.DataFrame,
) -> float:
    """Weighted average asset volatility divided by portfolio volatility.

    Returns ``NaN`` for zero-volatility portfolios because the ratio is undefined.
    """
    matrix = _validated_covariance(covariance)
    validated = validate_weights(weights, matrix.index)
    weight_array = validated.to_numpy(dtype=float)
    asset_volatility = np.sqrt(np.clip(np.diag(matrix.to_numpy(dtype=float)), 0.0, None))
    weighted_average = float(np.sum(weight_array * asset_volatility))
    portfolio_volatility = portfolio_volatility_from_covariance(validated, matrix)
    if portfolio_volatility <= 0.0 or not math.isfinite(portfolio_volatility):
        return float("nan")
    return weighted_average / portfolio_volatility


def _validated_unlabelled_weights(
    weights: pd.Series | Mapping[str, float] | Sequence[float],
) -> pd.Series:
    """Validate weights that do not need to be tied to a covariance matrix."""
    if isinstance(weights, Sequence) and not isinstance(weights, (str, bytes, pd.Series)):
        names = [f"asset_{index + 1}" for index in range(len(weights))]
        weights = pd.Series(list(weights), index=names, dtype="object")
    return validate_weights(weights)


def herfindahl_hirschman_index(
    weights: pd.Series | Mapping[str, float] | Sequence[float],
) -> float:
    """Return the Herfindahl-Hirschman index ``sum(w_i²)`` for validated weights."""
    validated = _validated_unlabelled_weights(weights)
    return float(np.sum(validated.to_numpy(dtype=float) ** 2))


def effective_number_of_holdings(
    weights: pd.Series | Mapping[str, float] | Sequence[float],
) -> float:
    """Return ``1 / HHI`` effective holdings for validated weights."""
    return 1.0 / herfindahl_hirschman_index(weights)


def allocation_concentration(
    weights: pd.Series | Mapping[str, float] | Sequence[float],
) -> pd.Series:
    """Return HHI and effective holdings as a labelled Series."""
    hhi = herfindahl_hirschman_index(weights)
    return pd.Series(
        {"hhi": hhi, "effective_holdings": 1.0 / hhi},
        name="concentration",
        dtype="float64",
    )


def portfolio_performance_summary(
    portfolio_returns: pd.Series | Sequence[float],
    *,
    wealth: pd.Series | None = None,
    risk_free_rate_annual: float = 0.0,
    periods_per_year: int = TRADING_PERIODS_PER_YEAR,
) -> pd.Series:
    """Summarise portfolio performance from its own returns and wealth path.

    Metrics are calculated from portfolio-level data, never as weighted averages
    of individual asset metrics. ``arithmetic_annualised_return`` is a historical
    arithmetic estimate (``mean(daily returns) * 252``), not a forecast and not CAGR.
    """
    if periods_per_year <= 0:
        raise InvalidInputError("periods_per_year must be a positive integer.")
    returns = _validated_returns(portfolio_returns, min_observations=1)
    if wealth is None:
        wealth_series = portfolio_wealth(returns)
    else:
        if not isinstance(wealth, pd.Series):
            raise InvalidInputError("wealth must be a pandas Series.")
        wealth_series = pd.to_numeric(wealth, errors="coerce").astype("float64")
        if len(wealth_series) < 2:
            raise InsufficientDataError("Wealth requires at least two observations.")
        if not np.isfinite(wealth_series.to_numpy(dtype=float)).all():
            raise InvalidInputError("Wealth contains missing or non-finite values.")
        if (wealth_series.to_numpy(dtype=float) <= 0.0).any():
            raise InvalidInputError("Wealth must be strictly positive.")

    total = float(wealth_series.iloc[-1] / wealth_series.iloc[0] - 1.0)
    try:
        cagr_value = cagr(wealth_series)
    except MetricError:
        cagr_value = float("nan")
    try:
        volatility = annualised_volatility(returns, periods_per_year=periods_per_year)
    except InsufficientDataError:
        volatility = float("nan")
    try:
        sharpe = annualised_sharpe(
            returns,
            risk_free_rate_annual=risk_free_rate_annual,
            periods_per_year=periods_per_year,
        )
    except InsufficientDataError:
        sharpe = float("nan")
    arithmetic = float(returns.mean() * periods_per_year)

    summary = pd.Series(
        {
            "total_return": total,
            "cagr": cagr_value,
            "annualised_volatility": volatility,
            "annualised_sharpe": sharpe,
            "max_drawdown": max_drawdown(wealth_series),
            "arithmetic_annualised_return": arithmetic,
            "return_observations": len(returns),
            "start_date": wealth_series.index[0],
            "end_date": wealth_series.index[-1],
        },
        index=list(PERFORMANCE_COLUMNS),
        name="portfolio",
    )
    return summary


def _indexed_price_frame(prices: pd.DataFrame) -> pd.DataFrame:
    """Return a validated price frame indexed by date."""
    if not isinstance(prices, pd.DataFrame):
        raise InvalidInputError("prices must be a pandas DataFrame.")
    if prices.shape[1] == 0:
        raise InvalidInputError("Price data must contain at least one asset column.")

    frame = prices.copy()
    if "Date" in frame.columns:
        parsed = pd.to_datetime(frame["Date"], errors="coerce", format="mixed")
        if parsed.isna().any():
            raise InvalidInputError("Price data contains missing or invalid dates.")
        frame = frame.drop(columns=["Date"])
        frame.index = pd.DatetimeIndex(parsed)
    elif not isinstance(frame.index, pd.DatetimeIndex):
        raise InvalidInputError("Price data must include a 'Date' column or a DatetimeIndex.")

    if frame.shape[1] == 0:
        raise InvalidInputError("Price data must contain at least one asset column.")
    if not frame.columns.is_unique:
        raise InvalidInputError("Price data column names must be unique.")
    if frame.index.isna().any():
        raise InvalidInputError("Price data contains missing dates.")
    if not frame.index.is_monotonic_increasing:
        raise InvalidInputError("Price data dates must be in chronological order.")

    numeric = frame.apply(pd.to_numeric, errors="coerce").astype("float64")
    array = numeric.to_numpy(dtype=float)
    if not np.isfinite(array).all():
        raise InvalidInputError("Price data contains missing or non-finite values.")
    if (array <= 0.0).any():
        raise InvalidInputError("Price data must contain strictly positive prices.")
    return numeric


@dataclass(frozen=True)
class PortfolioAnalysis:
    """Pre-computed portfolio analytics shared across dashboard sections."""

    weights: pd.Series
    asset_returns: pd.DataFrame
    portfolio_returns: pd.Series
    wealth: pd.Series
    covariance: pd.DataFrame
    correlation: pd.DataFrame
    performance: pd.Series
    risk_contributions: pd.DataFrame
    diversification_ratio: float
    concentration: pd.Series
    initial_wealth: float = DEFAULT_INITIAL_WEALTH

    @property
    def start_date(self) -> pd.Timestamp:
        """First (baseline) analysis date."""
        return pd.Timestamp(self.wealth.index[0])

    @property
    def end_date(self) -> pd.Timestamp:
        """Last analysis date."""
        return pd.Timestamp(self.wealth.index[-1])

    @property
    def annualised_volatility(self) -> float:
        """Portfolio annualised volatility from the performance summary."""
        return float(self.performance["annualised_volatility"])


def build_portfolio_analysis(
    asset_prices: pd.DataFrame,
    weights: pd.Series | Mapping[str, float] | Sequence[float],
    *,
    risk_free_rate_annual: float = 0.0,
    periods_per_year: int = TRADING_PERIODS_PER_YEAR,
    initial_wealth: float = DEFAULT_INITIAL_WEALTH,
) -> PortfolioAnalysis:
    """Build all portfolio analytics from validated price data and target weights.

    Asset prices may include a ``Date`` column or use a ``DatetimeIndex``. The
    initial price observation is preserved as the wealth baseline. Inputs are
    never mutated.
    """
    frame = _indexed_price_frame(asset_prices)
    validated = validate_weights(weights, frame.columns)
    asset_returns = frame.apply(simple_returns)
    portfolio_returns = portfolio_daily_returns(asset_returns, validated)
    wealth = portfolio_wealth(
        portfolio_returns,
        initial_wealth=initial_wealth,
        baseline_date=frame.index[0],
    )
    covariance = covariance_matrix(asset_returns, periods_per_year=periods_per_year)
    correlation = correlation_matrix(asset_returns)
    performance = portfolio_performance_summary(
        portfolio_returns,
        wealth=wealth,
        risk_free_rate_annual=risk_free_rate_annual,
        periods_per_year=periods_per_year,
    )
    contributions = asset_risk_contributions(validated, covariance)
    return PortfolioAnalysis(
        weights=validated,
        asset_returns=asset_returns,
        portfolio_returns=portfolio_returns,
        wealth=wealth,
        covariance=covariance,
        correlation=correlation,
        performance=performance,
        risk_contributions=contributions,
        diversification_ratio=diversification_ratio(validated, covariance),
        concentration=allocation_concentration(validated),
        initial_wealth=float(initial_wealth),
    )
