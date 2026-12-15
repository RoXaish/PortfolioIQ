"""Hypothetical market shocks and historical stress-period analysis for PortfolioIQ.

Conventions
-----------
- Hypothetical shocks are one-time percentage moves applied to current target
  weights. Portfolio impact is ``sum(weight * shock)``; it is not a forecast.
- Asset shocks below ``-100%`` are rejected because a long-only position cannot
  lose more than its full value in a single one-time shock.
- Historical stress analysis applies the current target weights retrospectively
  with daily rebalancing over the selected price interval. It is not a replay of
  the user's actual past holdings.
- Benchmark statistics are aligned to identical common dates before comparison and
  are reported only when sufficient overlap exists.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from portfolioiq.benchmark import BenchmarkComparison, build_benchmark_comparison
from portfolioiq.metrics import (
    TRADING_PERIODS_PER_YEAR,
    InsufficientDataError,
    InvalidInputError,
    max_drawdown,
    simple_returns,
)
from portfolioiq.portfolio import (
    portfolio_daily_returns,
    portfolio_performance_summary,
    portfolio_wealth,
    validate_weights,
)

DATE_COLUMN = "Date"
MIN_HISTORICAL_PRICE_OBSERVATIONS = 2
DEFAULT_STRESS_INVESTMENT = 100_000.0

HYPOTHETICAL_SCENARIO_SHOCKS: dict[str, float] = {
    "Mild correction": -0.10,
    "Market correction": -0.20,
    "Severe crash": -0.35,
    "Extreme stress": -0.50,
    "Market recovery": 0.15,
}
HYPOTHETICAL_SCENARIO_DESCRIPTIONS: dict[str, str] = {
    "Mild correction": "Hypothetical broad market decline of 10%.",
    "Market correction": "Hypothetical broad market decline of 20%.",
    "Severe crash": "Hypothetical severe broad market decline of 35%.",
    "Extreme stress": "Hypothetical extreme broad market decline of 50%.",
    "Market recovery": "Hypothetical broad market rise of 15%.",
}
CUSTOM_SCENARIO_LABEL = "Custom asset-level scenario"
HYPOTHETICAL_SCENARIO_LABELS: tuple[str, ...] = (
    *HYPOTHETICAL_SCENARIO_SHOCKS,
    CUSTOM_SCENARIO_LABEL,
)


class StressError(ValueError):
    """Raised when stress-testing inputs are invalid."""


@dataclass(frozen=True)
class HypotheticalStressResult:
    """One-time hypothetical portfolio shock result."""

    weights: pd.Series
    shocks: pd.Series
    asset_contributions: pd.Series
    portfolio_impact: float
    initial_investment: float
    monetary_change: float
    remaining_value: float
    scenario_name: str
    is_hypothetical: bool = True

    @property
    def impacted_value(self) -> float:
        """Alias for the remaining portfolio value after the shock."""
        return self.remaining_value


@dataclass(frozen=True)
class HistoricalStressResult:
    """Retrospective portfolio stress statistics over a selected date range."""

    weights: pd.Series
    portfolio_returns: pd.Series
    wealth: pd.Series
    start_date: pd.Timestamp
    end_date: pd.Timestamp
    initial_investment: float
    portfolio_return: float
    max_drawdown: float
    annualised_volatility: float
    worst_return: float
    starting_value: float
    ending_value: float
    asset_returns: pd.Series
    benchmark_name: str | None
    benchmark_return: float
    benchmark_performance: pd.Series | None
    benchmark_comparison: BenchmarkComparison | None
    benchmark_price_observations: int
    warnings: tuple[str, ...]
    observation_count: int

    @property
    def has_benchmark(self) -> bool:
        """Whether benchmark statistics are available over aligned dates."""
        return self.benchmark_comparison is not None

    @property
    def monetary_change(self) -> float:
        """Estimated monetary change over the historical period."""
        return self.ending_value - self.starting_value


def _validated_asset_names(asset_names: Sequence[str]) -> list[str]:
    """Validate a non-empty sequence of unique asset identifiers."""
    if isinstance(asset_names, (str, bytes)):
        raise StressError("Asset names must be a non-empty sequence of identifiers.")
    try:
        names = [str(name).strip() for name in asset_names]
    except TypeError as exc:
        raise StressError(
            "Asset names must be a non-empty sequence of identifiers."
        ) from exc
    if not names or any(not name for name in names):
        raise StressError("Asset names must be non-empty identifiers.")
    if len(set(names)) != len(names):
        raise StressError("Asset names must be unique.")
    return names


def _validated_investment(initial_investment: float) -> float:
    """Return a positive finite investment amount."""
    if isinstance(initial_investment, bool):
        raise StressError("Initial investment must be a positive finite number.")
    try:
        amount = float(initial_investment)
    except (TypeError, ValueError) as exc:
        raise StressError("Initial investment must be a positive finite number.") from exc
    if not math.isfinite(amount) or amount <= 0.0:
        raise StressError("Initial investment must be a positive finite number.")
    return amount


def _validated_shock_value(shock: float, *, label: str = "Asset shock") -> float:
    """Return a finite shock greater than or equal to -100%."""
    if isinstance(shock, bool):
        raise StressError(f"{label} must be a finite numeric value.")
    try:
        value = float(shock)
    except (TypeError, ValueError) as exc:
        raise StressError(f"{label} must be a finite numeric value.") from exc
    if not math.isfinite(value):
        raise StressError(f"{label} must be a finite numeric value.")
    if value < -1.0:
        raise StressError(f"{label} cannot be below -100%.")
    return value


def _aligned_shocks(
    shocks: pd.Series | Mapping[str, float] | Sequence[float],
    asset_names: Sequence[str],
) -> pd.Series:
    """Validate and label-align asset shocks without mutating the input."""
    names = _validated_asset_names(asset_names)
    if isinstance(shocks, pd.Series):
        if not shocks.index.is_unique:
            raise StressError("Asset shock labels must be unique.")
        labels = [str(name) for name in shocks.index]
        if set(labels) != set(names):
            unknown = sorted(set(labels) - set(names))
            missing = sorted(set(names) - set(labels))
            raise StressError(
                "Asset shocks must match the portfolio assets exactly. "
                f"Unknown: {unknown}. Missing: {missing}."
            )
        series = pd.Series(
            {str(label): shocks.iloc[position] for position, label in enumerate(labels)},
            dtype="object",
        ).reindex(names)
    elif isinstance(shocks, Mapping):
        by_label = {str(name): value for name, value in shocks.items()}
        labels = list(by_label)
        if set(labels) != set(names):
            unknown = sorted(set(labels) - set(names))
            missing = sorted(set(names) - set(labels))
            raise StressError(
                "Asset shocks must match the portfolio assets exactly. "
                f"Unknown: {unknown}. Missing: {missing}."
            )
        series = pd.Series({name: by_label[name] for name in names}, dtype="object")
    elif isinstance(shocks, Sequence) and not isinstance(shocks, (str, bytes)):
        if len(shocks) != len(names):
            raise StressError(
                f"Expected {len(names)} asset shocks but received {len(shocks)}."
            )
        series = pd.Series(list(shocks), index=names, dtype="object")
    else:
        raise StressError(
            "Asset shocks must be a mapping, a labelled Series, or a sequence."
        )

    try:
        numeric = pd.to_numeric(series, errors="raise").astype("float64")
    except (TypeError, ValueError) as exc:
        raise StressError("Asset shocks must be finite numeric values.") from exc
    values = numeric.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise StressError("Asset shocks must be finite numeric values.")
    if (values < -1.0).any():
        raise StressError("Asset shocks cannot be below -100%.")
    return pd.Series(values, index=pd.Index(names, name="asset"), dtype="float64")


def uniform_market_shocks(asset_names: Sequence[str], shock: float) -> pd.Series:
    """Return an equal shock for every asset."""
    names = _validated_asset_names(asset_names)
    value = _validated_shock_value(shock, label="Uniform market shock")
    return pd.Series(value, index=pd.Index(names, name="asset"), dtype="float64")


def custom_asset_shocks(
    asset_names: Sequence[str],
    shocks: pd.Series | Mapping[str, float] | Sequence[float],
) -> pd.Series:
    """Return validated, label-aligned asset-level shocks."""
    return _aligned_shocks(shocks, asset_names)


def preset_scenario_shocks(asset_names: Sequence[str], scenario_name: str) -> pd.Series:
    """Return uniform shocks for a built-in hypothetical scenario."""
    if scenario_name not in HYPOTHETICAL_SCENARIO_SHOCKS:
        raise StressError(
            f"Unknown preset scenario {scenario_name!r}. Available presets: "
            f"{tuple(HYPOTHETICAL_SCENARIO_SHOCKS)}."
        )
    return uniform_market_shocks(
        asset_names, HYPOTHETICAL_SCENARIO_SHOCKS[scenario_name]
    )


def apply_hypothetical_shock(
    weights: pd.Series | Mapping[str, float] | Sequence[float],
    shocks: pd.Series | Mapping[str, float] | Sequence[float],
    *,
    initial_investment: float = DEFAULT_STRESS_INVESTMENT,
    scenario_name: str = "Custom scenario",
) -> HypotheticalStressResult:
    """Apply a one-time hypothetical asset shock to a fully invested portfolio."""
    validated_weights = validate_weights(weights)
    validated_shocks = _aligned_shocks(shocks, validated_weights.index)
    investment = _validated_investment(initial_investment)

    contributions = (validated_weights * validated_shocks).rename("asset_contribution")
    impact = float(contributions.sum())
    if not math.isfinite(impact):
        raise StressError("Portfolio impact is not finite.")
    change = investment * impact
    remaining = investment * (1.0 + impact)
    if not math.isfinite(change) or not math.isfinite(remaining):
        raise StressError("Estimated portfolio value is not finite.")

    return HypotheticalStressResult(
        weights=validated_weights,
        shocks=validated_shocks,
        asset_contributions=contributions,
        portfolio_impact=impact,
        initial_investment=investment,
        monetary_change=change,
        remaining_value=remaining,
        scenario_name=str(scenario_name).strip() or "Custom scenario",
    )


def apply_uniform_shock(
    weights: pd.Series | Mapping[str, float] | Sequence[float],
    shock: float,
    *,
    initial_investment: float = DEFAULT_STRESS_INVESTMENT,
    scenario_name: str = "Uniform hypothetical shock",
) -> HypotheticalStressResult:
    """Apply the same hypothetical shock to every portfolio asset."""
    validated_weights = validate_weights(weights)
    shocks = uniform_market_shocks(validated_weights.index, shock)
    return apply_hypothetical_shock(
        validated_weights,
        shocks,
        initial_investment=initial_investment,
        scenario_name=scenario_name,
    )


def apply_preset_scenario(
    weights: pd.Series | Mapping[str, float] | Sequence[float],
    scenario_name: str,
    *,
    initial_investment: float = DEFAULT_STRESS_INVESTMENT,
) -> HypotheticalStressResult:
    """Apply one of the built-in hypothetical market scenarios."""
    validated_weights = validate_weights(weights)
    shocks = preset_scenario_shocks(validated_weights.index, scenario_name)
    return apply_hypothetical_shock(
        validated_weights,
        shocks,
        initial_investment=initial_investment,
        scenario_name=scenario_name,
    )


def _indexed_price_frame(prices: pd.DataFrame) -> pd.DataFrame:
    """Validate a price frame and return a date-indexed numeric frame."""
    if not isinstance(prices, pd.DataFrame):
        raise StressError("Asset prices must be provided as a pandas DataFrame.")
    if prices.shape[1] == 0:
        raise StressError("Asset prices must contain at least one asset column.")

    frame = prices.copy()
    if DATE_COLUMN in frame.columns:
        parsed = pd.to_datetime(frame[DATE_COLUMN], errors="coerce", format="mixed")
        if parsed.isna().any():
            raise StressError("Asset prices contain missing or invalid dates.")
        frame = frame.drop(columns=[DATE_COLUMN])
        frame.index = pd.DatetimeIndex(parsed)
    elif not isinstance(frame.index, pd.DatetimeIndex):
        raise StressError("Asset prices must include a 'Date' column or DatetimeIndex.")

    if frame.shape[1] == 0:
        raise StressError("Asset prices must contain at least one asset column.")
    if not frame.columns.is_unique:
        raise StressError("Asset price column names must be unique.")
    if frame.index.has_duplicates:
        raise StressError("Asset price dates must be unique.")
    if frame.index.isna().any():
        raise StressError("Asset prices contain missing dates.")
    if not frame.index.is_monotonic_increasing:
        raise StressError("Asset price dates must be in chronological order.")

    numeric = frame.apply(pd.to_numeric, errors="coerce").astype("float64")
    values = numeric.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise StressError("Asset prices contain missing or non-finite values.")
    if (values <= 0.0).any():
        raise StressError("Asset prices must contain strictly positive values.")
    numeric.index.name = DATE_COLUMN
    return numeric


def _validated_timestamp(value: Any, *, label: str) -> pd.Timestamp:
    """Parse one date/timestamp input."""
    try:
        parsed = pd.Timestamp(value)
    except (TypeError, ValueError) as exc:
        raise StressError(f"{label} must be a valid date.") from exc
    if pd.isna(parsed):
        raise StressError(f"{label} must be a valid date.")
    return parsed


def analyze_historical_period(
    asset_prices: pd.DataFrame,
    weights: pd.Series | Mapping[str, float] | Sequence[float],
    *,
    start_date: Any,
    end_date: Any,
    benchmark: pd.Series | pd.DataFrame | None = None,
    benchmark_name: str | None = None,
    initial_investment: float = DEFAULT_STRESS_INVESTMENT,
    risk_free_rate_annual: float = 0.0,
    periods_per_year: int = TRADING_PERIODS_PER_YEAR,
) -> HistoricalStressResult:
    """Analyse current weights retrospectively over a selected historical period."""
    if periods_per_year <= 0:
        raise StressError("periods_per_year must be a positive integer.")
    investment = _validated_investment(initial_investment)
    start = _validated_timestamp(start_date, label="Start date")
    end = _validated_timestamp(end_date, label="End date")
    if start > end:
        raise StressError("Start date must be on or before end date.")

    prices = _indexed_price_frame(asset_prices)
    first_available = prices.index[0]
    last_available = prices.index[-1]
    if start < first_available or end > last_available:
        raise StressError(
            "Historical period must fall within the available dataset "
            f"({first_available.date()} to {last_available.date()})."
        )

    window = prices.loc[(prices.index >= start) & (prices.index <= end)]
    if len(window) < MIN_HISTORICAL_PRICE_OBSERVATIONS:
        raise InsufficientDataError(
            "Historical stress analysis requires at least "
            f"{MIN_HISTORICAL_PRICE_OBSERVATIONS} price observations in the selected "
            f"period; received {len(window)}."
        )

    validated_weights = validate_weights(weights, window.columns)
    asset_return_frame = window.apply(simple_returns)
    portfolio_returns = portfolio_daily_returns(
        asset_return_frame, validated_weights
    )
    wealth = portfolio_wealth(
        portfolio_returns,
        initial_wealth=100.0,
        baseline_date=window.index[0],
    )
    performance = portfolio_performance_summary(
        portfolio_returns,
        wealth=wealth,
        risk_free_rate_annual=risk_free_rate_annual,
        periods_per_year=periods_per_year,
    )

    portfolio_return = float(performance["total_return"])
    drawdown = float(max_drawdown(wealth))
    volatility = float(performance["annualised_volatility"])
    worst_return = (
        float(portfolio_returns.min()) if len(portfolio_returns) else float("nan")
    )
    ending_value = investment * (1.0 + portfolio_return)
    asset_returns = (
        window.iloc[-1] / window.iloc[0] - 1.0
    ).rename("asset_return").astype("float64")
    warnings: list[str] = [
        "Historical stress analysis applies the current target weights "
        "retrospectively with daily rebalancing; it is not a replay of past holdings."
    ]

    benchmark_comparison: BenchmarkComparison | None = None
    benchmark_performance: pd.Series | None = None
    benchmark_return = float("nan")
    resolved_benchmark_name: str | None = None
    benchmark_prices = 0
    if benchmark is not None:
        try:
            benchmark_comparison = build_benchmark_comparison(
                window,
                validated_weights,
                benchmark,
                benchmark_name=benchmark_name,
                risk_free_rate_annual=risk_free_rate_annual,
                periods_per_year=periods_per_year,
            )
        except InsufficientDataError as exc:
            warnings.append(
                "Benchmark performance is unavailable because aligned benchmark "
                f"overlap is insufficient: {exc}"
            )
        except (InvalidInputError, ValueError) as exc:
            warnings.append(f"Benchmark performance is unavailable: {exc}")
        else:
            resolved_benchmark_name = benchmark_comparison.benchmark_name
            benchmark_performance = benchmark_comparison.benchmark_performance
            benchmark_return = float(
                benchmark_comparison.benchmark_performance["total_return"]
            )
            benchmark_prices = benchmark_comparison.aligned_price_observations
            if (
                benchmark_comparison.start_date != window.index[0]
                or benchmark_comparison.end_date != window.index[-1]
            ):
                warnings.append(
                    "Benchmark statistics use the common aligned period "
                    f"{benchmark_comparison.start_date.date()} to "
                    f"{benchmark_comparison.end_date.date()}, which differs from the "
                    "selected asset price period."
                )

    return HistoricalStressResult(
        weights=validated_weights,
        portfolio_returns=portfolio_returns,
        wealth=wealth,
        start_date=pd.Timestamp(window.index[0]),
        end_date=pd.Timestamp(window.index[-1]),
        initial_investment=investment,
        portfolio_return=portfolio_return,
        max_drawdown=drawdown,
        annualised_volatility=volatility,
        worst_return=worst_return,
        starting_value=investment,
        ending_value=ending_value,
        asset_returns=asset_returns,
        benchmark_name=resolved_benchmark_name,
        benchmark_return=benchmark_return,
        benchmark_performance=benchmark_performance,
        benchmark_comparison=benchmark_comparison,
        benchmark_price_observations=benchmark_prices,
        warnings=tuple(warnings),
        observation_count=int(len(window)),
    )
