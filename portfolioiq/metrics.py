"""Financial return, risk, and drawdown metrics for PortfolioIQ.

Conventions
-----------
- Returns and percentage-based metrics are stored as decimals (``0.05`` == 5%).
- Volatility and the Sharpe ratio are annualised with **252 trading periods**.
- CAGR uses **actual elapsed calendar time** with 365.25 days per year.
- Drawdowns are negative (or zero) decimals; the maximum drawdown is the minimum
  (most negative) value of the drawdown series.
- Undefined metrics are represented as ``NaN``, never as a misleading zero or
  infinity.
- Daily returns are derived from consecutive valid price observations. Missing
  prices are never silently forward-filled or interpolated.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import pandas as pd

TRADING_PERIODS_PER_YEAR = 252
DAYS_PER_YEAR = 365.25
DEFAULT_INITIAL_WEALTH = 100.0
MIN_RISK_FREE_RATE = -1.0
DATE_COLUMN = "Date"

SUMMARY_COLUMNS: tuple[str, ...] = (
    "total_return",
    "cagr",
    "annualised_volatility",
    "annualised_sharpe",
    "max_drawdown",
    "return_observations",
    "start_date",
    "end_date",
)


class MetricError(ValueError):
    """Base class for metric input errors."""


class InsufficientDataError(MetricError):
    """Raised when too few observations are available for a calculation."""


class InvalidInputError(MetricError):
    """Raised for missing, non-finite, non-positive, or otherwise invalid inputs."""


class InvalidRiskFreeRateError(MetricError):
    """Raised when the annual risk-free rate is less than or equal to -100%."""


def _as_positive_series(
    values: pd.Series | Sequence[float],
    *,
    label: str,
    min_observations: int,
) -> pd.Series:
    """Return a validated, finite, strictly positive float Series."""
    if isinstance(values, pd.Series):
        series = values
    else:
        series = pd.Series(list(values), dtype="float64")

    if len(series) < min_observations:
        raise InsufficientDataError(
            f"{label} requires at least {min_observations} observations; "
            f"received {len(series)}."
        )

    numeric = pd.to_numeric(series, errors="coerce").astype("float64")
    array = numeric.to_numpy(dtype=float)
    if not np.isfinite(array).all():
        raise InvalidInputError(f"{label} contains missing or non-finite values.")
    if (array <= 0.0).any():
        raise InvalidInputError(f"{label} must contain strictly positive values.")
    return numeric


def _as_return_series(
    returns: pd.Series | Sequence[float],
    *,
    min_observations: int,
) -> pd.Series:
    """Return a validated, finite float Series of periodic returns."""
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


def _as_return_frame(returns: pd.DataFrame) -> pd.DataFrame:
    """Return a validated, finite float DataFrame of periodic returns."""
    if not isinstance(returns, pd.DataFrame):
        raise InvalidInputError("Returns must be provided as a pandas DataFrame.")
    if returns.shape[1] == 0:
        raise InvalidInputError("Return frame must contain at least one column.")
    if not returns.columns.is_unique:
        raise InvalidInputError("Return frame column names must be unique.")

    frame = returns.apply(pd.to_numeric, errors="coerce").astype("float64")
    if not np.isfinite(frame.to_numpy(dtype=float)).all():
        raise InvalidInputError("Return frame contains missing or non-finite values.")
    return frame


def _validate_risk_free_rate(risk_free_rate_annual: float) -> float:
    """Validate an annual decimal risk-free rate, rejecting <= -100%."""
    try:
        rate = float(risk_free_rate_annual)
    except (TypeError, ValueError) as exc:
        raise InvalidRiskFreeRateError(
            f"Risk-free rate must be a finite number; received {risk_free_rate_annual!r}."
        ) from exc
    if not math.isfinite(rate):
        raise InvalidRiskFreeRateError("Risk-free rate must be finite.")
    if rate <= MIN_RISK_FREE_RATE:
        raise InvalidRiskFreeRateError(
            "Annual risk-free rate must be greater than -100% "
            f"(received {rate:.4%})."
        )
    return rate


def simple_returns(prices: pd.Series | Sequence[float]) -> pd.Series:
    """Calculate simple periodic returns ``P[t] / P[t-1] - 1``.

    The first observation has no predecessor and is omitted. A minimum of two
    positive, finite prices is required.
    """
    series = _as_positive_series(prices, label="Price series", min_observations=2)
    returns = series / series.shift(1) - 1.0
    return returns.iloc[1:]


def cumulative_returns(returns: pd.Series | Sequence[float]) -> pd.Series:
    """Compound periodic returns into a cumulative return path."""
    series = _as_return_series(returns, min_observations=0)
    return (1.0 + series).cumprod() - 1.0


def wealth_index(
    prices: pd.Series | Sequence[float],
    *,
    initial_wealth: float = DEFAULT_INITIAL_WEALTH,
) -> pd.Series:
    """Return a normalised wealth index that includes the initial observation.

    The first price is mapped to ``initial_wealth`` (100 by default) so that
    performance and drawdown charts have a correct baseline.
    """
    if not math.isfinite(initial_wealth) or initial_wealth <= 0.0:
        raise InvalidInputError("initial_wealth must be positive and finite.")
    series = _as_positive_series(prices, label="Price series", min_observations=1)
    return series / series.iloc[0] * float(initial_wealth)


def total_return(prices: pd.Series | Sequence[float]) -> float:
    """Total historical return: final price divided by initial price, minus one."""
    series = _as_positive_series(prices, label="Price series", min_observations=1)
    return float(series.iloc[-1] / series.iloc[0] - 1.0)


def _elapsed_years(dates: Sequence[object], count: int) -> float:
    """Return actual elapsed calendar years between the first and last date."""
    if len(dates) != count:
        raise InvalidInputError(
            f"Expected {count} dates but received {len(dates)}."
        )
    try:
        index = pd.DatetimeIndex(
            pd.to_datetime(list(dates), errors="coerce", format="mixed")
        )
    except (ValueError, TypeError) as exc:
        raise InvalidInputError(f"Dates could not be parsed: {exc}") from exc
    if index.isna().any():
        raise InvalidInputError("Dates contain missing or invalid values.")
    if not index.is_monotonic_increasing:
        raise InvalidInputError("Dates must be in chronological order.")
    elapsed_days = (index[-1] - index[0]).total_seconds() / 86_400.0
    return elapsed_days / DAYS_PER_YEAR


def cagr(
    prices: pd.Series | Sequence[float],
    dates: Sequence[object] | None = None,
    *,
    days_per_year: float = DAYS_PER_YEAR,
) -> float:
    """Compound annual growth rate using actual elapsed calendar time.

    ``(final / initial) ** (1 / elapsed_years) - 1``. When ``dates`` is omitted,
    a ``DatetimeIndex`` on the price Series is used. If elapsed time is not
    positive, ``NaN`` is returned because the result is undefined.
    """
    if not math.isfinite(days_per_year) or days_per_year <= 0.0:
        raise InvalidInputError("days_per_year must be positive and finite.")
    series = _as_positive_series(prices, label="Price series", min_observations=2)

    if dates is None:
        if not isinstance(series.index, pd.DatetimeIndex):
            raise InvalidInputError(
                "CAGR requires date information; pass dates= or use a DatetimeIndex."
            )
        date_values: Sequence[object] = series.index
    else:
        date_values = dates

    elapsed_years = _elapsed_years(date_values, len(series))
    elapsed_years = (elapsed_years * DAYS_PER_YEAR) / days_per_year
    if not math.isfinite(elapsed_years) or elapsed_years <= 0.0:
        return float("nan")

    growth = float(series.iloc[-1] / series.iloc[0])
    if not math.isfinite(growth) or growth <= 0.0:
        return float("nan")
    try:
        return float(growth ** (1.0 / elapsed_years) - 1.0)
    except OverflowError:
        return float("nan")


def annualised_volatility(
    returns: pd.Series | Sequence[float],
    *,
    periods_per_year: int = TRADING_PERIODS_PER_YEAR,
) -> float:
    """Annualised sample standard deviation of returns (``ddof=1``)."""
    if periods_per_year <= 0:
        raise InvalidInputError("periods_per_year must be a positive integer.")
    series = _as_return_series(returns, min_observations=2)
    std = float(series.std(ddof=1))
    if not math.isfinite(std):
        return float("nan")
    return std * math.sqrt(periods_per_year)


def annualised_sharpe(
    returns: pd.Series | Sequence[float],
    *,
    risk_free_rate_annual: float = 0.0,
    periods_per_year: int = TRADING_PERIODS_PER_YEAR,
) -> float:
    """Annualised Sharpe ratio using a geometrically equivalent daily risk-free rate.

    ``daily_rf = (1 + annual_rf) ** (1 / periods_per_year) - 1`` and
    ``Sharpe = mean(excess) / sample_std(excess) * sqrt(periods_per_year)``.
    Zero-volatility excess returns yield ``NaN`` because the ratio is undefined.
    """
    if periods_per_year <= 0:
        raise InvalidInputError("periods_per_year must be a positive integer.")
    daily_risk_free = periodic_risk_free_rate(
        risk_free_rate_annual, periods_per_year=periods_per_year
    )
    series = _as_return_series(returns, min_observations=2)

    excess = series - daily_risk_free
    std = float(excess.std(ddof=1))
    if not math.isfinite(std) or std == 0.0:
        return float("nan")
    mean = float(excess.mean())
    return mean / std * math.sqrt(periods_per_year)


def periodic_risk_free_rate(
    risk_free_rate_annual: float,
    *,
    periods_per_year: int = TRADING_PERIODS_PER_YEAR,
) -> float:
    """Return the geometrically equivalent per-period risk-free rate.

    The conversion is ``(1 + annual_rate) ** (1 / periods_per_year) - 1``.
    Annual rates less than or equal to ``-100%`` are rejected.
    """
    if periods_per_year <= 0:
        raise InvalidInputError("periods_per_year must be a positive integer.")
    rate = _validate_risk_free_rate(risk_free_rate_annual)
    return (1.0 + rate) ** (1.0 / periods_per_year) - 1.0


def drawdown_series(wealth: pd.Series | Sequence[float]) -> pd.Series:
    """Return the drawdown path relative to the running peak (negative or zero)."""
    series = _as_positive_series(wealth, label="Wealth series", min_observations=1)
    running_peak = series.cummax()
    return series / running_peak - 1.0


def max_drawdown(wealth: pd.Series | Sequence[float]) -> float:
    """Maximum drawdown, reported as a negative (or zero) decimal."""
    series = _as_positive_series(wealth, label="Wealth series", min_observations=1)
    return float(drawdown_series(series).min())


def covariance_matrix(
    returns: pd.DataFrame,
    *,
    annualise: bool = True,
    periods_per_year: int = TRADING_PERIODS_PER_YEAR,
) -> pd.DataFrame:
    """Sample covariance matrix of aligned daily returns, optionally annualised."""
    if periods_per_year <= 0:
        raise InvalidInputError("periods_per_year must be a positive integer.")
    frame = _as_return_frame(returns)
    if len(frame) < 2:
        raise InsufficientDataError(
            "Covariance requires at least two aligned return observations."
        )
    covariance = frame.cov(ddof=1)
    if annualise:
        covariance = covariance * periods_per_year
    return covariance


def correlation_matrix(returns: pd.DataFrame) -> pd.DataFrame:
    """Pearson correlation matrix of aligned daily returns.

    Correlations for constant-return series remain ``NaN`` rather than being
    replaced with misleading values.
    """
    frame = _as_return_frame(returns)
    if len(frame) < 2:
        raise InsufficientDataError(
            "Correlation requires at least two aligned return observations."
        )
    return frame.corr(method="pearson")


def _normalise_price_frame(prices: pd.DataFrame) -> pd.DataFrame:
    """Validate a price frame with either a Date column or DatetimeIndex."""
    if not isinstance(prices, pd.DataFrame):
        raise InvalidInputError("Prices must be provided as a pandas DataFrame.")
    if prices.shape[1] == 0:
        raise InvalidInputError("Price frame must contain at least one asset column.")

    frame = prices.copy()
    if DATE_COLUMN in frame.columns:
        parsed = pd.to_datetime(frame[DATE_COLUMN], errors="coerce", format="mixed")
        if parsed.isna().any():
            raise InvalidInputError("Price frame contains missing or invalid dates.")
        frame = frame.drop(columns=[DATE_COLUMN])
        frame.index = pd.DatetimeIndex(parsed)
    elif not isinstance(frame.index, pd.DatetimeIndex):
        raise InvalidInputError(
            "Price frame must include a 'Date' column or a DatetimeIndex."
        )

    if frame.index.isna().any():
        raise InvalidInputError("Price frame contains missing dates.")
    if not frame.columns.is_unique:
        raise InvalidInputError("Price frame column names must be unique.")
    if not frame.index.is_monotonic_increasing:
        raise InvalidInputError("Price frame dates must be in chronological order.")

    numeric = frame.apply(pd.to_numeric, errors="coerce").astype("float64")
    array = numeric.to_numpy(dtype=float)
    if not np.isfinite(array).all():
        raise InvalidInputError("Price frame contains missing or non-finite values.")
    if (array <= 0.0).any():
        raise InvalidInputError("Price frame must contain strictly positive prices.")
    return numeric


def metrics_summary(
    prices: pd.DataFrame,
    *,
    risk_free_rate_annual: float = 0.0,
    periods_per_year: int = TRADING_PERIODS_PER_YEAR,
    initial_wealth: float = DEFAULT_INITIAL_WEALTH,
) -> pd.DataFrame:
    """Produce a per-asset metrics summary as decimals.

    The input is a DataFrame containing a ``Date`` column followed by asset price
    columns, or a DataFrame indexed by a ``DatetimeIndex``. When fewer than two
    observations exist for an asset, return-based metrics are ``NaN``.
    """
    if periods_per_year <= 0:
        raise InvalidInputError("periods_per_year must be a positive integer.")
    _validate_risk_free_rate(risk_free_rate_annual)
    if not math.isfinite(initial_wealth) or initial_wealth <= 0.0:
        raise InvalidInputError("initial_wealth must be positive and finite.")

    frame = _normalise_price_frame(prices)
    rows: list[dict[str, object]] = []
    for asset in frame.columns:
        series = frame[asset]
        start_date = pd.Timestamp(frame.index[0])
        end_date = pd.Timestamp(frame.index[-1])
        return_observations = max(len(series) - 1, 0)

        if len(series) < 2:
            rows.append(
                {
                    "total_return": float("nan"),
                    "cagr": float("nan"),
                    "annualised_volatility": float("nan"),
                    "annualised_sharpe": float("nan"),
                    "max_drawdown": float("nan"),
                    "return_observations": return_observations,
                    "start_date": start_date,
                    "end_date": end_date,
                }
            )
            continue

        returns = simple_returns(series)
        wealth = wealth_index(series, initial_wealth=initial_wealth)
        rows.append(
            {
                "total_return": total_return(series),
                "cagr": cagr(series),
                "annualised_volatility": annualised_volatility(
                    returns, periods_per_year=periods_per_year
                ),
                "annualised_sharpe": annualised_sharpe(
                    returns,
                    risk_free_rate_annual=risk_free_rate_annual,
                    periods_per_year=periods_per_year,
                ),
                "max_drawdown": max_drawdown(wealth),
                "return_observations": return_observations,
                "start_date": start_date,
                "end_date": end_date,
            }
        )

    summary = pd.DataFrame(rows, index=pd.Index(frame.columns, name="asset"))
    return summary.loc[:, list(SUMMARY_COLUMNS)]
