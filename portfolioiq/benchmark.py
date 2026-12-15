"""Benchmark alignment and relative performance analytics for PortfolioIQ.

Conventions
-----------
- Portfolio and benchmark prices are aligned on **common dates before returns are
  calculated**. Returns are then recalculated from the aligned price observations,
  so the two series always cover identical intervals.
- Missing dates are never forward-filled, interpolated, or treated as zero returns.
- Relative wealth is the ratio of portfolio wealth to benchmark wealth minus one,
  with both series starting at the same initial wealth on the first common date.
- Beta is sample covariance divided by sample benchmark variance. Alpha is the
  historical CAPM estimate using the configured risk-free rate. Tracking error and
  the information ratio are annualised with 252 periods per year.
- Undefined statistics are represented as ``NaN`` and are never replaced with
  misleading zero or infinite values.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from portfolioiq.metrics import (
    DEFAULT_INITIAL_WEALTH,
    TRADING_PERIODS_PER_YEAR,
    InsufficientDataError,
    InvalidInputError,
    annualised_sharpe,
    annualised_volatility,
    cagr,
    max_drawdown,
    periodic_risk_free_rate,
    simple_returns,
    total_return,
    wealth_index,
)
from portfolioiq.portfolio import (
    PERFORMANCE_COLUMNS,
    PortfolioAnalysis,
    build_portfolio_analysis,
)

DATE_COLUMN = "Date"
MIN_COMPARISON_PRICE_OBSERVATIONS = 3
# Floating-point noise from price-derived returns must not masquerade as genuine
# risk. Variances and standard deviations below these thresholds are treated as
# exactly zero so relative statistics remain explicitly undefined.
_ZERO_VARIANCE_TOLERANCE = 1e-20
_ZERO_STD_TOLERANCE = 1e-12
DEFAULT_ROLLING_WINDOW = 63
ROLLING_WINDOW_OPTIONS: tuple[int, ...] = (21, 63, 126, 252)
ROLLING_METRIC_COLUMNS: tuple[str, ...] = (
    "beta",
    "tracking_error",
    "information_ratio",
    "correlation",
)
ROLLING_METRIC_LABELS: dict[str, str] = {
    "beta": "Rolling beta",
    "tracking_error": "Rolling tracking error",
    "information_ratio": "Rolling information ratio",
    "correlation": "Rolling correlation",
}
BENCHMARK_METRIC_COLUMNS: tuple[str, ...] = (
    "portfolio_total_return",
    "benchmark_total_return",
    "cumulative_active_return_difference",
    "portfolio_cagr",
    "benchmark_cagr",
    "cagr_difference",
    "portfolio_annualised_volatility",
    "benchmark_annualised_volatility",
    "portfolio_annualised_sharpe",
    "benchmark_annualised_sharpe",
    "portfolio_max_drawdown",
    "benchmark_max_drawdown",
    "annualised_active_return",
    "tracking_error",
    "information_ratio",
    "beta",
    "jensen_alpha",
    "correlation",
    "r_squared",
    "outperformance_frequency",
    "relative_wealth",
    "return_observations",
)


class BenchmarkError(ValueError):
    """Base error for invalid benchmark comparison inputs."""


@dataclass(frozen=True)
class BenchmarkComparison:
    """Aligned portfolio and benchmark analytics for one comparison period."""

    portfolio: PortfolioAnalysis
    benchmark_name: str
    benchmark_is_synthetic: bool
    benchmark_prices: pd.Series
    benchmark_returns: pd.Series
    benchmark_wealth: pd.Series
    benchmark_performance: pd.Series
    relative_wealth: pd.Series
    active_returns: pd.Series
    metrics: pd.Series
    warnings: tuple[str, ...]
    total_asset_observations: int
    total_benchmark_observations: int
    excluded_asset_observations: int
    excluded_benchmark_observations: int

    @property
    def portfolio_returns(self) -> pd.Series:
        """Aligned portfolio return series."""
        return self.portfolio.portfolio_returns

    @property
    def portfolio_wealth(self) -> pd.Series:
        """Portfolio wealth series on the common comparison dates."""
        return self.portfolio.wealth

    @property
    def start_date(self) -> pd.Timestamp:
        """First common comparison date."""
        return self.portfolio.start_date

    @property
    def end_date(self) -> pd.Timestamp:
        """Last common comparison date."""
        return self.portfolio.end_date

    @property
    def aligned_price_observations(self) -> int:
        """Number of common price observations used."""
        return int(len(self.benchmark_prices))

    @property
    def return_observations(self) -> int:
        """Number of aligned return observations used."""
        return int(len(self.benchmark_returns))


def _validated_asset_prices(asset_prices: pd.DataFrame) -> pd.DataFrame:
    """Validate asset prices and return a date-indexed numeric price frame."""
    if not isinstance(asset_prices, pd.DataFrame):
        raise BenchmarkError("Asset prices must be provided as a pandas DataFrame.")
    if asset_prices.shape[1] == 0:
        raise BenchmarkError("Asset prices must contain at least one asset column.")
    if not asset_prices.columns.is_unique:
        raise BenchmarkError("Asset price column names must be unique.")

    frame = asset_prices.copy()
    if DATE_COLUMN in frame.columns:
        parsed = pd.to_datetime(frame[DATE_COLUMN], errors="coerce", format="mixed")
        if parsed.isna().any():
            raise BenchmarkError("Asset prices contain missing or invalid dates.")
        frame = frame.drop(columns=[DATE_COLUMN])
        frame.index = pd.DatetimeIndex(parsed)
    elif not isinstance(frame.index, pd.DatetimeIndex):
        raise BenchmarkError("Asset prices must include a 'Date' column or DatetimeIndex.")

    if frame.shape[1] == 0:
        raise BenchmarkError("Asset prices must contain at least one asset column.")
    if frame.index.has_duplicates:
        raise BenchmarkError("Asset price dates must be unique.")
    if frame.index.isna().any():
        raise BenchmarkError("Asset prices contain missing dates.")
    if not frame.index.is_monotonic_increasing:
        raise BenchmarkError("Asset price dates must be in chronological order.")

    numeric = frame.apply(pd.to_numeric, errors="coerce").astype("float64")
    values = numeric.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise BenchmarkError("Asset prices contain missing or non-finite values.")
    if (values <= 0.0).any():
        raise BenchmarkError("Asset prices must contain strictly positive values.")
    numeric.index.name = DATE_COLUMN
    return numeric


def _validated_benchmark_prices(benchmark: pd.Series | pd.DataFrame) -> pd.Series:
    """Validate a benchmark price Series or single-column DataFrame."""
    if isinstance(benchmark, pd.DataFrame):
        if not benchmark.columns.is_unique:
            raise BenchmarkError("Benchmark column names must be unique.")
        if DATE_COLUMN in benchmark.columns:
            if benchmark.shape[1] != 2:
                raise BenchmarkError(
                    "A benchmark DataFrame with a Date column must contain exactly one "
                    "benchmark price column."
                )
            parsed = pd.to_datetime(
                benchmark[DATE_COLUMN], errors="coerce", format="mixed"
            )
            if parsed.isna().any():
                raise BenchmarkError("Benchmark data contains missing or invalid dates.")
            value_column = next(
                column for column in benchmark.columns if column != DATE_COLUMN
            )
            series = benchmark[value_column].copy()
            series.index = pd.DatetimeIndex(parsed)
        else:
            if benchmark.shape[1] != 1:
                raise BenchmarkError(
                    "A benchmark DataFrame must contain exactly one price column."
                )
            if not isinstance(benchmark.index, pd.DatetimeIndex):
                raise BenchmarkError(
                    "Benchmark data must include a 'Date' column or DatetimeIndex."
                )
            series = benchmark.iloc[:, 0].copy()
    elif isinstance(benchmark, pd.Series):
        series = benchmark.copy()
    else:
        raise BenchmarkError("Benchmark prices must be a pandas Series or DataFrame.")

    if not isinstance(series.index, pd.DatetimeIndex):
        raise BenchmarkError("Benchmark prices must use a DatetimeIndex.")
    if len(series) == 0:
        raise BenchmarkError("Benchmark prices must contain at least one observation.")
    if series.index.has_duplicates:
        raise BenchmarkError("Benchmark dates must be unique.")
    if series.index.isna().any():
        raise BenchmarkError("Benchmark dates contain missing values.")
    if not series.index.is_monotonic_increasing:
        raise BenchmarkError("Benchmark dates must be in chronological order.")

    numeric = pd.to_numeric(series, errors="coerce").astype("float64")
    values = numeric.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise BenchmarkError("Benchmark prices contain missing or non-finite values.")
    if (values <= 0.0).any():
        raise BenchmarkError("Benchmark prices must contain strictly positive values.")
    numeric.index.name = DATE_COLUMN
    numeric.name = str(series.name) if series.name is not None else "Benchmark"
    return numeric


def _comparison_warnings(
    asset_index: pd.DatetimeIndex,
    benchmark_index: pd.DatetimeIndex,
    common_index: pd.DatetimeIndex,
    excluded_asset: int,
    excluded_benchmark: int,
) -> tuple[str, ...]:
    """Build explicit alignment and frequency warnings."""
    warnings: list[str] = []
    if asset_index[0] != benchmark_index[0] or asset_index[-1] != benchmark_index[-1]:
        warnings.append(
            "The portfolio and benchmark have different start or end dates. The "
            f"comparison uses the common period {common_index[0].date()} to "
            f"{common_index[-1].date()}."
        )
    if excluded_asset or excluded_benchmark:
        warnings.append(
            f"Date alignment retained {len(common_index)} common price observations "
            f"and excluded {excluded_asset} asset-only and {excluded_benchmark} "
            "benchmark-only observations. No observations were forward-filled."
        )
    if len(common_index) >= 2:
        gaps = np.diff(common_index.to_numpy()).astype("timedelta64[D]").astype(float)
        median_gap = float(np.median(gaps))
        if median_gap > 3.0:
            warnings.append(
                "The aligned observations appear non-daily "
                f"(median gap {median_gap:.1f} calendar days). Annualisation uses "
                "252 periods per year and may be approximate for this frequency."
            )
    return tuple(warnings)


def _benchmark_performance(
    returns: pd.Series,
    wealth: pd.Series,
    *,
    benchmark_name: str,
    risk_free_rate_annual: float,
    periods_per_year: int,
) -> pd.Series:
    """Summarise benchmark performance using the shared metric conventions."""
    return pd.Series(
        {
            "total_return": total_return(wealth),
            "cagr": cagr(wealth),
            "annualised_volatility": annualised_volatility(
                returns, periods_per_year=periods_per_year
            ),
            "annualised_sharpe": annualised_sharpe(
                returns,
                risk_free_rate_annual=risk_free_rate_annual,
                periods_per_year=periods_per_year,
            ),
            "max_drawdown": max_drawdown(wealth),
            "arithmetic_annualised_return": float(
                returns.mean() * periods_per_year
            ),
            "return_observations": len(returns),
            "start_date": wealth.index[0],
            "end_date": wealth.index[-1],
        },
        index=list(PERFORMANCE_COLUMNS),
        name=benchmark_name,
    )


def _relative_metrics(
    portfolio_returns: pd.Series,
    benchmark_returns: pd.Series,
    portfolio_performance: pd.Series,
    benchmark_performance: pd.Series,
    portfolio_wealth: pd.Series,
    benchmark_wealth: pd.Series,
    *,
    risk_free_rate_annual: float,
    periods_per_year: int,
) -> pd.Series:
    """Calculate aligned relative performance and risk statistics."""
    portfolio_values = portfolio_returns.to_numpy(dtype=float)
    benchmark_values = benchmark_returns.to_numpy(dtype=float)
    active = portfolio_values - benchmark_values

    benchmark_variance = float(np.var(benchmark_values, ddof=1))
    portfolio_variance = float(np.var(portfolio_values, ddof=1))
    if (
        math.isfinite(benchmark_variance)
        and benchmark_variance > _ZERO_VARIANCE_TOLERANCE
    ):
        beta = float(np.cov(portfolio_values, benchmark_values, ddof=1)[0, 1])
        beta /= benchmark_variance
        if not math.isfinite(beta):
            beta = float("nan")
    else:
        beta = float("nan")

    daily_risk_free = periodic_risk_free_rate(
        risk_free_rate_annual, periods_per_year=periods_per_year
    )
    if math.isfinite(beta):
        alpha_daily = float(
            (portfolio_values.mean() - daily_risk_free)
            - beta * (benchmark_values.mean() - daily_risk_free)
        )
        jensen_alpha = alpha_daily * periods_per_year
    else:
        jensen_alpha = float("nan")

    if (
        math.isfinite(portfolio_variance)
        and math.isfinite(benchmark_variance)
        and portfolio_variance > _ZERO_VARIANCE_TOLERANCE
        and benchmark_variance > _ZERO_VARIANCE_TOLERANCE
    ):
        correlation = float(np.corrcoef(portfolio_values, benchmark_values)[0, 1])
        r_squared = correlation**2 if math.isfinite(correlation) else float("nan")
    else:
        correlation = float("nan")
        r_squared = float("nan")

    active_std = float(np.std(active, ddof=1))
    if math.isfinite(active_std):
        tracking_error = active_std * math.sqrt(periods_per_year)
        if active_std > _ZERO_STD_TOLERANCE:
            information_ratio = (
                float(np.mean(active)) / active_std * math.sqrt(periods_per_year)
            )
        else:
            tracking_error = 0.0
            information_ratio = float("nan")
    else:
        tracking_error = float("nan")
        information_ratio = float("nan")

    aligned_benchmark_wealth = benchmark_wealth.reindex(portfolio_wealth.index)
    if aligned_benchmark_wealth.isna().any():
        raise BenchmarkError("Benchmark wealth could not be aligned to the portfolio.")
    relative_wealth_series = portfolio_wealth / aligned_benchmark_wealth - 1.0

    portfolio_total = float(portfolio_performance["total_return"])
    benchmark_total = float(benchmark_performance["total_return"])
    portfolio_cagr = float(portfolio_performance["cagr"])
    benchmark_cagr = float(benchmark_performance["cagr"])

    metrics = pd.Series(
        {
            "portfolio_total_return": portfolio_total,
            "benchmark_total_return": benchmark_total,
            "cumulative_active_return_difference": portfolio_total - benchmark_total,
            "portfolio_cagr": portfolio_cagr,
            "benchmark_cagr": benchmark_cagr,
            "cagr_difference": portfolio_cagr - benchmark_cagr,
            "portfolio_annualised_volatility": float(
                portfolio_performance["annualised_volatility"]
            ),
            "benchmark_annualised_volatility": float(
                benchmark_performance["annualised_volatility"]
            ),
            "portfolio_annualised_sharpe": float(
                portfolio_performance["annualised_sharpe"]
            ),
            "benchmark_annualised_sharpe": float(
                benchmark_performance["annualised_sharpe"]
            ),
            "portfolio_max_drawdown": float(portfolio_performance["max_drawdown"]),
            "benchmark_max_drawdown": float(benchmark_performance["max_drawdown"]),
            "annualised_active_return": float(
                np.mean(active) * periods_per_year
            ),
            "tracking_error": tracking_error,
            "information_ratio": information_ratio,
            "beta": beta,
            "jensen_alpha": jensen_alpha,
            "correlation": correlation,
            "r_squared": r_squared,
            "outperformance_frequency": float(np.mean(active > 0.0)),
            "relative_wealth": float(relative_wealth_series.iloc[-1]),
            "return_observations": len(active),
        },
        index=list(BENCHMARK_METRIC_COLUMNS),
        name="benchmark_comparison",
        dtype="float64",
    )
    return metrics


def build_benchmark_comparison(
    asset_prices: pd.DataFrame,
    weights: pd.Series | object,
    benchmark: pd.Series | pd.DataFrame,
    *,
    benchmark_name: str | None = None,
    benchmark_is_synthetic: bool = False,
    risk_free_rate_annual: float = 0.0,
    periods_per_year: int = TRADING_PERIODS_PER_YEAR,
    initial_wealth: float = DEFAULT_INITIAL_WEALTH,
) -> BenchmarkComparison:
    """Align prices by date and calculate portfolio-relative benchmark analytics.

    Portfolio returns are recalculated from the aligned asset prices using the
    supplied target weights. The benchmark is treated as a user-designated series;
    its name is never interpreted as proof of a specific real-world index.
    """
    if periods_per_year <= 0:
        raise BenchmarkError("periods_per_year must be a positive integer.")

    assets = _validated_asset_prices(asset_prices)
    benchmark_prices = _validated_benchmark_prices(benchmark)
    common_index = assets.index[assets.index.isin(benchmark_prices.index)]
    if len(common_index) < MIN_COMPARISON_PRICE_OBSERVATIONS:
        raise InsufficientDataError(
            "Benchmark comparison requires at least "
            f"{MIN_COMPARISON_PRICE_OBSERVATIONS} common price observations after "
            f"date alignment; received {len(common_index)}."
        )

    excluded_asset = int(len(assets) - len(common_index))
    excluded_benchmark = int(len(benchmark_prices) - len(common_index))
    aligned_assets = assets.loc[common_index].copy()
    aligned_benchmark = benchmark_prices.loc[common_index].copy()
    aligned_assets.index.name = DATE_COLUMN
    aligned_benchmark.index.name = DATE_COLUMN

    resolved_name = (
        str(benchmark_name).strip()
        if benchmark_name is not None and str(benchmark_name).strip()
        else benchmark_prices.name
    )
    portfolio = build_portfolio_analysis(
        aligned_assets,
        weights,
        risk_free_rate_annual=risk_free_rate_annual,
        periods_per_year=periods_per_year,
        initial_wealth=initial_wealth,
    )
    benchmark_returns = simple_returns(aligned_benchmark)
    if not benchmark_returns.index.equals(portfolio.portfolio_returns.index):
        raise BenchmarkError(
            "Aligned portfolio and benchmark returns must cover identical dates."
        )
    benchmark_wealth = wealth_index(
        aligned_benchmark, initial_wealth=initial_wealth
    ).reindex(portfolio.wealth.index)
    if benchmark_wealth.isna().any():
        raise BenchmarkError("Benchmark wealth could not be aligned to the portfolio.")

    benchmark_performance = _benchmark_performance(
        benchmark_returns,
        benchmark_wealth,
        benchmark_name=resolved_name,
        risk_free_rate_annual=risk_free_rate_annual,
        periods_per_year=periods_per_year,
    )
    metrics = _relative_metrics(
        portfolio.portfolio_returns,
        benchmark_returns,
        portfolio.performance,
        benchmark_performance,
        portfolio.wealth,
        benchmark_wealth,
        risk_free_rate_annual=risk_free_rate_annual,
        periods_per_year=periods_per_year,
    )
    relative_wealth = (
        portfolio.wealth / benchmark_wealth.reindex(portfolio.wealth.index) - 1.0
    ).rename("relative_wealth")
    active_returns = (
        portfolio.portfolio_returns - benchmark_returns
    ).rename("active_return")
    warnings = _comparison_warnings(
        assets.index,
        benchmark_prices.index,
        common_index,
        excluded_asset,
        excluded_benchmark,
    )

    return BenchmarkComparison(
        portfolio=portfolio,
        benchmark_name=resolved_name,
        benchmark_is_synthetic=bool(benchmark_is_synthetic),
        benchmark_prices=aligned_benchmark,
        benchmark_returns=benchmark_returns.rename("benchmark"),
        benchmark_wealth=benchmark_wealth.rename("benchmark_wealth"),
        benchmark_performance=benchmark_performance,
        relative_wealth=relative_wealth,
        active_returns=active_returns,
        metrics=metrics,
        warnings=warnings,
        total_asset_observations=int(len(assets)),
        total_benchmark_observations=int(len(benchmark_prices)),
        excluded_asset_observations=excluded_asset,
        excluded_benchmark_observations=excluded_benchmark,
    )


def _aligned_return_pair(
    portfolio_returns: pd.Series | object,
    benchmark_returns: pd.Series | object,
) -> tuple[pd.Series, pd.Series]:
    """Validate two return series and align them by date when necessary."""
    if not isinstance(portfolio_returns, pd.Series):
        portfolio_returns = pd.Series(list(portfolio_returns), dtype="float64")
    if not isinstance(benchmark_returns, pd.Series):
        benchmark_returns = pd.Series(list(benchmark_returns), dtype="float64")

    portfolio = pd.to_numeric(portfolio_returns, errors="coerce").astype("float64")
    benchmark = pd.to_numeric(benchmark_returns, errors="coerce").astype("float64")

    if isinstance(portfolio.index, pd.DatetimeIndex) and isinstance(
        benchmark.index, pd.DatetimeIndex
    ):
        common = portfolio.index[portfolio.index.isin(benchmark.index)]
        portfolio = portfolio.loc[common]
        benchmark = benchmark.loc[common]
    elif not portfolio.index.equals(benchmark.index):
        raise BenchmarkError(
            "Return series must share an index or both use a DatetimeIndex."
        )

    if len(portfolio) != len(benchmark):
        raise BenchmarkError("Return series must contain the same number of observations.")
    if len(portfolio) < 2:
        raise InsufficientDataError(
            "Rolling comparison requires at least two aligned return observations."
        )
    if not np.isfinite(portfolio.to_numpy(dtype=float)).all():
        raise InvalidInputError("Portfolio returns contain missing or non-finite values.")
    if not np.isfinite(benchmark.to_numpy(dtype=float)).all():
        raise InvalidInputError("Benchmark returns contain missing or non-finite values.")
    return portfolio, benchmark


def rolling_benchmark_metrics(
    portfolio_returns: pd.Series | object,
    benchmark_returns: pd.Series | object,
    *,
    window: int = DEFAULT_ROLLING_WINDOW,
    periods_per_year: int = TRADING_PERIODS_PER_YEAR,
) -> pd.DataFrame:
    """Return no-lookahead rolling beta, tracking error, IR, and correlation.

    Each observation at date ``t`` uses only the most recent ``window`` aligned
    returns ending at ``t``. The first complete window is labelled at its final
    date; incomplete initial windows are omitted rather than filled.
    """
    if isinstance(window, bool) or not isinstance(window, int) or window < 2:
        raise BenchmarkError("window must be an integer of at least 2 observations.")
    if periods_per_year <= 0:
        raise BenchmarkError("periods_per_year must be a positive integer.")
    portfolio, benchmark = _aligned_return_pair(
        portfolio_returns, benchmark_returns
    )
    annualiser = math.sqrt(periods_per_year)

    records: list[dict[str, float]] = []
    record_index: list[object] = []
    for end in range(window, len(portfolio) + 1):
        portfolio_window = portfolio.iloc[end - window : end].to_numpy(dtype=float)
        benchmark_window = benchmark.iloc[end - window : end].to_numpy(dtype=float)
        active = portfolio_window - benchmark_window

        benchmark_variance = float(np.var(benchmark_window, ddof=1))
        beta = (
            float(np.cov(portfolio_window, benchmark_window, ddof=1)[0, 1])
            / benchmark_variance
            if math.isfinite(benchmark_variance)
            and benchmark_variance > _ZERO_VARIANCE_TOLERANCE
            else float("nan")
        )
        active_std = float(np.std(active, ddof=1))
        if math.isfinite(active_std):
            if active_std > _ZERO_STD_TOLERANCE:
                tracking_error = active_std * annualiser
                information_ratio = (
                    float(np.mean(active)) / active_std * annualiser
                )
            else:
                tracking_error = 0.0
                information_ratio = float("nan")
        else:
            tracking_error = float("nan")
            information_ratio = float("nan")
        portfolio_window_std = float(np.std(portfolio_window, ddof=1))
        correlation = (
            float(np.corrcoef(portfolio_window, benchmark_window)[0, 1])
            if math.isfinite(portfolio_window_std)
            and portfolio_window_std > _ZERO_STD_TOLERANCE
            and math.isfinite(benchmark_variance)
            and benchmark_variance > _ZERO_VARIANCE_TOLERANCE
            else float("nan")
        )
        records.append(
            {
                "beta": beta,
                "tracking_error": tracking_error,
                "information_ratio": information_ratio,
                "correlation": correlation,
            }
        )
        record_index.append(portfolio.index[end - 1])

    if isinstance(portfolio.index, pd.DatetimeIndex):
        index: pd.Index = pd.DatetimeIndex(record_index)
    else:
        index = pd.Index(record_index)
    frame = pd.DataFrame.from_records(
        records,
        index=index,
        columns=list(ROLLING_METRIC_COLUMNS),
    )
    return frame.astype("float64")
