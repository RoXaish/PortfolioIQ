"""Data contracts and deterministic synthetic demo dataset generation for PortfolioIQ.

Financial Data Contract (conventions for Phase 02+):
- Input data represents daily historical asset prices.
- CSV format: ``Date`` followed by one column per asset.
- Optional separate benchmark CSV is supported.
- Prices must be strictly positive and finite.
- Dates must be unique and chronologically ordered after validation.
- Adjusted or total-return-consistent price series are preferred; unadjusted price
  series omit dividends/splits and can understate total returns or distort jumps.
- Simple daily returns are calculated from consecutive valid observations; missing
  prices are never silently forward-filled.
- Volatility and Sharpe annualisation use 252 trading periods per year.
- CAGR is calculated using actual elapsed calendar time.
- Risk-free rate is configurable (annual rate) and converted to a geometrically
  equivalent daily rate.
- Portfolio weights are non-negative, sum to 1.0 (no short selling or leverage in MVP),
  and default portfolio calculations assume daily rebalancing.
- Portfolio and benchmark observations are aligned by date prior to comparison.
- Insufficient data, zero variance, and numerical edge cases are handled explicitly
  without silently fabricating financial results.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_DEMO_SEED = 42
DEFAULT_START_DATE = "2023-01-02"
DEFAULT_END_DATE = "2025-12-31"
DEFAULT_START_PRICE = 100.0
TRADING_DAYS_PER_YEAR = 252

SYNTHETIC_BENCHMARK_COLUMN = "SYNTH_NIFTY50"
SYNTHETIC_ASSET_COLUMNS: tuple[str, ...] = (
    "ALPHA_EQ",
    "BETA_VAL",
    "GAMMA_BND",
    "DELTA_GLD",
    "EPSILON_RE",
)
ALL_DEMO_COLUMNS: tuple[str, ...] = (*SYNTHETIC_ASSET_COLUMNS, SYNTHETIC_BENCHMARK_COLUMN)

SYNTHETIC_SERIES_DESCRIPTIONS: dict[str, str] = {
    "ALPHA_EQ": "Synthetic Growth Equity (fictional, high return / high volatility)",
    "BETA_VAL": "Synthetic Value Equity (fictional, moderate-high return / moderate volatility)",
    "GAMMA_BND": "Synthetic Sovereign Bond Proxy (fictional, low return / low volatility)",
    "DELTA_GLD": "Synthetic Precious Metal Proxy (fictional, defensive / low equity correlation)",
    "EPSILON_RE": "Synthetic Real Asset Proxy (fictional, moderate return / moderate-high vol)",
    "SYNTH_NIFTY50": (
        "Synthetic Nifty 50-Style Benchmark (fictional simulated index, NOT actual market data)"
    ),
}

DEFAULT_DEMO_CSV_PATH = Path(__file__).resolve().parent.parent / "data" / "demo_prices.csv"


def generate_demo_prices(
    seed: int = DEFAULT_DEMO_SEED,
    start_date: str = DEFAULT_START_DATE,
    end_date: str = DEFAULT_END_DATE,
    start_price: float = DEFAULT_START_PRICE,
) -> pd.DataFrame:
    """Generate a deterministic, synthetic multi-asset price dataset.

    All series are purely synthetic (fictional identifiers and simulated returns) and
    must not be interpreted as real Nifty 50 or stock market history.

    Parameters
    ----------
    seed:
        Random seed for reproducible generation.
    start_date:
        Inclusive start date for weekday (business-day) observations.
    end_date:
        Inclusive end date for weekday (business-day) observations.
    start_price:
        Consistent starting price for every synthetic series on the first date.

    Returns
    -------
    pd.DataFrame
        DataFrame with ``Date`` column (``datetime64[ns]``) followed by five synthetic
        asset columns and ``SYNTH_NIFTY50``.
    """
    if start_price <= 0 or not np.isfinite(start_price):
        raise ValueError("start_price must be positive and finite.")

    dates = pd.bdate_range(start=start_date, end=end_date, freq="B")
    n_days = len(dates)
    if n_days < 2:
        raise ValueError("Date range must contain at least two weekday observations.")

    rng = np.random.default_rng(seed)

    # Annualised expected log-drift and volatility per series:
    # [ALPHA_EQ, BETA_VAL, GAMMA_BND, DELTA_GLD, EPSILON_RE, SYNTH_NIFTY50]
    annual_mu = np.array([0.14, 0.10, 0.055, 0.075, 0.09, 0.115], dtype=float)
    annual_sigma = np.array([0.22, 0.16, 0.045, 0.13, 0.18, 0.165], dtype=float)

    # Positive-definite correlation matrix across the 6 synthetic series
    corr_matrix = np.array(
        [
            [1.00, 0.72, -0.12, 0.08, 0.55, 0.85],  # ALPHA_EQ
            [0.72, 1.00, -0.08, 0.10, 0.52, 0.82],  # BETA_VAL
            [-0.12, -0.08, 1.00, 0.20, 0.05, -0.10],  # GAMMA_BND
            [0.08, 0.10, 0.20, 1.00, 0.15, 0.09],  # DELTA_GLD
            [0.55, 0.52, 0.05, 0.15, 1.00, 0.62],  # EPSILON_RE
            [0.85, 0.82, -0.10, 0.09, 0.62, 1.00],  # SYNTH_NIFTY50
        ],
        dtype=float,
    )
    cholesky = np.linalg.cholesky(corr_matrix)

    dt = 1.0 / TRADING_DAYS_PER_YEAR
    daily_mu = annual_mu * dt
    daily_sigma = annual_sigma * np.sqrt(dt)

    # n_days - 1 return steps so day 0 is exactly start_price
    n_steps = n_days - 1
    z = rng.standard_normal(size=(n_steps, len(ALL_DEMO_COLUMNS)))
    correlated_shocks = z @ cholesky.T
    log_returns = daily_mu + correlated_shocks * daily_sigma

    # Inject a deterministic simulated market downturn (~10 weeks) in year 2
    downturn_start = min(280, max(10, n_steps // 3))
    downturn_end = min(n_steps, downturn_start + 50)
    if downturn_end > downturn_start:
        # Equity-heavy assets and synthetic benchmark experience drawdown & higher vol;
        # sovereign bond & gold proxies act defensively.
        downturn_drift_adj = np.array([-0.0045, -0.0035, 0.0006, 0.0010, -0.0032, -0.0040])
        downturn_vol_mult = np.array([1.45, 1.35, 1.05, 1.15, 1.35, 1.40])
        log_returns[downturn_start:downturn_end] = (
            daily_mu
            + downturn_drift_adj
            + correlated_shocks[downturn_start:downturn_end] * daily_sigma * downturn_vol_mult
        )

    zero_row = np.zeros((1, len(ALL_DEMO_COLUMNS)))
    cum_log_returns = np.vstack([zero_row, np.cumsum(log_returns, axis=0)])
    prices = np.round(start_price * np.exp(cum_log_returns), 2)

    df = pd.DataFrame(prices, columns=list(ALL_DEMO_COLUMNS))
    df.insert(0, "Date", dates)
    return df


def save_demo_prices(output_path: Path | str = DEFAULT_DEMO_CSV_PATH) -> Path:
    """Generate and persist the deterministic synthetic demo CSV."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df = generate_demo_prices()
    df.to_csv(path, index=False, date_format="%Y-%m-%d")
    return path


def load_demo_prices(csv_path: Path | str = DEFAULT_DEMO_CSV_PATH) -> pd.DataFrame:
    """Load the synthetic demo dataset from CSV with parsed dates."""
    df = pd.read_csv(csv_path, parse_dates=["Date"])
    return df


if __name__ == "__main__":
    written = save_demo_prices()
    print(f"Generated synthetic demo dataset at: {written}")
