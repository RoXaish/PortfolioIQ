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

import csv
import io
from dataclasses import dataclass
from pathlib import Path
from typing import Any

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

DATE_COLUMN = "Date"
BENCHMARK_TEMPLATE_FILENAME = "portfolioiq_benchmark_template.csv"
ASSET_PRICE_TEMPLATE_FILENAME = "portfolioiq_asset_prices_template.csv"
BENCHMARK_LABEL_OPTIONS: tuple[str, ...] = (
    "Nifty 50",
    "Nifty 50 TRI",
    "Custom Benchmark",
)

# Guard rails for uploaded/local CSV ingestion. These are intentionally generous for
# daily price history but protect the application from pathological inputs.
DEFAULT_MAX_UPLOAD_BYTES = 5 * 1024 * 1024
DEFAULT_MAX_COLUMNS = 200
DEFAULT_MAX_OBSERVATIONS = 100_000
DEFAULT_MIN_OBSERVATIONS = 2


class DataValidationError(ValueError):
    """Raised when price data fails validation.

    The message is intended to be user-facing and actionable.
    """


@dataclass(frozen=True)
class PriceDataset:
    """Validated price data plus an optional explicitly designated benchmark.

    ``prices`` always has a ``Date`` column followed by strictly positive, finite
    asset price columns, sorted chronologically. ``benchmark`` (when present) is a
    named price series indexed by date and is never included in ``asset_names``.
    """

    prices: pd.DataFrame
    benchmark: pd.Series | None = None
    source_name: str = ""
    is_synthetic: bool = False

    @property
    def asset_names(self) -> list[str]:
        """Return investable asset identifiers (excludes the Date column)."""
        return [column for column in self.prices.columns if column != DATE_COLUMN]

    @property
    def start_date(self) -> pd.Timestamp:
        """First observation date."""
        return pd.Timestamp(self.prices[DATE_COLUMN].iloc[0])

    @property
    def end_date(self) -> pd.Timestamp:
        """Last observation date."""
        return pd.Timestamp(self.prices[DATE_COLUMN].iloc[-1])

    @property
    def observation_count(self) -> int:
        """Number of price observations."""
        return int(len(self.prices))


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


def _read_source_bytes(source: Any, max_bytes: int) -> tuple[bytes, str]:
    """Read a CSV source into bytes while enforcing the upload size limit.

    Supported sources are local paths, raw bytes, and file-like objects (including
    Streamlit ``UploadedFile`` instances and ``io.BytesIO``).
    """
    if max_bytes <= 0:
        raise ValueError("max_bytes must be a positive integer.")

    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise DataValidationError(f"CSV file not found: {path}")
        if not path.is_file():
            raise DataValidationError(f"CSV source is not a file: {path}")
        size = path.stat().st_size
        if size == 0:
            raise DataValidationError(f"CSV file '{path.name}' is empty.")
        if size > max_bytes:
            raise DataValidationError(
                f"CSV file '{path.name}' is {size} bytes, exceeding the "
                f"{max_bytes}-byte upload limit."
            )
        try:
            return path.read_bytes(), path.name
        except OSError as exc:
            raise DataValidationError(f"Could not read CSV file '{path.name}': {exc}") from exc

    if isinstance(source, (bytes, bytearray)):
        data = bytes(source)
        name = "in-memory CSV"
    elif hasattr(source, "read"):
        name = str(getattr(source, "name", "uploaded CSV"))
        try:
            data = source.read()
        except Exception as exc:  # pragma: no cover - defensive for exotic file objects
            raise DataValidationError(f"Could not read uploaded CSV '{name}': {exc}") from exc
        if isinstance(data, str):
            data = data.encode("utf-8")
        if not isinstance(data, (bytes, bytearray)):
            raise DataValidationError(
                f"CSV source '{name}' did not provide text or binary content."
            )
        data = bytes(data)
    else:
        raise DataValidationError(
            "Unsupported CSV source. Provide a file path, raw bytes, or a file-like object."
        )

    if len(data) == 0:
        raise DataValidationError(f"CSV source '{name}' is empty.")
    if len(data) > max_bytes:
        raise DataValidationError(
            f"CSV source '{name}' is {len(data)} bytes, exceeding the "
            f"{max_bytes}-byte upload limit."
        )
    return data, name


def _parse_csv_bytes(data: bytes, name: str, max_columns: int) -> pd.DataFrame:
    """Parse CSV bytes and normalise column names, rejecting malformed inputs."""
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise DataValidationError(f"CSV '{name}' is not valid UTF-8 text.") from exc

    # Inspect the raw header and row widths before pandas can infer an index from
    # ragged rows (which would hide the structural problem).
    try:
        reader = csv.reader(io.StringIO(text))
        raw_header = next(reader, None)
        if not raw_header:
            raise DataValidationError(f"CSV '{name}' does not contain any data.")
        for row_number, row in enumerate(reader, start=2):
            if not row or (len(row) == 1 and row[0] == ""):
                continue
            if len(row) != len(raw_header):
                raise DataValidationError(
                    f"CSV '{name}' is malformed: row {row_number} has {len(row)} "
                    f"field(s) but the header has {len(raw_header)}."
                )
    except csv.Error as exc:
        raise DataValidationError(
            f"CSV '{name}' is malformed and could not be parsed: {exc}"
        ) from exc

    header = [str(column).strip() for column in raw_header]
    empty_columns = [index for index, column in enumerate(header) if column == ""]
    if empty_columns:
        raise DataValidationError(
            f"CSV '{name}' contains one or more blank column names at position(s) "
            f"{empty_columns}."
        )
    if len(header) != len(set(header)):
        duplicates = sorted({column for column in header if header.count(column) > 1})
        raise DataValidationError(
            f"CSV '{name}' contains duplicate column names: {duplicates}. "
            "Each asset and benchmark identifier must be unique."
        )
    if len(header) > max_columns:
        raise DataValidationError(
            f"CSV '{name}' contains {len(header)} columns, exceeding the maximum "
            f"of {max_columns} columns."
        )

    try:
        frame = pd.read_csv(io.BytesIO(data), encoding="utf-8-sig")
    except pd.errors.EmptyDataError as exc:
        raise DataValidationError(f"CSV '{name}' does not contain any data.") from exc
    except pd.errors.ParserError as exc:
        raise DataValidationError(
            f"CSV '{name}' is malformed and could not be parsed: {exc}"
        ) from exc

    if frame.shape[0] == 0:
        raise DataValidationError(f"CSV '{name}' contains no data rows.")
    if frame.shape[1] == 0:
        raise DataValidationError(f"CSV '{name}' contains no columns.")

    frame.columns = [str(column).strip() for column in frame.columns]
    return frame


def _resolve_date_column(frame: pd.DataFrame, name: str) -> pd.DataFrame:
    """Locate the Date column (case-insensitive) and standardise its name."""
    matches = [column for column in frame.columns if column.lower() == DATE_COLUMN.lower()]
    if not matches:
        raise DataValidationError(
            f"CSV '{name}' must contain a 'Date' column followed by asset price columns."
        )
    if len(matches) > 1:
        raise DataValidationError(
            f"CSV '{name}' contains multiple Date-like columns: {matches}. "
            "Use exactly one 'Date' column."
        )
    resolved = matches[0]
    if resolved != DATE_COLUMN:
        frame = frame.rename(columns={resolved: DATE_COLUMN})
    return frame


def _parse_dates(frame: pd.DataFrame, name: str) -> pd.DataFrame:
    """Parse and validate observation dates, rejecting missing and duplicate dates."""
    raw_dates = frame[DATE_COLUMN]
    try:
        parsed = pd.to_datetime(raw_dates, errors="coerce", format="mixed", utc=True)
    except (ValueError, TypeError) as exc:
        raise DataValidationError(
            f"CSV '{name}' contains dates that could not be parsed: {exc}"
        ) from exc
    parsed = parsed.dt.tz_localize(None).dt.normalize()

    invalid_mask = parsed.isna()
    if invalid_mask.any():
        examples = raw_dates[invalid_mask].astype(str).head(3).tolist()
        raise DataValidationError(
            f"CSV '{name}' contains {int(invalid_mask.sum())} missing or invalid "
            f"date value(s), for example: {examples}."
        )

    duplicate_mask = parsed.duplicated(keep=False)
    if duplicate_mask.any():
        duplicates = sorted(parsed[duplicate_mask].dt.strftime("%Y-%m-%d").unique().tolist())
        raise DataValidationError(
            f"CSV '{name}' contains duplicate observation dates: {duplicates[:5]}. "
            "Each date must appear exactly once."
        )

    result = frame.copy()
    result[DATE_COLUMN] = parsed
    return result


def _resolve_named_column(frame: pd.DataFrame, requested: str, role: str) -> str:
    """Resolve an explicitly designated column name, case-insensitively if needed."""
    if requested in frame.columns:
        return requested
    matches = [column for column in frame.columns if column.lower() == requested.lower()]
    if len(matches) == 1:
        return matches[0]
    raise DataValidationError(
        f"Designated {role} column '{requested}' was not found. "
        f"Available columns: {list(frame.columns)}."
    )


def _validate_price_columns(
    frame: pd.DataFrame, columns: list[str], name: str
) -> pd.DataFrame:
    """Validate that selected columns contain strictly positive, finite prices."""
    result = frame.copy()
    for column in columns:
        raw = frame[column]
        numeric = pd.to_numeric(raw, errors="coerce")

        non_numeric = raw.notna() & numeric.isna()
        if non_numeric.any():
            examples = raw[non_numeric].astype(str).head(3).tolist()
            raise DataValidationError(
                f"Column '{column}' contains {int(non_numeric.sum())} non-numeric "
                f"price value(s), for example: {examples}."
            )

        missing = numeric.isna()
        if missing.any():
            rows = (frame.index[missing] + 2).tolist()[:5]
            raise DataValidationError(
                f"Column '{column}' contains {int(missing.sum())} missing price "
                f"value(s) near CSV row(s) {rows}. Missing prices are not forward-filled."
            )

        values = numeric.to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise DataValidationError(
                f"Column '{column}' contains non-finite price value(s) (inf or -inf)."
            )
        if (values <= 0.0).any():
            raise DataValidationError(
                f"Column '{column}' contains non-positive price value(s). "
                "Prices must be strictly positive."
            )
        result[column] = numeric.astype(float)
    return result


def _enforce_dimension_limits(
    frame: pd.DataFrame,
    name: str,
    min_observations: int,
    max_observations: int,
) -> None:
    """Validate row-count limits for an ingested CSV."""
    if min_observations < 1:
        raise ValueError("min_observations must be at least 1.")
    if max_observations < min_observations:
        raise ValueError("max_observations must be >= min_observations.")
    count = len(frame)
    if count < min_observations:
        raise DataValidationError(
            f"CSV '{name}' contains only {count} observation(s); at least "
            f"{min_observations} are required."
        )
    if count > max_observations:
        raise DataValidationError(
            f"CSV '{name}' contains {count} observations, exceeding the maximum "
            f"of {max_observations} observations."
        )


def load_price_csv(
    source: Any,
    *,
    benchmark_column: str | None = None,
    is_synthetic: bool = False,
    max_bytes: int = DEFAULT_MAX_UPLOAD_BYTES,
    max_columns: int = DEFAULT_MAX_COLUMNS,
    max_observations: int = DEFAULT_MAX_OBSERVATIONS,
    min_observations: int = DEFAULT_MIN_OBSERVATIONS,
) -> PriceDataset:
    """Load and validate a daily asset-price CSV from a path, bytes, or file-like object.

    The expected format is a ``Date`` column followed by one or more asset price
    columns. When ``benchmark_column`` is explicitly provided, that column is removed
    from the investable asset set and returned separately as the benchmark. Uploaded
    data is never automatically assumed to be the Nifty 50 or any real index.

    Observations are sorted chronologically after validation. Missing prices are
    rejected rather than forward-filled, interpolated, or silently dropped.
    """
    data, name = _read_source_bytes(source, max_bytes)
    frame = _parse_csv_bytes(data, name, max_columns)
    frame = _resolve_date_column(frame, name)
    frame = _parse_dates(frame, name)

    benchmark_name: str | None = None
    if benchmark_column is not None and str(benchmark_column).strip():
        requested = str(benchmark_column).strip()
        if requested.lower() == DATE_COLUMN.lower():
            raise DataValidationError("The Date column cannot be used as a benchmark column.")
        benchmark_name = _resolve_named_column(frame, requested, "benchmark")

    asset_columns = [
        column for column in frame.columns if column != DATE_COLUMN and column != benchmark_name
    ]
    if not asset_columns:
        raise DataValidationError(
            f"CSV '{name}' must contain at least one asset price column in addition "
            "to the Date column."
        )

    price_columns = [*asset_columns]
    if benchmark_name is not None:
        price_columns.append(benchmark_name)
    frame = _validate_price_columns(frame, price_columns, name)
    _enforce_dimension_limits(frame, name, min_observations, max_observations)

    frame = frame.sort_values(DATE_COLUMN, kind="stable").reset_index(drop=True)
    prices = frame[[DATE_COLUMN, *asset_columns]].copy()

    benchmark: pd.Series | None = None
    if benchmark_name is not None:
        benchmark = frame.set_index(DATE_COLUMN)[benchmark_name].rename(benchmark_name)
        benchmark.index.name = DATE_COLUMN

    return PriceDataset(
        prices=prices,
        benchmark=benchmark,
        source_name=name,
        is_synthetic=is_synthetic,
    )


def benchmark_template_csv() -> str:
    """Return an illustrative, clearly generic benchmark CSV template.

    The values are placeholders only. They are not Nifty 50 data and must not be
    presented as actual index history.
    """
    dates = pd.bdate_range("2024-01-01", periods=5)
    frame = pd.DataFrame(
        {
            DATE_COLUMN: dates.strftime("%Y-%m-%d"),
            "BENCHMARK": [100.0, 100.5, 100.2, 101.1, 101.4],
        }
    )
    return frame.to_csv(index=False)


def asset_price_template_csv() -> str:
    """Return a clearly generic example asset-price CSV template."""
    dates = pd.bdate_range("2024-01-01", periods=5)
    frame = pd.DataFrame(
        {
            DATE_COLUMN: dates.strftime("%Y-%m-%d"),
            "ASSET_A": [100.0, 100.8, 100.3, 101.2, 101.5],
            "ASSET_B": [50.0, 50.2, 49.8, 50.4, 50.6],
        }
    )
    return frame.to_csv(index=False)


def load_benchmark_csv(
    source: Any,
    *,
    benchmark_column: str | None = None,
    max_bytes: int = DEFAULT_MAX_UPLOAD_BYTES,
    max_columns: int = DEFAULT_MAX_COLUMNS,
    max_observations: int = DEFAULT_MAX_OBSERVATIONS,
    min_observations: int = DEFAULT_MIN_OBSERVATIONS,
) -> pd.DataFrame:
    """Load and validate a separate benchmark CSV.

    Returns a DataFrame with ``Date`` and a single validated benchmark price column.
    If the file contains more than one price column, ``benchmark_column`` must be
    supplied to designate which series is the benchmark. A generic CSV is never
    assumed to represent the actual Nifty 50 index.
    """
    data, name = _read_source_bytes(source, max_bytes)
    frame = _parse_csv_bytes(data, name, max_columns)
    frame = _resolve_date_column(frame, name)
    frame = _parse_dates(frame, name)

    value_columns = [column for column in frame.columns if column != DATE_COLUMN]
    if not value_columns:
        raise DataValidationError(
            f"CSV '{name}' must contain exactly one benchmark price column besides 'Date'."
        )

    if benchmark_column is not None and str(benchmark_column).strip():
        requested = str(benchmark_column).strip()
        if requested.lower() == DATE_COLUMN.lower():
            raise DataValidationError("The Date column cannot be used as a benchmark column.")
        benchmark_name = _resolve_named_column(frame, requested, "benchmark")
    else:
        if len(value_columns) != 1:
            raise DataValidationError(
                f"CSV '{name}' contains multiple price columns {value_columns}. "
                "Provide benchmark_column to designate the benchmark series."
            )
        benchmark_name = value_columns[0]

    frame = _validate_price_columns(frame, [benchmark_name], name)
    _enforce_dimension_limits(frame, name, min_observations, max_observations)
    frame = frame[[DATE_COLUMN, benchmark_name]]
    return frame.sort_values(DATE_COLUMN, kind="stable").reset_index(drop=True)


def generate_demo_dataset() -> PriceDataset:
    """Build the in-memory synthetic demo dataset with a designated benchmark."""
    frame = generate_demo_prices()
    benchmark = frame.set_index(DATE_COLUMN)[SYNTHETIC_BENCHMARK_COLUMN].rename(
        SYNTHETIC_BENCHMARK_COLUMN
    )
    benchmark.index.name = DATE_COLUMN
    prices = frame[[DATE_COLUMN, *SYNTHETIC_ASSET_COLUMNS]].copy()
    return PriceDataset(
        prices=prices,
        benchmark=benchmark,
        source_name="synthetic demo (in-memory)",
        is_synthetic=True,
    )


def load_demo_dataset(csv_path: Path | str = DEFAULT_DEMO_CSV_PATH) -> PriceDataset:
    """Load the persisted synthetic demo dataset, falling back to generation."""
    path = Path(csv_path)
    if not path.exists():
        return generate_demo_dataset()
    return load_price_csv(
        path,
        benchmark_column=SYNTHETIC_BENCHMARK_COLUMN,
        is_synthetic=True,
    )


if __name__ == "__main__":
    written = save_demo_prices()
    print(f"Generated synthetic demo dataset at: {written}")
