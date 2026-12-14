# PortfolioIQ — Investment Portfolio & Risk Analyzer

**Project 52 — Week 03** | Phase 03: Portfolio Construction & Risk Analytics Dashboard

PortfolioIQ is a transparent, mathematically grounded financial analytics application built with
Python and Streamlit to help users understand portfolio performance, investment risk,
diversification, and asset allocation.

---

## Problem Statement

Individual investors and learners often evaluate portfolios using fragmented spreadsheets or
opaque black-box tools that hide key assumptions (such as annualisation factors, rebalancing
frequency, missing-data handling, or risk-free rate conventions). PortfolioIQ provides a clean,
reproducible, open-source analytics environment where every calculation convention is explicit
and verifiable.

---

## Current Status vs. Planned Functionality

### Implemented (Phases 01–03)
- Modular `portfolioiq` package (`data`, `metrics`, `portfolio`, `optimization`, `benchmark`,
  `stress`, `charts`, `reports`).
- Reproducible, deterministic synthetic demonstration dataset (`data/demo_prices.csv`) with five
  fictional assets and one synthetic Nifty 50-style benchmark.
- Validated CSV ingestion for local files, raw bytes, file-like objects, Streamlit uploads, and
  separate benchmark files.
- Financial metrics engine: simple and cumulative returns, wealth index, total return, CAGR,
  annualised volatility, annualised Sharpe ratio, drawdown path, maximum drawdown, covariance
  matrix, and Pearson correlation matrix.
- Portfolio construction and analytics:
  - Validated long-only target weights (finite, in `[0, 1]`, summing to 1 within a documented
    tolerance) with equal-weight and custom percentage allocation modes.
  - Daily-rebalanced portfolio returns and a baseline-inclusive wealth index.
  - Portfolio-level total return, CAGR, annualised volatility, Sharpe ratio, maximum drawdown, and
    a historical arithmetic annualised return estimate.
  - Annualised covariance, correlation, marginal/component/percentage risk contributions,
    diversification ratio, Herfindahl-Hirschman index (HHI), and effective number of holdings.
  - Label-based weight alignment; invalid allocations are rejected, never silently normalised.
- Streamlit dashboard with four tabs (`Overview`, `Performance`, `Risk & Diversification`,
  `Asset Analysis`), sidebar data-source/risk-free/portfolio controls, editable custom allocation
  table with apply/reset and total/remaining feedback, simulated INR investment value, and
  interactive Plotly charts.
- Streamlit application shell with demo mode, uploaded-CSV mode, validation feedback, dataset
  overview, configurable risk-free rate, and a per-asset metrics table.
- Foundation, ingestion, metrics, portfolio, chart, and Streamlit `AppTest` test suites.
- Ruff linting, pytest with coverage, and GitHub Actions CI.

### Planned for Phase 04+ (Not Yet Implemented)
1. Constrained portfolio optimisation (long-only, sum-to-one) and efficient frontier.
2. Benchmark comparison (alpha, beta, tracking error, information ratio).
3. Historical and hypothetical market stress testing.
4. Downloadable reports and full report exports.
5. Public deployment hardening and additional production concerns.

---

## Supported CSV Format

Asset prices are supplied as daily observations with a `Date` column followed by one or more asset
price columns:

```csv
Date,ALPHA_EQ,BETA_VAL,GAMMA_BND
2023-01-02,100.00,100.00,100.00
2023-01-03,100.48,99.53,100.22
2023-01-04,100.71,99.45,100.23
```

- **Benchmark in the same file:** provide a benchmark column name in the sidebar. That column is
  designated as the benchmark and excluded from the investable asset set.
- **Separate benchmark file:** upload a CSV with `Date` plus one benchmark column, or specify which
  column is the benchmark when several are present:

```csv
Date,MY_BENCHMARK
2023-01-02,100.00
2023-01-03,99.19
```

- Dates must be unique and are sorted chronologically after validation.
- An uploaded benchmark is **never** automatically treated as the actual Nifty 50 or any real
  index. The designation must be made explicitly by the user.

---

## Data Validation Rules

Ingestion rejects data rather than silently repairing it:

- Empty files, header-only files, and files with no data rows.
- Missing `Date` column or multiple Date-like columns.
- Missing, invalid, or duplicate observation dates.
- Duplicate asset or column names.
- Malformed or ragged CSV rows.
- Non-numeric price values.
- Missing prices (never forward-filled, interpolated, or silently dropped).
- Zero, negative, `inf`, and `-inf` prices.
- Datasets below the minimum observation count.
- Uploads exceeding the size limit (5 MB) or the column/observation limits (200 columns,
  100,000 observations).
- UTF-8 BOM and surrounding column-name whitespace are handled.
- Errors are reported with actionable, user-facing messages.

**Trading-frequency assumption:** input data is treated as daily observations. Returns are computed
from consecutive valid daily observations. Missing trading dates are never interpreted as zero
returns.

---

## Implemented Financial Metrics

All functions live in `portfolioiq/metrics.py`, are independent of Streamlit, and store returns and
percentage-based metrics as **decimals** (e.g. `0.05` means 5%). Percentages are formatted only at
the presentation layer.

| Metric | Formula / convention |
| --- | --- |
| Simple periodic return | `r[t] = P[t] / P[t-1] - 1` |
| Cumulative return | `prod(1 + r[t]) - 1` |
| Wealth index | `P[t] / P[0] * initial_wealth` (initial wealth = 100 by default; includes the first observation) |
| Total return | `Final price / Initial price - 1` |
| CAGR | `(Final wealth / Initial wealth) ** (1 / elapsed_years) - 1`, using actual elapsed calendar time and 365.25 days/year |
| Annualised volatility | `std(daily returns, ddof=1) * sqrt(252)` |
| Annualised Sharpe ratio | `mean(daily excess) / std(daily excess, ddof=1) * sqrt(252)` with `daily_rf = (1 + annual_rf) ** (1/252) - 1` |
| Drawdown series | `wealth / running_peak - 1` |
| Maximum drawdown | Minimum of the drawdown series (negative or zero) |
| Covariance matrix | Sample covariance (`ddof=1`) of aligned daily returns, optionally `* 252` |
| Correlation matrix | Pearson correlation of aligned daily returns |

### Conventions
- **Annualisation:** volatility and Sharpe use **252 trading periods per year**. CAGR uses actual
  elapsed calendar time (365.25 days/year), not the number of rows.
- **Risk-free rate:** configurable annual rate, converted to a geometrically equivalent daily rate.
  Rates less than or equal to `-100%` are rejected. The default `6%` in the application is an
  **illustrative assumption**, not a verified current market rate.
- **Drawdown sign:** drawdowns are negative (or zero) decimals. Maximum drawdown is therefore
  negative (e.g. `-0.10` for a 10% peak-to-trough decline).
- **Undefined metrics:** constant-return series have zero volatility and an **undefined** Sharpe
  ratio (`NaN`, displayed as `N/A`). Correlation with a constant series is also `NaN`. Undefined
  values are never replaced with a misleading zero or infinity.
- **Insufficient data:** return-based metrics require at least two prices; the summary reports
  `NaN` when fewer observations are available.
- **Non-finite inputs:** missing, infinite, zero, or negative prices are rejected explicitly.

### Adjusted-price limitation
Adjusted or total-return-consistent price series are preferred. Unadjusted prices omit
dividends and corporate actions, which can understate total returns or create artificial price
jumps around splits and bonus issues. PortfolioIQ does not adjust prices itself and does not infer
corporate actions.

### Undefined metric representation
Internally, undefined metrics are `NaN`. In the Streamlit table they are shown as `N/A`.
Returns, volatility, and drawdown are displayed as percentages; the Sharpe ratio is displayed as a
decimal ratio (e.g. `0.85`).

---

## Portfolio Construction & Risk Analytics

Portfolio analytics live in `portfolioiq/portfolio.py` and are independent of Streamlit. Weights
are aligned to asset returns by **label**, never by positional order.

### Allocation rules
- Weights are long-only, finite, in `[0, 1]`, and sum to `1.0` within `WEIGHT_TOLERANCE = 1e-9`.
- Zero weights are permitted. Negative weights, leverage, missing assets, unknown assets, duplicate
  labels, and non-finite values are rejected with explicit errors.
- Invalid allocations are **never** silently normalised or redistributed.
- Equal weight assigns `1 / N` to each selected asset.
- The custom allocation editor works in percentages, displays the current total and remaining
  unallocated percentage, and only applies weights after explicit user confirmation.

### Return and wealth conventions
| Concept | Formula / convention |
| --- | --- |
| Portfolio daily return | `r_p,t = sum(w_i * r_i,t)` with constant target weights and **daily rebalancing** |
| Portfolio wealth | `W_t = W_{t-1} * (1 + r_p,t)`, starting at `100` (or the configured initial wealth) |
| Baseline | The first price observation is included as the wealth baseline at the first price date |
| Portfolio total return | `W_final / W_initial - 1` |
| Portfolio CAGR | Portfolio wealth CAGR using actual elapsed calendar time (365.25 days/year) |
| Historical arithmetic annualised return | `mean(daily portfolio returns) * 252` — a historical estimate, not a forecast and not CAGR |
| Portfolio volatility | `std(daily portfolio returns, ddof=1) * sqrt(252)` |
| Portfolio Sharpe | Portfolio returns and wealth only, using the geometrically equivalent daily risk-free rate |

Portfolio metrics are calculated from **portfolio-level** returns and wealth. They are not weighted
averages of individual asset metrics.

### Risk and diversification
| Concept | Formula / convention |
| --- | --- |
| Covariance matrix | Sample covariance (`ddof=1`) of aligned daily asset returns, annualised by `* 252` |
| Portfolio variance | `wᵀ Σ w` using the annualised covariance matrix |
| Portfolio volatility | `sqrt(wᵀ Σ w)` |
| Marginal risk contribution | `MRC = (Σ w) / σ_p` |
| Component risk contribution | `CRC_i = w_i * MRC_i`; components sum to `σ_p` |
| Percentage risk contribution | `PRC_i = CRC_i / σ_p`; percentages sum to `1` (100%) |
| Diversification ratio | `sum(w_i * σ_i) / σ_p` |
| HHI | `sum(w_i²)` |
| Effective holdings | `1 / HHI` |

Negative risk contributions are preserved. A zero-volatility portfolio has undefined (`NaN`)
marginal, component, percentage, and diversification-ratio values, displayed as `N/A`; they are not
replaced with zero. HHI and effective holdings measure **allocation concentration**, which is
distinct from actual risk diversification.

### Dashboard charts
All chart builders live in `portfolioiq/charts.py`, are independent of Streamlit, return
`plotly.graph_objects.Figure` objects, and include hover details for exact values and dates:
- Portfolio wealth index and simulated investment value.
- Normalised asset performance (base 100).
- Portfolio drawdown and daily return distribution.
- Allocation donut chart.
- Percentage risk contribution and weight-versus-risk comparison bars.
- Pearson correlation heatmap with a **fixed `-1` to `+1` scale** centred at zero. Undefined
  correlations are left blank and labelled `N/A`, never replaced with zero.

### Assumptions and limitations
- Portfolio returns assume constant target weights with **daily rebalancing**.
- Transaction costs, taxes, slippage, bid-ask spreads, and market impact are excluded.
- The custom allocation editor is an educational what-if tool, not an optimiser.
- Implied currency labels are presentational; uploaded prices are not converted.
- The synthetic demo and any uploaded data are historical simulations, not forecasts.

---

## Architecture

```text
PortfolioIQ/
├── app.py                     # Streamlit application entry point
├── portfolioiq/
│   ├── __init__.py
│   ├── data.py                # CSV ingestion, validation, demo data generation
│   ├── metrics.py             # Returns, risk, drawdown, covariance, summary
│   ├── portfolio.py           # Weights, portfolio returns/wealth, risk analytics
│   ├── optimization.py        # Planned: constrained optimisation & frontier
│   ├── benchmark.py           # Planned: benchmark alignment & comparison
│   ├── stress.py              # Planned: stress testing
│   ├── charts.py              # Plotly figure builders
│   └── reports.py             # Planned: downloadable reports
├── data/
│   └── demo_prices.csv        # Persisted deterministic synthetic dataset
├── tests/
│   ├── __init__.py
│   ├── test_foundation.py     # Package, dataset, and app dashboard tests
│   ├── test_data.py           # CSV ingestion and validation tests
│   ├── test_metrics.py        # Financial metric tests
│   ├── test_portfolio.py      # Allocation, portfolio performance, and risk tests
│   └── test_charts.py         # Plotly chart builder tests
├── .streamlit/
│   └── config.toml
├── .github/
│   └── workflows/ci.yml
├── .gitignore
├── requirements.txt           # Pinned runtime dependencies
├── requirements-dev.txt       # Pinned development dependencies
├── pyproject.toml
├── README.md
└── LICENSE
```

---

## Installation

PortfolioIQ targets **Python 3.12** (the pinned NumPy and SciPy releases require Python 3.12+).

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt -r requirements-dev.txt
```

---

## Local Execution

```powershell
streamlit run app.py
```

Regenerate the deterministic synthetic demo dataset:

```powershell
python -m portfolioiq.data
```

---

## Tests, Linting & Coverage

```powershell
pytest
ruff check .
pytest --cov=portfolioiq --cov-report=term-missing
```

---

## Synthetic Data Disclosure

The included dataset (`data/demo_prices.csv`) is **100% synthetic**, generated deterministically
with a fixed random seed (`seed=42`) using correlated geometric random walks and a simulated
market downturn.

- All asset identifiers (`ALPHA_EQ`, `BETA_VAL`, `GAMMA_BND`, `DELTA_GLD`, `EPSILON_RE`) and the
  benchmark (`SYNTH_NIFTY50`) are **fictional**.
- They do **not** represent actual Nifty 50 index levels, real equities, or historical market
  performance.
- Synthetic data is always identified as such in the application.

---

## Limitations & Educational Disclaimer

PortfolioIQ is intended strictly for **educational and informational purposes**. It does not
constitute financial advice, investment advice, or personalised investment recommendations. Past
performance—real or synthetic—is not indicative of future results.

Portfolio optimisation, efficient-frontier construction, benchmark comparison, stress testing, and
downloadable report exports are **not implemented** in Phase 03 and remain planned for later
phases. The application is a historical simulation tool, not a trading or advisory system.
