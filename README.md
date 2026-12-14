# PortfolioIQ — Investment Portfolio & Risk Analyzer

**Project 52 — Week 02** | Phase 01: Foundation and Architecture

PortfolioIQ is a transparent, mathematically grounded financial analytics application built with Python and Streamlit to help users understand portfolio performance, investment risk, diversification, and asset allocation.

---

## Problem Statement

Individual investors and learners often evaluate portfolios using fragmented spreadsheets or opaque black-box tools that hide key assumptions (such as annualisation factors, rebalancing frequency, missing-data handling, or risk-free rate conventions). PortfolioIQ provides a clean, reproducible, open-source analytics environment where every calculation convention is explicit and verifiable.

---

## Current Status vs. Planned Functionality

### Implemented in Phase 01 (Current)
- Modular `portfolioiq` Python package skeleton (`data`, `metrics`, `portfolio`, `optimization`, `benchmark`, `stress`, `charts`, `reports`).
- Reproducible, deterministic synthetic demonstration dataset (`data/demo_prices.csv`) generated via `portfolioiq/data.py`.
- Minimal Streamlit application shell (`app.py`) with:
  - PortfolioIQ branding and finance-oriented theme (`.streamlit/config.toml`).
  - Sidebar switching between **Synthetic Demo Mode** and **Upload Historical CSV**.
  - Preview of the synthetic dataset and series dictionary.
  - Educational-use disclaimer and explicit Phase 01 status notice.
- Foundation test suite (`tests/test_foundation.py`) including Streamlit `AppTest` startup verification.
- Ruff linting and pytest configuration (`pyproject.toml`) with GitHub Actions CI (`.github/workflows/ci.yml`).

### Planned for Phase 02+ (Not Yet Implemented)
1. Historical cumulative returns and CAGR.
2. Annualised volatility and Sharpe ratio.
3. Maximum drawdown and drawdown visualisation.
4. Covariance matrix and correlation heatmap.
5. Constrained portfolio optimisation (long-only, sum-to-one) and efficient frontier visualisation.
6. Nifty 50 / custom benchmark comparison (alpha, beta, tracking error, information ratio).
7. Historical and hypothetical market stress testing.
8. Full Financial Data Contract validation for uploaded asset and benchmark CSVs.
9. Downloadable analysis reports.

---

## Architecture

```text
PortfolioIQ/
├── app.py                     # Streamlit application entry point (Phase 01 shell)
├── portfolioiq/
│   ├── __init__.py
│   ├── data.py                # Data contracts & deterministic synthetic demo generator
│   ├── metrics.py             # Planned: return, volatility, Sharpe, drawdown metrics
│   ├── portfolio.py           # Planned: portfolio weights & daily rebalancing logic
│   ├── optimization.py        # Planned: constrained Markowitz optimisation & frontier
│   ├── benchmark.py           # Planned: benchmark date alignment & comparison
│   ├── stress.py              # Planned: historical & hypothetical stress testing
│   ├── charts.py              # Planned: Plotly visualisations
│   └── reports.py             # Planned: downloadable analysis reports
├── data/
│   └── demo_prices.csv        # Persisted deterministic synthetic dataset
├── tests/
│   ├── __init__.py
│   └── test_foundation.py     # Phase 01 foundation & AppTest suite
├── .streamlit/
│   └── config.toml            # Streamlit theme & browser configuration
├── .github/
│   └── workflows/
│       └── ci.yml             # GitHub Actions CI (Ruff + pytest)
├── .gitignore
├── requirements.txt           # Pinned runtime dependencies
├── requirements-dev.txt       # Pinned development dependencies
├── pyproject.toml             # Project metadata, Ruff, and pytest config
├── README.md
└── LICENSE                    # MIT License
```

---

## Installation

1. Clone the repository and navigate to the project directory.
2. Create and activate a Python 3.11+ virtual environment:

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

3. Install runtime and development dependencies:

   ```powershell
   pip install -r requirements.txt -r requirements-dev.txt
   ```

---

## Local Execution

Run the Streamlit application locally:

```powershell
streamlit run app.py
```

To regenerate the deterministic synthetic demo dataset (`data/demo_prices.csv`):

```powershell
python -m portfolioiq.data
```

---

## Test & Lint Execution

Run the test suite:

```powershell
pytest
```

Run Ruff linting:

```powershell
ruff check .
```

---

## Financial Calculation Conventions (Data Contract)

All future analytical phases adhere to the following documented conventions:

- **Input Data**: Daily historical asset prices in CSV format (`Date` column followed by one column per asset). An optional separate benchmark CSV is supported.
- **Price Validity**: Prices must be strictly positive and finite. Dates must be unique and chronologically ordered after validation.
- **Adjusted Prices**: Adjusted or total-return-consistent price series are preferred. Unadjusted prices omit dividends/corporate actions and can understate total returns or introduce artificial price jumps.
- **Returns & Missing Data**: Simple daily returns are calculated from consecutive valid observations. Missing prices are never silently forward-filled.
- **Annualisation**: Volatility and Sharpe ratio annualisation use **252 trading periods per year**. CAGR uses **actual elapsed calendar time**.
- **Risk-Free Rate**: Configurable annual rate, converted to a geometrically equivalent daily risk-free rate.
- **Portfolio Constraints & Rebalancing**: Weights must be non-negative and sum to `1.0` (no short selling or leverage in the MVP). Default portfolio calculations assume **daily rebalancing**.
- **Benchmark Alignment**: Portfolio and benchmark observations are aligned by date before comparison.
- **Edge Cases**: Insufficient data, zero variance, and numerical edge cases are handled explicitly; financial results are never silently fabricated.

---

## Synthetic Data Disclosure

The included dataset (`data/demo_prices.csv`) is **100% synthetic**, generated deterministically with a fixed random seed (`seed=42`) using correlated geometric random walks and a simulated multi-week market downturn.

- All asset identifiers (`ALPHA_EQ`, `BETA_VAL`, `GAMMA_BND`, `DELTA_GLD`, `EPSILON_RE`) and the benchmark (`SYNTH_NIFTY50`) are **fictional**.
- They do **not** represent actual Nifty 50 index levels, real equities, or historical market performance.

---

## Limitations & Educational Disclaimer

PortfolioIQ is intended strictly for **educational and informational purposes**. It does not constitute financial advice, investment advice, or personalised investment recommendations. Past performance—real or synthetic—is not indicative of future results.
