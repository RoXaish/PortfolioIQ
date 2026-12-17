# PortfolioIQ — Investment Portfolio & Risk Analyzer

**Live application:** [https://portfolioiq-roxaish.streamlit.app/](https://portfolioiq-roxaish.streamlit.app/)

[![CI](https://github.com/RoXaish/PortfolioIQ/actions/workflows/ci.yml/badge.svg)](https://github.com/RoXaish/PortfolioIQ/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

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

## Feature Overview

### Implemented Features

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
- Constrained Markowitz mean-variance optimisation in `portfolioiq/optimization.py`:
  - Minimum-variance, maximum-return, maximum-Sharpe, and target-return portfolios.
  - Long-only, fully invested, sum-to-one weights with a configurable per-asset cap.
  - SciPy SLSQP with analytical gradients, deterministic multi-start for maximum Sharpe, and
    explicit rejection of failed or infeasible solutions.
  - Target-return efficient frontier with failed points excluded and incomplete frontiers disclosed.
  - Reproducible feasible random portfolios for frontier context (fixed seed `42`).
  - Current-versus-optimised model statistics, allocation, and risk-contribution comparisons.
- Date-aligned benchmark comparison in `portfolioiq/benchmark.py`:
  - Synthetic Nifty 50-style benchmark, in-file benchmark designation, and separate benchmark CSV
    upload, with Nifty 50, Nifty 50 TRI, and custom naming plus an explicit no-benchmark mode.
  - Alignment on common dates before returns are calculated, with excluded observation counts,
    comparison period reporting, insufficient-overlap errors, irregular-frequency warnings, and no
    forward-filling.
  - Relative metrics: normalised wealth, cumulative and annualised active return, tracking error,
    information ratio, beta, Jensen's alpha, R-squared, Pearson correlation, outperformance
    frequency, CAGR difference, and standard benchmark performance statistics.
  - No-look-ahead rolling beta, tracking error, information ratio, and correlation for 21, 63, 126,
    and 252 observations, with undefined windows left as gaps.
  - Downloadable illustrative benchmark CSV template; synthetic and uploaded-data disclosures.
- Market stress testing in `portfolioiq/stress.py`:
  - Editable hypothetical asset shocks, including uniform preset scenarios from `-50%` to `+15%`.
  - Portfolio impact, monetary gain/loss, remaining value, and per-asset contribution analysis.
  - Retrospective historical-period stress over the dataset's actual dates, with portfolio return,
    maximum drawdown, annualised volatility, worst single return, and asset returns.
  - Date-aligned benchmark statistics for the same common window, with insufficient-overlap
    disclosure instead of forward-filling.
  - Current-versus-optimised allocation comparison under identical shocks, using only a valid,
    non-stale optimisation result.
- Downloadable analysis reports in `portfolioiq/reports.py`:
  - Self-contained, printable HTML report with no external scripts, fonts, or network dependencies.
  - Individual CSV exports for allocation, performance history, financial metrics, risk
    contributions, correlation, benchmark comparison, optimised allocation, and stress testing.
  - Complete analysis ZIP archive containing the HTML report and every available CSV file.
  - HTML escaping for all user-supplied text and spreadsheet formula-injection protection for CSV
    cells, including asset names.
  - Reports are generated only on explicit request, are invalidated when the dataset, weights,
    risk-free rate, benchmark, optimisation, or stress inputs change, and exclude stale optimisation
    and benchmark results.
  - Downloadable example asset-price CSV template and concise in-app onboarding instructions.
- Streamlit dashboard with eight tabs (`Overview`, `Performance`, `Risk & Diversification`,
  `Portfolio Optimisation`, `Asset Analysis`, `Benchmark Comparison`, `Stress Testing`,
  `Reports & Downloads`), sidebar data-source/risk-free/portfolio/benchmark controls, editable
  custom allocation table with apply/reset and total/remaining feedback, an explicit
  optimisation-run workflow, apply/reset allocation actions, comparison KPIs,
  wealth/relative-wealth/drawdown/rolling charts, simulated INR investment value, and interactive
  Plotly charts.
- Streamlit application shell with demo mode, uploaded-CSV mode, validation feedback, dataset
  overview, configurable risk-free rate, onboarding guidance, and a per-asset metrics table.
- Foundation, ingestion, metrics, portfolio, optimisation, benchmark, stress, chart, report, and
  Streamlit `AppTest` suites.
- Ruff linting, pytest with coverage, and GitHub Actions CI.
- Deployment-ready configuration for Streamlit Community Cloud.

---

## Application Screenshots

Genuine screenshots of the running Streamlit application (captured with headless Chrome at
1440×1000):

| Tab | Screenshot |
| --- | --- |
| Overview | ![Overview](docs/screenshots/01-overview.png) |
| Performance | ![Performance](docs/screenshots/02-performance.png) |
| Risk & Diversification | ![Risk & Diversification](docs/screenshots/03-risk-diversification.png) |
| Portfolio Optimisation | ![Portfolio Optimisation](docs/screenshots/04-portfolio-optimisation.png) |
| Asset Analysis | ![Asset Analysis](docs/screenshots/05-asset-analysis.png) |
| Benchmark Comparison | ![Benchmark Comparison](docs/screenshots/06-benchmark-comparison.png) |
| Stress Testing | ![Stress Testing](docs/screenshots/07-stress-testing.png) |
| Reports & Downloads | ![Reports & Downloads](docs/screenshots/08-reports-downloads.png) |

Full-size PNGs are in [`docs/screenshots/`](docs/screenshots/).

---

## Technology Stack

| Layer | Technology |
| --- | --- |
| Language | Python 3.12 |
| Application | Streamlit 1.68.0 |
| Numerical computing | NumPy 2.5.5, SciPy 1.18.1 |
| Data handling | pandas 3.1.2 |
| Visualisation | Plotly 7.2.0 |
| Optimisation | SciPy SLSQP with analytical gradients |
| Testing | pytest 9.2.0, pytest-cov 7.1.0, Streamlit `AppTest` |
| Quality | Ruff 0.17.7, `pip check`, GitHub Actions CI |
| Deployment | Streamlit Community Cloud |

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

- **Template:** the sidebar provides a downloadable example asset-price CSV with generic
  `ASSET_A`/`ASSET_B` placeholder series, not real market data.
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
- Allocation donut chart and current-versus-optimised allocation bars.
- Percentage risk contribution, weight-versus-risk, and current-versus-optimised risk bars.
- Efficient frontier with the feasible random-portfolio cloud, current portfolio, optimised
  portfolio, and minimum-variance point highlighted.
- Pearson correlation heatmap with a **fixed `-1` to `+1` scale** centred at zero. Undefined
  correlations are left blank and labelled `N/A`, never replaced with zero.
- Hypothetical shock contribution bars, scaled to portfolio-impact percentage points.

### Assumptions and limitations
- Portfolio returns assume constant target weights with **daily rebalancing**.
- Transaction costs, taxes, slippage, bid-ask spreads, and market impact are excluded.
- The custom allocation editor is an educational what-if tool, not an optimiser.
- Implied currency labels are presentational; uploaded prices are not converted.
- The synthetic demo and any uploaded data are historical simulations, not forecasts.

---

## Portfolio Optimisation & Efficient Frontier

Optimisation lives in `portfolioiq/optimization.py` and is independent of Streamlit. It reuses the
same historical return and covariance conventions as the portfolio and risk modules.

### Estimator conventions
- **Expected returns:** `μ = mean(daily asset returns) * 252` (historical arithmetic estimate).
- **Covariance:** annualised sample covariance (`ddof=1`) of aligned daily asset returns.
- **Portfolio return:** `R_p = wᵀμ`.
- **Portfolio variance:** `σ²_p = wᵀΣw`.
- **Sharpe hurdle:** the geometrically equivalent daily risk-free rate multiplied by `252`, matching
  the historical Sharpe convention used elsewhere.
- Covariance matrices are validated for symmetry and positive semidefiniteness within a documented
  tolerance. They are never regularised or inverted.

### Constraints and solver
- Weights are long-only, finite, fully invested, and sum to `1.0` within a numerical tolerance.
- No leverage or short selling is permitted.
- A configurable per-asset cap `max_weight ∈ (0, 1]` is enforced. The problem is rejected as
  infeasible when `N * max_weight < 1`.
- SciPy **SLSQP** is used with analytical gradients. Solver failures raise explicit errors and are
  never returned as valid results.
- Maximum-Sharpe optimisation uses deterministic multi-start local optimisation. Global optimality
  is **not** guaranteed and results are labelled accordingly.
- Tiny numerical weight repairs are limited to a documented solver tolerance and disclosed in the
  result warnings. Material constraint violations are rejected.

### Strategies
| Strategy | Objective |
| --- | --- |
| Minimum variance | Minimise `wᵀΣw` subject to allocation constraints |
| Maximum return | Maximise `wᵀμ` subject to allocation constraints |
| Maximum Sharpe | Maximise `(wᵀμ - hurdle) / sqrt(wᵀΣw)` with deterministic multi-start |
| Target return | Minimise `wᵀΣw` subject to `wᵀμ = target` and allocation constraints |

### Efficient frontier
- Frontier points run from the minimum-variance expected return to the maximum feasible expected
  return, using minimum-variance target-return solves.
- Approximately 40 points are requested by default (configurable up to 500).
- Failed or duplicate points are excluded, never replaced or smoothed, and the result is explicitly
  marked incomplete when any requested point is missing.
- Reproducible feasible random portfolios (`seed=42`, 1,000 by default) provide visual context.

### Measured runtime benchmark
Measured locally on Windows with Python 3.12.4, NumPy 2.5.5, and SciPy 1.18.1, using synthetic
500-observation return panels. These are observed values, not guarantees, and exclude Streamlit UI
rendering.

| Assets | Min variance | Max Sharpe | 40-point frontier | 1,000 random portfolios | Total |
| --- | --- | --- | --- | --- | --- |
| 5 | 0.005 s | 0.027 s | 0.240 s | 0.257 s | 0.529 s |
| 20 | 0.014 s | 0.041 s | 0.412 s | 0.271 s | 0.739 s |
| 50 | 0.042 s | 0.164 s | 1.194 s | 0.276 s | 1.677 s |

### Dashboard workflow
- Optimisation runs **only** when the user clicks **Run Optimisation**; page reruns never trigger a
  solve automatically.
- Results are invalidated when the dataset, selected assets, risk-free rate, cap, strategy, or
  target changes. Stale results are hidden until the problem is re-run.
- Optimised weights are applied only through an explicit **Apply optimised allocation** action,
  which switches the dashboard to custom weights. **Reset to equal weights** restores equal
  weighting.
- The optimiser is an educational in-sample model tool. Its output is not a forecast, trading
  signal, or personalised investment recommendation.

### Assumptions and limitations
- Expected returns and covariances are in-sample historical estimates and are sensitive to the
  chosen period.
- Mean-variance optimisation assumes a single-period quadratic utility framework and can produce
  concentrated allocations when inputs are noisy or highly correlated.
- Transaction costs, taxes, rebalancing frictions, and estimation-error corrections are not modelled.

---

## Benchmark Comparison & Relative Performance Analytics

Benchmark analytics live in `portfolioiq/benchmark.py` and are independent of Streamlit. They reuse
the same simple-return, wealth, volatility, Sharpe, CAGR, and drawdown conventions as the metrics and
portfolio modules.

### Benchmark ingestion and naming
- The deterministic synthetic demo includes a **fictional Nifty 50-style benchmark**
  (`SYNTH_NIFTY50`). It is a simulation, not actual index history.
- An uploaded asset CSV may designate one of its columns as the benchmark. That column is excluded
  from the investable asset set.
- A separate benchmark CSV may be uploaded instead. If it contains several price columns, the
  benchmark column must be designated explicitly. A separate benchmark file takes precedence over an
  in-file benchmark column.
- The dashboard offers **Nifty 50**, **Nifty 50 TRI**, and **Custom Benchmark** labels. These are
  labels only: they never make uploaded series actual index data.
- **No-benchmark mode** disables comparison while leaving all portfolio analytics available.
- The sidebar provides a downloadable illustrative benchmark CSV template containing generic
  placeholder values, not real market data.
- Synthetic and uploaded benchmarks carry explicit disclosures in the application.

### Date alignment methodology
- Portfolio and benchmark prices are intersected on **common dates before returns are calculated**.
  Returns are then recalculated from those aligned prices, so both series cover identical intervals.
- Missing dates are **never** forward-filled, interpolated, or treated as zero returns.
- The comparison reports the retained common period and the number of excluded asset-only and
  benchmark-only observations.
- Fewer than **3 common price observations** raises an explicit insufficient-data error.
- A median calendar gap above three days triggers a non-daily-frequency warning because annualising
  with 252 periods may be approximate for such data.

### Relative performance metrics
| Metric | Formula / convention |
| --- | --- |
| Portfolio and benchmark returns | Simple returns from the date-aligned price series |
| Active return | `r_active,t = r_portfolio,t - r_benchmark,t` |
| Normalised wealth | Both series start at the same initial wealth on the first common date |
| Relative wealth | `portfolio_wealth / benchmark_wealth - 1` |
| Cumulative active return difference | `portfolio_total_return - benchmark_total_return` |
| Annualised arithmetic active return | `mean(active_returns) * 252` |
| Tracking error | `std(active_returns, ddof=1) * sqrt(252)` |
| Information ratio | `mean(active_returns) / std(active_returns, ddof=1) * sqrt(252)` |
| Beta | `cov(portfolio_returns, benchmark_returns, ddof=1) / var(benchmark_returns, ddof=1)` |
| Jensen's alpha | `[mean(r_p) - r_f,daily - beta * (mean(r_b) - r_f,daily)] * 252` |
| R-squared | Squared Pearson correlation of aligned returns |
| Pearson correlation | Correlation of aligned portfolio and benchmark returns |
| Outperformance frequency | Fraction of aligned observations where active return is positive |
| CAGR difference | `portfolio_CAGR - benchmark_CAGR` |

Standard benchmark statistics use the shared metrics engine: total return, CAGR, annualised
volatility, annualised Sharpe ratio, maximum drawdown, arithmetic annualised return, and observation
count. Undefined statistics (for example beta or the information ratio when the relevant variance is
zero) are `NaN` and displayed as `N/A`; they are never replaced with zero or infinity. Tiny
floating-point variance is treated as zero so numerical noise does not produce spurious ratios.

### Rolling analytics
- Rolling beta, tracking error, information ratio, and correlation are available for **21, 63, 126,
  and 252** observation windows.
- Each point uses only the trailing window ending on that date, so there is **no look-ahead leakage**.
- Incomplete initial windows are omitted rather than padded. Undefined windows remain gaps (shown as
  `N/A`), never zero.

### Dashboard workflow
- The **Benchmark Comparison** tab shows comparison KPIs, portfolio-versus-benchmark wealth, relative
  wealth, comparative drawdowns, a risk-return comparison table, and a rolling-analytics selector.
- Alignment warnings and excluded-date counts are displayed above the comparison.
- Comparison results are recomputed from the current allocation and risk-free rate on every run, so
  changing weights, asset selection, or the risk-free rate updates the benchmark tab immediately.
  No stale benchmark result is cached.
- Benchmark comparison is descriptive historical analysis, not a forecast or personalised investment
  recommendation.

### Assumptions and limitations
- A benchmark label is **not** proof that a series is an actual index. Users are responsible for
  supplying data they are entitled to use.
- Relative metrics are in-sample historical estimates and are sensitive to the chosen comparison
  period.
- Beta, alpha, correlation, and R-squared assume a stable linear relationship over the period, which
  may not hold.
- Alignment can shorten the analysis period when the two series have different calendars.
- Non-daily observations make 252-period annualisation approximate.
- No paid market-data APIs, external market-data dependencies, or fabricated actual market data are
  used.

---

## Market Stress Testing & Scenario Analysis

Stress testing lives in `portfolioiq/stress.py` and is independent of Streamlit. It provides two
deliberately separate workflows: **hypothetical instantaneous shocks** and **retrospective
historical-period analysis**. Neither workflow is a forecast, a probability model, or an advisory
recommendation.

### Hypothetical shocks
- Every selected asset receives an editable percentage shock. Preset scenarios apply the same shock
  to all assets: mild correction `-10%`, market correction `-20%`, severe crash `-35%`, extreme
  stress `-50%`, and market recovery `+15%`. A custom scenario allows independent asset shocks.
- Shocks are decimals and must be finite and greater than `-100%`; complete loss (`-100%`) is
  permitted. Assets, labels, and weights must match the current portfolio exactly. Sequence shocks
  are aligned positionally to the current weight order, while labelled shocks are aligned by label.
- Calculations use the current target weights:

| Concept | Formula / convention |
| --- | --- |
| Asset shock contribution | `c_i = w_i * s_i` |
| Portfolio impact | `impact = sum(c_i)`; one-time, not compounded |
| Monetary change | `initial_investment * impact` |
| Remaining value | `initial_investment * (1 + impact)` |

- Zero-weight assets contribute zero and are still displayed. Reordering labelled shocks never
  changes the result. Inputs are never normalised, clipped, or mutated.
- The dashboard displays the portfolio impact, monetary gain/loss, remaining simulated value, and a
  per-asset contribution chart, plus a table of all predefined uniform scenarios.
- When a valid optimisation result matches the current dataset, selected assets, and risk-free rate,
  the same shocks are applied to the optimised weights for a current-versus-optimised comparison.
  Stale optimisation results are never used.

### Historical-period stress
- The user selects a start and end date within the dataset's actual range. The window is restricted
  to the selected assets, and prices are never filled, interpolated, or fabricated.
- At least two aligned price observations are required. Portfolio returns are simple returns with
  constant target weights and daily rebalancing, matching the rest of the application.
- The analysis reports the horizon portfolio return, maximum drawdown, annualised volatility
  (252 periods), worst single return, starting/ending simulated values, and per-asset returns. With
  only one return observation, annualised volatility is undefined and displayed as `N/A`.
- If a benchmark is designated, benchmark statistics are calculated only on dates common to the
  portfolio and benchmark. Insufficient overlap is disclosed instead of being filled. The benchmark
  is displayed as supplied and is never assumed to be an actual market index.
- Historical analysis applies **today's** target weights retrospectively; it is not a replay of the
  holdings that existed during the period.

### Dashboard workflow
- The **Stress Testing** tab offers hypothetical and historical modes, with editable shocks,
  scenario presets, stress KPIs, contribution charts, and a predefined-scenario comparison table.
- Hypothetical results update immediately from the current allocation because they do not require a
  historical fit. Historical results also recompute from the current allocation and risk-free rate.
- All results carry explicit educational-use and no-forecast disclosures.

### Assumptions and limitations
- Hypothetical scenarios are deterministic what-if calculations, **not** probabilistic projections.
  No Monte Carlo simulation, Value at Risk (VaR), or Conditional VaR (CVaR) is calculated.
- Shocks are one-time moves and do not model path dependency, volatility changes, correlation
  regime shifts, liquidity, or compounding within the scenario.
- Historical stress is in-sample and sensitive to the chosen window, which may be short or
  unrepresentative.
- Transaction costs, taxes, slippage, and rebalancing frictions are excluded.
- Past performance, real or synthetic, is not indicative of future results. Scenario shocks are
  assumptions, not predictions.

---

## Downloadable Reports & Exports

Report generation lives in `portfolioiq/reports.py` and is independent of Streamlit. It consumes
validated analytics results and never reads uploaded files or writes to disk.

### Available exports
| Artifact | Contents |
| --- | --- |
| HTML report | Self-contained, printable analysis report covering metadata, allocation, performance, asset metrics, risk and diversification, benchmark comparison, optimisation, stress testing, methodology, and disclaimers |
| `portfolio_allocation.csv` | Asset, target weight, and allocated value |
| `portfolio_performance_history.csv` | Date, portfolio return, wealth index, and simulated value |
| `financial_metrics.csv` | Portfolio and per-asset metrics with explicit units |
| `risk_contributions.csv` | Weight, volatility, marginal/component/percentage risk contributions |
| `correlation_matrix.csv` | Pearson correlation matrix with an asset index column |
| `benchmark_comparison.csv` | Benchmark metadata and relative performance metrics (only when current) |
| `optimised_allocation.csv` | Current versus optimised weights and changes (only when valid) |
| `stress_testing.csv` | Stress scenario summary and per-asset details (only when current) |
| ZIP archive | The HTML report plus every available CSV file |

### Generation and invalidation
- Exports are built **only** when the user clicks **Generate Reports & Downloads**. No report is
  created on page load or automatic rerun.
- Generated artifacts are held in session state and invalidated when the dataset, selected assets,
  weights, initial investment, risk-free rate, benchmark comparison, optimisation result, or stress
  result changes.
- Stale benchmark and optimisation results are never included. A report includes optimisation output
  only when it matches the current dataset, selected assets, and risk-free rate.
- The Reports tab previews which sections and CSV files are currently available before generation.

### Security and rendering
- All user-supplied text is HTML-escaped before it is inserted into the report.
- CSV cells beginning with `=`, `+`, `-`, or `@` (or a leading tab/carriage return) are prefixed
  with an apostrophe to prevent spreadsheet formula injection, including asset names.
- The HTML report contains no scripts, external links, remote fonts, or `@import` rules. Printing
  relies on the browser's native print/Save-as-PDF support; no PDF library is used.
- Exports are generated entirely in memory and are never written to the filesystem.

### Assumptions and limitations
- The HTML report is printable but is not a pixel-perfect paginated PDF.
- Report contents reflect the current in-memory analysis; historical report versions are not stored.
- Reports include the same educational-use disclaimers as the dashboard and are not investment
  advice.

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
│   ├── optimization.py        # Constrained optimisation, frontier, random portfolios
│   ├── benchmark.py           # Date alignment, relative metrics, rolling analytics
│   ├── stress.py              # Hypothetical cuts and historical-period stress analysis
│   ├── charts.py              # Plotly figure builders
│   └── reports.py             # HTML, CSV, and ZIP report exports
├── data/
│   └── demo_prices.csv        # Persisted deterministic synthetic dataset
├── tests/
│   ├── __init__.py
│   ├── test_foundation.py     # Package, dataset, and app dashboard tests
│   ├── test_data.py           # CSV ingestion and validation tests
│   ├── test_metrics.py        # Financial metric tests
│   ├── test_portfolio.py      # Allocation, portfolio performance, and risk tests
│   ├── test_optimization.py   # Optimisation, constraints, and frontier tests
│   ├── test_benchmark.py      # Alignment, relative metrics, and rolling tests
│   ├── test_stress.py         # Hypothetical shocks, historical stress, and edge cases
│   ├── test_reports.py        # HTML, CSV, ZIP, escaping, and invalidation tests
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

## Security & Privacy

- PortfolioIQ stores no user accounts, credentials, portfolio data, or analytics results on a
  server. Uploads and generated reports exist only in the current Streamlit session.
- CSV uploads are validated locally and are never sent to an external API or third-party service.
- Report exports are generated in memory and are never written to the filesystem.
- User-supplied text is HTML-escaped in reports, and CSV cells are protected against spreadsheet
  formula injection.
- The HTML report contains no scripts, remote fonts, or external network references.
- No paid market-data APIs, API keys, or secrets are required or committed to the repository.
- The bundled demonstration dataset and benchmark are synthetic and contain no private data.
- Streamlit usage telemetry is disabled in `.streamlit/config.toml`.

---

## Public Deployment

PortfolioIQ is deployed publicly on Streamlit Community Cloud's free tier.

- **Live application URL:** https://portfolioiq-roxaish.streamlit.app/
- **Repository:** https://github.com/RoXaish/PortfolioIQ
- **Entry point:** `app.py`
- **Branch:** `main`
- **Python:** 3.12
- **Subdomain:** `portfolioiq-roxaish` (the preferred `portfolioiq` subdomain is owned by an
  unrelated Streamlit application).

### Deploy your own copy

1. Sign in to [Streamlit Community Cloud](https://share.streamlit.io) with GitHub.
2. Select **Create app**, then choose **Yup, I have an app**.
3. Use repository `RoXaish/PortfolioIQ`, branch `main`, and main file path `app.py`.
4. Select Python 3.12 in advanced settings and choose an available subdomain.
5. No secrets or environment variables are required; the synthetic demo dataset is bundled.
6. Deploy; the public app should load with the synthetic demo dataset and all eight dashboard tabs.

---

## Tests, Linting & Coverage

```powershell
pytest
ruff check .
pip check
pytest --cov=portfolioiq --cov-report=term-missing
```

The test suite contains **446 passing tests** with **98% overall coverage** and **98% coverage
for `portfolioiq/reports.py`**. These figures are measured locally on Windows with Python 3.12.4,
and the same Ruff, `pip check`, and full-coverage pytest commands run in GitHub Actions CI.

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

Portfolio optimisation, benchmark comparison, stress testing, and downloadable reports are in-sample
educational modelling tools, not forecasts or advisory systems. Reports describe the current analysis
and do not constitute investment advice. Past performance, real or synthetic, is not indicative of
future results, and optimised weights are not investment recommendations.
