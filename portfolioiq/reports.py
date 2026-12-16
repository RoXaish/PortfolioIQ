"""Self-contained HTML, CSV, and ZIP report exports for PortfolioIQ.

The report layer is independent of Streamlit. It only consumes validated
calculation results and never reads raw uploaded files or writes to disk.
"""

from __future__ import annotations

import csv
import html
import io
import math
import zipfile
from dataclasses import dataclass
from datetime import UTC, datetime
from numbers import Real
from typing import Any

import pandas as pd

from portfolioiq.benchmark import BenchmarkComparison
from portfolioiq.optimization import OptimizationResult
from portfolioiq.portfolio import PortfolioAnalysis

REPORT_FILENAME = "portfolioiq_analysis.html"
ZIP_FILENAME = "portfolioiq_analysis.zip"
ALLOCATION_FILENAME = "portfolio_allocation.csv"
PERFORMANCE_HISTORY_FILENAME = "portfolio_performance_history.csv"
FINANCIAL_METRICS_FILENAME = "financial_metrics.csv"
RISK_CONTRIBUTIONS_FILENAME = "risk_contributions.csv"
CORRELATION_FILENAME = "correlation_matrix.csv"
BENCHMARK_FILENAME = "benchmark_comparison.csv"
OPTIMISED_ALLOCATION_FILENAME = "optimised_allocation.csv"
STRESS_FILENAME = "stress_testing.csv"

HYPOTHETICAL_MODE_LABEL = "Hypothetical shock"
HISTORICAL_MODE_LABEL = "Historical period"


class ReportError(ValueError):
    """Raised when report inputs cannot produce a valid export."""


@dataclass(frozen=True)
class StressReportData:
    """Stress-testing output prepared for report rendering."""

    mode: str
    title: str
    summary: pd.Series
    details: pd.DataFrame
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class OptimisationReportData:
    """Validated optimisation output included only when it is not stale."""

    result: OptimizationResult
    optimised_analysis: PortfolioAnalysis
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class ReportExportBundle:
    """In-memory report artifacts prepared for explicit downloads."""

    html: bytes
    csv_exports: dict[str, bytes]
    zip_archive: bytes


@dataclass(frozen=True)
class ReportContext:
    """All validated values required to generate one analysis report."""

    source_name: str
    is_synthetic: bool
    analysis: PortfolioAnalysis
    initial_investment: float
    risk_free_rate_pct: float
    asset_metrics: pd.DataFrame | None = None
    benchmark_comparison: BenchmarkComparison | None = None
    optimisation: OptimisationReportData | None = None
    stress: StressReportData | None = None
    generated_at: datetime | None = None


_STRESS_SUMMARY_SPECS: dict[str, tuple[str, str]] = {
    "portfolio_impact": ("Portfolio impact", "percent"),
    "monetary_change": ("Estimated gain / loss", "currency"),
    "remaining_value": ("Remaining portfolio value", "currency"),
    "initial_investment": ("Initial hypothetical investment", "currency"),
    "portfolio_return": ("Portfolio return", "percent"),
    "max_drawdown": ("Maximum drawdown", "percent"),
    "annualised_volatility": ("Annualised volatility", "percent"),
    "worst_return": ("Worst single return", "percent"),
    "starting_value": ("Starting value", "currency"),
    "ending_value": ("Ending value", "currency"),
    "observation_count": ("Price observations", "count"),
    "start_date": ("Start date", "date"),
    "end_date": ("End date", "date"),
    "benchmark_name": ("Benchmark", "text"),
    "benchmark_return": ("Benchmark return", "percent"),
    "benchmark_max_drawdown": ("Benchmark maximum drawdown", "percent"),
    "benchmark_observations": ("Aligned benchmark observations", "count"),
}

_STRESS_DETAIL_SPECS: dict[str, tuple[str, str]] = {
    "Asset": ("Asset", "text"),
    "Shock": ("Shock", "percent"),
    "Contribution": ("Portfolio impact contribution", "percent"),
    "Return": ("Return", "percent"),
}


def _number(value: Any) -> float:
    """Convert one value to a float, returning NaN when it is missing."""
    if value is None:
        return float("nan")
    try:
        if pd.isna(value):
            return float("nan")
    except (TypeError, ValueError):
        return float("nan")
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def _format_percent(value: Any) -> str:
    number = _number(value)
    return "N/A" if math.isnan(number) else f"{number * 100.0:.2f}%"


def _format_currency(value: Any) -> str:
    number = _number(value)
    return "N/A" if math.isnan(number) else f"INR {number:,.0f}"


def _format_ratio(value: Any) -> str:
    number = _number(value)
    return "N/A" if math.isnan(number) else f"{number:.2f}"


def _format_count(value: Any) -> str:
    number = _number(value)
    return "N/A" if math.isnan(number) else f"{int(number):,}"


def _format_date(value: Any) -> str:
    if value is None:
        return "N/A"
    try:
        timestamp = pd.Timestamp(value)
    except (TypeError, ValueError):
        return "N/A"
    if pd.isna(timestamp):
        return "N/A"
    return timestamp.date().isoformat()


def _format_by_unit(value: Any, unit: str) -> str:
    if unit == "percent":
        return _format_percent(value)
    if unit == "currency":
        return _format_currency(value)
    if unit == "ratio":
        return _format_ratio(value)
    if unit == "count":
        return _format_count(value)
    if unit == "date":
        return _format_date(value)
    if value is None or _number_missing(value):
        return "N/A"
    return _escape(value)


def _number_missing(value: Any) -> bool:
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _escape(value: Any) -> str:
    if value is None or _number_missing(value):
        return "N/A"
    return html.escape(str(value), quote=True)


def _table(headers: list[str], rows: list[list[str]], *, class_name: str) -> str:
    head = "".join(f"<th>{_escape(header)}</th>" for header in headers)
    body = "".join(
        "<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>" for row in rows
    )
    return (
        f'<table class="{class_name}"><thead><tr>{head}</tr></thead>'
        f"<tbody>{body}</tbody></table>"
    )


def _metric_table(rows: list[tuple[str, str]]) -> str:
    return _table(
        ["Metric", "Value"],
        [[label, value] for label, value in rows],
        class_name="metric-table",
    )


def _generated_at(context: ReportContext) -> datetime:
    value = context.generated_at
    if value is None:
        return datetime.now(UTC)
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def _generated_label(context: ReportContext) -> str:
    return _generated_at(context).strftime("%Y-%m-%d %H:%M UTC")


def _initial_and_ending_values(context: ReportContext) -> tuple[float, float]:
    wealth = context.analysis.wealth
    if len(wealth) == 0:
        return context.initial_investment, context.initial_investment
    ratio = float(wealth.iloc[-1]) / float(wealth.iloc[0])
    return context.initial_investment, context.initial_investment * ratio


def _allocation_rows(context: ReportContext) -> list[list[str]]:
    rows = []
    for asset, weight in context.analysis.weights.items():
        rows.append(
            [
                _escape(asset),
                _format_percent(weight),
                _format_currency(float(weight) * context.initial_investment),
            ]
        )
    return rows


def _performance_rows(context: ReportContext) -> list[tuple[str, str]]:
    performance = context.analysis.performance
    start_value, end_value = _initial_and_ending_values(context)
    return [
        ("Initial hypothetical investment", _format_currency(start_value)),
        ("Ending simulated value", _format_currency(end_value)),
        ("Total return", _format_percent(performance["total_return"])),
        ("CAGR", _format_percent(performance["cagr"])),
        (
            "Annualised volatility",
            _format_percent(performance["annualised_volatility"]),
        ),
        ("Annualised Sharpe ratio", _format_ratio(performance["annualised_sharpe"])),
        ("Maximum drawdown", _format_percent(performance["max_drawdown"])),
        (
            "Arithmetic annualised return",
            _format_percent(performance["arithmetic_annualised_return"]),
        ),
        (
            "Return observations",
            _format_count(performance["return_observations"]),
        ),
    ]


def _asset_metric_rows(context: ReportContext) -> list[list[str]]:
    summary = context.asset_metrics
    if summary is None or summary.empty:
        return []
    rows = []
    for asset, row in summary.iterrows():
        rows.append(
            [
                _escape(asset),
                _format_percent(row.get("total_return")),
                _format_percent(row.get("cagr")),
                _format_percent(row.get("annualised_volatility")),
                _format_ratio(row.get("annualised_sharpe")),
                _format_percent(row.get("max_drawdown")),
                _format_count(row.get("return_observations")),
            ]
        )
    return rows


def _risk_rows(context: ReportContext) -> list[tuple[str, str]]:
    analysis = context.analysis
    hhi = float(analysis.concentration["hhi"])
    effective = float(analysis.concentration["effective_holdings"])
    return [
        ("Number of assets", str(len(analysis.weights))),
        (
            "Largest allocation",
            _format_percent(float(analysis.weights.max())),
        ),
        ("Diversification ratio", _format_ratio(analysis.diversification_ratio)),
        ("HHI", f"{hhi:.4f}"),
        ("Effective holdings", f"{effective:.2f}"),
    ]


def _risk_contribution_rows(context: ReportContext) -> list[list[str]]:
    contributions = context.analysis.risk_contributions
    rows = []
    for asset, row in contributions.iterrows():
        rows.append(
            [
                _escape(asset),
                _format_percent(row.get("weight")),
                _format_percent(row.get("annualised_volatility")),
                _format_ratio(row.get("marginal_risk_contribution")),
                _format_ratio(row.get("component_risk_contribution")),
                _format_percent(row.get("percent_risk_contribution")),
            ]
        )
    return rows


def _correlation_rows(context: ReportContext) -> list[list[str]]:
    correlation = context.analysis.correlation
    rows = []
    for asset, row in correlation.iterrows():
        rows.append(
            [_escape(asset)]
            + [
                "N/A" if _number_missing(value) else f"{float(value):.4f}"
                for value in row.to_numpy(dtype=float)
            ]
        )
    return rows


def _benchmark_rows(comparison: BenchmarkComparison) -> list[list[str]]:
    metrics = comparison.metrics
    rows = [
        [
            "Total return",
            _format_percent(metrics["portfolio_total_return"]),
            _format_percent(metrics["benchmark_total_return"]),
            _format_percent(metrics["cumulative_active_return_difference"]),
        ],
        [
            "CAGR",
            _format_percent(metrics["portfolio_cagr"]),
            _format_percent(metrics["benchmark_cagr"]),
            _format_percent(metrics["cagr_difference"]),
        ],
        [
            "Annualised volatility",
            _format_percent(metrics["portfolio_annualised_volatility"]),
            _format_percent(metrics["benchmark_annualised_volatility"]),
            "N/A",
        ],
        [
            "Annualised Sharpe ratio",
            _format_ratio(metrics["portfolio_annualised_sharpe"]),
            _format_ratio(metrics["benchmark_annualised_sharpe"]),
            "N/A",
        ],
        [
            "Maximum drawdown",
            _format_percent(metrics["portfolio_max_drawdown"]),
            _format_percent(metrics["benchmark_max_drawdown"]),
            _format_percent(
                float(metrics["portfolio_max_drawdown"])
                - float(metrics["benchmark_max_drawdown"])
            ),
        ],
        [
            "Annualised active return",
            _format_percent(metrics["annualised_active_return"]),
            "N/A",
            "N/A",
        ],
        ["Tracking error", _format_percent(metrics["tracking_error"]), "N/A", "N/A"],
        [
            "Information ratio",
            _format_ratio(metrics["information_ratio"]),
            "N/A",
            "N/A",
        ],
        ["Beta", _format_ratio(metrics["beta"]), "N/A", "N/A"],
        ["Jensen's alpha", _format_percent(metrics["jensen_alpha"]), "N/A", "N/A"],
        ["R-squared", _format_ratio(metrics["r_squared"]), "N/A", "N/A"],
        ["Pearson correlation", _format_ratio(metrics["correlation"]), "N/A", "N/A"],
        [
            "Outperformance frequency",
            _format_percent(metrics["outperformance_frequency"]),
            "N/A",
            "N/A",
        ],
        [
            "Relative wealth",
            _format_percent(metrics["relative_wealth"]),
            "N/A",
            "N/A",
        ],
    ]
    return rows


def _optimisation_rows(context: ReportContext) -> list[list[str]]:
    optimisation = context.optimisation
    if optimisation is None:
        return []
    analysis = context.analysis
    result = optimisation.result
    rows = []
    for asset, current_weight in analysis.weights.items():
        optimised_weight = float(result.weights.get(asset, float("nan")))
        rows.append(
            [
                _escape(asset),
                _format_percent(current_weight),
                _format_percent(optimised_weight),
                _format_percent(optimised_weight - float(current_weight)),
            ]
        )
    return rows


def _stress_metric_rows(stress: StressReportData) -> list[tuple[str, str]]:
    rows = []
    for key, value in stress.summary.items():
        spec = _STRESS_SUMMARY_SPECS.get(str(key))
        if spec is None:
            label = str(key)
            unit = "text"
        else:
            label, unit = spec
        rows.append((_escape(label), _format_by_unit(value, unit)))
    return rows


def _stress_detail_table(stress: StressReportData) -> list[list[str]]:
    rows = []
    for _, row in stress.details.iterrows():
        cells = []
        for column in stress.details.columns:
            spec = _STRESS_DETAIL_SPECS.get(str(column))
            unit = spec[1] if spec is not None else "text"
            cells.append(_format_by_unit(row[column], unit))
        rows.append(cells)
    return rows


def _stress_detail_headers(stress: StressReportData) -> list[str]:
    headers = []
    for column in stress.details.columns:
        spec = _STRESS_DETAIL_SPECS.get(str(column))
        if spec is None:
            headers.append(str(column))
        elif spec[1] == "percent":
            headers.append(f"{spec[0]} (%)")
        else:
            headers.append(spec[0])
    return headers


def describe_report_contents(context: ReportContext) -> pd.DataFrame:
    """Describe included and unavailable report sections for UI previews."""
    asset_available = context.asset_metrics is not None and not context.asset_metrics.empty
    benchmark_available = context.benchmark_comparison is not None
    optimisation_available = context.optimisation is not None
    stress_available = context.stress is not None
    rows = [
        ["Overview", "Yes", "Source, dates, and report timestamp."],
        ["Portfolio allocation", "Yes", "Current target weights and allocated values."],
        ["Performance metrics", "Yes", "Portfolio-level performance and simulated values."],
        [
            "Individual asset metrics",
            "Yes" if asset_available else "No",
            "Included for all investable assets."
            if asset_available
            else "Asset metrics are unavailable for this dataset.",
        ],
        ["Risk and diversification", "Yes", "Concentration and risk-contribution statistics."],
        [
            "Benchmark comparison",
            "Yes" if benchmark_available else "No",
            "Included because a current benchmark comparison is available."
            if benchmark_available
            else "No valid benchmark comparison is available.",
        ],
        [
            "Optimisation results",
            "Yes" if optimisation_available else "No",
            "Only a valid, non-stale optimisation result is included."
            if optimisation_available
            else "Run a valid optimisation to include this section.",
        ],
        [
            "Stress-testing results",
            "Yes" if stress_available else "No",
            "The current stress-test view is included."
            if stress_available
            else "Run a stress scenario or historical period to include this section.",
        ],
        ["Methodology and disclaimers", "Yes", "Assumptions, limitations, and disclosures."],
    ]
    return pd.DataFrame(rows, columns=["Section", "Included", "Notes"])


def generate_html_report(context: ReportContext) -> str:
    """Build a self-contained, printable HTML analysis report."""
    analysis = context.analysis
    if not isinstance(analysis, PortfolioAnalysis):
        raise ReportError("analysis must be a PortfolioAnalysis instance.")
    if not math.isfinite(context.initial_investment) or context.initial_investment <= 0:
        raise ReportError("initial_investment must be positive and finite.")

    source_kind = (
        "Synthetic demonstration data (fictional simulation)"
        if context.is_synthetic
        else "User-supplied historical data (not independently verified)"
    )
    source_name = context.source_name or "Unnamed data source"
    period = (
        f"{_format_date(analysis.start_date)} to {_format_date(analysis.end_date)}"
    )
    generated = _generated_label(context)

    allocation_table = _table(
        ["Asset", "Weight", "Allocated value"],
        _allocation_rows(context),
        class_name="data-table",
    )
    performance_table = _metric_table(_performance_rows(context))
    asset_rows = _asset_metric_rows(context)
    asset_section = (
        _table(
            [
                "Asset",
                "Total Return",
                "CAGR",
                "Annualised Volatility",
                "Sharpe Ratio",
                "Maximum Drawdown",
                "Observations",
            ],
            asset_rows,
            class_name="data-table",
        )
        if asset_rows
        else "<p>Individual asset metrics are unavailable for this dataset.</p>"
    )
    risk_table = _metric_table(_risk_rows(context))
    risk_contribution_table = _table(
        [
            "Asset",
            "Weight",
            "Annualised Volatility",
            "Marginal Risk Contribution",
            "Component Risk Contribution",
            "Percentage Risk Contribution",
        ],
        _risk_contribution_rows(context),
        class_name="data-table",
    )
    correlation_headers = ["Asset"] + [str(asset) for asset in analysis.correlation.columns]
    correlation_table = _table(
        correlation_headers,
        _correlation_rows(context),
        class_name="data-table compact-table",
    )

    benchmark_section = (
        "<p>No current benchmark comparison is available. "
        "No stale benchmark result is included.</p>"
    )
    if context.benchmark_comparison is not None:
        comparison = context.benchmark_comparison
        source = (
            "fictional synthetic benchmark (not actual index history)"
            if comparison.benchmark_is_synthetic
            else "user-supplied benchmark shown as provided"
        )
        benchmark_section = (
            f"<p><strong>{_escape(comparison.benchmark_name)}</strong> — {_escape(source)}. "
            f"Aligned period: {_format_date(comparison.start_date)} to "
            f"{_format_date(comparison.end_date)}. Aligned price observations: "
            f"{_format_count(comparison.aligned_price_observations)}.</p>"
            + _table(
                ["Metric", "Portfolio", "Benchmark", "Difference"],
                _benchmark_rows(comparison),
                class_name="data-table",
            )
            + "".join(f'<p class="warning">{_escape(item)}</p>' for item in comparison.warnings)
        )

    optimisation_section = (
        "<p>No valid optimisation result is available. Stale optimisation results are excluded.</p>"
    )
    if context.optimisation is not None:
        optimisation = context.optimisation
        result = optimisation.result
        target = (
            "N/A"
            if result.target_return is None
            else _format_percent(result.target_return)
        )
        optimisation_section = (
            _metric_table(
                [
                    ("Strategy", _escape(result.strategy)),
                    ("Expected annual return", _format_percent(result.expected_return)),
                    ("Expected annual volatility", _format_percent(result.volatility)),
                    ("Expected Sharpe ratio", _format_ratio(result.sharpe_ratio)),
                    ("Target annual return", target),
                    ("Maximum asset weight", _format_percent(result.max_weight)),
                    ("Solver status", _escape(result.solver_status)),
                ]
            )
            + _table(
                ["Asset", "Current Weight", "Optimised Weight", "Change"],
                _optimisation_rows(context),
                class_name="data-table",
            )
            + "".join(
                f'<p class="warning">{_escape(item)}</p>'
                for item in (*result.warnings, *optimisation.warnings)
            )
        )

    stress_section = (
        "<p>No current stress-testing result is available. Run a hypothetical or historical "
        "scenario before generating the report.</p>"
    )
    if context.stress is not None:
        stress = context.stress
        stress_section = (
            f"<h3>{_escape(stress.title)}</h3>"
            f"<p>Mode: {_escape(stress.mode)}.</p>"
            + _metric_table(_stress_metric_rows(stress))
            + _table(
                _stress_detail_headers(stress),
                _stress_detail_table(stress),
                class_name="data-table",
            )
            + "".join(f'<p class="warning">{_escape(item)}</p>' for item in stress.warnings)
        )

    optional_notes = []
    if context.benchmark_comparison is None:
        optional_notes.append("Benchmark comparison is not included.")
    if context.optimisation is None:
        optional_notes.append("Optimisation results are not included.")
    if context.stress is None:
        optional_notes.append("Stress-testing results are not included.")
    unavailable_html = (
        "<p>" + " ".join(_escape(note) for note in optional_notes) + "</p>"
        if optional_notes
        else ""
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PortfolioIQ Analysis Report</title>
<style>
:root {{
  color-scheme: light;
  --ink: #17202a;
  --muted: #5b6773;
  --navy: #1f3a5f;
  --accent: #0f766e;
  --line: #d9e1e8;
  --surface: #f5f8fa;
  --warning: #8a4b08;
}}
* {{ box-sizing: border-box; }}
body {{
  margin: 0;
  padding: 32px;
  background: #eef3f7;
  color: var(--ink);
  font-family: Georgia, "Times New Roman", serif;
  line-height: 1.55;
}}
.report {{
  max-width: 1100px;
  margin: 0 auto;
  background: #ffffff;
  border: 1px solid var(--line);
  border-radius: 10px;
  padding: 40px 48px;
  box-shadow: 0 8px 28px rgba(23, 32, 42, 0.08);
}}
header {{
  border-bottom: 4px solid var(--navy);
  padding-bottom: 20px;
  margin-bottom: 28px;
}}
.brand {{
  margin: 0;
  color: var(--navy);
  font-family: Arial, Helvetica, sans-serif;
  font-size: 34px;
  letter-spacing: 0.4px;
}}
.subtitle {{ margin: 4px 0 0; color: var(--muted); font-size: 15px; }}
.meta {{
  margin-top: 18px;
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 8px 28px;
  font-size: 14px;
}}
.meta div {{ border-bottom: 1px dotted var(--line); padding-bottom: 6px; }}
.meta strong {{ color: var(--navy); }}
section {{ margin: 30px 0; page-break-inside: avoid; }}
h2 {{
  color: var(--navy);
  font-family: Arial, Helvetica, sans-serif;
  font-size: 21px;
  margin: 0 0 12px;
  padding-bottom: 6px;
  border-bottom: 2px solid var(--accent);
}}
h3 {{ color: var(--navy); font-size: 17px; margin: 18px 0 8px; }}
p {{ margin: 8px 0; }}
table {{ width: 100%; border-collapse: collapse; margin: 12px 0 18px; font-size: 13px; }}
th, td {{
  border: 1px solid var(--line);
  padding: 8px 10px;
  text-align: left;
  vertical-align: top;
}}
th {{ background: var(--surface); color: var(--navy); font-family: Arial, Helvetica, sans-serif; }}
tbody tr:nth-child(even) {{ background: #fbfcfd; }}
.metric-table th:last-child, .metric-table td:last-child {{
  text-align: right;
  white-space: nowrap;
}}
.data-table td:not(:first-child) {{ text-align: right; }}
.compact-table {{ font-size: 12px; }}
.warning {{ color: var(--warning); font-size: 13px; }}
.note {{ color: var(--muted); font-size: 13px; }}
.disclaimer {{
  background: var(--surface);
  border-left: 4px solid var(--navy);
  padding: 14px 18px;
  font-size: 13px;
}}
ul {{ margin: 8px 0 12px 22px; padding: 0; }}
li {{ margin: 4px 0; }}
footer {{
  margin-top: 34px;
  padding-top: 14px;
  border-top: 1px solid var(--line);
  color: var(--muted);
  font-size: 12px;
}}
@media (max-width: 720px) {{
  body {{ padding: 10px; overflow-x: hidden; }}
  .report {{ padding: 22px 18px; width: 100%; overflow-x: hidden; }}
  .meta {{ grid-template-columns: 1fr; overflow-wrap: anywhere; }}
  h1, .subtitle, h2, h3, p {{ overflow-wrap: anywhere; }}
  table {{ display: block; width: 100%; overflow-x: auto; }}
}}
@media print {{
  body {{ background: #ffffff; padding: 0; }}
  .report {{ border: 0; box-shadow: none; max-width: none; padding: 0; }}
  section {{ page-break-inside: avoid; }}
  thead {{ display: table-header-group; }}
  footer {{ position: static; }}
}}
</style>
</head>
<body>
<main class="report">
<header>
  <h1 class="brand">PortfolioIQ</h1>
  <p class="subtitle">Investment Portfolio &amp; Risk Analyzer — Analysis Report</p>
  <div class="meta">
    <div><strong>Generated:</strong> {_escape(generated)}</div>
    <div><strong>Data source:</strong> {_escape(source_name)}</div>
    <div><strong>Source type:</strong> {_escape(source_kind)}</div>
    <div><strong>Analysis period:</strong> {_escape(period)}</div>
    <div><strong>Risk-free assumption:</strong>
    {_format_percent(context.risk_free_rate_pct / 100.0)}</div>
    <div><strong>Reporting currency:</strong> INR (presentational)</div>
  </div>
</header>

<section>
  <h2>Portfolio Allocation</h2>
  <p>Target weights are shown with the hypothetical initial investment of
  {_format_currency(context.initial_investment)} allocated proportionally.</p>
  {allocation_table}
</section>

<section>
  <h2>Portfolio Performance</h2>
  {performance_table}
</section>

<section>
  <h2>Individual Asset Metrics</h2>
  {asset_section}
</section>

<section>
  <h2>Risk &amp; Diversification</h2>
  {risk_table}
  <h3>Risk Contributions</h3>
  {risk_contribution_table}
  <h3>Correlation Matrix</h3>
  {correlation_table}
</section>

<section>
  <h2>Benchmark Comparison</h2>
  {benchmark_section}
</section>

<section>
  <h2>Portfolio Optimisation</h2>
  {optimisation_section}
</section>

<section>
  <h2>Stress Testing</h2>
  {stress_section}
</section>

<section>
  <h2>Report Availability</h2>
  <p>Every core analytics section is included. Optional sections are included only when a
  current, valid result exists.</p>
  {unavailable_html if unavailable_html else (
      "<p>All optional analysis sections were available.</p>"
  )}
</section>

<section>
  <h2>Financial Methodology</h2>
  <ul>
    <li>Simple periodic returns are calculated from consecutive valid price observations.</li>
    <li>Portfolio returns assume constant target weights with daily rebalancing.</li>
    <li>Volatility and Sharpe use 252 periods per year. CAGR uses actual calendar time.</li>
    <li>Sharpe uses a geometrically equivalent daily risk-free rate.</li>
    <li>Drawdowns are peak-to-trough declines and are shown as negative percentages.</li>
    <li>Covariance uses the sample covariance of aligned daily returns, annualised by 252.</li>
    <li>Optimisation uses historical arithmetic expected returns and sample covariance. Results
    are in-sample model outputs, not forecasts.</li>
    <li>Benchmark statistics are computed only on common dates; missing dates are never filled.</li>
    <li>Hypothetical stress results are one-time deterministic shocks, not probabilistic
    simulations. No Monte Carlo, VaR, or CVaR is calculated.</li>
    <li>Undefined metrics are shown as N/A in HTML and as blank cells in CSV exports.</li>
  </ul>
</section>

<section>
  <h2>Disclaimers</h2>
  <div class="disclaimer">
    <p><strong>Educational use only.</strong> PortfolioIQ does not provide financial, investment,
    tax, or legal advice, and it does not make personalised investment recommendations.</p>
    <p>Synthetic demonstration data is fictional and is not actual market history. Uploaded data is
    shown as supplied and is not verified. Past performance, real or synthetic, is not indicative
    of future results. Optimised weights, benchmark statistics, and stress results are educational
    model outputs and assumptions, not forecasts or guarantees.</p>
    <p>Transaction costs, taxes, slippage, and other frictions are excluded. Undefined metrics are
    not replaced with misleading zero or infinity values.</p>
  </div>
</section>

<footer>
  Generated by PortfolioIQ on {_escape(generated)}. This report is self-contained and contains no
  external scripts, fonts, or network dependencies.
</footer>
</main>
</body>
</html>
"""


def _csv_cell(value: Any) -> str:
    """Render one CSV cell safely, preserving numeric values and blank missing data."""
    if value is None:
        return ""
    if _number_missing(value):
        return ""
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if isinstance(value, Real):
        number = float(value)
        if not math.isfinite(number):
            return ""
        return f"{number:.10g}"
    text = str(value)
    if text.startswith(("\t", "\r")) or text.lstrip().startswith(
        ("=", "+", "-", "@")
    ):
        return "'" + text
    return text


def _csv_bytes(headers: list[str], rows: list[list[Any]]) -> bytes:
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow([_csv_cell(header) for header in headers])
    for row in rows:
        writer.writerow([_csv_cell(cell) for cell in row])
    return buffer.getvalue().encode("utf-8")


def _frame_csv(frame: pd.DataFrame, *, include_index: bool = False) -> bytes:
    if frame.empty and frame.columns.empty:
        return b""
    headers = [str(column) for column in frame.columns]
    rows: list[list[Any]] = []
    if include_index:
        index_label = str(frame.index.name or "Asset")
        headers = [index_label, *headers]
        for index_value, (_, row) in zip(frame.index, frame.iterrows(), strict=False):
            rows.append([index_value, *row.tolist()])
    else:
        rows = [row.tolist() for _, row in frame.iterrows()]
    return _csv_bytes(headers, rows)


def _allocation_frame(context: ReportContext) -> pd.DataFrame:
    weights = context.analysis.weights
    return pd.DataFrame(
        {
            "Asset": [str(asset) for asset in weights.index],
            "Weight (%)": weights.to_numpy(dtype=float) * 100.0,
            "Allocated Value (INR)": weights.to_numpy(dtype=float)
            * context.initial_investment,
        }
    )


def _performance_history_frame(context: ReportContext) -> pd.DataFrame:
    wealth = context.analysis.wealth
    returns = context.analysis.portfolio_returns.reindex(wealth.index[1:])
    simulated = wealth.to_numpy(dtype=float) / float(wealth.iloc[0]) * context.initial_investment
    return pd.DataFrame(
        {
            "Date": [_format_date(date) for date in wealth.index],
            "Portfolio Return (%)": [
                float("nan"),
                *(returns.to_numpy(dtype=float) * 100.0),
            ],
            "Wealth Index": wealth.to_numpy(dtype=float),
            "Simulated Value (INR)": simulated,
        }
    )


def _financial_metrics_frame(context: ReportContext) -> pd.DataFrame:
    performance = context.analysis.performance
    start_value, end_value = _initial_and_ending_values(context)
    rows: list[dict[str, Any]] = [
        {
            "Scope": "Portfolio",
            "Entity": "Portfolio",
            "Metric": "Initial Hypothetical Investment",
            "Value": start_value,
            "Unit": "INR",
        },
        {
            "Scope": "Portfolio",
            "Entity": "Portfolio",
            "Metric": "Ending Simulated Value",
            "Value": end_value,
            "Unit": "INR",
        },
    ]
    performance_rows = [
        ("Total Return", performance["total_return"], "percent"),
        ("CAGR", performance["cagr"], "percent"),
        ("Annualised Volatility", performance["annualised_volatility"], "percent"),
        ("Annualised Sharpe Ratio", performance["annualised_sharpe"], "ratio"),
        ("Maximum Drawdown", performance["max_drawdown"], "percent"),
        (
            "Arithmetic Annualised Return",
            performance["arithmetic_annualised_return"],
            "percent",
        ),
        ("Return Observations", performance["return_observations"], "count"),
        ("Start Date", _format_date(performance["start_date"]), "date"),
        ("End Date", _format_date(performance["end_date"]), "date"),
    ]
    for label, value, unit in performance_rows:
        rows.append(
            {
                "Scope": "Portfolio",
                "Entity": "Portfolio",
                "Metric": label,
                "Value": value,
                "Unit": unit,
            }
        )
    risk_rows = [
        ("Diversification Ratio", context.analysis.diversification_ratio, "ratio"),
        ("HHI", context.analysis.concentration["hhi"], "ratio"),
        (
            "Effective Holdings",
            context.analysis.concentration["effective_holdings"],
            "ratio",
        ),
    ]
    for label, value, unit in risk_rows:
        rows.append(
            {
                "Scope": "Portfolio",
                "Entity": "Portfolio",
                "Metric": label,
                "Value": value,
                "Unit": unit,
            }
        )
    if context.asset_metrics is not None:
        for asset, row in context.asset_metrics.iterrows():
            for label, column, unit in (
                ("Total Return", "total_return", "percent"),
                ("CAGR", "cagr", "percent"),
                ("Annualised Volatility", "annualised_volatility", "percent"),
                ("Annualised Sharpe Ratio", "annualised_sharpe", "ratio"),
                ("Maximum Drawdown", "max_drawdown", "percent"),
                ("Return Observations", "return_observations", "count"),
            ):
                rows.append(
                    {
                        "Scope": "Asset",
                        "Entity": str(asset),
                        "Metric": label,
                        "Value": row.get(column),
                        "Unit": unit,
                    }
                )
    frame = pd.DataFrame(rows, columns=["Scope", "Entity", "Metric", "Value", "Unit"])
    percent_mask = frame["Unit"] == "percent"
    frame.loc[percent_mask, "Value"] = [
        value * 100.0 if not _number_missing(value) else float("nan")
        for value in frame.loc[percent_mask, "Value"]
    ]
    return frame


def _risk_contributions_frame(context: ReportContext) -> pd.DataFrame:
    contributions = context.analysis.risk_contributions
    return pd.DataFrame(
        {
            "Asset": [str(asset) for asset in contributions.index],
            "Weight (%)": contributions["weight"].to_numpy(dtype=float) * 100.0,
            "Annualised Volatility (%)": contributions["annualised_volatility"].to_numpy(
                dtype=float
            )
            * 100.0,
            "Marginal Risk Contribution": contributions[
                "marginal_risk_contribution"
            ].to_numpy(dtype=float),
            "Component Risk Contribution (%)": contributions[
                "component_risk_contribution"
            ].to_numpy(dtype=float)
            * 100.0,
            "Percentage Risk Contribution (%)": contributions[
                "percent_risk_contribution"
            ].to_numpy(dtype=float)
            * 100.0,
        }
    )


def _benchmark_frame(comparison: BenchmarkComparison) -> pd.DataFrame:
    metrics = comparison.metrics
    rows: list[dict[str, Any]] = [
        {
            "Metric": "Benchmark",
            "Portfolio": "",
            "Benchmark": comparison.benchmark_name,
            "Difference": "",
            "Value": "",
            "Unit": "text",
        },
        {
            "Metric": "Comparison Start",
            "Portfolio": "",
            "Benchmark": "",
            "Difference": "",
            "Value": _format_date(comparison.start_date),
            "Unit": "date",
        },
        {
            "Metric": "Comparison End",
            "Portfolio": "",
            "Benchmark": "",
            "Difference": "",
            "Value": _format_date(comparison.end_date),
            "Unit": "date",
        },
        {
            "Metric": "Aligned Price Observations",
            "Portfolio": "",
            "Benchmark": "",
            "Difference": "",
            "Value": comparison.aligned_price_observations,
            "Unit": "count",
        },
        {
            "Metric": "Aligned Return Observations",
            "Portfolio": "",
            "Benchmark": "",
            "Difference": "",
            "Value": comparison.return_observations,
            "Unit": "count",
        },
    ]
    paired = [
        (
            "Total Return",
            "portfolio_total_return",
            "benchmark_total_return",
            "percent",
        ),
        ("CAGR", "portfolio_cagr", "benchmark_cagr", "percent"),
        (
            "Annualised Volatility",
            "portfolio_annualised_volatility",
            "benchmark_annualised_volatility",
            "percent",
        ),
        (
            "Annualised Sharpe Ratio",
            "portfolio_annualised_sharpe",
            "benchmark_annualised_sharpe",
            "ratio",
        ),
        (
            "Maximum Drawdown",
            "portfolio_max_drawdown",
            "benchmark_max_drawdown",
            "percent",
        ),
    ]
    for label, portfolio_column, benchmark_column, unit in paired:
        portfolio_value = float(metrics[portfolio_column])
        benchmark_value = float(metrics[benchmark_column])
        rows.append(
            {
                "Metric": label,
                "Portfolio": portfolio_value * 100.0 if unit == "percent" else portfolio_value,
                "Benchmark": benchmark_value * 100.0 if unit == "percent" else benchmark_value,
                "Difference": (
                    (portfolio_value - benchmark_value) * 100.0
                    if unit == "percent"
                    else portfolio_value - benchmark_value
                ),
                "Value": "",
                "Unit": unit,
            }
        )
    single = [
        ("Annualised Active Return", "annualised_active_return", "percent"),
        ("Tracking Error", "tracking_error", "percent"),
        ("Information Ratio", "information_ratio", "ratio"),
        ("Beta", "beta", "ratio"),
        ("Jensen's Alpha", "jensen_alpha", "percent"),
        ("Correlation", "correlation", "ratio"),
        ("R-squared", "r_squared", "ratio"),
        ("Outperformance Frequency", "outperformance_frequency", "percent"),
        ("Relative Wealth", "relative_wealth", "percent"),
    ]
    for label, column, unit in single:
        value = float(metrics[column])
        rows.append(
            {
                "Metric": label,
                "Portfolio": "",
                "Benchmark": "",
                "Difference": "",
                "Value": value * 100.0 if unit == "percent" else value,
                "Unit": unit,
            }
        )
    return pd.DataFrame(
        rows,
        columns=["Metric", "Portfolio", "Benchmark", "Difference", "Value", "Unit"],
    )


def _optimised_allocation_frame(context: ReportContext) -> pd.DataFrame:
    optimisation = context.optimisation
    if optimisation is None:
        return pd.DataFrame()
    current = context.analysis.weights
    optimised = optimisation.result.weights.reindex(current.index)
    return pd.DataFrame(
        {
            "Asset": [str(asset) for asset in current.index],
            "Current Weight (%)": current.to_numpy(dtype=float) * 100.0,
            "Optimised Weight (%)": optimised.to_numpy(dtype=float) * 100.0,
            "Change (%)": (
                optimised.to_numpy(dtype=float) - current.to_numpy(dtype=float)
            )
            * 100.0,
        }
    )


def _stress_csv(context: ReportContext) -> bytes:
    stress = context.stress
    if stress is None:
        return b""
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(["PortfolioIQ Stress Testing"])
    writer.writerow(["Mode", _csv_cell(stress.mode)])
    writer.writerow(["Scenario", _csv_cell(stress.title)])
    writer.writerow([])
    writer.writerow(["Section", "Item", "Value", "Unit"])
    for key, value in stress.summary.items():
        spec = _STRESS_SUMMARY_SPECS.get(str(key))
        if spec is None:
            label, unit = str(key), "text"
        else:
            label, unit = spec
        if unit == "percent":
            rendered = float(value) * 100.0 if not _number_missing(value) else float("nan")
        elif unit == "date":
            rendered = _format_date(value)
        else:
            rendered = value
        writer.writerow(["Summary", _csv_cell(label), _csv_cell(rendered), unit])
    writer.writerow([])
    writer.writerow(["Details"])
    writer.writerow([_csv_cell(header) for header in _stress_detail_headers(stress)])
    for _, row in stress.details.iterrows():
        cells: list[Any] = []
        for column in stress.details.columns:
            spec = _STRESS_DETAIL_SPECS.get(str(column))
            unit = spec[1] if spec is not None else "text"
            value = row[column]
            if unit == "percent":
                rendered = (
                    float(value) * 100.0
                    if not _number_missing(value)
                    else float("nan")
                )
            elif unit == "date":
                rendered = _format_date(value)
            else:
                rendered = value
            cells.append(rendered)
        writer.writerow([_csv_cell(cell) for cell in cells])
    return buffer.getvalue().encode("utf-8")


def build_csv_exports(context: ReportContext) -> dict[str, bytes]:
    """Build all available CSV exports in memory, keyed by filename."""
    exports = {
        ALLOCATION_FILENAME: _frame_csv(_allocation_frame(context)),
        PERFORMANCE_HISTORY_FILENAME: _frame_csv(_performance_history_frame(context)),
        FINANCIAL_METRICS_FILENAME: _frame_csv(_financial_metrics_frame(context)),
        RISK_CONTRIBUTIONS_FILENAME: _frame_csv(_risk_contributions_frame(context)),
        CORRELATION_FILENAME: _frame_csv(
            context.analysis.correlation, include_index=True
        ),
    }
    if context.benchmark_comparison is not None:
        exports[BENCHMARK_FILENAME] = _frame_csv(
            _benchmark_frame(context.benchmark_comparison)
        )
    if context.optimisation is not None:
        exports[OPTIMISED_ALLOCATION_FILENAME] = _frame_csv(
            _optimised_allocation_frame(context)
        )
    if context.stress is not None:
        exports[STRESS_FILENAME] = _stress_csv(context)
    return exports


def available_csv_filenames(context: ReportContext) -> tuple[str, ...]:
    """Return the CSV filenames available for the current report context."""
    names = [
        ALLOCATION_FILENAME,
        PERFORMANCE_HISTORY_FILENAME,
        FINANCIAL_METRICS_FILENAME,
        RISK_CONTRIBUTIONS_FILENAME,
        CORRELATION_FILENAME,
    ]
    if context.benchmark_comparison is not None:
        names.append(BENCHMARK_FILENAME)
    if context.optimisation is not None:
        names.append(OPTIMISED_ALLOCATION_FILENAME)
    if context.stress is not None:
        names.append(STRESS_FILENAME)
    return tuple(names)


def _zip_bytes(report_html: bytes, csv_exports: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, mode="w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(REPORT_FILENAME, report_html)
        for filename in sorted(csv_exports):
            archive.writestr(filename, csv_exports[filename])
    return buffer.getvalue()


def build_export_bundle(context: ReportContext) -> ReportExportBundle:
    """Build the HTML, CSV, and ZIP outputs once for explicit downloads."""
    report_html = generate_html_report(context).encode("utf-8")
    csv_exports = build_csv_exports(context)
    return ReportExportBundle(
        html=report_html,
        csv_exports=csv_exports,
        zip_archive=_zip_bytes(report_html, csv_exports),
    )


def build_zip_archive(context: ReportContext) -> bytes:
    """Build a complete in-memory ZIP containing the HTML report and CSV files."""
    return build_export_bundle(context).zip_archive
