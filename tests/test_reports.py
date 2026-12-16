"""Tests for Phase 07 HTML, CSV, and ZIP analysis report exports."""

from __future__ import annotations

import csv
import io
import math
from dataclasses import replace
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from zipfile import ZipFile

import pandas as pd
import pytest

from portfolioiq.benchmark import build_benchmark_comparison
from portfolioiq.data import SYNTHETIC_ASSET_COLUMNS, load_demo_dataset
from portfolioiq.metrics import metrics_summary
from portfolioiq.optimization import estimate_moments, maximum_sharpe_portfolio
from portfolioiq.portfolio import (
    PortfolioAnalysis,
    build_portfolio_analysis,
    equal_weights,
)
from portfolioiq.reports import (
    ALLOCATION_FILENAME,
    BENCHMARK_FILENAME,
    CORRELATION_FILENAME,
    FINANCIAL_METRICS_FILENAME,
    HISTORICAL_MODE_LABEL,
    HYPOTHETICAL_MODE_LABEL,
    OPTIMISED_ALLOCATION_FILENAME,
    PERFORMANCE_HISTORY_FILENAME,
    REPORT_FILENAME,
    RISK_CONTRIBUTIONS_FILENAME,
    STRESS_FILENAME,
    ZIP_FILENAME,
    OptimisationReportData,
    ReportContext,
    ReportError,
    StressReportData,
    _csv_cell,
    _format_by_unit,
    _frame_csv,
    _generated_label,
    _initial_and_ending_values,
    _number,
    _number_missing,
    available_csv_filenames,
    build_csv_exports,
    build_export_bundle,
    build_zip_archive,
    describe_report_contents,
    generate_html_report,
)
from portfolioiq.stress import apply_hypothetical_shock

INVESTMENT = 100_000.0
RISK_FREE_PCT = 6.0
GENERATED_AT = datetime(2024, 6, 1, 12, 0, tzinfo=UTC)
REQUIRED_CSVS = (
    ALLOCATION_FILENAME,
    PERFORMANCE_HISTORY_FILENAME,
    FINANCIAL_METRICS_FILENAME,
    RISK_CONTRIBUTIONS_FILENAME,
    CORRELATION_FILENAME,
)


def _assets() -> list[str]:
    return list(SYNTHETIC_ASSET_COLUMNS[:3])


@pytest.fixture(scope="module")
def base_context() -> ReportContext:
    dataset = load_demo_dataset()
    assets = _assets()
    weights = equal_weights(assets)
    prices = dataset.prices[["Date", *assets]]
    analysis = build_portfolio_analysis(
        prices,
        weights,
        risk_free_rate_annual=RISK_FREE_PCT / 100.0,
    )
    summary = metrics_summary(
        prices,
        risk_free_rate_annual=RISK_FREE_PCT / 100.0,
    )
    return ReportContext(
        source_name="Synthetic demo (in-memory)",
        is_synthetic=True,
        analysis=analysis,
        initial_investment=INVESTMENT,
        risk_free_rate_pct=RISK_FREE_PCT,
        asset_metrics=summary,
        generated_at=GENERATED_AT,
    )


@pytest.fixture(scope="module")
def benchmark_context(base_context: ReportContext) -> ReportContext:
    dataset = load_demo_dataset()
    assets = _assets()
    comparison = build_benchmark_comparison(
        dataset.prices[["Date", *assets]],
        base_context.analysis.weights,
        dataset.benchmark,
        benchmark_name="Synthetic Nifty 50",
        benchmark_is_synthetic=True,
        risk_free_rate_annual=RISK_FREE_PCT / 100.0,
    )
    return replace(base_context, benchmark_comparison=comparison)


@pytest.fixture(scope="module")
def optimisation_context(base_context: ReportContext) -> ReportContext:
    dataset = load_demo_dataset()
    assets = _assets()
    expected, covariance = estimate_moments(base_context.analysis.asset_returns)
    result = maximum_sharpe_portfolio(
        expected,
        covariance,
        risk_free_rate_annual=RISK_FREE_PCT / 100.0,
    )
    optimised_analysis = build_portfolio_analysis(
        dataset.prices[["Date", *assets]],
        result.weights,
        risk_free_rate_annual=RISK_FREE_PCT / 100.0,
    )
    return replace(
        base_context,
        optimisation=OptimisationReportData(
            result=result,
            optimised_analysis=optimised_analysis,
            warnings=("Optimisation warning <review>.",),
        ),
    )


def _stress_context(base_context: ReportContext) -> ReportContext:
    weights = base_context.analysis.weights
    scenario_name = "Custom <Shock> & Review"
    shocks = {
        asset: -0.10 - 0.01 * index
        for index, asset in enumerate(weights.index)
    }
    result = apply_hypothetical_shock(
        weights,
        shocks,
        initial_investment=INVESTMENT,
        scenario_name=scenario_name,
    )
    stress = StressReportData(
        mode=HYPOTHETICAL_MODE_LABEL,
        title=result.scenario_name,
        summary=pd.Series(
            {
                "portfolio_impact": result.portfolio_impact,
                "monetary_change": result.monetary_change,
                "remaining_value": result.remaining_value,
                "initial_investment": result.initial_investment,
                "observation_count": 2,
                "extra_note": "<em>extra</em>",
                "missing_text": None,
            }
        ),
        details=pd.DataFrame(
            {
                "Asset": [str(asset) for asset in result.weights.index],
                "Shock": result.shocks.to_numpy(dtype=float),
                "Contribution": result.asset_contributions.to_numpy(dtype=float),
                "Note": ["<b>review</b>", None, "N/A"],
            }
        ),
        warnings=("Hypothetical <warning> & note.",),
    )
    return replace(base_context, stress=stress)


def _historical_stress_context(base_context: ReportContext) -> ReportContext:
    stress = StressReportData(
        mode=HISTORICAL_MODE_LABEL,
        title="Historical period 2024-01-01 to 2024-12-31",
        summary=pd.Series(
            {
                "portfolio_return": 0.12,
                "max_drawdown": -0.08,
                "annualised_volatility": 0.15,
                "worst_return": -0.03,
                "starting_value": INVESTMENT,
                "ending_value": 112_000.0,
                "monetary_change": 12_000.0,
                "observation_count": 250,
                "start_date": pd.Timestamp("2024-01-01"),
                "end_date": pd.Timestamp("2024-12-31"),
                "benchmark_name": "Synthetic Nifty 50",
                "benchmark_return": 0.10,
                "benchmark_max_drawdown": -0.09,
                "benchmark_observations": 240,
            }
        ),
        details=pd.DataFrame(
            {
                "Asset": [str(asset) for asset in base_context.analysis.weights.index],
                "Return": [0.10, 0.12, 0.14],
            }
        ),
        warnings=("Historical warning.",),
    )
    return replace(base_context, stress=stress)


@pytest.fixture(scope="module")
def full_context(
    benchmark_context: ReportContext,
    optimisation_context: ReportContext,
) -> ReportContext:
    context = _stress_context(benchmark_context)
    return replace(context, optimisation=optimisation_context.optimisation)


def _csv_rows(data: bytes) -> list[list[str]]:
    return list(csv.reader(io.StringIO(data.decode("utf-8"))))


def test_html_report_contains_core_sections_and_metadata(
    base_context: ReportContext,
) -> None:
    html = generate_html_report(base_context)

    assert html.startswith("<!DOCTYPE html>")
    assert "Portfolio Allocation" in html
    assert "Portfolio Performance" in html
    assert "Individual Asset Metrics" in html
    assert "Risk &amp; Diversification" in html
    assert "Benchmark Comparison" in html
    assert "Portfolio Optimisation" in html
    assert "Stress Testing" in html
    assert "Report Availability" in html
    assert "Financial Methodology" in html
    assert "Educational use only." in html
    assert "Synthetic demonstration data (fictional simulation)" in html
    assert "2024-06-01 12:00 UTC" in html
    assert "INR 100,000" in html
    assert "33.33%" in html
    assert "Risk-free assumption:</strong>\n    6.00%" in html
    assert "This report is self-contained" in html


def test_html_report_has_no_external_or_active_content(
    base_context: ReportContext,
) -> None:
    html = generate_html_report(base_context).lower()

    assert "<script" not in html
    assert "<link" not in html
    assert "src=" not in html
    assert "url(" not in html
    assert "http://" not in html
    assert "https://" not in html
    assert "@import" not in html


def test_html_report_escapes_source_asset_and_stress_text(
    base_context: ReportContext,
) -> None:
    dataset = load_demo_dataset()
    assets = ["<script>alert(1)</script>", "A & B", "C"]
    renamed = dataset.prices.rename(
        columns={
            SYNTHETIC_ASSET_COLUMNS[0]: assets[0],
            SYNTHETIC_ASSET_COLUMNS[1]: assets[1],
            SYNTHETIC_ASSET_COLUMNS[2]: assets[2],
        }
    )
    analysis = build_portfolio_analysis(
        renamed[["Date", *assets]],
        equal_weights(assets),
        risk_free_rate_annual=RISK_FREE_PCT / 100.0,
    )
    context = replace(
        base_context,
        source_name="<script>alert('source')</script>",
        is_synthetic=False,
        analysis=analysis,
        asset_metrics=None,
    )
    context = _stress_context(context)

    html = generate_html_report(context)

    assert "<script>alert" not in html
    assert "<b>review</b>" not in html
    assert "<em>extra</em>" not in html
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html
    assert "&lt;script&gt;alert(&#x27;source&#x27;)&lt;/script&gt;" in html
    assert "A &amp; B" in html
    assert "&lt;b&gt;review&lt;/b&gt;" in html
    assert "&lt;em&gt;extra&lt;/em&gt;" in html
    assert "Hypothetical &lt;warning&gt; &amp; note." in html
    assert "User-supplied historical data (not independently verified)" in html


def test_html_optional_sections_are_explicitly_absent(
    base_context: ReportContext,
) -> None:
    html = generate_html_report(base_context)

    assert "No current benchmark comparison is available." in html
    assert "No stale benchmark result is included." in html
    assert "No valid optimisation result is available." in html
    assert "Stale optimisation results are excluded." in html
    assert "No current stress-testing result is available." in html
    assert "Benchmark comparison is not included." in html
    assert "Optimisation results are not included." in html
    assert "Stress-testing results are not included." in html
    assert "All optional analysis sections were available." not in html


def test_html_includes_valid_optional_sections(full_context: ReportContext) -> None:
    html = generate_html_report(full_context)

    assert "Synthetic Nifty 50" in html
    assert "fictional synthetic benchmark" in html
    assert "Expected annual return" in html
    assert "Optimisation warning &lt;review&gt;." in html
    assert "Mode: Hypothetical shock." in html
    assert "Custom &lt;Shock&gt; &amp; Review" in html
    assert "Hypothetical &lt;warning&gt; &amp; note." in html
    assert "All optional analysis sections were available." in html
    assert "Benchmark comparison is not included." not in html


def test_html_historical_stress_formats_dates_and_benchmark(
    base_context: ReportContext,
) -> None:
    html = generate_html_report(_historical_stress_context(base_context))

    assert "Historical period" in html
    assert "2024-01-01" in html
    assert "2024-12-31" in html
    assert "Benchmark maximum drawdown" in html
    assert "Aligned benchmark observations" in html


def test_html_handles_undefined_and_empty_values(
    base_context: ReportContext,
) -> None:
    context = replace(base_context, source_name="", asset_metrics=pd.DataFrame())
    html = generate_html_report(context)

    assert "Unnamed data source" in html
    assert "Individual asset metrics are unavailable for this dataset." in html
    assert "N/A" not in html.split("Risk &amp; Diversification")[0]


def test_describe_report_contents_tracks_optional_availability(
    base_context: ReportContext,
    full_context: ReportContext,
) -> None:
    base_preview = describe_report_contents(base_context)
    full_preview = describe_report_contents(full_context)

    assert list(base_preview.columns) == ["Section", "Included", "Notes"]
    included = dict(zip(base_preview["Section"], base_preview["Included"], strict=True))
    assert included["Portfolio allocation"] == "Yes"
    assert included["Individual asset metrics"] == "Yes"
    assert included["Benchmark comparison"] == "No"
    assert included["Optimisation results"] == "No"
    assert included["Stress-testing results"] == "No"
    full_included = dict(
        zip(full_preview["Section"], full_preview["Included"], strict=True)
    )
    assert full_included["Benchmark comparison"] == "Yes"
    assert full_included["Optimisation results"] == "Yes"
    assert full_included["Stress-testing results"] == "Yes"


def test_describe_report_contents_handles_missing_asset_metrics(
    base_context: ReportContext,
) -> None:
    preview = describe_report_contents(
        replace(base_context, asset_metrics=pd.DataFrame())
    )
    row = preview.loc[preview["Section"] == "Individual asset metrics"].iloc[0]
    assert row["Included"] == "No"
    assert "unavailable" in row["Notes"].lower()


def test_csv_exports_required_columns_and_values(
    base_context: ReportContext,
) -> None:
    exports = build_csv_exports(base_context)

    assert tuple(exports) == REQUIRED_CSVS
    assert available_csv_filenames(base_context) == REQUIRED_CSVS

    allocation = _csv_rows(exports[ALLOCATION_FILENAME])
    assert allocation[0] == ["Asset", "Weight (%)", "Allocated Value (INR)"]
    assert len(allocation) == 4
    assert float(allocation[1][1]) == pytest.approx(100.0 / 3.0)
    assert float(allocation[1][2]) == pytest.approx(INVESTMENT / 3.0)

    history = _csv_rows(exports[PERFORMANCE_HISTORY_FILENAME])
    assert history[0] == [
        "Date",
        "Portfolio Return (%)",
        "Wealth Index",
        "Simulated Value (INR)",
    ]
    assert history[1][1] == ""
    assert float(history[1][3]) == pytest.approx(INVESTMENT)

    financial = _csv_rows(exports[FINANCIAL_METRICS_FILENAME])
    assert financial[0] == ["Scope", "Entity", "Metric", "Value", "Unit"]
    total_return_row = next(row for row in financial if row[2] == "Total Return")
    assert total_return_row[0] == "Portfolio"
    assert float(total_return_row[3]) == pytest.approx(
        float(base_context.analysis.performance["total_return"]) * 100.0
    )
    assert any(row[0] == "Asset" and row[2] == "CAGR" for row in financial)

    risk = _csv_rows(exports[RISK_CONTRIBUTIONS_FILENAME])
    assert risk[0][0] == "Asset"
    assert "Percentage Risk Contribution (%)" in risk[0]
    assert len(risk) == 4

    correlation = _csv_rows(exports[CORRELATION_FILENAME])
    assert correlation[0][0] == "Asset"
    assert len(correlation) == 4


def test_csv_exports_include_optional_sections(full_context: ReportContext) -> None:
    exports = build_csv_exports(full_context)

    assert tuple(exports) == (
        *REQUIRED_CSVS,
        BENCHMARK_FILENAME,
        OPTIMISED_ALLOCATION_FILENAME,
        STRESS_FILENAME,
    )
    assert available_csv_filenames(full_context) == tuple(exports)

    benchmark = _csv_rows(exports[BENCHMARK_FILENAME])
    assert any(row[0] == "Benchmark" and row[2] == "Synthetic Nifty 50" for row in benchmark)

    optimised = _csv_rows(exports[OPTIMISED_ALLOCATION_FILENAME])
    assert optimised[0] == [
        "Asset",
        "Current Weight (%)",
        "Optimised Weight (%)",
        "Change (%)",
    ]
    assert len(optimised) == 4

    stress = _csv_rows(exports[STRESS_FILENAME])
    assert stress[0] == ["PortfolioIQ Stress Testing"]
    assert ["Mode", HYPOTHETICAL_MODE_LABEL] in stress
    detail_index = next(index for index, row in enumerate(stress) if row == ["Details"])
    assert stress[detail_index + 1][:3] == [
        "Asset",
        "Shock (%)",
        "Portfolio impact contribution (%)",
    ]
    detail_row = stress[detail_index + 2]
    assert "%" not in detail_row[1]
    assert float(detail_row[1]) == pytest.approx(-10.0)


def test_stress_csv_historical_dates_and_missing_values(
    base_context: ReportContext,
) -> None:
    rows = _csv_rows(build_csv_exports(_historical_stress_context(base_context))[STRESS_FILENAME])
    assert ["Mode", HISTORICAL_MODE_LABEL] in rows
    assert any(row == ["Summary", "Start date", "2024-01-01", "date"] for row in rows)
    assert any(row == ["Summary", "End date", "2024-12-31", "date"] for row in rows)


def test_stress_csv_handles_missing_summary_and_detail_values() -> None:
    stress = StressReportData(
        mode=HYPOTHETICAL_MODE_LABEL,
        title="Missing values",
        summary=pd.Series({"portfolio_impact": float("nan"), "unknown": None}),
        details=pd.DataFrame({"Asset": ["A"], "Shock": [float("nan")], "Note": [None]}),
    )
    context = ReportContext(
        source_name="test",
        is_synthetic=True,
        analysis=None,  # type: ignore[arg-type]
        initial_investment=INVESTMENT,
        risk_free_rate_pct=RISK_FREE_PCT,
        stress=stress,
    )
    from portfolioiq.reports import _stress_csv

    rows = _csv_rows(_stress_csv(context))
    assert any(row == ["Summary", "Portfolio impact", "", "percent"] for row in rows)
    detail_index = next(index for index, row in enumerate(rows) if row == ["Details"])
    assert rows[detail_index + 2][1] == ""


def test_csv_cell_neutralises_spreadsheet_formulas() -> None:
    assert _csv_cell("=1+1") == "'=1+1"
    assert _csv_cell("+SUM(A1)") == "'+SUM(A1)"
    assert _csv_cell("-cmd") == "'-cmd"
    assert _csv_cell("@cmd") == "'@cmd"
    assert _csv_cell("\tcmd") == "'\tcmd"
    assert _csv_cell("\rcmd") == "'\rcmd"
    assert _csv_cell(" =1+1") == "' =1+1"
    assert _csv_cell("safe text") == "safe text"
    assert _csv_cell(-10.0) == "-10"
    assert _csv_cell(0.125) == "0.125"
    assert _csv_cell(True) == "TRUE"
    assert _csv_cell(False) == "FALSE"
    assert _csv_cell(None) == ""
    assert _csv_cell(float("nan")) == ""
    assert _csv_cell(float("inf")) == ""


def test_csv_allocation_neutralises_asset_name_formulas(
    base_context: ReportContext,
) -> None:
    dataset = load_demo_dataset()
    malicious = "=HYPERLINK(\"http://example.com\")"
    assets = [malicious, "SAFE_A", "SAFE_B"]
    renamed = dataset.prices.rename(
        columns={
            SYNTHETIC_ASSET_COLUMNS[0]: assets[0],
            SYNTHETIC_ASSET_COLUMNS[1]: assets[1],
            SYNTHETIC_ASSET_COLUMNS[2]: assets[2],
        }
    )
    analysis = build_portfolio_analysis(
        renamed[["Date", *assets]],
        equal_weights(assets),
        risk_free_rate_annual=RISK_FREE_PCT / 100.0,
    )
    context = replace(base_context, analysis=analysis)

    rows = _csv_rows(build_csv_exports(context)[ALLOCATION_FILENAME])
    assert rows[1][0].startswith("'=HYPERLINK")


def test_zip_archive_contains_report_and_all_csv_files(
    full_context: ReportContext,
) -> None:
    bundle = build_export_bundle(full_context)
    expected_names = {REPORT_FILENAME, *available_csv_filenames(full_context)}

    with ZipFile(io.BytesIO(bundle.zip_archive)) as archive:
        assert set(archive.namelist()) == expected_names
        assert archive.read(REPORT_FILENAME) == bundle.html
        for filename in available_csv_filenames(full_context):
            assert archive.read(filename) == bundle.csv_exports[filename]

    assert bundle.html.startswith(b"<!DOCTYPE html>")
    with ZipFile(io.BytesIO(build_zip_archive(full_context))) as archive:
        assert set(archive.namelist()) == expected_names


def test_generate_html_report_rejects_invalid_inputs(
    base_context: ReportContext,
) -> None:
    invalid_values = (0.0, -1.0, float("inf"), float("nan"))
    for value in invalid_values:
        with pytest.raises(ReportError):
            generate_html_report(replace(base_context, initial_investment=value))

    with pytest.raises(ReportError):
        generate_html_report(
            replace(base_context, analysis=object())  # type: ignore[arg-type]
        )

    with pytest.raises(ReportError):
        build_export_bundle(replace(base_context, initial_investment=-5.0))


def test_generated_at_variants_are_reported_in_utc(
    base_context: ReportContext,
) -> None:
    aware = replace(
        base_context,
        generated_at=datetime(
            2024,
            1,
            2,
            7,
            4,
            tzinfo=timezone(timedelta(hours=5, minutes=30)),
        ),
    )
    naive = replace(base_context, generated_at=datetime(2024, 1, 2, 3, 4))

    assert _generated_label(aware) == "2024-01-02 01:34 UTC"
    assert _generated_label(naive) == "2024-01-02 03:04 UTC"
    assert "Generated:" in generate_html_report(naive)


def test_helpers_handle_missing_and_invalid_values(
    base_context: ReportContext,
) -> None:
    assert math.isnan(_number(None))
    assert math.isnan(_number(object()))
    assert math.isnan(_number("not a number"))
    assert _number("1.5") == pytest.approx(1.5)
    assert _number_missing(float("nan")) is True
    assert _number_missing(None) is True
    assert _number_missing([1, 2]) is False
    assert _number_missing("text") is False
    assert _format_by_unit("not a number", "percent") == "N/A"
    assert _format_by_unit(None, "date") == "N/A"
    assert _format_by_unit("2024-01-01", "date") == "2024-01-01"
    assert _format_by_unit(object(), "date") == "N/A"
    assert _format_by_unit(None, "text") == "N/A"
    assert _format_by_unit("plain", "text") == "plain"

    empty_analysis = object.__new__(PortfolioAnalysis)
    object.__setattr__(empty_analysis, "wealth", pd.Series(dtype=float))
    context = replace(base_context, analysis=empty_analysis)
    assert _initial_and_ending_values(context) == (INVESTMENT, INVESTMENT)


def test_frame_csv_empty_and_index_handling() -> None:
    assert _frame_csv(pd.DataFrame()) == b""
    frame = pd.DataFrame({"Value": [1.0, 2.0]}, index=pd.Index(["A", "B"], name="Asset"))
    with_index = _csv_rows(_frame_csv(frame, include_index=True))
    assert with_index[0] == ["Asset", "Value"]
    assert with_index[1] == ["A", "1"]


def test_report_constants_are_filenames() -> None:
    for value in (REPORT_FILENAME, ZIP_FILENAME, *REQUIRED_CSVS):
        assert Path(value).name == value
        assert value
