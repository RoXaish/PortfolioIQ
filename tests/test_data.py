"""Tests for PortfolioIQ CSV ingestion and validation."""

from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from portfolioiq.data import (
    BENCHMARK_LABEL_OPTIONS,
    BENCHMARK_TEMPLATE_FILENAME,
    SYNTHETIC_ASSET_COLUMNS,
    SYNTHETIC_BENCHMARK_COLUMN,
    DataValidationError,
    benchmark_template_csv,
    generate_demo_dataset,
    generate_demo_prices,
    load_benchmark_csv,
    load_demo_dataset,
    load_price_csv,
    save_demo_prices,
)


def _csv(*lines: str) -> bytes:
    return ("\n".join(lines) + "\n").encode("utf-8")


def _valid_csv() -> bytes:
    return _csv(
        "Date,AAA,BBB",
        "2024-01-01,100,50",
        "2024-01-02,101,51",
        "2024-01-03,102,52",
    )


APP_PATH = Path(__file__).resolve().parent.parent / "app.py"


class _NamedBytesIO(io.BytesIO):
    """Mimic a Streamlit UploadedFile with a name attribute."""

    name = "uploaded.csv"


def test_load_valid_csv_from_path(tmp_path) -> None:
    path = tmp_path / "prices.csv"
    path.write_bytes(_valid_csv())

    dataset = load_price_csv(path)

    assert dataset.asset_names == ["AAA", "BBB"]
    assert dataset.observation_count == 3
    assert dataset.is_synthetic is False
    assert list(dataset.prices.columns) == ["Date", "AAA", "BBB"]
    assert dataset.benchmark is None


def test_load_valid_csv_from_bytes_and_file_like() -> None:
    from_bytes = load_price_csv(_valid_csv())
    from_file_like = load_price_csv(_NamedBytesIO(_valid_csv()))
    pd.testing.assert_frame_equal(from_bytes.prices, from_file_like.prices)


def test_bom_and_whitespace_column_names() -> None:
    data = _csv(" Date , AAA , BBB ", "2024-01-01,100,50", "2024-01-02,101,51")
    dataset = load_price_csv(b"\xef\xbb\xbf" + data)
    assert list(dataset.prices.columns) == ["Date", "AAA", "BBB"]


def test_empty_file_rejected() -> None:
    with pytest.raises(DataValidationError, match="empty"):
        load_price_csv(b"")


def test_header_only_file_rejected() -> None:
    with pytest.raises(DataValidationError, match="no data rows"):
        load_price_csv(_csv("Date,AAA"))


def test_missing_date_column_rejected() -> None:
    with pytest.raises(DataValidationError, match="Date"):
        load_price_csv(_csv("When,AAA", "2024-01-01,100", "2024-01-02,101"))


def test_invalid_dates_rejected() -> None:
    with pytest.raises(DataValidationError, match="invalid"):
        load_price_csv(_csv("Date,AAA", "2024-01-01,100", "not-a-date,101"))


def test_duplicate_dates_rejected() -> None:
    with pytest.raises(DataValidationError, match="duplicate observation dates"):
        load_price_csv(_csv("Date,AAA", "2024-01-01,100", "2024-01-01,101"))


def test_duplicate_asset_names_rejected() -> None:
    with pytest.raises(DataValidationError, match="duplicate column names"):
        load_price_csv(_csv("Date,AAA,AAA", "2024-01-01,100,100", "2024-01-02,101,101"))


def test_malformed_csv_rejected() -> None:
    with pytest.raises(DataValidationError, match="malformed"):
        load_price_csv(_csv("Date,AAA", "2024-01-01,100,extra", "2024-01-02,101"))


def test_missing_prices_rejected_not_filled() -> None:
    with pytest.raises(DataValidationError, match="missing price"):
        load_price_csv(_csv("Date,AAA", "2024-01-01,100", "2024-01-02,", "2024-01-03,102"))


@pytest.mark.parametrize("bad_value", ["-1", "0", "0.0"])
def test_non_positive_prices_rejected(bad_value: str) -> None:
    with pytest.raises(DataValidationError, match="non-positive"):
        load_price_csv(_csv("Date,AAA", "2024-01-01,100", f"2024-01-02,{bad_value}"))


@pytest.mark.parametrize("bad_value", ["inf", "-inf"])
def test_infinite_prices_rejected(bad_value: str) -> None:
    with pytest.raises(DataValidationError, match="non-finite"):
        load_price_csv(_csv("Date,AAA", "2024-01-01,100", f"2024-01-02,{bad_value}"))


def test_non_numeric_prices_rejected() -> None:
    with pytest.raises(DataValidationError, match="non-numeric"):
        load_price_csv(_csv("Date,AAA", "2024-01-01,100", "2024-01-02,abc"))


def test_unsorted_dates_are_sorted() -> None:
    data = _csv(
        "Date,AAA",
        "2024-01-03,102",
        "2024-01-01,100",
        "2024-01-02,101",
    )
    dataset = load_price_csv(data)
    assert dataset.prices["Date"].is_monotonic_increasing
    assert dataset.prices["AAA"].tolist() == [100.0, 101.0, 102.0]


def test_insufficient_observations_rejected() -> None:
    with pytest.raises(DataValidationError, match="at least 2"):
        load_price_csv(_csv("Date,AAA", "2024-01-01,100"))


def test_upload_size_limit_enforced() -> None:
    with pytest.raises(DataValidationError, match="upload limit"):
        load_price_csv(_valid_csv(), max_bytes=10)


def test_max_columns_limit_enforced() -> None:
    with pytest.raises(DataValidationError, match="maximum"):
        load_price_csv(_valid_csv(), max_columns=2)


def test_max_observations_limit_enforced() -> None:
    with pytest.raises(DataValidationError, match="maximum"):
        load_price_csv(_valid_csv(), max_observations=2)


def test_in_file_benchmark_is_excluded_from_assets() -> None:
    data = _csv(
        "Date,AAA,BENCH",
        "2024-01-01,100,200",
        "2024-01-02,101,201",
    )
    dataset = load_price_csv(data, benchmark_column="BENCH")

    assert dataset.asset_names == ["AAA"]
    assert dataset.benchmark is not None
    assert dataset.benchmark.name == "BENCH"
    assert dataset.benchmark.tolist() == [200.0, 201.0]


def test_benchmark_column_must_exist() -> None:
    with pytest.raises(DataValidationError, match="benchmark column 'MISSING'"):
        load_price_csv(_valid_csv(), benchmark_column="MISSING")


def test_date_cannot_be_benchmark() -> None:
    with pytest.raises(DataValidationError, match="Date column"):
        load_price_csv(_valid_csv(), benchmark_column="Date")


def test_separate_single_column_benchmark_csv() -> None:
    frame = load_benchmark_csv(_csv("Date,BENCH", "2024-01-01,200", "2024-01-02,201"))
    assert list(frame.columns) == ["Date", "BENCH"]
    assert frame["BENCH"].tolist() == [200.0, 201.0]


def test_separate_benchmark_requires_designation_when_multiple_columns() -> None:
    data = _csv("Date,AAA,BBB", "2024-01-01,100,200", "2024-01-02,101,201")
    with pytest.raises(DataValidationError, match="multiple price columns"):
        load_benchmark_csv(data)

    frame = load_benchmark_csv(data, benchmark_column="BBB")
    assert list(frame.columns) == ["Date", "BBB"]
    assert frame["BBB"].tolist() == [200.0, 201.0]


def test_benchmark_template_is_illustrative_and_loadable() -> None:
    template = benchmark_template_csv()
    frame = pd.read_csv(io.StringIO(template))

    assert list(frame.columns) == ["Date", "BENCHMARK"]
    assert len(frame) == 5
    assert frame["BENCHMARK"].tolist() == [100.0, 100.5, 100.2, 101.1, 101.4]
    assert frame["Date"].is_monotonic_increasing

    loaded = load_benchmark_csv(template.encode("utf-8"))
    assert list(loaded.columns) == ["Date", "BENCHMARK"]
    assert loaded["BENCHMARK"].tolist() == frame["BENCHMARK"].tolist()


def test_benchmark_label_options_and_template_filename() -> None:
    assert BENCHMARK_LABEL_OPTIONS == (
        "Nifty 50",
        "Nifty 50 TRI",
        "Custom Benchmark",
    )
    assert BENCHMARK_TEMPLATE_FILENAME.endswith(".csv")


def test_generate_demo_dataset_marks_synthetic_and_separates_benchmark() -> None:
    dataset = generate_demo_dataset()
    assert dataset.is_synthetic is True
    assert dataset.benchmark is not None
    assert dataset.benchmark.name == SYNTHETIC_BENCHMARK_COLUMN
    assert dataset.asset_names == list(SYNTHETIC_ASSET_COLUMNS)


def test_load_demo_dataset_uses_persisted_csv() -> None:
    dataset = load_demo_dataset()
    assert dataset.is_synthetic is True
    assert dataset.observation_count >= 750
    assert SYNTHETIC_BENCHMARK_COLUMN not in dataset.asset_names


def test_load_demo_dataset_generates_when_file_missing(tmp_path) -> None:
    dataset = load_demo_dataset(tmp_path / "missing_demo.csv")
    assert dataset.is_synthetic is True
    assert dataset.observation_count >= 750


def test_generate_demo_prices_rejects_invalid_arguments() -> None:
    with pytest.raises(ValueError, match="start_price"):
        generate_demo_prices(start_price=0.0)
    with pytest.raises(ValueError, match="two weekday"):
        generate_demo_prices(start_date="2024-01-01", end_date="2024-01-01")


def test_save_demo_prices_round_trip(tmp_path) -> None:
    path = save_demo_prices(tmp_path / "demo.csv")
    assert path.exists()
    frame = pd.read_csv(path)
    assert len(frame) >= 750
    assert SYNTHETIC_BENCHMARK_COLUMN in frame.columns


def test_source_path_errors(tmp_path) -> None:
    with pytest.raises(DataValidationError, match="not found"):
        load_price_csv(tmp_path / "missing.csv")
    with pytest.raises(DataValidationError, match="not a file"):
        load_price_csv(tmp_path)

    empty = tmp_path / "empty.csv"
    empty.write_bytes(b"")
    with pytest.raises(DataValidationError, match="empty"):
        load_price_csv(empty)

    oversized = tmp_path / "oversized.csv"
    oversized.write_bytes(_valid_csv())
    with pytest.raises(DataValidationError, match="upload limit"):
        load_price_csv(oversized, max_bytes=10)


def test_invalid_read_configuration() -> None:
    with pytest.raises(ValueError, match="max_bytes"):
        load_price_csv(_valid_csv(), max_bytes=0)


def test_unsupported_source_rejected() -> None:
    with pytest.raises(DataValidationError, match="Unsupported CSV source"):
        load_price_csv(123)


class _TextFile:
    name = "text.csv"

    def read(self) -> str:
        return "Date,AAA\n2024-01-01,100\n2024-01-02,101\n"


class _BadTypeFile:
    name = "bad.csv"

    def read(self) -> int:
        return 123


def test_file_like_text_and_invalid_content() -> None:
    dataset = load_price_csv(_TextFile())
    assert dataset.observation_count == 2
    with pytest.raises(DataValidationError, match="did not provide"):
        load_price_csv(_BadTypeFile())


def test_invalid_utf8_rejected() -> None:
    with pytest.raises(DataValidationError, match="UTF-8"):
        load_price_csv(b"\xff\xfe\xfa")


def test_blank_column_name_rejected() -> None:
    with pytest.raises(DataValidationError, match="blank column"):
        load_price_csv(_csv("Date,,AAA", "2024-01-01,100,50", "2024-01-02,101,51"))


def test_multiple_date_like_columns_rejected() -> None:
    data = _csv("Date,date,AAA", "2024-01-01,2024-01-01,50", "2024-01-02,2024-01-02,51")
    with pytest.raises(DataValidationError, match="multiple Date-like"):
        load_price_csv(data)


def test_lowercase_date_column_is_standardised() -> None:
    dataset = load_price_csv(_csv("date,AAA", "2024-01-01,100", "2024-01-02,101"))
    assert "Date" in dataset.prices.columns


def test_benchmark_column_resolution_is_case_insensitive() -> None:
    data = _csv("Date,AAA,BENCH", "2024-01-01,100,200", "2024-01-02,101,201")
    dataset = load_price_csv(data, benchmark_column="bench")
    assert dataset.benchmark is not None
    assert dataset.benchmark.name == "BENCH"


def test_date_only_csv_rejected() -> None:
    with pytest.raises(DataValidationError, match="at least one asset"):
        load_price_csv(_csv("Date", "2024-01-01", "2024-01-02"))


def test_headerless_and_benchmark_without_values_rejected() -> None:
    with pytest.raises(DataValidationError, match="does not contain any data"):
        load_price_csv(b"\n\n")
    with pytest.raises(DataValidationError, match="benchmark price column"):
        load_benchmark_csv(_csv("Date", "2024-01-01", "2024-01-02"))


def test_benchmark_loader_rejects_date_designation() -> None:
    with pytest.raises(DataValidationError, match="Date column"):
        load_benchmark_csv(
            _csv("Date,BENCH", "2024-01-01,200", "2024-01-02,201"),
            benchmark_column="Date",
        )


def test_dimension_parameter_validation() -> None:
    with pytest.raises(ValueError, match="min_observations"):
        load_price_csv(_valid_csv(), min_observations=0)
    with pytest.raises(ValueError, match="max_observations"):
        load_price_csv(_valid_csv(), min_observations=5, max_observations=3)


def test_streamlit_accepts_valid_uploaded_csv() -> None:
    app = AppTest.from_file(str(APP_PATH))
    app.run(timeout=30)
    data_source = next(
        radio for radio in app.radio if radio.label == "Select price data source"
    )
    data_source.set_value("Upload Historical CSV").run(timeout=30)
    app.file_uploader[0].set_value(("prices.csv", _valid_csv(), "text/csv")).run(timeout=30)

    assert not app.exception
    assert len(app.error) == 0
    assert len(app.dataframe) >= 1
    assert any("AAA" in str(markdown.value) for markdown in app.markdown)


def test_streamlit_reports_invalid_upload() -> None:
    invalid = _csv("Date,AAA", "2024-01-01,100", "2024-01-01,101")
    app = AppTest.from_file(str(APP_PATH))
    app.run(timeout=30)
    data_source = next(
        radio for radio in app.radio if radio.label == "Select price data source"
    )
    data_source.set_value("Upload Historical CSV").run(timeout=30)
    app.file_uploader[0].set_value(("bad.csv", invalid, "text/csv")).run(timeout=30)

    assert not app.exception
    assert len(app.error) >= 1
    assert "duplicate observation dates" in app.error[0].value
