from io import BytesIO
import pandas as pd
import pytest

from src.data_loader import (
    UnsupportedFileTypeError, detect_header_row, header_row_score, load_excel,
    load_single_file, make_unique_identifiers, sanitize_identifier,
)


def test_sanitize_identifier_spaces_and_symbols():
    assert sanitize_identifier("Revenue ($)") == "revenue"


def test_sanitize_identifier_leading_number():
    assert sanitize_identifier("2026 Revenue") == "c_2026_revenue"


def test_unique_identifiers():
    assert make_unique_identifiers(["Order ID", "Order-ID", "Order ID"]) == ["order_id", "order_id_2", "order_id_3"]


def test_header_score_penalizes_single_title():
    title = pd.Series(["Quarterly Report", None, None])
    header = pd.Series(["Order ID", "Region", "Revenue"])
    assert header_row_score(header) > header_row_score(title)


def test_detect_header_row_skips_title_and_blank_row():
    raw = pd.DataFrame([
        ["Quarterly Report", None, None],
        [None, None, None],
        ["Order ID", "Region", "Revenue"],
        [1, "South", 100],
    ])
    assert detect_header_row(raw) == 2


def test_excel_multi_sheet_loads_two_tables():
    bio = BytesIO(); bio.name = "book.xlsx"
    with pd.ExcelWriter(bio, engine="openpyxl") as writer:
        pd.DataFrame([["Orders Export", None], ["Order ID", "Revenue"], [1, 100], [2, 200]]).to_excel(writer, sheet_name="Orders", header=False, index=False)
        pd.DataFrame([["Customer ID", "Segment"], [10, "SMB"], [11, "ENT"]]).to_excel(writer, sheet_name="Customers", header=False, index=False)
    bio.seek(0)
    tables = load_excel(bio)
    assert set(tables) == {"book_orders", "book_customers"}
    assert list(tables["book_orders"].columns) == ["order_id", "revenue"]


def test_load_csv_sanitizes_columns():
    bio = BytesIO(b"Order ID,Revenue ($)\n1,10\n"); bio.name = "sales.csv"
    table = load_single_file(bio)["sales"]
    assert list(table.columns) == ["order_id", "revenue"]


def test_unsupported_extension_raises():
    bio = BytesIO(b"hello"); bio.name = "notes.txt"
    with pytest.raises(UnsupportedFileTypeError):
        load_single_file(bio)
