from __future__ import annotations

from pathlib import Path
import re
from typing import Iterable

import pandas as pd


SUPPORTED_EXTENSIONS = {"csv", "xlsx", "xls", "parquet"}


class UnsupportedFileTypeError(ValueError):
    """Raised when an uploaded file is not supported."""


def sanitize_identifier(value: object, fallback: str = "column") -> str:
    """Turn a label into a predictable DuckDB-safe identifier."""
    text = re.sub(r"[^0-9A-Za-z_]+", "_", str(value)).strip("_").lower()
    text = re.sub(r"_+", "_", text)
    if not text:
        text = fallback
    if text[0].isdigit():
        text = f"c_{text}"
    return text


def make_unique_identifiers(values: Iterable[object]) -> list[str]:
    counts: dict[str, int] = {}
    output: list[str] = []
    for value in values:
        base = sanitize_identifier(value)
        counts[base] = counts.get(base, 0) + 1
        output.append(base if counts[base] == 1 else f"{base}_{counts[base]}")
    return output


def _rewind(file_obj) -> None:
    try:
        file_obj.seek(0)
    except (AttributeError, OSError):
        return


def _filename(file_obj) -> str:
    name = getattr(file_obj, "name", None)
    if not name:
        raise ValueError("Each uploaded file must expose a .name attribute.")
    return Path(name).name


def header_row_score(row: pd.Series, next_row: pd.Series | None = None) -> float:
    """Score how likely a row is to be a real tabular header."""
    values = [v for v in row.tolist() if pd.notna(v) and str(v).strip()]
    if not values:
        return float("-inf")

    normalized = [str(v).strip().lower() for v in values]
    populated = len(values)
    unique_ratio = len(set(normalized)) / populated
    text_ratio = sum(isinstance(v, str) for v in values) / populated
    width_score = min(populated, 20) * 1.6
    uniqueness_score = unique_ratio * 3.0
    text_score = text_ratio * 2.0
    single_cell_penalty = 4.5 if populated == 1 else 0.0

    next_row_score = 0.0
    if next_row is not None:
        next_populated = int(next_row.notna().sum())
        next_row_score = min(next_populated, populated) * 0.2

    return width_score + uniqueness_score + text_score + next_row_score - single_cell_penalty


def detect_header_row(raw: pd.DataFrame, scan_rows: int = 12) -> int:
    """
    Find the most header-like row near the top of a messy spreadsheet.

    This is deliberately a transparent heuristic. It scores populated width,
    label uniqueness, text density and whether data follows the row.
    """
    if raw.empty:
        return 0

    best_index = 0
    best_score = float("-inf")
    limit = min(scan_rows, len(raw))
    for idx in range(limit):
        next_row = raw.iloc[idx + 1] if idx + 1 < len(raw) else None
        score = header_row_score(raw.iloc[idx], next_row)
        if score > best_score:
            best_score = score
            best_index = idx
    return int(best_index)


def _clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    df = df.dropna(how="all").dropna(axis=1, how="all").copy()
    df.columns = make_unique_identifiers(df.columns)
    return df.reset_index(drop=True)


def _sheet_to_dataframe(raw: pd.DataFrame, auto_header: bool) -> pd.DataFrame:
    raw = raw.dropna(how="all").dropna(axis=1, how="all").reset_index(drop=True)
    if raw.empty:
        return pd.DataFrame()

    header_idx = detect_header_row(raw) if auto_header else 0
    header = []
    for i, value in enumerate(raw.iloc[header_idx].tolist(), start=1):
        header.append(f"column_{i}" if pd.isna(value) or not str(value).strip() else value)

    body = raw.iloc[header_idx + 1 :].copy().reset_index(drop=True)
    body.columns = make_unique_identifiers(header)
    return _clean_dataframe(body)


def load_excel(file_obj, base_name: str | None = None, auto_header: bool = True) -> dict[str, pd.DataFrame]:
    """Load each non-empty sheet as its own table."""
    filename = _filename(file_obj)
    extension = Path(filename).suffix.lower()
    if extension not in {".xlsx", ".xls"}:
        raise UnsupportedFileTypeError(f"Expected an Excel file, received {extension or 'no extension'}.")

    engine = "openpyxl" if extension == ".xlsx" else "xlrd"
    base = sanitize_identifier(base_name or Path(filename).stem, fallback="workbook")
    _rewind(file_obj)
    book = pd.ExcelFile(file_obj, engine=engine)

    tables: dict[str, pd.DataFrame] = {}
    for sheet_name in book.sheet_names:
        raw = pd.read_excel(book, sheet_name=sheet_name, header=None)
        frame = _sheet_to_dataframe(raw, auto_header=auto_header)
        if frame.empty:
            continue
        table_name = sanitize_identifier(f"{base}_{sheet_name}", fallback="sheet")
        candidate = table_name
        suffix = 2
        while candidate in tables:
            candidate = f"{table_name}_{suffix}"
            suffix += 1
        tables[candidate] = frame

    if not tables:
        raise ValueError(f"No tabular data was found in {filename}.")
    return tables


def load_single_file(file_obj, auto_header: bool = True) -> dict[str, pd.DataFrame]:
    filename = _filename(file_obj)
    extension = Path(filename).suffix.lower().lstrip(".")
    if extension not in SUPPORTED_EXTENSIONS:
        raise UnsupportedFileTypeError(
            f"Unsupported file type '.{extension}'. Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}."
        )

    base = sanitize_identifier(Path(filename).stem, fallback="table")
    _rewind(file_obj)

    if extension == "csv":
        return {base: _clean_dataframe(pd.read_csv(file_obj))}
    if extension in {"xlsx", "xls"}:
        return load_excel(file_obj, base_name=base, auto_header=auto_header)
    return {base: _clean_dataframe(pd.read_parquet(file_obj))}


def load_files(uploaded_files: Iterable, auto_header: bool = True) -> dict[str, pd.DataFrame]:
    """Load many files, preserving every table and resolving name collisions."""
    tables: dict[str, pd.DataFrame] = {}
    for file_obj in uploaded_files:
        for table_name, frame in load_single_file(file_obj, auto_header=auto_header).items():
            candidate = table_name
            suffix = 2
            while candidate in tables:
                candidate = f"{table_name}_{suffix}"
                suffix += 1
            tables[candidate] = frame
    return tables
