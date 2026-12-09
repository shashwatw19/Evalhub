"""Upload parsers and validators for skills, historical reference cases, and test cases."""

from __future__ import annotations

import csv
import hashlib
import io
import json
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple, Type, TypeVar

import yaml
from pydantic import BaseModel, ValidationError

from app.models.dataset import (
    DatasetValidationReport,
    EphemeralTestCase,
    HistoricalCaseRecord,
    RowValidationError,
)

TModel = TypeVar("TModel", bound=BaseModel)


def compute_sha256_bytes(data: bytes) -> str:
    """Compute SHA-256 hex digest of raw uploaded bytes."""
    return hashlib.sha256(data).hexdigest()


def parse_if_serialized(value: Any) -> Any:
    """Parse JSON object/array strings inside CSV cells into structured Python values."""
    if not isinstance(value, str):
        return value
    stripped = value.strip()
    if (stripped.startswith("{") and stripped.endswith("}")) or (
        stripped.startswith("[") and stripped.endswith("]")
    ):
        try:
            return json.loads(stripped)
        except json.JSONDecodeError:
            return value
    return value


def validate_upload_size_and_ext(
    filename: str,
    raw_bytes: bytes,
    allowed_extensions: Set[str],
    max_bytes: int,
) -> str:
    """Validate upload extension and bounded byte length; returns normalized extension."""
    if not raw_bytes:
        raise ValueError("Uploaded file must not be empty.")
    if len(raw_bytes) > max_bytes:
        raise ValueError(
            f"Uploaded file exceeds maximum allowed size ({len(raw_bytes)} > {max_bytes} bytes)."
        )
    ext = Path(filename or "").suffix.lower().lstrip(".")
    if ext not in allowed_extensions:
        raise ValueError(
            f"Unsupported file extension '.{ext or '<none>'}'. Allowed: {sorted(allowed_extensions)}."
        )
    return ext


def validate_skill_upload(
    filename: str,
    raw_bytes: bytes,
    max_bytes: int = 2 * 1024 * 1024,
) -> Tuple[str, str, str]:
    """
    Validate a Markdown or YAML skill/playbook upload (treated strictly as non-executable text).
    Returns (format: 'md'|'yaml', skill_text, sha256_hash).
    """
    ext = validate_upload_size_and_ext(filename, raw_bytes, {"md", "markdown", "yaml", "yml"}, max_bytes)
    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("Skill file must be valid UTF-8 text.") from exc

    if not text.strip():
        raise ValueError("Skill file must not be blank.")

    fmt = "md" if ext in {"md", "markdown"} else "yaml"
    if fmt == "yaml":
        try:
            parsed = yaml.safe_load(text)
        except yaml.YAMLError as exc:
            raise ValueError(f"Invalid YAML in skill upload: {exc}") from exc
        if parsed is None:
            raise ValueError("YAML skill upload must not be empty.")

    return fmt, text, compute_sha256_bytes(raw_bytes)


def _parse_json_or_csv_rows(filename: str, raw_bytes: bytes, max_bytes: int) -> List[Dict[str, Any]]:
    ext = validate_upload_size_and_ext(filename, raw_bytes, {"json", "csv"}, max_bytes)
    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("Dataset file must be valid UTF-8 text.") from exc

    if ext == "json":
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON dataset: {exc}") from exc
        if not isinstance(payload, list):
            raise ValueError("JSON dataset must be an array of record objects.")
        if not payload:
            raise ValueError("JSON dataset must not be empty.")
        rows: List[Dict[str, Any]] = []
        for idx, item in enumerate(payload, start=1):
            if not isinstance(item, dict):
                raise ValueError(f"Row {idx}: expected a JSON object, got {type(item).__name__}.")
            rows.append(item)
        return rows

    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames:
        raise ValueError("CSV dataset must include a header row.")
    rows = []
    for raw_row in reader:
        if None in raw_row:
            raise ValueError("Malformed CSV row with extra unmapped columns.")
        cleaned: Dict[str, Any] = {}
        for k, v in raw_row.items():
            if v is None or v == "":
                continue
            cleaned[k] = parse_if_serialized(v)
        if cleaned:
            rows.append(cleaned)
    if not rows:
        raise ValueError("CSV dataset contains no data rows.")
    return rows


def _validate_records(
    raw_rows: List[Dict[str, Any]],
    model_cls: Type[TModel],
    id_field: str,
    require_actual_output: bool = False,
) -> Tuple[List[TModel], List[RowValidationError]]:
    valid_records: List[TModel] = []
    errors: List[RowValidationError] = []
    seen_ids: Set[str] = set()

    for row_num, raw in enumerate(raw_rows, start=1):
        rec_id_raw = raw.get(id_field)
        rec_id = str(rec_id_raw).strip() if rec_id_raw is not None else None

        try:
            record = model_cls.model_validate(raw)
        except ValidationError as exc:
            for err in exc.errors():
                loc = ".".join(str(part) for part in err.get("loc", ())) or None
                errors.append(
                    RowValidationError(
                        row_number=row_num,
                        record_id=rec_id,
                        field=loc,
                        message=err.get("msg", "Validation error"),
                    )
                )
            continue

        record_id = getattr(record, id_field)
        if record_id in seen_ids:
            errors.append(
                RowValidationError(
                    row_number=row_num,
                    record_id=record_id,
                    field=id_field,
                    message=f"Duplicate {id_field} '{record_id}'.",
                )
            )
            continue

        if require_actual_output and getattr(record, "actual_output", None) is None:
            errors.append(
                RowValidationError(
                    row_number=row_num,
                    record_id=record_id,
                    field="actual_output",
                    message="actual_output is required for submitted-output evaluation mode.",
                )
            )
            continue

        seen_ids.add(record_id)
        valid_records.append(record)

    return valid_records, errors


def parse_and_validate_reference_dataset(
    filename: str,
    raw_bytes: bytes,
    max_bytes: int = 10 * 1024 * 1024,
) -> Tuple[List[HistoricalCaseRecord], DatasetValidationReport]:
    """Parse and validate reviewed historical cases (JSON or CSV)."""
    content_hash = compute_sha256_bytes(raw_bytes)
    raw_rows = _parse_json_or_csv_rows(filename, raw_bytes, max_bytes=max_bytes)
    records, errors = _validate_records(raw_rows, HistoricalCaseRecord, id_field="case_id")
    report = DatasetValidationReport(
        valid=len(errors) == 0 and len(records) > 0,
        row_count=len(raw_rows),
        content_hash=content_hash,
        errors=errors,
    )
    return records, report


def parse_and_validate_test_dataset(
    filename: str,
    raw_bytes: bytes,
    require_actual_output: bool = False,
    max_bytes: int = 10 * 1024 * 1024,
) -> Tuple[List[EphemeralTestCase], DatasetValidationReport]:
    """Parse and validate uploaded test cases (JSON or CSV) with row-level errors."""
    content_hash = compute_sha256_bytes(raw_bytes)
    raw_rows = _parse_json_or_csv_rows(filename, raw_bytes, max_bytes=max_bytes)
    records, errors = _validate_records(
        raw_rows,
        EphemeralTestCase,
        id_field="test_id",
        require_actual_output=require_actual_output,
    )
    report = DatasetValidationReport(
        valid=len(errors) == 0 and len(records) > 0,
        row_count=len(raw_rows),
        content_hash=content_hash,
        errors=errors,
    )
    return records, report
