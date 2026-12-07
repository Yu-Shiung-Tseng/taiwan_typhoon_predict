"""Schema validation utilities for static and intermediate CSV datasets.

Validates column presence, data types, allowed values, numeric bounds, Taiwan
county names, composite primary key uniqueness, and domain-specific consistency rules.
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd

from src.utils.config_loader import load_data_schemas
from src.utils.county_normalizer import normalize_county


@dataclass
class ValidationResult:
    """Structured outcome of validating a dataset against a schema."""

    schema_name: str
    is_valid: bool
    row_count: int
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def format_report(self) -> str:
        status = "PASS" if self.is_valid else "FAIL"
        lines = [
            f"[Schema Validation: {status}] schema={self.schema_name} rows={self.row_count}",
        ]
        if self.errors:
            lines.append(f"Errors ({len(self.errors)}):")
            lines.extend(f"  - {err}" for err in self.errors)
        if self.warnings:
            lines.append(f"Warnings ({len(self.warnings)}):")
            lines.extend(f"  - {warn}" for warn in self.warnings)
        return "\n".join(lines)


def _is_missing(value: Any) -> bool:
    if value is None or pd.isna(value):
        return True
    if isinstance(value, str) and value.strip() == "":
        return True
    return False


def _validate_value(
    value: Any,
    col_name: str,
    col_spec: dict[str, Any],
    row_idx: int,
) -> list[str]:
    errors: list[str] = []
    row_label = f"row {row_idx + 1}, col '{col_name}'"

    if _is_missing(value):
        if not col_spec.get("nullable", True):
            errors.append(f"{row_label}: null/empty value is not allowed")
        return errors

    dtype = col_spec["dtype"]
    parsed_val: Any = value

    if dtype == "int":
        try:
            fval = float(value)
            if not fval.is_integer():
                errors.append(f"{row_label}: expected integer, got {value!r}")
                return errors
            parsed_val = int(fval)
        except (TypeError, ValueError):
            errors.append(f"{row_label}: expected integer, got {value!r}")
            return errors
    elif dtype == "float":
        try:
            parsed_val = float(value)
        except (TypeError, ValueError):
            errors.append(f"{row_label}: expected float, got {value!r}")
            return errors
    elif dtype == "date":
        text = str(value).strip()
        try:
            date.fromisoformat(text)
            parsed_val = text
        except ValueError:
            errors.append(f"{row_label}: expected ISO date YYYY-MM-DD, got {value!r}")
            return errors
    elif dtype == "county":
        try:
            parsed_val = normalize_county(str(value), allow_short_name=False)
        except ValueError:
            errors.append(
                f"{row_label}: invalid county name {value!r} "
                f"(must be one of the 22 canonical Taiwan counties)"
            )
            return errors
    elif dtype == "string":
        parsed_val = str(value).strip()
    else:
        errors.append(f"{row_label}: unsupported schema dtype {dtype!r}")
        return errors

    if "pattern" in col_spec:
        if not re.match(col_spec["pattern"], str(parsed_val)):
            errors.append(
                f"{row_label}: value {parsed_val!r} does not match pattern {col_spec['pattern']!r}"
            )

    if "allowed_values" in col_spec:
        allowed = col_spec["allowed_values"]
        if parsed_val not in allowed:
            errors.append(f"{row_label}: value {parsed_val!r} not in allowed values {allowed}")

    if "min" in col_spec and parsed_val < col_spec["min"]:
        errors.append(f"{row_label}: value {parsed_val} < min {col_spec['min']}")

    if "max" in col_spec and parsed_val > col_spec["max"]:
        errors.append(f"{row_label}: value {parsed_val} > max {col_spec['max']}")

    return errors


def _validate_cross_column_rules(df: pd.DataFrame, schema_name: str) -> list[str]:
    errors: list[str] = []
    if schema_name == "mayors_politics" and len(df) > 0:
        for idx, row in df.iterrows():
            row_num = int(idx) + 1
            start_raw = row.get("term_start_date")
            end_raw = row.get("term_end_date")
            if not _is_missing(start_raw) and not _is_missing(end_raw):
                try:
                    start_dt = date.fromisoformat(str(start_raw).strip())
                    end_dt = date.fromisoformat(str(end_raw).strip())
                    if end_dt < start_dt:
                        errors.append(
                            f"row {row_num}: term_end_date ({end_dt}) < term_start_date ({start_dt})"
                        )
                except ValueError:
                    pass

            corp = row.get("corp_donation_income_twd")
            total = row.get("total_donation_income_twd")
            ratio = row.get("corp_donation_ratio")
            if not _is_missing(corp) and not _is_missing(total) and not _is_missing(ratio):
                try:
                    corp_f = float(corp)
                    total_f = float(total)
                    ratio_f = float(ratio)
                    if total_f > 0:
                        expected = (corp_f / total_f) * 100.0
                        if abs(expected - ratio_f) > 0.15:
                            errors.append(
                                f"row {row_num}: corp_donation_ratio ({ratio_f}) does not match "
                                f"corp/total*100 ({expected:.2f})"
                            )
                except (TypeError, ValueError):
                    pass
    return errors


def validate_dataframe(
    df: pd.DataFrame,
    schema_name: str,
    *,
    allow_empty: bool = False,
    schemas_config: dict[str, Any] | None = None,
) -> ValidationResult:
    """Validate a DataFrame against a named schema from `configs/data_schemas.yaml`."""
    config = schemas_config if schemas_config is not None else load_data_schemas()
    schemas = config.get("schemas", {})
    if schema_name not in schemas:
        raise KeyError(
            f"Unknown schema {schema_name!r}. Available schemas: {sorted(schemas.keys())}"
        )

    schema = schemas[schema_name]
    col_specs: dict[str, dict[str, Any]] = schema["columns"]
    errors: list[str] = []
    warnings: list[str] = []

    actual_cols = list(df.columns)
    for col_name, spec in col_specs.items():
        if spec.get("required", False) and col_name not in actual_cols:
            errors.append(f"Missing required column: '{col_name}'")

    extra_cols = [c for c in actual_cols if c not in col_specs]
    if extra_cols:
        warnings.append(f"Unexpected extra columns present: {extra_cols}")

    row_count = len(df)
    if row_count == 0 and not allow_empty:
        errors.append("Dataset contains 0 rows (empty dataset is not allowed)")

    # Stop before row-level checks if required columns are missing
    if errors:
        return ValidationResult(
            schema_name=schema_name,
            is_valid=False,
            row_count=row_count,
            errors=errors,
            warnings=warnings,
        )

    # Row-level field validation
    reset_df = df.reset_index(drop=True)
    for row_idx in range(row_count):
        for col_name, spec in col_specs.items():
            if col_name not in reset_df.columns:
                continue
            val = reset_df.at[row_idx, col_name]
            errors.extend(_validate_value(val, col_name, spec, row_idx))

    # Composite primary key uniqueness check
    pk_cols: list[str] = schema.get("primary_key", [])
    if pk_cols and row_count > 0 and all(c in reset_df.columns for c in pk_cols):
        pk_frame = reset_df[pk_cols].copy()
        for pk_col in pk_cols:
            if col_specs.get(pk_col, {}).get("dtype") == "county":
                pk_frame[pk_col] = pk_frame[pk_col].apply(
                    lambda v: normalize_county(str(v), allow_short_name=False)
                    if not _is_missing(v)
                    else v
                )
        dup_mask = pk_frame.duplicated(keep=False)
        if dup_mask.any():
            dup_rows = [int(i) + 1 for i in pk_frame.index[dup_mask].tolist()]
            errors.append(
                f"Duplicate primary key {pk_cols} detected at rows: {dup_rows}"
            )

    # Cross-column domain consistency checks
    errors.extend(_validate_cross_column_rules(reset_df, schema_name))

    return ValidationResult(
        schema_name=schema_name,
        is_valid=len(errors) == 0,
        row_count=row_count,
        errors=errors,
        warnings=warnings,
    )


def validate_csv_file(
    csv_path: str | Path,
    schema_name: str,
    *,
    allow_empty: bool = False,
    schemas_config: dict[str, Any] | None = None,
) -> ValidationResult:
    """Load a CSV file as strings (preserving leading zeros) and validate it."""
    path = Path(csv_path)
    if not path.exists():
        return ValidationResult(
            schema_name=schema_name,
            is_valid=False,
            row_count=0,
            errors=[f"File not found: {path}"],
        )

    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    return validate_dataframe(
        df,
        schema_name=schema_name,
        allow_empty=allow_empty,
        schemas_config=schemas_config,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate a CSV dataset against configs/data_schemas.yaml."
    )
    parser.add_argument("--schema", required=True, help="Schema name in configs/data_schemas.yaml")
    parser.add_argument("--file", required=True, help="Path to the CSV file to validate")
    parser.add_argument(
        "--allow-empty",
        action="store_true",
        help="Allow 0-row CSV files (useful when validating empty templates)",
    )
    args = parser.parse_args(argv)

    result = validate_csv_file(args.file, args.schema, allow_empty=args.allow_empty)
    print(result.format_report())
    return 0 if result.is_valid else 1


if __name__ == "__main__":
    sys.exit(main())
