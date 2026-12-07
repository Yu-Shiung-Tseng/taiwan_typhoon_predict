"""Unit tests for CSV templates and schema validator (uses Mock Data only in tests)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.utils.config_loader import get_project_root
from src.utils.schema_validator import main as validator_cli_main
from src.utils.schema_validator import validate_csv_file, validate_dataframe


@pytest.mark.parametrize(
    ("template_filename", "schema_name"),
    [
        ("typhoon_land_warnings_template.csv", "typhoon_land_warnings"),
        ("mayors_politics_template.csv", "mayors_politics"),
        ("disaster_history_template.csv", "disaster_history"),
        ("county_socioecon_template.csv", "county_socioecon"),
    ],
)
def test_all_static_templates_match_schema_headers(
    template_filename: str, schema_name: str
) -> None:
    template_path = get_project_root() / "data" / "templates" / template_filename
    assert template_path.exists()

    # Empty templates pass when allow_empty=True and fail when allow_empty=False
    empty_ok = validate_csv_file(template_path, schema_name, allow_empty=True)
    assert empty_ok.is_valid, empty_ok.format_report()
    assert empty_ok.warnings == []

    empty_fail = validate_csv_file(template_path, schema_name, allow_empty=False)
    assert not empty_fail.is_valid


def test_validate_mayors_politics_valid_and_invalid_mock_rows() -> None:
    valid_df = pd.DataFrame(
        [
            {
                "county": "臺南市",
                "election_year": "2022",
                "mayor_name": "測試首長甲",
                "mayor_party": "民主進步黨",
                "mayor_gender": "M",
                "birth_date": "1963-09-26",
                "term_start_date": "2022-12-25",
                "term_end_date": "2026-12-25",
                "term_total_years": "4.0",
                "is_acting": "0",
                "corp_donation_income_twd": "15000000",
                "total_donation_income_twd": "50000000",
                "corp_donation_ratio": "30.0",
                "data_source_note": "mock_unit_test",
            }
        ]
    )
    res_ok = validate_dataframe(valid_df, "mayors_politics")
    assert res_ok.is_valid, res_ok.format_report()

    # Invalid cases: mismatched ratio, inverted dates, bad party
    bad_df = valid_df.copy()
    bad_df.loc[0, "corp_donation_ratio"] = "85.0"
    bad_df.loc[0, "term_end_date"] = "2021-01-01"
    bad_df.loc[0, "mayor_party"] = "不存在黨"
    res_bad = validate_dataframe(bad_df, "mayors_politics")
    assert not res_bad.is_valid
    assert len(res_bad.errors) >= 3


def test_validate_disaster_history_catches_duplicates_and_negative_values() -> None:
    df = pd.DataFrame(
        [
            {
                "typhoon_id": "202403",
                "typhoon_name": "凱米",
                "warning_end_date": "2024-07-26",
                "county": "臺南市",
                "casualties_total": "10",
                "agri_crop_loss_10m_twd": "42.5",
                "data_source_note": "mock",
            },
            {
                "typhoon_id": "202403",
                "typhoon_name": "凱米",
                "warning_end_date": "2024-07-26",
                "county": "台南市",  # Same canonical county -> duplicate primary key!
                "casualties_total": "-1",
                "agri_crop_loss_10m_twd": "1.0",
                "data_source_note": "mock",
            },
        ]
    )
    result = validate_dataframe(df, "disaster_history")
    assert not result.is_valid
    joined = "\n".join(result.errors)
    assert "Duplicate primary key" in joined
    assert "< min 0" in joined


def test_validator_cli_exit_codes(tmp_path: Path) -> None:
    csv_path = tmp_path / "socioecon.csv"
    csv_path.write_text(
        "year,county,dependency_ratio,social_increase_rate,unemployment_rate,"
        "service_sector_rate,college_edu_rate,data_source_note\n"
        "2023,臺南市,42.5,1.2,3.4,56.1,46.8,mock\n",
        encoding="utf-8",
    )
    assert validator_cli_main(["--schema", "county_socioecon", "--file", str(csv_path)]) == 0
    assert (
        validator_cli_main(["--schema", "county_socioecon", "--file", str(tmp_path / "missing.csv")])
        == 1
    )
