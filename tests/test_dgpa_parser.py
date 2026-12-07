"""Unit tests for DGPA ROC date parsing, HTML table extraction, and announcement rules."""

from __future__ import annotations

import pytest

from src.etl.fetch_dgpa_holidays import (
    parse_dgpa_announcement,
    parse_nds_html_table,
    parse_roc_date_from_title,
)


@pytest.mark.parametrize(
    ("title", "expected"),
    [
        ("113年7月25日天然災害停止辦公及上課情形", "2024-07-25"),
        ("110.09.12 110年9月12日天然災害停止辦公及上課情形", "2021-09-12"),
        ("115年10月24日天然災害停止辦公及上課情形", "2026-10-24"),
        ("無日期公告標題", None),
    ],
)
def test_parse_roc_date_from_title(title: str, expected: str | None) -> None:
    assert parse_roc_date_from_title(title) == expected


@pytest.mark.parametrize(
    ("text", "expected_label", "expected_review"),
    [
        ("今天停止上班、停止上課。", 1, 0),
        ("今天已達停止上班及上課標準。", 1, 0),
        ("今天上午照常上班、照常上課。今天下午停止上班、停止上課。", 1, 0),
        ("今天晚上06:00起停止上班、停止上課。 明天停止上班、停止上課。", 1, 0),
        ("今天晚上6時起停止上班、停止上課。", 1, 0),
        ("今天停止上班、停止上課。 新營區:明天停止上班、停止上課。", 1, 0),
        ("今天照常上班、照常上課。 明天停止上班、停止上課。", 0, 0),
        ("今天未達停止上班及上課標準。 明天已達停止上班及上課標準。", 0, 0),
        ("明天停止上班、停止上課。", 0, 0),
        ("尚未列入警戒區。 明天停止上班、停止上課。", 0, 0),
        ("今天照常上班、照常上課。 綠島鄉:今天晚上06:00起停止上班、停止上課。", 0, 0),
        ("今天未達停止上班及上課標準。 瑞芳區:今天已達停止上班及上課標準。", 0, 0),
        ("今天照常上班、照常上課。", 0, 0),
        ("尚未列入警戒區。", 0, 0),
        ("今天照常上班、停止上課。", 0, 0),
        ("未達停止上班及上課標準。", 0, 0),
        ("那瑪夏區:今天停止上班、停止上課。其餘地區照常上班、照常上課。", 0, 0),
        ("桃源區:今天停止上班、停止上課。六龜區:今天停止上班、停止上課。", 0, 0),
        ("霧臺鄉:今天停止上班、停止上課。", 0, 0),
    ],
)
def test_parse_dgpa_announcement_rules(
    text: str, expected_label: int, expected_review: int
) -> None:
    label, review = parse_dgpa_announcement(text)
    assert label == expected_label
    assert review == expected_review


def test_parse_nds_html_table_extracts_normalized_counties() -> None:
    mock_html = """
    <html><body><table>
      <tr><th>區域</th><th>縣市名稱</th><th>是否停止上班上課情形</th></tr>
      <tr><td>南部地區</td><td>台南市</td><td>今天停止上班、停止上課。</td></tr>
      <tr><td>南部地區</td><td>高雄市</td><td>桃源區:今天停止上班、停止上課。其餘地區照常上班、照常上課。</td></tr>
      <tr><td>北部地區</td><td>台北市</td><td>今天照常上班、照常上課。</td></tr>
    </table></body></html>
    """
    parsed = parse_nds_html_table(mock_html)
    assert parsed["臺南市"] == "今天停止上班、停止上課。"
    assert "其餘地區照常上班" in parsed["高雄市"]
    assert parsed["臺北市"] == "今天照常上班、照常上課。"
