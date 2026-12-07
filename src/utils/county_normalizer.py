"""Canonicalization utilities for Taiwan's 22 counties and cities."""

from __future__ import annotations

import re

# Official names using standard Traditional Chinese "臺"
CANONICAL_COUNTIES: tuple[str, ...] = (
    "基隆市",
    "臺北市",
    "新北市",
    "桃園市",
    "新竹市",
    "新竹縣",
    "苗栗縣",
    "臺中市",
    "彰化縣",
    "南投縣",
    "雲林縣",
    "嘉義市",
    "嘉義縣",
    "臺南市",
    "高雄市",
    "屏東縣",
    "宜蘭縣",
    "花蓮縣",
    "臺東縣",
    "澎湖縣",
    "金門縣",
    "連江縣",
)

_CANONICAL_SET: frozenset[str] = frozenset(CANONICAL_COUNTIES)

# Unambiguous aliases (avoiding ambiguous short forms like "新竹" or "嘉義")
_EXACT_ALIASES: dict[str, str] = {
    "基隆": "基隆市",
    "臺北": "臺北市",
    "台北": "臺北市",
    "新北": "新北市",
    "桃園": "桃園市",
    "桃園縣": "桃園市",
    "苗栗": "苗栗縣",
    "臺中": "臺中市",
    "台中": "臺中市",
    "彰化": "彰化縣",
    "南投": "南投縣",
    "雲林": "雲林縣",
    "臺南": "臺南市",
    "台南": "臺南市",
    "高雄": "高雄市",
    "屏東": "屏東縣",
    "宜蘭": "宜蘭縣",
    "花蓮": "花蓮縣",
    "臺東": "臺東縣",
    "台東": "臺東縣",
    "澎湖": "澎湖縣",
    "金門": "金門縣",
    "連江": "連江縣",
    "馬祖": "連江縣",
}


def get_all_counties() -> list[str]:
    """Return the ordered list of all 22 canonical Taiwan county/city names."""
    return list(CANONICAL_COUNTIES)


def normalize_county(name: str, *, allow_short_name: bool = True) -> str:
    """Normalize a Taiwan county/city name to its canonical official form.

    Handles whitespace stripping, "台" -> "臺" unification, trailing "政府" removal
    (e.g. "臺南市政府" -> "臺南市"), and optional unambiguous short names.

    Raises:
        ValueError: If the name cannot be unambiguously mapped to one of the 22 counties.
    """
    if not isinstance(name, str):
        raise ValueError(f"County name must be a string, got {type(name).__name__}")

    cleaned = re.sub(r"\s+", "", name).replace("台", "臺")
    if cleaned.endswith("政府"):
        cleaned = cleaned[:-2]

    if cleaned in _CANONICAL_SET:
        return cleaned

    if allow_short_name and cleaned in _EXACT_ALIASES:
        return _EXACT_ALIASES[cleaned]

    raise ValueError(
        f"Unrecognized or ambiguous county name: {name!r}. "
        f"Expected one of the 22 canonical names (e.g., '臺南市', '新竹市', '新竹縣')."
    )


def is_valid_county(name: str, *, allow_short_name: bool = False) -> bool:
    """Return True if `name` maps to a valid canonical Taiwan county/city."""
    try:
        normalize_county(name, allow_short_name=allow_short_name)
        return True
    except ValueError:
        return False
