"""Presentation-only helpers for the VN-AQI PM2.5 component.

Use breakpoints from app.aqi at the call site; never replace the AQI/NowCast
calculation with this display helper. No Streamlit or model dependencies.
"""
from __future__ import annotations

from bisect import bisect_right
from math import isfinite
from typing import Sequence

LEVEL_CLASSES = {
    "Tốt": "good",
    "Trung bình": "moderate",
    "Kém": "poor",
    "Xấu": "bad",
    "Rất xấu": "very-bad",
    "Nguy hại": "hazardous",
}


def level_class(label: str) -> str:
    """Safe CSS class suffix for the muted air-quality level palette."""
    return LEVEL_CLASSES.get(label, "neutral")


def interpolation_interval(
    nowcast: float,
    concentrations: Sequence[float],
    indices: Sequence[int],
) -> tuple[float, float, int, int] | None:
    """Get the Table-2 endpoints used to EXPLAIN an existing AQI result.

    Returns None at/above the source table's upper cap. The official
    computed and rounded index always comes from app.aqi.pm25_index.
    """
    value = float(nowcast)
    if not isfinite(value) or value < 0:
        raise ValueError("NowCast phải hữu hạn và không âm.")
    if len(concentrations) != len(indices) or len(concentrations) < 2:
        raise ValueError("Bảng mốc VN-AQI không hợp lệ.")
    if any(b <= a for a, b in zip(concentrations, concentrations[1:])):
        raise ValueError("Các mốc PM2.5 phải tăng dần.")
    if value >= concentrations[-1]:
        return None
    idx = max(0, min(len(concentrations) - 2, bisect_right(concentrations, value) - 1))
    return concentrations[idx], concentrations[idx+1], indices[idx], indices[idx+1]
