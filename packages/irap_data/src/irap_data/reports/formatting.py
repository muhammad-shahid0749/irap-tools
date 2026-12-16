"""Formatting of the counts, shares and ratios of the statistics (`statistics`) in tables."""

import numpy as np


def format_count(n: int) -> str:
    return f"{n:,}"


def format_share(x: float) -> str:
    """Format a share with one decimal, with a bound for a share that would round to 0% or 100%
    without being either, e.g. 2 missing labels of 10,000, and '' for NaN."""
    if np.isnan(x):
        return ""
    if 0 < x < 0.0005:
        return "<0.1%"
    if 0.9995 <= x < 1:
        return ">99.9%"
    return f"{x:.1%}"


def format_ratio(x: float) -> str:
    if np.isnan(x):
        return ""
    return f"{x:,.0f}" if x >= 10 else f"{x:.1f}"


def format_sequence_length_range(lengths: np.ndarray) -> str:
    """Format the smallest / median / largest number of segments of road sequences, '' without
    sequences."""
    if not lengths.size:
        return ""
    return f"{lengths.min()} / {np.median(lengths):g} / {lengths.max()}"


def format_road_length_km(length_m: float) -> str:
    return f"{length_m / 1000:,.1f}"


def format_effective_num_classes(x: float) -> str:
    """Format `AttributeDistribution.effective_num_classes`, '' for NaN."""
    return "" if np.isnan(x) else f"{x:.1f}"


def format_class_count(n: int, share: float | None = None) -> str:
    """Format a class count, with its share if given and the count is not zero."""
    if n == 0 or share is None:
        return format_count(n)
    return f"{format_count(n)} ({format_share(share)})"
