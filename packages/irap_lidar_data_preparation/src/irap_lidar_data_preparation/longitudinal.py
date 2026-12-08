"""Measurements along the road: grade, speed humps and kerb cuts (driveways)."""

import dataclasses as dc

import numpy as np
from scipy import ndimage


def compute_grade_percent(stations_m: np.ndarray, road_z: np.ndarray, centre_m: float, window_m: float) -> float:
    """Absolute slope, in %, of a least-squares line of road height against station over
    `[centre_m - window_m / 2, centre_m + window_m / 2]`; NaN with fewer than 3 samples."""
    m = np.abs(stations_m - centre_m) <= window_m / 2
    m &= np.isfinite(road_z)
    if m.sum() < 3:
        return float("nan")
    return float(abs(np.polyfit(stations_m[m], road_z[m], 1)[0]) * 100.0)


def compute_lane_surface_heights(stations_m: np.ndarray, offsets_m: np.ndarray, z: np.ndarray,
                                 *, bin_size_m: float, half_width_m: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Lowest height per station bin of the points within `half_width_m` of the trajectory.

    Returns:
        Bin centres `(B,)` and heights `(B,)`, NaN for empty bins.
    """
    m = np.abs(offsets_m) <= half_width_m
    st, h = stations_m[m], z[m]
    if len(st) == 0:
        return np.zeros(0), np.zeros(0)
    lo = np.floor(st.min() / bin_size_m) * bin_size_m
    b = ((st - lo) / bin_size_m).astype(np.int64)
    out = np.full(int(b.max()) + 1, np.inf)
    np.minimum.at(out, b, h)
    out[np.isinf(out)] = np.nan
    return lo + (np.arange(len(out)) + 0.5) * bin_size_m, out


@dc.dataclass(frozen=True)
class HumpConfig:
    bin_size_m: float = 0.25
    trend_window_m: float = 20.0
    height_range_m: tuple[float, float] = (0.04, 0.18)
    length_range_m: tuple[float, float] = (1.5, 8.0)


def detect_speed_humps(centres_m: np.ndarray, heights_m: np.ndarray, config: HumpConfig = HumpConfig()) -> list[float]:
    """Stations of bumps in the lane surface whose height above the running median of the surface
    and whose length are within the ranges of `config` (speed humps and raised platforms)."""
    if len(heights_m) < 5:
        return []
    filled = _fill_nan_linear(heights_m)
    window = max(3, int(round(config.trend_window_m / config.bin_size_m)) | 1)
    trend = ndimage.median_filter(filled, size=window, mode="nearest")
    excess = filled - trend
    labels, num = ndimage.label(excess >= config.height_range_m[0])
    stations = []
    for k in range(1, num + 1):
        members = np.flatnonzero(labels == k)
        length = len(members) * config.bin_size_m
        peak = float(excess[members].max())
        if (config.length_range_m[0] <= length <= config.length_range_m[1]
                and peak <= config.height_range_m[1]):
            stations.append(float(centres_m[members].mean()))
    return stations


def _fill_nan_linear(values: np.ndarray) -> np.ndarray:
    ok = np.isfinite(values)
    if ok.all() or not ok.any():
        return np.nan_to_num(values)
    idx = np.arange(len(values))
    return np.interp(idx, idx[ok], values[ok])


@dc.dataclass(frozen=True)
class KerbCutConfig:
    """A kerb cut is a run of low kerb step between normal kerb steps (Australian driveway
    laybacks). Lengths and heights in m."""

    bin_size_m: float = 0.5
    max_cut_step_m: float = 0.05
    min_kerb_step_m: float = 0.08
    length_range_m: tuple[float, float] = (2.0, 12.0)
    inner_m: float = 0.4
    outer_m: float = 0.6


def compute_kerb_step_along(stations_m: np.ndarray, offsets_m: np.ndarray, z: np.ndarray,
                            kerb_offsets_m: np.ndarray, side: int,
                            config: KerbCutConfig = KerbCutConfig()) -> tuple[np.ndarray, np.ndarray]:
    """Kerb step height per station bin: the lowest point within `outer_m` outside the kerb line
    minus the lowest point within `inner_m` inside it.

    Args:
        kerb_offsets_m: `(N,)` the kerb offset at the station of each point (NaN if unknown).
        side: +1 for a kerb on the left, -1 on the right.

    Returns:
        Bin centres `(B,)` and steps `(B,)`, NaN where either side has no point.
    """
    rel = side * (offsets_m - kerb_offsets_m)  # positive outwards
    inner = (rel >= -config.inner_m) & (rel < 0)
    outer = (rel >= 0.1) & (rel <= config.outer_m)
    if not (inner.any() and outer.any()):
        return np.zeros(0), np.zeros(0)
    lo = np.floor(stations_m.min() / config.bin_size_m) * config.bin_size_m
    num_bins = int((stations_m.max() - lo) / config.bin_size_m) + 1

    def lowest(mask):
        out = np.full(num_bins, np.inf)
        np.minimum.at(out, ((stations_m[mask] - lo) / config.bin_size_m).astype(np.int64), z[mask])
        out[np.isinf(out)] = np.nan
        return out

    return lo + (np.arange(num_bins) + 0.5) * config.bin_size_m, lowest(outer) - lowest(inner)


def detect_kerb_cuts(centres_m: np.ndarray, steps_m: np.ndarray, config: KerbCutConfig = KerbCutConfig()) -> list[float]:
    """Stations of kerb cuts: runs of step `<= max_cut_step_m` with a length in `length_range_m`,
    bounded on both sides by a step `>= min_kerb_step_m` (within 2 bins)."""
    if len(steps_m) < 3:
        return []
    is_low = np.nan_to_num(steps_m, nan=np.inf) <= config.max_cut_step_m
    is_kerb = np.nan_to_num(steps_m, nan=-np.inf) >= config.min_kerb_step_m
    labels, num = ndimage.label(is_low)
    stations = []
    for k in range(1, num + 1):
        members = np.flatnonzero(labels == k)
        length = len(members) * config.bin_size_m
        before = is_kerb[max(0, members[0] - 2):members[0]].any()
        after = is_kerb[members[-1] + 1:members[-1] + 3].any()
        if config.length_range_m[0] <= length <= config.length_range_m[1] and before and after:
            stations.append(float(centres_m[members].mean()))
    return stations
