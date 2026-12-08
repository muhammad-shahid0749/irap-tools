"""Road markings from the intensity of the points on the road surface.

MLS intensity depends on the range and incidence angle, so a point counts as paint when its
intensity is a multiple of the median intensity of the road surface at nearly the same offset
(`MarkingConfig.reference_half_window_m`). Markings are narrow, so they do not move that median.
"""

import dataclasses as dc
import warnings

import numpy as np
from scipy import ndimage

from .cross_section import CrossSectionProfile


@dc.dataclass(frozen=True)
class MarkingConfig:
    """Thresholds of the marking detection. Lengths in m."""

    min_intensity_ratio: float = 1.8
    reference_half_window_m: float = 1.0
    max_height_above_surface_m: float = 0.05
    cell_length_m: float = 0.1
    bin_size_m: float = 0.05
    #: A longitudinal line covers at least this fraction of the slice length (a dashed lane line
    #: of 3 m dashes and 9 m gaps covers about 0.25).
    min_line_coverage: float = 0.12
    min_continuous_coverage: float = 0.7
    #: A line has at least one painted run this long (dashes are about 3 m in Australia), which
    #: rejects scattered bright points.
    min_dash_length_m: float = 1.0
    max_line_width_m: float = 0.4
    #: Bright strips this close to a kerb are the concrete gutter, not paint.
    gutter_width_m: float = 0.6
    #: A transverse line (stop or give-way line) covers this fraction of the carriageway width.
    min_transverse_coverage: float = 0.5
    #: Zebra crossing: at least this many longitudinal stripes with these spacings.
    min_zebra_stripes: int = 4
    zebra_spacing_range_m: tuple[float, float] = (0.8, 1.6)


@dc.dataclass(frozen=True)
class LongitudinalLine:
    """A painted line along the road.

    Attributes:
        offset_m: Offset of the line centre.
        coverage: Fraction of the slice length that is painted, in `[0, 1]`.
        is_continuous: Whether `coverage >= MarkingConfig.min_continuous_coverage`.
    """

    offset_m: float
    coverage: float
    is_continuous: bool


@dc.dataclass(frozen=True)
class SliceMarkings:
    """Markings of a road slice.

    Attributes:
        lines: Longitudinal lines, by ascending offset.
        transverse_line_stations_m: Stations of transverse lines (stop / give-way lines).
        has_zebra_crossing: Whether a zebra crossing is in the slice.
        num_painted_points: Points classified as paint.
    """

    lines: tuple[LongitudinalLine, ...]
    transverse_line_stations_m: tuple[float, ...]
    has_zebra_crossing: bool
    num_painted_points: int


def classify_painted_points(
    offsets_m: np.ndarray,
    heights_m: np.ndarray,
    intensity: np.ndarray,
    profile: CrossSectionProfile,
    config: MarkingConfig = MarkingConfig(),
) -> np.ndarray:
    """`(N,)` bool: points on the road surface whose intensity marks them as paint."""
    b = np.clip(np.round((offsets_m - profile.offsets_m[0]) / profile.bin_size_m).astype(np.int64),
                0, len(profile.offsets_m) - 1)
    on_surface = np.abs(heights_m - profile.surface_z[b]) <= config.max_height_above_surface_m
    window = 2 * int(round(config.reference_half_window_m / profile.bin_size_m)) + 1
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # NaN where the profile has no data
        reference = ndimage.generic_filter(profile.intensity, np.nanmedian, size=window, mode="nearest")
    return on_surface & (intensity >= config.min_intensity_ratio * reference[b])


def detect_slice_markings(
    stations_m: np.ndarray,
    offsets_m: np.ndarray,
    is_painted: np.ndarray,
    carriageway_ranges_m: list[tuple[float, float]],
    kerb_offsets_m: list[float],
    config: MarkingConfig = MarkingConfig(),
) -> SliceMarkings:
    """Finds lines in the painted points of a slice.

    Args:
        stations_m, offsets_m, is_painted: `(N,)` of the slice points.
        carriageway_ranges_m: `(low, high)` offset ranges of sealed carriageway. Paint outside
            them is ignored.
        kerb_offsets_m: Kerbs, near which bright strips are taken as gutters.
    """
    st, off = stations_m[is_painted], offsets_m[is_painted]
    on_road = np.zeros(len(off), dtype=bool)
    for lo, hi in carriageway_ranges_m:
        on_road |= (off >= lo) & (off <= hi)
    for kerb in kerb_offsets_m:
        on_road &= np.abs(off - kerb) > config.gutter_width_m
    st, off = st[on_road], off[on_road]
    if len(stations_m) == 0:
        return SliceMarkings((), (), False, 0)
    s0, s1 = float(stations_m.min()), float(stations_m.max())
    num_cells = max(1, int(np.ceil((s1 - s0) / config.cell_length_m)))
    lo = min(r[0] for r in carriageway_ranges_m) if carriageway_ranges_m else -1.0
    hi = max(r[1] for r in carriageway_ranges_m) if carriageway_ranges_m else 1.0
    num_bins = max(1, int(np.ceil((hi - lo) / config.bin_size_m)) + 1)
    grid = np.zeros((num_cells, num_bins), dtype=bool)
    if len(st):
        grid[np.clip(((st - s0) / config.cell_length_m).astype(int), 0, num_cells - 1),
             np.clip(((off - lo) / config.bin_size_m).astype(int), 0, num_bins - 1)] = True
    centres = lo + (np.arange(num_bins) + 0.5) * config.bin_size_m

    widened = ndimage.maximum_filter1d(grid, size=3, axis=1)
    lines = _find_line_peaks(widened, centres, config)
    transverse = _find_transverse_lines(grid, centres, carriageway_ranges_m, s0, config)
    return SliceMarkings(tuple(lines), tuple(transverse), _is_zebra(lines, config), int(len(st)))


def _find_line_peaks(widened: np.ndarray, centres: np.ndarray, config: MarkingConfig) -> list[LongitudinalLine]:
    coverage = widened.mean(axis=0)
    is_line = coverage >= config.min_line_coverage
    min_dash_cells = int(round(config.min_dash_length_m / config.cell_length_m))
    labels, num = ndimage.label(is_line)
    lines = []
    for k in range(1, num + 1):
        members = np.flatnonzero(labels == k)
        width = len(members) * (centres[1] - centres[0]) if len(centres) > 1 else 0.0
        if width > config.max_line_width_m + 0.1:  # 0.1: the 3-bin widening of the coverage
            continue
        peak = members[np.argmax(coverage[members])]
        if _get_longest_run(widened[:, peak]) < min_dash_cells:
            continue
        cov = float(coverage[peak])
        lines.append(LongitudinalLine(float(centres[peak]), cov, cov >= config.min_continuous_coverage))
    return lines


def _get_longest_run(flags: np.ndarray) -> int:
    labels, num = ndimage.label(flags)
    return int(np.bincount(labels)[1:].max()) if num else 0


def _find_transverse_lines(grid: np.ndarray, centres: np.ndarray,
                           carriageway_ranges_m: list[tuple[float, float]], s0: float,
                           config: MarkingConfig) -> list[float]:
    if not carriageway_ranges_m:
        return []
    in_road = np.zeros(len(centres), dtype=bool)
    for lo, hi in carriageway_ranges_m:
        in_road |= (centres >= lo) & (centres <= hi)
    if not in_road.any():
        return []
    row_coverage = grid[:, in_road].mean(axis=1)
    labels, num = ndimage.label(row_coverage >= config.min_transverse_coverage)
    return [s0 + (np.flatnonzero(labels == k).mean() + 0.5) * config.cell_length_m for k in range(1, num + 1)]


def _is_zebra(lines: list[LongitudinalLine], config: MarkingConfig) -> bool:
    offsets = np.array([ln.offset_m for ln in lines])
    if len(offsets) < config.min_zebra_stripes:
        return False
    spacing = np.diff(offsets)
    lo, hi = config.zebra_spacing_range_m
    is_regular = (spacing >= lo) & (spacing <= hi)
    longest_run, run = 0, 0
    for flag in is_regular:
        run = run + 1 if flag else 0
        longest_run = max(longest_run, run)
    return longest_run + 1 >= config.min_zebra_stripes
