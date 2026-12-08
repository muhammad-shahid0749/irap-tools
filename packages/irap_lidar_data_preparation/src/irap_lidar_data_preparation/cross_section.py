"""Cross-section of the ground surface across the road: road edges, kerbs, median and sidewalks.

All offsets are in the road frame (`road_frame.RoadFrame`): positive to the left of the driving
direction, 0 on the trajectory. Heights are relative to the road surface under the trajectory.
"""

import dataclasses as dc
import warnings

import numpy as np

#: Sides in the road frame: +1 is left of the driving direction, -1 right.
LEFT, RIGHT = 1, -1


@dc.dataclass(frozen=True)
class CrossSectionProfile:
    """Per-offset statistics of the surface points of a road slice.

    Attributes:
        offsets_m: `(B,)` bin centres, ascending.
        surface_z: `(B,)` surface height, m, NaN where there is no data: a quantile over the
            sub-slices of the minimum height in each cell.
        intensity: `(B,)` intensity of the points within 5 cm of the cell minimum.
        greenness: `(B,)` `G - (R + B) / 2` of those points (0-255 scale), NaN if no colour.
        roughness: `(B,)` 75th percentile height above the cell minimum of the points within
            0.3 m of it, m. Grass and gravel are rougher than seal and concrete.
    """

    offsets_m: np.ndarray
    surface_z: np.ndarray
    intensity: np.ndarray
    greenness: np.ndarray
    roughness: np.ndarray

    @property
    def bin_size_m(self) -> float:
        return float(self.offsets_m[1] - self.offsets_m[0])

    def index_of(self, offset_m: float) -> int:
        return int(np.clip(np.round((offset_m - self.offsets_m[0]) / self.bin_size_m), 0,
                           len(self.offsets_m) - 1))

    def get_reference_value(self, field: str, half_width_m: float = 1.5) -> float:
        """Median of a field over the trajectory lane (`|offset| <= half_width_m`), which is road.

        Thresholds on greenness and roughness are relative to these values, because the noise of
        merged multi-pass MLS raises the roughness of every surface.
        """
        values = getattr(self, field)[np.abs(self.offsets_m) <= half_width_m]
        values = values[np.isfinite(values)]
        return float(np.median(values)) if len(values) else float("nan")


def compute_cross_section_profile(
    stations_m: np.ndarray,
    offsets_m: np.ndarray,
    heights_m: np.ndarray,
    intensity: np.ndarray,
    rgb: np.ndarray | None,
    *,
    half_width_m: float,
    bin_size_m: float = 0.05,
    sub_slice_length_m: float = 1.0,
    surface_quantile: float = 0.25,
) -> CrossSectionProfile:
    """Builds the profile of the points of one slice (all arrays `(N,)`, `rgb` `(N, 3)`).

    Statistics are computed per cell (sub-slice along the road x offset bin) and then combined over
    the sub-slices of each bin: a quantile of the minima for the surface, medians for the rest.
    Vehicles and other objects that cover part of the slice length affect only some cells.
    """
    num_bins = int(round(2 * half_width_m / bin_size_m)) + 1
    centres = np.linspace(-half_width_m, half_width_m, num_bins)
    b = np.round((offsets_m + half_width_m) / bin_size_m).astype(np.int64)
    inside = (b >= 0) & (b < num_bins)
    if not inside.any():
        nan = np.full(num_bins, np.nan)
        return CrossSectionProfile(centres, nan, nan.copy(), nan.copy(), nan.copy())
    b, st, h, inten = b[inside], stations_m[inside], heights_m[inside], intensity[inside]
    sub = np.floor((st - st.min()) / sub_slice_length_m).astype(np.int64)
    num_sub = int(sub.max()) + 1
    cell = sub * num_bins + b
    num_cells = num_sub * num_bins

    cell_min = _grouped_quantiles(cell, h, num_cells, (0.0,))[0]
    rel = h - cell_min[cell]
    near = rel <= 0.05
    low = rel <= 0.3
    cell_intensity = _grouped_quantiles(cell[near], inten[near], num_cells, (0.5,))[0]
    cell_spread = _grouped_quantiles(cell[low], rel[low], num_cells, (0.75,))[0]
    if rgb is not None:
        c = rgb[inside][near].astype(np.float32)
        cell_green = _grouped_mean(cell[near], c[:, 1] - 0.5 * (c[:, 0] + c[:, 2]), num_cells)
    else:
        cell_green = np.full(num_cells, np.nan)

    as_grid = lambda a: a.reshape(num_sub, num_bins)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN bins stay NaN
        surface = _nanquantile_axis0(as_grid(cell_min), surface_quantile)
        return CrossSectionProfile(
            centres, surface, np.nanmedian(as_grid(cell_intensity), axis=0),
            np.nanmedian(as_grid(cell_green), axis=0), np.nanmedian(as_grid(cell_spread), axis=0))


def _nanquantile_axis0(a: np.ndarray, q: float) -> np.ndarray:
    """`np.nanquantile(a, q, axis=0)` (method 'linear', same values) for a 2-D float array, without
    numpy's loop over the columns. NaN for all-NaN columns."""
    a = np.sort(a, axis=0)  # NaN last
    n = (~np.isnan(a)).sum(axis=0)
    virtual = (n - 1) * q
    lo = np.floor(virtual)
    t = virtual - lo
    lo = np.clip(lo.astype(np.int64), 0, max(0, a.shape[0] - 1))
    hi = np.clip(lo + 1, 0, np.maximum(n - 1, 0))
    cols = np.arange(a.shape[1])
    below, above = a[lo, cols], a[hi, cols]
    diff = above - below
    out = below + diff * t
    np.subtract(above, diff * (1 - t), out=out, where=t >= 0.5)  # as numpy's _lerp
    out[n == 0] = np.nan
    return out


def _grouped_quantiles(groups: np.ndarray, values: np.ndarray, num_groups: int,
                       quantiles: tuple[float, ...]) -> list[np.ndarray]:
    """Per-group quantiles (nearest rank), NaN for empty groups."""
    out = [np.full(num_groups, np.nan) for _ in quantiles]
    if len(groups) == 0:
        return out
    order = np.lexsort((values, groups))
    g, v = groups[order], values[order]
    present, starts, counts = np.unique(g, return_index=True, return_counts=True)
    for o, q in zip(out, quantiles):
        o[present] = v[starts + np.floor(q * (counts - 1) + 0.5).astype(np.int64)]
    return out


def _grouped_mean(groups: np.ndarray, values: np.ndarray, num_groups: int) -> np.ndarray:
    counts = np.bincount(groups, minlength=num_groups)
    sums = np.bincount(groups, weights=values, minlength=num_groups)
    return np.where(counts > 0, sums / np.maximum(counts, 1), np.nan)


# Road edges #######################################################################################

@dc.dataclass(frozen=True)
class RoadEdge:
    """Where the sealed carriageway that contains the trajectory ends on one side.

    Attributes:
        offset_m: Offset of the edge (signed, in the road frame), or NaN if not found.
        kind: `'kerb'` (a step up), `'drop'` (a step down, e.g. an embankment), `'surface_change'`
            (seal to grass or gravel without a step) or `'not_found'`.
        step_height_m: Height of the step (positive up), NaN unless `kind` is `'kerb'` or `'drop'`.
    """

    offset_m: float
    kind: str
    step_height_m: float = float("nan")

    @property
    def is_found(self) -> bool:
        return self.kind != "not_found"


@dc.dataclass(frozen=True)
class EdgeDetectionConfig:
    """Thresholds of `detect_road_edge`. Heights and lengths in m, greenness on a 0-255 scale."""

    min_kerb_step_m: float = 0.06
    max_kerb_step_m: float = 0.40
    step_run_m: float = 0.40
    min_drop_m: float = 0.25
    max_search_m: float = 16.0
    max_gap_m: float = 2.5
    #: Greenness and roughness above those of the trajectory lane that mark an unsealed surface.
    min_excess_greenness: float = 10.0
    min_excess_roughness_m: float = 0.04
    min_surface_change_run_m: float = 1.0
    #: A kerb up to this far beyond a surface change still ends the carriageway (a grass-filled
    #: gutter or leaf litter in front of the kerb).
    kerb_after_surface_change_tolerance_m: float = 1.5


def _side_indices(profile: CrossSectionProfile, side: int, start_offset_m: float, max_search_m: float):
    i0 = profile.index_of(start_offset_m)
    i1 = profile.index_of(start_offset_m + side * max_search_m)
    return np.arange(i0, i1 + side, side)


def detect_road_edge(
    profile: CrossSectionProfile,
    side: int,
    config: EdgeDetectionConfig = EdgeDetectionConfig(),
    *,
    start_offset_m: float = 0.0,
) -> RoadEdge:
    """The first road edge on `side` (`LEFT` or `RIGHT`), walking outwards from `start_offset_m`.

    Candidates are the first step (a kerb: the surface rises by `min_kerb_step_m` to
    `max_kerb_step_m` within `step_run_m` and stays up, or a drop by at least `min_drop_m`) and the
    first surface change (green or rough surface over `min_surface_change_run_m`). The step wins
    unless it lies more than `kerb_after_surface_change_tolerance_m` beyond the surface change. A
    data gap longer than `max_gap_m` (occlusion) ends the search.
    """
    idx = _side_indices(profile, side, start_offset_m, config.max_search_m)
    idx = idx[:_index_of_first_long_gap(profile.surface_z[idx], profile.bin_size_m, config.max_gap_m)]
    step = _find_first_step(profile, idx, config)
    change = _find_first_surface_change(profile, idx, config)
    if step is not None and (change is None or side * (step.offset_m - change.offset_m)
                             <= config.kerb_after_surface_change_tolerance_m):
        return step
    if change is not None:
        return change
    return RoadEdge(float("nan"), "not_found")


def _index_of_first_long_gap(z: np.ndarray, bin_size_m: float, max_gap_m: float) -> int:
    max_gap = int(round(max_gap_m / bin_size_m))
    gap = 0
    for k, v in enumerate(z):
        gap = gap + 1 if np.isnan(v) else 0
        if gap > max_gap:
            return k - gap + 1
    return len(z)


def _find_first_step(profile: CrossSectionProfile, idx: np.ndarray, config: EdgeDetectionConfig) -> RoadEdge | None:
    z = profile.surface_z
    run = max(1, int(round(config.step_run_m / profile.bin_size_m)))
    last_valid = None
    for k, i in enumerate(idx):
        if np.isnan(z[i]):
            continue
        if last_valid is not None:
            ahead_z = z[idx[k:k + run + 1]]
            if np.isfinite(ahead_z).sum() >= 2:
                base = z[last_valid]
                rise = np.nanmax(ahead_z) - base
                fall = base - np.nanmin(ahead_z)
                if config.min_kerb_step_m <= rise <= config.max_kerb_step_m and _is_step_sustained(
                        z, idx[k:], base + rise, run):
                    full_rise = min(np.nanmax(z[idx[k:k + 2 * run + 1]]) - base, config.max_kerb_step_m)
                    face = _locate_step_face(z, idx[k - 1:k + run + 1], rising=True)
                    return RoadEdge(float(profile.offsets_m[face]), "kerb", float(full_rise))
                if fall >= config.min_drop_m:
                    face = _locate_step_face(z, idx[k - 1:k + run + 1], rising=False)
                    return RoadEdge(float(profile.offsets_m[face]), "drop", float(-fall))
        last_valid = i
    return None


def _locate_step_face(z: np.ndarray, idx: np.ndarray, *, rising: bool) -> int:
    """The bin of `idx` before the largest rise (or fall) to the next valid bin: the foot of the
    kerb face, which is the edge of the carriageway."""
    valid = idx[np.isfinite(z[idx])]
    if len(valid) < 2:
        return int(idx[0])
    steps = np.diff(z[valid]) * (1 if rising else -1)
    return int(valid[int(np.argmax(steps))])


def _find_first_surface_change(profile: CrossSectionProfile, idx: np.ndarray,
                               config: EdgeDetectionConfig) -> RoadEdge | None:
    need = max(1, int(round(config.min_surface_change_run_m / profile.bin_size_m)))
    g = profile.greenness[idx] - np.nan_to_num(profile.get_reference_value("greenness"), nan=0.0)
    r = profile.roughness[idx] - np.nan_to_num(profile.get_reference_value("roughness"), nan=0.0)
    is_off_road = ((np.nan_to_num(g, nan=-np.inf) >= config.min_excess_greenness)
                   | (np.nan_to_num(r, nan=-np.inf) >= config.min_excess_roughness_m))
    run = 0
    for k, flag in enumerate(is_off_road):
        run = run + 1 if flag else 0
        if run >= need:
            return RoadEdge(float(profile.offsets_m[idx[k - need + 1]]), "surface_change")
    return None


def _is_step_sustained(z: np.ndarray, idx: np.ndarray, level: float, run: int) -> bool:
    """Whether the surface stays near or above `level` just after the step (not a gutter lip)."""
    after = z[idx[run:3 * run]]
    after = after[np.isfinite(after)]
    return len(after) > 0 and np.median(after) >= level - 0.03


# Beyond the edge: median and sidewalks ############################################################

@dc.dataclass(frozen=True)
class MedianMeasurement:
    """A physical median beyond the driver-side edge.

    Attributes:
        width_m: From the driver-side edge of the travelled carriageway to the near edge of the
            opposite carriageway, or NaN if no opposite carriageway was found.
        far_edge_offset_m: Offset of the near edge of the opposite carriageway.
    """

    width_m: float
    far_edge_offset_m: float


def detect_opposite_carriageway(
    profile: CrossSectionProfile,
    side: int,
    edge: RoadEdge,
    *,
    min_carriageway_width_m: float = 3.0,
    max_median_width_m: float = 30.0,
    max_height_difference_m: float = 1.0,
    max_excess_roughness_m: float = 0.015,
    max_excess_greenness: float = 5.0,
) -> MedianMeasurement | None:
    """Looks beyond `edge` for a second sealed carriageway (a divided road).

    A run of at least `min_carriageway_width_m` of surface as smooth and as little green as the
    trajectory lane (within the given excess), within `max_height_difference_m` of the travelled
    road and starting within `max_median_width_m` of the edge, is taken as the opposite carriageway.
    """
    if not edge.is_found:
        return None
    idx = _side_indices(profile, side, edge.offset_m + side * 0.5, max_median_width_m)
    rough = profile.roughness[idx] - profile.get_reference_value("roughness")
    green = profile.greenness[idx] - np.nan_to_num(profile.get_reference_value("greenness"), nan=0.0)
    is_road_like = (np.isfinite(profile.surface_z[idx])
                    & (np.abs(profile.surface_z[idx]) <= max_height_difference_m)
                    & (np.nan_to_num(rough, nan=1.0) <= max_excess_roughness_m)
                    & (np.nan_to_num(green, nan=0.0) <= max_excess_greenness))
    need = int(round(min_carriageway_width_m / profile.bin_size_m))
    run = 0
    for k, ok in enumerate(is_road_like):
        run = run + 1 if ok else 0
        if run >= need:
            start = idx[k - need + 1]
            far = float(profile.offsets_m[start])
            # A sealed shoulder or a driveway right at the kerb is not a median.
            if abs(far - edge.offset_m) < 1.0:
                return None
            return MedianMeasurement(abs(far - edge.offset_m), far)
    return None


@dc.dataclass(frozen=True)
class SidewalkMeasurement:
    """A footpath beyond a road edge.

    Attributes:
        offset_from_edge_m: Distance from the road edge to the near side of the footpath.
        width_m: Width of the footpath.
    """

    offset_from_edge_m: float
    width_m: float


def detect_sidewalk(
    profile: CrossSectionProfile,
    side: int,
    edge: RoadEdge,
    *,
    max_search_m: float = 10.0,
    min_width_m: float = 0.9,
    max_width_m: float = 6.0,
    max_excess_roughness_m: float = 0.02,
    max_excess_greenness: float = 6.0,
    max_cross_slope: float = 0.08,
    min_height_above_road_m: float = 0.03,
) -> SidewalkMeasurement | None:
    """Finds a near-level strip raised above the road beyond `edge`, as smooth and as little green
    as the trajectory lane (within the given excess).

    The search stops at the first strip at least `min_width_m` wide. A strip wider than
    `max_width_m` is a paved area (a forecourt or another carriageway), not a footpath.
    """
    if not edge.is_found or edge.kind == "drop":
        return None
    idx = _side_indices(profile, side, edge.offset_m + side * 0.1, max_search_m)
    z = profile.surface_z[idx]
    slope = np.abs(np.gradient(np.nan_to_num(z, nan=0.0))) / profile.bin_size_m
    rough = profile.roughness[idx] - profile.get_reference_value("roughness")
    green = profile.greenness[idx] - np.nan_to_num(profile.get_reference_value("greenness"), nan=0.0)
    is_path = (np.isfinite(z) & (z >= min_height_above_road_m)
               & (np.nan_to_num(rough, nan=1.0) <= max_excess_roughness_m)
               & (np.nan_to_num(green, nan=0.0) <= max_excess_greenness)
               & (slope <= max_cross_slope * 4))  # per-bin noise, the strip median is checked below
    need = int(round(min_width_m / profile.bin_size_m))
    k = 0
    while k < len(is_path):
        if not is_path[k]:
            k += 1
            continue
        start = k
        while k < len(is_path) and is_path[k]:
            k += 1
        if k - start >= need:
            strip = idx[start:k]
            width = (k - start) * profile.bin_size_m
            zs = profile.surface_z[strip]
            cross_slope = abs(np.polyfit(profile.offsets_m[strip], zs, 1)[0])
            if width <= max_width_m and cross_slope <= max_cross_slope:
                near = float(profile.offsets_m[strip[0]])
                return SidewalkMeasurement(abs(near - edge.offset_m), width)
    return None
