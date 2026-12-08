"""Model inputs of a segment: a bird's-eye-view (BEV) raster and point sets, in the road frame.

A sample covers the segment plus context before and after it (`SampleConfig`). The raster rows run
from the left edge of the corridor (row 0, offset `+half_width_m`) to the right edge, and the
columns along the driving direction. Mirroring the rows (and swapping the left / right labels)
gives a valid sample of the mirrored road.
"""

import dataclasses as dc

import numpy as np

from .point_io import (
    ALS_CLASS_BUILDING,
    ALS_CLASS_GROUND,
    ALS_CLASSES_VEGETATION,
    PointCloud,
)
from .road_frame import RoadFrame

#: BEV channels, in order. All are scaled to `[0, 1]` and stored as uint8.
BEV_CHANNELS = (
    "mls_log_density",          # log1p(count) / log1p(SampleConfig.max_density_count)
    "mls_surface_z",            # lowest road-relative height, [-1, 2] m
    "mls_max_height",           # highest height above ground, [0, 8] m
    "mls_intensity_ratio",      # surface intensity / median road intensity, [0, 4]
    "mls_red", "mls_green", "mls_blue",
    "mls_occupancy_low",        # any point 0.15-0.5 m above ground
    "mls_occupancy_mid",        # 0.5-2.5 m
    "mls_occupancy_high",       # above 2.5 m
    "als_max_height",           # [0, 30] m
    "als_vegetation_fraction",  # medium and high vegetation among non-ground points
    "als_building_fraction",
    "terrain_z",                # terrain height relative to the road, [-3, 3] m
)

#: Per-point features of the MLS point set, in order (see `make_point_sets`).
MLS_POINT_FEATURES = ("station", "offset", "road_z", "height_above_ground", "intensity_ratio",
                      "red", "green", "blue")
#: Per-point features of the ALS point set.
ALS_POINT_FEATURES = ("station", "offset", "road_z", "height_above_ground", "reflectance",
                      "is_ground", "is_vegetation", "is_building")


@dc.dataclass(frozen=True)
class SampleConfig:
    context_before_m: float = 10.0
    context_after_m: float = 10.0
    half_width_m: float = 25.0
    bev_cell_size_m: float = 0.1
    max_density_count: int = 200
    max_mls_points: int = 32768
    max_als_points: int = 8192
    point_voxel_size_m: float = 0.08


@dc.dataclass(frozen=True)
class SegmentWindow:
    """The road-frame window of a sample: stations `[start_m, end_m)` around a segment."""

    start_m: float
    end_m: float
    centre_m: float


def make_window(segment_start_m: float, segment_end_m: float, config: SampleConfig) -> SegmentWindow:
    return SegmentWindow(segment_start_m - config.context_before_m, segment_end_m + config.context_after_m,
                         0.5 * (segment_start_m + segment_end_m))


def _scale(values: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return np.clip((values - lo) / (hi - lo), 0.0, 1.0)


def _to_uint8(values: np.ndarray) -> np.ndarray:
    return np.round(np.nan_to_num(values, nan=0.0) * 255).astype(np.uint8)


def compute_road_intensity_reference(intensity: np.ndarray, road_relative_z: np.ndarray,
                                     offsets_m: np.ndarray, *, half_width_m: float = 1.5) -> float:
    """Median intensity of the surface points of the trajectory lane (the scaling of
    `mls_intensity_ratio`). Raises ValueError if there are none."""
    m = (np.abs(offsets_m) <= half_width_m) & (np.abs(road_relative_z) <= 0.1)
    if not m.any():
        raise ValueError("No road-surface points near the trajectory.")
    return float(np.median(intensity[m]))


def make_bev_raster(
    window: SegmentWindow,
    mls_s: np.ndarray, mls_t: np.ndarray, mls_road_z: np.ndarray, mls_hag: np.ndarray, mls: PointCloud,
    road_intensity: float,
    als_frame: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None,
    terrain_road_z_f,
    config: SampleConfig,
) -> np.ndarray:
    """`(len(BEV_CHANNELS), num_rows, num_cols)` uint8 raster of a window.

    Args:
        mls_*: Road-frame coordinates `(N,)` of the MLS points of the session, and the points.
        road_intensity: From `compute_road_intensity_reference`.
        als_frame: `(stations, offsets, road_z, height_above_ground, classification)` of the ALS
            points of the session, or None.
        terrain_road_z_f: `(stations, offsets)` -> terrain height relative to the road `(K,)`.
    """
    cell = config.bev_cell_size_m
    num_rows = int(round(2 * config.half_width_m / cell))
    num_cols = int(round((window.end_m - window.start_m) / cell))
    num_cells = num_rows * num_cols

    def cell_index(s, t):
        r = ((config.half_width_m - t) / cell).astype(np.int64)
        c = ((s - window.start_m) / cell).astype(np.int64)
        inside = (r >= 0) & (r < num_rows) & (c >= 0) & (c < num_cols)
        return r * num_cols + c, inside

    out = np.zeros((len(BEV_CHANNELS), num_cells), dtype=np.float32)
    idx, inside = cell_index(mls_s, mls_t)
    idx = idx[inside]
    road_z, hag = mls_road_z[inside], mls_hag[inside]
    counts = np.bincount(idx, minlength=num_cells)
    has = counts > 0
    out[0] = np.log1p(counts) / np.log1p(config.max_density_count)
    z_min = np.full(num_cells, np.inf)
    np.minimum.at(z_min, idx, road_z)
    out[1] = np.where(has, _scale(z_min, -1.0, 2.0), 0.0)
    h_max = np.zeros(num_cells)
    np.maximum.at(h_max, idx, hag)
    out[2] = _scale(h_max, 0.0, 8.0)
    near_surface = road_z - np.where(has, z_min, 0.0)[idx] <= 0.05
    sums = np.bincount(idx[near_surface], weights=mls.intensity[inside][near_surface], minlength=num_cells)
    n = np.bincount(idx[near_surface], minlength=num_cells)
    out[3] = np.where(n > 0, _scale(sums / np.maximum(n, 1) / road_intensity, 0.0, 4.0), 0.0)
    if mls.rgb is not None:
        for k in range(3):
            out[4 + k] = np.where(has, np.bincount(idx, weights=mls.rgb[inside][:, k], minlength=num_cells)
                                  / np.maximum(counts, 1) / 255.0, 0.0)
    for k, (lo, hi) in enumerate(((0.15, 0.5), (0.5, 2.5), (2.5, np.inf))):
        m = (hag >= lo) & (hag < hi)
        out[7 + k] = np.bincount(idx[m], minlength=num_cells) > 0

    if als_frame is not None:
        a_s, a_t, _, a_hag, a_cls = als_frame
        a_idx, a_in = cell_index(a_s, a_t)
        a_idx, a_hag, a_cls = a_idx[a_in], a_hag[a_in], a_cls[a_in]
        a_max = np.zeros(num_cells)
        np.maximum.at(a_max, a_idx, a_hag)
        out[10] = _scale(a_max, 0.0, 30.0)
        non_ground = a_cls != ALS_CLASS_GROUND
        n_ng = np.bincount(a_idx[non_ground], minlength=num_cells)
        for ch, classes in ((11, ALS_CLASSES_VEGETATION[1:]), (12, (ALS_CLASS_BUILDING,))):
            m = non_ground & np.isin(a_cls, classes)
            out[ch] = np.bincount(a_idx[m], minlength=num_cells) / np.maximum(n_ng, 1)

    rows, cols = np.divmod(np.arange(num_cells), num_cols)
    out[13] = _scale(terrain_road_z_f(window.start_m + (cols + 0.5) * cell, config.half_width_m - (rows + 0.5) * cell),
                     -3.0, 3.0)
    return _to_uint8(out).reshape(len(BEV_CHANNELS), num_rows, num_cols)


def make_point_sets(
    window: SegmentWindow,
    mls_s, mls_t, mls_road_z, mls_hag, mls: PointCloud, road_intensity: float,
    als_frame, als_reflectance: np.ndarray | None,
    config: SampleConfig,
    seed: int,
) -> dict[str, np.ndarray]:
    """Point sets of a window, stations relative to the window centre, as float16.

    Returns:
        `{'mls_points': (N, len(MLS_POINT_FEATURES)), 'als_points': (M, len(ALS_POINT_FEATURES))}`;
        `als_points` is `(0, ...)` without ALS.
    """
    from .point_io import compute_voxel_subsample_index

    rng = np.random.default_rng(seed)
    m = (mls_s >= window.start_m) & (mls_s < window.end_m) & (np.abs(mls_t) <= config.half_width_m)
    idx = np.flatnonzero(m)
    xyz = np.stack([mls_s[idx], mls_t[idx], mls_road_z[idx]], axis=1)
    idx = idx[compute_voxel_subsample_index(xyz, config.point_voxel_size_m, seed=seed)]
    if len(idx) > config.max_mls_points:
        idx = np.sort(rng.choice(idx, config.max_mls_points, replace=False))
    rgb = mls.rgb[idx] / 255.0 if mls.rgb is not None else np.zeros((len(idx), 3))
    mls_points = np.column_stack([mls_s[idx] - window.centre_m, mls_t[idx], mls_road_z[idx], mls_hag[idx],
                                  mls.intensity[idx] / road_intensity, rgb]).astype(np.float16)
    als_points = np.zeros((0, len(ALS_POINT_FEATURES)), dtype=np.float16)
    if als_frame is not None:
        a_s, a_t, a_z, a_hag, a_cls = als_frame
        a_idx = np.flatnonzero((a_s >= window.start_m) & (a_s < window.end_m) & (np.abs(a_t) <= config.half_width_m))
        if len(a_idx) > config.max_als_points:
            a_idx = np.sort(rng.choice(a_idx, config.max_als_points, replace=False))
        refl = als_reflectance[a_idx] if als_reflectance is not None else np.zeros(len(a_idx))
        als_points = np.column_stack([
            a_s[a_idx] - window.centre_m, a_t[a_idx], a_z[a_idx], a_hag[a_idx], _scale(refl, -25.0, 5.0),
            a_cls[a_idx] == ALS_CLASS_GROUND, np.isin(a_cls[a_idx], ALS_CLASSES_VEGETATION),
            a_cls[a_idx] == ALS_CLASS_BUILDING]).astype(np.float16)
    return dict(mls_points=mls_points, als_points=als_points)


def to_als_frame(als: PointCloud, frame: RoadFrame, road_z_f, terrain_sample_f, half_width_m: float):
    """Road-frame arrays of the ALS points within the corridor of a session:
    `(stations, offsets, road_z, height_above_ground, classification)` and the reflectance."""
    s, t = frame.to_station_offset(als.xyz[:, :2])
    m = np.abs(t) <= half_width_m + 1.0
    s, t, xyz = s[m], t[m], als.xyz[m]
    return (s, t, xyz[:, 2] - road_z_f(s), xyz[:, 2] - terrain_sample_f(xyz[:, :2]),
            als.classification[m]), als.intensity[m]
