"""Objects above the ground along a drive: poles, trees, structures, barriers and vehicles.

Objects are found as connected components of a *stem slice* (heights above ground in
`ObjectConfig.stem_height_range_m`) in road-frame coordinates, and classified by rules on their
footprint, height, canopy, colour and, where available, the ALS classes around them. The rules are
deliberately simple and their thresholds are in `ObjectConfig`: the output is a weak label, to be
checked against the panoramas and refined by the trained models.
"""

import dataclasses as dc
import typing as T

import numpy as np
from scipy import ndimage

#: Object kinds, in the order of the `kind` codes stored in the samples.
OBJECT_KINDS = ("pole", "tree", "building", "wall_or_fence", "barrier", "low_rigid_object",
                "vehicle", "vegetation", "unknown")
#: Object kinds that are not roadside hazards.
NON_HAZARD_KINDS = frozenset({"vehicle", "vegetation", "unknown"})


@dc.dataclass(frozen=True)
class ObjectConfig:
    """Thresholds of `detect_roadside_objects`. Lengths and heights in m."""

    grid_size_m: float = 0.1
    stem_height_range_m: tuple[float, float] = (0.5, 1.8)
    min_object_height_m: float = 0.25
    min_component_cells: int = 4
    column_radius_m: float = 2.0
    max_pole_width_m: float = 0.6
    min_pole_height_m: float = 3.0
    max_trunk_width_m: float = 1.2
    min_tree_height_m: float = 2.5
    min_canopy_radius_m: float = 1.2
    vehicle_length_range_m: tuple[float, float] = (2.8, 6.5)
    vehicle_width_range_m: tuple[float, float] = (1.3, 2.5)
    vehicle_height_range_m: tuple[float, float] = (1.1, 2.6)
    min_linear_length_m: float = 2.5
    max_linear_width_m: float = 0.7
    max_barrier_height_m: float = 1.4
    max_barrier_distance_from_edge_m: float = 4.0
    max_barrier_angle_deg: float = 20.0
    min_building_area_m2: float = 12.0
    min_vegetation_greenness: float = 12.0
    #: Green objects at least this tall are trees (several trunks, or a trunk hidden in a hedge).
    min_green_tree_height_m: float = 4.0
    max_low_object_height_m: float = 1.3
    max_low_object_extent_m: float = 1.2
    min_streetlight_height_m: float = 6.0
    min_streetlight_arm_reach_m: float = 1.0


@dc.dataclass(frozen=True)
class RoadsideObject:
    """An object found in the stem slice.

    Attributes:
        kind: One of `OBJECT_KINDS`.
        station_range_m: `(min, max)` station of the stem footprint.
        offset_range_m: `(min, max)` offset of the stem footprint.
        height_m: Maximum height above ground of the object column.
        footprint_length_m, footprint_width_m: Extents of the stem footprint along its principal
            axes, m.
        has_lighting_arm: For poles, whether points near the top reach towards the road
            (a street light), see `ObjectConfig.min_streetlight_arm_reach_m`.
    """

    kind: str
    station_range_m: tuple[float, float]
    offset_range_m: tuple[float, float]
    height_m: float
    footprint_length_m: float
    footprint_width_m: float
    has_lighting_arm: bool = False

    @property
    def is_hazard(self) -> bool:
        return self.kind not in NON_HAZARD_KINDS

    def get_nearest_offset_m(self, side: int) -> float:
        """The offset of the footprint closest to the trajectory on `side` (+1 left, -1 right)."""
        return self.offset_range_m[0] if side > 0 else self.offset_range_m[1]

    def overlaps_stations(self, lo: float, hi: float) -> bool:
        return self.station_range_m[1] >= lo and self.station_range_m[0] <= hi


def detect_roadside_objects(
    stations_m: np.ndarray,
    offsets_m: np.ndarray,
    heights_m: np.ndarray,
    rgb: np.ndarray | None,
    *,
    road_edge_offsets_m: T.Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]],
    als_class_fractions_f: T.Callable[[np.ndarray, np.ndarray], tuple[float, float]] | None = None,
    config: ObjectConfig = ObjectConfig(),
) -> list[RoadsideObject]:
    """Finds and classifies objects in road-frame points.

    Args:
        stations_m, offsets_m, heights_m: `(N,)` road-frame coordinates; heights above ground.
        rgb: `(N, 3)` uint8 or None.
        road_edge_offsets_m: Stations `(K,)` -> `(left_edge, right_edge)` offsets `(K,)`, used for
            the barrier rule and for vehicles on the road. NaN where unknown.
        als_class_fractions_f: `(station, offset)` -> fractions of ALS points near the object in
            the high-vegetation and building classes, or None without ALS.
    """
    above = heights_m >= config.min_object_height_m
    s, t, h = stations_m[above], offsets_m[above], heights_m[above]
    rgb = None if rgb is None else rgb[above]
    if len(s) == 0:
        return []
    g = config.grid_size_m
    s0, t0 = s.min(), t.min()
    rows = ((s - s0) / g).astype(np.int64)
    cols = ((t - t0) / g).astype(np.int64)
    shape = (int(rows.max()) + 1, int(cols.max()) + 1)
    lo, hi = config.stem_height_range_m
    in_stem = (h >= lo) & (h <= hi)
    occupancy = np.zeros(shape, dtype=bool)
    occupancy[rows[in_stem], cols[in_stem]] = True
    labels, num = ndimage.label(occupancy, structure=np.ones((3, 3)))
    if num == 0:
        return []

    # Columns: every point above the ground is assigned to the nearest stem cell within
    # `column_radius_m`, so that canopies and arms belong to their stem.
    from scipy.spatial import cKDTree

    stem_rc = np.argwhere(labels > 0)
    stem_label = labels[stem_rc[:, 0], stem_rc[:, 1]]
    distance, nearest = cKDTree((stem_rc + 0.5) * g).query(
        np.stack([s - s0, t - t0], axis=1), distance_upper_bound=config.column_radius_m)
    point_label = np.where(np.isfinite(distance), stem_label[np.minimum(nearest, len(stem_label) - 1)], 0)
    objects = []
    slices = ndimage.find_objects(labels)
    # The points of each column, in their original order (the same as a mask `point_label == k`).
    by_label = np.argsort(point_label, kind="stable")
    label_starts = np.searchsorted(point_label[by_label], np.arange(num + 2))
    for k in range(1, num + 1):
        stem_cells = np.argwhere(labels[slices[k - 1]] == k) + [slices[k - 1][0].start, slices[k - 1][1].start]
        if len(stem_cells) < config.min_component_cells:
            continue
        stem_st = s0 + (stem_cells[:, 0] + 0.5) * g
        stem_t = t0 + (stem_cells[:, 1] + 0.5) * g
        length, width, angle_deg = _principal_extents(stem_st, stem_t, g)
        members = by_label[label_starts[k]:label_starts[k + 1]]
        column_h = h[members]
        height = float(column_h.max()) if len(column_h) else 0.0
        centre_s, centre_t = float(stem_st.mean()), float(stem_t.mean())
        radial = np.hypot(s[members] - centre_s, t[members] - centre_t)
        canopy_radius = float(np.percentile(radial[column_h > max(2.5, 0.6 * height)], 90)) \
            if (column_h > max(2.5, 0.6 * height)).sum() >= 10 else 0.0
        greenness = _mean_greenness(rgb, members) if rgb is not None else float("nan")
        veg_fraction, building_fraction = (als_class_fractions_f(np.array([centre_s]), np.array([centre_t]))
                                           if als_class_fractions_f is not None else (float("nan"),) * 2)
        left_edge, right_edge = road_edge_offsets_m(np.array([centre_s]))
        edge_distance = _distance_beyond_edge(centre_t, float(left_edge[0]), float(right_edge[0]))
        kind = _classify_object(
            length=length, width=width, height=height, angle_deg=angle_deg,
            canopy_radius=canopy_radius, greenness=greenness, veg_fraction=veg_fraction,
            building_fraction=building_fraction, edge_distance=edge_distance, config=config)
        has_arm = kind == "pole" and _has_lighting_arm(s[members], t[members], column_h, centre_s, centre_t,
                                                       height, config)
        objects.append(RoadsideObject(
            kind, (float(stem_st.min()), float(stem_st.max())), (float(stem_t.min()), float(stem_t.max())),
            height, length, width, has_arm))
    return objects


def _principal_extents(stations: np.ndarray, offsets: np.ndarray, cell_m: float) -> tuple[float, float, float]:
    """Extents along the principal axes (+ one cell) and the angle of the long axis to the road."""
    xy = np.stack([stations, offsets], axis=1)
    if len(xy) < 2:
        return cell_m, cell_m, 0.0
    centred = xy - xy.mean(axis=0)
    _, _, vt = np.linalg.svd(centred, full_matrices=False)
    proj = centred @ vt.T
    extents = proj.max(axis=0) - proj.min(axis=0) + cell_m
    angle = abs(np.degrees(np.arctan2(vt[0, 1], vt[0, 0])))
    return float(extents[0]), float(extents[1]), float(min(angle, 180 - angle))


def _mean_greenness(rgb: np.ndarray, members: np.ndarray) -> float:
    """`members`: a mask or the indices of the points."""
    c = rgb[members].astype(np.float32)
    return float(np.mean(c[:, 1] - 0.5 * (c[:, 0] + c[:, 2]))) if len(c) else float("nan")


def _distance_beyond_edge(offset: float, left_edge: float, right_edge: float) -> float:
    """Distance of an offset outside the carriageway from the nearest edge; negative inside."""
    if offset >= 0:
        return offset - left_edge if np.isfinite(left_edge) else float("nan")
    return right_edge - offset if np.isfinite(right_edge) else float("nan")


def _in_range(value: float, bounds: tuple[float, float]) -> bool:
    return bounds[0] <= value <= bounds[1]


def _classify_object(*, length, width, height, angle_deg, canopy_radius, greenness, veg_fraction,
                     building_fraction, edge_distance, config: ObjectConfig) -> str:
    is_green = np.isfinite(greenness) and greenness >= config.min_vegetation_greenness
    if (_in_range(length, config.vehicle_length_range_m) and _in_range(width, config.vehicle_width_range_m)
            and _in_range(height, config.vehicle_height_range_m) and not is_green
            and (not np.isfinite(edge_distance) or edge_distance <= 1.5)):
        return "vehicle"
    if np.isfinite(building_fraction) and building_fraction >= 0.5 and height >= 2.5 and not is_green:
        return "building"
    if max(length, width) <= config.max_pole_width_m and height >= config.min_pole_height_m:
        is_tree_like = canopy_radius >= config.min_canopy_radius_m or (
            np.isfinite(veg_fraction) and veg_fraction >= 0.5)
        return "tree" if is_tree_like else "pole"
    if max(length, width) <= config.max_trunk_width_m and height >= config.min_tree_height_m and (
            canopy_radius >= config.min_canopy_radius_m or is_green):
        return "tree"
    if is_green and height >= config.min_green_tree_height_m:
        return "tree"
    if length >= config.min_linear_length_m and width <= config.max_linear_width_m:
        is_barrier = (height <= config.max_barrier_height_m and angle_deg <= config.max_barrier_angle_deg
                      and np.isfinite(edge_distance) and edge_distance <= config.max_barrier_distance_from_edge_m
                      and not is_green)
        if is_barrier:
            return "barrier"
        return "vegetation" if is_green else "wall_or_fence"
    if is_green:
        return "vegetation"
    if length * width >= config.min_building_area_m2 and height >= 2.5:
        return "building"
    if height <= config.max_low_object_height_m and length <= config.max_low_object_extent_m:
        return "low_rigid_object"
    return "unknown"


def _has_lighting_arm(s, t, h, centre_s, centre_t, height, config: ObjectConfig) -> bool:
    """Whether the top of a pole reaches towards the road by `min_streetlight_arm_reach_m` more
    than away from it. Cross-arms of power poles are symmetric and do not count."""
    if height < config.min_streetlight_height_m:
        return False
    top = h >= height - 2.0
    if top.sum() < 5:
        return False
    towards_road = -np.sign(centre_t) * (t[top] - centre_t)  # positive towards the trajectory
    reach_in = np.percentile(towards_road, 98)
    reach_out = np.percentile(-towards_road, 98)
    return bool(reach_in >= config.min_streetlight_arm_reach_m and reach_in - reach_out >= 0.5)
