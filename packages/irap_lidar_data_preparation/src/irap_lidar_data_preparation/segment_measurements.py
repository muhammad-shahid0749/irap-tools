"""Geometric measurements of the 10 m segments of a drive session.

`measure_session` runs the detectors of `cross_section`, `markings`, `roadside_objects` and
`longitudinal` on the points around one session and returns one `SegmentMeasurements` per segment
and a list of point features (kerb cuts, speed humps, poles, ...) with their chainage. Sides are in
the road frame (left / right of the driving direction). `irap_coding` maps them to the driver and
passenger side.
"""

import dataclasses as dc
import math
import typing as T

import numpy as np
from scipy import ndimage

from . import cross_section as cs
from . import longitudinal as lg
from . import markings as mk
from . import roadside_objects as ro
from .ground import TerrainModel
from .point_io import (
    ALS_CLASS_BUILDING,
    ALS_CLASS_GROUND,
    ALS_CLASSES_VEGETATION,
    PointCloud,
)
from .road_frame import RoadFrame
from .segments import SegmentDefinition
from .survey import DriveSession

SIDES = {"left": cs.LEFT, "right": cs.RIGHT}


@dc.dataclass(frozen=True)
class MeasurementConfig:
    corridor_half_width_m: float = 25.0
    #: Road edges are detected per sub-slice of this length and combined by the median.
    edge_sub_slice_m: float = 2.5
    #: Fraction of the sub-slices that must agree for an edge or a sidewalk to count.
    min_sub_slice_agreement: float = 0.5
    lane_surface_bin_m: float = 0.25
    grade_window_m: float = 50.0
    curvature_window_m: float = 50.0
    max_hazard_distance_m: float = 20.0
    #: A continuous line this close inside a kerb or seal edge is an edge line.
    max_edge_line_distance_m: float = 3.5
    min_lane_width_m: float = 2.4
    parking_band_m: float = 3.0
    streetlight_window_m: float = 30.0
    access_window_m: float = 100.0
    area_window_m: float = 100.0
    downward_slope_min_drop_m: float = 1.0
    downward_slope_min_gradient: float = 1 / 3
    edge: cs.EdgeDetectionConfig = cs.EdgeDetectionConfig()
    marking: mk.MarkingConfig = mk.MarkingConfig()
    objects: ro.ObjectConfig = ro.ObjectConfig()
    hump: lg.HumpConfig = lg.HumpConfig()
    kerb_cut: lg.KerbCutConfig = lg.KerbCutConfig()


@dc.dataclass(frozen=True)
class SideMeasurements:
    """Measurements of one side (left or right of the driving direction). NaN or None: unknown.

    Attributes:
        edge_offset_m: Signed offset of the carriageway edge.
        edge_kind: See `cross_section.RoadEdge.kind`.
        kerb_height_m: Height of the kerb, if the edge is a kerb.
        edge_line_offset_m: Signed offset of an edge line, NaN if none.
        paved_shoulder_width_m: From the edge line to the carriageway edge; NaN without an edge
            line.
        has_sidewalk: Whether a footpath was found beyond the edge (None: not searched, e.g. on a
            median side).
        sidewalk_offset_from_edge_m, sidewalk_width_m: Of the footpath.
        hazard_distance_m: From the edge line (or the edge without one) to the nearest roadside
            hazard within `max_hazard_distance_m`; inf if none; NaN if not measurable.
        hazard_kind: Kind of that hazard (`roadside_objects.OBJECT_KINDS` or `'downward_slope'`),
            `'none'` if none, `''` if not measurable.
        num_parked_vehicles: Vehicles within `parking_band_m` of the edge.
        num_kerb_cuts: Kerb cuts (driveways) in the segment.
    """

    edge_offset_m: float
    edge_kind: str
    kerb_height_m: float
    edge_line_offset_m: float
    paved_shoulder_width_m: float
    has_sidewalk: bool | None
    sidewalk_offset_from_edge_m: float
    sidewalk_width_m: float
    hazard_distance_m: float
    hazard_kind: str
    num_parked_vehicles: int
    num_kerb_cuts: int


@dc.dataclass(frozen=True)
class SegmentMeasurements:
    """Measurements of one segment of a session. Lengths in m, NaN: unknown.

    Attributes:
        segment_id: `<session name>__<index>`.
        station_range_m: `(start, end)` station along the session trajectory.
        chainage_range_km: `(start, end)` chainage: the session start chainage plus the station.
        centre_xy: Projected coordinates of the segment centre on the trajectory.
        heading_deg: Vehicle heading at the centre (compass bearing).
        carriageway_width_m: Between the left and right edges.
        is_divided: Whether a median and an opposite carriageway were found on the right (None
            if the right edge was not found).
        median_width_m: Width of the median.
        lane_line_offsets_m: Offsets of the longitudinal lines between the edge lines.
        has_centre_line: Whether an undivided road has a line between the trajectory and the right
            edge.
        num_lanes: Lanes of the carriageway (both directions on an undivided road, see
            `irap_coding`), -1 if unknown.
        travel_lane_width_m: Width of the lane of the survey vehicle.
        grade_percent: Absolute grade over `grade_window_m`.
        curvature_per_km: Signed curvature (positive to the left) over `curvature_window_m`.
        has_speed_hump, has_zebra_crossing: In the segment.
        num_transverse_lines: Stop or give-way lines in the segment.
        has_streetlight_nearby: A pole with a lighting arm within `streetlight_window_m`.
        num_kerb_cuts_per_window: Kerb cuts on both sides within `access_window_m`.
        building_fraction: Fraction of the ALS non-ground points in the building class within
            `area_window_m`, NaN without ALS.
        num_mls_points: MLS points of the segment within the corridor.
        terrain_source: `'als'` or `'mls'`.
    """

    segment_id: str
    session_name: str
    edge_id: str
    direction: str
    index_in_session: int
    station_range_m: tuple[float, float]
    chainage_range_km: tuple[float, float]
    centre_xy: tuple[float, float]
    heading_deg: float
    left: SideMeasurements
    right: SideMeasurements
    carriageway_width_m: float
    is_divided: bool | None
    median_width_m: float
    lane_line_offsets_m: tuple[float, ...]
    has_centre_line: bool | None
    num_lanes: int
    travel_lane_width_m: float
    grade_percent: float
    curvature_per_km: float
    has_speed_hump: bool
    has_zebra_crossing: bool
    num_transverse_lines: int
    has_streetlight_nearby: bool | None
    num_kerb_cuts_per_window: int
    building_fraction: float
    num_mls_points: int
    terrain_source: str

    def get_side(self, side: str) -> SideMeasurements:
        return {"left": self.left, "right": self.right}[side]

    @classmethod
    def from_json_dict(cls, d: T.Mapping) -> "SegmentMeasurements":
        """Inverse of `to_json_dict` (None -> NaN, `'inf'` -> inf for float fields)."""
        def number(v):
            return float("nan") if v is None else (math.inf if v == "inf" else float(v))

        def side(s):
            return SideMeasurements(**{f.name: (number(s[f.name]) if f.type in ("float", float) else s[f.name])
                                       for f in dc.fields(SideMeasurements)})

        values = {}
        for f in dc.fields(cls):
            v = d[f.name]
            if f.name in ("left", "right"):
                values[f.name] = side(v)
            elif f.type in ("float", float):
                values[f.name] = number(v)
            elif f.name in ("station_range_m", "chainage_range_km", "centre_xy", "lane_line_offsets_m"):
                values[f.name] = tuple(float(x) for x in v)
            else:
                values[f.name] = v
        return cls(**values)

    def to_json_dict(self) -> dict:
        def clean(v):
            if isinstance(v, float):
                return None if math.isnan(v) else ("inf" if math.isinf(v) else round(v, 4))
            if isinstance(v, (list, tuple)):
                return [clean(x) for x in v]
            if isinstance(v, dict):
                return {k: clean(x) for k, x in v.items()}
            return v
        return clean(dc.asdict(self))


@dc.dataclass(frozen=True)
class PointFeature:
    """A located feature, for the coding table and the chainage of attributes.

    Attributes:
        kind: E.g. `'kerb_cut'`, `'speed_hump'`, `'pole'`, `'streetlight'`, `'tree'`.
        side: `'left'`, `'right'` or `'road'`.
        station_m, offset_m: Road-frame position.
        chainage_km: Session start chainage plus the station.
        xy: Projected coordinates.
    """

    kind: str
    side: str
    station_m: float
    offset_m: float
    chainage_km: float
    xy: tuple[float, float]


@dc.dataclass(frozen=True)
class SessionPoints:
    """Road-frame coordinates of the corridor points of a session.

    Attributes:
        stations_m, offsets_m: `(N,)`.
        road_relative_z: `(N,)` height above the road surface under the trajectory at the same
            station (profiles, markings).
        height_above_ground_m: `(N,)` height above the terrain model (objects).
        cloud: The MLS points (vertically aligned to the terrain model).
    """

    stations_m: np.ndarray
    offsets_m: np.ndarray
    road_relative_z: np.ndarray
    height_above_ground_m: np.ndarray
    cloud: PointCloud

    def select(self, index: np.ndarray) -> "SessionPoints":
        return SessionPoints(self.stations_m[index], self.offsets_m[index], self.road_relative_z[index],
                             self.height_above_ground_m[index], self.cloud.select(index))


class StationIndex:
    """The points of a station range in their original order, without a pass over all points (the
    per-segment code then sees exactly the points that a mask over all points would select)."""

    def __init__(self, points: SessionPoints):
        self.points = points
        self.order = np.argsort(points.stations_m, kind="stable")
        self.sorted_stations = points.stations_m[self.order]

    def between(self, lo: float, hi: float, margin_m: float = 1.0) -> SessionPoints:
        """The points with `lo - margin_m <= station < hi + margin_m`."""
        a, b = np.searchsorted(self.sorted_stations, [lo - margin_m, hi + margin_m], side="left")
        return self.points.select(np.sort(self.order[a:b]))


def compute_session_points(frame: RoadFrame, mls: PointCloud, terrain: TerrainModel,
                           config: MeasurementConfig) -> tuple[SessionPoints, np.ndarray, np.ndarray]:
    """Road-frame coordinates of the MLS points within the corridor of a session.

    Returns:
        The points, and the lane-surface profile (bin centres, smoothed heights) used as the road
        reference height.
    """
    s, t = frame.to_station_offset(mls.xyz[:, :2])
    margin = 10.0  # the context of the first and the last segment
    keep = (np.abs(t) <= config.corridor_half_width_m) & (s >= -margin) & (s <= frame.length_m + margin)
    cloud = mls.select(keep)
    s, t = s[keep], t[keep]
    z = cloud.xyz[:, 2]
    centres, lane_z = lg.compute_lane_surface_heights(s, t, z, bin_size_m=config.lane_surface_bin_m)
    if len(centres) == 0 or np.isfinite(lane_z).sum() < 2:
        raise ValueError("No MLS points under the trajectory.")
    ok = np.isfinite(lane_z)
    window = max(3, int(round(2.0 / config.lane_surface_bin_m)) | 1)
    lane_z = ndimage.median_filter(np.interp(centres, centres[ok], lane_z[ok]), size=window, mode="nearest")
    road_z = np.interp(s, centres, lane_z)
    points = SessionPoints(s, t, z - road_z, z - terrain.sample(cloud.xyz[:, :2]), cloud)
    return points, centres, lane_z


def _median_or_nan(values: list[float]) -> float:
    values = [v for v in values if np.isfinite(v)]
    return float(np.median(values)) if values else float("nan")


def _measure_edges(points: SessionPoints, mask: np.ndarray, s0: float, s1: float, config: MeasurementConfig):
    """Edges per side from sub-slice profiles: median offset over the sub-slices that agree."""
    num_sub = max(1, int(round((s1 - s0) / config.edge_sub_slice_m)))
    per_side = {name: [] for name in SIDES}
    for k in range(num_sub):
        lo, hi = s0 + k * config.edge_sub_slice_m, s0 + (k + 1) * config.edge_sub_slice_m
        m = mask & (points.stations_m >= lo) & (points.stations_m < hi)
        if m.sum() < 100:
            continue
        p = _profile(points, m, config)
        for name, side in SIDES.items():
            per_side[name].append(cs.detect_road_edge(p, side, config.edge))
    edges = {}
    for name, found in per_side.items():
        ok = [e for e in found if e.is_found]
        if len(ok) < max(1, config.min_sub_slice_agreement * num_sub):
            edges[name] = cs.RoadEdge(float("nan"), "not_found")
            continue
        kinds = [e.kind for e in ok]
        kind = max(dict.fromkeys(kinds), key=kinds.count)  # ties: the first kind found (not set order)
        edges[name] = cs.RoadEdge(_median_or_nan([e.offset_m for e in ok]), kind,
                                  _median_or_nan([e.step_height_m for e in ok if e.kind == kind]))
    return edges


def _profile(points: SessionPoints, mask: np.ndarray, config: MeasurementConfig) -> cs.CrossSectionProfile:
    rgb = None if points.cloud.rgb is None else points.cloud.rgb[mask]
    return cs.compute_cross_section_profile(
        points.stations_m[mask], points.offsets_m[mask], points.road_relative_z[mask],
        points.cloud.intensity[mask], rgb, half_width_m=config.corridor_half_width_m)


def _find_edge_line(lines: T.Sequence[mk.LongitudinalLine], edge_offset: float, side: int,
                    config: MeasurementConfig) -> float:
    if not np.isfinite(edge_offset):
        return float("nan")
    candidates = [ln.offset_m for ln in lines if ln.is_continuous
                  and 0 < side * (edge_offset - ln.offset_m) <= config.max_edge_line_distance_m]
    # The edge line is the continuous line closest to the edge.
    return max(candidates, key=lambda o: side * o) if candidates else float("nan")


def _count_lanes(lines: T.Sequence[float], low: float, high: float, min_lane_width_m: float) -> tuple[int, float]:
    """Lanes between the boundaries `low < high` and the width of the lane that contains 0."""
    bounds = sorted([low, *[o for o in lines if low < o < high], high])
    widths = np.diff(bounds)
    num_lanes = int((widths >= min_lane_width_m).sum())
    travel = next((float(w) for a, w in zip(bounds[:-1], widths) if a <= 0 <= a + w), float("nan"))
    return num_lanes, travel


def _downward_slope_offset(profile: cs.CrossSectionProfile, edge: cs.RoadEdge, side: int,
                           config: MeasurementConfig) -> float:
    """Offset where a slope down of at least the configured drop and gradient starts, or NaN."""
    if not edge.is_found:
        return float("nan")
    step = int(round(1.0 / profile.bin_size_m))
    i0 = profile.index_of(edge.offset_m)
    i1 = profile.index_of(edge.offset_m + side * config.max_hazard_distance_m)
    idx = np.arange(i0, i1 + side, side)
    z = profile.surface_z[idx]
    for k in range(len(idx) - step):
        if not (np.isfinite(z[k]) and np.isfinite(z[k + step])):
            continue
        if z[k] - z[k + step] >= config.downward_slope_min_gradient:
            ahead = z[k:k + 4 * step]
            if np.isfinite(ahead).any() and z[k] - np.nanmin(ahead) >= config.downward_slope_min_drop_m:
                return float(profile.offsets_m[idx[k]])
    return float("nan")


def measure_session(
    session: DriveSession,
    frame: RoadFrame,
    points: SessionPoints,
    lane_profile: tuple[np.ndarray, np.ndarray],
    segment_definitions: T.Sequence[SegmentDefinition],
    *,
    als: PointCloud | None,
    terrain_source: str,
    config: MeasurementConfig = MeasurementConfig(),
) -> tuple[list[SegmentMeasurements], list[PointFeature]]:
    """Measures the segments of a session.

    Args:
        lane_profile: From `compute_session_points`.
        segment_definitions: The segments, from the metadata (`metadata.load_segment_definitions`).
        als: ALS points around the session (for vegetation, buildings and the area type), or None.
    """
    s_all, t_all = points.stations_m, points.offsets_m
    num_segments = len(segment_definitions)

    # Pass 1: edges per segment, interpolated along the session for the object rules.
    index = StationIndex(points)
    seg_edges = []
    for seg in segment_definitions:
        near = index.between(seg.station_start_m, seg.station_end_m)
        m = (near.stations_m >= seg.station_start_m) & (near.stations_m < seg.station_end_m)
        seg_edges.append(_measure_edges(near, m, seg.station_start_m, seg.station_end_m, config))
    centres = np.array([0.5 * (seg.station_start_m + seg.station_end_m) for seg in segment_definitions])
    edge_arrays = {name: np.array([e[name].offset_m for e in seg_edges]) for name in SIDES}

    def edge_at(stations: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        out = []
        for name in ("left", "right"):
            v = edge_arrays[name]
            ok = np.isfinite(v)
            out.append(np.interp(stations, centres[ok], v[ok]) if ok.any() else np.full(len(stations), np.nan))
        return out[0], out[1]

    als_fractions_f, als_frame = None, None
    if als is not None:
        als_s, als_t = frame.to_station_offset(als.xyz[:, :2])
        near = (np.abs(als_t) <= config.corridor_half_width_m + 5) & (als.classification != ALS_CLASS_GROUND)
        als_frame = (als_s[near], als_t[near], als.classification[near])
        from scipy.spatial import cKDTree
        tree = cKDTree(np.stack([als_frame[0], als_frame[1]], axis=1)) if near.any() else None

        def als_fractions_f(qs, qt):
            if tree is None:
                return float("nan"), float("nan")
            idx = tree.query_ball_point([float(qs[0]), float(qt[0])], 1.5)
            if not idx:
                return 0.0, 0.0
            c = als_frame[2][idx]
            return float(np.isin(c, ALS_CLASSES_VEGETATION[1:]).mean()), float((c == ALS_CLASS_BUILDING).mean())

    objects = ro.detect_roadside_objects(
        s_all, t_all, points.height_above_ground_m, points.cloud.rgb,
        road_edge_offsets_m=edge_at, als_class_fractions_f=als_fractions_f, config=config.objects)

    lane_centres, lane_z = lane_profile
    humps = lg.detect_speed_humps(lane_centres, lane_z, config.hump)

    # Kerb cuts along the whole session, per side.
    kerb_cuts = {}
    for name, side in SIDES.items():
        kerb_line = edge_at(s_all)[0 if name == "left" else 1]
        is_kerb_side = np.array([e[name].kind == "kerb" for e in seg_edges])
        cs_centres, steps = lg.compute_kerb_step_along(s_all, t_all, points.cloud.xyz[:, 2], kerb_line, side,
                                                       config.kerb_cut)
        cuts = lg.detect_kerb_cuts(cs_centres, steps, config.kerb_cut)
        starts = np.array([seg.station_start_m for seg in segment_definitions])
        seg_of = np.clip(np.searchsorted(starts, np.array(cuts), side="right") - 1, 0, max(0, num_segments - 1))
        kerb_cuts[name] = [c for c, k in zip(cuts, seg_of) if num_segments and is_kerb_side[k]]

    features = _collect_features(session, frame, objects, humps, kerb_cuts, edge_at)
    segments = []
    for seg, edges in zip(segment_definitions, seg_edges):
        segments.append(_measure_segment(
            session, frame, index.between(seg.station_start_m, seg.station_end_m), seg, edges, objects, humps,
            kerb_cuts, als_frame, terrain_source, lane_profile, config))
    return segments, features


def _measure_segment(session, frame, points, seg: SegmentDefinition, edges, objects, humps, kerb_cuts, als_frame,
                     terrain_source, lane_profile, config: MeasurementConfig) -> SegmentMeasurements:
    k, s0, s1 = seg.index, seg.station_start_m, seg.station_end_m
    m = (points.stations_m >= s0) & (points.stations_m < s1)
    profile = _profile(points, m, config) if m.sum() >= 100 else None
    left, right = edges["left"], edges["right"]

    median = None
    if profile is not None:
        median = cs.detect_opposite_carriageway(profile, cs.RIGHT, right)
    is_divided = None if not right.is_found else median is not None

    lines: tuple[mk.LongitudinalLine, ...] = ()
    num_transverse, has_zebra = 0, False
    if profile is not None and left.is_found and right.is_found:
        painted = mk.classify_painted_points(points.offsets_m[m], points.road_relative_z[m],
                                             points.cloud.intensity[m], profile, config.marking)
        kerbs = [e.offset_m for e in (left, right) if e.kind == "kerb"]
        slice_marks = mk.detect_slice_markings(points.stations_m[m], points.offsets_m[m], painted,
                                               [(right.offset_m, left.offset_m)], kerbs, config.marking)
        lines = slice_marks.lines
        num_transverse = len(slice_marks.transverse_line_stations_m)
        has_zebra = slice_marks.has_zebra_crossing

    sides = {}
    for name, side in SIDES.items():
        edge = edges[name]
        edge_line = _find_edge_line(lines, edge.offset_m, side, config)
        is_median_side = name == "right" and median is not None
        sidewalk = None
        if profile is not None and not is_median_side:
            sidewalk = cs.detect_sidewalk(profile, side, edge)
        sides[name] = _measure_side(name, side, edge, edge_line, sidewalk, profile, objects, s0, s1,
                                    median if is_median_side else None,
                                    searched_sidewalk=profile is not None and not is_median_side and edge.is_found,
                                    num_kerb_cuts=sum(s0 <= c < s1 for c in kerb_cuts[name]), config=config)

    width = left.offset_m - right.offset_m if left.is_found and right.is_found else float("nan")
    inner = [ln.offset_m for ln in lines]
    low = sides["right"].edge_line_offset_m if np.isfinite(sides["right"].edge_line_offset_m) else right.offset_m
    high = sides["left"].edge_line_offset_m if np.isfinite(sides["left"].edge_line_offset_m) else left.offset_m
    num_lanes, travel_width = (-1, float("nan"))
    has_centre_line = None
    if np.isfinite(low) and np.isfinite(high):
        num_lanes, travel_width = _count_lanes(inner, low, high, config.min_lane_width_m)
        if is_divided is False:
            has_centre_line = any(low < o < 0 for o in inner)
            if not inner:
                # An unmarked undivided road: two lanes if wide enough for two, see `irap_coding`.
                num_lanes = 2 if (high - low) >= 2 * config.min_lane_width_m else 1
                travel_width = (high - low) / num_lanes

    centre = 0.5 * (s0 + s1)
    xy = frame.to_xy(np.array([centre]), np.array([0.0]))[0]
    lane_centres, lane_z = lane_profile
    window = config.access_window_m / 2
    building_fraction = float("nan")
    if als_frame is not None:
        near = np.abs(als_frame[0] - centre) <= config.area_window_m / 2
        building_fraction = float((als_frame[2][near] == ALS_CLASS_BUILDING).mean()) if near.any() else float("nan")
    poles_nearby = [o for o in objects if o.kind == "pole"
                    and o.overlaps_stations(centre - config.streetlight_window_m, centre + config.streetlight_window_m)]
    return SegmentMeasurements(
        segment_id=seg.segment_id,
        session_name=session.name, edge_id=session.edge_id, direction=session.direction,
        index_in_session=k, station_range_m=(s0, s1),
        chainage_range_km=(session.start_km + s0 / 1000, session.start_km + s1 / 1000),
        centre_xy=(float(xy[0]), float(xy[1])), heading_deg=float(frame.get_heading_deg(np.array([centre]))[0] % 360),
        left=sides["left"], right=sides["right"], carriageway_width_m=float(width), is_divided=is_divided,
        median_width_m=float(median.width_m) if median is not None else float("nan"),
        lane_line_offsets_m=tuple(round(o, 3) for o in inner), has_centre_line=has_centre_line,
        num_lanes=int(num_lanes), travel_lane_width_m=float(travel_width),
        grade_percent=lg.compute_grade_percent(lane_centres, lane_z, centre, config.grade_window_m),
        curvature_per_km=frame.compute_curvature_per_m(centre, config.curvature_window_m) * 1000,
        has_speed_hump=any(s0 <= h < s1 for h in humps), has_zebra_crossing=bool(has_zebra),
        num_transverse_lines=int(num_transverse),
        has_streetlight_nearby=(any(o.has_lighting_arm for o in poles_nearby) if poles_nearby else False),
        num_kerb_cuts_per_window=sum(abs(c - centre) <= window for cuts in kerb_cuts.values() for c in cuts),
        building_fraction=building_fraction, num_mls_points=int(m.sum()), terrain_source=terrain_source)


def _measure_side(name, side, edge, edge_line, sidewalk, profile, objects, s0, s1, median, *,
                  searched_sidewalk: bool, num_kerb_cuts: int, config: MeasurementConfig) -> SideMeasurements:
    ref = edge_line if np.isfinite(edge_line) else edge.offset_m
    hazard_distance, hazard_kind = float("nan"), ""
    num_parked = 0
    if edge.is_found:
        hazard_distance, hazard_kind = float("inf"), "none"
        limit = config.max_hazard_distance_m if median is None else abs(median.far_edge_offset_m - edge.offset_m)
        for o in objects:
            if not o.overlaps_stations(s0, s1):
                continue
            near = o.get_nearest_offset_m(side)
            beyond_edge = side * (near - edge.offset_m)
            if o.kind == "vehicle" and -config.parking_band_m <= beyond_edge <= 0.5:
                num_parked += 1
            if not o.is_hazard or beyond_edge < -0.2 or beyond_edge > limit:
                continue
            d = max(0.0, side * (near - ref))
            if d < hazard_distance:
                hazard_distance, hazard_kind = d, o.kind
        if profile is not None and median is None:
            slope_at = _downward_slope_offset(profile, edge, side, config)
            if np.isfinite(slope_at) and side * (slope_at - ref) < hazard_distance:
                hazard_distance, hazard_kind = max(0.0, side * (slope_at - ref)), "downward_slope"
        if median is not None and hazard_kind == "none":
            # A clear median: the distance to the opposite carriageway is not a roadside distance.
            hazard_distance, hazard_kind = float("nan"), ""
    shoulder = abs(edge.offset_m - edge_line) if np.isfinite(edge_line) else float("nan")
    return SideMeasurements(
        edge_offset_m=float(edge.offset_m), edge_kind=edge.kind, kerb_height_m=float(edge.step_height_m),
        edge_line_offset_m=float(edge_line), paved_shoulder_width_m=float(shoulder),
        has_sidewalk=(sidewalk is not None) if searched_sidewalk else None,
        sidewalk_offset_from_edge_m=float(sidewalk.offset_from_edge_m) if sidewalk else float("nan"),
        sidewalk_width_m=float(sidewalk.width_m) if sidewalk else float("nan"),
        hazard_distance_m=float(hazard_distance), hazard_kind=hazard_kind,
        num_parked_vehicles=int(num_parked), num_kerb_cuts=int(num_kerb_cuts))


def _collect_features(session, frame, objects, humps, kerb_cuts, edge_at) -> list[PointFeature]:
    def feature(kind, side, station, offset):
        xy = frame.to_xy(np.array([station]), np.array([offset]))[0]
        return PointFeature(kind, side, float(station), float(offset),
                            session.start_km + float(station) / 1000, (float(xy[0]), float(xy[1])))

    out = []
    for o in objects:
        if o.kind in ("pole", "tree", "barrier", "low_rigid_object") and -1 <= o.station_range_m[0] <= frame.length_m:
            kind = "streetlight" if o.has_lighting_arm else o.kind
            centre_t = 0.5 * sum(o.offset_range_m)
            out.append(feature(kind, "left" if centre_t > 0 else "right", 0.5 * sum(o.station_range_m), centre_t))
    out += [feature("speed_hump", "road", h, 0.0) for h in humps]
    for name, cuts in kerb_cuts.items():
        if cuts:
            kerb_offsets = edge_at(np.array(cuts))[0 if name == "left" else 1]
            out += [feature("kerb_cut", name, c, o) for c, o in zip(cuts, kerb_offsets)]
    return sorted(out, key=lambda f: f.station_m)
