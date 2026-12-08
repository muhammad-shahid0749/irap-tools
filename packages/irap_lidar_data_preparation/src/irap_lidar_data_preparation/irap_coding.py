"""Mapping of segment measurements to iRAP attribute codes (weak labels from geometry).

Each rule returns an iRAP code and a confidence in `[0, 1]`, or None when the measurement does not
determine the code. The confidences are priors chosen per rule (how directly the geometry
determines the code), not calibrated probabilities. They weight the training loss and decide
between label sources in `pseudo_labels`.

The thresholds are in `CodingConfig`. Those marked "verify" are not stated in the class names of
`attribute_metadata.json` and should be checked against the iRAP Star Rating Coding Manual in use.
"""

import dataclasses as dc
import math
import typing as T

from .segment_measurements import SegmentMeasurements, SideMeasurements

#: Attribute names with the spelling of `attribute_metadata.json` ('passanger' included).
DRIVER_PASSENGER_ATTRIBUTES = {
    "Roadside severity - {side}-side distance": ("driver", "passenger"),
    "Roadside severity - {side}-side object": ("driver", "passenger"),
    "Paved shoulder - {side}-side": ("driver", "passenger"),
    "Sidewalk - {side}-side": ("driver", "passanger"),
    "Land use - {side}-side": ("driver", "passenger"),
    "Pedestrian observed flow along the road {side}-side": ("driver", "passenger"),
}

#: `roadside_objects` kind -> iRAP roadside object code. Kinds without a code (vehicle,
#: vegetation, unknown, barrier) give no object label.
OBJECT_KIND_TO_IRAP_CODE = {
    "tree": 11,             # Tree >=10cm
    "pole": 12,             # Rigid sign, post or pole >=10cm
    "building": 13,         # Rigid structure or building
    "wall_or_fence": 14,    # Semi-rigid structure or building (verify: brick walls are rigid)
    "low_rigid_object": 16,  # Low rigid object >=20cm high
    "downward_slope": 9,    # Downwards slope
    "none": 17,             # No object
}


@dc.dataclass(frozen=True)
class CodingConfig:
    """Thresholds of the coding rules. Lengths in m.

    Attributes:
        traffic_side: `'left'` (Australia: the passenger side is the left) or `'right'`.
        direction_to_carriageway_code: Divided roads: carriageway A (1) or B (2) per session
            direction (verify which provider direction iRAP calls A).
        curvature_radius_bounds_m: Radii between 'Straight or gently curving' / 'Moderate' /
            'Sharp' / 'Very sharp' (verify).
        area_min_building_fraction: Urban if at least this fraction of the ALS non-ground points
            around the segment is building.
    """

    traffic_side: str = "left"
    direction_to_carriageway_code: T.Mapping[str, int] = dc.field(default_factory=lambda: {"Up": 1, "Down": 2})
    curvature_radius_bounds_m: tuple[float, float, float] = (900.0, 500.0, 200.0)
    grade_bounds_percent: tuple[float, float] = (7.5, 10.0)
    lane_width_bounds_m: tuple[float, float] = (3.25, 2.75)
    shoulder_width_bounds_m: tuple[float, float] = (2.4, 1.0)
    roadside_distance_bounds_m: tuple[float, float, float] = (1.0, 5.0, 10.0)
    median_width_bounds_m: tuple[float, float, float, float] = (20.0, 10.0, 5.0, 1.0)
    sidewalk_offset_bounds_m: tuple[float, float] = (3.0, 1.0)
    access_residential_min_count: int = 3
    area_min_building_fraction: float = 0.05
    #: Code 'None' (4) for the paved shoulder of a kerbed edge without an edge line (verify).
    code_kerb_without_edge_line_as_no_shoulder: bool = True

    def __post_init__(self):
        if self.traffic_side not in ("left", "right"):
            raise ValueError(f"traffic_side must be 'left' or 'right', not {self.traffic_side!r}.")

    @property
    def passenger_side(self) -> str:
        return self.traffic_side

    @property
    def driver_side(self) -> str:
        return "right" if self.traffic_side == "left" else "left"


Label = tuple[int, float]  # (iRAP code, confidence)


def _band(value: float, bounds_desc: T.Sequence[float], codes: T.Sequence[int]) -> int:
    """`codes[i]` for the first `bounds_desc[i]` with `value >= bound`, else `codes[-1]`."""
    for bound, code in zip(bounds_desc, codes):
        if value >= bound:
            return code
    return codes[-1]


def _is_known(v: float) -> bool:
    return v is not None and not math.isnan(v)


def code_side_attributes(side: SideMeasurements, config: CodingConfig) -> dict[str, Label]:
    """Codes of one side, keyed by the attribute template of `DRIVER_PASSENGER_ATTRIBUTES`."""
    out: dict[str, Label] = {}
    if _is_known(side.hazard_distance_m):
        d = side.hazard_distance_m
        out["Roadside severity - {side}-side distance"] = (
            4 if math.isinf(d) else _band(d, config.roadside_distance_bounds_m[::-1], (4, 3, 2, 1)), 0.6)
        if side.hazard_kind in OBJECT_KIND_TO_IRAP_CODE:
            out["Roadside severity - {side}-side object"] = (OBJECT_KIND_TO_IRAP_CODE[side.hazard_kind], 0.5)
    if _is_known(side.paved_shoulder_width_m):
        out["Paved shoulder - {side}-side"] = (
            _band(side.paved_shoulder_width_m, config.shoulder_width_bounds_m, (1, 2, 3)), 0.6)
    elif side.edge_kind == "kerb" and config.code_kerb_without_edge_line_as_no_shoulder:
        out["Paved shoulder - {side}-side"] = (4, 0.4)
    if side.has_sidewalk is True:
        out["Sidewalk - {side}-side"] = (
            _band(side.sidewalk_offset_from_edge_m, config.sidewalk_offset_bounds_m, (2, 3, 4)), 0.6)
    elif side.has_sidewalk is False:
        out["Sidewalk - {side}-side"] = (5, 0.5)
    return out


def code_segment(seg: SegmentMeasurements, config: CodingConfig = CodingConfig()) -> dict[str, Label]:
    """iRAP codes with confidences for the attributes that the geometry of `seg` determines."""
    out: dict[str, Label] = {}
    if seg.is_divided is True:
        out["Carriageway label"] = (config.direction_to_carriageway_code[seg.direction], 0.7)
        if _is_known(seg.median_width_m):
            out["Median Type"] = (_band(seg.median_width_m, config.median_width_bounds_m, (3, 4, 5, 6, 7)), 0.6)
    elif seg.is_divided is False:
        out["Carriageway label"] = (3, 0.7)
        if seg.has_centre_line:
            out["Median Type"] = (11, 0.6)
    if seg.num_lanes >= 1:
        out["Number of lanes"] = (min(seg.num_lanes, 4), 0.6 if seg.lane_line_offsets_m else 0.4)
    if _is_known(seg.travel_lane_width_m):
        out["Lane width"] = (_band(seg.travel_lane_width_m, config.lane_width_bounds_m, (1, 2, 3)),
                             0.7 if seg.lane_line_offsets_m else 0.4)
    if _is_known(seg.curvature_per_km):
        radius = 1000.0 / abs(seg.curvature_per_km) if seg.curvature_per_km != 0 else math.inf
        out["Curvature"] = (_code_curvature(radius, config), 0.7)
    if _is_known(seg.grade_percent):
        out["Grade"] = (_band(seg.grade_percent, config.grade_bounds_percent[::-1], (5, 4, 1)), 0.8)
    out["Speed management / traffic calming"] = (2, 0.7) if seg.has_speed_hump else (1, 0.5)
    if seg.has_zebra_crossing:
        out["Pedestrian crossing - inspected road"] = (5, 0.6)
    elif seg.num_transverse_lines == 0:
        out["Pedestrian crossing - inspected road"] = (7, 0.4)
    if seg.has_streetlight_nearby is not None:
        out["Street lighting"] = (2, 0.5) if seg.has_streetlight_nearby else (1, 0.3)
    n = seg.num_kerb_cuts_per_window
    out["Property access points"] = ((2 if n >= config.access_residential_min_count else 3) if n > 0 else 4, 0.4)
    parked = {name: seg.get_side(name).num_parked_vehicles for name in ("left", "right")}
    if _is_known(seg.left.edge_offset_m) and _is_known(seg.right.edge_offset_m):
        num_sides = sum(v > 0 for v in parked.values())
        out["Vehicle parking"] = ({0: 1, 1: 2, 2: 3}[num_sides], 0.4)
    if _is_known(seg.building_fraction):
        out["Area type"] = (1 if seg.building_fraction >= config.area_min_building_fraction else 2, 0.7)

    for role, side_name in (("driver", config.driver_side), ("passenger", config.passenger_side)):
        for template, label in code_side_attributes(seg.get_side(side_name), config).items():
            spelling = DRIVER_PASSENGER_ATTRIBUTES[template][0 if role == "driver" else 1]
            out[template.format(side=spelling)] = label
    return out


def _code_curvature(radius_m: float, config: CodingConfig) -> int:
    straight, moderate, sharp = config.curvature_radius_bounds_m
    if radius_m >= straight:
        return 1
    if radius_m >= moderate:
        return 2
    if radius_m >= sharp:
        return 3
    return 4


def validate_codes(codes: T.Mapping[str, Label], attribute_to_codes: T.Mapping[str, T.Sequence[int]]) -> None:
    """Checks the codes against the vocabulary of `attribute_metadata.json`.

    Raises:
        ValueError: For an attribute or a code that the vocabulary does not have.
    """
    for attr, (code, _) in codes.items():
        if attr not in attribute_to_codes:
            raise ValueError(f"Attribute {attr!r} is not in the vocabulary.")
        if code not in attribute_to_codes[attr]:
            raise ValueError(f"Code {code} is not a class of {attr!r}: {list(attribute_to_codes[attr])}.")
