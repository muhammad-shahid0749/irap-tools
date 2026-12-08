"""The distances that are regressed by the models and measured in the review tool.

The names are those of the distance targets of `vidlu_irap_gaim.lidar_rap.targets`. A measurement
of the review tool is two points: `lateral` distances are the difference of their offsets from the
trajectory (the road-frame `t`), `vertical` ones the difference of their heights.
"""

import dataclasses as dc

import numpy as np

from .road_frame import RoadFrame


@dc.dataclass(frozen=True)
class MeasurableDistance:
    name: str
    kind: str  # "lateral" or "vertical"
    description: str


MEASURABLE_DISTANCES = (
    MeasurableDistance("carriageway_width_m", "lateral", "Carriageway width: edge to edge (kerb faces or seal edges)"),
    MeasurableDistance("travel_lane_width_m", "lateral", "Width of the survey vehicle's lane: line to line"),
    MeasurableDistance("median_width_m", "lateral", "Median width: carriageway edge to the opposite carriageway"),
    MeasurableDistance("hazard_distance_passenger_m", "lateral",
                       "Passenger side: edge line (or edge) to the nearest roadside hazard"),
    MeasurableDistance("hazard_distance_driver_m", "lateral",
                       "Driver side: edge line (or edge) to the nearest roadside hazard"),
    MeasurableDistance("sidewalk_offset_passenger_m", "lateral", "Passenger side: road edge to the footpath"),
    MeasurableDistance("sidewalk_offset_driver_m", "lateral", "Driver side: road edge to the footpath"),
    MeasurableDistance("paved_shoulder_passenger_m", "lateral", "Passenger side: edge line to the seal edge or kerb"),
    MeasurableDistance("paved_shoulder_driver_m", "lateral", "Driver side: edge line to the seal edge or kerb"),
    MeasurableDistance("kerb_height_passenger_m", "vertical", "Passenger-side kerb: gutter to kerb top"),
    MeasurableDistance("kerb_height_driver_m", "vertical", "Driver-side kerb: gutter to kerb top"),
)
NAME_TO_DISTANCE = {d.name: d for d in MEASURABLE_DISTANCES}


def compute_measured_value(frame: RoadFrame, name: str, points_xyz: np.ndarray) -> dict:
    """The value of a two-point measurement in the road frame.

    Returns:
        `value_m` (lateral or vertical, per the distance), `lateral_m`, `vertical_m`, `length_3d_m`
        and the `stations_m` and `offsets_m` of the points.

    Raises:
        KeyError: For an unknown distance name. ValueError: If not exactly 2 points are given.
    """
    distance = NAME_TO_DISTANCE[name]
    points_xyz = np.asarray(points_xyz, dtype=np.float64)
    if points_xyz.shape != (2, 3):
        raise ValueError(f"A measurement has 2 points of 3 coordinates, got shape {points_xyz.shape}.")
    s, t = frame.to_station_offset(points_xyz[:, :2])
    lateral = float(abs(t[1] - t[0]))
    vertical = float(abs(points_xyz[1, 2] - points_xyz[0, 2]))
    return dict(value_m=round(lateral if distance.kind == "lateral" else vertical, 3),
                lateral_m=round(lateral, 3), vertical_m=round(vertical, 3),
                length_3d_m=round(float(np.linalg.norm(points_xyz[1] - points_xyz[0])), 3),
                stations_m=[round(float(x), 3) for x in s], offsets_m=[round(float(x), 3) for x in t])
