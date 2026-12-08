"""The 10 m segments of a drive session: the single definition shared by the image metadata, the
LiDAR samples and the review tool."""

import dataclasses as dc

import numpy as np

from .road_frame import RoadFrame
from .survey import DriveSession

SEGMENT_LENGTH_M = 10.0


def make_segment_id(session_name: str, index: int) -> str:
    """`<session>__<index:04d>`, e.g. `1835281158_1835281160__0_002__0_077__Up__0003`."""
    return f"{session_name}__{index:04d}"


@dc.dataclass(frozen=True)
class SegmentDefinition:
    """A segment of a session: stations `[station_start_m, station_end_m)` along its trajectory.

    Attributes:
        panorama_index: The panorama nearest to the segment start (its image is the segment's
            view, as an iRAP survey takes one image per segment).
    """

    segment_id: str
    session_name: str
    index: int
    station_start_m: float
    station_end_m: float
    panorama_index: int


def make_road_frame(session: DriveSession) -> RoadFrame:
    return RoadFrame.from_poses(session.poses.xyz, session.poses.heading_deg)


def compute_session_segments(session: DriveSession, frame: RoadFrame,
                             segment_length_m: float = SEGMENT_LENGTH_M) -> list[SegmentDefinition]:
    """The full segments of a session (a remainder shorter than `segment_length_m` is dropped)."""
    pose_stations, _ = frame.to_station_offset(session.poses.xyz[:, :2])
    out = []
    for k in range(int(frame.length_m // segment_length_m)):
        s0 = k * segment_length_m
        out.append(SegmentDefinition(make_segment_id(session.name, k), session.name, k, s0, s0 + segment_length_m,
                                     int(np.argmin(np.abs(pose_stations - s0)))))
    return out
