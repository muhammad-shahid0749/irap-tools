"""Road-aligned coordinates along a drive trajectory.

A point is described by its station `s` (distance along the trajectory, m), its offset `t` (signed
distance from the trajectory, m, positive to the left of the driving direction) and its height. The
trajectory is the polyline of the panorama positions, so `t = 0` is the path of the survey vehicle,
which drives in the left-most or right-most lane depending on the road.
"""

import dataclasses as dc
import functools

import numpy as np


def _unwrap_deg(angles_deg: np.ndarray) -> np.ndarray:
    return np.rad2deg(np.unwrap(np.deg2rad(angles_deg)))


@dc.dataclass(frozen=True, eq=False)
class RoadFrame:
    """A densified trajectory and its stationing.

    Attributes:
        vertices_xy: `(V, 2)` float64, m, at a spacing of about `step_m`.
        stations_m: `(V,)` cumulative length along `vertices_xy`, starting at 0.
        tangents_xy: `(V, 2)` unit tangents in the driving direction.
        heading_deg: `(V,)` measured vehicle heading (compass bearing), unwrapped, interpolated
            from the poses. It is smoother than the heading of the polyline.
        camera_z: `(V,)` camera height in the vertical datum, interpolated from the poses.
    """

    vertices_xy: np.ndarray
    stations_m: np.ndarray
    tangents_xy: np.ndarray
    heading_deg: np.ndarray
    camera_z: np.ndarray

    @classmethod
    def from_poses(cls, xyz: np.ndarray, heading_deg: np.ndarray, step_m: float = 0.25) -> "RoadFrame":
        """Builds the frame from camera positions `(P, 3)` and headings `(P,)` in driving order.

        Consecutive duplicate positions (a stationary vehicle) are dropped.

        Raises:
            ValueError: If fewer than 2 distinct positions remain.
        """
        keep = np.r_[True, np.linalg.norm(np.diff(xyz[:, :2], axis=0), axis=1) > 0.05]
        xyz, heading = xyz[keep], _unwrap_deg(heading_deg[keep])
        if len(xyz) < 2:
            raise ValueError("A road frame needs at least 2 distinct positions.")
        pose_s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(xyz[:, :2], axis=0), axis=1))]
        num_vertices = max(2, int(np.ceil(pose_s[-1] / step_m)) + 1)
        s = np.linspace(0.0, pose_s[-1], num_vertices)
        vertices = np.stack([np.interp(s, pose_s, xyz[:, 0]), np.interp(s, pose_s, xyz[:, 1])], axis=1)
        d = np.gradient(vertices, axis=0)
        tangents = d / np.linalg.norm(d, axis=1, keepdims=True)
        return cls(vertices, s, tangents, np.interp(s, pose_s, heading), np.interp(s, pose_s, xyz[:, 2]))

    @property
    def length_m(self) -> float:
        return float(self.stations_m[-1])

    @functools.cached_property
    def _vertex_tree(self):
        from scipy.spatial import cKDTree
        return cKDTree(self.vertices_xy)

    def to_station_offset(self, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """`(N, 2)` XY -> stations `(N,)` and offsets `(N,)` (left positive), m.

        The point is projected on the tangent at the nearest vertex. Beyond the ends of the
        trajectory the stations are extrapolated (negative or larger than `length_m`).
        """
        _, i = self._vertex_tree.query(xy, workers=-1)
        d = xy - self.vertices_xy[i]
        tx, ty = self.tangents_xy[i, 0], self.tangents_xy[i, 1]
        return self.stations_m[i] + d[:, 0] * tx + d[:, 1] * ty, -d[:, 0] * ty + d[:, 1] * tx

    def to_xy(self, stations_m: np.ndarray, offsets_m: np.ndarray) -> np.ndarray:
        """Inverse of `to_station_offset` within the trajectory: `(N,)`, `(N,)` -> `(N, 2)`."""
        stations_m, offsets_m = np.asarray(stations_m, float), np.asarray(offsets_m, float)
        x = np.interp(stations_m, self.stations_m, self.vertices_xy[:, 0])
        y = np.interp(stations_m, self.stations_m, self.vertices_xy[:, 1])
        tx = np.interp(stations_m, self.stations_m, self.tangents_xy[:, 0])
        ty = np.interp(stations_m, self.stations_m, self.tangents_xy[:, 1])
        norm = np.hypot(tx, ty)
        tx, ty = tx / norm, ty / norm
        return np.stack([x - offsets_m * ty, y + offsets_m * tx], axis=1)

    def get_heading_deg(self, stations_m: np.ndarray) -> np.ndarray:
        return np.interp(stations_m, self.stations_m, self.heading_deg)

    def compute_curvature_per_m(self, station_m: float, window_m: float) -> float:
        """Signed curvature (1 / radius, positive to the left) from the measured heading.

        The slope of a least-squares line of heading against station over
        `[station_m - window_m / 2, station_m + window_m / 2]`, clipped to the trajectory.
        """
        lo, hi = max(0.0, station_m - window_m / 2), min(self.length_m, station_m + window_m / 2)
        m = (self.stations_m >= lo) & (self.stations_m <= hi)
        if m.sum() < 3:
            return float("nan")
        slope_deg_per_m = np.polyfit(self.stations_m[m], self.heading_deg[m], 1)[0]
        # A compass bearing grows clockwise, i.e. to the right.
        return float(-np.deg2rad(slope_deg_per_m))
