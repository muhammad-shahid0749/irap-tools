"""Point clouds of single segments for Potree, built on demand from the MLS (folder or `laser.zip`).

A segment's cloud covers its stations plus `context_m` before and after, `half_width_m` to each
side, at `voxel_size_m`, and is written as EPT to `<dataset_dir>/review/clouds/<segment_id>/`.
"""

import dataclasses as dc
import logging
import threading
from pathlib import Path

import numpy as np
from irap_lidar_data_preparation import ept, survey
from irap_lidar_data_preparation import metadata as md
from irap_lidar_data_preparation.point_io import read_points_near

LOG = logging.getLogger(__name__)


@dc.dataclass(frozen=True)
class CloudConfig:
    context_m: float = 15.0
    half_width_m: float = 25.0
    voxel_size_m: float = 0.02


def cloud_relative_dir(segment_id: str) -> str:
    return f"review/clouds/{segment_id}"


class SegmentCloudBuilder:
    def __init__(self, mls_dir: Path, metadata_dir: Path, dataset_dir: Path, config: CloudConfig = CloudConfig()):
        self.mls_dir, self.dataset_dir, self.config = Path(mls_dir), Path(dataset_dir), config
        self.road_data = md.read_json(Path(metadata_dir) / md.ROAD_DATA)
        self.trajectories = md.load_session_trajectories(metadata_dir)
        self.edge_to_laz = survey.find_edge_laz_files(self.mls_dir)
        self.laser = survey.get_laser_store(self.mls_dir)
        self._lock = threading.Lock()

    def has_cloud(self, segment_id: str) -> bool:
        return (self.dataset_dir / cloud_relative_dir(segment_id) / "ept.json").is_file()

    def build(self, segment_id: str) -> str:
        """Builds the segment's cloud if it is missing; returns `review/clouds/<id>/ept.json`.

        Raises:
            KeyError: For an unknown segment. FileNotFoundError: If the edge has no MLS file.
        """
        relative = f"{cloud_relative_dir(segment_id)}/ept.json"
        with self._lock:  # one build at a time: each reads a whole MLS file
            if self.has_cloud(segment_id):
                return relative
            road = self.road_data[segment_id]
            session = road["section"]
            frame = md.make_road_frame_from_trajectory(self.trajectories[session])
            s0, s1 = road["station_m"]
            lo, hi = s0 - self.config.context_m, s1 + self.config.context_m
            half = self.config.half_width_m

            def keep(xy):
                s, t = frame.to_station_offset(xy)
                return (s >= lo) & (s <= hi) & (np.abs(t) <= half)

            corners = frame.to_xy(np.array([lo, lo, hi, hi, s0, s1]), np.array([-half, half, -half, half, half, -half]))
            bounds = (*(corners.min(axis=0) - half), *(corners.max(axis=0) + half))
            edge = road["edge_id"]
            if edge not in self.edge_to_laz:
                raise FileNotFoundError(f"No MLS file of edge {edge}.")
            paths = [self.laser.get_local_path(n, self.dataset_dir / "_cache" / "laser") for n in self.edge_to_laz[edge]]
            cloud = read_points_near(paths, keep, bounds_xy=bounds, voxel_size_m=self.config.voxel_size_m)
            intensity = np.clip(cloud.intensity, 0, 65535)
            ept.write_ept(self.dataset_dir / cloud_relative_dir(segment_id), cloud.xyz, intensity=intensity,
                          rgb=cloud.rgb, srs_epsg=self.road_data_crs_epsg())
            LOG.info("Cloud of %s: %d points", segment_id, len(cloud))
            return relative

    @staticmethod
    def road_data_crs_epsg() -> str:
        return md.DEFAULT_CRS.split(":")[1]
