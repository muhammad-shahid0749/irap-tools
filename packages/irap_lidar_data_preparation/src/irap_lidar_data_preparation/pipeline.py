"""The LiDAR build: for the segments of a metadata directory (`metadata.build_metadata`), the
geometric measurements, the weak labels from geometry and the LiDAR samples.

Writes into the dataset directory (`<dataset_dir>`, e.g. `Lidar-Data/IRAP_NEWCASTLE`):

```
lidar/<session>/<segment_id>.npz        'bev' uint8 (C, H, W), 'mls_points', 'als_points' float16
segment_id_to_measurements.json         segment -> `SegmentMeasurements` (the distance targets)
label_sources/geometry.json             weak labels from the geometry (`irap_coding`)
point_features.csv                      located features with chainage (kerb cuts, poles, humps, ...)
coding_table.csv                        one row per segment: location, measurements, geometric codes
lidar_info.json                         build configuration, channels, per-edge terrain source
```
"""

import csv
import dataclasses as dc
import datetime
import json
import logging
import typing as T
from pathlib import Path

import numpy as np

from . import ground, irap_coding, pseudo_labels, samples, segment_measurements, survey
from . import metadata as md
from .point_io import ALS_CLASS_GROUND, ALS_CLASSES_NOISE, read_points_near

LOG = logging.getLogger(__name__)

MEASUREMENTS = "segment_id_to_measurements.json"
LIDAR_INFO = "lidar_info.json"


@dc.dataclass(frozen=True)
class BuildConfig:
    mls_voxel_size_m: float = 0.04
    corridor_margin_m: float = 5.0
    terrain_cell_size_m: float = 0.5
    #: Use the ALS terrain if at least this fraction of the cells along the trajectories holds ALS
    #: ground points, else filter the ground from the MLS.
    min_als_terrain_coverage: float = 0.3
    #: Delete MLS files extracted from `laser.zip` after their edge is built.
    delete_extracted_laz: bool = True
    measurement: segment_measurements.MeasurementConfig = segment_measurements.MeasurementConfig()
    sample: samples.SampleConfig = samples.SampleConfig()
    coding: irap_coding.CodingConfig = irap_coding.CodingConfig()


@dc.dataclass(frozen=True)
class EdgeResult:
    segments: list[segment_measurements.SegmentMeasurements]
    features: list[tuple[str, segment_measurements.PointFeature]]  # (session name, feature)
    terrain_source: str
    mls_vertical_offset_m: float


def make_corridor_mask_f(frames: T.Sequence, half_width_m: float):
    """`(N, 2)` XY -> bool: within `half_width_m` of any of the trajectories of `frames`."""
    from scipy.spatial import cKDTree

    tree = cKDTree(np.concatenate([f.vertices_xy for f in frames]))
    return lambda xy: tree.query(xy, distance_upper_bound=half_width_m, workers=-1)[0] <= half_width_m


def build_edge(
    sessions: T.Sequence[survey.DriveSession],
    frames: T.Mapping[str, "segment_measurements.RoadFrame"],
    definitions: T.Mapping[str, T.Sequence],
    laz_paths: T.Sequence[Path],
    als_tiles: T.Sequence[survey.AlsTile],
    dataset_dir: Path,
    config: BuildConfig,
) -> EdgeResult:
    """Measures the sessions of one edge and writes their samples."""
    session_frames = [frames[s.name] for s in sessions]
    half = config.measurement.corridor_half_width_m + config.sample.context_before_m + config.corridor_margin_m
    keep_f = make_corridor_mask_f(session_frames, half)
    all_xy = np.concatenate([f.vertices_xy for f in session_frames])
    bounds = (*(all_xy.min(axis=0) - half - 1), *(all_xy.max(axis=0) + half + 1))

    mls = read_points_near(laz_paths, keep_f, bounds_xy=bounds, voxel_size_m=config.mls_voxel_size_m)
    tile_paths = [t.path for t in als_tiles if t.intersects_box(*bounds)]
    als = None
    if tile_paths:
        try:
            als = read_points_near(tile_paths, keep_f, bounds_xy=bounds, use_reflectance=True,
                                   drop_classes=ALS_CLASSES_NOISE)
        except ValueError:
            als = None
    terrain = None
    if als is not None and als.classification is not None and (als.classification == ALS_CLASS_GROUND).any():
        terrain = ground.build_terrain_model(als.xyz[als.classification == ALS_CLASS_GROUND], bounds,
                                             cell_size_m=config.terrain_cell_size_m, source="als")
        coverage = terrain.is_measured_at(all_xy).mean()
        if coverage < config.min_als_terrain_coverage:
            LOG.warning("ALS terrain covers %.0f%% of the trajectory of edge %s, using the MLS ground.",
                        100 * coverage, sessions[0].edge_id)
            terrain = None
    if terrain is None:
        terrain = ground.build_terrain_model(ground.filter_ground_from_mls(mls.xyz, bounds), bounds,
                                             cell_size_m=config.terrain_cell_size_m, source="mls")
    near_road = make_corridor_mask_f(session_frames, 3.0)(mls.xyz[:, :2])
    offset = ground.estimate_vertical_offset_m(mls.xyz[near_road], terrain)
    mls = dc.replace(mls, xyz=mls.xyz - np.array([0.0, 0.0, offset]))

    segments, features = [], []
    for session in sessions:
        frame = frames[session.name]
        points, lane_centres, lane_z = segment_measurements.compute_session_points(
            frame, mls, terrain, config.measurement)
        session_segments, session_features = segment_measurements.measure_session(
            session, frame, points, (lane_centres, lane_z), definitions[session.name], als=als,
            terrain_source=terrain.source, config=config.measurement)
        segments += session_segments
        features += [(session.name, f) for f in session_features]
        _write_session_samples(frame, points, (lane_centres, lane_z), als, terrain, session_segments,
                               dataset_dir, config)
    return EdgeResult(segments, features, terrain.source, offset)


def _write_session_samples(frame, points, lane_profile, als, terrain, session_segments, dataset_dir: Path,
                           config: BuildConfig) -> None:
    lane_centres, lane_z = lane_profile
    road_z_f = lambda s: np.interp(s, lane_centres, lane_z)

    def terrain_road_z_f(s, t):
        return terrain.sample(frame.to_xy(s, t)) - road_z_f(s)

    als_frame, als_reflectance = (None, None)
    if als is not None:
        als_frame, als_reflectance = samples.to_als_frame(als, frame, road_z_f, terrain.sample,
                                                          config.sample.half_width_m)
    road_intensity = samples.compute_road_intensity_reference(
        points.cloud.intensity, points.road_relative_z, points.offsets_m)
    index = segment_measurements.StationIndex(points)
    for seg in session_segments:
        window = samples.make_window(*seg.station_range_m, config.sample)
        near = index.between(window.start_m, window.end_m)  # the window's points, in their order
        bev = samples.make_bev_raster(window, near.stations_m, near.offsets_m, near.road_relative_z,
                                      near.height_above_ground_m, near.cloud, road_intensity, als_frame,
                                      terrain_road_z_f, config.sample)
        point_sets = samples.make_point_sets(window, near.stations_m, near.offsets_m, near.road_relative_z,
                                             near.height_above_ground_m, near.cloud, road_intensity,
                                             als_frame, als_reflectance, config.sample,
                                             seed=seg.index_in_session)
        path = Path(dataset_dir) / md.lidar_relative_path(seg.segment_id, seg.session_name)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, bev=bev, **point_sets)


def _write_json(path: Path, value: T.Any) -> None:
    """Writes to a temporary file first, so that an interrupted build never leaves a broken file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    partial.write_text(json.dumps(value, indent=1, ensure_ascii=False), encoding="utf-8")
    partial.replace(path)


def _drop_edge_features(path: Path, edge: str) -> None:
    """Removes the lines of `point_features.jsonl` whose session is on `edge`."""
    if not path.exists():
        return
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    kept = [line for line in lines if not json.loads(line)["session"].startswith(edge + "__")]
    if len(kept) != len(lines):
        path.write_text("".join(kept), encoding="utf-8")


def build_lidar(
    mls_dir: Path,
    als_dir: Path | None,
    metadata_dir: Path,
    dataset_dir: Path,
    *,
    edge_ids: T.Collection[str] | None = None,
    config: BuildConfig = BuildConfig(),
) -> None:
    """Builds the LiDAR part of the dataset for the segments of `metadata_dir` (layout in the module
    docstring). An edge already in `segment_id_to_measurements.json` is skipped, so an interrupted
    build continues. Edges without MLS files are skipped with a warning."""
    dataset_dir = Path(dataset_dir)
    dataset_dir.mkdir(parents=True, exist_ok=True)
    vocabulary = md.get_attribute_codes(metadata_dir)
    definitions = md.load_segment_definitions(metadata_dir)
    trajectories = md.load_session_trajectories(metadata_dir)
    frames = {name: md.make_road_frame_from_trajectory(t) for name, t in trajectories.items()}
    sessions = md.find_sessions_of_metadata(mls_dir, metadata_dir)
    edge_to_sessions = survey.group_sessions_by_edge(sessions)
    edge_to_laz = survey.find_edge_laz_files(mls_dir)
    laser = survey.get_laser_store(mls_dir)
    als_tiles = survey.index_als_tiles(als_dir) if als_dir else []
    if edge_ids is not None:
        edge_to_sessions = {e: s for e, s in edge_to_sessions.items() if e in set(edge_ids)}

    measurements_path = dataset_dir / MEASUREMENTS
    measurements = md.read_json(measurements_path) if measurements_path.exists() else {}
    info_path = dataset_dir / LIDAR_INFO
    edge_info = md.read_json(info_path).get("edges", {}) if info_path.exists() else {}
    features_path = dataset_dir / "point_features.jsonl"
    cache_dir = dataset_dir / "_cache" / "laser"
    for i, (edge, edge_sessions) in enumerate(sorted(edge_to_sessions.items())):
        if edge in edge_info:
            continue
        if edge not in edge_to_laz:
            LOG.warning("Edge %s has sessions but no MLS file, skipped.", edge)
            continue
        LOG.info("[%d/%d] edge %s: %d sessions", i + 1, len(edge_to_sessions), edge, len(edge_sessions))
        laz_paths = [laser.get_local_path(name, cache_dir) for name in edge_to_laz[edge]]
        try:
            result = build_edge(edge_sessions, frames, definitions, laz_paths, als_tiles, dataset_dir, config)
        except ValueError as e:
            LOG.warning("Edge %s skipped: %s", edge, e)
            continue
        finally:
            if config.delete_extracted_laz:
                for p in laz_paths:
                    if cache_dir in p.parents:
                        p.unlink(missing_ok=True)
        measurements.update({s.segment_id: s.to_json_dict() for s in result.segments})
        _drop_edge_features(features_path, edge)  # left by an interrupted run of this edge
        with open(features_path, "a", encoding="utf-8") as f:
            for session_name, ft in result.features:
                f.write(json.dumps(dict(session=session_name, **dc.asdict(ft))) + "\n")
        edge_info[edge] = dict(terrain_source=result.terrain_source,
                               mls_vertical_offset_m=round(result.mls_vertical_offset_m, 4),
                               num_segments=len(result.segments))
        # Saved after each edge, so that an interrupted build continues from here.
        _write_json(measurements_path, measurements)
        _write_json(info_path, dict(created=datetime.date.today().isoformat(), metadata_dir=str(metadata_dir),
                                    traffic_side=config.coding.traffic_side,
                                    bev_channels=list(samples.BEV_CHANNELS),
                                    mls_point_features=list(samples.MLS_POINT_FEATURES),
                                    als_point_features=list(samples.ALS_POINT_FEATURES),
                                    edges=edge_info, config=config_to_json(config)))

    write_geometry_labels(dataset_dir, measurements, vocabulary, config.coding)
    write_tables(dataset_dir, measurements)


def write_geometry_labels(dataset_dir: Path, measurements: T.Mapping[str, dict],
                          vocabulary: T.Mapping[str, T.Sequence[int]], coding: irap_coding.CodingConfig) -> None:
    """`label_sources/geometry.json` from the stored measurements."""
    geometry = {}
    for sid, m in measurements.items():
        codes = irap_coding.code_segment(segment_measurements.SegmentMeasurements.from_json_dict(m), coding)
        irap_coding.validate_codes(codes, vocabulary)
        geometry[sid] = codes
    pseudo_labels.write_label_source(Path(dataset_dir) / "label_sources" / "geometry.json", geometry)


def config_to_json(config) -> dict:
    def convert(v):
        if dc.is_dataclass(v):
            return {f.name: convert(getattr(v, f.name)) for f in dc.fields(v)}
        if isinstance(v, (list, tuple)):
            return [convert(x) for x in v]
        if isinstance(v, T.Mapping):
            return {str(k): convert(x) for k, x in v.items()}
        return v
    return convert(config)


def write_tables(dataset_dir: Path, measurements: T.Mapping[str, dict]) -> None:
    """`point_features.csv` (from `point_features.jsonl`) and `coding_table.csv`."""
    dataset_dir = Path(dataset_dir)
    features_path = dataset_dir / "point_features.jsonl"
    if features_path.exists():
        with open(dataset_dir / "point_features.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["session", "kind", "side", "station_m", "chainage_km", "offset_m", "x", "y"])
            for line in features_path.read_text(encoding="utf-8").splitlines():
                ft = json.loads(line)
                w.writerow([ft["session"], ft["kind"], ft["side"], f"{ft['station_m']:.2f}", f"{ft['chainage_km']:.4f}",
                            f"{ft['offset_m']:.2f}", f"{ft['xy'][0]:.3f}", f"{ft['xy'][1]:.3f}"])
    geometry_path = dataset_dir / "label_sources" / "geometry.json"
    geometry = pseudo_labels.load_label_source(geometry_path) if geometry_path.exists() else {}
    attributes = sorted({a for labels in geometry.values() for a in labels})
    road_columns = ["carriageway_width_m", "is_divided", "median_width_m", "num_lanes", "travel_lane_width_m",
                    "grade_percent", "curvature_per_km"]
    side_columns = ["edge_kind", "kerb_height_m", "paved_shoulder_width_m", "has_sidewalk",
                    "sidewalk_offset_from_edge_m", "hazard_distance_m", "hazard_kind"]
    with open(dataset_dir / "coding_table.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["segment_id", "session", "edge_id", "direction", "chainage_start_km", "chainage_end_km",
                    "x", "y", "heading_deg", *road_columns, *[f"left_{c}" for c in side_columns],
                    *[f"right_{c}" for c in side_columns], *attributes])
        for sid, m in measurements.items():
            row = [sid, m["session_name"], m["edge_id"], m["direction"], *m["chainage_range_km"], *m["centre_xy"],
                   m["heading_deg"], *[m[c] for c in road_columns], *[m["left"][c] for c in side_columns],
                   *[m["right"][c] for c in side_columns],
                   *[geometry.get(sid, {}).get(a, ("", 0))[0] for a in attributes]]
            w.writerow(["" if v is None else v for v in row])
