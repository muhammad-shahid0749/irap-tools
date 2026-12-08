"""The LiDAR build of `pipeline.build_lidar` in small resumable steps, for machines that can only run
short jobs (e.g. a shell with a time limit per command). Run the same command again until it reports
that everything is built.

The work is a fixed list of steps, each small enough for a minute or two:

1. `mls`: one MLS file of an edge, cropped to the corridor of the edge and voxelized, to the cache,
2. `prep`: the edge's ALS points, terrain model and MLS-to-terrain height offset, to the cache,
3. `chunk`: `segments_per_chunk` consecutive segments of a session, measured with
   `context_segments` segments of context on each side (dropped afterwards) and written as samples,
4. `edge`: the edge's entry in `lidar_info.json`, and the cache of the edge is deleted.

The results are those of `pipeline.build_lidar` up to local computations: the lane-surface profile,
the road intensity reference and the ALS class fractions of a chunk come from the chunk's points
(with its context) rather than from the whole session. On the 4 sample edges with chunks of only 4
segments, 98.6% of the measured values and all geometric codes were identical to the whole build.

The finished steps are in `<dataset_dir>/_build/state.json`. A step cut short (e.g. by `timeout`)
is not recorded and runs again from the start.
"""

import dataclasses as dc
import datetime
import json
import logging
import pickle
import shutil
import time
import types
import typing as T
from pathlib import Path

import numpy as np

from . import ground, samples, segment_measurements, survey
from . import metadata as md
from .pipeline import (
    LIDAR_INFO,
    MEASUREMENTS,
    BuildConfig,
    _write_json,
    _write_session_samples,
    config_to_json,
    make_corridor_mask_f,
    write_geometry_labels,
    write_tables,
)
from .point_io import ALS_CLASS_GROUND, ALS_CLASSES_NOISE, PointCloud, read_points_near

LOG = logging.getLogger(__name__)
STATE = "_build/state.json"
CHUNK_FEATURES = "_build/features"


@dc.dataclass(frozen=True)
class ChunkConfig:
    """Attributes:
        segments_per_chunk: Segments measured and written per `chunk` step.
        context_segments: Segments of context on each side of a chunk (measured, not kept). They
            cover the longest window of the measurements (grade and curvature over 50 m).
        cache_dir: Edge caches (default `<dataset_dir>/_build/cache`). Several GB for the
            longest edges, deleted when the edge is done.
        time_budget_s: No new step starts after this many seconds (None: no limit).
    """

    segments_per_chunk: int = 30
    context_segments: int = 6
    cache_dir: Path | None = None
    time_budget_s: float | None = None


def _edge_corridor(sessions, frames, config: BuildConfig):
    session_frames = [frames[s.name] for s in sessions]
    half = config.measurement.corridor_half_width_m + config.sample.context_before_m + config.corridor_margin_m
    all_xy = np.concatenate([f.vertices_xy for f in session_frames])
    bounds = (*(all_xy.min(axis=0) - half - 1), *(all_xy.max(axis=0) + half + 1))
    return session_frames, make_corridor_mask_f(session_frames, half), bounds, all_xy


def _save_cloud(prefix: Path, cloud: PointCloud | None) -> None:
    prefix.parent.mkdir(parents=True, exist_ok=True)
    if cloud is None:
        np.save(f"{prefix}_xyz.npy", np.zeros((0, 3)))
        return
    np.save(f"{prefix}_xyz.npy", cloud.xyz)
    np.save(f"{prefix}_intensity.npy", cloud.intensity)
    for name in ("rgb", "classification"):
        value = getattr(cloud, name)
        if value is not None:
            np.save(f"{prefix}_{name}.npy", value)


def _load_cloud(prefix: Path, bounds_xy=None, z_offset: float = 0.0) -> PointCloud | None:
    """The cached points (memory-mapped) within `bounds_xy`, or None if there are none."""
    xyz = np.load(f"{prefix}_xyz.npy", mmap_mode="r")
    if len(xyz) == 0:
        return None
    if bounds_xy is None:
        index = slice(None)
    else:
        xmin, ymin, xmax, ymax = bounds_xy
        x, y = xyz[:, 0], xyz[:, 1]
        index = np.flatnonzero((x >= xmin) & (x <= xmax) & (y >= ymin) & (y <= ymax))
        if len(index) == 0:
            return None

    def load(name):
        path = Path(f"{prefix}_{name}.npy")
        return np.asarray(np.load(path, mmap_mode="r")[index]) if path.exists() else None

    out = np.array(xyz[index], dtype=np.float64)
    out[:, 2] -= z_offset
    return PointCloud(out, load("intensity"), load("rgb"), load("classification"))


def _concatenate(clouds: T.Sequence[PointCloud | None]) -> PointCloud | None:
    clouds = [c for c in clouds if c is not None and len(c)]
    return PointCloud.concatenate(clouds) if clouds else None


def _chunk_ranges(num_segments: int, size: int) -> list[tuple[int, int]]:
    return [(i, min(num_segments, i + size)) for i in range(0, num_segments, size)]


def build_lidar_chunked(
    mls_dir: Path,
    als_dir: Path | None,
    metadata_dir: Path,
    dataset_dir: Path,
    *,
    edge_ids: T.Collection[str] | None = None,
    config: BuildConfig = BuildConfig(),
    chunks: ChunkConfig = ChunkConfig(),
) -> bool:
    """Runs the next steps of the build (see the module docstring).

    Returns:
        True if every step is done (the dataset is complete), False if steps remain.
    """
    start = time.monotonic()
    dataset_dir = Path(dataset_dir)
    dataset_dir.mkdir(parents=True, exist_ok=True)
    cache_root = Path(chunks.cache_dir) if chunks.cache_dir else dataset_dir / "_build" / "cache"
    state_path = dataset_dir / STATE
    state = md.read_json(state_path) if state_path.exists() else {"done": [], "edge_parts": {}}
    done = set(state["done"])

    vocabulary = md.get_attribute_codes(metadata_dir)
    definitions = md.load_segment_definitions(metadata_dir)
    trajectories = md.load_session_trajectories(metadata_dir)
    frames = {name: md.make_road_frame_from_trajectory(t) for name, t in trajectories.items()}
    sessions = md.find_sessions_of_metadata(mls_dir, metadata_dir)
    edge_to_sessions = survey.group_sessions_by_edge(sessions)
    if edge_ids is not None:
        edge_to_sessions = {e: s for e, s in edge_to_sessions.items() if e in set(edge_ids)}
    edge_to_laz = survey.find_edge_laz_files(mls_dir)
    laser = survey.get_laser_store(mls_dir)
    als_tiles = survey.index_als_tiles(als_dir) if als_dir else []

    measurements_path = dataset_dir / MEASUREMENTS
    measurements = md.read_json(measurements_path) if measurements_path.exists() else {}
    info_path = dataset_dir / LIDAR_INFO
    edge_info = md.read_json(info_path).get("edges", {}) if info_path.exists() else {}

    def save_state():
        state["done"] = sorted(done)
        _write_json(state_path, state)

    def write_info():
        _write_json(info_path, dict(created=datetime.date.today().isoformat(), metadata_dir=str(metadata_dir),
                                    traffic_side=config.coding.traffic_side,
                                    bev_channels=list(samples.BEV_CHANNELS),
                                    mls_point_features=list(samples.MLS_POINT_FEATURES),
                                    als_point_features=list(samples.ALS_POINT_FEATURES),
                                    edges=edge_info, config=config_to_json(config),
                                    chunked=dict(segments_per_chunk=chunks.segments_per_chunk,
                                                 context_segments=chunks.context_segments)))

    def out_of_time() -> bool:
        return chunks.time_budget_s is not None and time.monotonic() - start > chunks.time_budget_s

    complete = True
    for edge, edge_sessions in sorted(edge_to_sessions.items()):
        if edge in edge_info:
            continue
        if edge not in edge_to_laz:
            LOG.warning("Edge %s has sessions but no MLS file, skipped.", edge)
            continue
        cache = cache_root / edge
        session_frames, keep_f, bounds, all_xy = _edge_corridor(edge_sessions, frames, config)

        # 1. MLS files, one per step.
        for k, name in enumerate(edge_to_laz[edge]):
            key = f"mls|{edge}|{name}"
            if key in done:
                continue
            if out_of_time():
                complete = False
                break
            path = None
            try:
                path = laser.get_local_path(name, dataset_dir / "_cache" / "laser")
                cloud = read_points_near([path], keep_f, bounds_xy=bounds, voxel_size_m=config.mls_voxel_size_m)
            except ValueError:  # no point in the corridor
                cloud = None
            except Exception as e:  # noqa: BLE001 (e.g. a corrupt archive member)
                LOG.warning("edge %s: MLS file %s cannot be read (%s), skipped.", edge, name, e)
                cloud = None
            _save_cloud(cache / f"mls_{k}", cloud)
            if path is not None and config.delete_extracted_laz and (dataset_dir / "_cache" / "laser") in path.parents:
                try:
                    path.unlink(missing_ok=True)
                except OSError as e:  # e.g. a folder where files cannot be deleted
                    LOG.warning("%s not deleted: %s", path, e)
            done.add(key)
            save_state()
            LOG.info("edge %s: MLS file %s cached (%d points)", edge, name, 0 if cloud is None else len(cloud))
        if not complete:
            break
        mls_prefixes = [cache / f"mls_{k}" for k in range(len(edge_to_laz[edge]))]

        # 2. ALS, terrain and the MLS height offset.
        key = f"prep|{edge}"
        if key not in done:
            if out_of_time():
                complete = False
                break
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
                if terrain.is_measured_at(all_xy).mean() < config.min_als_terrain_coverage:
                    terrain = None
            near_f = make_corridor_mask_f(session_frames, 3.0)
            if terrain is None:
                mls_all = _concatenate([_load_cloud(p) for p in mls_prefixes])
                if mls_all is None:
                    raise ValueError(f"Edge {edge}: no MLS points.")
                terrain = ground.build_terrain_model(ground.filter_ground_from_mls(mls_all.xyz, bounds), bounds,
                                                     cell_size_m=config.terrain_cell_size_m, source="mls")
                near = mls_all.xyz[near_f(mls_all.xyz[:, :2])]
                del mls_all
            else:
                parts = []
                for p in mls_prefixes:
                    c = _load_cloud(p)
                    if c is not None:
                        parts.append(c.xyz[near_f(c.xyz[:, :2])])
                near = np.concatenate(parts) if parts else np.zeros((0, 3))
            offset = ground.estimate_vertical_offset_m(near, terrain)
            _save_cloud(cache / "als", als)
            with open(cache / "terrain.pkl", "wb") as f:
                pickle.dump(terrain, f)
            state["edge_parts"][edge] = dict(terrain_source=terrain.source, mls_vertical_offset_m=round(float(offset), 4))
            done.add(key)
            save_state()
            LOG.info("edge %s: terrain from %s, MLS offset %.3f m", edge, terrain.source, offset)

        offset = state["edge_parts"][edge]["mls_vertical_offset_m"]
        with open(cache / "terrain.pkl", "rb") as f:
            terrain = pickle.load(f)

        # 3. Chunks of segments.
        num_segments = 0
        for session in edge_sessions:
            frame, defs = frames[session.name], definitions[session.name]
            num_segments += len(defs)
            for c, (i0, i1) in enumerate(_chunk_ranges(len(defs), chunks.segments_per_chunk)):
                key = f"chunk|{session.name}|{c}"
                if key in done:
                    continue
                if out_of_time():
                    complete = False
                    break
                j0, j1 = max(0, i0 - chunks.context_segments), min(len(defs), i1 + chunks.context_segments)
                s_lo = defs[j0].station_start_m - config.sample.context_before_m - 5.0
                s_hi = defs[j1 - 1].station_end_m + config.sample.context_after_m + 5.0
                v = (frame.stations_m >= s_lo) & (frame.stations_m <= s_hi)
                half = config.measurement.corridor_half_width_m + config.corridor_margin_m + 1.0
                vxy = frame.vertices_xy[v]
                window_bounds = (*(vxy.min(axis=0) - half), *(vxy.max(axis=0) + half))
                mls = _concatenate([_load_cloud(p, window_bounds, offset) for p in mls_prefixes])
                als = _load_cloud(cache / "als", window_bounds)
                # Only the corridor of the chunk's trajectory (the box of a winding road holds more).
                window_f = make_corridor_mask_f([types.SimpleNamespace(vertices_xy=vxy)], half)
                mls = None if mls is None else _concatenate([mls.select(window_f(mls.xyz[:, :2]))])
                als = None if als is None else _concatenate([als.select(window_f(als.xyz[:, :2]))])
                if mls is None:
                    LOG.warning("%s chunk %d: no MLS points, skipped.", session.name, c)
                    done.add(key)
                    save_state()
                    continue
                points, lane_centres, lane_z = segment_measurements.compute_session_points(
                    frame, mls, terrain, config.measurement)
                window = (points.stations_m >= s_lo) & (points.stations_m <= s_hi)
                points = segment_measurements.SessionPoints(
                    points.stations_m[window], points.offsets_m[window], points.road_relative_z[window],
                    points.height_above_ground_m[window], points.cloud.select(window))
                seg_list, features = segment_measurements.measure_session(
                    session, frame, points, (lane_centres, lane_z), defs[j0:j1], als=als,
                    terrain_source=terrain.source, config=config.measurement)
                core_ids = {d.segment_id for d in defs[i0:i1]}
                core = [s for s in seg_list if s.segment_id in core_ids]
                core_lo = defs[i0].station_start_m if i0 > 0 else -np.inf
                core_hi = defs[i1].station_start_m if i1 < len(defs) else np.inf
                core_features = [f for f in features if core_lo <= f.station_m < core_hi]
                _write_session_samples(frame, points, (lane_centres, lane_z), als, terrain, core, dataset_dir,
                                       config)
                measurements.update({s.segment_id: s.to_json_dict() for s in core})
                _write_json(measurements_path, measurements)
                feature_path = dataset_dir / CHUNK_FEATURES / f"{session.name}__{c:03d}.jsonl"
                feature_path.parent.mkdir(parents=True, exist_ok=True)
                feature_path.write_text("".join(json.dumps(dict(session=session.name, **dc.asdict(ft))) + "\n"
                                                for ft in core_features), encoding="utf-8")
                done.add(key)
                save_state()
                LOG.info("%s: segments %d-%d of %d done", session.name, i0, i1 - 1, len(defs))
            if not complete:
                break
        if not complete:
            break

        # 4. The edge is done.
        edge_info[edge] = dict(state["edge_parts"][edge], num_segments=num_segments)
        write_info()
        shutil.rmtree(cache, ignore_errors=True)
        LOG.info("edge %s done (%d of %d edges)", edge, len(edge_info), len(edge_to_sessions))

    remaining = [e for e in edge_to_sessions if e not in edge_info and e in edge_to_laz]
    LOG.info("%d of %d edges built%s", len(edge_info), len(edge_to_sessions),
             "" if complete and not remaining else ": run again to continue")
    if not complete or remaining:
        return False
    # Once everything is built: the features in session and chunk order, geometric labels, tables.
    feature_files = sorted((dataset_dir / CHUNK_FEATURES).glob("*.jsonl")) if (dataset_dir / CHUNK_FEATURES).exists() \
        else []
    (dataset_dir / "point_features.jsonl").write_text(
        "".join(p.read_text(encoding="utf-8") for p in feature_files), encoding="utf-8")
    if measurements:
        write_geometry_labels(dataset_dir, measurements, vocabulary, config.coding)
        write_tables(dataset_dir, measurements)
    return True
