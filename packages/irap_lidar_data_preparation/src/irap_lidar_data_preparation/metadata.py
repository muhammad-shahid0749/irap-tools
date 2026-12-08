"""iRAP dataset metadata of a drive survey, in the layout of iRAP-BH and iRAP-Vietnam.

`build_metadata` writes a metadata directory that `irap_data.make_irap_data` (both the irap-tools
and the vidlu `irap-data`) loads like `IRAP_BIH_METADATA`:

```
attribute_metadata.json               the vocabulary, copied from a reference release (iRAP-BH)
splits.json                           train / val / test segment IDs (spatial blocks, see `splits`)
segment_id_to_data_paths_rel.json     segment -> {'rgb': view, 'lidar': sample}, relative to the dataset dir
segment_id_to_road_data.json          segment -> location (Vietnam layout) and `required_attributes`
road_id_to_segment_id_sequence.json   session -> segment IDs in driving order (10 m steps)
road_id_to_trajectory.json            session -> panorama poses (the source of the segment geometry)
dataset_info.json                     what was built, from what, with which settings
```

The segments of the base metadata have no codes. `write_labeled_metadata` writes a copy with the
codes of merged label sources (`pseudo_labels`), e.g. `IRAP_NEWCASTLE_METADATA_merged`. Codes are
written with the type of the vocabulary file (strings in the iRAP-BH file), because the vidlu
`irap-data` compares them with the file's values as they are.

Segments that `splits` puts in the buffer around the val and test blocks are in no split, but keep
their images, so they still serve as context frames.
"""

import dataclasses as dc
import datetime
import json
import logging
import shutil
import typing as T
from pathlib import Path

import numpy as np

from . import segments as sg
from . import splits as sp
from .road_frame import RoadFrame
from .survey import DriveSession, find_drive_sessions

LOG = logging.getLogger(__name__)

ATTRIBUTE_METADATA = "attribute_metadata.json"
SPLITS = "splits.json"
DATA_PATHS = "segment_id_to_data_paths_rel.json"
ROAD_DATA = "segment_id_to_road_data.json"
SEQUENCES = "road_id_to_segment_id_sequence.json"
TRAJECTORIES = "road_id_to_trajectory.json"
DATASET_INFO = "dataset_info.json"
LABEL_CONFIDENCE = "segment_id_to_label_confidence.json"
LABEL_SOURCE = "segment_id_to_label_source.json"

#: The projected CRS of the Newcastle delivery: GDA2020 / MGA zone 56.
DEFAULT_CRS = "EPSG:7856"


@dc.dataclass(frozen=True)
class ViewConfig:
    """The perspective view rendered for each segment (`views.render_views`).

    The default 4:3 aspect is that of iRAP-BH frames (384 x 288), so that the training transforms
    (resize to cover, crop) treat both datasets alike. `mirror` makes the left-hand traffic look
    like the right-hand traffic of iRAP-BH and iRAP-Vietnam, so that models trained there keep the
    meaning of driver side and passenger side.
    """

    size: tuple[int, int] = (1024, 768)
    horizontal_fov_deg: float = 90.0
    pitch_deg: float = 0.0
    mirror: bool = True


def _write_json(path: Path, value: T.Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")


def read_json(path: Path) -> T.Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def view_relative_path(segment: sg.SegmentDefinition) -> str:
    return f"views/{segment.session_name}/{segment.segment_id}.jpg"


def lidar_relative_path(segment_id: str, session_name: str) -> str:
    return f"lidar/{session_name}/{segment_id}.npz"


def _make_to_lonlat_f(crs: str):
    try:
        from pyproj import Transformer
    except ImportError:
        LOG.warning("pyproj is not installed: segments get no lat / lon.")
        return None
    transformer = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    return lambda x, y: transformer.transform(x, y)


def build_metadata(
    mls_dir: Path,
    reference_metadata_dir: Path,
    metadata_dir: Path,
    *,
    session_names: T.Collection[str] | None = None,
    crs: str = DEFAULT_CRS,
    traffic_side: str = "left",
    view: ViewConfig = ViewConfig(),
    split: sp.SplitConfig = sp.SplitConfig(),
    dataset_name: str = "IRAP_NEWCASTLE",
) -> dict:
    """Writes the base metadata of the sessions under `mls_dir` (folders or `images.zip`).

    Args:
        reference_metadata_dir: Its `attribute_metadata.json` is the vocabulary.
        session_names: Only these sessions (default: all).

    Returns:
        The content of `dataset_info.json`.

    Raises:
        ValueError: If no session is found.
    """
    sessions = [s for s in find_drive_sessions(mls_dir) if session_names is None or s.name in session_names]
    if not sessions:
        raise ValueError(f"No drive session under {mls_dir}.")
    to_lonlat = _make_to_lonlat_f(crs)
    metadata_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(Path(reference_metadata_dir) / ATTRIBUTE_METADATA, metadata_dir / ATTRIBUTE_METADATA)

    data_paths, road_data, sequences, trajectories = {}, {}, {}, {}
    ids, edges, centres = [], [], []
    for session in sessions:
        frame = sg.make_road_frame(session)
        session_segments = sg.compute_session_segments(session, frame)
        poses = session.poses
        trajectories[session.name] = dict(
            edge_id=session.edge_id, direction=session.direction, start_km=session.start_km,
            end_km=session.end_km, length_m=round(frame.length_m, 3),
            image_names=list(poses.image_names), xyz=np.round(poses.xyz, 4).tolist(),
            heading_deg=np.round(poses.heading_deg, 5).tolist(), pitch_deg=np.round(poses.pitch_deg, 5).tolist(),
            roll_deg=np.round(poses.roll_deg, 5).tolist(), laz_names=list(session.laz_names))
        sequences[session.name] = [seg.segment_id for seg in session_segments]
        for seg in session_segments:
            centre_s = 0.5 * (seg.station_start_m + seg.station_end_m)
            x, y = frame.to_xy(np.array([centre_s]), np.array([0.0]))[0]
            lon, lat = to_lonlat(x, y) if to_lonlat else (None, None)
            data_paths[seg.segment_id] = {"rgb": view_relative_path(seg),
                                          "lidar": lidar_relative_path(seg.segment_id, seg.session_name)}
            road_data[seg.segment_id] = dict(
                section=session.name, edge_id=session.edge_id, direction=session.direction,
                distance_km=round(session.start_km + seg.station_start_m / 1000, 5),
                length_km=round((seg.station_end_m - seg.station_start_m) / 1000, 5),
                lat=lat, lon=lon, x=round(float(x), 3), y=round(float(y), 3),
                station_m=[seg.station_start_m, seg.station_end_m],
                heading_deg=round(float(frame.get_heading_deg(np.array([centre_s]))[0] % 360), 2),
                panorama_index=seg.panorama_index, panorama=session.poses.image_names[seg.panorama_index],
                required_attributes={})
            ids.append(seg.segment_id)
            edges.append(session.edge_id)
            centres.append((x, y))

    split_ids = sp.compute_spatial_splits(ids, edges, np.array(centres), split)
    splits = {name: split_ids[name] for name in sp.SPLIT_NAMES}
    _write_json(metadata_dir / SPLITS, splits)
    _write_json(metadata_dir / DATA_PATHS, data_paths)
    _write_json(metadata_dir / ROAD_DATA, road_data)
    _write_json(metadata_dir / SEQUENCES, sequences)
    _write_json(metadata_dir / TRAJECTORIES, trajectories)
    info = dict(
        name=dataset_name, created=datetime.date.today().isoformat(), crs=crs, heights="AHD (AUSGeoid2020)",
        traffic_side=traffic_side, segment_length_m=sg.SEGMENT_LENGTH_M,
        num_sessions=len(sessions), num_edges=len(set(edges)), num_segments=len(ids),
        num_segments_per_split={k: len(v) for k, v in split_ids.items()},
        view=dc.asdict(view), split=dc.asdict(split), labels="none",
        vocabulary_source=str(Path(reference_metadata_dir) / ATTRIBUTE_METADATA),
        mls_dir=str(mls_dir))
    _write_json(metadata_dir / DATASET_INFO, info)
    return info


# Vocabulary and labeled copies ####################################################################

def load_vocabulary(metadata_dir: Path) -> tuple[list[str], dict[str, dict[str, T.Any]]]:
    """Attributes in canonical order and attribute -> value -> code as stored (str or int)."""
    meta = read_json(Path(metadata_dir) / ATTRIBUTE_METADATA)
    order = meta["attribute_to_idx"]
    return sorted(order, key=order.__getitem__), meta["attribute_value_to_irap_number"]


def get_attribute_codes(metadata_dir: Path) -> dict[str, list[int]]:
    """Attribute -> iRAP codes of its classes as ints, in class order."""
    attributes, value_to_code = load_vocabulary(metadata_dir)
    return {a: [int(c) for c in value_to_code[a].values()] for a in attributes}


def format_code_like_vocabulary(code: int, attribute: str, value_to_code: T.Mapping[str, T.Mapping[str, T.Any]]):
    """`code` with the type of the attribute's codes in the vocabulary file (str for iRAP-BH)."""
    stored = next(iter(value_to_code[attribute].values()))
    return str(code) if isinstance(stored, str) else int(code)


def write_labeled_metadata(base_metadata_dir: Path, out_metadata_dir: Path, labels, *, description: str) -> None:
    """Copies the base metadata to `out_metadata_dir` with the codes of `labels`.

    Args:
        labels: Segment ID -> attribute -> `pseudo_labels.MergedLabel` (or anything with `code`,
            `confidence` and `source`).
        description: Stored as `labels` in `dataset_info.json`.

    Raises:
        ValueError: If `out_metadata_dir` is the base directory.
    """
    base, out = Path(base_metadata_dir), Path(out_metadata_dir)
    if base.resolve() == out.resolve():
        raise ValueError("The labeled metadata must go to another directory than the base metadata.")
    out.mkdir(parents=True, exist_ok=True)
    for name in (ATTRIBUTE_METADATA, SPLITS, DATA_PATHS, SEQUENCES, TRAJECTORIES):
        shutil.copyfile(base / name, out / name)
    _, value_to_code = load_vocabulary(base)
    road_data = read_json(base / ROAD_DATA)
    for sid, data in road_data.items():
        data["required_attributes"] = {a: format_code_like_vocabulary(lab.code, a, value_to_code)
                                       for a, lab in labels.get(sid, {}).items()}
    _write_json(out / ROAD_DATA, road_data)
    _write_json(out / LABEL_CONFIDENCE, {s: {a: round(lab.confidence, 4) for a, lab in by.items()}
                                         for s, by in labels.items()})
    _write_json(out / LABEL_SOURCE, {s: {a: lab.source for a, lab in by.items()} for s, by in labels.items()})
    info = read_json(base / DATASET_INFO)
    info.update(labels=description, created=datetime.date.today().isoformat(),
                num_labels=sum(len(v) for v in labels.values()))
    _write_json(out / DATASET_INFO, info)


def load_session_trajectories(metadata_dir: Path) -> dict[str, dict]:
    return read_json(Path(metadata_dir) / TRAJECTORIES)


def load_segment_definitions(metadata_dir: Path) -> dict[str, list[sg.SegmentDefinition]]:
    """Session -> its segments in driving order, as the metadata defines them (the single source of
    the segment geometry for the LiDAR samples, the views and the review tool)."""
    road_data = read_json(Path(metadata_dir) / ROAD_DATA)
    out = {}
    for session, ids in read_json(Path(metadata_dir) / SEQUENCES).items():
        out[session] = [sg.SegmentDefinition(sid, session, k, *map(float, road_data[sid]["station_m"]),
                                             int(road_data[sid]["panorama_index"])) for k, sid in enumerate(ids)]
    return out


def make_road_frame_from_trajectory(trajectory: T.Mapping) -> RoadFrame:
    """The road frame of a session from `road_id_to_trajectory.json` (equal to the one built from
    the shapefile up to the rounding of the stored poses, 0.1 mm)."""
    return RoadFrame.from_poses(np.asarray(trajectory["xyz"], dtype=np.float64),
                                np.asarray(trajectory["heading_deg"], dtype=np.float64))


def find_sessions_of_metadata(mls_dir: Path, metadata_dir: Path) -> list[DriveSession]:
    """The sessions of `mls_dir` that the metadata holds, in the metadata's order.

    Raises:
        ValueError: If a session of the metadata is not under `mls_dir`.
    """
    wanted = list(read_json(Path(metadata_dir) / SEQUENCES))
    found = {s.name: s for s in find_drive_sessions(mls_dir)}
    missing = [n for n in wanted if n not in found]
    if missing:
        raise ValueError(f"{len(missing)} sessions of the metadata are not under {mls_dir}, e.g. {missing[:3]}.")
    return [found[n] for n in wanted]
