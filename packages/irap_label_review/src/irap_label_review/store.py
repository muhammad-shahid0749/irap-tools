"""The data of the review tool: segments, proposed labels, verified labels and measured distances.

Verified labels are written as a label source, `<dataset_dir>/label_sources/verified.json`
(confidence 1), so that `irap-lidar-data labels --sources verified ...` and the evaluation of the
models read them directly. Measured distances go to `<dataset_dir>/review/verified_distances.json`,
and every save is appended to `<dataset_dir>/review/review_log.jsonl`.
"""

import dataclasses as dc
import datetime
import json
import threading
import typing as T
from pathlib import Path

import numpy as np
from irap_lidar_data_preparation import distances as dist
from irap_lidar_data_preparation import metadata as md
from irap_lidar_data_preparation import pseudo_labels

VERIFIED_SOURCE = pseudo_labels.VERIFIED_SOURCE
#: Height of the panorama camera above the road (checked against the ALS ground, 2.48-2.50 m).
CAMERA_HEIGHT_M = 2.49


def fix_mojibake(text: str) -> str:
    """Value names of the iRAP-BH vocabulary hold UTF-8 read as Windows-1250 (`â‰Ą` for `≥`).
    Returns the repaired text, or the text as it is if it does not round-trip."""
    try:
        return text.encode("cp1250").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return text


def _now() -> str:
    return datetime.datetime.now().isoformat(timespec="seconds")


@dc.dataclass(frozen=True)
class ReviewConfig:
    """Attributes:
        dataset_dir: Views, LiDAR samples, label sources (`IRAP_NEWCASTLE`).
        metadata_dir: The base metadata (`IRAP_NEWCASTLE_METADATA`).
        proposal_metadata_dir: A labeled metadata copy whose codes are proposed (e.g.
            `IRAP_NEWCASTLE_METADATA_merged`), or None to propose nothing.
        source_names: Label sources shown next to the proposal (`label_sources/<name>.json`).
        reviewer: Stored with every save.
    """

    dataset_dir: Path
    metadata_dir: Path
    proposal_metadata_dir: Path | None = None
    source_names: tuple[str, ...] = ()
    reviewer: str = "reviewer"


class ReviewStore:
    def __init__(self, config: ReviewConfig):
        self.config = config
        self._lock = threading.Lock()
        self._frames = {}
        d, m = Path(config.dataset_dir), Path(config.metadata_dir)
        self.attributes, value_to_code = md.load_vocabulary(m)
        self.attribute_values = {a: [dict(code=int(c), name=fix_mojibake(v)) for v, c in value_to_code[a].items()]
                                 for a in self.attributes}
        self.info = md.read_json(m / md.DATASET_INFO)
        self.sequences: dict[str, list[str]] = md.read_json(m / md.SEQUENCES)
        self.road_data = md.read_json(m / md.ROAD_DATA)
        self.data_paths = md.read_json(m / md.DATA_PATHS)
        self.trajectories = md.load_session_trajectories(m)
        self.segment_to_session = {sid: s for s, ids in self.sequences.items() for sid in ids}
        self.proposals = self._load_proposals(config.proposal_metadata_dir)
        self.sources = {name: pseudo_labels.load_label_source(d / "label_sources" / f"{name}.json")
                        for name in config.source_names if (d / "label_sources" / f"{name}.json").exists()}
        meas_path = d / "segment_id_to_measurements.json"
        self.measurements = md.read_json(meas_path) if meas_path.exists() else {}
        self.verified_path = d / "label_sources" / f"{VERIFIED_SOURCE}.json"
        self.verified = pseudo_labels.load_label_source(self.verified_path) if self.verified_path.exists() else {}
        self.distances_path = d / "review" / "verified_distances.json"
        self.verified_distances = md.read_json(self.distances_path) if self.distances_path.exists() else {}
        self.log_path = d / "review" / "review_log.jsonl"
        passenger = self.info.get("traffic_side", "left")
        self.role_to_side = {"passenger": passenger, "driver": "right" if passenger == "left" else "left"}

    @staticmethod
    def _load_proposals(metadata_dir: Path | None) -> dict[str, dict[str, dict]]:
        if metadata_dir is None:
            return {}
        metadata_dir = Path(metadata_dir)
        road_data = md.read_json(metadata_dir / md.ROAD_DATA)
        conf_path, source_path = metadata_dir / md.LABEL_CONFIDENCE, metadata_dir / md.LABEL_SOURCE
        confidence = md.read_json(conf_path) if conf_path.exists() else {}
        source = md.read_json(source_path) if source_path.exists() else {}
        return {sid: {a: dict(code=int(c), confidence=confidence.get(sid, {}).get(a), source=source.get(sid, {}).get(a))
                      for a, c in data.get("required_attributes", {}).items() if c is not None}
                for sid, data in road_data.items()}

    def get_frame(self, session: str):
        if session not in self._frames:
            self._frames[session] = md.make_road_frame_from_trajectory(self.trajectories[session])
        return self._frames[session]

    # Reading ######################################################################################

    def list_sessions(self) -> list[dict]:
        out = []
        for name, ids in self.sequences.items():
            t = self.trajectories[name]
            out.append(dict(name=name, edge_id=t["edge_id"], direction=t["direction"], num_segments=len(ids),
                            num_verified_labels=sum(1 for s in ids if self.verified.get(s)),
                            num_verified_distances=sum(1 for s in ids if self.verified_distances.get(s))))
        return out

    def list_session_segments(self, session: str) -> list[dict]:
        return [dict(segment_id=sid, index=k, chainage_km=self.road_data[sid]["distance_km"],
                     view=self.data_paths[sid]["rgb"],
                     has_view=(Path(self.config.dataset_dir) / self.data_paths[sid]["rgb"]).is_file(),
                     num_verified_labels=len(self.verified.get(sid, {})),
                     num_verified_distances=len(self.verified_distances.get(sid, {})))
                for k, sid in enumerate(self.sequences[session])]

    def get_segment(self, sid: str) -> dict:
        """Everything the review page shows of a segment.

        Raises:
            KeyError: For an unknown segment.
        """
        session = self.segment_to_session[sid]
        ids = self.sequences[session]
        k = ids.index(sid)
        road = self.road_data[sid]
        labels = {}
        for a in self.attributes:
            labels[a] = dict(proposal=self.proposals.get(sid, {}).get(a),
                             sources={n: list(src[sid][a]) for n, src in self.sources.items() if a in src.get(sid, {})},
                             verified=self.verified.get(sid, {}).get(a, (None,))[0])
        return dict(segment_id=sid, session=session, index=k, num_segments=len(ids),
                    previous_id=ids[k - 1] if k > 0 else None, next_id=ids[k + 1] if k + 1 < len(ids) else None,
                    context_views=[self.data_paths[i]["rgb"] for i in ids[max(0, k - 2):k + 3]],
                    chainage_km=road["distance_km"], lat=road.get("lat"), lon=road.get("lon"),
                    station_m=road["station_m"], view=self.data_paths[sid]["rgb"], labels=labels,
                    measurements=self.measurements.get(sid),
                    distance_proposals=self.get_distance_proposals(sid),
                    verified_distances=self.verified_distances.get(sid, {}),
                    camera=self.get_camera(sid))

    def _road_point(self, session: str, station_m: float, offset_m: float) -> list[float]:
        frame = self.get_frame(session)
        xy = frame.to_xy(np.array([station_m]), np.array([offset_m]))[0]
        z = float(np.interp(station_m, frame.stations_m, frame.camera_z)) - CAMERA_HEIGHT_M
        return [round(float(xy[0]), 3), round(float(xy[1]), 3), round(z, 3)]

    def get_camera(self, sid: str) -> dict:
        """A Potree camera: above and behind the segment start, looking at its centre."""
        session = self.segment_to_session[sid]
        s0, s1 = self.road_data[sid]["station_m"]
        target = self._road_point(session, 0.5 * (s0 + s1), 0.0)
        eye = self._road_point(session, s0 - 12.0, 0.0)
        eye[2] += 9.0
        return dict(position=eye, target=target)

    def get_distance_proposals(self, sid: str) -> list[dict]:
        """Two-point proposals from the geometric measurements, to be checked and moved."""
        m = self.measurements.get(sid)
        if not m:
            return []
        session = self.segment_to_session[sid]
        s = 0.5 * sum(m["station_range_m"])
        out = []

        def add(name, t0, t1):
            if t0 is None or t1 is None:
                return
            out.append(dict(name=name, points=[self._road_point(session, s, t0), self._road_point(session, s, t1)],
                            value_m=round(abs(t1 - t0), 3)))

        add("carriageway_width_m", m["right"]["edge_offset_m"], m["left"]["edge_offset_m"])
        for role, side_name in self.role_to_side.items():
            side = m[side_name]
            sign = 1.0 if side_name == "left" else -1.0
            edge = side["edge_offset_m"]
            ref = side["edge_line_offset_m"] if side["edge_line_offset_m"] is not None else edge
            hazard = side["hazard_distance_m"]
            if isinstance(hazard, (int, float)) and ref is not None:
                add(f"hazard_distance_{role}_m", ref, ref + sign * hazard)
            if side["has_sidewalk"] and edge is not None and side["sidewalk_offset_from_edge_m"] is not None:
                add(f"sidewalk_offset_{role}_m", edge, edge + sign * side["sidewalk_offset_from_edge_m"])
            if side["edge_line_offset_m"] is not None and edge is not None:
                add(f"paved_shoulder_{role}_m", side["edge_line_offset_m"], edge)
        return out

    # Writing ######################################################################################

    def _log(self, action: str, sid: str, payload: dict) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(dict(time=_now(), reviewer=self.config.reviewer, action=action,
                                    segment_id=sid, **payload), ensure_ascii=False) + "\n")

    def save_labels(self, sid: str, codes: T.Mapping[str, int | None]) -> dict:
        """Sets the verified labels of a segment: a code verifies it, None removes the label.

        Raises:
            KeyError: For an unknown segment or attribute. ValueError: For a code that is not a
                class of its attribute.
        """
        if sid not in self.segment_to_session:
            raise KeyError(sid)
        with self._lock:
            labels = dict(self.verified.get(sid, {}))
            for attr, code in codes.items():
                if attr not in self.attribute_values:
                    raise KeyError(f"Unknown attribute {attr!r}.")
                if code is None:
                    labels.pop(attr, None)
                    continue
                if int(code) not in [v["code"] for v in self.attribute_values[attr]]:
                    raise ValueError(f"{code} is not a class of {attr!r}.")
                labels[attr] = (int(code), 1.0)
            if labels:
                self.verified[sid] = labels
            else:
                self.verified.pop(sid, None)
            pseudo_labels.write_label_source(self.verified_path, self.verified)
            self._log("labels", sid, dict(codes=dict(codes)))
            return {a: c for a, (c, _) in labels.items()}

    def save_distance(self, sid: str, name: str, points_xyz: T.Sequence[T.Sequence[float]]) -> dict:
        """Stores a two-point measurement and returns its values (`distances.compute_measured_value`)."""
        session = self.segment_to_session[sid]
        value = dist.compute_measured_value(self.get_frame(session), name, np.asarray(points_xyz))
        record = dict(value, points=[[round(float(c), 3) for c in p] for p in points_xyz],
                      reviewer=self.config.reviewer, time=_now())
        with self._lock:
            self.verified_distances.setdefault(sid, {})[name] = record
            self._write_distances()
            self._log("distance", sid, dict(name=name, value_m=record["value_m"]))
        return record

    def delete_distance(self, sid: str, name: str) -> None:
        with self._lock:
            self.verified_distances.get(sid, {}).pop(name, None)
            if sid in self.verified_distances and not self.verified_distances[sid]:
                del self.verified_distances[sid]
            self._write_distances()
            self._log("delete_distance", sid, dict(name=name))

    def _write_distances(self) -> None:
        self.distances_path.parent.mkdir(parents=True, exist_ok=True)
        self.distances_path.write_text(json.dumps(self.verified_distances, indent=1), encoding="utf-8")
