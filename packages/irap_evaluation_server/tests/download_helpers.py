"""A dataset directory with frame files and private splits, and its build, for the tests of the
downloads."""

import json
from pathlib import Path

from irap_data.metadata import MetaFiles
from synthetic_vietnam import DATASET, write_metadata_dir

from irap_evaluation_server.config import DEFAULT_PRIVATE_SPLITS, DownloadLevel
from irap_evaluation_server.download_builds import DownloadManifest, build_download

#: Unlabeled segments of the test group, between the labeled segments of road 2.
UNLABELED_TEST_IDS = ("u2a", "u2b")


def write_json(path: Path, content) -> None:
    path.write_text(json.dumps(content), encoding="utf-8")


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_download_source_dir(parent_dir: Path) -> Path:
    """Write a dataset directory with roads 0 and 1 in train and val, road 2 and two unlabeled
    segments in test and unlabeled_test, road 3 in train, a frame file per segment, an
    frame that the metadata does not reference, and `_raw/`."""
    path = write_metadata_dir(parent_dir / DATASET)
    roads = read_json(path / MetaFiles.ROAD_ID_TO_SEGMENT_ID_SEQUENCE)
    roads["road2"] = [*roads["road2"][:5], *UNLABELED_TEST_IDS, *roads["road2"][5:]]
    write_json(path / MetaFiles.ROAD_ID_TO_SEGMENT_ID_SEQUENCE, roads)
    write_json(path / MetaFiles.SPLITS, {
        "train": roads["road0"] + roads["road3"], "val": roads["road1"],
        "test": [s for s in roads["road2"] if s not in UNLABELED_TEST_IDS],
        "unlabeled_test": list(UNLABELED_TEST_IDS)})
    paths = read_json(path / MetaFiles.SEGMENT_ID_TO_DATA_PATHS)
    paths.update({s: {"rgb": f"FRAMES/road/{s}.png"} for s in UNLABELED_TEST_IDS})
    write_json(path / MetaFiles.SEGMENT_ID_TO_DATA_PATHS, paths)
    write_json(path / "unlabeled_segment_ids.json", list(UNLABELED_TEST_IDS))
    write_json(path / "unlabeled_sequence_id_to_data.json",
               {"rec2": {"segs": list(UNLABELED_TEST_IDS), "centroid": [45.0, 18.0]}})
    for segment_id, segment_paths in paths.items():
        frame = path / segment_paths["rgb"]
        frame.parent.mkdir(parents=True, exist_ok=True)
        frame.write_bytes(f"frame {segment_id}".encode())
    (path / "FRAMES" / "road" / "repeated.png").write_bytes(b"left out")
    (path / "_raw").mkdir()
    (path / "_raw" / "coding_table.xlsx").write_bytes(b"raw")
    return path


def build_test_download(source_dir: Path, downloads_dir: Path,
                        levels: tuple[DownloadLevel, ...] = ("standard", "full")
                        ) -> DownloadManifest:
    """Build the download of a directory of `write_download_source_dir`, without logging."""
    return build_download(source_dir, downloads_dir, DATASET, DEFAULT_PRIVATE_SPLITS, levels,
                          log=lambda line: None)
