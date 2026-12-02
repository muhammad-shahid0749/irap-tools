import hashlib
import tarfile
from pathlib import Path

import pytest
from download_helpers import (
    build_test_download,
    read_json,
    write_download_source_dir,
    write_json,
)
from irap_data.metadata import MetaFiles, load_irap_metadata
from synthetic_vietnam import DATASET

from irap_evaluation_server import download_builds
from irap_evaluation_server.config import DEFAULT_PRIVATE_SPLITS
from irap_evaluation_server.download_builds import (
    BUILDING_DIR_NAME,
    FrameFile,
    compute_metadata_sha256,
    read_download_manifest,
    split_into_shards,
)


@pytest.fixture
def source_dir(tmp_path):
    return write_download_source_dir(tmp_path)


def _extract(build_dir: Path, level: str, target: Path) -> None:
    for line in (build_dir / f"SHA256SUMS-{level}").read_text(encoding="utf-8").splitlines():
        sha256, name = line.split("  ")
        assert hashlib.sha256((build_dir / name).read_bytes()).hexdigest() == sha256
        with tarfile.open(build_dir / name) as tar:
            tar.extractall(target, filter="data")


def _list_files(directory: Path) -> set[str]:
    return {p.relative_to(directory).as_posix() for p in directory.rglob("*") if p.is_file()}


def test_build_download(source_dir, tmp_path):
    downloads_dir = tmp_path / "downloads"
    manifest = build_test_download(source_dir, downloads_dir)
    build_dir = downloads_dir / DATASET
    assert read_download_manifest(build_dir) == manifest
    assert manifest.metadata_sha256 == compute_metadata_sha256(source_dir)
    assert {f.name: f.levels for f in manifest.files} == {
        "metadata-full.tar": ("full",), "metadata-standard.tar": ("standard",),
        "frames-test-001-of-001.tar": ("full",),
        "frames-train-001-of-001.tar": ("standard", "full"),
        "frames-unlabeled_test-001-of-001.tar": ("full",),
        "frames-val-001-of-001.tar": ("standard", "full"),
        "SHA256SUMS-standard": ("standard",), "SHA256SUMS-full": ("full",)}
    assert not (downloads_dir / BUILDING_DIR_NAME / DATASET).exists()

    # A full download is the dataset directory without _raw/ and the unreferenced frame file.
    full_dir = tmp_path / "full"
    _extract(build_dir, "full", full_dir)
    expected = _list_files(source_dir) - {"_raw/coding_table.xlsx", "FRAMES/road/repeated.png"}
    assert _list_files(full_dir) == expected
    assert all((full_dir / p).read_bytes() == (source_dir / p).read_bytes() for p in expected)

    # A standard download has only the public segments, and it loads.
    standard_dir = tmp_path / "standard"
    _extract(build_dir, "standard", standard_dir)
    metadata = load_irap_metadata(standard_dir)
    assert set(metadata.splits) == {"train", "val"}
    assert "road2" not in metadata.road_id_to_segment_id_sequence
    assert read_json(standard_dir / "unlabeled_segment_ids.json") == []
    assert read_json(standard_dir / "unlabeled_sequence_id_to_data.json") == {}
    private_ids = {s for split in DEFAULT_PRIVATE_SPLITS
                   for s in read_json(source_dir / MetaFiles.SPLITS)[split]}
    for name in _list_files(standard_dir):
        text = (standard_dir / name).read_text(encoding="utf-8", errors="replace")
        assert not any(f'"{s}"' in text or f"/{s}.png" in name for s in private_ids), name
        assert "road2" not in text and "rec2" not in text, name
    original = load_irap_metadata(source_dir)
    for split in ("train", "val"):
        assert metadata.splits[split] == original.splits[split]
        assert all(metadata.segment_id_to_road_data[s] == original.segment_id_to_road_data[s]
                   for s in metadata.splits[split])


def test_build_download_at_the_full_level_only(source_dir, tmp_path):
    roads = read_json(source_dir / MetaFiles.ROAD_ID_TO_SEGMENT_ID_SEQUENCE)
    splits = read_json(source_dir / MetaFiles.SPLITS)
    splits["test"].append(roads["road0"][0])  # Road 0 crosses the levels.
    splits["train"].remove(roads["road0"][0])
    write_json(source_dir / MetaFiles.SPLITS, splits)
    with pytest.raises(ValueError, match="road 'road0'.*only be offered at the full level"):
        build_test_download(source_dir, tmp_path / "downloads")
    manifest = build_test_download(source_dir, tmp_path / "downloads2", levels=("full",))
    assert {f.name for f in manifest.files} >= {"metadata-full.tar", "SHA256SUMS-full"}
    assert all(f.levels == ("full",) for f in manifest.files)


@pytest.mark.parametrize("change, message", [
    (lambda d: (d / "seg_to_res").mkdir(), r"does not know: \['seg_to_res'\]"),
    (lambda d: (d / "FRAMES" / "road" / "0000.png").unlink(), "'FRAMES/road/0000.png' is not a"),
    (lambda d: write_json(d / MetaFiles.SPLITS, {"train": ["0000"]}), "is in no split"),
    *[(lambda d, path=path: _set_frame_path(d, "0000", path), "not a plain relative path")
      for path in ["./FRAMES/road/0000.png", "FRAMES//road/0000.png", "FRAMES/road/",
                   "/FRAMES/road/0000.png", "FRAMES/../FRAMES/road/0000.png",
                   "FRAMES\\road\\0000.png", ""]],
])
def test_build_download_refuses(source_dir, tmp_path, change, message):
    change(source_dir)
    with pytest.raises(ValueError, match=message):
        build_test_download(source_dir, tmp_path / "downloads")


def _set_frame_path(dataset_dir: Path, segment_id: str, path: str) -> None:
    paths = read_json(dataset_dir / MetaFiles.SEGMENT_ID_TO_DATA_PATHS)
    paths[segment_id] = {"rgb": path}
    write_json(dataset_dir / MetaFiles.SEGMENT_ID_TO_DATA_PATHS, paths)


def test_build_download_refuses_other_levels(source_dir, tmp_path):
    with pytest.raises(ValueError, match="Expected the download levels"):
        build_test_download(source_dir, tmp_path / "downloads", levels=("standard",))


def test_build_download_replaces_a_build_and_refuses_a_running_one(source_dir, tmp_path):
    downloads_dir = tmp_path / "downloads"
    first = build_test_download(source_dir, downloads_dir)
    second = build_test_download(source_dir, downloads_dir)
    assert second.created_at >= first.created_at
    assert read_download_manifest(downloads_dir / DATASET) == second
    (downloads_dir / BUILDING_DIR_NAME / DATASET).mkdir()
    with pytest.raises(FileExistsError):
        build_test_download(source_dir, downloads_dir)


def test_a_failed_build_removes_its_files_and_keeps_the_earlier_build(source_dir, tmp_path,
                                                                     monkeypatch):
    downloads_dir = tmp_path / "downloads"
    earlier = build_test_download(source_dir, downloads_dir)

    def fail(*args, **kwargs):  # After metadata-full.tar is written.
        raise OSError("No space left on device")

    monkeypatch.setattr(download_builds, "split_into_shards", fail)
    with pytest.raises(OSError, match="No space left"):
        build_test_download(source_dir, downloads_dir)
    assert not (downloads_dir / BUILDING_DIR_NAME / DATASET).exists()
    assert read_download_manifest(downloads_dir / DATASET) == earlier
    monkeypatch.undo()
    build_test_download(source_dir, downloads_dir)  # Not refused.


def test_a_failed_replacement_restores_the_earlier_build(source_dir, tmp_path, monkeypatch):
    downloads_dir = tmp_path / "downloads"
    earlier = build_test_download(source_dir, downloads_dir)
    build_dir = downloads_dir / BUILDING_DIR_NAME / DATASET
    rename = Path.rename

    def fail_for_the_new_build(path, target):
        if path == build_dir:
            raise OSError("The move failed.")
        return rename(path, target)

    monkeypatch.setattr(Path, "rename", fail_for_the_new_build)
    with pytest.raises(OSError, match="The move failed"):
        build_test_download(source_dir, downloads_dir)
    assert read_download_manifest(downloads_dir / DATASET) == earlier
    assert not build_dir.exists()


def test_split_into_shards():
    frames = [FrameFile(path=str(i), split="train", size=size)
              for i, size in enumerate([4, 4, 3, 10, 1])]
    assert [[f.path for f in shard] for shard in split_into_shards(frames, 8)] == [
        ["0", "1"], ["2"], ["3"], ["4"]]
