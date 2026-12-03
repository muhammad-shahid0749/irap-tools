"""The builds of the dataset downloads: the frames and the metadata of a dataset directory as
`.tar` files, with a manifest and checksums, which Caddy serves.

A build of a dataset is the directory `<downloads_dir>/<dataset>/` with:

- `manifest.json`: `DownloadManifest`.
- `metadata-full.tar`: the metadata files as they are.
- `metadata-standard.tar`: the metadata files without the segments of the private splits, and
  without the roads and recordings that have no other segments.
- `frames-<split>-<i>-of-<n>.tar`: the frames of a split that the metadata references, about
  `SHARD_SIZE_BYTES` each.
- `SHA256SUMS-<level>`: the files of a download of that level (`DownloadLevel`).

A standard download is `metadata-standard.tar` and the frames of the public splits, and a full
download `metadata-full.tar` and all frames. Extracting the files of one level into one
directory gives the dataset directory without `_raw/`, `_work/` and the frames that the metadata
does not reference, e.g. repeated images that the data preparation left out.
A build is written into `<downloads_dir>/.building/` and moved into place when it is complete.
"""

import dataclasses as dc
import hashlib
import io
import itertools
import json
import os
import shutil
import tarfile
import typing as T
from datetime import datetime
from pathlib import Path, PurePosixPath

from irap_data.metadata import NO_DATA_PATH, MetaFiles

from .config import DOWNLOAD_LEVELS, DownloadLevel, check_download_levels
from .database import get_utc_now

#: The metadata files of a dataset directory that a build knows and ships, those that exist.
#: Filters the content of a metadata file for a standard download, given the segments of the
#: public splits and the private splits.
_MetadataFilter = T.Callable[[T.Any, T.Container[str], T.Container[str]], T.Any]


def _keep_content(content: T.Any, public_segment_ids: T.Container[str],
                  private_splits: T.Container[str]) -> T.Any:
    return content


def _remove_private_splits(splits: dict[str, list[str]], public_segment_ids: T.Container[str],
                           private_splits: T.Container[str]) -> dict[str, list[str]]:
    return {split: ids for split, ids in splits.items() if split not in private_splits}


def _keep_public_keys(segment_id_to_value: dict[str, T.Any],
                      public_segment_ids: T.Container[str],
                      private_splits: T.Container[str]) -> dict[str, T.Any]:
    return {s: value for s, value in segment_id_to_value.items() if s in public_segment_ids}


def _keep_public_items(segment_ids: list[str], public_segment_ids: T.Container[str],
                       private_splits: T.Container[str]) -> list[str]:
    return [s for s in segment_ids if s in public_segment_ids]


def _keep_public_sequences(road_to_segment_ids: dict[str, list[str]],
                           public_segment_ids: T.Container[str],
                           private_splits: T.Container[str]) -> dict[str, list[str]]:
    """Keep the public segments of each road, and the roads that have any."""
    return {road: kept for road, ids in road_to_segment_ids.items()
            if (kept := [s for s in ids if s in public_segment_ids])}


def _keep_public_recordings(recording_to_data: dict[str, dict[str, T.Any]],
                            public_segment_ids: T.Container[str],
                            private_splits: T.Container[str]) -> dict[str, dict[str, T.Any]]:
    """Keep the public segments (`segs`) of each recording, and the recordings that have any."""
    return {recording: {**data, "segs": kept} for recording, data in recording_to_data.items()
            if (kept := [s for s in data["segs"] if s in public_segment_ids])}


#: The metadata files that a build knows and ships, those that exist, each with its filter for a
#: standard download. A new metadata file needs an entry, or a build refuses the dataset
#: directory (`plan_download_build`).
_METADATA_FILE_FILTERS: dict[str, _MetadataFilter] = {
    MetaFiles.ATTRIBUTE_METADATA: _keep_content,
    MetaFiles.SPLITS: _remove_private_splits,
    MetaFiles.SEGMENT_ID_TO_DATA_PATHS: _keep_public_keys,
    MetaFiles.SEGMENT_ID_TO_ROAD_DATA: _keep_public_keys,
    MetaFiles.ROAD_ID_TO_SEGMENT_ID_SEQUENCE: _keep_public_sequences,
    MetaFiles.UNLABELED_SEGMENT_ID_TO_LOCATION: _keep_public_keys,
    "unlabeled_segment_ids.json": _keep_public_items,
    "unlabeled_sequence_id_to_data.json": _keep_public_recordings,
    "unlabeled_unlocated_segment_ids.json": _keep_public_items,
}
METADATA_FILE_NAMES = tuple(_METADATA_FILE_FILTERS)
#: The top-level entries of a dataset directory that are not shipped: the inputs and the
#: intermediate files of the data preparation.
UNSHIPPED_ENTRY_NAMES = ("_raw", "_work")
MANIFEST_FILE_NAME = "manifest.json"
BUILDING_DIR_NAME = ".building"
MANIFEST_FORMAT_VERSION = 1
SHARD_SIZE_BYTES = 32 * 2**30
_COPY_BUFFER_SIZE = 8 * 2**20


@dc.dataclass(frozen=True)
class DownloadFile:
    """A file of a build.

    Attributes:
        name: The file name in the build directory.
        levels: The download levels that include the file.
        splits: The splits whose frames the file holds, or () for the other files.
    """

    name: str
    levels: tuple[DownloadLevel, ...]
    size: int
    sha256: str
    splits: tuple[str, ...] = ()


@dc.dataclass(frozen=True)
class DownloadManifest:
    """The contents of a build and what it was built from.

    Attributes:
        private_splits: Of the dataset when it was built (`datasets.resolve_private_splits`).
        levels: The levels that the build offers (`config.DatasetConfig.download_levels`).
        metadata_sha256: Metadata file name -> the SHA-256 of the file in the dataset directory
            that the build was made from (`compute_metadata_sha256`).
    """

    dataset: str
    created_at: datetime
    private_splits: tuple[str, ...]
    levels: tuple[DownloadLevel, ...]
    metadata_sha256: T.Mapping[str, str]
    files: tuple[DownloadFile, ...]

    def to_json_dict(self) -> dict[str, T.Any]:
        return {"format_version": MANIFEST_FORMAT_VERSION, "dataset": self.dataset,
                "created_at": self.created_at.isoformat(),
                "private_splits": list(self.private_splits), "levels": list(self.levels),
                "metadata_sha256": dict(self.metadata_sha256),
                "files": [{"name": f.name, "levels": list(f.levels), "size": f.size,
                           "sha256": f.sha256, "splits": list(f.splits)} for f in self.files]}

    @classmethod
    def from_json_dict(cls, data: T.Any) -> T.Self:
        """
        Raises:
            ValueError: If the format version is unknown, or a field is missing or has the wrong
                type or an unknown level.
        """
        try:
            if data.get("format_version") != MANIFEST_FORMAT_VERSION:
                raise ValueError(f"Unknown manifest format version"
                                 f" {data.get('format_version')!r}.")
            metadata_sha256 = data["metadata_sha256"]
            if not all(isinstance(v, str) for v in [*metadata_sha256, *metadata_sha256.values()]):
                raise ValueError("The metadata SHA-256s must be strings.")
            return cls(dataset=_to_str(data["dataset"]),
                       created_at=datetime.fromisoformat(data["created_at"]),
                       private_splits=_to_strs(data["private_splits"]),
                       levels=check_download_levels(_to_strs(data["levels"])),
                       metadata_sha256=dict(metadata_sha256),
                       files=tuple(_to_download_file(f) for f in data["files"]))
        except (KeyError, TypeError, AttributeError) as e:
            raise ValueError(f"The manifest is malformed: {e!r}.") from None


def _to_str(value: T.Any) -> str:
    if not isinstance(value, str):
        raise ValueError(f"Expected a string, got {value!r}.")
    return value


def _to_strs(value: T.Any) -> tuple[str, ...]:
    if not isinstance(value, list):
        raise ValueError(f"Expected a list of strings, got {value!r}.")
    return tuple(_to_str(v) for v in value)


def _to_download_file(data: T.Any) -> DownloadFile:
    levels = _to_strs(data["levels"])
    if not levels or any(level not in DOWNLOAD_LEVELS for level in levels):
        raise ValueError(f"Unknown download levels {list(levels)} of a file.")
    size = data["size"]
    if not isinstance(size, int) or isinstance(size, bool) or size < 0:
        raise ValueError(f"Expected a file size, got {size!r}.")
    return DownloadFile(name=_to_str(data["name"]),
                        levels=T.cast(tuple[DownloadLevel, ...], levels), size=size,
                        sha256=_to_str(data["sha256"]), splits=_to_strs(data["splits"]))


def read_download_manifest(build_dir: Path) -> DownloadManifest:
    """
    Raises:
        FileNotFoundError: If the build has no manifest.
        ValueError: See `DownloadManifest.from_json_dict`.
    """
    return DownloadManifest.from_json_dict(
        json.loads((build_dir / MANIFEST_FILE_NAME).read_text(encoding="utf-8")))


def _read_metadata_files(dataset_dir: Path) -> dict[str, bytes]:
    """Return the content of each metadata file of `METADATA_FILE_NAMES` that exists in a dataset
    directory, by name."""
    return {name: path.read_bytes() for name in METADATA_FILE_NAMES
            if (path := dataset_dir / name).is_file()}


def _hash_contents(name_to_content: T.Mapping[str, bytes]) -> dict[str, str]:
    return {name: hashlib.sha256(content).hexdigest()
            for name, content in name_to_content.items()}


def format_size(num_bytes: int) -> str:
    """Format an amount of data with a binary prefix, e.g. '32.0 GiB'."""
    for unit, factor in (("GiB", 2**30), ("MiB", 2**20), ("KiB", 2**10)):
        if num_bytes >= factor:
            return f"{num_bytes / factor:.1f} {unit}"
    return f"{num_bytes} B"


def compute_metadata_sha256(dataset_dir: Path) -> dict[str, str]:
    """Return the SHA-256 of each metadata file of `METADATA_FILE_NAMES` that exists in a dataset
    directory, by name."""
    return _hash_contents(_read_metadata_files(dataset_dir))


# Planning #########################################################################################

@dc.dataclass(frozen=True)
class FrameFile:
    """
    Attributes:
        path: The POSIX path relative to the dataset directory, as in the metadata.
        split: The split of the segment that references the frame.
    """

    path: str
    split: str
    size: int


@dc.dataclass(frozen=True)
class DownloadPlan:
    """What a build of a dataset directory contains (`plan_download_build`).

    Attributes:
        metadata_files: Metadata file name -> its bytes, of the files that exist.
        metadata: Metadata file name -> the parsed `metadata_files[name]`.
        frames: Sorted by split and path.
        public_segment_ids: The segments of the public splits.
    """

    metadata_files: T.Mapping[str, bytes]
    metadata: T.Mapping[str, T.Any]
    frames: tuple[FrameFile, ...]
    public_segment_ids: frozenset[str]


def _check_relative_path(path: str) -> None:
    """Check that a frame path is relative and normalized, e.g. without './' or '//', so that it
    is the name of its archive member as it is."""
    pure_path = PurePosixPath(path)
    if (str(pure_path) != path or pure_path.is_absolute() or "\\" in path
            or ".." in pure_path.parts or path == "."):
        raise ValueError(f"The frame path {path!r} is not a plain relative path.")


def plan_download_build(dataset_dir: Path, private_splits: T.Collection[str],
                        levels: T.Collection[DownloadLevel]) -> DownloadPlan:
    """Plan a build of a dataset directory: read its metadata, and assign each frame that the
    metadata references to the split of its segment.

    Args:
        private_splits: `datasets.DatasetContext.private_splits`.
        levels: `config.DatasetConfig.download_levels`.

    Raises:
        ValueError: If
            - the directory has a top-level entry that is not a known metadata file, a directory
              of referenced frames or one of `UNSHIPPED_ENTRY_NAMES`, so that a file with labels
              is not shipped by mistake;
            - a segment with a frame is in no split, a frame belongs to segments of a private and
              a public split, or a referenced frame is not a file in the directory;
            - with the standard level, a road has segments of a private and a public split, or of
              no split, since the standard metadata would cut it.
    """
    metadata_files = _read_metadata_files(dataset_dir)
    metadata = {name: json.loads(content.decode("utf-8"))
                for name, content in metadata_files.items()}
    splits: dict[str, list[str]] = metadata[MetaFiles.SPLITS]
    segment_id_to_split = {s: split for split, segment_ids in splits.items() for s in segment_ids}
    public_segment_ids = frozenset(s for s, split in segment_id_to_split.items()
                                   if split not in private_splits)

    path_to_splits: dict[str, set[str]] = {}
    for segment_id, paths in metadata[MetaFiles.SEGMENT_ID_TO_DATA_PATHS].items():
        path = paths.get("rgb")
        if path in (None, NO_DATA_PATH):
            continue
        if segment_id not in segment_id_to_split:
            raise ValueError(f"The segment {segment_id!r} has a frame but is in no split.")
        _check_relative_path(path)
        path_to_splits.setdefault(path, set()).add(segment_id_to_split[segment_id])
    for path, path_splits in path_to_splits.items():
        if len({s in private_splits for s in path_splits}) > 1:
            raise ValueError(f"The frame {path!r} belongs to segments of the splits"
                             f" {sorted(path_splits)}, of which some are private.")

    frame_dir_names = {PurePosixPath(p).parts[0] for p in path_to_splits}
    allowed = set(metadata) | frame_dir_names | set(UNSHIPPED_ENTRY_NAMES)
    if unknown := sorted(e.name for e in dataset_dir.iterdir() if e.name not in allowed):
        raise ValueError(f"{dataset_dir} has entries that a build does not know: {unknown}."
                         f" Move them away, or add them to METADATA_FILE_NAMES or"
                         f" UNSHIPPED_ENTRY_NAMES.")

    resolved_dir = dataset_dir.resolve()
    frames = []
    for path, path_splits in path_to_splits.items():
        file_path = dataset_dir / path
        if not file_path.is_file() or not file_path.resolve().is_relative_to(resolved_dir):
            raise ValueError(f"The frame {path!r} is not a file in {dataset_dir}.")
        frames.append(FrameFile(path=path, split=min(path_splits),
                                size=file_path.stat().st_size))
    frames.sort(key=lambda f: (f.split, f.path))

    if "standard" in levels:
        for road_id, segment_ids in metadata.get(MetaFiles.ROAD_ID_TO_SEGMENT_ID_SEQUENCE,
                                                 {}).items():
            if len({s in public_segment_ids for s in segment_ids}) > 1:
                raise ValueError(f"The road {road_id!r} has segments of public splits and of"
                                 f" private splits or no split, so the dataset can only be"
                                 f" offered at the full level.")
    return DownloadPlan(metadata_files=metadata_files, metadata=metadata, frames=tuple(frames),
                        public_segment_ids=public_segment_ids)


def filter_standard_metadata(name: str, content: T.Any, public_segment_ids: T.Container[str],
                             private_splits: T.Container[str]) -> T.Any:
    """Return the content of a metadata file of a standard download: only the segments of the
    public splits, without the private splits in `splits.json` and without the roads and
    recordings that have no other segments, so that their names and locations are not shipped.

    Args:
        name: One of `METADATA_FILE_NAMES`.
    """
    return _METADATA_FILE_FILTERS[name](content, public_segment_ids, private_splits)


def split_into_shards(frames: T.Sequence[FrameFile],
                      shard_size_bytes: int = SHARD_SIZE_BYTES) -> list[list[FrameFile]]:
    """Split the frames of one split into consecutive shards of at most `shard_size_bytes`, or of
    one frame that is larger."""
    shards: list[list[FrameFile]] = []
    size = 0
    for frame in frames:
        if not shards or size + frame.size > shard_size_bytes:
            shards.append([])
            size = 0
        shards[-1].append(frame)
        size += frame.size
    return shards


# Writing ##########################################################################################

class _HashingWriter:
    """A binary file that hashes what is written to it."""

    def __init__(self, file: T.BinaryIO):
        self._file = file
        self.sha256 = hashlib.sha256()
        self.size = 0

    def write(self, data: bytes) -> int:
        self._file.write(data)
        self.sha256.update(data)
        self.size += len(data)
        return len(data)

    def tell(self) -> int:
        return self.size


def _make_tar_info(name: str, size: int, mtime: float) -> tarfile.TarInfo:
    """Make a member of a regular file without the owner on the build host."""
    info = tarfile.TarInfo(name)
    info.size, info.mtime, info.mode = size, int(mtime), 0o644
    return info


def _write_tar(path: Path, members: T.Iterable[tuple[tarfile.TarInfo, T.BinaryIO]]
               ) -> tuple[int, str]:
    """Write an uncompressed PAX `.tar` file and return its size and SHA-256."""
    with path.open("wb", buffering=_COPY_BUFFER_SIZE) as file:
        writer = _HashingWriter(file)
        with tarfile.open(fileobj=T.cast(T.BinaryIO, writer), mode="w",
                          format=tarfile.PAX_FORMAT, copybufsize=_COPY_BUFFER_SIZE) as tar:
            for info, content in members:
                tar.addfile(info, content)
    return writer.size, writer.sha256.hexdigest()


def _iterate_frame_members(dataset_dir: Path, frames: T.Iterable[FrameFile]
                           ) -> T.Iterator[tuple[tarfile.TarInfo, T.BinaryIO]]:
    for frame in frames:
        path = dataset_dir / frame.path
        with path.open("rb") as content:
            stat = os.fstat(content.fileno())
            if stat.st_size != frame.size:
                raise ValueError(f"The frame {frame.path!r} changed during the build.")
            yield _make_tar_info(frame.path, stat.st_size, stat.st_mtime), content


def _iterate_json_members(name_to_content: T.Mapping[str, bytes], mtime: float
                          ) -> T.Iterator[tuple[tarfile.TarInfo, T.BinaryIO]]:
    for name, content in name_to_content.items():
        yield _make_tar_info(name, len(content), mtime), io.BytesIO(content)


def build_download(dataset_dir: Path, downloads_dir: Path, dataset: str,
                   private_splits: T.Sequence[str], levels: T.Sequence[DownloadLevel],
                   log: T.Callable[[str], None] = print) -> DownloadManifest:
    """Build the download of a dataset in `<downloads_dir>/<dataset>/` (see the module
    docstring), replacing an earlier build when the new one is complete.

    Args:
        private_splits: `datasets.DatasetContext.private_splits`.
        levels: `config.DatasetConfig.download_levels`.
        log: Receives a line per written file.

    Raises:
        FileExistsError: If `<downloads_dir>/.building/<dataset>` exists, i.e. another build of
            the dataset runs, or one was killed. A build that fails removes its directory.
        ValueError: See `config.check_download_levels` and `plan_download_build`, or if the
            metadata changed during the build.
    """
    levels = check_download_levels(levels)
    plan = plan_download_build(dataset_dir, private_splits, levels)
    building_root = downloads_dir / BUILDING_DIR_NAME
    build_dir = building_root / dataset
    build_dir.mkdir(parents=True)  # FileExistsError while another build of the dataset runs.
    log(f"Building {dataset} in {build_dir}: {len(plan.frames)} frames,"
        f" {format_size(sum(f.size for f in plan.frames))}.")
    final_dir = downloads_dir / dataset
    try:
        manifest = _write_build_files(build_dir, dataset_dir, dataset, plan, private_splits,
                                      levels, log)
        _replace_build(build_dir, final_dir, building_root / f"{dataset}.old")
    except BaseException:
        shutil.rmtree(build_dir, ignore_errors=True)  # Unless it was moved into place.
        raise
    log(f"Built {final_dir}.")
    return manifest


def _write_build_files(build_dir: Path, dataset_dir: Path, dataset: str, plan: DownloadPlan,
                       private_splits: T.Sequence[str], levels: tuple[DownloadLevel, ...],
                       log: T.Callable[[str], None]) -> DownloadManifest:
    """Write the files of a build (see `build_download`) into `build_dir`.

    Raises:
        ValueError: If the metadata or a frame changed during the build.
    """
    metadata_sha256 = _hash_contents(plan.metadata_files)
    created_at = get_utc_now()
    files: list[DownloadFile] = []

    def write(name: str, file_levels: tuple[DownloadLevel, ...],
              members: T.Iterable[tuple[tarfile.TarInfo, T.BinaryIO]],
              splits: tuple[str, ...] = ()) -> None:
        size, sha256 = _write_tar(build_dir / name, members)
        files.append(DownloadFile(name=name, levels=file_levels, size=size, sha256=sha256,
                                  splits=splits))
        log(f"Wrote {name} ({format_size(size)}).")

    timestamp = created_at.timestamp()
    write("metadata-full.tar", ("full",), _iterate_json_members(plan.metadata_files, timestamp))
    if "standard" in levels:
        write("metadata-standard.tar", ("standard",), _iterate_json_members(
            {name: json.dumps(filter_standard_metadata(name, content, plan.public_segment_ids,
                                                       private_splits),
                              ensure_ascii=False, indent=2).encode("utf-8")
             for name, content in plan.metadata.items()}, timestamp))
    for split, split_frames in itertools.groupby(plan.frames, key=lambda f: f.split):
        shards = split_into_shards(list(split_frames))
        split_levels: tuple[DownloadLevel, ...] = (
            ("full",) if split in private_splits else tuple(levels))
        for i, shard in enumerate(shards, start=1):
            write(f"frames-{split}-{i:03d}-of-{len(shards):03d}.tar", split_levels,
                  _iterate_frame_members(dataset_dir, shard), splits=(split,))

    for level in levels:
        name = f"SHA256SUMS-{level}"
        content = "".join(f"{f.sha256}  {f.name}\n" for f in files
                          if level in f.levels).encode("utf-8")
        (build_dir / name).write_bytes(content)
        files.append(DownloadFile(name=name, levels=(level,), size=len(content),
                                  sha256=hashlib.sha256(content).hexdigest()))

    manifest = DownloadManifest(dataset=dataset, created_at=created_at,
                                private_splits=tuple(private_splits), levels=tuple(levels),
                                metadata_sha256=metadata_sha256, files=tuple(files))
    (build_dir / MANIFEST_FILE_NAME).write_text(json.dumps(manifest.to_json_dict(), indent=2),
                                                encoding="utf-8")
    if compute_metadata_sha256(dataset_dir) != metadata_sha256:
        raise ValueError(f"The metadata of {dataset_dir} changed during the build. Build"
                         f" again.")
    return manifest


def _replace_build(build_dir: Path, final_dir: Path, old_dir: Path) -> None:
    """Move a complete build to `final_dir`, and delete the build that was there. If the move
    fails, put the earlier build back."""
    if old_dir.exists():  # Of a replacement that was killed.
        shutil.rmtree(old_dir)
    if final_dir.exists():
        final_dir.rename(old_dir)
    try:
        build_dir.rename(final_dir)
    except BaseException:
        if old_dir.exists():
            old_dir.rename(final_dir)
        raise
    if old_dir.exists():
        shutil.rmtree(old_dir)
