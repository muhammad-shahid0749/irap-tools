"""Discovery of an MLS + ALS survey on disk: drive sessions, panorama poses and point-cloud files.

Expected layout (the Newcastle 2023 delivery, see the package README). Each of `images/` and
`laser/` can be an extracted folder, its zip archive (`images.zip`, `laser.zip`) or both: a file
is read from the folder if it is there, and from the archive otherwise.

```
<mls_dir>/images/<edge>/<edge>__<start_km>__<end_km>__<Up|Down>/panorama/<seq>.jpg
<mls_dir>/images/<edge>/<session>/shp/panoramas.shp     one PointZ per panorama, with the pose
<mls_dir>/images/<edge>/<session>/shp/las_files_list.txt the MLS chunks of the edge
<mls_dir>/laser/<edge>_<chunk>.laz                      MLS of all passes over the edge, merged
<als_dir>/<xmin>_<ymax>.las                             ALS tiles
```

An edge is a road section between two OpenStreetMap nodes (`<node_a>_<node_b>`). A session is one
pass over an edge in one direction. Its name holds the chainage range in km, with `_` as the
decimal separator (`0_002__0_077` is 0.002 km to 0.077 km).
"""

import dataclasses as dc
import functools
import io
import re
import shutil
import threading
import typing as T
import zipfile
from pathlib import Path, PurePosixPath

import numpy as np

_SESSION_NAME = re.compile(r"^(?P<edge>\d+_\d+)__(?P<start>\d+_\d+)__(?P<end>\d+_\d+)__(?P<direction>Up|Down)$")
_LAZ_NAME = re.compile(r"^(?P<edge>\d+_\d+)_(?P<chunk>\d+)\.laz$", re.IGNORECASE)


def _parse_km(text: str) -> float:
    return float(text.replace("_", "."))


#: `zipfile.ZipFile` objects are not safe for concurrent reads (the review server is threaded).
_ZIP_LOCK = threading.Lock()


@functools.lru_cache(maxsize=4)
def _open_zip(path: Path) -> zipfile.ZipFile:
    return zipfile.ZipFile(path)


@dc.dataclass(frozen=True)
class FileStore:
    """Files under `<root>/<prefix>/` from the extracted folder or, if absent there, the archive.

    Attributes:
        folder: `<root>/<prefix>`, which may not exist.
        archive: `<root>/<prefix>.zip` if it exists. Its members are `<prefix>/<relative path>`.
    """

    folder: Path
    archive: Path | None

    @classmethod
    def at(cls, root: Path, prefix: str) -> "FileStore":
        archive = Path(root) / f"{prefix}.zip"
        return cls(Path(root) / prefix, archive if archive.is_file() else None)

    @functools.cached_property
    def archive_members(self) -> frozenset[str]:
        """Member paths relative to the archive's top folder (`<prefix>/`)."""
        if self.archive is None:
            return frozenset()
        top = self.folder.name + "/"
        with _ZIP_LOCK:
            names = _open_zip(self.archive).namelist()
        return frozenset(n[len(top):] for n in names if n.startswith(top) and not n.endswith("/"))

    def list_relative_paths(self, pattern: str) -> list[str]:
        """Relative paths (POSIX) matching a glob `pattern`, from the folder and the archive."""
        found = set()
        if self.folder.is_dir():
            found |= {p.relative_to(self.folder).as_posix() for p in self.folder.glob(pattern) if p.is_file()}
        found |= {m for m in self.archive_members if PurePosixPath(m).match(pattern)}
        return sorted(found)

    def exists(self, relative_path: str) -> bool:
        return (self.folder / relative_path).is_file() or relative_path in self.archive_members

    def read_bytes(self, relative_path: str) -> bytes:
        """The file's content.

        Raises:
            FileNotFoundError: If it is in neither the folder nor the archive.
        """
        path = self.folder / relative_path
        if path.is_file():
            return path.read_bytes()
        if relative_path in self.archive_members:
            with _ZIP_LOCK:
                return _open_zip(self.archive).read(f"{self.folder.name}/{relative_path}")
        raise FileNotFoundError(f"{relative_path} is not in {self.folder} or {self.archive}.")

    def get_local_path(self, relative_path: str, cache_dir: Path) -> Path:
        """A path on disk: the folder's file, or a copy extracted from the archive to `cache_dir`."""
        path = self.folder / relative_path
        if path.is_file():
            return path
        target = Path(cache_dir) / relative_path
        if not target.is_file():
            if relative_path not in self.archive_members:
                raise FileNotFoundError(f"{relative_path} is not in {self.folder} or {self.archive}.")
            target.parent.mkdir(parents=True, exist_ok=True)
            partial = target.with_suffix(target.suffix + ".part")
            with _ZIP_LOCK, _open_zip(self.archive).open(f"{self.folder.name}/{relative_path}") as src, \
                    open(partial, "wb") as dst:
                shutil.copyfileobj(src, dst, length=16 << 20)
            partial.replace(target)
        return target


@dc.dataclass(frozen=True)
class PanoramaPoses:
    """The panoramas of a session in capture order.

    Attributes:
        image_names: File names of the equirectangular images in `<session>/panorama/`, `(P,)`.
        xyz: Camera positions in the projected CRS, `(P, 3)` float64, m.
        heading_deg: Compass bearing of the vehicle (clockwise from grid north), `(P,)`.
        pitch_deg, roll_deg: Vehicle attitude as stored in the shapefile, `(P,)`. See
            `panorama.vehicle_to_world_rotation` for the sign convention.
        timestamp_s: GPS time stamp, `(P,)`.
    """

    image_names: tuple[str, ...]
    xyz: np.ndarray
    heading_deg: np.ndarray
    pitch_deg: np.ndarray
    roll_deg: np.ndarray
    timestamp_s: np.ndarray

    def __len__(self) -> int:
        return len(self.image_names)


@dc.dataclass(frozen=True)
class DriveSession:
    """One pass over an edge in one direction.

    Attributes:
        name: Folder name, e.g. `1835281158_1835281160__0_002__0_077__Up`.
        edge_id: `<node_a>_<node_b>`.
        direction: `'Up'` or `'Down'`, as named by the data provider.
        start_km, end_km: Chainage range along the edge.
        images: The store of `images/`.
        laz_names: File names of the MLS chunks of the edge, from `las_files_list.txt`.
    """

    name: str
    edge_id: str
    direction: str
    start_km: float
    end_km: float
    images: FileStore
    laz_names: tuple[str, ...]

    @property
    def relative_dir(self) -> str:
        return f"{self.edge_id}/{self.name}"

    @functools.cached_property
    def poses(self) -> PanoramaPoses:
        return load_panorama_poses(self.images, self.relative_dir)

    def get_panorama_relative_path(self, index: int) -> str:
        return f"{self.relative_dir}/panorama/{self.poses.image_names[index]}"

    def read_panorama(self, index: int) -> np.ndarray:
        """The `index`-th panorama as an `(H, W, 3)` uint8 array."""
        from PIL import Image

        data = self.images.read_bytes(self.get_panorama_relative_path(index))
        return np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))

    def has_panorama(self, index: int) -> bool:
        return self.images.exists(self.get_panorama_relative_path(index))


def parse_session_name(name: str) -> tuple[str, float, float, str]:
    """`'<edge>__<start>__<end>__<Up|Down>'` -> `(edge_id, start_km, end_km, direction)`.

    Raises:
        ValueError: If the name does not have that form.
    """
    m = _SESSION_NAME.match(name)
    if m is None:
        raise ValueError(f"Not a session folder name: {name!r}.")
    return m["edge"], _parse_km(m["start"]), _parse_km(m["end"]), m["direction"]


def load_panorama_poses(images: FileStore, session_relative_dir: str) -> PanoramaPoses:
    """Reads `shp/panoramas.{shp,shx,dbf}` of a session, sorted by `SEQ_NUMBER`."""
    import shapefile  # pyshp

    base = f"{session_relative_dir}/shp/panoramas"
    files = {ext: io.BytesIO(images.read_bytes(f"{base}.{ext}")) for ext in ("shp", "shx", "dbf")}
    with shapefile.Reader(shp=files["shp"], shx=files["shx"], dbf=files["dbf"]) as reader:
        records = [r.as_dict() for r in reader.records()]
    if not records:
        raise ValueError(f"No panoramas in {session_relative_dir}.")
    records.sort(key=lambda r: r["SEQ_NUMBER"])
    column = lambda key: np.array([r[key] for r in records], dtype=np.float64)
    return PanoramaPoses(
        image_names=tuple(r["ImageFile"] for r in records),
        xyz=np.stack([column("X"), column("Y"), column("Z")], axis=1),
        heading_deg=column("CAR_DIR"),
        pitch_deg=column("CAR_PITCH"),
        roll_deg=column("CAR_ROLL"),
        timestamp_s=column("Timestamp"),
    )


def _read_laz_list(images: FileStore, session_relative_dir: str) -> tuple[str, ...]:
    path = f"{session_relative_dir}/shp/las_files_list.txt"
    if not images.exists(path):
        return ()
    text = images.read_bytes(path).decode("utf-8", errors="replace")
    # The list holds UNC paths of the provider's server, mixing `\` and `/`.
    return tuple(sorted({re.split(r"[\\/]", line.strip())[-1] for line in text.splitlines() if line.strip()}))


def find_drive_sessions(mls_dir: Path) -> list[DriveSession]:
    """All sessions under `<mls_dir>/images` or in `<mls_dir>/images.zip`, sorted by name.

    A session needs `shp/panoramas.shp`. The panorama images may be missing (see
    `DriveSession.has_panorama`).
    """
    images = FileStore.at(mls_dir, "images")
    sessions = []
    for shp in images.list_relative_paths("*/*/shp/panoramas.shp"):
        edge_dir, session_name = shp.split("/")[:2]
        edge_id, start_km, end_km, direction = parse_session_name(session_name)
        if edge_id != edge_dir:
            raise ValueError(f"Session {session_name} is in the folder of edge {edge_dir}.")
        relative_dir = f"{edge_dir}/{session_name}"
        sessions.append(DriveSession(
            name=session_name, edge_id=edge_id, direction=direction, start_km=start_km, end_km=end_km,
            images=images, laz_names=_read_laz_list(images, relative_dir)))
    return sorted(sessions, key=lambda s: s.name)


def find_edge_laz_files(mls_dir: Path) -> dict[str, list[str]]:
    """Edge ID -> file names of its MLS chunks in `<mls_dir>/laser[.zip]`, in chunk order."""
    edge_to_files: dict[str, list[tuple[int, str]]] = {}
    for name in FileStore.at(mls_dir, "laser").list_relative_paths("*.laz"):
        if m := _LAZ_NAME.match(name):
            edge_to_files.setdefault(m["edge"], []).append((int(m["chunk"]), name))
    return {edge: [n for _, n in sorted(files)] for edge, files in sorted(edge_to_files.items())}


def get_laser_store(mls_dir: Path) -> FileStore:
    return FileStore.at(mls_dir, "laser")


def group_sessions_by_edge(sessions: T.Iterable[DriveSession]) -> dict[str, list[DriveSession]]:
    edge_to_sessions: dict[str, list[DriveSession]] = {}
    for s in sessions:
        edge_to_sessions.setdefault(s.edge_id, []).append(s)
    return edge_to_sessions


# ALS tiles ########################################################################################

@dc.dataclass(frozen=True)
class AlsTile:
    """An ALS file and its bounds from the LAS header.

    The tile names of this delivery are `<xmin>_<ymax>` (the upper-left corner). The bounds are
    read from the header rather than parsed from the name.
    """

    path: Path
    min_xyz: tuple[float, float, float]
    max_xyz: tuple[float, float, float]
    num_points: int

    def intersects_box(self, xmin: float, ymin: float, xmax: float, ymax: float) -> bool:
        return not (xmax < self.min_xyz[0] or xmin > self.max_xyz[0]
                    or ymax < self.min_xyz[1] or ymin > self.max_xyz[1])


def index_als_tiles(als_dir: Path) -> list[AlsTile]:
    """Reads the headers of the `*.las` / `*.laz` files in `als_dir` (extract `ALS.zip` first:
    the tiles are read many times, which an archive would slow down)."""
    import laspy

    tiles = []
    for path in sorted([*Path(als_dir).glob("*.las"), *Path(als_dir).glob("*.laz")]):
        with laspy.open(path) as f:
            h = f.header
            tiles.append(AlsTile(path=path, min_xyz=tuple(map(float, h.mins)),
                                 max_xyz=tuple(map(float, h.maxs)), num_points=int(h.point_count)))
    return tiles
