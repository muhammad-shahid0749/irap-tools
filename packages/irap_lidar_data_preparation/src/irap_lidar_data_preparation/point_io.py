"""Reading MLS and ALS points around a drive trajectory."""

import dataclasses as dc
import logging
import typing as T
from pathlib import Path

import numpy as np

LOG = logging.getLogger(__name__)

#: ASPRS classes of the ALS delivery (LAS 1.4 point format 6).
ALS_CLASS_UNCLASSIFIED = 1
ALS_CLASS_GROUND = 2
ALS_CLASSES_VEGETATION = (3, 4, 5)  # low, medium, high
ALS_CLASS_BUILDING = 6
ALS_CLASSES_NOISE = (7, 18)  # low noise, high noise


@dc.dataclass(frozen=True)
class PointCloud:
    """Points in the projected CRS.

    Attributes:
        xyz: `(N, 3)` float64, m.
        intensity: `(N,)` float32, the raw LAS intensity (MLS) or RIEGL reflectance in dB (ALS).
        rgb: `(N, 3)` uint8, or None if the source has no colour (ALS).
        classification: `(N,)` uint8 ASPRS class, or None if unclassified (MLS).
    """

    xyz: np.ndarray
    intensity: np.ndarray
    rgb: np.ndarray | None = None
    classification: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self.xyz)

    def select(self, mask_or_index: np.ndarray) -> "PointCloud":
        pick = lambda a: None if a is None else a[mask_or_index]
        return PointCloud(self.xyz[mask_or_index], self.intensity[mask_or_index],
                          pick(self.rgb), pick(self.classification))

    @staticmethod
    def concatenate(clouds: T.Sequence["PointCloud"]) -> "PointCloud":
        if not clouds:
            raise ValueError("No point clouds to concatenate.")
        cat = lambda name: (None if getattr(clouds[0], name) is None
                            else np.concatenate([getattr(c, name) for c in clouds]))
        return PointCloud(np.concatenate([c.xyz for c in clouds]),
                          np.concatenate([c.intensity for c in clouds]), cat("rgb"), cat("classification"))


def compute_voxel_subsample_index(xyz: np.ndarray, voxel_size_m: float, seed: int = 0) -> np.ndarray:
    """Indices of one random point per occupied voxel, sorted."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(xyz))
    cells = np.floor(xyz[order] / voxel_size_m).astype(np.int64)
    # One int64 key per cell (much faster than `np.unique(..., axis=0)`, same result).
    cells -= cells.min(axis=0) if len(cells) else 0
    extent = cells.max(axis=0) + 1 if len(cells) else np.ones(3, dtype=np.int64)
    if float(extent[0]) * float(extent[1]) * float(extent[2]) < 2**62:
        keys = (cells[:, 0] * extent[1] + cells[:, 1]) * extent[2] + cells[:, 2]
        _, first = np.unique(keys, return_index=True)
    else:
        _, first = np.unique(cells, axis=0, return_index=True)
    return np.sort(order[first])


def _to_point_cloud(points, *, use_reflectance: bool) -> PointCloud:
    names = set(points.point_format.dimension_names)
    xyz = np.stack([np.asarray(points.x), np.asarray(points.y), np.asarray(points.z)], axis=1)
    if use_reflectance and "Reflectance" in names:
        intensity = np.asarray(points["Reflectance"], dtype=np.float32)
    else:
        intensity = np.asarray(points.intensity, dtype=np.float32)
    rgb = None
    if {"red", "green", "blue"} <= names:
        rgb = (np.stack([np.asarray(points.red), np.asarray(points.green), np.asarray(points.blue)],
                        axis=1) // 257).astype(np.uint8)
    classification = np.asarray(points.classification, dtype=np.uint8)
    if not classification.any():  # The MLS delivery leaves every point in class 0.
        classification = None
    return PointCloud(xyz, intensity, rgb, classification)


def read_points_near(
    paths: T.Sequence[Path],
    keep_mask_f: T.Callable[[np.ndarray], np.ndarray],
    *,
    bounds_xy: tuple[float, float, float, float] | None = None,
    voxel_size_m: float | None = None,
    use_reflectance: bool = False,
    drop_classes: T.Sequence[int] = (),
    chunk_size: int = 4_000_000,
) -> PointCloud:
    """Reads the points of LAS/LAZ files that `keep_mask_f` keeps, chunk by chunk.

    Args:
        paths: LAS or LAZ files.
        keep_mask_f: `(N, 2)` XY -> `(N,)` bool, e.g. a corridor around a trajectory.
        bounds_xy: `(xmin, ymin, xmax, ymax)`, a cheap pre-filter applied before `keep_mask_f`.
        voxel_size_m: If given, one point per voxel of this size is kept from each chunk, which
            bounds the memory for dense MLS.
        use_reflectance: Use the RIEGL `Reflectance` extra dimension as intensity if present.
        drop_classes: ASPRS classes to discard (e.g. noise).

    Raises:
        ValueError: If no point is kept.
    """
    import laspy

    clouds = []
    for path in paths:
        with laspy.open(path) as f:
            chunks, num_read = f.chunk_iterator(chunk_size), 0
            while True:
                try:
                    points = next(chunks)
                except StopIteration:
                    break
                except Exception as e:  # noqa: BLE001 (e.g. lazrs.LazrsError of a truncated file)
                    LOG.warning("%s: read error after %d of %d points (%s); the rest of the file is skipped.",
                                path, num_read, f.header.point_count, e)
                    break
                num_read += len(points)
                x, y = np.asarray(points.x), np.asarray(points.y)
                mask = np.ones(len(x), dtype=bool)
                if bounds_xy is not None:
                    xmin, ymin, xmax, ymax = bounds_xy
                    mask &= (x >= xmin) & (x <= xmax) & (y >= ymin) & (y <= ymax)
                if drop_classes:
                    mask &= ~np.isin(np.asarray(points.classification), drop_classes)
                if not mask.any():
                    continue
                idx = np.flatnonzero(mask)
                idx = idx[keep_mask_f(np.stack([x[idx], y[idx]], axis=1))]
                if len(idx) == 0:
                    continue
                cloud = _to_point_cloud(points[idx], use_reflectance=use_reflectance)
                if voxel_size_m:
                    cloud = cloud.select(compute_voxel_subsample_index(cloud.xyz, voxel_size_m))
                clouds.append(cloud)
    if not clouds:
        raise ValueError(f"No points kept from {[str(p) for p in paths]}.")
    return PointCloud.concatenate(clouds)
