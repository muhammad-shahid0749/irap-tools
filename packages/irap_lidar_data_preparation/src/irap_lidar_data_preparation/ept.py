"""Writing point clouds as Entwine Point Tiles (EPT) with LAZ nodes, which Potree 1.8 loads with
`Potree.loadPointCloud('<dir>/ept.json')`.

Potree 1.8.2 reads EPT nodes with the LAZ decoder of copc.js, so the nodes are LAZ files (its loader
for binary nodes is broken in that release).

The octree is additive: each node keeps one point per voxel of `node size / span`, and the points
that a node does not keep go to its children, down to `max_depth`, where every remaining point is
kept. The point order is shuffled first, so each voxel keeps a random point.
"""

import json
from pathlib import Path

import laspy
import numpy as np

_SCALE = 0.001
#: LAS 1.2 point format with GPS time and RGB, which copc.js reads.
_POINT_FORMAT = 3


def _split_into_nodes(xyz: np.ndarray, cube_min: np.ndarray, size: float, span: int, max_depth: int,
                      seed: int) -> dict[tuple[int, int, int, int], np.ndarray]:
    """Assigns every point to one octree node.

    Returns:
        A mapping from the node key `(depth, x, y, z)` to the indices of its points.
    """
    remaining = np.random.default_rng(seed).permutation(len(xyz))
    node_to_indices: dict[tuple[int, int, int, int], np.ndarray] = {}
    for depth in range(max_depth + 1):
        if len(remaining) == 0:
            break
        rel = (xyz[remaining] - cube_min) / size
        if depth < max_depth:
            voxel = np.floor(rel * (2**depth) * span).astype(np.int64)
            _, first = np.unique(voxel, axis=0, return_index=True)
            keep = np.zeros(len(remaining), dtype=bool)
            keep[first] = True
        else:
            keep = np.ones(len(remaining), dtype=bool)
        kept = remaining[keep]
        cells = np.clip(np.floor(rel[keep] * (2**depth)).astype(np.int64), 0, 2**depth - 1)
        keys, inverse = np.unique(cells, axis=0, return_inverse=True)
        inverse = inverse.reshape(-1)
        groups = np.split(kept[np.argsort(inverse, kind="stable")], np.cumsum(np.bincount(inverse))[:-1])
        for key, idx in zip(keys, groups):
            node_to_indices[(depth, *map(int, key))] = idx
        remaining = remaining[~keep]
    return node_to_indices


def write_ept(
    out_dir: Path,
    xyz: np.ndarray,
    *,
    intensity: np.ndarray | None = None,
    rgb: np.ndarray | None = None,
    classification: np.ndarray | None = None,
    span: int = 128,
    max_depth: int = 7,
    srs_epsg: str | None = None,
    seed: int = 0,
) -> int:
    """Writes `out_dir/ept.json`, `ept-hierarchy/0-0-0-0.json` and `ept-data/<D-X-Y-Z>.laz`.

    Args:
        xyz: `(N, 3)` float64 coordinates in the projected CRS, m.
        intensity: `(N,)` 0-65535, rgb: `(N, 3)` uint8, classification: `(N,)` uint8, all optional.

    Returns:
        The number of nodes.

    Raises:
        ValueError: If there are no points.
    """
    if len(xyz) == 0:
        raise ValueError("No points to write.")
    out_dir = Path(out_dir)
    (out_dir / "ept-data").mkdir(parents=True, exist_ok=True)
    (out_dir / "ept-hierarchy").mkdir(parents=True, exist_ok=True)
    lo, hi = xyz.min(axis=0), xyz.max(axis=0)
    size = float((hi - lo).max()) * 1.0001 + 1e-3
    centre = np.round((lo + hi) / 2, 3)
    cube_min = centre - size / 2

    hierarchy = {}
    for (d, x, y, z), idx in _split_into_nodes(xyz, cube_min, size, span, max_depth, seed).items():
        header = laspy.LasHeader(point_format=_POINT_FORMAT, version="1.2")
        header.scales = np.full(3, _SCALE)
        header.offsets = centre
        las = laspy.LasData(header)
        las.x, las.y, las.z = xyz[idx, 0], xyz[idx, 1], xyz[idx, 2]
        if intensity is not None:
            las.intensity = np.clip(intensity[idx], 0, 65535).astype(np.uint16)
        if classification is not None:
            las.classification = classification[idx].astype(np.uint8)
        if rgb is not None:
            colour = rgb[idx].astype(np.uint16) * 257  # 8 to 16 bit
            las.red, las.green, las.blue = colour[:, 0], colour[:, 1], colour[:, 2]
        las.write(out_dir / "ept-data" / f"{d}-{x}-{y}-{z}.laz", laz_backend=laspy.LazBackend.Lazrs)
        hierarchy[f"{d}-{x}-{y}-{z}"] = int(len(idx))
    (out_dir / "ept-hierarchy" / "0-0-0-0.json").write_text(json.dumps(hierarchy), encoding="utf-8")

    def dim(name, size_bytes, kind, offset=None):
        d = dict(name=name, size=size_bytes, type=kind)
        if offset is not None:
            d.update(scale=_SCALE, offset=float(offset))
        return d

    ept = dict(
        bounds=[*map(float, cube_min), *map(float, cube_min + size)],
        boundsConforming=[*map(float, lo), *map(float, hi)],
        dataType="laszip", hierarchyType="json", points=int(len(xyz)),
        schema=[dim("X", 4, "signed", centre[0]), dim("Y", 4, "signed", centre[1]), dim("Z", 4, "signed", centre[2]),
                dim("Intensity", 2, "unsigned"), dim("Classification", 1, "unsigned"),
                dim("Red", 2, "unsigned"), dim("Green", 2, "unsigned"), dim("Blue", 2, "unsigned")],
        span=span, srs={} if srs_epsg is None else dict(authority="EPSG", horizontal=srs_epsg),
        version="1.0.0")
    (out_dir / "ept.json").write_text(json.dumps(ept, indent=1), encoding="utf-8")
    return len(hierarchy)
