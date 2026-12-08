"""Terrain model (DTM) and height above ground."""

import dataclasses as dc

import numpy as np


@dc.dataclass(frozen=True)
class TerrainModel:
    """A gridded terrain height.

    Attributes:
        origin_xy: XY of the lower-left corner of cell `[0, 0]`, m.
        cell_size_m: Cell size, m.
        heights: `(num_rows, num_cols)` float32, m. Row index grows with Y. Cells without ground
            points hold the height of the nearest measured cell.
        is_measured: `(num_rows, num_cols)` bool, whether the cell holds ground points.
        source: `'als'` (ALS ground class) or `'mls'` (ground filtered from the MLS).
    """

    origin_xy: tuple[float, float]
    cell_size_m: float
    heights: np.ndarray
    is_measured: np.ndarray
    source: str

    def sample(self, xy: np.ndarray) -> np.ndarray:
        """Bilinear interpolation at `(N, 2)` XY. Points outside the grid get the edge value."""
        num_rows, num_cols = self.heights.shape
        c = (xy[:, 0] - self.origin_xy[0]) / self.cell_size_m - 0.5
        r = (xy[:, 1] - self.origin_xy[1]) / self.cell_size_m - 0.5
        c = np.clip(c, 0, num_cols - 1.001)
        r = np.clip(r, 0, num_rows - 1.001)
        c0, r0 = np.floor(c).astype(int), np.floor(r).astype(int)
        fc, fr = c - c0, r - r0
        h = self.heights
        return ((h[r0, c0] * (1 - fc) + h[r0, c0 + 1] * fc) * (1 - fr)
                + (h[r0 + 1, c0] * (1 - fc) + h[r0 + 1, c0 + 1] * fc) * fr)

    def is_measured_at(self, xy: np.ndarray) -> np.ndarray:
        num_rows, num_cols = self.heights.shape
        c = np.clip(((xy[:, 0] - self.origin_xy[0]) / self.cell_size_m).astype(int), 0, num_cols - 1)
        r = np.clip(((xy[:, 1] - self.origin_xy[1]) / self.cell_size_m).astype(int), 0, num_rows - 1)
        return self.is_measured[r, c]


def _grid_index(xy: np.ndarray, origin_xy: np.ndarray, cell_size_m: float, shape: tuple[int, int]):
    c = ((xy[:, 0] - origin_xy[0]) / cell_size_m).astype(np.int64)
    r = ((xy[:, 1] - origin_xy[1]) / cell_size_m).astype(np.int64)
    inside = (c >= 0) & (c < shape[1]) & (r >= 0) & (r < shape[0])
    return r, c, inside


def _fill_from_nearest(values: np.ndarray, is_measured: np.ndarray) -> np.ndarray:
    from scipy import ndimage

    if not is_measured.any():
        raise ValueError("The terrain grid has no measured cell.")
    _, (rows, cols) = ndimage.distance_transform_edt(~is_measured, return_indices=True)
    return values[rows, cols]


def build_terrain_model(
    ground_xyz: np.ndarray,
    bounds_xy: tuple[float, float, float, float],
    *,
    cell_size_m: float = 0.5,
    source: str,
) -> TerrainModel:
    """Grids ground points `(N, 3)` by the mean height per cell within `(xmin, ymin, xmax, ymax)`."""
    origin = np.array(bounds_xy[:2], dtype=np.float64)
    shape = (int(np.ceil((bounds_xy[3] - bounds_xy[1]) / cell_size_m)),
             int(np.ceil((bounds_xy[2] - bounds_xy[0]) / cell_size_m)))
    r, c, inside = _grid_index(ground_xyz[:, :2], origin, cell_size_m, shape)
    flat = r[inside] * shape[1] + c[inside]
    sums = np.bincount(flat, weights=ground_xyz[inside, 2], minlength=shape[0] * shape[1])
    counts = np.bincount(flat, minlength=shape[0] * shape[1])
    is_measured = (counts > 0).reshape(shape)
    mean = np.where(counts > 0, sums / np.maximum(counts, 1), 0.0).reshape(shape)
    return TerrainModel(tuple(origin), cell_size_m, _fill_from_nearest(mean, is_measured).astype(np.float32),
                        is_measured, source)


def filter_ground_from_mls(
    xyz: np.ndarray,
    bounds_xy: tuple[float, float, float, float],
    *,
    cell_size_m: float = 0.5,
    opening_size_m: float = 6.0,
    max_height_above_opening_m: float = 0.25,
) -> np.ndarray:
    """Approximate ground points of an unclassified cloud, for edges without ALS coverage.

    The lowest point per cell is kept. A grey opening of that minimum surface with a window of
    `opening_size_m` removes objects narrower than the window (vehicles, poles, hedges), and cells
    more than `max_height_above_opening_m` above the opened surface are discarded.

    Returns:
        `(M, 3)` ground points (the cell minima that pass).
    """
    from scipy import ndimage

    origin = np.array(bounds_xy[:2], dtype=np.float64)
    shape = (int(np.ceil((bounds_xy[3] - bounds_xy[1]) / cell_size_m)),
             int(np.ceil((bounds_xy[2] - bounds_xy[0]) / cell_size_m)))
    r, c, inside = _grid_index(xyz[:, :2], origin, cell_size_m, shape)
    flat = r[inside] * shape[1] + c[inside]
    z_min = np.full(shape[0] * shape[1], np.inf)
    np.minimum.at(z_min, flat, xyz[inside, 2])
    z_min = z_min.reshape(shape)
    is_measured = np.isfinite(z_min)
    filled = _fill_from_nearest(np.where(is_measured, z_min, 0.0), is_measured)
    window = max(3, int(round(opening_size_m / cell_size_m)) | 1)
    opened = ndimage.grey_opening(filled, size=(window, window))
    is_ground = is_measured & (z_min - opened <= max_height_above_opening_m)
    rows, cols = np.nonzero(is_ground)
    return np.stack([origin[0] + (cols + 0.5) * cell_size_m, origin[1] + (rows + 0.5) * cell_size_m,
                     z_min[rows, cols]], axis=1)


def estimate_vertical_offset_m(
    road_xyz: np.ndarray,
    terrain: TerrainModel,
    *,
    cell_size_m: float = 0.5,
    min_num_cells: int = 50,
) -> float:
    """Median height of the road surface of a cloud above the terrain model.

    `road_xyz` are points on the road near the trajectory. The lowest point per cell is compared
    with the terrain in measured cells, so that vehicles do not bias the estimate.

    Raises:
        ValueError: If fewer than `min_num_cells` cells can be compared.
    """
    keys = np.floor(road_xyz[:, :2] / cell_size_m).astype(np.int64)
    order = np.lexsort((road_xyz[:, 2], keys[:, 1], keys[:, 0]))
    k = keys[order]
    is_first = np.r_[True, np.any(k[1:] != k[:-1], axis=1)]
    lowest = road_xyz[order][is_first]
    lowest = lowest[terrain.is_measured_at(lowest[:, :2])]
    if len(lowest) < min_num_cells:
        raise ValueError(f"Only {len(lowest)} road cells over measured terrain (need {min_num_cells}).")
    return float(np.median(lowest[:, 2] - terrain.sample(lowest[:, :2])))
