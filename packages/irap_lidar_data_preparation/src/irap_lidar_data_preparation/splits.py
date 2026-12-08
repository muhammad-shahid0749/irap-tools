"""Spatial train / val / test splits.

The sessions of an edge share their MLS points (the delivery merges all passes per edge), so an
edge is never split. Edges are grouped into square blocks by the centroid of their segments, and
blocks are assigned to splits by a seeded hash, which keeps nearby edges (and their shared ALS
points and context windows) together. Segments within `buffer_m` of a segment of another split are
moved to the `buffer` split, which is not used for training or evaluation.
"""

import dataclasses as dc
import hashlib
import typing as T

import numpy as np

SPLIT_NAMES = ("train", "val", "test")


@dc.dataclass(frozen=True)
class SplitConfig:
    block_size_m: float = 250.0
    fractions: tuple[float, float, float] = (0.7, 0.15, 0.15)
    buffer_m: float = 30.0
    seed: int = 0


def _block_to_unit_interval(block: tuple[int, int], seed: int) -> float:
    digest = hashlib.sha256(f"{seed}:{block[0]}:{block[1]}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2 ** 64


def compute_spatial_splits(
    segment_ids: T.Sequence[str],
    edge_ids: T.Sequence[str],
    centres_xy: np.ndarray,
    config: SplitConfig = SplitConfig(),
) -> dict[str, list[str]]:
    """Split name -> segment IDs, with the splits of `SPLIT_NAMES` and `buffer`.

    Args:
        segment_ids, edge_ids: `(N,)` segment IDs and the edge of each.
        centres_xy: `(N, 2)` segment centres.
    """
    from scipy.spatial import cKDTree

    edge_ids = np.asarray(edge_ids)
    cumulative = np.cumsum(config.fractions) / np.sum(config.fractions)
    edge_to_split = {}
    for edge in np.unique(edge_ids):
        centroid = centres_xy[edge_ids == edge].mean(axis=0)
        block = tuple(int(v) for v in np.floor(centroid / config.block_size_m))
        u = _block_to_unit_interval(block, config.seed)
        edge_to_split[edge] = SPLIT_NAMES[int(np.searchsorted(cumulative, u, side="right").clip(0, 2))]
    split_of = np.array([edge_to_split[e] for e in edge_ids])

    in_buffer = np.zeros(len(segment_ids), dtype=bool)
    if config.buffer_m > 0:
        for name in SPLIT_NAMES:
            others = split_of != name
            if not others.any():
                continue
            distance, _ = cKDTree(centres_xy[others]).query(centres_xy[split_of == name])
            # Only the smaller of two neighbouring splits gives up segments, so that train keeps
            # its segments next to val and test.
            if name != "train":
                in_buffer[np.flatnonzero(split_of == name)[distance < config.buffer_m]] = True
    out = {name: [s for s, sp, b in zip(segment_ids, split_of, in_buffer) if sp == name and not b]
           for name in SPLIT_NAMES}
    out["buffer"] = [s for s, b in zip(segment_ids, in_buffer) if b]
    return out
