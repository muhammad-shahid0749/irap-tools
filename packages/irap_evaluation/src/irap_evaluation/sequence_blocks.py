"""Where the segments of an evaluation set lie along their road sequences (`SegmentPlacement`), and
the sequence blocks that the bootstrap resamples (`SegmentPlacement.get_sequence_blocks`).

`docs/evaluation.md#confidence-intervals` defines the sequence blocks.
"""

import dataclasses as dc
import typing as T

import numpy as np

from irap_data.metadata import RoadSequenceGeometry

#: The maximum length of a sequence block (`SegmentPlacement.get_sequence_blocks`), the unit that
#: the bootstrap resamples, in metres.
DEFAULT_MAX_BLOCK_LENGTH_M = 1000.0


@dc.dataclass(frozen=True, eq=False)
class SegmentPlacement:
    """Where the segments of an evaluation set lie along their road sequences
    (`compute_segment_placement`). Equal placements have the same sequence blocks.

    Attributes:
        sequence_ids: (N,) the road sequence of each segment.
        sequence_piece_indices: (N,) int64 index of the sequence piece of each segment in its
            road sequence (`irap_data.RoadSequenceGeometry`).
        sequence_piece_positions_m: (N,) float64 position of the center of each segment from the
            start of its sequence piece.
        sequence_piece_lengths_m: (N,) float64 length of the sequence piece of each segment.
    """

    sequence_ids: tuple[str, ...]
    sequence_piece_indices: np.ndarray
    sequence_piece_positions_m: np.ndarray
    sequence_piece_lengths_m: np.ndarray

    def __post_init__(self):
        lengths = {"sequence piece indices": len(self.sequence_piece_indices),
                   "sequence piece positions": len(self.sequence_piece_positions_m),
                   "sequence piece lengths": len(self.sequence_piece_lengths_m)}
        if any(n != self.num_segments for n in lengths.values()):
            raise ValueError(f"The placement has {self.num_segments} road sequence IDs, but "
                             + ", ".join(f"{n} {name}" for name, n in lengths.items()) + ".")

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SegmentPlacement):
            return NotImplemented
        return (self.sequence_ids == other.sequence_ids
                and all(np.array_equal(a, b) for a, b in zip(self._arrays, other._arrays)))

    @property
    def _arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return (self.sequence_piece_indices, self.sequence_piece_positions_m,
                self.sequence_piece_lengths_m)

    @property
    def num_segments(self) -> int:
        return len(self.sequence_ids)

    @property
    def num_sequences(self) -> int:
        """The number of distinct road sequences of the segments."""
        return len(set(self.sequence_ids))

    def select_segments(self, rows: np.ndarray) -> T.Self:
        """Return the placement of the segments at `rows`, (M,) int indices."""
        return type(self)(tuple(self.sequence_ids[i] for i in rows),
                          *(values[rows] for values in self._arrays))

    def get_sequence_blocks(self, max_block_length_m: float
                            ) -> tuple[tuple[tuple[str, int, int], ...], np.ndarray]:
        """Split the sequence pieces into blocks of at most `max_block_length_m`
        (`assign_sequence_blocks`), the units that the bootstrap resamples.

        Returns:
            The (G,) sorted distinct sequence blocks of the segments, as (road sequence, sequence
            piece index in it, block index in the sequence piece), and the (N,) int64 index into
            them of the block of each segment.

        Raises:
            ValueError: If `max_block_length_m` is not positive.
        """
        blocks = assign_sequence_blocks(self.sequence_piece_positions_m,
                                        self.sequence_piece_lengths_m, max_block_length_m)
        segment_blocks = list(zip(self.sequence_ids, self.sequence_piece_indices.tolist(),
                                  blocks.tolist()))
        block_ids = tuple(sorted(set(segment_blocks)))
        index_of = {block_id: i for i, block_id in enumerate(block_ids)}
        return block_ids, np.array([index_of[b] for b in segment_blocks], dtype=np.int64)


def compute_segment_placement(
        road_segments: T.Sequence[tuple[str, int]],
        road_id_to_geometry: T.Mapping[str, RoadSequenceGeometry]) -> SegmentPlacement:
    """Compute where segments lie along their road sequences.

    Args:
        road_segments: The road ID and the index in its road sequence of each segment, e.g. from
            `irap_data.IRAPMetadata.sequence_index`.
        road_id_to_geometry: E.g. `irap_data.IRAPMetadata.road_id_to_sequence_geometry`.
    """
    road_to_columns = {}
    for road_id in {road_id for road_id, _ in road_segments}:
        geometry = road_id_to_geometry[road_id]
        road_to_columns[road_id] = (geometry.sequence_piece_indices,
                                    *geometry.get_sequence_piece_positions_m())

    def gather(column: int, dtype: type) -> np.ndarray:
        return np.array([road_to_columns[road_id][column][index]
                         for road_id, index in road_segments], dtype=dtype)

    return SegmentPlacement(sequence_ids=tuple(road_id for road_id, _ in road_segments),
                            sequence_piece_indices=gather(0, np.int64),
                            sequence_piece_positions_m=gather(1, np.float64),
                            sequence_piece_lengths_m=gather(2, np.float64))


def assign_sequence_blocks(sequence_piece_positions_m: np.ndarray,
                           sequence_piece_lengths_m: np.ndarray,
                           max_block_length_m: float) -> np.ndarray:
    """Split sequence pieces into the fewest consecutive blocks of equal length that are at most
    `max_block_length_m` long, e.g. a sequence piece of 2.3 km into 3 blocks of 0.77 km for 1 km,
    and assign each segment to the block of its position.

    Args:
        sequence_piece_positions_m, sequence_piece_lengths_m: (N,) the position of each segment
            from the start of its sequence piece and the length of the sequence piece
            (`irap_data.RoadSequenceGeometry.get_sequence_piece_positions_m`). All of a
            sequence piece without length is in block 0.
        max_block_length_m: Positive, or `math.inf` for each sequence piece in one block.

    Returns:
        (N,) int64 index of the block of each segment in its sequence piece.

    Raises:
        ValueError: If `max_block_length_m` is not positive.
    """
    if not max_block_length_m > 0:
        raise ValueError(f"The maximum block length must be positive, got {max_block_length_m}.")
    lengths = np.asarray(sequence_piece_lengths_m, dtype=np.float64)
    # The tolerance keeps e.g. 50 segments of 20 m from giving a second block of 1 km.
    num_blocks = np.maximum(1, np.ceil(lengths / max_block_length_m * (1 - 1e-9)))
    with np.errstate(divide="ignore", invalid="ignore"):  # Sequence pieces without length.
        blocks = np.clip(np.floor(np.asarray(sequence_piece_positions_m, dtype=np.float64)
                                  / lengths * num_blocks), 0, num_blocks - 1)
    return np.where(lengths > 0, blocks, 0).astype(np.int64)
