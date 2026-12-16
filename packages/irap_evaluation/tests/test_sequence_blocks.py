import dataclasses as dc

import numpy as np
import pytest

from irap_data.metadata import compute_road_sequence_geometry
from irap_evaluation.sequence_blocks import (
    SegmentPlacement,
    assign_sequence_blocks,
    compute_segment_placement,
)


def test_assign_sequence_blocks():
    # 2.4 km in 120 segments of 20 m gives 3 blocks of 0.8 km, of 40 segments each.
    positions = 20 * np.arange(120) + 10.0
    lengths = np.full(120, 2400.0)
    np.testing.assert_array_equal(assign_sequence_blocks(positions, lengths, 1000),
                                  np.repeat([0, 1, 2], 40))
    np.testing.assert_array_equal(assign_sequence_blocks(positions, lengths, np.inf), [0] * 120)
    # 1 km gives one block, despite rounding of the chainage.
    assert assign_sequence_blocks(np.array([990.0]), np.array([1000 * 0.98 + 1000 * 0.02]),
                                  1000).tolist() == [0]
    # Sequence pieces of 2 km and one without length.
    np.testing.assert_array_equal(
        assign_sequence_blocks(np.array([10, 1500, 0]), np.array([2000, 2000, 0]), 1000),
        [0, 1, 0])
    for max_block_length_m in (0, -1, np.nan):
        with pytest.raises(ValueError, match="must be positive"):
            assign_sequence_blocks(positions, lengths, max_block_length_m)


def _place(road_data) -> SegmentPlacement:
    """Place the segments a to e of one road sequence r."""
    geometry = compute_road_sequence_geometry(list("abcde"), road_data)
    return compute_segment_placement([("r", i) for i in range(5)], {"r": geometry})


def test_long_gaps_separate_sequence_blocks():
    # Between b and d is a gap of 120 m, which separates two sequence pieces. The frame c in it
    # belongs to the sequence piece of b and lies at 100 m, so that piece runs from 0 to 100 m.
    road_data = {s: {"section": "s", "distance_km": distance_km, "length_km": 0.02, "lat": 0.0,
                     "lon": 0.0}
                 for s, distance_km in (("a", 0.0), ("b", 0.02), ("d", 0.16), ("e", 0.18))}
    placement = _place(road_data)
    np.testing.assert_array_equal(placement.sequence_piece_indices, [0, 0, 0, 1, 1])
    np.testing.assert_allclose(placement.sequence_piece_positions_m, [10, 30, 100, 10, 30])
    np.testing.assert_allclose(placement.sequence_piece_lengths_m, [100] * 3 + [40] * 2)
    assert placement.get_sequence_blocks(1000)[0] == (("r", 0, 0), ("r", 1, 0))
    np.testing.assert_array_equal(placement.get_sequence_blocks(1000)[1], [0, 0, 0, 1, 1])
    # Blocks of 50 m split the first sequence piece in two, and the second, of 40 m, is one
    # block.
    block_ids, segment_block_indices = placement.get_sequence_blocks(50)
    assert block_ids == (("r", 0, 0), ("r", 0, 1), ("r", 1, 0))
    np.testing.assert_array_equal(segment_block_indices, [0, 0, 1, 2, 2])
    # Placements are equal if their sequence pieces and positions are.
    assert _place(road_data) == placement
    assert _place({**road_data, "d": {**road_data["d"], "distance_km": 0.06},
                   "e": {**road_data["e"], "distance_km": 0.08}}) != placement


def test_select_segments():
    placement = SegmentPlacement(("r", "r", "s"), np.array([0, 1, 0]), np.array([5.0, 6, 7]),
                                 np.array([10.0, 20, 30]))
    selected = placement.select_segments(np.array([2, 0]))
    assert selected == SegmentPlacement(("s", "r"), np.array([0, 0]), np.array([7.0, 5]),
                                        np.array([30.0, 10]))
    assert (placement.num_segments, placement.num_sequences) == (3, 2)
    with pytest.raises(ValueError, match="3 road sequence IDs, but 3 sequence piece indices, 0"):
        dc.replace(placement, sequence_piece_positions_m=np.zeros(0))
