"""Tests of `irap_data.context_window`."""

import pickle

import pytest

from irap_data.context_window import ContextWindow


def test_a_window_keeps_the_order_of_its_offsets():
    window = ContextWindow((0, -1, -4, 2), required_range=range(-1, 3),
                           in_split_range=range(0, 3))
    assert window.offsets == (0, -1, -4, 2)
    assert window.required_offsets == (0, -1, 2)
    assert window.in_split_offsets == (0, 2)
    assert window.optional_offsets == (-4,)
    assert window.has_optional_offsets


def test_windows_compare_and_hash_by_offsets_ranges_and_order():
    window = ContextWindow.required((0, -1, -4))
    assert window == ContextWindow.required([0, -1, -4])
    assert window == ContextWindow((0, -1, -4), range(-4, 1))
    assert hash(window) == hash(ContextWindow.required([0, -1, -4]))
    assert window != ContextWindow.required((0, -4, -1))
    assert window != ContextWindow.optional_except_zero((0, -1, -4))
    assert pickle.loads(pickle.dumps(window)) == window
    # Empty ranges are all the same.
    assert ContextWindow((0,), range(0, 1), range(5, 5)).in_split_range == range(0)


def test_required_requires_the_span_of_its_offsets():
    window = ContextWindow.required((0, -1, -4), in_split_offsets=(-4, 0))
    assert (window.required_range, window.in_split_range) == (range(-4, 1), range(-4, 1))
    assert window.required_offsets == window.in_split_offsets == window.offsets
    assert not window.has_optional_offsets
    assert ContextWindow.required((-1,)).required_range == range(-1, 0)  # 0 need not be an offset
    assert ContextWindow.required(()).required_range == range(0)


def test_optional_except_zero_requires_only_the_segment_itself():
    window = ContextWindow.optional_except_zero((0, -1, -4))
    assert window.offsets == (0, -1, -4)
    assert window.required_range == range(0, 1)
    assert window.required_offsets == (0,)
    assert window.optional_offsets == (-1, -4)
    assert window.in_split_offsets == ()
    assert ContextWindow.optional_except_zero((0,)) == ContextWindow.required((0,))


def test_invalid_windows_are_rejected():
    with pytest.raises(ValueError, match="duplicates"):
        ContextWindow.required((0, -1, -1))
    with pytest.raises(ValueError, match=r"in-split offsets \[-2\] are not among"):
        ContextWindow.required((0, -1), in_split_offsets=(-1, -2))
    with pytest.raises(ValueError, match="offset 0, is not among"):
        ContextWindow.optional_except_zero((-1, -4))
    with pytest.raises(ValueError, match="start and end at context offsets"):
        ContextWindow((0, -2), range(-2, 1, 2))
    with pytest.raises(ValueError, match="start and end at context offsets"):
        ContextWindow((0, -1), range(-2, 1))
    with pytest.raises(ValueError, match="start and end at context offsets"):
        ContextWindow((0, -4), range(-4, 1), range(-2, 1))
    with pytest.raises(ValueError, match="not within the required_range"):
        ContextWindow((0, -1, 1), range(-1, 1), range(0, 2))
    with pytest.raises(TypeError, match="not a range"):
        ContextWindow((0, -1), (-1, 0))
    with pytest.raises(TypeError):
        ContextWindow((0.5,), range(0))


def test_repr_shows_the_offsets_and_the_ranges():
    assert (repr(ContextWindow.optional_except_zero((0, -1)))
            == "ContextWindow(offsets=(0, -1), required_range=range(0, 1))")
    assert (repr(ContextWindow.required((0, -1), in_split_offsets=(0,)))
            == "ContextWindow(offsets=(0, -1), required_range=range(-1, 1),"
               " in_split_range=range(0, 1))")
