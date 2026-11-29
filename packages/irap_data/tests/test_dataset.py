"""Tests of the generic `Dataset` transformations."""

import pytest

from irap_data import Dataset


@pytest.mark.parametrize("index", [0, 2, 5])
def test_split_at_an_index_is_slicing(index):
    dataset = Dataset(data=list(range(5)))
    first, second = dataset.split(index=index)
    assert (list(first), list(second)) == (list(dataset[:index]), list(dataset[index:]))


def test_split_by_ratio_rounds_the_index():
    first, second = Dataset(data=list(range(10))).split(ratio=0.26)
    assert (list(first), list(second)) == ([0, 1, 2], list(range(3, 10)))


@pytest.mark.parametrize("kwargs", [{}, dict(ratio=0.5, index=1)])
def test_split_needs_exactly_one_of_ratio_and_index(kwargs):
    with pytest.raises(ValueError):
        Dataset(data=[0, 1]).split(**kwargs)
