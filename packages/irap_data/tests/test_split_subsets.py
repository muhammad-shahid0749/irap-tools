"""Tests of the random subsets of a split (`select_segment_subset`, `select_split_subset`) and of
the training subsets of `make_irap_data`."""

import json
from pathlib import Path

import numpy as np
import pytest

from irap_data.context_window import ContextWindow
from irap_data.metadata import (
    SUBSET_UNITS,
    MetaFiles,
    compute_class_occurrence_counts,
    load_irap_metadata,
    select_segment_subset,
    select_split_segments,
    select_split_subset,
)

#: The roads of the training split and their numbers of segments.
TRAIN_ROAD_LENGTHS = {f"t{i}": length for i, length in enumerate([3, 8, 5, 1, 12, 6, 4, 9, 2, 7])}
NUM_TRAIN_SEGMENTS = sum(TRAIN_ROAD_LENGTHS.values())
FRACTIONS = (0.1, 0.25, 0.5, 0.75, 1.0)


def _get_train_segments(road_lengths=TRAIN_ROAD_LENGTHS) -> tuple[list[str], list[str]]:
    """Return the segments of the roads, `<road>_<index>`, and the road of each."""
    segment_ids = [f"{road}_{i}" for road, length in road_lengths.items() for i in range(length)]
    return segment_ids, [s.split("_")[0] for s in segment_ids]


def _select(unit, num_segments, seed, road_lengths=TRAIN_ROAD_LENGTHS) -> frozenset[str]:
    return select_segment_subset(*_get_train_segments(road_lengths), unit, num_segments, seed)


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("unit", SUBSET_UNITS)
def test_the_subsets_of_one_seed_are_nested(unit, seed):
    subsets = [_select(unit, n, seed) for n in range(1, NUM_TRAIN_SEGMENTS + 1)]
    for smaller, larger in zip(subsets, subsets[1:]):
        assert smaller <= larger
    assert subsets[-1] == set(_get_train_segments()[0])


@pytest.mark.parametrize("seed", range(5))
def test_a_segment_subset_has_the_given_number_of_segments_from_any_roads(seed):
    for num_segments in (1, 10, 40):
        assert len(_select("segment", num_segments, seed)) == num_segments
    # A subset of half of the segments has segments of most roads.
    roads = {s.split("_")[0] for s in _select("segment", NUM_TRAIN_SEGMENTS // 2, seed)}
    assert len(roads) >= 7


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("num_segments", [1, 10, 29, 57])
def test_a_road_subset_has_whole_roads_and_reaches_the_number_within_one_road(seed,
                                                                              num_segments):
    subset = _select("road", num_segments, seed)
    roads = {s.split("_")[0] for s in subset}
    assert len(subset) == sum(TRAIN_ROAD_LENGTHS[r] for r in roads)
    assert len(subset) >= num_segments
    # Without the largest selected road, the number would not be reached, so neither without
    # the last one in the order of the seed.
    assert len(subset) - max(TRAIN_ROAD_LENGTHS[r] for r in roads) < num_segments


@pytest.mark.parametrize("unit", SUBSET_UNITS)
def test_a_subset_depends_only_on_the_seed_and_the_size(unit):
    segment_ids, road_ids = _get_train_segments()
    subset = select_segment_subset(segment_ids, road_ids, unit, 30, seed=3)
    assert select_segment_subset(segment_ids, road_ids, unit, 30, seed=3) == subset
    assert select_segment_subset(segment_ids[::-1], road_ids[::-1], unit, 30, seed=3) == subset
    assert len({select_segment_subset(segment_ids, road_ids, unit, 30, seed=s)
                for s in range(10)}) > 1


@pytest.mark.parametrize("kwargs, message", [
    (dict(unit="lane", num_segments=3), "unit"), (dict(unit="road", num_segments=0), "from 1"),
    (dict(unit="segment", num_segments=NUM_TRAIN_SEGMENTS + 1), "from 1")])
def test_invalid_subsets_are_refused(kwargs, message):
    with pytest.raises(ValueError, match=message):
        select_segment_subset(*_get_train_segments(), seed=0, **kwargs)


# Metadata and datasets ###########################################################################

def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj), encoding="utf-8")


def write_metadata_dir(path: Path) -> Path:
    """Write the roads of `TRAIN_ROAD_LENGTHS` in 'train', two roads in 'val', and an unlabeled
    road in 'unlabeled_train'. Every segment has an image, and the labeled ones have the code of
    'A' of their position: 1 for an even, 2 for an odd one."""
    road_to_seq = {road: [f"{road}_{i}" for i in range(length)]
                   for road, length in {**TRAIN_ROAD_LENGTHS, "v0": 4, "v1": 5, "u0": 6}.items()}
    splits = {"train": [s for r in TRAIN_ROAD_LENGTHS for s in road_to_seq[r]],
              "val": road_to_seq["v0"] + road_to_seq["v1"], "unlabeled_train": road_to_seq["u0"]}
    _write_json(path / MetaFiles.ATTRIBUTE_METADATA, {
        "attribute_to_idx": {"A": 0}, "attribute_value_to_irap_number": {"A": {"a1": 1, "a2": 2}}})
    _write_json(path / MetaFiles.SEGMENT_ID_TO_DATA_PATHS,
                {s: {"rgb": f"images/{s}.png"} for seq in road_to_seq.values() for s in seq})
    _write_json(path / MetaFiles.SEGMENT_ID_TO_ROAD_DATA, {
        s: {"distance_km": 0.02 * int(s.split("_")[1]), "length_km": 0.02,
            "required_attributes": {"A": 1 + int(s.split("_")[1]) % 2}}
        for s in splits["train"] + splits["val"]})
    _write_json(path / MetaFiles.ROAD_ID_TO_SEGMENT_ID_SEQUENCE, road_to_seq)
    _write_json(path / MetaFiles.SPLITS, splits)
    return path


@pytest.mark.parametrize("unit", SUBSET_UNITS)
def test_the_split_subset_is_of_the_labeled_segments(tmp_path, unit):
    metadata = load_irap_metadata(write_metadata_dir(tmp_path))
    for seed in range(3):
        for fraction in (0.01, 0.4):
            assert (select_split_subset(metadata, "train", unit, seed, fraction)
                    == _select(unit, int(np.ceil(fraction * NUM_TRAIN_SEGMENTS)), seed))
    with pytest.raises(ValueError, match="Invalid split"):
        select_split_subset(metadata, "test", unit, 0, 0.4)
    with pytest.raises(ValueError, match=r"\(0, 1\]"):
        select_split_subset(metadata, "train", unit, 0, 1.5)


def test_a_subset_keeps_the_context_windows_of_the_whole_split(tmp_path):
    metadata = load_irap_metadata(write_metadata_dir(tmp_path))
    window = ContextWindow.required((0, -1))
    whole = select_split_segments(metadata, "train", context_window=window,
                                  allow_missing_attributes=False)
    subset_ids = select_split_subset(metadata, "train", "segment", 1, 0.3)
    subset = select_split_segments(metadata, "train", context_window=window,
                                   allow_missing_attributes=False, segment_id_subset=subset_ids)
    assert subset.segment_ids == tuple(s for s in whole.segment_ids if s in subset_ids)
    # The context frames of the kept segments may be outside the subset.
    assert {s: whole.segment_id_to_context_ids[s] for s in subset.segment_ids} == dict(
        subset.segment_id_to_context_ids)
    assert any(ids[1] not in subset_ids for ids in subset.segment_id_to_context_ids.values())


def _make_data(tmp_path: Path, **kwargs):
    from irap_data import make_irap_data

    return make_irap_data(dataset_dir=tmp_path, metadata_dir=tmp_path / "META",
                          context_window=ContextWindow.required((0,)), input_dim_rgb=(8, 6, 3),
                          **kwargs)


@pytest.fixture
def dataset_dir(tmp_path):
    """Write the metadata of `write_metadata_dir` to `META` and an image per segment."""
    cv2 = pytest.importorskip("cv2")
    pytest.importorskip("torch")
    metadata = load_irap_metadata(write_metadata_dir(tmp_path / "META"))
    for paths in metadata.segment_id_to_data_paths_rel.values():
        (tmp_path / paths["rgb"]).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(tmp_path / paths["rgb"]), np.zeros((6, 8, 3), dtype=np.uint8))
    return tmp_path


@pytest.mark.parametrize("unit", SUBSET_UNITS)
def test_make_irap_data_subsets_only_the_training_split(dataset_dir, unit):
    whole = _make_data(dataset_dir)
    subsets = [_make_data(dataset_dir, train_subset_unit=unit, train_subset_seed=0,
                          train_subset_fraction=fraction) for fraction in FRACTIONS]
    for data, fraction in zip(subsets, FRACTIONS):
        expected = _select(unit, int(np.ceil(fraction * NUM_TRAIN_SEGMENTS - 1e-9)), 0)
        assert data["train"].segment_ids == [s for s in whole["train"].segment_ids
                                             if s in expected]
        for split in ("val", "unlabeled_train"):
            assert data[split].segment_ids == whole[split].segment_ids
            assert data[split].info["attr_to_num_labeled"] == whole[split].info[
                "attr_to_num_labeled"]
    train_segments = [set(data["train"].segment_ids) for data in subsets]
    assert all(a <= b for a, b in zip(train_segments, train_segments[1:]))
    assert train_segments[-1] == set(whole["train"].segment_ids)


@pytest.mark.parametrize("unit", SUBSET_UNITS)
def test_the_info_of_a_subset_describes_its_examples(dataset_dir, unit):
    train = _make_data(dataset_dir, train_subset_unit=unit, train_subset_seed=2,
                       train_subset_fraction=0.35)["train"]
    examples = [train[i] for i in range(len(train))]
    assert train.info["segment_ids"] == [e["segment_id"] for e in examples]
    targets = np.stack([e["target"].numpy() for e in examples])
    # The counts of the balanced loss of vidlu.
    counts = compute_class_occurrence_counts(train.info)
    np.testing.assert_array_equal(counts["A"], np.bincount(targets[:, 0], minlength=2))
    assert train.info["attr_to_num_labeled"] == {"A": len(examples)}
    whole_counts = compute_class_occurrence_counts(_make_data(dataset_dir)["train"].info)
    assert counts["A"].sum() < whole_counts["A"].sum()


@pytest.mark.parametrize("kwargs", [
    dict(train_subset_fraction=0.5), dict(train_subset_unit="road", train_subset_fraction=0.5),
    dict(train_subset_unit="road", train_subset_seed=0)])
def test_a_training_subset_needs_all_its_arguments(tmp_path, kwargs):
    pytest.importorskip("torch")
    write_metadata_dir(tmp_path / "META")
    with pytest.raises(ValueError, match="A training subset needs"):
        _make_data(tmp_path, **kwargs)
