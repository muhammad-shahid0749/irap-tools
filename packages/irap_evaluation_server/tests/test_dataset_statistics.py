from pathlib import Path

import irap_evaluation as ie
import numpy as np
import pytest
from irap_data.metadata import IGNORE_LABEL_INDEX, ClassVocabulary, IRAPMetadata
from run_helpers import OTHER_SPLIT
from synthetic_vietnam import DATASET, SPLIT, make_whole_sequence_placement

from irap_evaluation_server.components.dataset_statistics_html import (
    HIDDEN_VALUE_TEXT,
    make_attribute_overview_html,
    make_attribute_table_html,
    make_class_table_html,
)
from irap_evaluation_server.dataset_statistics import compute_evaluation_set_statistics
from irap_evaluation_server.download_access import can_see_class_statistics
from irap_evaluation_server.label_counts import count_attribute_labels
from irap_evaluation_server.pages.datasets import (
    _ALL_LABELED_SPLIT,
    _get_split_to_shows_classes,
    _load_statistics,
    _parse_view,
)


def test_compute_evaluation_set_statistics():
    x = IGNORE_LABEL_INDEX
    class_indices = {"a": np.array([0, 2, 2, x, 2]),  # Class 1 does not occur.
                     "b": np.full(5, x)}
    vocabulary = ClassVocabulary({a: {f"{a} {code}": code for code in (1, 2, 3)}
                                  for a in class_indices})
    # Segment '4' has no road data, and lies between '2' and '3' in road s.
    road_data = {s: {"section": "x", "distance_km": distance_km, "length_km": 0.02, "lat": 0.0,
                     "lon": 0.0}
                 for s, distance_km in (("0", 0.0), ("1", 0.02), ("2", 0.0), ("3", 0.04))}
    metadata = IRAPMetadata(
        metadata_dir=Path(), vocabulary=vocabulary, splits={}, segment_id_to_data_paths_rel={},
        segment_id_to_road_data=road_data,
        road_id_to_segment_id_sequence={"r": ["0", "1"], "s": ["2", "4", "3"]})
    evaluation_set = ie.EvaluationSet(
        dataset=DATASET, split=SPLIT, name=ie.FULL_SET_NAME, context_offsets=(0,),
        in_split_offsets=(), vocabulary=vocabulary, segment_ids=tuple("01234"),
        class_indices=class_indices,
        segment_placement=make_whole_sequence_placement(("r", "r", "s", "s", "s")))
    statistics = compute_evaluation_set_statistics([evaluation_set], metadata)
    assert sorted(statistics.sequence_lengths.tolist()) == [2, 3]
    # 40 m of r and 60 m of s, where '4' adds nothing to the span of '2' and '3'.
    assert statistics.road_length_m == pytest.approx(100)
    # Sets with the same road sequences, e.g. of several splits, count each sequence once.
    assert compute_evaluation_set_statistics(
        [evaluation_set, evaluation_set], metadata).road_length_m == pytest.approx(100)
    a = statistics.attribute_to_distribution["a"]
    assert a.num_segments.tolist() == [1, 0, 3] and a.num_sequences.tolist() == [1, 0, 2]
    assert a.num_missing == 1
    assert not statistics.attribute_to_distribution["b"].is_labeled


def test_statistics_count_the_labels_of_the_evaluation_set(dataset_contexts):
    context = dataset_contexts[DATASET]
    statistics = context.get_evaluation_set_statistics([SPLIT], ie.REFERENCE_SET_NAME)
    assert context.get_evaluation_set_statistics([SPLIT], ie.REFERENCE_SET_NAME) is statistics
    reference_set = context.get_reference_set(SPLIT)
    assert statistics.sequence_lengths.sum() == reference_set.num_segments
    attribute_to_counts = count_attribute_labels(
        reference_set, list(statistics.attribute_to_distribution))
    for attribute, d in statistics.attribute_to_distribution.items():
        assert d.num_labeled == attribute_to_counts[attribute].num_labeled_segments
        assert d.num_total == reference_set.num_segments


def test_statistics_of_several_splits_count_a_road_sequence_once(two_split_contexts):
    """`OTHER_SPLIT` has the segments of `SPLIT`, so the segments of the two together are
    counted twice, but their road sequences and the road length once."""
    context = two_split_contexts[DATASET]
    single = context.get_evaluation_set_statistics([SPLIT], ie.FULL_SET_NAME)
    both = context.get_evaluation_set_statistics([SPLIT, OTHER_SPLIT], ie.FULL_SET_NAME)
    assert both.sequence_lengths.tolist() == (2 * single.sequence_lengths).tolist()
    assert both.road_length_m == pytest.approx(single.road_length_m) and single.road_length_m > 0
    for attribute, d in single.attribute_to_distribution.items():
        both_d = both.attribute_to_distribution[attribute]
        assert both_d.num_segments.tolist() == (2 * d.num_segments).tolist()
        assert both_d.num_sequences.tolist() == d.num_sequences.tolist()
        assert both_d.num_missing == 2 * d.num_missing


def test_all_labeled_splits(two_split_contexts):
    """The statistics of all labeled splits together are a split of the page, whose class
    statistics an account sees only if it sees those of every labeled split."""
    loaded = _load_statistics(two_split_contexts[DATASET], ie.FULL_SET_NAME)
    assert list(loaded.split_to_distributions) == [SPLIT, OTHER_SPLIT, _ALL_LABELED_SPLIT]
    summary = loaded.split_summaries[-1]
    assert (summary.split, summary.is_private) == (_ALL_LABELED_SPLIT, True)
    assert summary.num_listed == sum(s.num_listed for s in loaded.split_summaries[:-1])
    view = _parse_view({"split": _ALL_LABELED_SPLIT}, two_split_contexts)
    assert view.split == _ALL_LABELED_SPLIT
    assert _get_split_to_shows_classes(two_split_contexts[DATASET], "standard") == {
        SPLIT: True, OTHER_SPLIT: False, _ALL_LABELED_SPLIT: False}
    assert all(_get_split_to_shows_classes(two_split_contexts[DATASET], "full").values())


def test_can_see_class_statistics():
    for level in (None, "standard", "full"):
        assert can_see_class_statistics(level, is_split_private=False)
    assert not can_see_class_statistics(None, is_split_private=True)
    assert not can_see_class_statistics("standard", is_split_private=True)
    assert can_see_class_statistics("full", is_split_private=True)


def test_parse_view(two_split_contexts):
    view = _parse_view({}, two_split_contexts)
    assert (view.dataset, view.evaluation_set) == (DATASET, ie.FULL_SET_NAME)
    with pytest.raises(ValueError, match="full set and the reference set"):
        _parse_view({"set": ie.MODEL_COMPATIBLE_SET_NAME}, two_split_contexts)
    with pytest.raises(ValueError, match="no labeled split"):
        _parse_view({"split": "unknown"}, two_split_contexts)
    assert _parse_view({"attr_view": "overview"}, two_split_contexts).attribute_view == "overview"
    with pytest.raises(ValueError, match="Unknown view"):
        _parse_view({"attr_view": "unknown"}, two_split_contexts)


def test_class_statistics_of_a_hidden_split_are_not_in_the_tables(two_split_contexts):
    """The class-revealing values of the private split are '–', and its columns cannot sort the
    attributes, while its label counts are shown."""
    loaded = _load_statistics(two_split_contexts[DATASET], ie.FULL_SET_NAME)
    split_to_distribution = loaded.split_to_distributions
    split_to_shows_classes = {SPLIT: True, OTHER_SPLIT: False, _ALL_LABELED_SPLIT: False}
    attribute = loaded.attributes[0]

    table_html = make_attribute_table_html(OTHER_SPLIT, SPLIT, split_to_distribution,
                                           split_to_shows_classes, "", attribute)
    row_html = table_html[table_html.index(f'data-attribute-row="{attribute}"'):]
    row_html = row_html[:row_html.index("</tr>")]
    num_labeled = split_to_distribution[OTHER_SPLIT][attribute].num_labeled
    assert f">{num_labeled:,}<" in row_html
    assert row_html.count(f">{HIDDEN_VALUE_TEXT}<") == 6  # 4 of the split, 2 comparisons.
    assert 'data-sort="labeled"' in table_html and 'data-sort="present"' not in table_html

    table_html = make_class_table_html(
        {s: d[attribute] for s, d in split_to_distribution.items()}, split_to_shows_classes)
    num_classes = len(split_to_distribution[SPLIT][attribute].values)
    # 4 hidden cells per class, those of OTHER_SPLIT and of all labeled splits.
    assert table_html.count(f">{HIDDEN_VALUE_TEXT}<") == 4 * num_classes

    attribute_to_distribution = split_to_distribution[OTHER_SPLIT]
    overview_html = make_attribute_overview_html(attribute_to_distribution, False, attribute)
    assert overview_html.count(f">{HIDDEN_VALUE_TEXT}<") == sum(
        d.num_classes for d in attribute_to_distribution.values() if d.is_labeled)
    assert "%" not in overview_html and 'class="bar"' not in overview_html
