"""Tests of the torch-free metadata API in `irap_data.metadata`."""

import dataclasses as dc
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from irap_data.attrs import get_attrs_to_include
from irap_data.context_window import ContextWindow
from irap_data.metadata import (
    DATASET_PRESETS,
    IGNORE_LABEL_INDEX,
    DatasetPreset,
    ClassVocabulary,
    IRAPMetadata,
    MetaFiles,
    compute_class_occurrence_counts,
    compute_num_segments_per_class,
    compute_preset_split_labels,
    compute_road_sequence_geometry,
    compute_road_span_m,
    compute_segment_context_ids,
    compute_segment_labels,
    get_segment_ids_around,
    get_segment_location,
    get_split_group,
    get_split_group_segment_ids,
    select_preset_split_segments,
    select_reference_split_segments,
    select_split_segments,
    to_irap_code,
)


def test_to_irap_code():
    assert [to_irap_code(v) for v in (3, "3", " 7 ", -1, "-1", "None", None)] == \
           [3, 3, 7, None, None, None, None]
    # A value no writer should produce is an error rather than a silently dropped label.
    for value in (True, 2.0, "2.0", "N/A", ""):
        with pytest.raises(ValueError, match="Not an iRAP code"):
            to_irap_code(value)


def test_vocabulary_equality_depends_on_order():
    vocabulary = ClassVocabulary({"a": {"x": 10, "y": 20}, "b": {"z": 1}})
    assert vocabulary == ClassVocabulary({"a": {"x": 10, "y": 20}, "b": {"z": 1}})
    assert vocabulary != ClassVocabulary({"a": {"y": 20, "x": 10}, "b": {"z": 1}})
    assert vocabulary != ClassVocabulary({"b": {"z": 1}, "a": {"x": 10, "y": 20}})
    with pytest.raises(TypeError):
        hash(vocabulary)


def test_vocabulary_follows_attribute_index_and_value_order(metadata):
    vocabulary = metadata.vocabulary
    assert vocabulary.attribute_names == ("A", "B")
    assert vocabulary.get_irap_codes("A") == (20, 10)
    assert vocabulary.get_values("A") == ("a20", "a10")
    assert vocabulary.class_counts == (2, 3)
    assert vocabulary.attr_to_value_to_class_idx["A"] == {"a20": 0, "a10": 1}
    assert vocabulary.restrict_to_attributes(["B"]).attribute_names == ("B",)
    with pytest.raises(KeyError):
        vocabulary.restrict_to_attributes(["C"])


def test_vocabulary_rejects_duplicate_codes():
    with pytest.raises(ValueError, match="duplicate"):
        ClassVocabulary({"A": {"x": 1, "y": 1}})


def test_compute_segment_labels_maps_codes_and_handles_missing(metadata):
    segment_ids = ["S0", "S1", "S4", "unknown"]
    loose = compute_segment_labels(metadata.vocabulary, metadata.segment_id_to_road_data,
                                   segment_ids, allow_missing_attributes=True)
    assert loose == {"S0": [1, 1], "S1": [0, 2], "S4": [1, IGNORE_LABEL_INDEX],
                     "unknown": [IGNORE_LABEL_INDEX, IGNORE_LABEL_INDEX]}
    strict = compute_segment_labels(metadata.vocabulary, metadata.segment_id_to_road_data,
                                    segment_ids, allow_missing_attributes=False)
    assert list(strict) == ["S0", "S1"]


def test_the_releases_have_the_canonical_attributes():
    assert all(preset.attributes == get_attrs_to_include()
               for preset in DATASET_PRESETS.values())


def test_a_release_selects_with_its_attributes_only(metadata, monkeypatch):
    # S4 lacks only the code of B, which is not an attribute of the release.
    monkeypatch.setitem(DATASET_PRESETS, "iRAP-BH",
                        dc.replace(DATASET_PRESETS["iRAP-BH"], attributes=("A",)))
    window = ContextWindow.required((0,))
    selection = select_preset_split_segments(metadata, "iRAP-BH", "val", window)
    assert selection.vocabulary.attribute_names == ("A",)
    assert "S4" in selection.segment_ids
    assert selection.segment_id_to_labels["S4"] == [1]
    assert compute_preset_split_labels(metadata, "iRAP-BH", "val")["S4"] == [1]
    assert "S4" not in select_split_segments(metadata, "val", context_window=window,
                                             allow_missing_attributes=False).segment_ids


def test_a_release_attribute_that_the_metadata_lacks_is_an_error(metadata):
    with pytest.raises(KeyError, match="Carriageway label"):
        select_preset_split_segments(metadata, "iRAP-BH", "val", ContextWindow.required((0,)))


def test_class_counting_excludes_the_ignore_label():
    labels = np.array([0, 2, IGNORE_LABEL_INDEX, 2])
    assert compute_num_segments_per_class(labels, 3).tolist() == [1, 0, 2]
    with pytest.raises(ValueError, match="outside"):
        compute_num_segments_per_class(labels, 2)
    info = SimpleNamespace(segment_ids=["s0", "s1"], class_counts=(2,),
                           segment_id_to_labels={"s0": [1], "s1": [5], "s2": [0]},
                           attr_to_value_to_class_idx={"A": {"x": 0, "y": 1}})
    with pytest.raises(ValueError, match="Attribute 'A'"):
        compute_class_occurrence_counts(info)
    info.segment_id_to_labels["s1"] = [IGNORE_LABEL_INDEX]
    assert compute_class_occurrence_counts(info)["A"].tolist() == [0, 1]
    # s2 has labels but is not an example, e.g. for lack of a complete context window.
    assert compute_class_occurrence_counts(
        info, segment_ids=list(info.segment_id_to_labels))["A"].tolist() == [1, 1]


def test_context_stays_on_the_road_and_needs_images(metadata):
    context = compute_segment_context_ids(
        metadata.road_id_to_segment_id_sequence, ["S0", "S1", "S2", "S4", "S5", "T0", "T1"],
        ContextWindow.required((0, -1)), available_segment_ids=metadata.segment_ids_with_image)
    # S0 and T0 have no predecessor, and S4 needs S3, which has no image.
    assert context == {"S1": ("S1", "S0"), "S2": ("S2", "S1"), "S5": ("S5", "S4"),
                       "T1": ("T1", "T0")}


def test_missing_context_positions_are_none(metadata):
    context = compute_segment_context_ids(
        metadata.road_id_to_segment_id_sequence, ["S0", "S3", "S4", "S5", "T1"],
        ContextWindow.optional_except_zero((0, -1, -4)),
        available_segment_ids=metadata.segment_ids_with_image)
    # Positions before the start of the road and S3, which has no image, are missing. S3 itself
    # has no window, as the segment's own image is required.
    assert context == {"S0": ("S0", None, None), "S4": ("S4", None, "S0"),
                       "S5": ("S5", "S4", "S1"), "T1": ("T1", "T0", None)}


def test_positions_between_required_offsets_are_required(metadata):
    # S5 reads S1 at -4, but the required range -4..0 includes S3, which has no image.
    def get_context(window):
        return compute_segment_context_ids(
            metadata.road_id_to_segment_id_sequence, ["S5"], window,
            available_segment_ids=metadata.segment_ids_with_image)

    assert get_context(ContextWindow.required((0, -4))) == {}
    assert get_context(ContextWindow.optional_except_zero((0, -4))) == {"S5": ("S5", "S1")}


def test_the_segment_ids_around_a_segment_need_not_be_available(metadata):
    # S3 has no image, and the positions before S0 and after S5 are outside the road.
    assert get_segment_ids_around(metadata.road_id_to_segment_id_sequence,
                                  metadata.sequence_index, "S4", (-5, -1, 0, 1, 2)) == (
        None, "S3", "S4", "S5", None)
    with pytest.raises(KeyError):
        get_segment_ids_around(metadata.road_id_to_segment_id_sequence,
                               metadata.sequence_index, "unknown", (0,))


def test_context_follows_the_road_order_not_the_segment_ids():
    # As in iRAP-BH, the IDs are not consecutive along road r0 and continue on road r1.
    road_id_to_segment_id_sequence = {"r0": ["3", "4", "1", "2"], "r1": ["5", "6"]}
    context = compute_segment_context_ids(
        road_id_to_segment_id_sequence, ["1", "5"], ContextWindow.required((0, -1)),
        available_segment_ids={"1", "2", "3", "4", "5", "6"})
    # Segment 5 starts its road. Its predecessor by ID, 4, is on r0.
    assert context == {"1": ("1", "4")}


def _select_segments(metadata, context_window, split="val", **kwargs):
    return select_split_segments(metadata, split, context_window=context_window,
                                 allow_missing_attributes=True, **kwargs)


def test_select_split_segments(metadata):
    selection = _select_segments(metadata, ContextWindow.required((0, -1)))
    assert selection.segment_ids == ("S1", "S2", "S5", "T1")
    assert selection.attr_to_num_labeled == {"A": 4, "B": 4}
    subset = _select_segments(metadata, ContextWindow.required((0, -1)),
                              ncontext_segment_id_subset={"S2", "T1"})
    assert subset.segment_ids == ("S2", "T1")
    with pytest.raises(ValueError, match="Invalid split"):
        _select_segments(metadata, ContextWindow.required((0,)), split="test")


def test_optional_context_selects_every_segment_with_an_image_and_a_road_sequence(metadata):
    full = _select_segments(metadata, ContextWindow.required((0,)))
    complete = _select_segments(metadata, ContextWindow.required((0, -1)))
    selection = _select_segments(metadata, ContextWindow.optional_except_zero((0, -1)))
    assert selection.segment_ids == full.segment_ids
    assert selection.attr_to_num_labeled == full.attr_to_num_labeled
    assert all(selection.segment_id_to_context_ids[sid] == complete.segment_id_to_context_ids[sid]
               for sid in complete.segment_ids)


def test_a_none_rgb_path_is_no_image(metadata):
    paths = {**metadata.segment_id_to_data_paths_rel, "S1": {"rgb": "NONE", "depth": "S1.png"}}
    metadata = dc.replace(metadata, segment_id_to_data_paths_rel=paths)
    assert "S1" not in metadata.segment_ids_with_image
    selection = _select_segments(metadata, ContextWindow.optional_except_zero((0, -1)))
    assert "S1" not in selection.segment_ids
    assert selection.segment_id_to_context_ids["S2"] == ("S2", None)


def test_select_split_segments_keeps_in_split_offsets_in_the_split(metadata):
    # S2 moves to another split, so S1, whose next segment is S2, has a complete window with
    # (0, 1), but not one whose next segment is in its split.
    metadata = dc.replace(metadata, splits={"val": ["S0", "S1", "S4", "S5", "T0", "T1"],
                                            "train": ["S2"]})
    assert _select_segments(metadata, ContextWindow.required((0, 1))).segment_ids == (
        "S0", "S1", "S4", "T0")
    selection = _select_segments(metadata, ContextWindow.required((0, 1), in_split_offsets=(1,)))
    assert selection.segment_ids == ("S0", "S4", "T0")
    # The context segments outside the in-split offsets may be in any split.
    assert _select_segments(metadata, ContextWindow.required(
        (0, 1, 2), in_split_offsets=(0,))).segment_ids == ("S0",)


def test_positions_between_in_split_offsets_must_be_in_the_split(metadata):
    # S1 moves to another split: S0 reads S2, which is in its split, but S1 between them is not.
    metadata = dc.replace(metadata, splits={"val": ["S0", "S2", "S4", "S5", "T0", "T1"],
                                            "train": ["S1"]})
    window = ContextWindow.required((0, 2), in_split_offsets=(0, 2))
    assert "S0" in _select_segments(metadata, ContextWindow.required((0, 2))).segment_ids
    assert "S0" not in _select_segments(metadata, window).segment_ids


def test_in_split_offsets_accept_the_other_split_of_the_group(metadata):
    assert get_split_group("val") == get_split_group("unlabeled_val") == ("val", "unlabeled_val")
    # As in iRAP-Vietnam, the segment after a labeled segment is in an unlabeled split.
    metadata = dc.replace(metadata, splits={"val": ["S0", "S4", "T0"],
                                            "unlabeled_val": ["S1", "T1"],
                                            "train": ["S2"], "unlabeled_train": ["S5"]})
    assert get_split_group_segment_ids(metadata.splits, "unlabeled_val") == {
        "S0", "S4", "T0", "S1", "T1"}
    # A group need not have both splits.
    assert get_split_group_segment_ids({"test": ["S3"]}, "test") == {"S3"}
    any_split = ContextWindow.required((0, 1))
    next_in_split = ContextWindow.required((0, 1), in_split_offsets=(1,))
    assert _select_segments(metadata, any_split).segment_ids == ("S0", "S4", "T0")
    # S1 and T1 are in the unlabeled split of val, and S5, after S4, in that of train.
    assert _select_segments(metadata, next_in_split).segment_ids == ("S0", "T0")
    # The group is the same from the unlabeled split: S0, before S1, is in val, and S2, after
    # S1, in train.
    assert _select_segments(metadata, ContextWindow.required((0, -1), in_split_offsets=(-1,)),
                            split="unlabeled_val").segment_ids == ("S1", "T1")
    assert _select_segments(metadata, any_split, split="unlabeled_val").segment_ids == ("S1",)
    assert _select_segments(metadata, next_in_split, split="unlabeled_val").segment_ids == ()


def test_dataset_presets_have_in_split_offsets_within_the_context_offsets():
    with pytest.raises(ValueError, match="in_split_range range.0, 2. does not"):
        DatasetPreset(attributes=(), allow_missing_attributes=True,
                      reference_context_offsets=range(-1, 1),
                      reference_in_split_offsets=range(0, 2))
    with pytest.raises(ValueError, match="do not contain 0"):
        DatasetPreset(attributes=(), allow_missing_attributes=True,
                      reference_context_offsets=range(-4, 0),
                      reference_in_split_offsets=range(0))
    bh = DATASET_PRESETS["iRAP-BH"]
    assert (bh.reference_context_offsets, bh.reference_in_split_offsets) == (range(-14, 11),
                                                                           range(-10, 11))
    assert bh.reference_context_window == ContextWindow.required(
        range(-14, 11), in_split_offsets=range(-10, 11))


@pytest.mark.usefixtures("presets_with_fixture_attributes")
def test_select_reference_split_segments_uses_reference_offsets(metadata):
    # The -4..0 Vietnam reference window of S4 and S5 includes S3, which has no image, and r1 is
    # too short.
    assert select_reference_split_segments(metadata, "iRAP-Vietnam-2026-11-26",
                                           "val").segment_ids == ()
    with pytest.raises(ValueError, match="Unknown iRAP dataset"):
        select_reference_split_segments(metadata, "atlantis", "val")


@pytest.mark.usefixtures("presets_with_fixture_attributes")
def test_select_preset_split_segments_uses_the_given_offsets(metadata):
    window = ContextWindow.required((0,))
    model = select_preset_split_segments(metadata, "iRAP-Vietnam-2026-11-26", "val", window)
    assert model.segment_ids == ("S0", "S1", "S2", "S4", "S5", "T0", "T1")
    with pytest.raises(ValueError, match="Unknown iRAP dataset"):
        select_preset_split_segments(metadata, "atlantis", "val", window)


def test_select_split_segments_matches_irap_dataset(metadata_dir, metadata):
    pytest.importorskip("torch")
    from irap_data import IRAPDataset

    for window in [ContextWindow.required((0,)), ContextWindow.required((0, -1)),
                   ContextWindow.required((1, 0)),
                   ContextWindow.optional_except_zero((0, -1))]:
        dataset = IRAPDataset(metadata_dir / "images", "val", metadata_dir=metadata_dir,
                              context_window=window, allow_missing_attributes=True)
        selection = _select_segments(metadata, window)
        assert tuple(dataset.segment_ids) == selection.segment_ids
        assert dataset.info.attr_to_num_labeled == selection.attr_to_num_labeled


def test_a_dataset_needs_a_required_offset(metadata_dir):
    pytest.importorskip("torch")
    from irap_data import IRAPDataset

    with pytest.raises(ValueError, match="no required offset"):
        IRAPDataset(metadata_dir / "images", "val", metadata_dir=metadata_dir,
                    context_window=ContextWindow((0,), required_range=range(0)))


def test_dataset_presets_cover_the_dataset_factories():
    pytest.importorskip("torch")
    from irap_data import IRAP_DATASET_FACTORIES

    assert set(DATASET_PRESETS) == set(IRAP_DATASET_FACTORIES)


def test_get_segment_location_reads_both_layouts():
    vietnam = get_segment_location({"section": "s", "distance_km": 0.04, "length_km": 0.02,
                                    "lat": 1.5, "lon": 2.5})
    bh = get_segment_location({"metadata": {"Section": "s", "Distance": "0.04",
                                            "Length": "0.02", "Latitude": "1.5",
                                            "Longitude": "2.5"}})
    assert vietnam == bh
    assert vietnam.distance_m == pytest.approx(40.0)
    with pytest.raises(ValueError, match="location layout"):
        get_segment_location({"required_attributes": {}})


def _to_located_road_data(distance_km: float, length_km: float = 0.02) -> dict:
    return {"section": "s", "distance_km": distance_km, "length_km": length_km, "lat": 0.0,
            "lon": 0.0}


def test_road_sequence_geometry_places_segments_by_chainage():
    # The sequence starts 100 m into its section. u1 and u2 have no road data. The gap of 20 m
    # between b and c counts as road, and the gap of 120 m between c and d separates two
    # sequence pieces, while u2 in it belongs to the sequence piece of c.
    road_data = {"a": _to_located_road_data(0.1), "b": _to_located_road_data(0.12),
                 "c": _to_located_road_data(0.16), "d": _to_located_road_data(0.3, 0.01)}
    geometry = compute_road_sequence_geometry(["a", "b", "u1", "c", "u2", "d"], road_data)
    np.testing.assert_allclose(geometry.starts_m, [0, 20, 50, 60, 137.5, 200])
    np.testing.assert_allclose(geometry.ends_m, [20, 40, 50, 80, 137.5, 210])
    np.testing.assert_allclose(geometry.positions_m, [10, 30, 50, 70, 137.5, 205])
    np.testing.assert_array_equal(geometry.sequence_piece_indices, [0, 0, 0, 0, 0, 1])
    assert geometry.num_sequence_pieces == 2
    piece_starts, piece_ends = geometry.get_sequence_piece_extents_m()
    np.testing.assert_allclose(piece_starts, [0, 200])
    np.testing.assert_allclose(piece_ends, [137.5, 210])
    positions_in_piece, piece_lengths = geometry.get_sequence_piece_positions_m()
    np.testing.assert_allclose(positions_in_piece, [10, 30, 50, 70, 137.5, 5])
    np.testing.assert_allclose(piece_lengths, [137.5] * 5 + [10])
    # Without the gap between the sequence pieces, and each segment once.
    assert geometry.compute_span_m(range(6)) == pytest.approx(147.5)
    # b, which has road data, ends the run of a, and the gap ends that of c.
    assert geometry.compute_span_m([3, 0, 0, 5]) == pytest.approx(20 + 20 + 10)
    assert geometry.compute_span_m([]) == 0


def test_an_unselected_segment_with_road_data_ends_a_span():
    # As where a road sequence of iRAP-BH alternates between splits: c is of another split.
    # The frame u without road data stays in the run of a and b.
    road_data = {s: _to_located_road_data(0.02 * i)
                 for i, s in enumerate(["a", "u", "b", "c", "d"]) if s != "u"}
    geometry = compute_road_sequence_geometry(["a", "u", "b", "c", "d"], road_data)
    assert geometry.compute_span_m([0, 1, 2, 4]) == pytest.approx(60 + 20)
    assert geometry.compute_span_m([0, 4]) == pytest.approx(20 + 20)


def test_a_gap_of_the_maximum_length_stays_in_its_sequence_piece():
    # The gap of 100 m from the end of a at 0.04 km to the start of b at 0.14 km is slightly over
    # 100 m in floating point, which must not count as a longer gap.
    road_data = {"a": _to_located_road_data(0.02), "b": _to_located_road_data(0.14)}
    geometry = compute_road_sequence_geometry(["a", "b"], road_data)
    assert geometry.num_sequence_pieces == 1
    assert geometry.compute_span_m([0, 1]) == pytest.approx(140)


def test_a_road_sequence_without_road_data_has_no_length():
    geometry = compute_road_sequence_geometry(["u0", "u1"], {})
    np.testing.assert_array_equal(geometry.positions_m, [0, 0])
    np.testing.assert_array_equal(geometry.sequence_piece_indices, [0, 0])
    assert geometry.compute_span_m([0, 1]) == 0


def test_road_sequence_geometry_rejects_what_the_chainage_cannot_place():
    road_data = {"a": _to_located_road_data(0.04), "b": _to_located_road_data(0.02)}
    with pytest.raises(ValueError, match="chainage decreases .* 'a'"):
        compute_road_sequence_geometry(["a", "b"], road_data)
    for sequence in (["u", "a"], ["a", "u"]):
        with pytest.raises(ValueError, match="starts or ends with segments without road data"):
            compute_road_sequence_geometry(sequence, road_data)


def test_road_span_counts_each_road_sequence_once(metadata):
    # r0 has S0..S5 at 0..100 m, and r1 T0 and T1 at 120 and 140 m.
    geometries = metadata.road_id_to_sequence_geometry
    assert geometries["r0"].compute_span_m(range(6)) == pytest.approx(120)
    road_segments = [metadata.sequence_index[s] for s in ("S1", "S2", "S3", "T0", "T1")]
    assert compute_road_span_m(road_segments, geometries) == pytest.approx(60 + 40)
    assert compute_road_span_m(road_segments * 2, geometries) == pytest.approx(100)


def test_segment_coordinates_interpolate_between_located_segments(tmp_path: Path):
    def to_road_data(lat, lon):
        return {"section": "s", "distance_km": 0.0, "length_km": 0.02, "lat": lat, "lon": lon}

    (tmp_path / MetaFiles.UNLABELED_SEGMENT_ID_TO_LOCATION).write_text(json.dumps(
        {"u5": {"lat": 6.0, "lon": 3.0}, "v": {"lat": 7.0, "lon": 8.0}}), encoding="utf-8")
    metadata = IRAPMetadata(
        metadata_dir=tmp_path, vocabulary=ClassVocabulary({"A": {"a": 1}}), splits={},
        segment_id_to_data_paths_rel={},
        segment_id_to_road_data={"a": to_road_data(0.0, 0.0), "b": to_road_data(3.0, 6.0),
                                 "c": to_road_data(9.0, 9.0)},
        road_id_to_segment_id_sequence={"r": ["u0", "a", "u1", "u2", "b", "u3", "u4", "u5"]})
    coordinates = metadata.segment_coordinates
    # u0 is before the located segments of the road, and c and v are on no road.
    assert set(coordinates) == {"a", "u1", "u2", "b", "u3", "u4", "u5", "c", "v"}
    assert coordinates["u1"] == pytest.approx((1.0, 2.0))
    assert coordinates["u2"] == pytest.approx((2.0, 4.0))
    assert coordinates["u4"] == pytest.approx((5.0, 4.0))
    assert coordinates["u5"] == (6.0, 3.0)
    assert coordinates["c"] == (9.0, 9.0)
    assert coordinates["v"] == (7.0, 8.0)


def test_metadata_api_does_not_import_torch():
    code = ("import sys, irap_data, irap_data.metadata, irap_data.reports.statistics, "
            "irap_data.reports.statistics_report; "
            "sys.exit(int('torch' in sys.modules or 'matplotlib' in sys.modules))")
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0
