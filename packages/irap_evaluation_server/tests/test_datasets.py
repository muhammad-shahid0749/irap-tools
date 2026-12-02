import concurrent.futures
import dataclasses as dc
import json
import time

import irap_evaluation as ie
import pytest
from irap_data.metadata import MetaFiles
from run_helpers import OTHER_SPLIT, with_split
from synthetic_vietnam import DATASET, SPLIT, make_predictions

from irap_evaluation_server.config import DatasetConfig
from irap_evaluation_server.datasets import (
    format_context_window,
    format_offsets,
    load_dataset_contexts,
    resolve_private_splits,
)


VIETNAM_SPLITS = ("train", "val", "test", "unlabeled_train", "unlabeled_val", "unlabeled_test",
                  "unlabeled_unlocated")


@pytest.mark.parametrize("configured, split_names, expected", [
    (None, VIETNAM_SPLITS, ("test", "unlabeled_test")),
    (None, ("train", "val", "test"), ("test",)),  # E.g. iRAP-BH, without unlabeled splits.
    (None, ("train", "val"), ()),
    (("val", "unlabeled_val", "test", "unlabeled_test"), VIETNAM_SPLITS,
     ("val", "unlabeled_val", "test", "unlabeled_test")),
    ((), VIETNAM_SPLITS, ()),
])
def test_resolve_private_splits(configured, split_names, expected):
    assert resolve_private_splits(configured, split_names) == expected


@pytest.mark.parametrize("configured, message", [
    (("test", "holdout"), r"\['holdout'\] are not splits"),
    (("test",), r"whole split groups, so \['unlabeled_test'\]"),
    (("unlabeled_val",), r"\['val'\] must be private"),
])
def test_resolve_private_splits_refuses(configured, message):
    with pytest.raises(ValueError, match=message):
        resolve_private_splits(configured, VIETNAM_SPLITS)


def test_load_dataset_contexts_checks_the_private_splits(dataset_dir):
    with pytest.raises(ValueError, match=r"private splits \['test'\] are not splits"):
        load_dataset_contexts({DATASET: DatasetConfig(dataset_dir=dataset_dir,
                                                      private_splits=("test",))})


def test_private_and_public_labeled_splits(two_split_contexts):
    context = two_split_contexts[DATASET]  # SPLIT and OTHER_SPLIT, which is 'test'.
    assert context.private_splits == (OTHER_SPLIT,)
    assert context.is_private_split(OTHER_SPLIT) and not context.is_private_split(SPLIT)
    assert context.public_labeled_splits == (SPLIT,)


def test_public_segments(split_boundary_contexts):
    context = split_boundary_contexts[DATASET]  # '0001' in 'train', the others in SPLIT.
    assert context.is_public_segment("0001") and context.is_public_segment("0002")
    assert not context.is_public_segment("no such segment")
    private_context = dc.replace(context, private_splits=("train",))
    assert not private_context.is_public_segment("0001")
    assert private_context.is_public_segment("0002")


def test_unlabeled_split_is_not_scored(dataset_dir):
    splits_path = dataset_dir / MetaFiles.SPLITS
    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    splits["unlabeled_val"] = splits[SPLIT][:15]
    splits_path.write_text(json.dumps(splits), encoding="utf-8")
    # Unlabeled segments have no road data.
    road_data_path = dataset_dir / MetaFiles.SEGMENT_ID_TO_ROAD_DATA
    road_data = json.loads(road_data_path.read_text(encoding="utf-8"))
    for segment_id in splits["unlabeled_val"]:
        del road_data[segment_id]
    road_data_path.write_text(json.dumps(road_data), encoding="utf-8")
    context = load_dataset_contexts({DATASET: DatasetConfig(
        dataset_dir=dataset_dir)})[DATASET]
    predictions = make_predictions(context.metadata.vocabulary, splits["unlabeled_val"],
                                   name="m", seed=0)
    selection = context.select_evaluation_sets(with_split(predictions, "unlabeled_val"),
                                               "invalid")
    assert selection.evaluation_sets == ()
    assert (len(selection.notes) == 3
            and all("has no labels" in note for note in selection.notes))


def test_shared_evaluation_sets(dataset_contexts):
    context = dataset_contexts[DATASET]
    assert context.count_shared_evaluation_set_segments(SPLIT) == {
        ie.REFERENCE_SET_NAME: context.get_reference_set(SPLIT).num_segments,
        ie.FULL_SET_NAME: len(context.metadata.splits[SPLIT])}
    assert list(context.get_submission_evaluation_sets(SPLIT, (0, -1), ())) == [
        ie.REFERENCE_SET_NAME, ie.FULL_SET_NAME, ie.MODEL_COMPATIBLE_SET_NAME]


def test_format_context_window():
    assert format_context_window(None, ()) == "unknown"
    assert format_context_window((0, -1, -4), ()) == "-4, -1, 0"
    assert format_context_window((-2, -1, 0), (-1, 0)) == "-2 to 0 (in the split: -1, 0)"
    assert format_context_window(range(10, -15, -1), range(-10, 11)) == (
        "-14 to 10 (in the split: -10 to 10)")
    assert format_offsets((5, 0, -1, -2, -3, 3, 4)) == "-3 to 0, 3 to 5"


def test_model_compatible_sets_are_cached_by_context_and_in_split_offsets(
        split_boundary_contexts):
    context = split_boundary_contexts[DATASET]
    any_split_set = context.get_model_compatible_set(SPLIT, (0, -1), ())
    in_split_set = context.get_model_compatible_set(SPLIT, [0, -1], [-1])
    assert in_split_set.in_split_offsets == (-1,)
    assert in_split_set.segment_ids != any_split_set.segment_ids
    assert context.get_model_compatible_set(SPLIT, (0, -1), (-1,)) is in_split_set
    assert context.get_submission_evaluation_sets(SPLIT, (0, -1), (-1,))[
        ie.MODEL_COMPATIBLE_SET_NAME] is in_split_set


def test_segment_images_must_be_in_the_dataset_directory(dataset_contexts, tmp_path):
    context = dataset_contexts[DATASET]
    segment_id = context.metadata.splits[SPLIT][0]
    path = (context.config.dataset_dir
            / context.metadata.segment_id_to_data_paths_rel[segment_id]["rgb"])
    assert context.find_segment_image(segment_id) is None  # No image file.
    path.parent.mkdir(parents=True)
    path.write_bytes(b"png")
    assert context.find_segment_image(segment_id) == path.resolve()
    (tmp_path / "outside.png").write_bytes(b"png")
    context.metadata.segment_id_to_data_paths_rel[segment_id] = {"rgb": "../outside.png"}
    assert context.find_segment_image(segment_id) is None


def test_evaluation_sets_are_computed_once(dataset_contexts, monkeypatch):
    context = dataset_contexts[DATASET]
    num_calls = 0
    get_shared_evaluation_sets = ie.get_shared_evaluation_sets

    def get_shared_evaluation_sets_slowly(*args):
        nonlocal num_calls
        num_calls += 1
        time.sleep(0.1)
        return get_shared_evaluation_sets(*args)

    monkeypatch.setattr(ie, "get_shared_evaluation_sets", get_shared_evaluation_sets_slowly)
    with concurrent.futures.ThreadPoolExecutor(4) as executor:
        reference_sets = list(executor.map(context.get_reference_set, [SPLIT] * 4))
    assert num_calls == 1
    assert all(s is reference_sets[0] for s in reference_sets)
