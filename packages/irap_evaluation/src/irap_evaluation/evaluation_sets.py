"""Evaluation sets: the segments of a split that predictions are scored on, with their labels.

`docs/evaluation.md` defines the reference set, the full set and the model-compatible set.
"""

import dataclasses as dc
import functools
import hashlib
import json
import typing as T

import numpy as np

from irap_data.context_window import ContextWindow
from irap_data.metadata import (
    IGNORE_LABEL_INDEX,
    ClassVocabulary,
    IRAPMetadata,
    compute_label_matrix,
    get_dataset_preset,
    select_preset_split_segments,
)

from .predictions import format_examples
from .sequence_blocks import SegmentPlacement, compute_segment_placement

REFERENCE_SET_NAME = "reference"
FULL_SET_NAME = "full"
MODEL_COMPATIBLE_SET_NAME = "compatible"
#: The names of the sets that are the same for every model (`get_shared_evaluation_sets`).
SHARED_EVALUATION_SET_NAMES = (REFERENCE_SET_NAME, FULL_SET_NAME)

#: How a segment of an evaluation set that the predictions lack is scored:
#: - 'error': not at all. `select_evaluation_sets` refuses predictions that lack segments of their
#:   model-compatible set, and `evaluation.evaluate_predictions` raises an error.
#: - 'invalid': as if every attribute prediction of it were invalid, e.g. for predictions of an
#:   older metadata build, in which the split had other segments.
#: `docs/evaluation.md#missing-segments` gives the reasons.
MissingSegmentPolicy = T.Literal["error", "invalid"]
MISSING_SEGMENT_POLICIES: tuple[str, ...] = T.get_args(MissingSegmentPolicy)


@dc.dataclass(frozen=True)
class EvaluationSet:
    """The labels of the segments that predictions are scored on.

    Attributes:
        dataset: The iRAP release, a key of `irap_data.DATASET_PRESETS`.
        split: The split, e.g. 'val'.
        name: Identifies the set in reports, e.g. `REFERENCE_SET_NAME` (`get_reference_set`),
            `FULL_SET_NAME` (`get_full_set`) or `MODEL_COMPATIBLE_SET_NAME`
            (`get_model_compatible_set`).
        context_offsets: The context offsets that selected the segments, also of a subset
            (see `select_evaluation_subset`). Their span is required (see
            `irap_data.ContextWindow.required`).
        in_split_offsets: The context offsets in the span whose segments are in the split (see
            `irap_data.select_split_segments`).
        vocabulary: The attributes and classes of the dataset.
        segment_ids: (N,) the evaluated segments.
        class_indices: Attribute -> (N,) int64 class indices in `vocabulary` order,
            `IGNORE_LABEL_INDEX` where the segment has no label.
        segment_placement: Where the segments lie along their road sequences, from which the
            bootstrap splits them into sequence blocks
            (`sequence_blocks.SegmentPlacement.get_sequence_blocks`).
    """

    dataset: str
    split: str
    name: str
    context_offsets: tuple[int, ...]
    in_split_offsets: tuple[int, ...]
    vocabulary: ClassVocabulary
    segment_ids: tuple[str, ...]
    class_indices: T.Mapping[str, np.ndarray]
    segment_placement: SegmentPlacement

    def __post_init__(self):
        if self.segment_placement.num_segments != self.num_segments:
            raise ValueError(f"The evaluation set has {self.num_segments} segments, but its"
                             f" placement {self.segment_placement.num_segments}.")

    @property
    def num_segments(self) -> int:
        return len(self.segment_ids)

    @property
    def context_window_description(self) -> str:
        """The offsets that selected the segments, for messages, e.g. 'context offsets
        (0, -1)'."""
        in_split = (f", in-split offsets {self.in_split_offsets}" if self.in_split_offsets
                    else "")
        return f"context offsets {self.context_offsets}{in_split}"

    @property
    def attr_to_num_labeled(self) -> dict[str, int]:
        return {a: int((v != IGNORE_LABEL_INDEX).sum()) for a, v in self.class_indices.items()}

    @functools.cached_property
    def fingerprint(self) -> str:
        """A SHA-256 of everything that scores on the set depend on: its segments, their labels,
        placement, and the classes. It changes e.g. with a new build of the metadata, so it
        tells whether stored scores are of this set."""
        placement = self.segment_placement
        digest = hashlib.sha256()
        # Renaming a key or reordering the hashed values changes every fingerprint, which makes
        # stored scores stale.
        description = {
            "dataset": self.dataset, "split": self.split, "name": self.name,
            "context_offsets": self.context_offsets, "in_split_offsets": self.in_split_offsets,
            "segment_ids": self.segment_ids, "segment_sequence_ids": placement.sequence_ids,
            "attribute_to_irap_codes": self.vocabulary.attribute_to_irap_codes,
            "attributes": list(self.class_indices)}
        digest.update(json.dumps(description, sort_keys=True).encode())
        for values, dtype in ((placement.sequence_piece_indices, "<i8"),
                              (placement.sequence_piece_positions_m, "<f8"),
                              (placement.sequence_piece_lengths_m, "<f8")):
            digest.update(np.asarray(values, dtype=dtype).tobytes())
        for class_indices in self.class_indices.values():
            digest.update(class_indices.astype("<i8").tobytes())
        return digest.hexdigest()


def get_evaluation_set(metadata: IRAPMetadata, dataset: str, split: str,
                       context_window: ContextWindow, name: str) -> EvaluationSet:
    """Select the segments of a split whose `context_window` is complete, with their labels.

    The segments are selected with `irap_data.select_preset_split_segments`. The window of a
    model gives its model-compatible set (`get_model_compatible_set`), the reference window of
    the release the reference set (`get_reference_set`), and the window of offset 0 alone every
    segment of the split that has an image and labels (`get_full_set`).

    Args:
        context_window: A window without optional offsets, e.g. made by
            `irap_data.ContextWindow.required`. Its offsets and in-split offsets become
            `EvaluationSet.context_offsets` and `in_split_offsets`.
        name: See `EvaluationSet.name`.

    Raises:
        ValueError: If `context_window` has optional offsets, which select no segments but
            would be among `EvaluationSet.context_offsets`, or as
            `irap_data.IRAPMetadata.road_id_to_sequence_geometry` does.
    """
    if context_window.has_optional_offsets:
        raise ValueError(f"{context_window} has optional offsets, but the window of an"
                         f" evaluation set has only required ones.")
    selection = select_preset_split_segments(metadata, dataset, split, context_window)
    vocabulary = selection.vocabulary
    labels = compute_label_matrix(selection.segment_id_to_labels, selection.segment_ids,
                                  len(vocabulary.attribute_names))
    return EvaluationSet(
        dataset=dataset, split=split, name=name,
        context_offsets=context_window.offsets,
        in_split_offsets=context_window.in_split_offsets,
        vocabulary=vocabulary,
        segment_ids=selection.segment_ids,
        class_indices={a: labels[:, i] for i, a in enumerate(vocabulary.attribute_names)},
        segment_placement=compute_segment_placement(
            [metadata.sequence_index[s] for s in selection.segment_ids],
            metadata.road_id_to_sequence_geometry))


def get_reference_set(metadata: IRAPMetadata, dataset: str, split: str) -> EvaluationSet:
    """Return the reference set of a split, named `REFERENCE_SET_NAME`, the same for every model.

    It is the evaluation set of the reference window of the release
    (`irap_data.DatasetPreset.reference_context_window`).
    """
    return get_evaluation_set(metadata, dataset, split,
                              get_dataset_preset(dataset).reference_context_window,
                              REFERENCE_SET_NAME)


def get_full_set(metadata: IRAPMetadata, dataset: str, split: str) -> EvaluationSet:
    """Return the full set of a split, named `FULL_SET_NAME`, the same for every model: every
    segment of the split that has an image and labels, the evaluation set of the context offsets
    (0,).

    It contains every other evaluation set of the split.
    """
    return get_evaluation_set(metadata, dataset, split, ContextWindow.required((0,)),
                              FULL_SET_NAME)


def get_shared_evaluation_sets(metadata: IRAPMetadata, dataset: str,
                               split: str) -> dict[str, EvaluationSet]:
    """Return the evaluation sets of a split that are the same for every model, so that models
    can be compared on them, by name (`SHARED_EVALUATION_SET_NAMES`): the reference set and the
    full set."""
    return {REFERENCE_SET_NAME: get_reference_set(metadata, dataset, split),
            FULL_SET_NAME: get_full_set(metadata, dataset, split)}


def get_model_compatible_set(metadata: IRAPMetadata, dataset: str, split: str,
                             context_offsets: T.Sequence[int],
                             in_split_offsets: T.Sequence[int]) -> EvaluationSet:
    """Return the model-compatible set of a split for a model's context offsets and in-split
    offsets (see `PredictionHeader`), named `MODEL_COMPATIBLE_SET_NAME`.

    The window is `irap_data.ContextWindow.required` of the header fields, which requires the
    span of the context offsets and keeps the span of the in-split offsets in the split group.
    So `EvaluationSet.in_split_offsets` lists the context offsets in that span, in the order of
    `context_offsets`, e.g. (0, -1, -4) for the in-split offsets (-4, 0).

    Raises:
        ValueError: If the context offsets have duplicates or an in-split offset is not a
            context offset, or see `get_evaluation_set`.
    """
    return get_evaluation_set(
        metadata, dataset, split,
        ContextWindow.required(context_offsets, in_split_offsets=in_split_offsets),
        MODEL_COMPATIBLE_SET_NAME)


def select_evaluation_subset(evaluation_set: EvaluationSet, is_selected: np.ndarray,
                             name: str) -> EvaluationSet:
    """Select a subset of an evaluation set, e.g. the segments of one region.

    The segments keep their placement, so that the bootstrap resamples them as in the whole set.

    Args:
        is_selected: (N,) bool, True for the segments of the subset.
        name: The name of the subset (see `EvaluationSet.name`).

    Raises:
        ValueError: If `is_selected` is not an (N,) bool array.
    """
    is_selected = np.asarray(is_selected)
    if is_selected.dtype != bool or is_selected.shape != (evaluation_set.num_segments,):
        raise ValueError(f"is_selected must be a bool array of shape"
                         f" {(evaluation_set.num_segments,)}, got {is_selected.dtype}"
                         f" {is_selected.shape}.")
    rows = np.flatnonzero(is_selected)
    return dc.replace(
        evaluation_set, name=name,
        segment_ids=tuple(evaluation_set.segment_ids[i] for i in rows),
        class_indices={a: v[rows] for a, v in evaluation_set.class_indices.items()},
        segment_placement=evaluation_set.segment_placement.select_segments(rows))


@dc.dataclass(frozen=True)
class EvaluationSetSelection:
    """The evaluation sets to score a model on (`select_evaluation_sets`).

    Attributes:
        evaluation_sets: The shared sets that the model is scored on, then its model-compatible
            set if it is scored on it.
        model_compatible_set_name: The name of the set of `evaluation_sets` that has the
            segments of the model-compatible set: `MODEL_COMPATIBLE_SET_NAME`, or the name of
            the shared set that equals it. None if the context offsets are unknown or the set has
            no labels.
        notes: Why sets are left out, and which segments the predictions lack or have in excess.
    """

    evaluation_sets: tuple[EvaluationSet, ...]
    model_compatible_set_name: str | None
    notes: tuple[str, ...]


def select_evaluation_sets(
    predicted_segment_ids: T.Collection[str],
    shared_sets: T.Collection[EvaluationSet],
    model_compatible_set: EvaluationSet | None,
    missing_segment_policy: MissingSegmentPolicy = "error",
) -> EvaluationSetSelection:
    """Select the evaluation sets to score a model on: its model-compatible set, if it is known
    and has other segments than each shared set, and each shared set of which the model predicts
    every segment, or, with `missing_segment_policy='invalid'`, every segment outside the
    model-compatible set.

    So with 'invalid', the segments of its model-compatible set that a model lacks, e.g. those
    that a new metadata build adds, are scored as invalid, while a shared set whose context
    window the model's context offsets do not cover is left out as with 'error'.

    A set without labels, e.g. of an unlabeled split (`irap_data.is_unlabeled_split`), is left
    out, but the predictions must still cover its segments as above.

    Args:
        predicted_segment_ids: The segments that the model predicts.
        shared_sets: See `get_shared_evaluation_sets`.
        model_compatible_set: See `get_model_compatible_set`. None if the model's context
            offsets are unknown.
        missing_segment_policy: See `MissingSegmentPolicy`.

    Raises:
        ValueError: For an unknown `missing_segment_policy`, if segments of
            `model_compatible_set` have no prediction and `missing_segment_policy` is 'error', or
            if `model_compatible_set` is None and segments of each shared set have no prediction.
    """
    if missing_segment_policy not in MISSING_SEGMENT_POLICIES:
        raise ValueError(f"missing_segment_policy must be one of {MISSING_SEGMENT_POLICIES},"
                         f" got {missing_segment_policy!r}.")
    predicted = set(predicted_segment_ids)
    notes = []
    # The segments that the model is expected to predict, so that they are scored as invalid.
    expected = (set(model_compatible_set.segment_ids)
                if model_compatible_set is not None and missing_segment_policy == "invalid"
                else set())
    if model_compatible_set is not None and (missing := [
            s for s in model_compatible_set.segment_ids if s not in predicted]):
        description = (f"No predictions for {len(missing)} of the"
                       f" {model_compatible_set.num_segments} segments of the model-compatible set"
                       f" ({model_compatible_set.context_window_description})")
        if missing_segment_policy == "error":
            raise ValueError(f"{description}, so the predictions are incomplete or of another"
                             f" metadata build.")
        notes.append(f"{description}, e.g. {format_examples(missing)}. They are scored as"
                     f" invalid predictions. The predictions are incomplete or of another"
                     f" metadata build.")
    evaluation_sets = []
    for shared_set in shared_sets:
        if unscored := [s for s in shared_set.segment_ids
                        if s not in predicted and s not in expected]:
            outside = " outside the model-compatible set" if expected else ""
            notes.append(f"No predictions for {len(unscored)} of the {shared_set.num_segments}"
                         f" segments of the {shared_set.name} set"
                         f" ({shared_set.context_window_description}){outside}, so the model is"
                         f" not scored on it.")
        else:
            evaluation_sets.append(shared_set)
    model_compatible_set_name = None
    if model_compatible_set is None:
        if not evaluation_sets:
            raise ValueError(" ".join([
                *notes, "Without context offsets, the model cannot be scored. If its context"
                " window reaches beyond those of these sets, give its context offsets."
                " Otherwise, the file is incomplete or of another metadata build."]))
        notes.append("No context offsets, so the model is not scored on its model-compatible"
                     " set.")
    # A shared set with the segments of the model-compatible set is in `evaluation_sets`, since
    # its unpredicted segments are those of the model-compatible set.
    elif equal_set_names := [s.name for s in evaluation_sets
                             if s.segment_ids == model_compatible_set.segment_ids]:
        model_compatible_set_name = equal_set_names[0]
        notes.append(f"The {model_compatible_set.context_window_description} select the"
                     f" segments of the {model_compatible_set_name} set, so the scores on the"
                     f" model-compatible set are those on the {model_compatible_set_name} set.")
    else:
        evaluation_sets.append(model_compatible_set)
        model_compatible_set_name = MODEL_COMPATIBLE_SET_NAME
    labeled_sets = []
    for evaluation_set in evaluation_sets:
        if any(evaluation_set.attr_to_num_labeled.values()):
            labeled_sets.append(evaluation_set)
        else:
            notes.append(f"The {evaluation_set.name} set has no labels, so the model is not"
                         f" scored on it.")
    if model_compatible_set_name not in {s.name for s in labeled_sets}:
        model_compatible_set_name = None
    candidate_sets = [*shared_sets, *([] if model_compatible_set is None
                                      else [model_compatible_set])]
    in_some_set = {s for evaluation_set in candidate_sets for s in evaluation_set.segment_ids}
    if extra := [s for s in predicted_segment_ids if s not in in_some_set]:
        notes.append(f"{len(extra)} predicted segments are in no evaluation set of the split, e.g."
                     f" {format_examples(extra)}, so they are not scored. The predictions may be"
                     f" of another metadata build.")
    return EvaluationSetSelection(tuple(labeled_sets), model_compatible_set_name, tuple(notes))
