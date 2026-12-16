"""Builders of a small synthetic iRAP-Vietnam metadata directory and of predictions and evaluation
results for it."""

import dataclasses as dc
import json
from pathlib import Path

import numpy as np

from irap_data.attrs import get_attrs_to_include
from irap_data.metadata import DATASET_PRESETS, ClassVocabulary, IRAPMetadata, MetaFiles
from irap_evaluation.evaluation import EvaluationResult, evaluate_predictions
from irap_evaluation.evaluation_sets import EvaluationSet
from irap_evaluation.predictions import (
    ModelInfo,
    PredictionHeader,
    Predictions,
    to_class_indices,
)
from irap_evaluation.sequence_blocks import SegmentPlacement

# Four attributes of the canonical subset and one outside it. The codes of "Lane width" are
# not in ascending order, so class indices differ from code order.
ATTRIBUTE_CODES = {"Carriageway label": [1, 2, 3], "Number of lanes": [1, 2, 3, 4],
                   "Lane width": [3, 2, 1], "Curvature": [1, 2], "Shoulder rumble strips": [1, 2]}
NUM_ROADS, ROAD_LENGTH = 4, 15
SPLIT = "val"
#: The dataset of the synthetic metadata, a Vietnam build for its preset.
DATASET = "iRAP-Vietnam-2026-11-26"
#: The preset of `DATASET` with the canonical attributes of the synthetic metadata, which lacks
#: the others. `use_synthetic_preset` sets it.
SYNTHETIC_PRESET = dc.replace(
    DATASET_PRESETS[DATASET],
    attributes=tuple(a for a in get_attrs_to_include() if a in ATTRIBUTE_CODES))


def use_synthetic_preset(monkeypatch) -> None:
    monkeypatch.setitem(DATASET_PRESETS, DATASET, SYNTHETIC_PRESET)


def make_whole_sequence_placement(sequence_ids: tuple[str, ...]) -> SegmentPlacement:
    """Make a placement of segments of road sequences, in which each sequence is one block: every
    segment at 0 in one sequence piece of length 0."""
    num_segments = len(sequence_ids)
    return SegmentPlacement(sequence_ids, np.zeros(num_segments, dtype=np.int64),
                            np.zeros(num_segments), np.zeros(num_segments))


def _write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj), encoding="utf-8")


def write_metadata_dir(path: Path, num_training_roads: int = 0) -> Path:
    """Write metadata of NUM_ROADS roads of ROAD_LENGTH segments in the 'val' split, and of
    `num_training_roads` more in the 'train' split, if any.

    'Curvature' is missing (-1) in every fifth segment.
    """
    rng = np.random.default_rng(0)
    path.mkdir(parents=True, exist_ok=True)
    road_to_seq = {f"road{r}": [f"{r}{i:03d}" for i in range(ROAD_LENGTH)]
                   for r in range(NUM_ROADS + num_training_roads)}
    segments = [sid for seq in road_to_seq.values() for sid in seq]
    split_to_roads = {SPLIT: list(road_to_seq)[:NUM_ROADS],
                      **({"train": list(road_to_seq)[NUM_ROADS:]} if num_training_roads else {})}
    _write_json(path / MetaFiles.ATTRIBUTE_METADATA, {
        "attribute_to_idx": {a: i for i, a in enumerate(ATTRIBUTE_CODES)},
        "attribute_value_to_irap_number": {a: {f"{a} {c}": c for c in codes}
                                           for a, codes in ATTRIBUTE_CODES.items()}})
    _write_json(path / MetaFiles.SEGMENT_ID_TO_DATA_PATHS,
                {sid: {"rgb": f"FRAMES/road/{sid}.png"} for sid in segments})

    def road_data(road: int, position: int):
        codes = {a: int(rng.choice(c)) for a, c in ATTRIBUTE_CODES.items()}
        if position % 5 == 0:
            codes["Curvature"] = -1
        return {"section": f"section{road}", "distance_km": 0.02 * position, "length_km": 0.02,
                "lat": 45.0 + 0.001 * position, "lon": 16.0 + road, "comments": "",
                "required_attributes": codes}

    _write_json(path / MetaFiles.SEGMENT_ID_TO_ROAD_DATA,
                {sid: road_data(r, i) for r, seq in enumerate(road_to_seq.values())
                 for i, sid in enumerate(seq)})
    _write_json(path / MetaFiles.ROAD_ID_TO_SEGMENT_ID_SEQUENCE, road_to_seq)
    _write_json(path / MetaFiles.SPLITS, {
        split: [sid for road in roads for sid in road_to_seq[road]]
        for split, roads in split_to_roads.items()})
    return path


def make_predictions(vocabulary: ClassVocabulary, segment_ids, *, name: str, seed: int,
                     model_seed: int | None = None, training_splits=(), early_stopping_splits=(),
                     context_offsets=(0, -1), reverse_classes: bool = False):
    """Make random predictions of every attribute, optionally with the class order reversed.

    Args:
        name: `ModelInfo.method_name`.
        seed: Seed of the random predictions.
        model_seed: `ModelInfo.seed`, which identifies the model among those of the method.
    """
    rng = np.random.default_rng(seed)
    attribute_to_irap_codes = vocabulary.attribute_to_irap_codes
    if reverse_classes:
        attribute_to_irap_codes = {a: codes[::-1] for a, codes in attribute_to_irap_codes.items()}
    model = ModelInfo(method_name=name, training_splits=training_splits,
                      early_stopping_splits=early_stopping_splits, seed=model_seed,
                      other_training_datasets=())
    header = PredictionHeader(dataset=DATASET, split=SPLIT, model=model,
                              context_offsets=context_offsets)
    logits = {a: 3 * rng.normal(size=(len(segment_ids), len(codes)))
              for a, codes in attribute_to_irap_codes.items()}
    return Predictions.from_logits(header, attribute_to_irap_codes, segment_ids, logits)


def invalidate_attribute_predictions(predictions: Predictions, attr: str,
                                     is_valid: np.ndarray) -> Predictions:
    """Return `predictions` with the predictions of `attr` invalid (NaN) where `is_valid` is
    False."""
    probs = np.where(is_valid[:, None], predictions.probs[attr], np.nan).astype(np.float32)
    return dc.replace(predictions, probs={**predictions.probs, attr: probs})


def to_hard_predictions(predictions: Predictions) -> Predictions:
    """Convert `predictions` to hard predictions of the predicted classes."""
    return Predictions.from_class_indices(
        predictions.header, predictions.attribute_to_irap_codes, predictions.segment_ids,
        to_class_indices(predictions))


def evaluate_models(metadata: IRAPMetadata, evaluation_set: EvaluationSet, name: str,
                    prediction_seeds) -> list[EvaluationResult]:
    """Evaluate models with seeds 0, 1, ... of random predictions with `prediction_seeds`."""
    segments = list(metadata.splits[SPLIT])
    return [evaluate_predictions(make_predictions(metadata.vocabulary, segments, name=name,
                                                  seed=s, model_seed=i), evaluation_set)
            for i, s in enumerate(prediction_seeds)]


def with_model(result: EvaluationResult, method_name: str, seed=None,
               early_stopping_splits=()) -> EvaluationResult:
    return dc.replace(result, model=ModelInfo(method_name, result.model.training_splits,
                                              early_stopping_splits, seed,
                                              other_training_datasets=()))
