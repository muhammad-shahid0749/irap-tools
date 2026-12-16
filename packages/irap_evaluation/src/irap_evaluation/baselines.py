"""Uninformed baselines: predictions from the class frequencies of the training split, without
images.

- **Prior** (`make_prior_predictions`): the class frequencies as the distribution of every
  segment. Its predicted class is the majority class of the training split.
- **Prior-random** (`make_prior_random_predictions`): hard predictions of classes drawn from the
  class frequencies, one model per seed. The models of several seeds form one method, whose mean
  over models is the mean over draws (`methods.compute_method_metrics`) and whose bootstrap
  intervals include their spread (`bootstrap.compute_bootstrap_intervals`).

`docs/evaluation.md#baselines` gives their expected scores.
"""

import dataclasses as dc
import functools
import typing as T

import numpy as np

from irap_data.metadata import (
    TRAINING_SPLIT,
    ClassVocabulary,
    IRAPMetadata,
    compute_num_segments_per_class,
)

from .evaluation_sets import get_full_set
from .predictions import ModelInfo, PredictionHeader, Predictions

#: The method names of the baselines, which `irap-eval set-method` can change.
PRIOR_METHOD_NAME = "Prior"
PRIOR_RANDOM_METHOD_NAME = "PriorRandom"
#: The context offsets of the baselines: they need no images, so they predict every segment of
#: the full set of a split (`evaluation_sets.get_full_set`).
BASELINE_CONTEXT_OFFSETS = (0,)


@dc.dataclass(frozen=True)
class ClassPrior:
    """The class frequencies of the training split of a dataset, from which the baselines
    predict.

    The attributes without labels in the training split have no frequencies, so the baselines do
    not predict them (`attributes_without_training_labels`).

    Attributes:
        dataset: The dataset, a key of `irap_data.DATASET_PRESETS`.
        vocabulary: The classes of the attributes of the release.
        training_supports: Attribute of `vocabulary` -> (K,) number of labeled training segments
            of each class, in vocabulary order. Stored as int64 arrays.
        class_pseudo_count: The number added to the training support of every class before
            normalizing (`class_frequencies`), e.g. 1 for Laplace's rule of succession, or 0 for
            the frequencies themselves.

    Raises:
        ValueError: If the pseudo count is negative, or `training_supports` lacks an attribute of
            `vocabulary` or does not have one value per class.
    """

    dataset: str
    vocabulary: ClassVocabulary
    training_supports: T.Mapping[str, np.ndarray]
    class_pseudo_count: float = 0.0

    def __post_init__(self):
        if self.class_pseudo_count < 0:
            raise ValueError(f"The class pseudo count must be at least 0, got"
                             f" {self.class_pseudo_count}.")
        if missing := [a for a in self.vocabulary.attribute_names
                       if a not in self.training_supports]:
            raise ValueError(f"No training supports of the attributes {missing}.")
        supports = {a: np.asarray(self.training_supports[a], dtype=np.int64)
                    for a in self.vocabulary.attribute_names}
        if wrong := [a for a, s in supports.items()
                     if s.shape != (len(self.vocabulary.get_irap_codes(a)),)]:
            raise ValueError(f"The training supports of {wrong} do not have one value per class.")
        object.__setattr__(self, "training_supports", supports)

    @property
    def attribute_to_irap_codes(self) -> dict[str, tuple[int, ...]]:
        """The attributes with labels in the training split -> the iRAP codes of their classes,
        in vocabulary order."""
        return {a: self.vocabulary.get_irap_codes(a) for a, s in self.training_supports.items()
                if s.sum()}

    @property
    def attributes_without_training_labels(self) -> tuple[str, ...]:
        return tuple(a for a, s in self.training_supports.items() if not s.sum())

    @functools.cached_property
    def class_frequencies(self) -> dict[str, np.ndarray]:
        """Attribute of `attribute_to_irap_codes` -> (K,) float64 frequencies of its classes in
        the training split, with `class_pseudo_count` added to the support of every class. They
        sum to 1. Without a pseudo count, a class without training segments has frequency 0."""
        c = self.class_pseudo_count
        return {a: (s + c) / (s.sum() + len(s) * c) for a, s in self.training_supports.items()
                if s.sum()}

    def get_classes_without_training_segments(self) -> dict[str, tuple[int, ...]]:
        """Return the iRAP codes of the classes without training segments of each attribute with
        training labels that has some. Without a pseudo count, the prior gives their labels
        probability 0, so its NLL is infinite on a split where they are labeled."""
        codes = {a: tuple(np.asarray(irap_codes)[self.training_supports[a] == 0].tolist())
                 for a, irap_codes in self.attribute_to_irap_codes.items()}
        return {a: c for a, c in codes.items() if c}

    def describe_gaps(self) -> list[str]:
        """Describe what the training split leaves out of the baselines, e.g. for a user: the
        attributes without training labels (`attributes_without_training_labels`) and the
        classes without training segments (`get_classes_without_training_segments`)."""
        notes = []
        if attributes := self.attributes_without_training_labels:
            notes.append(f"Not predicted, since they have no labels in the training split:"
                         f" {', '.join(attributes)}.")
        if classes := self.get_classes_without_training_segments():
            consequence = ("They get probability 0, so the NLL of the prior is infinite on a split"
                           " where they are labeled." if self.class_pseudo_count == 0 else
                           f"They get the pseudo count {self.class_pseudo_count:g}.")
            notes.append(f"Classes without training segments, by iRAP code:"
                         f" {'; '.join(f'{a} {list(c)}' for a, c in classes.items())}."
                         f" {consequence}")
        return notes


def compute_class_prior(metadata: IRAPMetadata, dataset: str,
                        class_pseudo_count: float = 0.0) -> ClassPrior:
    """Make the class prior of the attributes of a release from the full set
    (`evaluation_sets.get_full_set`) of the training split (`irap_data.TRAINING_SPLIT`) of its
    metadata: the segments of the split with an image and labels.

    Raises:
        ValueError: If the metadata has no training split, or see `ClassPrior`.
    """
    if TRAINING_SPLIT not in metadata.splits:
        raise ValueError(f"The metadata of {dataset} in {metadata.metadata_dir} has no training"
                         f" split {TRAINING_SPLIT!r}. Its splits: {sorted(metadata.splits)}.")
    training_set = get_full_set(metadata, dataset, TRAINING_SPLIT)
    vocabulary = training_set.vocabulary
    training_supports = {
        a: compute_num_segments_per_class(class_indices, len(vocabulary.get_irap_codes(a)))
        for a, class_indices in training_set.class_indices.items()}
    return ClassPrior(dataset, vocabulary, training_supports, class_pseudo_count)


def _make_baseline_header(prior: ClassPrior, split: str, method_name: str, seed: int | None,
                          baseline: str) -> PredictionHeader:
    """Make the header of the predictions of a baseline: trained on the training split alone,
    with the description of the baseline in `ModelInfo.details`."""
    details = {"baseline": baseline, "class_pseudo_count": prior.class_pseudo_count,
               "attributes_without_training_labels": list(
                   prior.attributes_without_training_labels)}
    model = ModelInfo(method_name=method_name, training_splits=(TRAINING_SPLIT,),
                      early_stopping_splits=(), seed=seed, other_training_datasets=(),
                      details=details)
    return PredictionHeader(dataset=prior.dataset, split=split, model=model,
                            context_offsets=BASELINE_CONTEXT_OFFSETS)


def make_prior_predictions(prior: ClassPrior, split: str,
                           segment_ids: T.Sequence[str]) -> Predictions:
    """Predict the class frequencies of `prior` as the distribution of every segment of
    `segment_ids`, e.g. those of the full set of `split`, as the method `PRIOR_METHOD_NAME`.

    The predictions are deterministic, but the model has the seed 0, the first model of a
    method, so that it is labeled alike everywhere, also where every model needs a seed, e.g. in
    the archive of the evaluation server. Another seed would give the same predictions.
    """
    num_segments = len(segment_ids)
    return Predictions.from_probabilities(
        _make_baseline_header(prior, split, PRIOR_METHOD_NAME, 0, "prior"),
        prior.attribute_to_irap_codes, segment_ids,
        {a: np.broadcast_to(f, (num_segments, len(f))) for a, f in prior.class_frequencies.items()})


def make_prior_random_predictions(prior: ClassPrior, split: str, segment_ids: T.Sequence[str],
                                  seed: int) -> Predictions:
    """Predict a class drawn from the class frequencies of `prior` for every segment of
    `segment_ids` and attribute, independently, as one model of the method
    `PRIOR_RANDOM_METHOD_NAME`.

    Args:
        seed: The seed of the draws and of the model (`ModelInfo.seed`).
    """
    rng = np.random.default_rng(seed)
    return Predictions.from_class_indices(
        _make_baseline_header(prior, split, PRIOR_RANDOM_METHOD_NAME, seed, "prior_random"),
        prior.attribute_to_irap_codes, segment_ids,
        {a: rng.choice(len(f), size=len(segment_ids), p=f)
         for a, f in prior.class_frequencies.items()})
