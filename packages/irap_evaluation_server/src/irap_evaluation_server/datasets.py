"""The configured datasets: their metadata and the evaluation sets of their splits."""

import dataclasses as dc
import functools
import itertools
import threading
import typing as T
from pathlib import Path

import irap_evaluation as ie
from irap_data.metadata import (
    NO_DATA_PATH,
    IRAPMetadata,
    get_split_group,
    is_unlabeled_split,
    load_irap_metadata,
)

from .config import DEFAULT_PRIVATE_SPLITS, DatasetConfig
from .dataset_statistics import EvaluationSetStatistics, compute_evaluation_set_statistics

#: The names of the evaluation sets that a submission can be scored on.
EVALUATION_SET_NAMES = (*ie.SHARED_EVALUATION_SET_NAMES, ie.MODEL_COMPATIBLE_SET_NAME)

_CachedValue = T.TypeVar("_CachedValue")


def format_offsets(offsets: T.Iterable[int]) -> str:
    """Format offsets in ascending order, with runs of at least 3 consecutive offsets as ranges,
    e.g. '-4, -1, 0' or '-14 to 10'."""
    # The offsets of a run have the same difference to their index.
    runs = [[o for _, o in run] for _, run in itertools.groupby(
        enumerate(sorted(set(offsets))), key=lambda p: p[1] - p[0])]
    return ", ".join(f"{run[0]} to {run[-1]}" if len(run) >= 3 else ", ".join(map(str, run))
                     for run in runs)


def format_context_window(context_offsets: T.Sequence[int] | None,
                          in_split_offsets: T.Sequence[int]) -> str:
    """Format the context offsets and in-split offsets of a model
    (`irap_evaluation.PredictionHeader`), which select its model-compatible set (see
    `format_offsets`), e.g. '-4, -1, 0', '-14 to 10 (in the split: -10 to 10)', or 'unknown' for
    unknown context offsets."""
    if context_offsets is None:
        return "unknown"
    text = format_offsets(context_offsets)
    if not in_split_offsets:
        return text
    return f"{text} (in the split: {format_offsets(in_split_offsets)})"


@dc.dataclass(eq=False)
class DatasetContext:
    """A configured dataset with its metadata and cached evaluation sets.

    The cache is shared by threads, e.g. those that check uploads and the scoring thread.

    Attributes:
        name: The dataset name, a key of `irap_data.DATASET_PRESETS`.
        private_splits: The configured private splits that the dataset has
            (`resolve_private_splits`).
    """

    name: str
    config: DatasetConfig
    metadata: IRAPMetadata
    private_splits: tuple[str, ...]
    #: split -> its shared sets by name (`irap_evaluation.get_shared_evaluation_sets`).
    _shared_set_cache: dict[str, dict[str, ie.EvaluationSet]] = dc.field(
        default_factory=dict, init=False, repr=False)
    #: (split, context offsets, in-split offsets) -> the model-compatible set.
    _model_compatible_set_cache: dict[tuple[str, tuple[int, ...], tuple[int, ...]],
                                      ie.EvaluationSet] = dc.field(
        default_factory=dict, init=False, repr=False)
    #: (splits, shared set name) -> the statistics of the sets of the splits.
    _statistics_cache: dict[tuple[tuple[str, ...], str], EvaluationSetStatistics] = dc.field(
        default_factory=dict, init=False, repr=False)
    #: Held while a cached value is computed, so that concurrent first uses compute it once.
    #: Cached values are read without it, so that a page does not wait for the computation of
    #: another value. Reentrant, so that a computation can use another cached value.
    _cache_lock: threading.RLock = dc.field(default_factory=threading.RLock, init=False,
                                            repr=False)

    @property
    def split_names(self) -> tuple[str, ...]:
        return tuple(self.metadata.splits)

    def is_private_split(self, split: str) -> bool:
        """Return whether the labels and images of a split are kept unseen, e.g. of test.
        Everyone sees its per-attribute and averaged scores, but only admins its per-class
        scores. It is not on the Analysis page, and its images are not served."""
        return split in self.private_splits

    @property
    def labeled_splits(self) -> tuple[str, ...]:
        """The splits that have labels, all but the unlabeled splits."""
        return tuple(s for s in self.metadata.splits if not is_unlabeled_split(s))

    @property
    def public_labeled_splits(self) -> tuple[str, ...]:
        """The splits of the Analysis page: those that are public and have labels."""
        return tuple(s for s in self.labeled_splits if not self.is_private_split(s))

    @functools.cached_property
    def _segment_id_to_split(self) -> dict[str, str]:
        return {segment_id: split for split, segment_ids in self.metadata.splits.items()
                for segment_id in segment_ids}

    def is_public_segment(self, segment_id: str) -> bool:
        """Return whether a segment is in a split that is not private. A segment in no split is
        not public."""
        split = self._segment_id_to_split.get(segment_id)
        return split is not None and not self.is_private_split(split)

    def _check_split(self, split: str) -> None:
        """Raise a ValueError if the dataset has no such split."""
        if split not in self.metadata.splits:
            raise ValueError(f"The dataset {self.name!r} has no split {split!r}. Its splits:"
                             f" {', '.join(self.split_names)}.")

    def _get_cached(self, cache: dict[T.Any, _CachedValue], key: T.Any,
                    compute: T.Callable[[], _CachedValue]) -> _CachedValue:
        """Return `cache[key]`, computed with `compute` on first use."""
        if (value := cache.get(key)) is not None:
            return value
        with self._cache_lock:
            if key not in cache:
                cache[key] = compute()
            return cache[key]

    def get_shared_evaluation_sets(self, split: str) -> dict[str, ie.EvaluationSet]:
        """Return `irap_evaluation.get_shared_evaluation_sets` of a split, computed on first use.

        Raises:
            ValueError: If the dataset has no such split.
        """
        self._check_split(split)
        return self._get_cached(
            self._shared_set_cache, split,
            lambda: ie.get_shared_evaluation_sets(self.metadata, self.name, split))

    def get_reference_set(self, split: str) -> ie.EvaluationSet:
        return self.get_shared_evaluation_sets(split)[ie.REFERENCE_SET_NAME]

    def count_shared_evaluation_set_segments(self, split: str) -> dict[str, int]:
        """Return the number of segments of each shared evaluation set of a split, by name."""
        return {n: s.num_segments for n, s in self.get_shared_evaluation_sets(split).items()}

    def get_evaluation_set_statistics(self, splits: T.Sequence[str],
                                      set_name: str) -> EvaluationSetStatistics:
        """Return the statistics of a shared evaluation set of splits together, e.g. of one split
        (`dataset_statistics.compute_evaluation_set_statistics`), computed on first use.

        Raises:
            ValueError: Without a split, or if the dataset has no such split.
            KeyError: If `set_name` is not in `irap_evaluation.SHARED_EVALUATION_SET_NAMES`.
        """
        splits = tuple(splits)
        # `get_shared_evaluation_sets` checks the splits.
        return self._get_cached(
            self._statistics_cache, (splits, set_name),
            lambda: compute_evaluation_set_statistics(
                [self.get_shared_evaluation_sets(s)[set_name] for s in splits], self.metadata))

    def get_model_compatible_set(self, split: str, context_offsets: T.Sequence[int],
                                 in_split_offsets: T.Sequence[int]) -> ie.EvaluationSet:
        """Return `irap_evaluation.get_model_compatible_set` of a split, computed on first use.

        Raises:
            ValueError: If the dataset has no such split, or an in-split offset is not a context
                offset.
        """
        self._check_split(split)
        context_offsets, in_split_offsets = tuple(context_offsets), tuple(in_split_offsets)
        return self._get_cached(
            self._model_compatible_set_cache, (split, context_offsets, in_split_offsets),
            lambda: ie.get_model_compatible_set(self.metadata, self.name, split,
                                                context_offsets, in_split_offsets))

    def get_submission_evaluation_sets(
            self, split: str, context_offsets: T.Sequence[int] | None,
            in_split_offsets: T.Sequence[int]) -> dict[str, ie.EvaluationSet]:
        """Return the evaluation sets that a submission of a split can be scored on, by name:
        the shared sets, and the model-compatible set if the context offsets are known.

        Args:
            context_offsets, in_split_offsets: Of the submission
                (`irap_evaluation.PredictionHeader`).

        Raises:
            ValueError: See `get_model_compatible_set`.
        """
        name_to_set = dict(self.get_shared_evaluation_sets(split))
        if context_offsets is not None:
            name_to_set[ie.MODEL_COMPATIBLE_SET_NAME] = self.get_model_compatible_set(
                split, context_offsets, in_split_offsets)
        return name_to_set

    def select_evaluation_sets(
            self, predictions: ie.Predictions,
            missing_segment_policy: ie.MissingSegmentPolicy) -> ie.EvaluationSetSelection:
        """Apply `irap_evaluation.select_evaluation_sets` to predictions, with the shared sets
        of their split and the model-compatible set of the context offsets and in-split offsets
        in their header.

        Args:
            missing_segment_policy: `scoring.ScoringSettings.missing_segment_policy`.

        Raises:
            ValueError: If the predictions are of another dataset or of an unknown split, or
                `irap_evaluation.select_evaluation_sets` refuses them.
        """
        header = predictions.header
        if header.dataset != self.name:
            raise ValueError(f"The predictions are of the dataset {header.dataset!r},"
                             f" not {self.name!r}.")
        offsets = header.context_offsets
        return ie.select_evaluation_sets(
            predictions.segment_ids, self.get_shared_evaluation_sets(header.split).values(),
            None if offsets is None else self.get_model_compatible_set(
                header.split, offsets, header.in_split_offsets),
            missing_segment_policy)

    def check_new_predictions(self, predictions: ie.Predictions,
                              missing_segment_policy: ie.MissingSegmentPolicy) -> tuple[str, ...]:
        """Check the contents of predictions that are to be stored: the split names of their
        model (`irap_evaluation.check_split_names`), their attributes and classes
        (`check_predicted_classes`), and their evaluation sets (`select_evaluation_sets`).

        Args:
            missing_segment_policy: See `select_evaluation_sets`.

        Returns:
            The notes of `select_evaluation_sets`, e.g. that the model is not scored on the
            reference set, or that segments are missing.

        Raises:
            irap_evaluation.PredictionFormatError: For an unknown split name, and see
                `check_predicted_classes`.
            ValueError: See `select_evaluation_sets`.
        """
        ie.check_split_names(predictions.header.model, self.split_names)
        self.check_predicted_classes(predictions)
        return self.select_evaluation_sets(predictions, missing_segment_policy).notes

    def find_segment_image(self, segment_id: str) -> Path | None:
        """Find the RGB image of a segment in `config.dataset_dir`, None if the segment has no
        image, the file does not exist, or its path in the metadata leads outside the
        directory."""
        dataset_dir = self.config.dataset_dir
        relative = self.metadata.segment_id_to_data_paths_rel.get(segment_id, {}).get("rgb")
        if relative in (None, NO_DATA_PATH):
            return None
        path = (dataset_dir / relative).resolve()
        return path if path.is_relative_to(dataset_dir.resolve()) and path.is_file() else None

    def check_predicted_classes(self, predictions: ie.Predictions) -> None:
        """Check that the predicted attributes and their iRAP codes are those of the dataset.

        Raises:
            irap_evaluation.PredictionFormatError: If an attribute is unknown or its codes differ.
        """
        attribute_to_irap_codes = self.metadata.vocabulary.attribute_to_irap_codes
        if unknown := [a for a in predictions.attributes if a not in attribute_to_irap_codes]:
            raise ie.PredictionFormatError(f"Attributes unknown in the dataset {self.name!r}:"
                                           f" {unknown}.")
        ie.check_class_codes(predictions,
                             {a: attribute_to_irap_codes[a] for a in predictions.attributes})


def resolve_private_splits(configured: T.Sequence[str] | None,
                           split_names: T.Collection[str]) -> tuple[str, ...]:
    """Return the private splits of a dataset with the given splits.

    Args:
        configured: `DatasetConfig.private_splits`. Without them, the splits of
            `DEFAULT_PRIVATE_SPLITS` that the dataset has.

    Raises:
        ValueError: If a configured split is not one of `split_names`, or the private splits are
            not whole split groups (`irap_data.get_split_group`) among `split_names`, e.g. test
            without unlabeled_test. Otherwise the public road sequences would have gaps, or the
            context frames of public segments would be private.
    """
    if configured is None:
        return tuple(s for s in DEFAULT_PRIVATE_SPLITS if s in split_names)
    if unknown := [s for s in configured if s not in split_names]:
        raise ValueError(f"The private splits {unknown} are not splits of the dataset. Its"
                         f" splits: {', '.join(split_names)}.")
    if missing := sorted({s for p in configured for s in get_split_group(p)
                          if s in split_names and s not in configured}):
        raise ValueError(f"The private splits must be whole split groups, so {missing} must be"
                         f" private too.")
    return tuple(configured)


def load_dataset_contexts(
        datasets: T.Mapping[str, DatasetConfig]) -> dict[str, DatasetContext]:
    """Load the metadata of each dataset.

    Raises:
        ValueError: If a dataset directory does not exist, or see `resolve_private_splits`.
    """
    contexts = {}
    for name, config in datasets.items():
        if not config.dataset_dir.is_dir():
            raise ValueError(f"Dataset {name!r}: the dataset directory {config.dataset_dir} does"
                             f" not exist.")
        metadata = load_irap_metadata(config.dataset_dir)
        try:
            private_splits = resolve_private_splits(config.private_splits, metadata.splits)
        except ValueError as e:
            raise ValueError(f"Dataset {name!r} ({config.dataset_dir}): {e}") from None
        contexts[name] = DatasetContext(name=name, config=config, metadata=metadata,
                                        private_splits=private_splits)
    return contexts
