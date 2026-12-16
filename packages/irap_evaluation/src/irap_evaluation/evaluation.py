"""Scoring `Predictions` on an `EvaluationSet`."""

import dataclasses as dc
import typing as T

import numpy as np

from irap_data.attrs import filter_labeled_attrs
from irap_data.metadata import IGNORE_LABEL_INDEX

from .evaluation_sets import MISSING_SEGMENT_POLICIES, EvaluationSet, MissingSegmentPolicy
from .metric_names import (
    MANUAL_REVIEW_PROPORTION_METRIC,
    PER_CLASS_METRICS,
    add_per_attribute_metric_names,
    can_compute_metric,
    get_attribute_average_name,
    get_irap_metric_names,
    is_per_class_metric,
    parse_metric_name,
)
from .metrics import (
    ClassificationStatistics,
    MetricValues,
    ReviewCurve,
    compute_class_aurocs,
    compute_classification_metrics,
    compute_classification_statistics,
    compute_grouped_metrics,
    compute_review_curve,
    map_metric_values,
    sum_statistics,
)
from .predictions import (
    ModelInfo,
    OutputKind,
    PredictionFormatError,
    Predictions,
    add_invalid_attributes,
    add_invalid_segments,
    align_classes,
    select_segments,
    to_class_indices,
)
from .sequence_blocks import DEFAULT_MAX_BLOCK_LENGTH_M

#: How an invalid attribute prediction (`Predictions.is_valid` False) is scored:
#: - 'first_class': as class 0 in the metrics of the predicted classes and as the uniform
#:   distribution in NLL and Brier.
#: - 'exclude': not scored, like a missing label. Results with invalid attribute predictions are
#:   then scored on different segments, so the means over models (`methods`) and the comparisons
#:   of `bootstrap` refuse them.
#: `docs/evaluation.md#invalid-attribute-predictions` gives the reasons.
NullPolicy = T.Literal["first_class", "exclude"]
NULL_POLICIES: tuple[str, ...] = T.get_args(NullPolicy)

#: How an evaluated attribute that the predictions lack is scored:
#: - 'error': not at all, `evaluate_predictions` raises an error.
#: - 'invalid': as if every attribute prediction of it were invalid, so that models that lack
#:   attributes are scored on the same attributes as the others and are not rewarded for leaving
#:   out attributes.
#: `docs/evaluation.md#missing-attributes` gives the reasons.
MissingAttributePolicy = T.Literal["error", "invalid"]
MISSING_ATTRIBUTE_POLICIES: tuple[str, ...] = T.get_args(MissingAttributePolicy)


def select_evaluated_attributes(evaluation_set: EvaluationSet) -> tuple[str, ...]:
    """Select the attributes to score: those of `evaluation_set`, the attributes of its release
    (`irap_data.DatasetPreset.attributes`), that have a label in it."""
    return filter_labeled_attrs(evaluation_set.vocabulary.attribute_names,
                                evaluation_set.attr_to_num_labeled)


def get_default_metric_names(output_kind: OutputKind) -> tuple[str, ...]:
    """Return the metrics that `evaluate_predictions` computes by default: the iRAP protocol
    (`metric_names.get_irap_metric_names`) for the output kind, and for 'probs' also the
    attribute average of the manual review proportion
    (`metric_names.MANUAL_REVIEW_PROPORTION_METRIC`). Each average is followed by its per-attribute
    value (`metric_names.add_per_attribute_metric_names`), so that
    `metrics.select_metric_attributes` can average the metrics over a subset of the attributes."""
    names = get_irap_metric_names(output_kind=output_kind)
    averages = [n for n in names if parse_metric_name(n).is_attribute_aggregate]
    if output_kind == "probs":
        averages.append(get_attribute_average_name(MANUAL_REVIEW_PROPORTION_METRIC))
    return add_per_attribute_metric_names(
        (*averages, *(n for n in names if not parse_metric_name(n).is_attribute_aggregate)))


def check_metric_names(metric_names: T.Iterable[str], output_kind: OutputKind) -> None:
    """Check that `evaluate_predictions` can compute the metrics for predictions of an output
    kind.

    Raises:
        ValueError: For an invalid name (`metric_names.parse_metric_name`), a per-class metric,
            which results do not keep, or a metric that the output kind lacks
            (`metric_names.can_compute_metric`).
    """
    metric_names = list(metric_names)
    if per_class := [n for n in metric_names if is_per_class_metric(n)]:
        raise ValueError(f"Per-class metrics {per_class} are not kept in results, which keep the"
                         f" per-class statistics (see compute_class_metrics).")
    if lacking := [n for n in metric_names if not can_compute_metric(n, output_kind)]:
        raise ValueError(f"Metrics {lacking} need predicted distributions, but the predictions"
                         f" are {output_kind}.")


@dc.dataclass(frozen=True)
class EvaluationResult:
    """Scores of one set of predictions on one evaluation set.

    Attributes:
        model: The model of the evaluated predictions.
        null_policy: See `NullPolicy`.
        max_block_length_m: The maximum length of the sequence blocks of `statistics`.
        statistics: Attribute -> statistics with a leading (G,) axis, one entry per sequence block
            of `evaluation_set.segment_placement.get_sequence_blocks(max_block_length_m)`, from
            which any metric can be recomputed, e.g. for a bootstrap resample. Its keys are the
            evaluated attributes (`attributes`).
        num_invalid: Attribute -> number of labeled segments with an invalid prediction.
        metrics: The scores. The values of `n` and `nc` and their totals over attributes, e.g.
            `totnc_{R>0}`, are ints, the others floats. For per-class metrics, see
            `compute_class_metrics`.
        intervals: `bootstrap.BootstrapInterval`s of the metrics of this model alone, which cover
            the sampling of sequence blocks but not of models (see
            `bootstrap.compute_bootstrap_intervals`), or None.
        missing_attributes: The evaluated attributes that the predictions lack, scored as
            invalid attribute predictions (`MissingAttributePolicy` 'invalid'). `num_invalid`
            counts them too.
        missing_segment_ids: The segments of the evaluation set that the predictions lack, in
            the order of the set, scored as invalid attribute predictions
            (`MissingSegmentPolicy` 'invalid'). `num_invalid` counts them too.
        class_aurocs: Attribute -> (K,) exact AUROC of each class on the whole evaluation set
            (`metrics.compute_class_aurocs`), of one-hot distributions for hard predictions,
            with the invalid attribute predictions scored by the null policy. Unlike
            `statistics`, they cannot be recomputed for a resample.
    """

    model: ModelInfo
    output_kind: OutputKind
    evaluation_set: EvaluationSet
    null_policy: NullPolicy
    max_block_length_m: float
    statistics: T.Mapping[str, ClassificationStatistics]
    num_invalid: T.Mapping[str, int]
    metrics: MetricValues[float]
    class_aurocs: T.Mapping[str, np.ndarray]
    intervals: MetricValues | None = None
    missing_attributes: tuple[str, ...] = ()
    missing_segment_ids: tuple[str, ...] = ()

    @property
    def attributes(self) -> tuple[str, ...]:
        return tuple(self.statistics)

    @property
    def num_blocks(self) -> int:
        """G, the number of sequence blocks of `statistics`."""
        return len(next(iter(self.statistics.values())).confusion_matrix)


def align_to_evaluation_set(
    predictions: Predictions,
    evaluation_set: EvaluationSet,
    attributes: T.Sequence[str],
    *,
    missing_attribute_policy: MissingAttributePolicy = "error",
    missing_segment_policy: MissingSegmentPolicy = "error",
) -> Predictions:
    """Select and order the predictions to match the labels of `evaluation_set`: its segments
    in its order, `attributes`, and the classes of each attribute in the order of its
    vocabulary.

    So `to_class_indices` of the result compares directly with `evaluation_set.class_indices`.
    `evaluate_predictions` scores the predictions aligned this way.

    Args:
        missing_attribute_policy: See `MissingAttributePolicy`.
        missing_segment_policy: See `MissingSegmentPolicy`.

    Raises:
        ValueError: For attributes that are not in the dataset, or an unknown
            `missing_attribute_policy` or `missing_segment_policy`.
        PredictionFormatError: If the release or split differ, an attribute is not predicted
            and `missing_attribute_policy='error'`, the predicted iRAP codes of an attribute
            differ from the dataset's, or a segment of the evaluation set has no prediction and
            `missing_segment_policy='error'`.
    """
    header = predictions.header
    if (header.dataset, header.split) != (evaluation_set.dataset, evaluation_set.split):
        raise PredictionFormatError(
            f"Predictions of {header.dataset}/{header.split} cannot be scored on"
            f" {evaluation_set.dataset}/{evaluation_set.split}.")
    if missing_attribute_policy not in MISSING_ATTRIBUTE_POLICIES:
        raise ValueError(f"missing_attribute_policy must be one of {MISSING_ATTRIBUTE_POLICIES},"
                         f" got {missing_attribute_policy!r}.")
    if missing_segment_policy not in MISSING_SEGMENT_POLICIES:
        raise ValueError(f"missing_segment_policy must be one of {MISSING_SEGMENT_POLICIES},"
                         f" got {missing_segment_policy!r}.")
    if unknown := [a for a in attributes if a not in evaluation_set.vocabulary.attribute_names]:
        raise ValueError(f"Attributes not in the dataset: {unknown}.")
    attribute_to_irap_codes = evaluation_set.vocabulary.restrict_to_attributes(
        attributes).attribute_to_irap_codes
    if missing_attribute_policy == "invalid":
        predictions = add_invalid_attributes(predictions, attribute_to_irap_codes)
    if missing_segment_policy == "invalid":
        predictions = add_invalid_segments(predictions, evaluation_set.segment_ids)
    return select_segments(align_classes(predictions, attribute_to_irap_codes),
                           evaluation_set.segment_ids)


def evaluate_predictions(
    predictions: Predictions,
    evaluation_set: EvaluationSet,
    *,
    attributes: T.Sequence[str] | None = None,
    null_policy: NullPolicy = "first_class",
    missing_attribute_policy: MissingAttributePolicy = "error",
    missing_segment_policy: MissingSegmentPolicy = "error",
    metric_names: T.Sequence[str] | None = None,
    max_block_length_m: float = DEFAULT_MAX_BLOCK_LENGTH_M,
) -> EvaluationResult:
    """Score predictions on every segment of an evaluation set.

    Predictions of other segments, e.g. outside the reference set, are not used.

    Args:
        predictions: Predictions of the same release and split as `evaluation_set`.
        attributes: The attributes to score. None means `select_evaluated_attributes`.
        null_policy: See `NullPolicy`.
        missing_attribute_policy: See `MissingAttributePolicy`.
        missing_segment_policy: See `MissingSegmentPolicy`.
        metric_names: None means `get_default_metric_names` of the output kind of the
            predictions.
        max_block_length_m: The maximum length of the sequence blocks that the statistics are
            grouped by, which the bootstrap resamples
            (`sequence_blocks.SegmentPlacement.get_sequence_blocks`).

    Raises:
        ValueError: As `check_metric_names` does, if there is no attribute to score, if
            `null_policy='exclude'` would leave an attribute without scored segments, since its
            attribute predictions are invalid or missing on every labeled segment, if
            `max_block_length_m` is not positive, and as `align_to_evaluation_set` does.
        PredictionFormatError: See `align_to_evaluation_set`.
    """
    if null_policy not in NULL_POLICIES:
        raise ValueError(f"null_policy must be one of {NULL_POLICIES}, got {null_policy!r}.")
    block_ids, segment_block_indices = evaluation_set.segment_placement.get_sequence_blocks(
        max_block_length_m)
    if metric_names is None:
        metric_names = get_default_metric_names(predictions.output_kind)
    check_metric_names(metric_names, predictions.output_kind)
    attributes = tuple(select_evaluated_attributes(evaluation_set) if attributes is None
                       else attributes)
    if not attributes:
        raise ValueError("There is no attribute to score.")
    missing_attributes = (tuple(a for a in attributes if a not in predictions.attributes)
                          if missing_attribute_policy == "invalid" else ())
    predicted = set(predictions.segment_ids)
    missing_segment_ids = (tuple(s for s in evaluation_set.segment_ids if s not in predicted)
                           if missing_segment_policy == "invalid" else ())
    aligned = align_to_evaluation_set(predictions, evaluation_set, attributes,
                                      missing_attribute_policy=missing_attribute_policy,
                                      missing_segment_policy=missing_segment_policy)
    num_invalid = {attr: int((~aligned.is_valid[attr]
                              & (evaluation_set.class_indices[attr] != IGNORE_LABEL_INDEX)).sum())
                   for attr in attributes}
    if null_policy == "exclude":
        attr_to_num_labeled = evaluation_set.attr_to_num_labeled
        if all_invalid := [a for a in attributes
                           if 0 < num_invalid[a] == attr_to_num_labeled[a]]:
            raise ValueError(f"The attribute predictions of {all_invalid} are invalid or missing"
                             f" on every labeled segment, so null_policy='exclude' would leave"
                             f" them without scored segments. Use null_policy='first_class'.")
    has_probabilities = predictions.output_kind == "probs"
    attr_to_predicted_indices = to_class_indices(aligned)

    def score(attr: str) -> tuple[ClassificationStatistics, np.ndarray]:
        """Return the statistics and the class AUROCs of an attribute, with the invalid attribute
        predictions scored by the null policy."""
        is_valid = aligned.is_valid[attr]
        targets = evaluation_set.class_indices[attr]
        if null_policy == "exclude":
            targets = np.where(is_valid, targets, IGNORE_LABEL_INDEX)
        num_classes = len(aligned.attribute_to_irap_codes[attr])
        # See NullPolicy. The distributions of hard predictions are one-hot.
        predicted_indices = np.where(is_valid, attr_to_predicted_indices[attr], 0)
        probs = np.where(is_valid[:, None], aligned.probs[attr], np.float32(1 / num_classes))
        statistics = compute_classification_statistics(
            targets, predicted_indices, num_classes, probs=probs if has_probabilities else None,
            group_indices=segment_block_indices, num_groups=len(block_ids))
        return statistics, compute_class_aurocs(targets, probs)

    attr_to_scores = {attr: score(attr) for attr in attributes}
    statistics = {attr: s for attr, (s, _) in attr_to_scores.items()}
    class_aurocs = {attr: aurocs for attr, (_, aurocs) in attr_to_scores.items()}
    return EvaluationResult(
        model=predictions.header.model, output_kind=predictions.output_kind,
        evaluation_set=evaluation_set, null_policy=null_policy,
        max_block_length_m=max_block_length_m, statistics=statistics, num_invalid=num_invalid,
        metrics=_compute_result_metrics(statistics, metric_names, class_aurocs),
        class_aurocs=class_aurocs, missing_attributes=missing_attributes,
        missing_segment_ids=missing_segment_ids)


def _compute_result_metrics(statistics: T.Mapping[str, ClassificationStatistics],
                            metric_names: T.Sequence[str],
                            class_aurocs: T.Mapping[str, np.ndarray]) -> MetricValues[float]:
    """Compute `EvaluationResult.metrics` from its statistics and class AUROCs."""
    return map_metric_values(lambda v: np.asarray(v).item(),
                             compute_grouped_metrics(statistics, metric_names,
                                                     class_aurocs=class_aurocs))


def select_result_attributes(result: EvaluationResult,
                             attributes: T.Collection[str]) -> EvaluationResult:
    """Select a subset of the attributes of a result, with the same metrics computed again from
    the statistics, e.g. for intervals of attribute aggregates over the subset.

    The attributes keep the order of `result.attributes`, so that the metrics equal those of
    scoring only the subset. The intervals are None.

    Raises:
        ValueError: If `attributes` is empty or has attributes that `result` does not score.
    """
    if not attributes:
        raise ValueError("At least one attribute is required.")
    if unknown := sorted(set(attributes) - set(result.attributes)):
        raise ValueError(f"Attributes not scored in {result.model.label!r}: {unknown}.")
    selected = [a for a in result.attributes if a in attributes]
    statistics = {a: result.statistics[a] for a in selected}
    class_aurocs = {a: result.class_aurocs[a] for a in selected}
    return dc.replace(
        result, statistics=statistics, num_invalid={a: result.num_invalid[a] for a in selected},
        metrics=_compute_result_metrics(statistics, result.metrics.names, class_aurocs),
        intervals=None,
        missing_attributes=tuple(a for a in result.missing_attributes if a in attributes),
        class_aurocs=class_aurocs)


@dc.dataclass(frozen=True)
class ClassMetrics:
    """Per-class metrics of one attribute on an evaluation set, in vocabulary class order.

    Attributes:
        irap_codes: (K,) the iRAP code of each class.
        values: (K,) the class values, e.g. 'Wide (>= 3.25m)'.
        confusion_matrix: (K, K) int64 counts, rows = ground truth, columns = prediction.
        metrics: Name -> (K,) values, e.g. 'supp', 'P', 'R', 'F1' (see
            `metric_names.PER_CLASS_METRICS`). 'supp', the number of labeled segments of each
            class, is int64, the others float64.
    """

    irap_codes: tuple[int, ...]
    values: tuple[str, ...]
    confusion_matrix: np.ndarray
    metrics: T.Mapping[str, np.ndarray]


def compute_class_metrics(result: EvaluationResult,
                          metric_names: T.Sequence[str] | None = None) -> dict[str, ClassMetrics]:
    """Compute the per-class metrics of each attribute of `result` from its statistics.

    Args:
        metric_names: Per-class metric names. None means 'supp', 'P', 'R', 'F1', 'IoU', 'J' and
            'cAUROC', and also 'cNLL' and 'cBrier' for 'probs' predictions.

    Raises:
        ValueError: For a name that is not a per-class metric, or a metric of predicted
            distributions of hard predictions.
    """
    if metric_names is None:
        metric_names = [n for n in PER_CLASS_METRICS
                        if can_compute_metric(n, result.output_kind)]
    if not_per_class := [n for n in metric_names if not is_per_class_metric(n)]:
        raise ValueError(f"Not per-class metrics: {not_per_class}.")
    vocabulary = result.evaluation_set.vocabulary

    def compute(attr: str) -> ClassMetrics:
        statistics = sum_statistics(result.statistics[attr])
        return ClassMetrics(
            irap_codes=vocabulary.get_irap_codes(attr), values=vocabulary.get_values(attr),
            confusion_matrix=statistics.confusion_matrix,
            metrics=compute_classification_metrics(statistics, metric_names,
                                                   result.class_aurocs[attr]))

    return {attr: compute(attr) for attr in result.attributes}


def compute_review_curves(result: EvaluationResult) -> dict[str, ReviewCurve]:
    """Compute the review curve of each attribute of `result` (`metrics.compute_review_curve`)
    from its statistics, with mF1 over the labeled classes.

    Raises:
        ValueError: For hard predictions.
    """
    return {attr: compute_review_curve(sum_statistics(result.statistics[attr]))
            for attr in result.attributes}
