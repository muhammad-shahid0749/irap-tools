"""Classification metrics of the iRAP evaluation protocol, computed from sufficient statistics.

With means over the classes that are labeled or predicted (the class set `_lp`, see
`metric_names.ClassSet`), the definitions match `vidlu_irap_gaim.metrics.get_irap_metrics`
(`vidlu.metrics` with `ignore_missing_classes=True`), up to float32 rounding, since vidlu
computes some metrics in float32 and this module computes all of them in float64.

Statistics and metrics can carry leading batch dimensions, e.g. one entry per road sequence or
per bootstrap resample, so that many evaluations are computed in one vectorized call.

`metric_names` defines the form of metric names.
"""

import dataclasses as dc
import enum
import typing as T

import numpy as np

from irap_data.metadata import IGNORE_LABEL_INDEX

from .metric_names import (
    CLASS_AGGREGATE_METRICS,
    CLASS_AUROC_METRIC,
    CLASS_COUNT_METRICS,
    CLASS_SELECTION_METRICS,
    NUM_CALIBRATION_BINS,
    PER_CLASS_METRICS,
    PROBABILISTIC_METRICS,
    ClassAggregation,
    ClassSet,
    ComparisonOperator,
    ParsedMetricName,
    parse_metric_name,
    parse_review_target,
)

V = T.TypeVar("V")
U = T.TypeVar("U")

#: H, the number of confidence bins of `ClassificationStatistics.confidence_histogram`. A bin has
#: about 1 / H of the examples, which bounds the error of a manual review proportion
#: (`compute_manual_review_proportion`) against a review in the exact order of the confidences.
NUM_CONFIDENCE_BINS = 50


class ConfidenceKind(enum.IntEnum):
    """The kinds of counts of `ClassificationStatistics.confidence_histogram` for a class. The
    values are the indices on the kind axis of the histogram, so only their order matters."""

    CORRECT = 0  # Examples of the class that are predicted correctly.
    MISSED = 1  # Examples of the class that are predicted as another class.
    WRONGLY_PREDICTED = 2  # Examples of other classes that are predicted as the class.


# Metric values ####################################################################################

@dc.dataclass(frozen=True)
class MetricValues(T.Generic[V]):
    """Values of metrics of several attributes, e.g. scores, intervals or differences.

    Attributes:
        aggregates: Attribute-aggregate name (`a` or `tot` prefix, see
            `metric_names.AttributeAggregation`) -> value.
        per_attribute: Per-attribute name -> attribute -> value.
    """

    aggregates: T.Mapping[str, V]
    per_attribute: T.Mapping[str, T.Mapping[str, V]]

    @property
    def names(self) -> tuple[str, ...]:
        return (*self.aggregates, *self.per_attribute)

    def iterate_values(self) -> T.Iterator[V]:
        """Iterate over the values of the attribute aggregates, then those of each per-attribute
        metric and attribute, in their order."""
        yield from self.aggregates.values()
        for attr_to_value in self.per_attribute.values():
            yield from attr_to_value.values()


def map_metric_values(f: T.Callable[..., U], *values: MetricValues) -> MetricValues[U]:
    """Apply `f` to the corresponding values of each argument, for the names and attributes of
    the first one."""
    first = values[0]
    return MetricValues(
        aggregates={name: f(*(v.aggregates[name] for v in values)) for name in first.aggregates},
        per_attribute={name: {attr: f(*(v.per_attribute[name][attr] for v in values))
                              for attr in attr_to_value}
                       for name, attr_to_value in first.per_attribute.items()})


# Sufficient statistics ############################################################################

@dc.dataclass(frozen=True)
class ClassificationStatistics:
    """Sufficient statistics of the classification results of one attribute.

    All arrays share the leading batch dimensions `...`.

    Attributes:
        confusion_matrix: (..., K, K) int64 example counts, rows = ground truth, columns = the
            predicted class.
        nll_sums: (..., K) float64 sums of the negative log-likelihood `-log p[target]` per
            ground-truth class, or None for hard predictions.
        brier_sums: (..., K) float64 sums of the Brier score `sum_k (p_k - 1[k == target])^2` per
            ground-truth class, or None for hard predictions.
        confidence_histogram: (..., len(`ConfidenceKind`), K, H) int32 example counts by kind,
            class and confidence bin, or None for hard predictions.
            The confidence of an example is the predicted probability of its predicted class. The
            bins are in the order of the confidence, and their edges are quantiles of the
            confidences that the statistics were computed from
            (`compute_classification_statistics`), so histograms of different calls have
            different bins. See `compute_review_curve`.
        calibration_gap_sums: (..., B) float64 sums of `1[predicted == target] - confidence` per
            confidence bin, or None for hard predictions. The B = `NUM_CALIBRATION_BINS` bins have
            equal widths, bin b holds the confidences in (b / B, (b + 1) / B], and bin 0 also 0.
            The expected calibration error `ECE` is the sum of their absolute values, divided by
            the number of examples.
    """

    confusion_matrix: np.ndarray
    nll_sums: np.ndarray | None = None
    brier_sums: np.ndarray | None = None
    confidence_histogram: np.ndarray | None = None
    calibration_gap_sums: np.ndarray | None = None

    def __post_init__(self):
        of_distributions = [f.name for f in dc.fields(self) if f.name != "confusion_matrix"]
        if len({getattr(self, name) is None for name in of_distributions}) != 1:
            raise ValueError(f"The statistics {of_distributions} must all be given or all be"
                             f" None.")

    @property
    def has_probabilities(self) -> bool:
        return self.nll_sums is not None

    @property
    def support(self) -> np.ndarray:
        """(..., K) number of ground-truth examples per class."""
        return self.confusion_matrix.sum(-1)


def _check_class_indices(indices: np.ndarray, name: str, num_classes: int) -> None:
    if len(indices) and (indices.min() < 0 or indices.max() >= num_classes):
        raise ValueError(f"{name} of labeled examples must be class indices in"
                         f" [0, {num_classes}).")


def _assign_confidence_bins(confidences: np.ndarray) -> np.ndarray:
    """Assign each of (N,) confidences to one of `NUM_CONFIDENCE_BINS` bins in the order of the
    confidence, with about the same number of examples in each bin. Equal confidences are in one
    bin, so a bin can have more examples, and others none.

    Returns:
        (N,) int64 bin indices.
    """
    if len(confidences) == 0:
        return np.zeros(0, dtype=np.int64)
    edges = np.quantile(confidences, np.arange(1, NUM_CONFIDENCE_BINS) / NUM_CONFIDENCE_BINS,
                        method="lower")
    return np.searchsorted(edges, confidences, side="left")


def _assign_calibration_bins(confidences: np.ndarray) -> np.ndarray:
    """Assign each of (N,) confidences in [0, 1] to its equal-width bin of
    `ClassificationStatistics.calibration_gap_sums`.

    Returns:
        (N,) int64 bin indices.
    """
    bins = np.ceil(confidences * NUM_CALIBRATION_BINS).astype(np.int64) - 1
    return np.clip(bins, 0, NUM_CALIBRATION_BINS - 1)


def compute_classification_statistics(
    targets: np.ndarray,
    predicted_indices: np.ndarray,
    num_classes: int,
    *,
    probs: np.ndarray | None = None,
    group_indices: np.ndarray | None = None,
    num_groups: int | None = None,
) -> ClassificationStatistics:
    """Compute the statistics of one attribute, optionally per group of examples.

    Args:
        targets: (N,) class indices, with `IGNORE_LABEL_INDEX` for examples to leave out.
        predicted_indices: (N,) predicted class indices, from which the confusion matrix is
            counted. With probabilities, usually their argmax (`predictions.to_class_indices`).
        num_classes: K, the number of classes.
        probs: (N, K) predicted distributions without NaN, from which the statistics of the
            probabilistic metrics are summed and the confidences are taken, or None for hard
            predictions. They need not agree with `predicted_indices`, e.g. for invalid
            predictions (see `evaluation.NullPolicy`).
        group_indices: (N,) group index in [0, num_groups) of each example, or None.
        num_groups: The number of groups, required with `group_indices`.

    Returns:
        Statistics without batch dimensions, or with a leading (num_groups,) dimension if
        `group_indices` is given.
    """
    if probs is not None and probs.shape != (len(targets), num_classes):
        raise ValueError(f"probs must have the shape {(len(targets), num_classes)}, got"
                         f" {probs.shape}.")
    is_labeled = targets != IGNORE_LABEL_INDEX
    targets, predicted_indices = targets[is_labeled], predicted_indices[is_labeled]
    if group_indices is None:
        group_indices, num_groups, batch_shape = np.zeros(len(targets), np.int64), 1, ()
    else:
        if num_groups is None:
            raise ValueError("num_groups is required with group_indices.")
        group_indices, batch_shape = group_indices[is_labeled], (num_groups,)
    _check_class_indices(targets, "Targets", num_classes)
    _check_class_indices(predicted_indices, "Predicted indices", num_classes)

    group_class = group_indices * num_classes + targets
    confusion_matrix = np.bincount(group_class * num_classes + predicted_indices,
                                   minlength=num_groups * num_classes ** 2)
    confusion_matrix = confusion_matrix.reshape(*batch_shape, num_classes, num_classes)
    if probs is None:
        return ClassificationStatistics(confusion_matrix)

    probs = probs[is_labeled].astype(np.float64)
    example_indices = np.arange(len(targets))
    target_probs = probs[example_indices, targets]
    with np.errstate(divide="ignore"):
        nll = -np.log(target_probs)
    # sum_k (p_k - 1[k == target])^2 without the (N, K) one-hot matrix.
    brier = np.einsum("nk,nk->n", probs, probs) - 2 * target_probs + 1

    def sum_per_group_class(values):
        sums = np.bincount(group_class, weights=values, minlength=num_groups * num_classes)
        return sums.reshape(*batch_shape, num_classes)

    confidences = probs[example_indices, predicted_indices]
    bins = _assign_confidence_bins(confidences)
    is_wrong = targets != predicted_indices

    def get_kind_class_bin_indices(kinds, classes):
        return (((group_indices * len(ConfidenceKind) + kinds) * num_classes + classes)
                * NUM_CONFIDENCE_BINS + bins)

    # A wrong example is counted for its class and for the class that it was predicted as.
    confidence_histogram = np.bincount(
        np.concatenate([
            get_kind_class_bin_indices(
                np.where(is_wrong, ConfidenceKind.MISSED, ConfidenceKind.CORRECT), targets),
            get_kind_class_bin_indices(ConfidenceKind.WRONGLY_PREDICTED,
                                       predicted_indices)[is_wrong]]),
        minlength=num_groups * len(ConfidenceKind) * num_classes * NUM_CONFIDENCE_BINS)

    calibration_gap_sums = np.bincount(
        group_indices * NUM_CALIBRATION_BINS + _assign_calibration_bins(confidences),
        weights=~is_wrong - confidences, minlength=num_groups * NUM_CALIBRATION_BINS)
    return ClassificationStatistics(
        confusion_matrix, sum_per_group_class(nll), sum_per_group_class(brier),
        confidence_histogram.astype(np.int32).reshape(*batch_shape, len(ConfidenceKind),
                                                      num_classes, NUM_CONFIDENCE_BINS),
        calibration_gap_sums.reshape(*batch_shape, NUM_CALIBRATION_BINS))


def sum_statistics(statistics: ClassificationStatistics,
                   group_weights: np.ndarray | None = None) -> ClassificationStatistics:
    """Sum grouped statistics over their first batch dimension (the groups).

    Args:
        statistics: Statistics with a leading (G,) group dimension.
        group_weights: (..., G) multiplicity of each group, e.g. how often a bootstrap resample
            draws it, or None to sum each group once.

    Returns:
        Statistics with the batch dimensions `...` of `group_weights`, or without batch
        dimensions if it is None. A group with weight 0 adds nothing, also if its sum is
        infinite, e.g. an NLL sum with a label of probability 0.
    """
    # In float64, which numpy multiplies with BLAS, unlike int64. Counts below 2^53 are exact.
    weights = None if group_weights is None else np.asarray(group_weights, dtype=np.float64)

    def weighted_sum(x):
        if x is None:
            return None
        if weights is None:
            return x.sum(0, dtype=x.dtype)
        x_float = x.astype(np.float64, copy=False)
        if np.issubdtype(x.dtype, np.integer):  # Counts, which are finite.
            return np.tensordot(weights, x_float, axes=(-1, 0)).astype(x.dtype)
        # Only NLL sums can be infinite, and only +inf, since -log p >= 0 for p <= 1.
        is_infinite = x_float == np.inf
        if not is_infinite.any():
            return np.tensordot(weights, x_float, axes=(-1, 0))
        # 0 * inf is NaN, so the infinite sums are added only where their group is drawn.
        weighted = np.tensordot(weights, np.where(is_infinite, 0.0, x_float), axes=(-1, 0))
        num_drawn_infinite = np.tensordot((weights > 0).astype(np.float64),
                                          is_infinite.astype(np.float64), axes=(-1, 0))
        return weighted + np.where(num_drawn_infinite > 0, np.inf, 0.0)

    return ClassificationStatistics(**{f.name: weighted_sum(getattr(statistics, f.name))
                                       for f in dc.fields(statistics)})


# Metrics ##########################################################################################

def _divide(numerator, denominator):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.true_divide(numerator, denominator)


def _compute_masked_mean(values: np.ndarray, mask: np.ndarray, axis: int = -1) -> np.ndarray:
    """Compute the mean over `axis` of the entries where `mask` is True, NaN if there are none."""
    return _divide(np.where(mask, values, 0).sum(axis), mask.sum(axis))


def _compute_mean_over_defined(values: np.ndarray) -> np.ndarray:
    """Compute the mean over the last axis of the entries that are not NaN, NaN if there are
    none."""
    return _compute_masked_mean(values, ~np.isnan(values))


def _aggregate_over_classes(values: np.ndarray, classes: np.ndarray,
                            aggregation: ClassAggregation) -> np.ndarray:
    """Aggregate (..., K) per-class values over the classes where the (..., K) bool `classes` is
    True: (...,). Where there are none, the sum is 0 and the other aggregations are NaN."""
    if aggregation == "m":
        return _compute_masked_mean(values, classes)
    if aggregation == "sum":
        # Not `values * classes`, which is NaN for an unselected class with a NaN value.
        return np.where(classes, values, 0).sum(-1)
    reduce, identity = (np.min, np.inf) if aggregation == "min" else (np.max, -np.inf)
    return np.where(classes.any(-1), reduce(values, -1, where=classes, initial=identity), np.nan)


def _compute_attribute_aggregates(
        aggregate_names: T.Iterable[str],
        per_attribute: T.Mapping[str, T.Mapping[str, T.Any]]) -> dict[str, np.ndarray]:
    """Compute attribute aggregates, e.g. 'amF1' and 'totnc_{R>0}', from `per_attribute`: metric
    name -> attribute -> value, arrays of the same shape. An average is the mean over the
    attributes where its metric is defined, including infinite values, in float64. A total is the
    sum over all attributes, of the dtype of the values, e.g. int64 for counts, and NaN if a value
    is NaN."""
    def compute_aggregate(name: str) -> np.ndarray:
        parsed = parse_metric_name(name)
        values = per_attribute[parsed.name].values()
        if parsed.attribute_aggregation == "tot":
            return np.stack([np.asarray(v) for v in values], -1).sum(-1)
        return _compute_mean_over_defined(
            np.stack([np.asarray(v, dtype=np.float64) for v in values], -1))

    return {name: compute_aggregate(name) for name in aggregate_names}


def _select_class_set(num_actual: np.ndarray, num_predicted: np.ndarray,
                      class_set: ClassSet) -> np.ndarray:
    """Select the classes of a class set (`metric_names.ClassSet`), which aggregations over
    classes and class counts select from, before their restrictions: (..., K) bool."""
    if class_set == "labeled":
        return num_actual > 0
    if class_set == "labeled_or_predicted":
        return num_actual + num_predicted > 0
    if class_set == "all":
        return np.ones_like(num_actual, dtype=bool)
    raise ValueError(f"Unknown class set {class_set!r}.")


def _compute_confusion_matrix_metrics(confusion_matrix: np.ndarray) -> dict[str, np.ndarray]:
    true_positives = np.diagonal(confusion_matrix, axis1=-2, axis2=-1)
    num_actual = confusion_matrix.sum(-1)
    num_predicted = confusion_matrix.sum(-2)
    false_positives = num_predicted - true_positives
    precision = np.nan_to_num(_divide(true_positives, num_predicted))
    recall = np.nan_to_num(_divide(true_positives, num_actual))
    metrics = dict(
        supp=num_actual, P=precision, R=recall,
        F1=np.nan_to_num(_divide(2 * precision * recall, precision + recall)),
        IoU=np.nan_to_num(_divide(true_positives, num_actual + false_positives)))

    n = num_predicted.sum(-1)
    # Informedness, NaN for a class without positives or without negatives.
    num_negative = n[..., None] - num_actual
    metrics["J"] = np.where((num_actual > 0) & (num_negative > 0),
                            recall - _divide(false_positives, num_negative), np.nan)
    num_correct = true_positives.sum(-1)
    metrics["n"] = n
    metrics["A"] = _divide(num_correct, n)
    # Chance-corrected agreement. kappa is NaN (0/0) when every ground-truth and predicted label
    # is the same class, MCC when every ground-truth label is one class.
    n, num_correct = n.astype(np.float64), num_correct.astype(np.float64)
    num_predicted, num_actual = num_predicted.astype(np.float64), num_actual.astype(np.float64)
    agreement_by_chance = (num_predicted * num_actual).sum(-1)
    numerator = num_correct * n - agreement_by_chance
    metrics["kappa"] = _divide(numerator, n ** 2 - agreement_by_chance)
    predicted_variation = n ** 2 - (num_predicted ** 2).sum(-1)
    actual_variation = n ** 2 - (num_actual ** 2).sum(-1)
    # MCC is also 0/0 when every predicted label is one class. It is then 0, the value of random
    # predictions and of kappa. As NaN, attribute averages would leave out the attribute, which
    # would favour models that never predict its rare classes.
    metrics["MCC"] = np.where((predicted_variation == 0) & (actual_variation > 0), 0.0,
                              _divide(numerator, np.sqrt(predicted_variation * actual_variation)))
    return metrics


def _compute_probabilistic_metrics(statistics: ClassificationStatistics) -> dict[str, np.ndarray]:
    """Compute the per-class metrics, NaN for a class without examples, and the scalars of
    predicted distributions."""
    support = statistics.support
    n = support.sum(-1)
    return dict(NLL=_divide(statistics.nll_sums.sum(-1), n),
                Brier=_divide(statistics.brier_sums.sum(-1), n),
                cNLL=_divide(statistics.nll_sums, support),
                cBrier=_divide(statistics.brier_sums, support),
                # sum_b |c_b - s_b| / n, where c_b is the number of correct predictions in the
                # confidence bin b and s_b the sum of its confidences.
                ECE=_divide(np.abs(statistics.calibration_gap_sums).sum(-1), n))


_COMPARISONS: dict[ComparisonOperator, T.Callable[[np.ndarray, float], np.ndarray]] = {
    "<": np.less, "<=": np.less_equal, "=": np.equal, ">=": np.greater_equal, ">": np.greater}


def _select_classes(parsed: ParsedMetricName, class_set_classes: np.ndarray,
                    base_metrics: T.Mapping[str, np.ndarray]) -> np.ndarray:
    """Select the classes of an aggregation over classes or a class count
    (`metric_names.CLASS_SELECTION_METRICS`): (..., K) bool.

    Args:
        class_set_classes: (..., K) bool classes of the class set of `parsed`, without
            restrictions (`_select_class_set`).
        base_metrics: Base metric name -> values, including the support `supp` and the per-class
            metric of the class condition.
    """
    classes = class_set_classes
    if parsed.min_support is not None:
        classes = classes & (base_metrics["supp"] >= parsed.min_support)
    if (condition := parsed.class_condition) is not None:
        classes = classes & _COMPARISONS[condition.operator](
            base_metrics[condition.per_class_metric], condition.threshold)
    return classes


@dc.dataclass(frozen=True)
class ReviewCurve:
    """The scores of one attribute after a simulated review (see `compute_review_curve`), at the
    H + 1 boundaries of the confidence bins: before the review, after the review of each bin, up
    to the review of all examples.

    Attributes:
        review_proportions: (..., H + 1) float64 fraction of the labeled examples that are reviewed,
            from 0 to 1.
        macro_f1: (..., H + 1) float64 mF1 over the class set of the curve after the review,
            which does not decrease along the curve.
        accuracy: (..., H + 1) float64 accuracy after the review.
    """

    review_proportions: np.ndarray
    macro_f1: np.ndarray
    accuracy: np.ndarray


def _count_below_bin_boundaries(counts: np.ndarray) -> np.ndarray:
    """Sum (..., H) counts per bin over the bins below each boundary: (..., H + 1)."""
    num_below = np.zeros((*counts.shape[:-1], counts.shape[-1] + 1), dtype=counts.dtype)
    np.cumsum(counts, -1, out=num_below[..., 1:])
    return num_below


def compute_review_curve(statistics: ClassificationStatistics,
                         class_set: ClassSet = "labeled") -> ReviewCurve:
    """Simulate a review that corrects the predictions in the order of their confidence, the
    least confident first: a reviewed example is predicted as its class.

    The examples of a confidence bin count as reviewed together, so the curve has a point per bin
    boundary, and is taken as linear in the reviewed proportion between two points. A manual
    review proportion for a target (`compute_manual_review_proportion`) therefore differs from that
    of a review in the exact order of the confidences by at most the proportion of the examples in
    one bin, about 1 / `NUM_CONFIDENCE_BINS` unless many confidences are equal.

    Args:
        statistics: Statistics of predicted distributions, with batch dimensions `...`.
        class_set: The classes of mF1 (`metric_names.ClassSet`).

    Returns:
        Arrays with the batch dimensions of `statistics`. Without labeled examples, they are NaN.

    Raises:
        ValueError: For statistics of hard predictions.
    """
    if not statistics.has_probabilities:
        raise ValueError("The review curve needs predicted distributions, but the predictions"
                         " are hard.")
    # (..., K, H) counts of each kind. Below, the classes are the axis -2 of (..., K, H + 1).
    correct, missed, wrongly_predicted = (
        statistics.confidence_histogram[..., kind, :, :]
        for kind in (ConfidenceKind.CORRECT, ConfidenceKind.MISSED,
                     ConfidenceKind.WRONGLY_PREDICTED))
    num_per_bin = correct + missed
    num_actual = num_per_bin.sum(-1, keepdims=True)
    # A reviewed example of a class moves from its false negatives to its true positives, and
    # leaves the false positives of the class that it was predicted as.
    true_positives = correct.sum(-1, keepdims=True) + _count_below_bin_boundaries(missed)
    false_positives = (wrongly_predicted.sum(-1, keepdims=True)
                       - _count_below_bin_boundaries(wrongly_predicted))
    num_predicted = true_positives + false_positives
    # F1 = 2 TP / (2 TP + FN + FP), 0 for a class without true positives.
    f1 = np.nan_to_num(_divide(2 * true_positives, num_actual + num_predicted))
    is_averaged = _select_class_set(num_actual, num_predicted, class_set)
    num_examples = num_actual.sum(-2)
    return ReviewCurve(
        review_proportions=_divide(_count_below_bin_boundaries(num_per_bin.sum(-2)), num_examples),
        macro_f1=_compute_masked_mean(f1, is_averaged, axis=-2),
        accuracy=_divide(true_positives.sum(-2), num_examples))


def compute_manual_review_proportion(curve: ReviewCurve, target_macro_f1: float) -> np.ndarray:
    """Compute the manual review proportion: the smallest reviewed proportion at which the mF1 of
    a review curve reaches a target, linear between the points of the curve.

    Returns:
        (...,) float64, 0 where mF1 reaches the target without a review, and NaN where the curve
        does not reach it, e.g. without labeled examples.
    """
    is_reached = curve.macro_f1 >= target_macro_f1  # False for NaN.
    first_reached = is_reached.argmax(-1)[..., None]
    before = np.maximum(first_reached - 1, 0)

    def take(values, indices):
        return np.take_along_axis(values, indices, -1)[..., 0]

    f1_before = take(curve.macro_f1, before)
    proportion_before = take(curve.review_proportions, before)
    f1_increase = take(curve.macro_f1, first_reached) - f1_before
    # Where the first point of the curve reaches the target, both points are that point, and
    # the proportion is its proportion, 0.
    fraction = np.where(f1_increase > 0, _divide(target_macro_f1 - f1_before, f1_increase), 0.0)
    proportion = proportion_before + fraction * (take(curve.review_proportions, first_reached)
                                                 - proportion_before)
    return np.where(is_reached.any(-1), proportion, np.nan)


def compute_classification_metrics(
    statistics: ClassificationStatistics,
    metric_names: T.Sequence[str],
    class_aurocs: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Compute per-attribute metrics (names without an `a` or `tot` prefix) from the statistics.

    The class set of a mean over classes is that of its name (`metric_names.ClassSet`), selected
    on `statistics`, so that each batch element, e.g. a bootstrap resample, has its own classes.

    Args:
        statistics: Statistics with batch dimensions `...`.
        metric_names: The names to compute.
        class_aurocs: (K,) AUROC of each class (`compute_class_aurocs`) of the predictions that
            `statistics` are of. Required by the metrics of the whole set
            (`metric_names.ParsedMetricName.is_of_whole_set`), e.g. 'mAUROC', which need
            statistics without batch dimensions.

    Returns:
        Name -> an array of shape `...`, or `(..., K)` for a per-class metric.

    Raises:
        ValueError: For an attribute aggregate, a metric of predicted distributions
            (`metric_names.ParsedMetricName.needs_distributions`) of hard predictions, or a
            metric of the whole set without `class_aurocs` of the shape (K,) of unbatched
            statistics.
    """
    parsed = [parse_metric_name(name) for name in metric_names]
    if aggregates := [name for name, p in zip(metric_names, parsed) if p.is_attribute_aggregate]:
        raise ValueError(f"Attribute aggregates {aggregates} need several attributes. See"
                         f" compute_multi_attribute_metrics.")
    distribution_names = [p.name for p in parsed if p.needs_distributions]
    if distribution_names and not statistics.has_probabilities:
        raise ValueError(f"Metrics {distribution_names} need predicted distributions, but the"
                         f" predictions are hard.")
    bases = {base for p in parsed for base in p.required_base_metrics}
    base_metrics = _compute_confusion_matrix_metrics(statistics.confusion_matrix)
    if bases & PROBABILISTIC_METRICS:
        base_metrics.update(_compute_probabilistic_metrics(statistics))
    if whole_set_names := [p.name for p in parsed if p.is_of_whole_set]:
        if class_aurocs is None or np.shape(class_aurocs) != base_metrics["supp"].shape:
            raise ValueError(f"Metrics {whole_set_names} need the class AUROCs of the whole set,"
                             f" of the shape {base_metrics['supp'].shape} of the per-class"
                             f" metrics of unbatched statistics.")
        base_metrics[CLASS_AUROC_METRIC] = np.asarray(class_aurocs)
    num_predicted = statistics.confusion_matrix.sum(-2)
    class_set_to_review_curve: dict[ClassSet, ReviewCurve] = {}

    def select(p: ParsedMetricName) -> np.ndarray:
        if (review_target := parse_review_target(p.base)) is not None:
            if p.class_set not in class_set_to_review_curve:
                class_set_to_review_curve[p.class_set] = compute_review_curve(statistics,
                                                                              p.class_set)
            return compute_manual_review_proportion(class_set_to_review_curve[p.class_set],
                                                    review_target)
        if p.base not in CLASS_SELECTION_METRICS:
            return base_metrics[p.base]
        classes = _select_classes(
            p, _select_class_set(base_metrics["supp"], num_predicted, p.class_set), base_metrics)
        if p.base in CLASS_COUNT_METRICS:
            return classes.sum(-1)
        aggregation, per_class = CLASS_AGGREGATE_METRICS[p.base]
        return _aggregate_over_classes(base_metrics[per_class], classes, aggregation)

    return {p.name: select(p) for p in parsed}


def compute_class_aurocs(targets: np.ndarray, probs: np.ndarray) -> np.ndarray:
    """Compute the exact one-vs-rest AUROC of each class (`metric_names.CLASS_AUROC_METRIC`): the
    probability that a labeled example of the class gets a higher predicted probability of it
    than one of another class, with ties counting half (the Mann–Whitney U statistic over the
    product of the numbers of positives and negatives).

    Args:
        targets: (N,) class indices, `IGNORE_LABEL_INDEX` for examples to leave out.
        probs: (N, K) predicted distributions without NaN.

    Returns:
        (K,) float64, NaN for a class without labeled examples or with all of them.
    """
    is_labeled = targets != IGNORE_LABEL_INDEX
    targets, probs = targets[is_labeled], np.asarray(probs, dtype=np.float64)[is_labeled]
    num_classes = probs.shape[1]
    _check_class_indices(targets, "Targets", num_classes)
    aurocs = np.full(num_classes, np.nan)
    for k in range(num_classes):
        is_positive = targets == k
        num_positive = int(is_positive.sum())
        num_negative = len(targets) - num_positive
        if num_positive == 0 or num_negative == 0:
            continue
        # The ranks of equal values are their mean rank, so that ties count half.
        _, inverse, counts = np.unique(probs[:, k], return_inverse=True, return_counts=True)
        ranks = (np.cumsum(counts) - (counts - 1) / 2)[inverse.reshape(-1)]
        positive_rank_sum = ranks[is_positive].sum()
        aurocs[k] = ((positive_rank_sum - num_positive * (num_positive + 1) / 2)
                     / (num_positive * num_negative))
    return aurocs


def compute_multi_attribute_metrics(
    attribute_to_statistics: T.Mapping[str, ClassificationStatistics],
    metric_names: T.Sequence[str],
    class_aurocs: T.Mapping[str, np.ndarray] | None = None,
) -> MetricValues[np.ndarray]:
    """Compute metrics of several attributes, including aggregates over attributes.

    Args:
        attribute_to_statistics: Statistics of each attribute, all with the same batch
            dimensions `...`.
        metric_names: Metric names (`metric_names.parse_metric_name`).
        class_aurocs: Attribute -> the `class_aurocs` of `compute_classification_metrics`, for
            the attributes of `attribute_to_statistics`, or None.

    Returns:
        Arrays of shape `...`. An attribute average is the mean over the attributes where the
        metric is defined, NaN if it is defined for none. A total over attributes, e.g.
        'totnc_{R>0}', is the sum over the attributes, int64 like the counts.

    Raises:
        ValueError: If there is no attribute, for the aggregate of a per-class metric, or as
            `compute_classification_metrics` does.
    """
    if not attribute_to_statistics:
        raise ValueError("At least one attribute is required.")
    parsed = {name: parse_metric_name(name) for name in metric_names}
    if per_class := [n for n, p in parsed.items()
                     if p.is_attribute_aggregate and p.base in PER_CLASS_METRICS]:
        raise ValueError(f"Cannot aggregate per-class metrics {per_class} over attributes.")
    per_attribute_names = list(dict.fromkeys(p.name for p in parsed.values()))
    attribute_to_metrics = {
        attr: compute_classification_metrics(
            stats, per_attribute_names, None if class_aurocs is None else class_aurocs[attr])
        for attr, stats in attribute_to_statistics.items()}

    per_attribute = {name: {attr: metrics[name] for attr, metrics in attribute_to_metrics.items()}
                     for name in per_attribute_names}
    return MetricValues(
        aggregates=_compute_attribute_aggregates(
            [name for name, p in parsed.items() if p.is_attribute_aggregate], per_attribute),
        per_attribute={name: per_attribute[name] for name, p in parsed.items()
                       if not p.is_attribute_aggregate})


def compute_grouped_metrics(
    statistics: T.Mapping[str, ClassificationStatistics],
    metric_names: T.Sequence[str],
    group_weights: np.ndarray | None = None,
    class_aurocs: T.Mapping[str, np.ndarray] | None = None,
) -> MetricValues[np.ndarray]:
    """Compute metrics from per-group statistics.

    Each weighting, e.g. a bootstrap resample, selects the classes of aggregations over classes
    and of class counts on its own weighted statistics (`compute_classification_metrics`), e.g.
    the labeled classes of the resample.

    Args:
        statistics: Attribute -> statistics with a leading (G,) group axis.
        metric_names: See `compute_multi_attribute_metrics`.
        group_weights: (..., G) multiplicity of each group, or None to count each group once.
        class_aurocs: See `compute_multi_attribute_metrics`. Only without `group_weights`.

    Returns:
        As `compute_multi_attribute_metrics`, with batch dimensions `...`.
    """
    return compute_multi_attribute_metrics(
        {a: sum_statistics(s, group_weights) for a, s in statistics.items()}, metric_names,
        class_aurocs)


def select_metric_names(values: MetricValues[V], names: T.Container[str]) -> MetricValues[V]:
    """Select the values of the metrics in `names`."""
    return MetricValues(
        aggregates={n: v for n, v in values.aggregates.items() if n in names},
        per_attribute={n: v for n, v in values.per_attribute.items() if n in names})


def select_metric_attributes(values: MetricValues[V],
                             attributes: T.Collection[str]) -> MetricValues[V]:
    """Select the metric values of a subset of the attributes, with the attribute aggregates
    computed again over the subset, as `compute_multi_attribute_metrics` computes them.

    The values are numbers, or arrays of the same shape, e.g. resampled values
    (`bootstrap.resample_model_metrics`), whose aggregates are computed elementwise. They must
    have the per-attribute value of each aggregate, e.g. 'mF1' for 'amF1' (see
    `metric_names.add_per_attribute_metric_names`). The attributes keep the order of `values`, so
    that the aggregates equal those of scoring only the subset. A total of ints is an int.

    Raises:
        ValueError: If `attributes` is empty or has attributes without values, or an aggregate
            lacks its per-attribute values.
    """
    if not attributes:
        raise ValueError("At least one attribute is required.")
    if missing := [n for n in values.aggregates
                   if parse_metric_name(n).name not in values.per_attribute]:
        raise ValueError(f"No per-attribute values of the aggregates {missing}. Add them with"
                         f" add_per_attribute_metric_names.")
    if unknown := sorted(a for a in attributes
                         if any(a not in v for v in values.per_attribute.values())):
        raise ValueError(f"Attributes without values of every metric: {unknown}.")
    per_attribute = {name: {a: v for a, v in attr_to_value.items() if a in attributes}
                     for name, attr_to_value in values.per_attribute.items()}
    return MetricValues(
        aggregates={name: aggregate.item() if aggregate.ndim == 0 else aggregate
                    for name, aggregate
                    in _compute_attribute_aggregates(values.aggregates, per_attribute).items()},
        per_attribute=per_attribute)
