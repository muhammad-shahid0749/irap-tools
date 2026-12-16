import dataclasses as dc

import numpy as np
import pytest

from irap_data.metadata import IGNORE_LABEL_INDEX
from irap_evaluation.metric_names import (
    MANUAL_REVIEW_PROPORTION_METRIC,
    add_per_attribute_metric_names,
)
from irap_evaluation.metrics import (
    NUM_CONFIDENCE_BINS,
    ClassificationStatistics,
    ConfidenceKind,
    compute_class_aurocs,
    compute_classification_metrics,
    compute_classification_statistics,
    compute_grouped_metrics,
    compute_manual_review_proportion,
    compute_multi_attribute_metrics,
    compute_review_curve,
    select_metric_attributes,
    sum_statistics,
)


def test_confusion_matrix_metrics_by_hand():
    # Class 2 is neither in the ground truth nor predicted, so the means leave it out.
    confusion_matrix = np.array([[3, 1, 0], [2, 4, 0], [0, 0, 0]])
    metrics = compute_classification_metrics(
        ClassificationStatistics(confusion_matrix), ["P", "R", "mF1", "mP", "A", "n", "MCC"])
    np.testing.assert_allclose(metrics["P"], [3 / 5, 4 / 5, 0])
    np.testing.assert_allclose(metrics["R"], [3 / 4, 4 / 6, 0])
    f1 = [2 * 0.6 * 0.75 / 1.35, 2 * 0.8 * (4 / 6) / (0.8 + 4 / 6)]
    assert metrics["mF1"] == pytest.approx(np.mean(f1))
    assert metrics["mP"] == pytest.approx(0.7)
    assert metrics["A"] == pytest.approx(0.7)
    assert metrics["n"] == 10
    # MCC = (c n - sum_k p_k t_k) / sqrt((n^2 - sum p^2) (n^2 - sum t^2))
    assert metrics["MCC"] == pytest.approx((7 * 10 - (5 * 4 + 5 * 6))
                                           / np.sqrt((100 - 50) * (100 - 52)))
    all_classes = compute_classification_metrics(ClassificationStatistics(confusion_matrix),
                                                 ["mP_all"])
    assert all_classes["mP_all"] == pytest.approx(1.4 / 3)


@pytest.mark.parametrize(("confusion_matrix", "mcc", "kappa"), [
    ([[6, 0], [2, 0]], 0, 0),  # One predicted class.
    ([[6, 2], [0, 0]], np.nan, 0),  # One labeled class.
    ([[8, 0], [0, 0]], np.nan, np.nan),  # The same single labeled and predicted class.
    ([[0, 8], [0, 0]], np.nan, 0),  # Different single labeled and predicted classes.
    ([[0, 0], [0, 0]], np.nan, np.nan)])  # No labels.
def test_mcc_and_kappa_with_one_labeled_or_predicted_class(confusion_matrix, mcc, kappa):
    metrics = compute_classification_metrics(
        ClassificationStatistics(np.array(confusion_matrix)), ["MCC", "kappa"])
    np.testing.assert_equal({n: float(v) for n, v in metrics.items()},
                            {"MCC": mcc, "kappa": kappa})


def test_support_restricted_metrics():
    confusion_matrix = np.array([[6, 0, 0], [0, 4, 1], [0, 0, 1]])
    metrics = compute_classification_metrics(ClassificationStatistics(confusion_matrix),
                                             ["F1", "mF1_supp5", "nc_supp5", "mF1_supp9"])
    assert metrics["nc_supp5"] == 2
    assert metrics["mF1_supp5"] == pytest.approx(metrics["F1"][:2].mean())
    assert np.isnan(metrics["mF1_supp9"])


#: Recall [3/4, 3/6, 0, 0], precision [3/5, 3/4, 0, 0] and support [4, 6, 0, 0]. Class 2 is
#: predicted but never labeled, and class 3 is neither labeled nor predicted.
_CONFUSION_MATRIX_WITH_UNLABELED_CLASSES = np.array(
    [[3, 1, 0, 0], [2, 3, 1, 0], [0, 0, 0, 0], [0, 0, 0, 0]])


def _compute_statistics_with_unlabeled_class():
    """Compute statistics of 3 classes with the class NLL [ln(2) / 2, -ln(0.75), NaN]."""
    targets = np.array([0, 0, 1])
    probs = np.array([[0.5, 0.5, 0], [1.0, 0.0, 0], [0.25, 0.75, 0]])
    return compute_classification_statistics(targets, probs.argmax(1), 3, probs=probs)


def test_minimum_and_maximum_over_classes():
    # The recall 0 of class 2, which is only predicted, counts only in the class set `_lp`.
    metrics = compute_classification_metrics(
        ClassificationStatistics(_CONFUSION_MATRIX_WITH_UNLABELED_CLASSES),
        ["R", "minR", "maxR", "minR_lp", "minR_supp1", "minR_supp5", "maxR_supp5", "minR_supp7"])
    np.testing.assert_allclose(metrics["R"], [3 / 4, 3 / 6, 0, 0])
    assert metrics["minR"] == metrics["minR_supp1"] == pytest.approx(3 / 6)
    assert metrics["maxR"] == pytest.approx(3 / 4)
    assert metrics["minR_lp"] == 0
    assert metrics["minR_supp5"] == metrics["maxR_supp5"] == pytest.approx(3 / 6)
    assert np.isnan(metrics["minR_supp7"])


def test_class_conditions():
    confusion_matrix = _CONFUSION_MATRIX_WITH_UNLABELED_CLASSES
    names = ["nc", "nc_{R>0}", "nc_{R=0}", "nc_supp1_{R=0}", "nc_{supp<5}", "mR_{supp<5}",
             "minR_supp1_{P>0.5}", "minR_{supp>=5}"]
    metrics = compute_classification_metrics(ClassificationStatistics(confusion_matrix), names)
    # Classes 2 and 3 are not labeled.
    assert [metrics[n] for n in names[:5]] == [2, 2, 0, 0, 1]
    assert metrics["minR_{supp>=5}"] == pytest.approx(3 / 6)  # As minR_supp5.
    assert metrics["mR_{supp<5}"] == pytest.approx(3 / 4)
    assert metrics["minR_supp1_{P>0.5}"] == pytest.approx(3 / 6)


def test_class_sets():
    # Class 2 is only predicted, and class 3 neither labeled nor predicted.
    names = ["nc", "nc_lp", "nc_all", "nc_lp_{R=0}", "nc_all_{R=0}", "mR", "mR_lp",
             "mR_lp_{supp<5}", "mR_all", "mR_supp5", "mR_lp_supp5", "mR_all_supp5"]
    metrics = compute_classification_metrics(
        ClassificationStatistics(_CONFUSION_MATRIX_WITH_UNLABELED_CLASSES), names)
    assert [metrics[n] for n in names[:5]] == [2, 3, 4, 1, 2]
    # A support threshold selects labeled classes in every class set.
    assert metrics["mR_supp5"] == metrics["mR_lp_supp5"] == metrics["mR_all_supp5"] == 3 / 6
    assert metrics["mR"] == pytest.approx((3 / 4 + 3 / 6) / 2)
    assert metrics["mR_lp"] == pytest.approx((3 / 4 + 3 / 6) / 3)
    assert metrics["mR_lp_{supp<5}"] == pytest.approx((3 / 4 + 0) / 2)
    assert metrics["mR_all"] == pytest.approx((3 / 4 + 3 / 6) / 4)


def test_class_conditions_on_distribution_metrics_select_labeled_classes():
    metrics = compute_classification_metrics(
        _compute_statistics_with_unlabeled_class(),
        ["nc_{cNLL<0.35}", "nc_{cNLL<0.3}", "mF1_{cNLL<0.3}"])
    assert (metrics["nc_{cNLL<0.35}"], metrics["nc_{cNLL<0.3}"]) == (2, 1)
    assert metrics["mF1_{cNLL<0.3}"] == pytest.approx(1)


def test_minimum_and_maximum_of_class_nll_cover_labeled_classes():
    metrics = compute_classification_metrics(_compute_statistics_with_unlabeled_class(),
                                             ["cNLL", "minNLL", "maxNLL", "mNLL"])
    assert metrics["minNLL"] == pytest.approx(-np.log(0.75))
    assert metrics["maxNLL"] == pytest.approx(np.log(2) / 2)
    assert metrics["mNLL"] == pytest.approx(np.nanmean(metrics["cNLL"]))


def test_statistics_ignore_unlabeled_examples_and_sum_over_groups():
    rng = np.random.default_rng(0)
    targets = rng.integers(-1, 3, size=200)
    probs = rng.dirichlet(np.ones(3), size=200).astype(np.float32)
    groups = rng.integers(0, 7, size=200)
    grouped = compute_classification_statistics(targets, probs.argmax(1), 3, probs=probs,
                                                group_indices=groups, num_groups=7)
    whole = compute_classification_statistics(targets, probs.argmax(1), 3, probs=probs)
    summed = sum_statistics(grouped)
    np.testing.assert_array_equal(summed.confusion_matrix, whole.confusion_matrix)
    np.testing.assert_allclose(summed.nll_sums, whole.nll_sums)
    np.testing.assert_array_equal(summed.confidence_histogram, whole.confidence_histogram)
    np.testing.assert_allclose(summed.calibration_gap_sums, whole.calibration_gap_sums)
    assert whole.confusion_matrix.sum() == (targets != IGNORE_LABEL_INDEX).sum()
    # Every labeled example is a correct or a missed example of its class.
    np.testing.assert_array_equal(
        whole.confidence_histogram[[ConfidenceKind.CORRECT, ConfidenceKind.MISSED]].sum((0, 2)),
        whole.support)
    # Weights of 2 for every group double every count.
    doubled = sum_statistics(grouped, np.full((1, 7), 2))
    np.testing.assert_array_equal(doubled.confusion_matrix[0], 2 * whole.confusion_matrix)
    np.testing.assert_array_equal(doubled.confidence_histogram[0],
                                  2 * whole.confidence_histogram)


def test_weighted_sums_leave_out_infinite_sums_of_undrawn_groups():
    # Group 1 gives its label probability 0, so its NLL sum is infinite.
    targets, groups = np.array([0, 1, 0]), np.array([0, 1, 2])
    probs = np.array([[0.5, 0.5], [1.0, 0.0], [0.25, 0.75]], dtype=np.float32)
    grouped = compute_classification_statistics(targets, probs.argmax(1), 2, probs=probs,
                                                group_indices=groups, num_groups=3)
    weighted = sum_statistics(grouped, np.array([[1, 0, 2], [0, 3, 0]]))
    np.testing.assert_allclose(weighted.nll_sums[0], [np.log(2) - 2 * np.log(0.25), 0])
    np.testing.assert_equal(weighted.nll_sums[1], [0, np.inf])


def test_weighted_groups_select_their_own_classes():
    # Class 1 is labeled only in group 1, which the weighting leaves out, and predicted in group 2.
    grouped = compute_classification_statistics(
        np.array([0, 0, 1, 2, 0]), np.array([0, 0, 1, 2, 1]), 3,
        group_indices=np.array([0, 0, 1, 2, 2]), num_groups=3)
    names = ["mF1", "mF1_lp", "nc", "nc_lp"]
    resampled = compute_grouped_metrics({"a": grouped}, names, np.array([[1, 0, 1]]))
    metrics = {name: resampled.per_attribute[name]["a"] for name in names}
    # F1 of class 0 is 2 * 2 / (3 + 2), of class 1 0 and of class 2 1. Class 1 is not labeled in
    # the resample, but predicted.
    np.testing.assert_allclose(metrics["mF1"], [(4 / 5 + 1) / 2])
    np.testing.assert_allclose(metrics["mF1_lp"], [(4 / 5 + 0 + 1) / 3])
    np.testing.assert_array_equal(metrics["nc"], [2])
    np.testing.assert_array_equal(metrics["nc_lp"], [3])


def test_probabilistic_metrics():
    targets = np.array([0, 0, 1])
    probs = np.array([[0.5, 0.5], [1.0, 0.0], [0.25, 0.75]], dtype=np.float32)
    metrics = compute_classification_metrics(
        compute_classification_statistics(targets, probs.argmax(1), 2, probs=probs),
        ["NLL", "Brier", "mNLL"])
    nll = [np.log(2), 0, -np.log(0.75)]
    assert metrics["NLL"] == pytest.approx(np.mean(nll))
    assert metrics["mNLL"] == pytest.approx(np.mean([np.mean(nll[:2]), nll[2]]))
    assert metrics["Brier"] == pytest.approx(np.mean([0.5, 0, 2 * 0.25 ** 2]))


def test_expected_calibration_error_by_hand():
    # Bins of width 1/15: 0.5 and 0.52 share (7/15, 8/15], 0.9 is in (13/15, 14/15], and 1 in
    # (14/15, 1]. The first bin has one correct prediction of two, the second none of one.
    statistics = _compute_statistics_of_confidences([0, 1, 0, 1], [0, 0, 1, 1],
                                                    [0.5, 0.52, 0.9, 1.0])
    ece = compute_classification_metrics(statistics, ["ECE"])["ECE"]
    assert ece == pytest.approx((abs(1 - (0.5 + 0.52)) + abs(0 - 0.9) + abs(1 - 1)) / 4)


def test_expected_calibration_error_of_calibrated_confidences_is_small():
    rng = np.random.default_rng(0)
    probs = rng.dirichlet(np.ones(4), size=20000)
    targets = (probs.cumsum(1) > rng.random((len(probs), 1))).argmax(1)  # Drawn from probs.
    statistics = compute_classification_statistics(targets, probs.argmax(1), 4, probs=probs)
    assert compute_classification_metrics(statistics, ["ECE"])["ECE"] < 0.02
    overconfident = probs ** 3 / (probs ** 3).sum(1, keepdims=True)
    statistics = compute_classification_statistics(targets, probs.argmax(1), 4,
                                                   probs=overconfident)
    assert compute_classification_metrics(statistics, ["ECE"])["ECE"] > 0.1


def test_hard_statistics_refuse_metrics_of_distributions():
    stats = compute_classification_statistics(np.array([0, 1]), np.array([0, 0]), 2)
    for name in ["NLL", "ECE", MANUAL_REVIEW_PROPORTION_METRIC, "nc_{cNLL>1}"]:
        with pytest.raises(ValueError, match="hard"):
            compute_classification_metrics(stats, [name])
    with pytest.raises(ValueError, match="hard"):
        compute_review_curve(stats)


def _compute_statistics_of_confidences(targets, predicted_indices, confidences, num_classes=2):
    """Compute the statistics of predictions with the given confidences."""
    targets, predicted_indices = np.array(targets), np.array(predicted_indices)
    probs = np.zeros((len(targets), num_classes))
    probs[np.arange(len(targets)), predicted_indices] = confidences
    return compute_classification_statistics(targets, predicted_indices, num_classes,
                                             probs=probs)


def _compute_manual_review_proportion_metric(statistics):
    name = MANUAL_REVIEW_PROPORTION_METRIC
    return compute_classification_metrics(statistics, [name])[name]


def test_review_curve_by_hand():
    # Both examples of class 1 are predicted as class 0, with the second and the fourth lowest
    # confidence of the 10 examples.
    statistics = _compute_statistics_of_confidences(
        targets=[0, 1, 0, 1, 0, 0, 0, 0, 0, 0], predicted_indices=[0] * 10,
        confidences=[0.55, 0.6, 0.65, 0.7, 0.8, 0.85, 0.9, 0.92, 0.95, 0.99])
    curve = compute_review_curve(statistics)
    assert curve.review_proportions.shape == (NUM_CONFIDENCE_BINS + 1,)
    # The points of the curve, without those of empty bins.
    proportions, indices = np.unique(curve.review_proportions, return_index=True)
    np.testing.assert_allclose(proportions, np.arange(11) / 10)
    # With one example of class 1 corrected, its F1 is 2 / 3, and that of class 0 is 16 / 17.
    f1_after_one_correction = (2 / 3 + 16 / 17) / 2
    np.testing.assert_allclose(
        curve.macro_f1[indices],
        [(16 / 18) / 2] * 2 + [f1_after_one_correction] * 2 + [1] * 7)
    np.testing.assert_allclose(curve.accuracy[indices], [0.8] * 2 + [0.9] * 2 + [1] * 7)
    # mF1 reaches 0.9 between the reviewed proportions 0.3 and 0.4.
    expected = 0.3 + 0.1 * (0.9 - f1_after_one_correction) / (1 - f1_after_one_correction)
    assert compute_manual_review_proportion(curve, 0.9) == pytest.approx(expected)
    assert _compute_manual_review_proportion_metric(statistics) == pytest.approx(expected)
    assert compute_manual_review_proportion(curve, 0.4) == 0
    assert compute_manual_review_proportion(curve, 1) == pytest.approx(0.4)


def test_manual_review_proportion_of_equal_confidences_is_that_of_a_review_in_random_order():
    # 2 of 10 examples are wrong: mF1 is ((12 / 14) + (4 / 6)) / 2 before the review.
    statistics = _compute_statistics_of_confidences(
        targets=[0] * 6 + [1] * 4, predicted_indices=[0] * 6 + [1, 1, 0, 0],
        confidences=[1.0] * 10)
    macro_f1 = (12 / 14 + 4 / 6) / 2
    metrics = compute_classification_metrics(statistics,
                                             ["mF1", MANUAL_REVIEW_PROPORTION_METRIC])
    assert metrics["mF1"] == pytest.approx(macro_f1)
    assert metrics[MANUAL_REVIEW_PROPORTION_METRIC] == pytest.approx(
        (0.9 - macro_f1) / (1 - macro_f1))


def test_review_curves_of_the_class_sets_with_classes_that_are_only_predicted():
    statistics = _compute_statistics_of_confidences(
        targets=[0, 0, 0, 0], predicted_indices=[0, 1, 0, 2], confidences=[0.9, 0.5, 0.8, 0.6],
        num_classes=3)
    # Class 0 has F1 2 * 2 / (2 * 2 + 2), and the predicted classes 1 and 2 have F1 0.
    labeled = compute_review_curve(statistics)
    labeled_or_predicted = compute_review_curve(statistics, "labeled_or_predicted")
    assert labeled.macro_f1[0] == pytest.approx(4 / 6)
    assert labeled_or_predicted.macro_f1[0] == pytest.approx((4 / 6) / 3)
    for curve in (labeled, labeled_or_predicted):
        assert curve.macro_f1[-1] == 1
        assert (np.diff(curve.macro_f1) >= 0).all()
    # Classes 1 and 2 count with F1 0 after the review, so mF1 does not reach 0.9.
    all_classes = compute_review_curve(statistics, "all")
    assert all_classes.macro_f1[-1] == pytest.approx(1 / 3)
    assert np.isnan(compute_manual_review_proportion(all_classes, 0.9))
    names = [MANUAL_REVIEW_PROPORTION_METRIC, f"{MANUAL_REVIEW_PROPORTION_METRIC}_lp"]
    metrics = compute_classification_metrics(statistics, names)
    assert [metrics[n] for n in names] == pytest.approx(
        [compute_manual_review_proportion(c, 0.9) for c in (labeled, labeled_or_predicted)])
    assert metrics[names[0]] < metrics[names[1]]


def test_manual_review_proportion_without_review_and_without_examples():
    correct = _compute_statistics_of_confidences([0, 1, 1], [0, 1, 1], [0.7, 0.8, 0.9])
    assert _compute_manual_review_proportion_metric(correct) == 0
    unlabeled = _compute_statistics_of_confidences([IGNORE_LABEL_INDEX] * 2, [0, 1], [0.7, 0.8])
    assert np.isnan(_compute_manual_review_proportion_metric(unlabeled))


def test_batched_review_proportions_equal_separate_computations():
    rng = np.random.default_rng(2)
    targets = rng.integers(0, 3, size=300)
    probs = rng.dirichlet(np.ones(3), size=300).astype(np.float32)
    groups = rng.integers(0, 9, size=300)
    grouped = compute_classification_statistics(targets, probs.argmax(1), 3, probs=probs,
                                                group_indices=groups, num_groups=9)
    weights = rng.multinomial(9, np.full(9, 1 / 9), size=5)
    batched = _compute_manual_review_proportion_metric(sum_statistics(grouped, weights))
    assert batched.shape == (5,)
    for i, group_weights in enumerate(weights):
        single = _compute_manual_review_proportion_metric(sum_statistics(grouped, group_weights))
        assert batched[i] == pytest.approx(single)
    assert 0 < batched.min() and batched.max() < 1


def test_attribute_average_leaves_out_undefined_values():
    defined = ClassificationStatistics(np.array([[3, 1], [1, 3]]))
    # A single ground-truth and predicted class makes MCC undefined (0/0).
    undefined = ClassificationStatistics(np.array([[4, 0], [0, 0]]))
    metrics = compute_multi_attribute_metrics({"x": defined, "y": undefined}, ["aMCC", "MCC"])
    assert np.isnan(metrics.per_attribute["MCC"]["y"])
    assert metrics.aggregates["aMCC"] == pytest.approx(metrics.per_attribute["MCC"]["x"])
    with pytest.raises(ValueError, match="per-class"):
        compute_multi_attribute_metrics({"x": defined}, ["aF1"])


def _to_float_values(metrics):
    return type(metrics)(
        aggregates={n: float(v) for n, v in metrics.aggregates.items()},
        per_attribute={n: {a: float(v) for a, v in values.items()}
                       for n, values in metrics.per_attribute.items()})


def test_select_metric_attributes_equals_computing_on_the_subset():
    # x has an undefined MCC (one class), y an infinite NLL (label probability 0).
    targets = {"x": np.array([0, 0, 0]), "y": np.array([0, 1, 1]), "z": np.array([1, 0, 1])}
    probs = {"x": np.array([[0.9, 0.1], [0.8, 0.2], [0.7, 0.3]]),
             "y": np.array([[1.0, 0.0], [1.0, 0.0], [0.4, 0.6]]),
             "z": np.array([[0.3, 0.7], [0.6, 0.4], [0.5, 0.5]])}
    statistics = {a: compute_classification_statistics(
                      targets[a], probs[a].argmax(1), 2, probs=probs[a].astype(np.float32))
                  for a in targets}
    names = add_per_attribute_metric_names(["amF1", "aMCC", "aNLL"])
    metrics = _to_float_values(compute_multi_attribute_metrics(statistics, names))
    for subset in (["x", "z"], ["y", "z"], ["x"], ["z", "x", "y"]):
        expected = _to_float_values(compute_multi_attribute_metrics(
            {a: s for a, s in statistics.items() if a in subset}, names))
        # Equal values, NaN where undefined.
        np.testing.assert_equal(dc.asdict(select_metric_attributes(metrics, subset)),
                                dc.asdict(expected))
    assert np.isnan(select_metric_attributes(metrics, ["x"]).aggregates["aMCC"])
    assert select_metric_attributes(metrics, ["y", "z"]).aggregates["aNLL"] == np.inf

    with pytest.raises(ValueError, match="At least one"):
        select_metric_attributes(metrics, [])
    with pytest.raises(ValueError, match=r"\['w'\]"):
        select_metric_attributes(metrics, ["x", "w"])
    averages_only = _to_float_values(compute_multi_attribute_metrics(statistics, ["amF1"]))
    with pytest.raises(ValueError, match="add_per_attribute_metric_names"):
        select_metric_attributes(averages_only, ["x"])


def test_attribute_totals_are_sums_of_counts():
    # x: class 0 recalled, class 1 not, class 2 neither labeled nor predicted.
    # y: both classes recalled, class 1 with one labeled example.
    statistics = {
        "x": ClassificationStatistics(np.array([[3, 1, 0], [2, 0, 0], [0, 0, 0]])),
        "y": ClassificationStatistics(np.array([[5, 0], [0, 1]]))}
    names = ["totn", "totnc", "totnc_{R>0}", "totnc_supp1_{R=0}", "totnc_supp2", "anc_{R>0}",
             "amF1"]
    metrics = compute_multi_attribute_metrics(statistics, add_per_attribute_metric_names(names))
    expected = {"totn": 6 + 6, "totnc": 2 + 2, "totnc_{R>0}": 1 + 2, "totnc_supp1_{R=0}": 1 + 0,
                "totnc_supp2": 2 + 1}
    for name, total in expected.items():
        assert metrics.aggregates[name] == total
        assert metrics.aggregates[name].dtype == np.int64
        per_attribute_name = name.removeprefix("tot")
        assert metrics.aggregates[name] == sum(metrics.per_attribute[per_attribute_name].values())
    assert metrics.aggregates["anc_{R>0}"] == pytest.approx(1.5)
    # Over a subset, the totals stay ints.
    x_only = select_metric_attributes(metrics, ["x"])
    assert x_only.aggregates["totnc_{R>0}"] == 1
    assert isinstance(x_only.aggregates["totnc_{R>0}"], int)
    assert x_only.aggregates["anc_{R>0}"] == 1.0
    with pytest.raises(ValueError, match="need several attributes"):
        compute_classification_metrics(statistics["x"], ["totnc_{R>0}"])
    # Batched statistics, e.g. of bootstrap resamples, give batched totals.
    batched = {a: ClassificationStatistics(np.stack([s.confusion_matrix] * 3))
               for a, s in statistics.items()}
    np.testing.assert_array_equal(
        compute_multi_attribute_metrics(batched, ["totnc_{R>0}"]).aggregates["totnc_{R>0}"],
        [3] * 3)


def test_sums_over_classes():
    # Class 2 is neither labeled nor predicted, so it is not selected. R = (3/4, 0).
    targets = np.array([0, 0, 0, 0, 1, 1])
    predicted = np.array([0, 0, 0, 1, 0, 0])
    probs = np.array([[0.9, 0.1, 0.0], [0.8, 0.2, 0.0], [0.6, 0.3, 0.1], [0.4, 0.5, 0.1],
                      [0.7, 0.2, 0.1], [0.5, 0.4, 0.1]])
    statistics = compute_classification_statistics(targets, predicted, 3, probs=probs)
    metrics = compute_classification_metrics(
        statistics, ["R", "cNLL", "sumR", "sumF1", "sumNLL", "sumR_{R>0}", "sumR_{R>1}",
                     "sumNLL_supp3", "sumR_supp10", "mR_supp10"])
    assert metrics["sumR"] == pytest.approx(0.75)
    assert metrics["sumR_{R>0}"] == pytest.approx(0.75)
    # cNLL is NaN for class 2, without examples, which the sum leaves out.
    assert np.isnan(metrics["cNLL"][2])
    assert metrics["sumNLL"] == pytest.approx(np.nansum(metrics["cNLL"]))
    assert metrics["sumNLL_supp3"] == pytest.approx(metrics["cNLL"][0])
    # Without selected classes, a sum is 0 and a mean NaN.
    assert metrics["sumR_{R>1}"] == 0 and metrics["sumR_supp10"] == 0
    assert np.isnan(metrics["mR_supp10"])
    averages = compute_multi_attribute_metrics({"x": statistics}, ["asumR", "sumR"])
    assert averages.aggregates["asumR"] == pytest.approx(0.75)


def test_batched_metrics_equal_separate_computations():
    rng = np.random.default_rng(1)
    matrices = rng.integers(0, 5, size=(4, 3, 3))
    batched = compute_classification_metrics(ClassificationStatistics(matrices), ["mF1", "MCC"])
    for i, matrix in enumerate(matrices):
        single = compute_classification_metrics(ClassificationStatistics(matrix), ["mF1", "MCC"])
        assert batched["mF1"][i] == pytest.approx(single["mF1"])
        assert batched["MCC"][i] == pytest.approx(single["MCC"], nan_ok=True)


# Manual review targets, training supports, AUROC and informedness ###############################

def test_manual_review_proportions_of_several_targets():
    rng = np.random.default_rng(3)
    targets = rng.integers(0, 3, 300)
    probs = rng.dirichlet(np.ones(3), 300)
    probs[np.arange(150), targets[:150]] += 2  # Half of the examples are confidently right.
    probs /= probs.sum(1, keepdims=True)
    statistics = compute_classification_statistics(targets, probs.argmax(1), 3, probs=probs)
    metrics = compute_classification_metrics(statistics, ["MRP80", "MRP90", "MRP95_lp"])
    curve = compute_review_curve(statistics)
    assert metrics["MRP80"] == pytest.approx(compute_manual_review_proportion(curve, 0.8))
    assert metrics["MRP90"] == pytest.approx(compute_manual_review_proportion(curve, 0.9))
    assert metrics["MRP95_lp"] == pytest.approx(compute_manual_review_proportion(
        compute_review_curve(statistics, "labeled_or_predicted"), 0.95))
    assert 0 < metrics["MRP80"] < metrics["MRP90"]


def _compute_pairwise_aurocs(targets: np.ndarray, probs: np.ndarray) -> np.ndarray:
    """Compute the one-vs-rest AUROC of each class by comparing every positive with every
    negative example."""
    is_labeled = targets != IGNORE_LABEL_INDEX
    targets, probs = targets[is_labeled], probs[is_labeled]
    aurocs = []
    for k in range(probs.shape[1]):
        positives, negatives = probs[targets == k, k], probs[targets != k, k]
        if not (len(positives) and len(negatives)):
            aurocs.append(np.nan)
            continue
        differences = positives[:, None] - negatives[None, :]
        aurocs.append(((differences > 0) + 0.5 * (differences == 0)).mean())
    return np.array(aurocs)


@pytest.mark.parametrize("seed", range(3))
def test_aurocs_equal_the_pairwise_computation(seed):
    rng = np.random.default_rng(seed)
    targets = rng.integers(0, 4, 60)
    targets[::7] = IGNORE_LABEL_INDEX
    # Rounded, so that there are ties.
    probs = np.round(rng.dirichlet(np.ones(4), 60), 1)
    probs /= probs.sum(1, keepdims=True)
    np.testing.assert_allclose(compute_class_aurocs(targets, probs),
                               _compute_pairwise_aurocs(targets, probs))


def test_aurocs_by_hand():
    targets = np.array([0, 0, 1, 1, 2])
    probs = np.array([[0.9, 0.1, 0.0], [0.5, 0.5, 0.0], [0.5, 0.5, 0.0], [0.2, 0.8, 0.0],
                      [0.4, 0.4, 0.2]])
    aurocs = compute_class_aurocs(targets, probs)
    # Class 0: positives 0.9 and 0.5 against negatives 0.5, 0.2 and 0.4: 5.5 of 6 pairs.
    assert aurocs[0] == pytest.approx(5.5 / 6)
    # Class 1: positives 0.5 and 0.8 against 0.1, 0.5 and 0.4: 5.5 of 6 pairs.
    assert aurocs[1] == pytest.approx(5.5 / 6)
    assert aurocs[2] == 1
    # A class without positives, or with all labeled examples, has no AUROC.
    assert np.isnan(compute_class_aurocs(np.array([0, 0, 1]), probs[:3])[2])
    assert np.isnan(compute_class_aurocs(np.array([1, 1, IGNORE_LABEL_INDEX]), probs[:3])[1])


def test_informedness_by_hand():
    # Class 0: recall 3/4, 2 of the 6 others predicted as 0. Class 2 has all or none of nothing:
    # it is not labeled, so its informedness is undefined.
    confusion_matrix = np.array([[3, 1, 0], [2, 4, 0], [0, 0, 0]])
    metrics = compute_classification_metrics(ClassificationStatistics(confusion_matrix),
                                             ["J", "mJ", "minJ"])
    assert metrics["J"][0] == pytest.approx(3 / 4 - 2 / 6)
    assert metrics["J"][1] == pytest.approx(4 / 6 - 1 / 4)
    assert np.isnan(metrics["J"][2])
    assert metrics["mJ"] == pytest.approx(np.nanmean(metrics["J"]))
    assert metrics["minJ"] == pytest.approx(np.nanmin(metrics["J"]))
    only_class = compute_classification_metrics(
        ClassificationStatistics(np.array([[5, 0], [0, 0]])), ["J", "mJ"])
    assert np.isnan(only_class["J"]).all() and np.isnan(only_class["mJ"])


@pytest.mark.parametrize("predicted_class", [0, 1, 2])
def test_predictions_that_ignore_the_input_have_auroc_one_half_and_informedness_zero(
        predicted_class):
    rng = np.random.default_rng(0)
    targets = rng.integers(0, 3, 100)
    # The same distribution for every example, whatever its label.
    probs = np.tile(rng.dirichlet(np.ones(3)), (100, 1))
    predicted = np.full(100, predicted_class)
    statistics = compute_classification_statistics(targets, predicted, 3, probs=probs)
    aurocs = compute_class_aurocs(targets, probs)
    np.testing.assert_allclose(aurocs, 0.5)
    metrics = compute_classification_metrics(statistics, ["J", "mJ", "mAUROC"], aurocs)
    np.testing.assert_allclose(metrics["J"], 0, atol=1e-12)
    assert metrics["mAUROC"] == 0.5


def test_auroc_metrics_need_the_aurocs():
    # Also of hard predictions, whose AUROCs are of one-hot distributions.
    statistics = ClassificationStatistics(np.eye(2, dtype=np.int64))
    with pytest.raises(ValueError, match="need the class AUROCs"):
        compute_classification_metrics(statistics, ["mAUROC"])
    assert compute_classification_metrics(statistics, ["mAUROC"], np.array([1.0, 1.0])) == {
        "mAUROC": 1.0}
    # The AUROCs are of the whole set, so batched statistics, e.g. of resamples, are refused.
    batched = ClassificationStatistics(np.stack([statistics.confusion_matrix] * 2))
    with pytest.raises(ValueError, match="unbatched"):
        compute_classification_metrics(batched, ["mAUROC"], np.array([1.0, 1.0]))
