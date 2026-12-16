import typing as T

import pytest

from irap_evaluation.metric_names import (
    KNOWN_BASE_METRICS,
    AttributeAggregation,
    ClassCondition,
    add_per_attribute_metric_names,
    describe_metric,
    get_attribute_aggregate_name,
    get_attribute_average_name,
    get_class_set_metric_name,
    get_irap_metric_names,
    is_count_metric,
    is_lower_better,
    is_per_class_metric,
    parse_metric_name,
    parse_review_target,
)


def test_parse_class_sets():
    assert parse_metric_name("amF1") == ("a", "mF1", "mF1", "labeled", None, None)
    assert parse_metric_name("amF1_lp") == ("a", "mF1_lp", "mF1", "labeled_or_predicted", None,
                                            None)
    assert parse_metric_name("totnc_all_{R=0}") == (
        "tot", "nc_all_{R=0}", "nc", "all", None, ClassCondition("R", "=", 0))
    assert parse_metric_name("aMRP90_lp").class_set == "labeled_or_predicted"
    assert parse_metric_name("mF1_lp_supp5") == (None, "mF1_lp_supp5", "mF1",
                                                 "labeled_or_predicted", 5, None)
    for name in ["A_lp", "NLL_all", "mNLL_lp", "F1_lp", "supp_all"]:
        with pytest.raises(ValueError, match="has none"):
            parse_metric_name(name)
    with pytest.raises(ValueError, match="not a positive integer"):
        parse_metric_name("mF1_supp5_lp")


def test_get_class_set_metric_name():
    assert get_class_set_metric_name("amF1", "labeled_or_predicted") == "amF1_lp"
    assert get_class_set_metric_name("totnc_lp_{R>0}", "all") == "totnc_all_{R>0}"
    assert get_class_set_metric_name("MRP90_all", "labeled") == "MRP90"
    assert get_class_set_metric_name("amF1_supp5", "labeled_or_predicted") == "amF1_lp_supp5"
    assert (get_class_set_metric_name("nc_all_supp1_{R>0.0}", "labeled_or_predicted")
            == "nc_lp_supp1_{R>0.0}")
    # Metrics without a class set keep their names.
    for name in ["aA", "mNLL", "maxBrier_supp5"]:
        assert get_class_set_metric_name(name, "labeled_or_predicted") == name
    with pytest.raises(ValueError, match="Unknown class set"):
        get_class_set_metric_name("mF1", "predicted")


def test_describe_metric_names_the_class_set():
    assert "over labeled classes" in describe_metric("mF1")
    assert "over classes that are labeled or predicted" in describe_metric("amF1_lp")
    assert "the number of all classes" in describe_metric("nc_all")
    assert "classes with at least 5 labeled examples" in describe_metric("mF1_supp5")
    assert "over labeled classes" in describe_metric("mF1_supp1")


def test_add_per_attribute_metric_names():
    assert add_per_attribute_metric_names(["amF1", "aNLL", "mF1", "amF1_supp5"]) == (
        "amF1", "aNLL", "mF1", "amF1_supp5", "NLL", "mF1_supp5")
    assert add_per_attribute_metric_names(["totnc_{R>0}", "anc_{R>0}", "totn", "asumR"]) == (
        "totnc_{R>0}", "anc_{R>0}", "totn", "asumR", "nc_{R>0}", "n", "sumR")


def test_parse_metric_name():
    assert parse_metric_name("amF1_supp10") == ("a", "mF1_supp10", "mF1", "labeled", 10, None)
    assert parse_metric_name("A") == (None, "A", "A", "labeled", None, None)
    assert parse_metric_name("aA").is_attribute_aggregate
    assert not parse_metric_name("A").is_attribute_aggregate
    for name in ["A_supp5", "mF1_suppx", "mF1_supp0", "xyz"]:
        with pytest.raises(ValueError):
            parse_metric_name(name)


def test_attribute_prefixes_are_unambiguous():
    assert not [b for b in KNOWN_BASE_METRICS for p in T.get_args(AttributeAggregation)
                if b.startswith(p)]


def test_parse_attribute_total():
    assert parse_metric_name("totn") == ("tot", "n", "n", "labeled", None, None)
    assert parse_metric_name("totnc_supp1_{R=0}") == (
        "tot", "nc_supp1_{R=0}", "nc", "labeled", 1, ClassCondition("R", "=", 0))
    assert parse_metric_name("totnc_{R>0}").is_attribute_aggregate
    assert parse_metric_name("totnc_{cNLL>1}").needs_distributions
    for name in ["totmF1", "totminR", "totsumR", "totA", "totNLL", "totsupp", "totminR_supp1"]:
        with pytest.raises(ValueError, match="tot applies only to counts"):
            parse_metric_name(name)
    for name in ["atotnc", "totamF1", "tottotn", "aamF1", "atotnc_{R>0}", "totasumR"]:
        with pytest.raises(ValueError, match=r"only one aggregation over attributes \(a or tot\)"):
            parse_metric_name(name)
    for name in ["tot", "totm", "totxyz", "tnc_{R>0}", "sumnc", "summF1", "msumR", "sumsumR"]:
        with pytest.raises(ValueError, match="Unknown metric"):
            parse_metric_name(name)


def test_class_sums():
    assert parse_metric_name("sumR") == (None, "sumR", "sumR", "labeled", None, None)
    assert parse_metric_name("asumF1_supp1_{R>0}") == (
        "a", "sumF1_supp1_{R>0}", "sumF1", "labeled", 1, ClassCondition("R", ">", 0))
    assert parse_metric_name("sumNLL").needs_distributions and is_lower_better("asumBrier")
    assert describe_metric("sumR_supp5") == (
        "Sum of recall over classes (sumR_supp5): the sum of recall over classes with at least 5"
        " labeled examples, 0 if there are none. Higher is better.")
    with pytest.raises(ValueError, match="Unknown metric"):
        parse_metric_name("sumsupp")


def test_parse_class_condition():
    assert parse_metric_name("amF1_supp10_{P<=0.5}") == (
        "a", "mF1_supp10_{P<=0.5}", "mF1", "labeled", 10, ClassCondition("P", "<=", 0.5))
    assert parse_metric_name("nc_{supp<10}").class_condition == ClassCondition("supp", "<", 10)
    assert parse_metric_name("mF1_{cNLL>1}").required_base_metrics == ("mF1", "cNLL")
    for name in ["nc_{R>0,P>0}", "A_{R>0}", "nc_{A>0}", "nc_{R>x}", "nc_R>0}", "mF1_{R>0"]:
        with pytest.raises(ValueError):
            parse_metric_name(name)


def test_describe_class_condition():
    assert describe_metric("nc_{R>0}") == (
        "nc_{R>0}: the number of labeled classes, where recall > 0.")
    assert describe_metric("mF1_{cNLL>=1.5}") == (
        "Macro F1 (mF1_{cNLL>=1.5}): the mean of F1 over labeled classes, where class NLL ≥ 1.5."
        " Higher is better.")


def test_class_extremes():
    assert parse_metric_name("aminR_supp1") == ("a", "minR_supp1", "minR", "labeled", 1, None)
    assert is_lower_better("maxNLL") and not is_lower_better("minF1")
    assert describe_metric("minR_supp5") == (
        "Minimum recall over classes (minR_supp5): the lowest recall among classes with at least 5"
        " labeled examples. Higher is better.")
    with pytest.raises(ValueError):
        parse_metric_name("minA")


def test_get_attribute_average_name():
    assert get_attribute_average_name("mF1_supp10") == "amF1_supp10"
    for name in ["amF1", "xyz"]:
        with pytest.raises(ValueError):
            get_attribute_average_name(name)


def test_get_attribute_aggregate_name():
    assert get_attribute_aggregate_name("nc_{R>0}", "tot") == "totnc_{R>0}"
    assert get_attribute_aggregate_name("n", "a") == "an"
    with pytest.raises(ValueError, match="not a count"):
        get_attribute_aggregate_name("mF1", "tot")
    with pytest.raises(ValueError, match="already"):
        get_attribute_aggregate_name("totnc", "tot")
    with pytest.raises(ValueError, match="Unknown attribute aggregation"):
        get_attribute_aggregate_name("F1", "m")
    with pytest.raises(ValueError, match="Unknown attribute aggregation"):
        get_attribute_aggregate_name("R", "sum")  # A class-level aggregation.


def test_describe_attribute_total():
    assert describe_metric("totnc_{R>0}") == (
        "The total over attributes of nc_{R>0}: the sum of its values of the attributes.\n"
        "nc_{R>0}: the number of labeled classes, where recall > 0.")
    assert describe_metric("amF1").startswith("The mean over attributes of mF1")
    assert (is_count_metric("totnc_{R>0}") and is_count_metric("an")
            and not is_count_metric("mF1"))
    assert not is_lower_better("totnc_{R>0}")


def test_is_lower_better():
    assert [n for n in get_irap_metric_names() if is_lower_better(n)] == [
        "aNLL", "aBrier", "NLL", "Brier"]
    assert is_lower_better("aMRP90") and is_lower_better("ECE")


def test_manual_review_proportion_metric_is_named_after_its_target():
    assert parse_metric_name("aMRP90") == ("a", "MRP90", "MRP90", "labeled", None, None)
    assert "mean of F1 over labeled classes to reach 0.9" in describe_metric("MRP90")


@pytest.mark.parametrize("name, target", [("MRP80", 0.8), ("aMRP75_lp", 0.75), ("MRP1", 0.01),
                                          ("MRP100", 1.0)])
def test_manual_review_proportions_of_any_target(name, target):
    parsed = parse_metric_name(name)
    assert parse_review_target(parsed.base) == target
    assert parsed.generic_base == "MRP<NN>"
    assert parsed.needs_distributions and is_lower_better(name)
    assert f"to reach {target:g}" in describe_metric(name)
    assert parse_review_target("mF1") is None


@pytest.mark.parametrize("name, message", [("MRP101", "Unknown"), ("MRP0", "Unknown"),
                                           ("MRP080", "Unknown"), ("MRP80_supp5", "restricts")])
def test_invalid_manual_review_proportions(name, message):
    with pytest.raises(ValueError, match=message):
        parse_metric_name(name)


def test_the_default_metrics_have_only_mrp90():
    from irap_evaluation.evaluation import get_default_metric_names

    assert not any("MRP" in n for n in get_irap_metric_names())
    assert [n for n in get_default_metric_names("probs") if "MRP" in n] == ["aMRP90", "MRP90"]
    assert not any("AUROC" in n or "J" in n for n in get_default_metric_names("probs"))


def test_auroc_and_informedness_names():
    for name in ("cAUROC", "mAUROC", "amAUROC", "minAUROC", "mF1_{cAUROC<0.7}"):
        parsed = parse_metric_name(name)
        assert parsed.is_of_whole_set and not parsed.needs_distributions
        assert not is_lower_better(name)
    assert is_per_class_metric("cAUROC") and is_per_class_metric("J")
    for name in ("J", "mJ", "amJ", "minJ", "nc_{J>0}"):
        parsed = parse_metric_name(name)
        assert not (parsed.needs_distributions or parsed.is_of_whole_set)
        assert not is_lower_better(name)
    # Like those of cNLL, the aggregations of J and cAUROC are over the labeled classes only.
    for name in ("mJ_lp", "mAUROC_all"):
        with pytest.raises(ValueError, match="class set"):
            parse_metric_name(name)
    assert "Macro informedness" in describe_metric("mJ")
    assert "Macro AUROC" in describe_metric("amAUROC")


def test_get_irap_metric_names_puts_averages_first():
    names = get_irap_metric_names()
    assert names[:5] == ("amF1", "amP", "amR", "aMCC", "aA")
    assert "aNLL" not in get_irap_metric_names(output_kind="hard")
