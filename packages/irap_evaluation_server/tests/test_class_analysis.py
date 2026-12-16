import re
import types

import pytest

from irap_evaluation_server.class_analysis import Confusion, list_class_scores
from irap_evaluation_server.components.analysis_html import make_class_analysis_html
from irap_evaluation_server.prediction_analysis import make_loaded_model


def make_class_report(confusion_matrix, f1, auroc, informedness):
    """Make the class scores of an attribute with the classes 'c0', 'c1', … and the iRAP codes
    1, 2, …

    Args:
        confusion_matrix: Rows are labels, columns are predictions.
    """
    num_classes = len(confusion_matrix)
    return {"irap_codes": list(range(1, num_classes + 1)),
            "values": [f"c{k}" for k in range(num_classes)],
            "support": [sum(row) for row in confusion_matrix], "f1": f1, "auroc": auroc,
            "informedness": informedness, "confusion_matrix": confusion_matrix}


@pytest.fixture
def class_reports():
    return {
        "a": make_class_report([[80, 10, 0], [5, 2, 3], [0, 0, 0]], [0.9, 0.2, 0.0],
                               [0.9, 0.6, None], [0.5, 0.1, None]),
        "b": make_class_report([[40, 10], [0, 50]], [0.8, 0.9], [0.95, 0.95], [0.8, 0.8]),
        "<c>": make_class_report([[30, 0, 0], [3, 3, 14], [10, 0, 40]], [0.7, 0.1, 0.6],
                                 [0.8, 0.55, 0.7], [0.6, -0.05, 0.4])}


def test_list_class_scores(class_reports):
    class_scores = list_class_scores(class_reports)
    # The classes with labels, in the order of the attributes.
    assert [(c.attribute, c.class_index) for c in class_scores] == [
        ("a", 0), ("a", 1), ("b", 0), ("b", 1), ("<c>", 0), ("<c>", 1), ("<c>", 2)]
    rare = class_scores[1]
    assert (rare.irap_code, rare.class_name, rare.support, rare.f1) == (2, "c1", 10, 0.2)
    assert (rare.auroc, rare.informedness) == (0.6, 0.1)
    # Mostly predicted as the first class, then as the unlabeled third one.
    assert (rare.num_missed, rare.largest_confusion) == (8, Confusion(1, "c0", 5))
    without_errors = class_scores[3]
    assert (without_errors.num_missed, without_errors.largest_confusion) == (0, None)


def test_unpredicted_attributes_are_not_listed(class_reports):
    scored = types.SimpleNamespace(scores=types.SimpleNamespace(missing_attributes=("b",)))
    loaded = make_loaded_model(scored, aligned=None, class_reports=class_reports)
    assert {c.attribute for c in loaded.class_scores} == {"a", "<c>"}
    # The class tables of the confusion matrix show the scores of every attribute.
    assert loaded.class_reports == class_reports


def test_class_analysis_table_sorts_and_selects_the_classes(class_reports):
    class_scores = list_class_scores(class_reports)

    def get_rows(class_sort, shown_indices=range(7), selected_index=None):
        table = make_class_analysis_html(class_scores, shown_indices, class_sort, selected_index)
        assert "<c>" not in table  # Escaped.
        return [(int(i), bool(selected))
                for i, selected in re.findall(r'<tr data-class-row="(\d+)"( class=selected)?>',
                                              table)]

    def get_order(class_sort, **kwargs):
        return [i for i, _ in get_rows(class_sort, **kwargs)]

    assert get_order("class") == list(range(7))
    assert get_order("-class") == list(range(6, -1, -1))
    assert get_order("f1") == [5, 1, 6, 4, 2, 0, 3]  # Worst first.
    assert get_order("support") == [0, 2, 3, 6, 4, 5, 1]  # Largest first, ties in their order.
    assert get_order("missed") == [5, 0, 2, 6, 1, 3, 4]
    assert get_order("auroc") == [5, 1, 6, 4, 0, 2, 3]  # Lowest first.
    assert get_order("informedness") == [5, 1, 6, 0, 4, 2, 3]
    # Only the shown classes, e.g. of the selected attributes, with the selected one marked.
    assert get_rows("f1", shown_indices=[0, 1, 5], selected_index=1) == [
        (5, False), (1, True), (0, False)]
