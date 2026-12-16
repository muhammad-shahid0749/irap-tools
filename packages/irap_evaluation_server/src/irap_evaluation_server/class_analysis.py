"""The classes of the attributes of a model with their scores, for finding the classes that are
hard for the model: how well its predictions tell each class from the other classes of its
attribute, and what the class is confused with.

How well a class is told apart is measured one vs. rest, with the scores `auroc` and
`informedness` of the class reports of irap_evaluation (its per-class metrics `cAUROC` and `J`),
whose values by chance are the same for every class size, unlike F1, which a predictor that
ignores the input already gets between p and 2p / (1 + p) for a class of proportion p.
"""

import dataclasses as dc
import typing as T

import numpy as np


@dc.dataclass(frozen=True)
class Confusion:
    """The segments that are labeled with one class and predicted as another, the class of
    `irap_code` and `class_name`."""

    irap_code: int
    class_name: str
    num_segments: int


@dc.dataclass(frozen=True)
class ClassScores:
    """A class of an attribute that has labeled segments, with the scores of a model.

    Attributes:
        class_index: The index of the class among the classes of the attribute.
        support: The number of segments labeled with the class.
        auroc: The one-vs-rest area under the ROC curve of the predicted probability of the class
            (one-hot for hard predictions): the probability that a segment labeled with the class
            gets a higher probability of it than a segment labeled with another class, with ties
            counting half. It does not depend on a decision threshold.
        informedness: The one-vs-rest informedness (Youden's J) of the predicted classes: the
            recall of the class minus the proportion of the segments of other classes that are
            predicted as it. For hard predictions without invalid ones, `auroc` is
            (1 + informedness) / 2. Both are 0.5 and 0 for every predictor that ignores the
            input, at any proportion of the class, and None for the only labeled class of an
            attribute, which has no other classes to be told from.
        num_missed: The number of segments labeled with the class and predicted as another.
        largest_confusion: The confusion with the class that most of the missed segments are
            predicted as, the first of several such classes. None if no segment is missed.
    """

    attribute: str
    class_index: int
    irap_code: int
    class_name: str
    support: int
    f1: float
    auroc: float | None
    informedness: float | None
    num_missed: int
    largest_confusion: Confusion | None


def list_class_scores(class_reports: T.Mapping[str, T.Mapping[str, T.Any]]) -> list[ClassScores]:
    """List the classes with labeled segments of all attributes of a model, in the order of the
    attributes and their classes.

    Args:
        class_reports: Attribute -> the scores of its classes, the `classes` of an
            `irap_evaluation` report (`evaluation_report.to_json_dict`), whose confusion matrices
            have the labels in rows and count an invalid prediction as the first class.
    """
    class_scores = []
    for attribute, report in class_reports.items():
        confusion_matrix = np.array(report["confusion_matrix"])
        for k, support in enumerate(report["support"]):
            if support == 0:
                continue
            confusions = confusion_matrix[k].copy()
            confusions[k] = 0
            largest_confusion = None
            if confusions.any():
                predicted = int(confusions.argmax())
                largest_confusion = Confusion(report["irap_codes"][predicted],
                                              report["values"][predicted],
                                              int(confusions[predicted]))
            class_scores.append(ClassScores(
                attribute=attribute, class_index=k, irap_code=report["irap_codes"][k],
                class_name=report["values"][k], support=support, f1=report["f1"][k],
                auroc=report["auroc"][k], informedness=report["informedness"][k],
                num_missed=int(confusions.sum()), largest_confusion=largest_confusion))
    return class_scores
