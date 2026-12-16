"""The uninformed baselines of a dataset (`irap_evaluation.baselines`), stored as models: one model
of the method `irap_evaluation.PRIOR_METHOD_NAME`, with the seed 0, and `NUM_PRIOR_RANDOM_MODELS`
models of `irap_evaluation.PRIOR_RANDOM_METHOD_NAME`, with the seeds 0, 1, …, each with a file of
every labeled split but the training split (`list_baseline_splits`).

They are made from the class frequencies of the training split, with the pseudo count
`CLASS_PSEUDO_COUNT`, and stored together (`archive.apply_planned_model_updates`), each with the
action 'baseline'. Adding them again replaces all their files, e.g. after the labels of the
training split have changed.
"""

import functools
import typing as T

import irap_evaluation as ie
from irap_data.metadata import TRAINING_SPLIT

from .archive import ModelArchive, NewSubmission, PlannedModelUpdate
from .datasets import DatasetContext

#: The methods whose models are baselines, which the score tables mark.
BASELINE_METHOD_NAMES = (ie.PRIOR_METHOD_NAME, ie.PRIOR_RANDOM_METHOD_NAME)
NUM_PRIOR_RANDOM_MODELS = 10
#: Added to the training support of every class, so that a class without training segments has
#: a positive probability, and the NLL of the prior is finite (Laplace's rule of succession).
CLASS_PSEUDO_COUNT = 1.0

_PRIOR_DESCRIPTION = ("Uninformed baseline: predicts the class frequencies of the training split"
                      " as the distribution of every segment.")
_PRIOR_RANDOM_DESCRIPTION = ("Uninformed baseline: predicts a class drawn from the class"
                             " frequencies of the training split for every segment.")


def is_baseline_method(method_name: str) -> bool:
    return method_name in BASELINE_METHOD_NAMES


def list_baseline_splits(context: DatasetContext) -> tuple[str, ...]:
    """Return the splits that the baselines predict: the labeled splits but the training split,
    on which they would be scored on the labels that they are made of."""
    return tuple(s for s in context.labeled_splits if s != TRAINING_SPLIT)


def prepare_baselines(archive: ModelArchive, context: DatasetContext, *,
                      missing_segment_policy: ie.MissingSegmentPolicy,
                      num_prior_random_models: int = NUM_PRIOR_RANDOM_MODELS,
                      class_pseudo_count: float = CLASS_PSEUDO_COUNT
                      ) -> list[PlannedModelUpdate]:
    """Make the files of the baselines of a dataset for the full sets of their splits
    (`irap_evaluation.get_full_set`), check each as an upload
    (`DatasetContext.check_new_predictions`), and plan storing each model
    (`ModelArchive.plan_model_update`). The files of a model replace all its files.

    The files are in `archive.uploads_dir` until the updates are applied. The caller removes
    those that remain (`PlannedModelUpdate.discard`).

    Args:
        missing_segment_policy: `scoring.ScoringSettings.missing_segment_policy`.

    Returns:
        The planned updates: that of the prior, then those of the prior-random models by seed.

    Raises:
        ValueError: If the dataset has no training split or no split to predict
            (`list_baseline_splits`), and see `ModelArchive.plan_model_update`.
    """
    if num_prior_random_models < 1:
        raise ValueError(f"The number of prior-random models must be at least 1, got"
                         f" {num_prior_random_models}.")
    if not (splits := list_baseline_splits(context)):
        raise ValueError(f"The dataset {context.name} has no labeled split besides the training"
                         f" split {TRAINING_SPLIT!r}. Its splits: {', '.join(context.split_names)}.")
    prior = ie.compute_class_prior(context.metadata, context.name, class_pseudo_count)
    prior_notes = prior.describe_gaps()
    split_to_segment_ids = {s: ie.get_full_set(context.metadata, context.name, s).segment_ids
                            for s in splits}
    # The functions that make the predictions of each model on a split, with its description.
    pseudo_count = f" The class pseudo count is {class_pseudo_count:g}."
    model_makers: list[tuple[T.Callable[[str, T.Sequence[str]], ie.Predictions], str]] = [
        (functools.partial(ie.make_prior_predictions, prior), _PRIOR_DESCRIPTION + pseudo_count),
        *((functools.partial(ie.make_prior_random_predictions, prior, seed=seed),
           _PRIOR_RANDOM_DESCRIPTION + pseudo_count) for seed in range(num_prior_random_models))]
    planned, paths = [], []
    try:
        for make_predictions, description in model_makers:
            new_submissions = []
            for split, segment_ids in split_to_segment_ids.items():
                predictions = make_predictions(split, segment_ids)
                notes = context.check_new_predictions(predictions, missing_segment_policy)
                paths.append(path := archive.make_upload_path("baseline.predictions.parquet"))
                ie.write_predictions(path, predictions)
                new_submissions.append(NewSubmission.from_predictions(
                    predictions, path, details={"class_pseudo_count": class_pseudo_count},
                    notes=[*prior_notes, *notes]))
            update = archive.plan_model_update(new_submissions, action="baseline",
                                               description=description, replaces_all_files=True)
            planned.append(PlannedModelUpdate(update, tuple(p.file_path for p in new_submissions)))
    except BaseException:
        for path in paths:
            path.unlink(missing_ok=True)
        raise
    return planned
