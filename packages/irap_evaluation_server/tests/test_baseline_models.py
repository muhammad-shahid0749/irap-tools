import irap_evaluation as ie
import numpy as np
import pytest
from run_helpers import score_and_get_models
from synthetic_vietnam import DATASET, SPLIT, write_metadata_dir

from irap_evaluation_server.archive import apply_planned_model_updates
from irap_evaluation_server.baseline_models import (
    list_baseline_splits,
    prepare_baselines,
)
from irap_evaluation_server.config import DatasetConfig
from irap_evaluation_server.datasets import load_dataset_contexts
from irap_evaluation_server.scoring import ScoreStore, ScoringSettings
from irap_evaluation_server.scoring_worker import ScoringWorker


@pytest.fixture
def context(tmp_path):
    """The dataset with the split `SPLIT` and a training split."""
    dataset_dir = write_metadata_dir(tmp_path / "IRAP_Vietnam", num_training_roads=2)
    return load_dataset_contexts({DATASET: DatasetConfig(dataset_dir=dataset_dir)})[DATASET]


def _add_baselines(archive, context, submitter="Al"):
    planned = prepare_baselines(archive, context, missing_segment_policy="invalid",
                                num_prior_random_models=2)
    return planned, apply_planned_model_updates(archive, planned, submitter=submitter)


def test_add_baselines(archive, context):
    assert list_baseline_splits(context) == (SPLIT,)
    planned, stored = _add_baselines(archive, context)
    assert all(p.update.confirmations == [] for p in planned)
    assert [(s.label, s.split, s.output_kind, s.training_splits) for s in stored] == [
        ("Prior/seed0", SPLIT, "probs", ("train",)),
        ("PriorRandom/seed0", SPLIT, "hard", ("train",)),
        ("PriorRandom/seed1", SPLIT, "hard", ("train",))]
    assert "pseudo count is 1" in stored[0].model.description

    prior = ie.compute_class_prior(context.metadata, DATASET, class_pseudo_count=1.0)
    segment_ids = ie.get_full_set(context.metadata, DATASET, SPLIT).segment_ids
    expected = {"Prior/seed0": ie.make_prior_predictions(prior, SPLIT, segment_ids),
                **{f"PriorRandom/seed{seed}":
                   ie.make_prior_random_predictions(prior, SPLIT, segment_ids, seed)
                   for seed in range(2)}}
    for submission in stored:
        predictions = ie.read_predictions(archive.get_predictions_path(submission.id))
        expected_predictions = expected[submission.label]
        assert predictions.segment_ids == expected_predictions.segment_ids
        for attribute in expected_predictions.attributes:
            np.testing.assert_array_equal(predictions.probs[attribute],
                                          expected_predictions.probs[attribute])
        [action] = [a for a in archive.list_actions() if a.submission_id == submission.id]
        assert (action.action, action.details["class_pseudo_count"]) == ("baseline", 1.0)


def test_the_baselines_are_scored(archive, context):
    _, stored = _add_baselines(archive, context)
    worker = ScoringWorker(archive, ScoreStore(archive.data_dir), {DATASET: context},
                           ScoringSettings(num_resamples=20))
    scored = score_and_get_models(worker, [s.id for s in stored])
    assert sorted(m.submission.label for m in scored) == [
        "Prior/seed0", "PriorRandom/seed0", "PriorRandom/seed1"]


def test_adding_baselines_again_replaces_their_files(archive, context):
    _, first = _add_baselines(archive, context)
    planned, second = _add_baselines(archive, context, submitter="Bo")
    for update, replaced in zip((p.update for p in planned), first, strict=True):
        assert update.replaced == {SPLIT: replaced}
    assert ({s.model.id for s in second} == {s.model.id for s in first}
            and sorted(archive.list_submissions(), key=lambda s: s.id) == second)


def test_baselines_need_a_training_split(archive, dataset_contexts):
    with pytest.raises(ValueError, match="no training split"):
        prepare_baselines(archive, dataset_contexts[DATASET], missing_segment_policy="invalid")
    assert list(archive.uploads_dir.iterdir()) == []
