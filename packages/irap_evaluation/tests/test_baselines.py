"""Tests of the uninformed baselines (`baselines`) and of `irap-eval baselines`."""

import numpy as np
import pytest

from irap_data.metadata import ClassVocabulary, load_irap_metadata
from irap_evaluation.baselines import (
    ClassPrior,
    compute_class_prior,
    make_prior_predictions,
    make_prior_random_predictions,
)
from irap_evaluation.evaluation import evaluate_predictions
from irap_evaluation.evaluation_sets import EvaluationSet, get_full_set
from irap_evaluation.methods import compute_method_metrics
from irap_evaluation.prediction_io import make_prediction_file_name, read_predictions
from irap_evaluation.predictions import to_class_indices
from irap_evaluation.tools.cli import main

from synthetic_vietnam import DATASET, SPLIT, make_whole_sequence_placement, write_metadata_dir

#: Attributes of a large synthetic evaluation set with skewed class frequencies, in which the
#: scores of the baselines are close to their expectations.
FREQUENCIES = {"Lane width": [0.6, 0.3, 0.1], "Curvature": [0.8, 0.2],
               "Number of lanes": [0.4, 0.3, 0.2, 0.1]}
NUM_SEGMENTS = 4000


def _make_large_evaluation_set() -> EvaluationSet:
    """Make an evaluation set of NUM_SEGMENTS segments whose class supports are exactly
    NUM_SEGMENTS times `FREQUENCIES`, in 40 sequences."""
    rng = np.random.default_rng(0)
    vocabulary = ClassVocabulary({a: {f"{a} {code}": code for code in range(1, len(f) + 1)}
                                  for a, f in FREQUENCIES.items()})
    class_indices = {a: rng.permutation(np.repeat(np.arange(len(f)),
                                                  np.round(np.array(f) * NUM_SEGMENTS).astype(int)))
                     for a, f in FREQUENCIES.items()}
    segment_ids = tuple(f"{i:05d}" for i in range(NUM_SEGMENTS))
    return EvaluationSet(
        dataset=DATASET, split=SPLIT, name="large", context_offsets=(0,), in_split_offsets=(),
        vocabulary=vocabulary, segment_ids=segment_ids, class_indices=class_indices,
        segment_placement=make_whole_sequence_placement(
            tuple(f"sequence{i // 100}" for i in range(NUM_SEGMENTS))))


@pytest.fixture(scope="module")
def large_set_and_prior():
    """The large evaluation set, and the prior of its own class supports, so that the training
    frequencies equal those of the scored split."""
    evaluation_set = _make_large_evaluation_set()
    supports = {a: np.bincount(v, minlength=len(evaluation_set.vocabulary.get_irap_codes(a)))
                for a, v in evaluation_set.class_indices.items()}
    return evaluation_set, ClassPrior(DATASET, evaluation_set.vocabulary, supports)


def test_the_prior_random_amf1_is_the_mean_of_one_over_the_number_of_classes(
        large_set_and_prior):
    # With the frequencies of the scored split, the expected F1 of a class is its frequency, so
    # the expected mF1 of an attribute with K labeled classes is 1 / K.
    evaluation_set, prior = large_set_and_prior
    results = [evaluate_predictions(
        make_prior_random_predictions(prior, SPLIT, evaluation_set.segment_ids, seed),
        evaluation_set, metric_names=["amF1", "aMCC", "mF1"]) for seed in range(50)]
    metrics = compute_method_metrics(results)
    expected = np.mean([1 / len(f) for f in FREQUENCIES.values()])
    assert metrics.aggregates["amF1"] == pytest.approx(expected, abs=0.005)
    for attr, f in FREQUENCIES.items():
        assert metrics.per_attribute["mF1"][attr] == pytest.approx(1 / len(f), abs=0.01)
    assert metrics.aggregates["aMCC"] == pytest.approx(0, abs=0.01)


def test_the_prior_predicts_the_majority_class(large_set_and_prior):
    evaluation_set, prior = large_set_and_prior
    predictions = make_prior_predictions(prior, SPLIT, evaluation_set.segment_ids)
    for attr, indices in to_class_indices(predictions).items():
        assert (indices == np.argmax(prior.training_supports[attr])).all()
    result = evaluate_predictions(predictions, evaluation_set,
                                  metric_names=["A", "MCC", "NLL", "mAUROC", "mJ"])
    for attr, f in FREQUENCIES.items():
        f = np.array(f)
        assert result.metrics.per_attribute["A"][attr] == pytest.approx(f.max())
        assert result.metrics.per_attribute["MCC"][attr] == 0
        # The NLL of the frequencies of the split is their entropy.
        assert result.metrics.per_attribute["NLL"][attr] == pytest.approx(
            -(f * np.log(f)).sum(), rel=1e-5)
        assert result.metrics.per_attribute["mAUROC"][attr] == 0.5
        assert result.metrics.per_attribute["mJ"][attr] == 0


def test_the_headers_describe_the_baselines(large_set_and_prior):
    evaluation_set, prior = large_set_and_prior
    prior_model = make_prior_predictions(prior, "test",
                                         evaluation_set.segment_ids[:3]).header.model
    random_model = make_prior_random_predictions(prior, "test", evaluation_set.segment_ids[:3],
                                                 7).header.model
    for model in (prior_model, random_model):
        assert model.training_splits == ("train",)
        assert model.early_stopping_splits == ()
        assert model.other_training_datasets == ()
    assert (prior_model.method_name, prior_model.seed) == ("Prior", 0)
    assert (random_model.method_name, random_model.seed) == ("PriorRandom", 7)
    assert prior_model.details["baseline"] == "prior"
    assert random_model.details["baseline"] == "prior_random"


def test_prior_random_draws_depend_only_on_the_seed(large_set_and_prior):
    evaluation_set, prior = large_set_and_prior
    segment_ids = evaluation_set.segment_ids

    def draw(seed):
        return to_class_indices(make_prior_random_predictions(prior, SPLIT, segment_ids, seed))

    assert all((draw(3)[a] == v).all() for a, v in draw(3).items())
    assert any((draw(4)[a] != v).any() for a, v in draw(3).items())


def test_attributes_and_classes_without_training_segments():
    vocabulary = ClassVocabulary({"a": {"a1": 1, "a2": 2, "a3": 3}, "b": {"b1": 1, "b2": 2}})
    supports = {"a": np.array([3, 0, 1]), "b": np.array([0, 0])}
    prior = ClassPrior(DATASET, vocabulary, supports)
    assert prior.attributes_without_training_labels == ("b",)
    assert list(prior.attribute_to_irap_codes) == ["a"]
    np.testing.assert_allclose(prior.class_frequencies["a"], [0.75, 0, 0.25])
    assert prior.get_classes_without_training_segments() == {"a": (2,)}
    assert len(prior.describe_gaps()) == 2
    smoothed = ClassPrior(DATASET, vocabulary, supports, class_pseudo_count=1)
    np.testing.assert_allclose(smoothed.class_frequencies["a"], [4 / 7, 1 / 7, 2 / 7])
    # The class without training segments is never drawn.
    predictions = make_prior_random_predictions(prior, SPLIT, [f"s{i}" for i in range(200)], 0)
    assert predictions.attributes == ("a",)
    assert 1 not in to_class_indices(predictions)["a"]
    with pytest.raises(ValueError, match="pseudo count"):
        ClassPrior(DATASET, vocabulary, supports, class_pseudo_count=-1)
    with pytest.raises(ValueError, match="one value per class"):
        ClassPrior(DATASET, vocabulary, {**supports, "b": np.array([1])})


def test_the_prior_comes_from_the_full_set_of_the_training_split(tmp_path):
    metadata = load_irap_metadata(write_metadata_dir(tmp_path, num_training_roads=3))
    prior = compute_class_prior(metadata, DATASET)
    training_set = get_full_set(metadata, DATASET, "train")
    for attr, support in prior.training_supports.items():
        labels = training_set.class_indices[attr]
        np.testing.assert_array_equal(
            support, np.bincount(labels[labels >= 0], minlength=len(support)))


def test_a_metadata_without_a_training_split_has_no_prior(metadata):
    with pytest.raises(ValueError, match="no training split 'train'"):
        compute_class_prior(metadata, DATASET)


def test_the_command_writes_the_prior_and_the_prior_random_models(tmp_path, capsys):
    metadata_dir = write_metadata_dir(tmp_path / "metadata", num_training_roads=3)
    out = tmp_path / "baselines"
    assert main(["baselines", str(metadata_dir), "--dataset", DATASET, "--split", SPLIT,
                 "-o", str(out), "--num-prior-random-models", "3"]) == 0
    names = sorted(p.name for p in out.iterdir())
    assert names == sorted([make_prediction_file_name("Prior", 0, SPLIT),
                            *(make_prediction_file_name("PriorRandom", s, SPLIT)
                              for s in range(3))])
    metadata = load_irap_metadata(metadata_dir)
    full_set = get_full_set(metadata, DATASET, SPLIT)
    prior = read_predictions(out / make_prediction_file_name("Prior", 0, SPLIT))
    assert prior.output_kind == "probs"
    assert prior.segment_ids == full_set.segment_ids
    assert prior.header.context_offsets == (0,)
    assert read_predictions(
        out / make_prediction_file_name("PriorRandom", 2, SPLIT)).output_kind == "hard"
    # The files are scored as two methods, the prior-random one with three models.
    assert main(["evaluate", str(metadata_dir), *map(str, sorted(out.iterdir())),
                 "--out", str(tmp_path / "results")]) == 0
    assert (tmp_path / "results" / f"method_averages_{DATASET}_{SPLIT}_full.csv").exists()


def test_the_command_refuses_a_metadata_without_a_training_split(metadata_dir, tmp_path,
                                                                 capsys):
    assert main(["baselines", str(metadata_dir), "--dataset", DATASET, "--split", SPLIT,
                 "-o", str(tmp_path / "out")]) == 1
    assert "no training split" in capsys.readouterr().err
