"""End-to-end runs of the `irap-eval` commands on the synthetic dataset."""

import dataclasses as dc
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from irap_data.metadata import MetaFiles, get_dataset_preset
from irap_evaluation.file_names import to_valid_file_name
from irap_evaluation.prediction_io import (
    make_model_file_name,
    make_prediction_file_name,
    read_predictions,
    write_predictions,
)
from irap_evaluation.tools.cli import main

from synthetic_vietnam import DATASET, SPLIT, make_predictions, to_hard_predictions


def _write_model_files(metadata, tmp_path):
    segments = list(metadata.splits[SPLIT])
    paths = []
    for name, seed, offsets in [("a", 0, (0, -1)), ("b", 1, None)]:
        path = tmp_path / f"{name}.predictions.parquet"
        write_predictions(path, make_predictions(metadata.vocabulary, segments, name=name,
                                                 seed=seed, context_offsets=offsets))
        paths.append(str(path))
    return paths


def test_evaluate_uses_in_split_offsets(metadata_dir, metadata, tmp_path, capsys):
    # The second segment of road 0 moves to the training split. A model that reads the previous
    # segment only within the split cannot predict the third.
    segments = [s for s in metadata.splits[SPLIT] if s != "0001"]
    (metadata_dir / MetaFiles.SPLITS).write_text(
        json.dumps({SPLIT: segments, "train": ["0001"]}), encoding="utf-8")
    predictions = make_predictions(metadata.vocabulary, [s for s in segments if s != "0002"],
                                   name="c", seed=0, context_offsets=(0, -1))
    path = tmp_path / "c.predictions.parquet"
    write_predictions(path, dc.replace(
        predictions, header=dc.replace(predictions.header, in_split_offsets=(-1,))))
    out = tmp_path / "results"
    assert main(["evaluate", str(metadata_dir), str(path), "--out", str(out)]) == 0
    report = json.loads((out / "c" / f"metrics_{DATASET}_val_compatible.json").read_text())
    assert report["in_split_offsets"] == [-1]
    capsys.readouterr()
    # Without the in-split offsets, the model lacks a segment of its model-compatible set.
    assert main(["evaluate", str(metadata_dir), str(path), "--out", str(tmp_path / "r2"),
                 "--in-split-offsets", "c="]) == 1
    assert "No predictions for 1 of the" in capsys.readouterr().err


def test_compare_uses_the_chosen_evaluation_set(metadata_dir, metadata, reference_set, tmp_path,
                                                capsys):
    # Method b lacks the first segments of each road, which the full set has.
    paths = []
    for name, segment_ids in [("a", list(metadata.splits[SPLIT])),
                              ("b", list(reference_set.segment_ids))]:
        path = tmp_path / f"{name}.predictions.parquet"
        write_predictions(path, make_predictions(metadata.vocabulary, segment_ids, name=name,
                                                 seed=0))
        paths.append(str(path))
    args = ["compare", str(metadata_dir), *paths, "--a", "a", "--b", "b", "--bootstrap", "20"]
    assert main(args) == 1
    error = capsys.readouterr().err
    assert "Model 'b' has no predictions for" in error and "--set reference" in error
    assert main([*args, "--set", "reference"]) == 0
    assert f"{DATASET}/{SPLIT}, reference set, {reference_set.num_segments} segments" in (
        capsys.readouterr().out)


def test_set_dataset_copies_the_files(metadata, tmp_path, capsys):
    paths = _write_model_files(metadata, tmp_path)
    out = tmp_path / "renamed"
    assert main(["set-dataset", *paths, "--from", DATASET, "--to", "new", "-o", str(out)]) == 0
    for path in paths:
        assert read_predictions(out / Path(path).name).header.dataset == "new"
        assert read_predictions(path).header.dataset == DATASET
    # Existing copies are not overwritten, and files of another dataset are refused.
    assert main(["set-dataset", paths[0], "--from", DATASET, "--to", "new", "-o", str(out)]) == 1
    assert main(["set-dataset", paths[0], "--from", "other", "--to", "new", "-o",
                 str(tmp_path / "other")]) == 1
    assert "not 'other'" in capsys.readouterr().err


def test_evaluate_refuses_models_without_labels(metadata_dir, metadata, tmp_path, capsys):
    paths = _write_model_files(metadata, tmp_path)
    # Without road data, no segment has labels, as in an unlabeled split.
    (metadata_dir / MetaFiles.SEGMENT_ID_TO_ROAD_DATA).write_text("{}", encoding="utf-8")
    out = tmp_path / "results"
    assert main(["evaluate", str(metadata_dir), *paths, "--out", str(out)]) == 1
    assert "nothing is scored" in capsys.readouterr().err
    assert not out.exists()


def test_evaluate_ensemble_compare_export(metadata_dir, metadata, tmp_path, capsys):
    paths = _write_model_files(metadata, tmp_path)
    assert main(["validate", *paths]) == 0

    ensemble_path = str(tmp_path / "ens.predictions.parquet")
    assert main(["ensemble", *paths, "--name", "ens", "-o", ensemble_path]) == 0
    assert read_predictions(ensemble_path).header.context_offsets is None
    default_path = str(tmp_path / "default.predictions.parquet")
    assert main(["ensemble", *paths, "--display-name", "Ensemble", "-o", default_path]) == 0
    model = read_predictions(default_path).header.model
    assert (model.method_name, model.method_display_name) == ("a+b", "Ensemble")

    out = tmp_path / "results"
    assert main(["evaluate", str(metadata_dir), *paths, ensemble_path, "--out", str(out),
                 "--context-offsets", "b=0", "--bootstrap", "50",
                 "--table-metrics", "mF1", "MRP90"]) == 0
    assert (out / f"per_attribute_MRP90_{DATASET}_val_reference.csv").exists()
    long_table = pd.read_csv(out / "summary_long.csv")
    assert set(long_table["model"]) == {"a", "b", "ens"}
    assert (long_table["ci_num_undefined"] >= 0).all()
    # All predict every segment. a is also scored on its own set, the offsets 0 of b select the
    # full set, and ens has no offsets.
    assert long_table.groupby("model")["evaluation_set"].unique().map(tuple).to_dict() == {
        "a": ("reference", "full", "compatible"), "b": ("reference", "full"),
        "ens": ("reference", "full")}
    per_attribute = pd.read_csv(out / f"per_attribute_mF1_{DATASET}_val_reference.csv",
                                index_col=0)
    assert list(per_attribute.columns) == ["a", "b", "ens"]
    assert per_attribute.index[-1] == "average"
    report = json.loads((out / "a" / f"metrics_{DATASET}_val_compatible.json").read_text())
    assert report["context_offsets"] == [0, -1]
    assert (report["intervals"]["aggregates"]["amF1"]["low"]
            <= report["metrics"]["aggregates"]["amF1"])
    assert (f"Attribute averages and totals per model, {DATASET}/val, reference set"
            in capsys.readouterr().out)

    assert main(["compare", str(metadata_dir), *paths, "--a", "a", "--b", "b", "--bootstrap",
                 "50"]) == 0
    assert "a - b" in capsys.readouterr().out

    table_path = tmp_path / "coding.csv"
    assert main(["export-coding-table", str(metadata_dir), paths[0], "-o", str(table_path),
                 "--confidence-table"]) == 0
    assert (tmp_path / "coding.confidence.csv").exists()


def test_export_of_a_coding_table_of_several_files(metadata_dir, metadata, tmp_path):
    segments = list(metadata.splits[SPLIT])
    paths = []
    for i, part in enumerate([segments[::2], segments[1::2]]):
        paths.append(str(tmp_path / f"m_{i}.predictions.parquet"))
        predictions = make_predictions(metadata.vocabulary, part, name="m", seed=i)
        # Files of one model written at different commits.
        model = dc.replace(predictions.header.model, details={"commit": str(i)})
        write_predictions(paths[-1], dc.replace(
            predictions, header=dc.replace(predictions.header, model=model)))
    table_path = tmp_path / "coding.csv"
    assert main(["export-coding-table", str(metadata_dir), *paths, "-o", str(table_path)]) == 0
    assert len(pd.read_csv(table_path)) == len(segments)


def test_scores_on_a_training_split_are_noted(metadata_dir, metadata, tmp_path, capsys):
    path = tmp_path / "t.predictions.parquet"
    write_predictions(path, make_predictions(metadata.vocabulary, list(metadata.splits[SPLIT]),
                                             name="t", seed=0, training_splits=(SPLIT,)))
    out = tmp_path / "results"
    assert main(["evaluate", str(metadata_dir), str(path), "--out", str(out)]) == 0
    assert f"Model 't': The model was trained on {SPLIT}" in capsys.readouterr().out
    assert set(pd.read_csv(out / "summary_long.csv")["split_use"]) == {"training"}
    report = json.loads((out / "t" / f"metrics_{DATASET}_val_reference.json").read_text())
    assert report["split_use"] == "training"
    averages = pd.read_csv(out / f"averages_{DATASET}_val_reference.csv", index_col=0)
    assert averages.loc["t", "split_use"] == "training"


def test_unknown_training_split_names_are_an_error(metadata_dir, metadata, tmp_path, capsys):
    path = tmp_path / "t.predictions.parquet"
    write_predictions(path, make_predictions(metadata.vocabulary, list(metadata.splits[SPLIT]),
                                             name="t", seed=0, training_splits=("trian",)))
    assert main(["evaluate", str(metadata_dir), str(path), "--out", str(tmp_path / "r")]) == 1
    assert "unknown splits ['trian']" in capsys.readouterr().err


def _write_method_model_files(metadata, tmp_path, method_to_num_models):
    segments = list(metadata.splits[SPLIT])
    paths = []
    for name, num_models in method_to_num_models.items():
        for model_seed in range(num_models):
            path = tmp_path / f"{name}_{model_seed}.predictions.parquet"
            write_predictions(path, make_predictions(
                metadata.vocabulary, segments, name=name, seed=len(paths),
                model_seed=model_seed, context_offsets=None))
            paths.append(str(path))
    return paths


def test_evaluate_writes_the_report_of_a_model_with_a_long_method_name(metadata_dir, metadata,
                                                                      tmp_path):
    # Longer than a file name may be, as the method names of vidlu's training configurations.
    name = "trainer,epoch_count=15_model,encoder_f=partial(encoder,variant='large')" * 5
    path = tmp_path / "long.predictions.parquet"
    write_predictions(path, make_predictions(metadata.vocabulary, list(metadata.splits[SPLIT]),
                                             name=name, seed=0, model_seed=1))
    out = tmp_path / "results"
    assert main(["evaluate", str(metadata_dir), str(path), "--out", str(out)]) == 0
    (model_dir,) = [p for p in out.iterdir() if p.is_dir()]
    assert model_dir.name == make_model_file_name(name, 1)
    assert (model_dir / f"metrics_{DATASET}_val_reference.json").exists()
    # The tables name the model by its full label.
    assert set(pd.read_csv(out / "summary_long.csv")["model"]) == {f"{name}/seed1"}


def test_methods_with_several_models(metadata_dir, metadata, tmp_path, capsys):
    paths = _write_method_model_files(metadata, tmp_path, {"a": 3, "b": 2, "c": 1})
    out = tmp_path / "results"
    assert main(["evaluate", str(metadata_dir), *paths, "--out", str(out),
                 "--bootstrap", "50"]) == 0
    assert "means over models" in capsys.readouterr().out
    assert (out / "a_seed0" / f"metrics_{DATASET}_val_reference.json").exists()
    long_table = pd.read_csv(out / "summary_long.csv")
    assert set(long_table["method"]) == {"a", "b", "c"}
    methods = pd.read_csv(out / f"method_averages_{DATASET}_val_reference.csv", index_col=0)
    assert methods["models"].to_dict() == {"a": 3, "b": 2}  # c has a single model
    a_models = long_table[(long_table["method"] == "a") & (long_table["attribute"] == "average")
                          & (long_table["metric"] == "mF1")
                          & (long_table["evaluation_set"] == "reference")]
    assert methods.loc["a", "amF1"] == pytest.approx(a_models["value"].mean())
    assert (methods.loc["a", "amF1 low"] <= methods.loc["a", "amF1"]
            <= methods.loc["a", "amF1 high"])

    assert main(["compare", str(metadata_dir), *paths[:5], "--a", "a", "--b", "b",
                 "--metrics", "amF1", "--bootstrap", "50"]) == 0
    assert "a = a (3 models), b = b (2 models)" in capsys.readouterr().out
    assert main(["compare", str(metadata_dir), *paths, "--a", "a", "--b", "b"]) == 1
    assert "other methods than a and b: ['c']" in capsys.readouterr().err
    assert main(["compare", str(metadata_dir), *paths[:3], "--a", "a", "--b", "b"]) == 1
    assert "No files of the methods ['b']" in capsys.readouterr().err


def test_evaluate_computes_the_given_metric_names(metadata_dir, metadata, tmp_path, capsys):
    paths = _write_method_model_files(metadata, tmp_path, {"a": 2})
    out = tmp_path / "results"
    names = ["amF1", "amF1_lp", "totnc_{R>0}", "aminR", "aECE"]
    assert main(["evaluate", str(metadata_dir), *paths, "--out", str(out), "--bootstrap", "20",
                 "--metric-names", *names, "--table-metrics", "nc_{R>0}", "minR"]) == 0
    long_table = pd.read_csv(out / "summary_long.csv")
    reference = long_table[long_table["evaluation_set"] == "reference"]
    assert set(reference["metric"]) == {"mF1", "mF1_lp", "nc_{R>0}", "minR", "ECE"}
    for _, rows in reference.groupby("model"):
        counts = rows[rows["metric"] == "nc_{R>0}"].set_index("attribute")["value"]
        assert counts["total"] == counts.drop("total").sum()
        assert "average" not in counts
    averages = pd.read_csv(out / f"averages_{DATASET}_val_reference.csv", index_col=0)
    assert list(averages.columns) == ["split_use", *(f"{n}{suffix}" for n in names
                                                    for suffix in ("", " low", " high"))]
    per_attribute = pd.read_csv(
        out / to_valid_file_name(f"per_attribute_nc_{{R>0}}_{DATASET}_val_reference.csv"), index_col=0)
    assert per_attribute.index[-1] == "total"
    assert (per_attribute.loc["total"] == per_attribute.drop("total").sum()).all()
    methods = pd.read_csv(out / f"method_averages_{DATASET}_val_reference.csv", index_col=0)
    assert methods.loc["a", "totnc_{R>0}"] == pytest.approx(averages["totnc_{R>0}"].mean())
    assert methods.loc["a", "aECE low"] <= methods.loc["a", "aECE"] <= methods.loc["a", "aECE high"]
    report = json.loads((out / "a_seed0" / f"metrics_{DATASET}_val_reference.json").read_text())
    assert isinstance(report["metrics"]["aggregates"]["totnc_{R>0}"], int)
    assert "nc_{R>0} per attribute" in capsys.readouterr().out


@pytest.mark.parametrize("arguments, message", [
    (["--metric-names", "totmF1"], "tot applies only to counts"),
    (["--metric-names", "atotnc"], "only one aggregation over attributes"),
    (["--metric-names", "F1"], "--metric-names: Per-class metrics ['F1'] are not kept"),
    (["--metric-names", "amF1", "--table-metrics", "mF1_supp10"],
     "--table-metrics ['mF1_supp10'] are not computed per attribute"),
    (["--table-metrics", "amF1"], "--table-metrics ['amF1'] are not computed per attribute"),
])
def test_evaluate_refuses_invalid_metric_names(metadata_dir, metadata, tmp_path, capsys,
                                               arguments, message):
    paths = _write_model_files(metadata, tmp_path)
    out = tmp_path / "results"
    assert main(["evaluate", str(metadata_dir), *paths, "--out", str(out), *arguments]) == 1
    assert message in capsys.readouterr().err
    assert not out.exists()


def test_evaluate_refuses_metrics_of_distributions_of_hard_files(metadata_dir, metadata, tmp_path,
                                                                 capsys):
    probs_path, hard_path = tmp_path / "p.predictions.parquet", tmp_path / "h.predictions.parquet"
    predictions = make_predictions(metadata.vocabulary, list(metadata.splits[SPLIT]), name="p",
                                   seed=0)
    write_predictions(probs_path, predictions)
    hard = to_hard_predictions(predictions)
    write_predictions(hard_path, dc.replace(hard, header=dc.replace(
        hard.header, model=dc.replace(hard.header.model, method_name="h"))))
    out = tmp_path / "results"
    assert main(["evaluate", str(metadata_dir), str(probs_path), str(hard_path), "--out",
                 str(out), "--metric-names", "amF1", "aECE"]) == 1
    assert (f"{hard_path}, model 'h', --metric-names: Metrics ['aECE', 'ECE'] need predicted"
            f" distributions, but the predictions are hard" in capsys.readouterr().err)
    # The default metrics of each file are those of its output kind.
    assert main(["evaluate", str(metadata_dir), str(probs_path), str(hard_path), "--out",
                 str(out), "--table-metrics", "NLL"]) == 0
    long_table = pd.read_csv(out / "summary_long.csv")
    assert set(long_table.loc[long_table["metric"] == "NLL", "model"]) == {"p"}


def test_means_over_models_need_the_first_class_null_policy(metadata_dir, metadata, tmp_path,
                                                            capsys):
    segments = list(metadata.splits[SPLIT])
    paths = []
    for model_seed in range(2):
        predictions = make_predictions(metadata.vocabulary, segments, name="vlm", seed=model_seed,
                                       model_seed=model_seed, context_offsets=None)
        # The models have invalid attribute predictions in different segments.
        is_valid = np.arange(len(segments)) % 2 == model_seed
        probs = np.where(is_valid[:, None], predictions.probs["Lane width"], np.nan)
        paths.append(str(tmp_path / f"vlm_{model_seed}.predictions.parquet"))
        write_predictions(paths[-1], dc.replace(predictions, probs={
            **predictions.probs, "Lane width": probs.astype(np.float32)}))

    def evaluate(null_policy):
        out = tmp_path / null_policy
        assert main(["evaluate", str(metadata_dir), *paths, "--out", str(out),
                     "--null-policy", null_policy]) == 0
        return out, pd.read_csv(out / "summary_long.csv")

    excluded_out, excluded_models = evaluate("exclude")
    assert "No means over the models of a method" in capsys.readouterr().out
    assert not list(excluded_out.glob("method_averages_*.csv"))
    first_class_out, first_class_models = evaluate("first_class")
    assert "means over models" in capsys.readouterr().out
    methods = pd.read_csv(first_class_out / f"method_averages_{DATASET}_val_reference.csv",
                          index_col=0)
    assert methods.loc["vlm", "null_policy"] == "first_class"
    assert set(excluded_models["null_policy"]) == {"exclude"}

    def get_lane_width_n(models):
        return models[(models["attribute"] == "Lane width") & (models["metric"] == "n")]["value"]

    assert (get_lane_width_n(excluded_models).to_numpy()
            < get_lane_width_n(first_class_models).to_numpy()).all()
    assert main(["compare", str(metadata_dir), *paths[:1], *_write_method_model_files(
        metadata, tmp_path, {"other": 1}), "--a", "vlm", "--b", "other",
        "--bootstrap", "20"]) == 0


def test_missing_attributes(metadata_dir, metadata, tmp_path, capsys):
    attributes = [a for a in metadata.vocabulary.attribute_names if a != "Lane width"]
    path = tmp_path / "partial.predictions.parquet"
    write_predictions(path, make_predictions(
        metadata.vocabulary.restrict_to_attributes(attributes), list(metadata.splits[SPLIT]),
        name="partial", seed=0))

    def evaluate(policy):
        out = tmp_path / policy
        exit_code = main(["evaluate", str(metadata_dir), str(path), "--out", str(out),
                          "--missing-attribute-policy", policy])
        return exit_code, out

    assert evaluate("error")[0] == 1
    assert "not predicted: ['Lane width']" in capsys.readouterr().err
    exit_code, out = evaluate("invalid")
    assert exit_code == 0
    assert "scored as invalid, since not predicted: Lane width" in capsys.readouterr().out
    invalid = pd.read_csv(out / "summary_long.csv")
    assert "Lane width" in set(invalid["attribute"])
    report = json.loads((out / "partial" / f"metrics_{DATASET}_val_reference.json").read_text())
    assert report["missing_attributes"] == ["Lane width"]


def test_missing_segments(metadata_dir, metadata, reference_set, tmp_path, capsys):
    missing = reference_set.segment_ids[0]
    path = tmp_path / "old.predictions.parquet"
    write_predictions(path, make_predictions(
        metadata.vocabulary, [s for s in metadata.splits[SPLIT] if s != missing], name="old",
        seed=0))

    def evaluate(policy):
        out = tmp_path / policy
        exit_code = main(["evaluate", str(metadata_dir), str(path), "--out", str(out),
                          "--missing-segment-policy", policy])
        return exit_code, out

    assert evaluate("error")[0] == 1
    assert "of the model-compatible set" in capsys.readouterr().err
    exit_code, out = evaluate("invalid")
    assert exit_code == 0
    assert "segments without predictions, scored as invalid: 1." in capsys.readouterr().out
    report = json.loads((out / "old" / f"metrics_{DATASET}_val_reference.json").read_text())
    assert report["missing_segment_ids"] == [missing]


@pytest.mark.parametrize("names, message", [
    (["m", "m"], "each needs a seed"),
    (["conv seq", "conv_seq"], "output directories"),
])
def test_clashing_method_names_are_an_error(metadata_dir, metadata, tmp_path, capsys, names,
                                            message):
    segments = list(metadata.splits[SPLIT])
    paths = []
    for name in names:
        paths.append(str(tmp_path / f"{len(paths)}.predictions.parquet"))
        write_predictions(paths[-1], make_predictions(metadata.vocabulary, segments, name=name,
                                                      seed=0))
    assert main(["evaluate", str(metadata_dir), *paths, "--out", str(tmp_path / "r")]) == 1
    assert message in capsys.readouterr().err  # without a traceback


def test_models_that_miss_reference_segments_are_scored_on_their_own_set(
        metadata_dir, metadata, tmp_path, capsys):
    # Offset -6 reaches beyond the -4..0 reference window, so the first segments of each road that
    # are in the reference set have no prediction.
    segments = [sid for sid in metadata.splits[SPLIT] if int(sid[1:]) >= 6]
    path = tmp_path / "far.predictions.parquet"
    write_predictions(path, make_predictions(metadata.vocabulary, segments, name="far", seed=0,
                                             context_offsets=(0, -6)))
    out = tmp_path / "results"
    assert main(["evaluate", str(metadata_dir), str(path), "--out", str(out)]) == 0
    assert "segments of the reference set" in capsys.readouterr().out
    long_table = pd.read_csv(out / "summary_long.csv")
    assert set(long_table["evaluation_set"]) == {"compatible"}


def test_a_model_that_cannot_be_scored_on_any_set_is_an_error(metadata_dir, metadata,
                                                              reference_set, tmp_path, capsys):
    complete, incomplete = tmp_path / "a.predictions.parquet", tmp_path / "b.predictions.parquet"
    segments = list(metadata.splits[SPLIT])
    reference_segment = reference_set.segment_ids[0]
    write_predictions(complete, make_predictions(metadata.vocabulary, segments, name="a", seed=0))
    write_predictions(incomplete, make_predictions(
        metadata.vocabulary, [sid for sid in segments if sid != reference_segment], name="b",
        seed=0, context_offsets=None))
    assert main(["evaluate", str(metadata_dir), str(complete), str(incomplete), "--out",
                 str(tmp_path / "r")]) == 1
    assert "Model 'b': No predictions for 1 of" in capsys.readouterr().err


def test_a_model_with_the_reference_offsets_is_not_scored_on_its_model_compatible_set(
        metadata_dir, metadata, tmp_path, capsys):
    offsets = tuple(get_dataset_preset(DATASET).reference_context_offsets)
    path = tmp_path / "ref.predictions.parquet"
    write_predictions(path, make_predictions(metadata.vocabulary, list(metadata.splits[SPLIT]),
                                             name="ref", seed=0, context_offsets=offsets))
    out = tmp_path / "results"
    assert main(["evaluate", str(metadata_dir), str(path), "--out", str(out)]) == 0
    assert ("the model-compatible set are those on the reference set"
            in capsys.readouterr().out)
    assert (sorted(p.name for p in (out / "ref").iterdir())
            == [f"metrics_{DATASET}_val_full.json", f"metrics_{DATASET}_val_reference.json"])


def test_set_method_copies_the_files_with_the_new_method(metadata, tmp_path, capsys):
    segments = list(metadata.splits[SPLIT])
    paths = []
    for seed in (0, 1):
        path = tmp_path / f"old_{seed}.predictions.parquet"
        predictions = make_predictions(metadata.vocabulary, segments, name="old", seed=seed,
                                       model_seed=seed)
        write_predictions(path, dc.replace(predictions, header=dc.replace(
            predictions.header, model=dc.replace(predictions.header.model,
                                                 method_display_name="Old"))))
        paths.append(str(path))
    out = tmp_path / "renamed"
    assert main(["set-method", *paths, "--method-name", "New/model", "-o", str(out)]) == 0
    for seed, path in enumerate(paths):
        copy = read_predictions(out / make_prediction_file_name("New/model", seed, SPLIT))
        original = read_predictions(path)
        assert (copy.header.model.method_name, copy.header.model.seed) == ("New/model", seed)
        assert copy.header.model.method_display_name == "Old"
        assert copy.header.model.training_splits == original.header.model.training_splits
        np.testing.assert_array_equal(copy.probs["Lane width"], original.probs["Lane width"])
    assert main(["set-method", paths[0], "--method-name", "New", "--method-display-name",
                 "New display", "-o", str(tmp_path / "displayed")]) == 0
    copy = read_predictions(tmp_path / "displayed" / make_prediction_file_name("New", 0, SPLIT))
    assert copy.header.model.method_display_name == "New display"
    capsys.readouterr()
    # Existing copies are not overwritten, and two files of the same model would collide.
    assert main(["set-method", paths[0], "--method-name", "New/model", "-o", str(out)]) == 1
    assert "exists" in capsys.readouterr().err
    assert main(["set-method", paths[0], paths[0], "--method-name", "X", "-o",
                 str(tmp_path / "x")]) == 1
    assert "same seed and split" in capsys.readouterr().err
    assert main(["set-method", paths[0], "--method-name", " ", "-o", str(tmp_path / "y")]) == 1


def test_evaluate_writes_the_review_curves(metadata_dir, metadata, tmp_path, capsys):
    paths = _write_model_files(metadata, tmp_path)
    hard_path = tmp_path / "hard.predictions.parquet"
    write_predictions(hard_path, to_hard_predictions(make_predictions(
        metadata.vocabulary, list(metadata.splits[SPLIT]), name="hard", seed=2)))
    out = tmp_path / "results"
    assert main(["evaluate", str(metadata_dir), *paths, str(hard_path), "--out", str(out),
                 "--write-review-curves"]) == 0
    assert "No review curves of the hard predictions of ['hard']" in capsys.readouterr().out
    assert main(["evaluate", str(metadata_dir), *paths, "--out", str(out),
                 "--write-review-curves", "--metric-names", "amF1", "aMRP80", "aMRP90"]) == 0
    table = pd.read_csv(out / f"review_curves_{DATASET}_{SPLIT}_reference.csv")
    assert set(table["model"]) == {"a", "b"}
    curve = table[(table["model"] == "a") & (table["attribute"] == "Lane width")]
    assert curve["point"].tolist() == list(range(51))
    assert curve["review_proportion"].iloc[0] == 0 and curve["review_proportion"].iloc[-1] == 1
    assert (np.diff(curve["macro_f1"]) >= -1e-12).all()
    summary = pd.read_csv(out / "summary_long.csv")
    assert {"MRP80", "MRP90"} <= set(summary["metric"])
    # Without probs files, there are no curves to write, which is refused before scoring.
    assert main(["evaluate", str(metadata_dir), str(hard_path), "--out", str(tmp_path / "r2"),
                 "--write-review-curves"]) == 1
    assert "which have no review curves" in capsys.readouterr().err
    assert not (tmp_path / "r2").exists()


def test_evaluate_refuses_bootstrap_intervals_of_aurocs(metadata_dir, metadata, tmp_path,
                                                        capsys):
    paths = _write_model_files(metadata, tmp_path)
    assert main(["evaluate", str(metadata_dir), *paths, "--out", str(tmp_path / "r"),
                 "--metric-names", "amF1", "amAUROC", "--bootstrap", "10"]) == 1
    assert "no bootstrap intervals" in capsys.readouterr().err
    assert main(["evaluate", str(metadata_dir), *paths, "--out", str(tmp_path / "r"),
                 "--metric-names", "amF1", "amAUROC", "amJ"]) == 0


def test_the_library_does_not_import_the_reports_or_the_tools():
    code = ("import sys, irap_evaluation;"
            " print(sorted(m for m in sys.modules if m.startswith('irap_evaluation.')))")
    modules = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                             check=True).stdout
    assert "reports" not in modules and "tools" not in modules
