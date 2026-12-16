"""The `irap-eval` command-line interface.

Run `irap-eval <command> --help` for the options of each command.
"""

import argparse
import dataclasses as dc
import functools
import sys
import typing as T
from datetime import date
from pathlib import Path

import pandas as pd

from irap_data.metadata import load_irap_metadata

from ..baselines import (
    PRIOR_METHOD_NAME,
    PRIOR_RANDOM_METHOD_NAME,
    compute_class_prior,
    make_prior_predictions,
    make_prior_random_predictions,
)
from ..bootstrap import (
    BootstrapInterval,
    check_metrics_can_be_resampled,
    compare_methods,
    compute_bootstrap_intervals,
)
from ..ensembling import MEMBER_COMBINATIONS, ensemble_predictions
from ..evaluation import (
    MISSING_ATTRIBUTE_POLICIES,
    NULL_POLICIES,
    EvaluationResult,
    MissingAttributePolicy,
    NullPolicy,
    check_metric_names,
    evaluate_predictions,
    get_default_metric_names,
)
from ..evaluation_sets import (
    FULL_SET_NAME,
    MISSING_SEGMENT_POLICIES,
    SHARED_EVALUATION_SET_NAMES,
    EvaluationSet,
    MissingSegmentPolicy,
    get_full_set,
    get_model_compatible_set,
    get_shared_evaluation_sets,
    select_evaluation_sets,
)
from ..methods import check_prediction_file_models
from ..metric_names import (
    IRAP_MAIN_METRIC,
    add_per_attribute_metric_names,
    parse_metric_name,
)
from ..metrics import MetricValues, map_metric_values
from ..prediction_io import (
    copy_predictions_with_fields,
    make_prediction_file_name,
    read_prediction_header,
    read_predictions,
    write_predictions,
)
from ..predictions import (
    ModelInfo,
    Predictions,
    check_split_names,
    explain_split_use,
    get_common_dataset_and_split,
)
from ..reports import coding_tables, evaluation_report
from ..sequence_blocks import DEFAULT_MAX_BLOCK_LENGTH_M


# Helpers ##########################################################################################

def _parse_offsets(text: str) -> tuple[int, ...]:
    """Parse '0,-1,-4', or '' for no offsets."""
    return tuple(int(o) for o in text.split(",")) if text else ()


def _parse_method_offsets(items: T.Sequence[str]) -> dict[str, tuple[int, ...]]:
    """Parse `NAME=0,-1,-4` items, `NAME=` for no offsets."""
    def parse(item: str) -> tuple[str, tuple[int, ...]]:
        name, separator, offsets = item.rpartition("=")
        if not separator or not name:
            raise ValueError(f"Expected NAME=OFFSETS, e.g. resnet=0,-1,-4, got {item!r}.")
        return name, _parse_offsets(offsets)

    return dict(map(parse, items))


def _read_prediction_files(paths: T.Sequence[Path]) -> list[Predictions]:
    """Read prediction files of models that `check_prediction_file_models` accepts."""
    predictions_seq = [read_predictions(p) for p in paths]
    check_prediction_file_models([p.header for p in predictions_seq])
    return predictions_seq


def _get_file_metric_names(metric_names: T.Sequence[str] | None, path: Path,
                           predictions: Predictions) -> tuple[str, ...]:
    """Return the metrics to compute for a file: `metric_names` (`--metric-names`) with the
    per-attribute values of their aggregates, which the reports and the aggregates over attribute
    subsets need, or `get_default_metric_names` of its output kind if None.

    Raises:
        ValueError: As `check_metric_names` does, with the file and model in the message.
    """
    if metric_names is None:
        return get_default_metric_names(predictions.output_kind)
    file_metric_names = add_per_attribute_metric_names(metric_names)
    try:
        check_metric_names(file_metric_names, predictions.output_kind)
    except ValueError as e:
        raise ValueError(f"{path}, model {predictions.header.model.label!r}, --metric-names:"
                         f" {e}") from e
    return file_metric_names


def _check_table_metrics(table_metrics: T.Sequence[str],
                         file_metric_names: T.Iterable[T.Sequence[str]]) -> None:
    """Check that the metrics of the per-attribute tables (`--table-metrics`) are computed per
    attribute for some file.

    Args:
        file_metric_names: The metrics that are computed for each file.

    Raises:
        ValueError: If one is not.
    """
    per_attribute = list(dict.fromkeys(
        n for names in file_metric_names for n in names
        if not parse_metric_name(n).is_attribute_aggregate))
    if unknown := [n for n in table_metrics if n not in per_attribute]:
        raise ValueError(f"--table-metrics {unknown} are not computed per attribute. The"
                         f" per-attribute metrics of the files: {', '.join(per_attribute)}. Add"
                         f" metrics with --metric-names.")


def _explain_split_use(model: ModelInfo, split: str) -> str | None:
    """Return a note on the scores of `model` on `split` if it used the split, or may have used
    it."""
    return explain_split_use(model.get_split_use(split), split)


def _format_names(names: T.Sequence[str] | None) -> str:
    return "unknown" if names is None else str(list(names))


def _print_table(title: str, table: pd.DataFrame) -> None:
    print(f"\n{title}\n\n{evaluation_report.to_markdown_table(table)}")


def _print_partially_undefined_intervals(subject: str, intervals: MetricValues[BootstrapInterval],
                                         num_resamples: int) -> None:
    """Print the intervals that leave out some resamples, if there are any."""
    if label_to_count := evaluation_report.get_partially_undefined_intervals(intervals):
        counts = ", ".join(f"{label} {n}" for label, n in label_to_count.items())
        print(f"{subject}: undefined resamples (NaN values, e.g. inf - inf), of {num_resamples},"
              f" left out of the intervals: {counts}.")


# Commands #########################################################################################

def run_validate(args: argparse.Namespace) -> None:
    for path in args.files:
        header = (predictions := read_predictions(path)).header
        num_invalid = sum(int((~v).sum()) for v in predictions.is_valid.values())
        print(f"{path}: valid. Model {header.model.label!r}, {header.dataset}/{header.split},"
              f" trained on {_format_names(header.model.training_splits)},"
              f" early stopped on {list(header.model.early_stopping_splits)},"
              f" other training datasets {_format_names(header.model.other_training_datasets)},"
              f" {predictions.output_kind}, {predictions.num_segments} segments,"
              f" {len(predictions.attributes)} attributes, {num_invalid} invalid attribute"
              f" predictions.")


def _score(predictions: Predictions, evaluation_set: EvaluationSet, *, null_policy: NullPolicy,
           missing_attribute_policy: MissingAttributePolicy,
           missing_segment_policy: MissingSegmentPolicy, metric_names: T.Sequence[str],
           max_block_length_m: float, num_resamples: int, confidence: float,
           seed: int) -> EvaluationResult:
    """Score predictions, with bootstrap intervals of the model if `num_resamples` > 0."""
    result = evaluate_predictions(
        predictions, evaluation_set, null_policy=null_policy,
        missing_attribute_policy=missing_attribute_policy,
        missing_segment_policy=missing_segment_policy,
        metric_names=metric_names, max_block_length_m=max_block_length_m)
    if result.missing_attributes:
        print(f"Model {result.model.label!r}, {evaluation_set.name} set: scored as invalid, since"
              f" not predicted: {', '.join(result.missing_attributes)}.")
    if result.missing_segment_ids:
        print(f"Model {result.model.label!r}, {evaluation_set.name} set: segments without"
              f" predictions, scored as invalid: {len(result.missing_segment_ids)}.")
    if not num_resamples:
        return result
    return dc.replace(result, intervals=compute_bootstrap_intervals(
        [result], num_resamples=num_resamples, confidence=confidence, seed=seed))


def _select_model_evaluation_sets(
    predictions: Predictions,
    context_offsets: tuple[int, ...] | None,
    in_split_offsets: tuple[int, ...],
    shared_sets_f: T.Callable[[str, str], T.Mapping[str, EvaluationSet]],
    model_compatible_set_f: T.Callable[[str, str, tuple[int, ...], tuple[int, ...]],
                                       EvaluationSet],
    missing_segment_policy: MissingSegmentPolicy,
) -> tuple[EvaluationSet, ...]:
    """Select the evaluation sets of a model (`select_evaluation_sets`), with its notes printed,
    and a note if it used the split (`_explain_split_use`).

    Raises:
        ValueError: If there are in-split offsets without context offsets.
    """
    header = predictions.header
    name = header.model.label
    if context_offsets is None and in_split_offsets:
        raise ValueError(f"Model {name!r}: in-split offsets {in_split_offsets} without context"
                         f" offsets.")
    model_compatible_set = None if context_offsets is None else model_compatible_set_f(
        header.dataset, header.split, tuple(context_offsets), tuple(in_split_offsets))
    try:
        selection = select_evaluation_sets(
            predictions.segment_ids, shared_sets_f(header.dataset, header.split).values(),
            model_compatible_set, missing_segment_policy)
    except ValueError as e:
        raise ValueError(f"Model {name!r}: {e}") from e
    notes = list(selection.notes)
    if selection.evaluation_sets and (split_use_note := _explain_split_use(header.model,
                                                                           header.split)):
        notes.append(split_use_note)
    for note in notes:
        print(f"Model {name!r}: {note}")
    return selection.evaluation_sets


def _compute_method_average_tables(
    results: T.Sequence[EvaluationResult], *, num_resamples: int, confidence: float, seed: int,
) -> dict[tuple[str, str, str], pd.DataFrame]:
    """Compute `evaluation_report.to_method_average_table` of each evaluation set with methods
    of several models, with intervals if `num_resamples` > 0, whose undefined resamples are
    printed."""
    def to_table(key: tuple[str, str, str],
                 method_to_models: T.Mapping[str, T.Sequence[EvaluationResult]]) -> pd.DataFrame:
        intervals = None if not num_resamples else {
            name: compute_bootstrap_intervals(models, num_resamples=num_resamples,
                                              confidence=confidence, seed=seed)
            for name, models in method_to_models.items()}
        dataset, split, evaluation_set = key
        for name, method_intervals in (intervals or {}).items():
            _print_partially_undefined_intervals(
                f"Method {name!r}, {dataset}/{split}, {evaluation_set} set", method_intervals,
                num_resamples)
        return evaluation_report.to_method_average_table(method_to_models, intervals)

    return {key: to_table(key, method_to_models)
            for key, method_to_models
            in evaluation_report.group_multi_model_methods(results).items()}


def run_evaluate(args: argparse.Namespace) -> None:
    predictions_seq = _read_prediction_files(args.files)
    evaluation_report.check_model_dir_names(p.header.model for p in predictions_seq)
    method_context_offsets = _parse_method_offsets(args.context_offsets)
    method_in_split_offsets = _parse_method_offsets(args.in_split_offsets)
    method_names = {p.header.model.method_name for p in predictions_seq}
    for option, method_offsets in [("--context-offsets", method_context_offsets),
                                   ("--in-split-offsets", method_in_split_offsets)]:
        if unknown := set(method_offsets) - method_names:
            raise ValueError(f"{option} names unknown methods: {sorted(unknown)}.")
    file_metric_names = [_get_file_metric_names(args.metric_names, path, p)
                         for path, p in zip(args.files, predictions_seq, strict=True)]
    _check_table_metrics(args.table_metrics, file_metric_names)
    if args.bootstrap:
        try:
            check_metrics_can_be_resampled(n for names in file_metric_names for n in names)
        except ValueError as e:
            raise ValueError(f"--bootstrap: {e}") from e
    if args.write_review_curves and all(p.output_kind == "hard" for p in predictions_seq):
        raise ValueError("--write-review-curves: every file has hard predictions, which have no"
                         " review curves.")
    metadata = load_irap_metadata(args.metadata_dir)
    for predictions in predictions_seq:
        check_split_names(predictions.header.model, metadata.splits)
    # Cached, since the shared sets are the same for all models of a release and split.
    shared_sets_f = functools.cache(functools.partial(get_shared_evaluation_sets, metadata))
    model_compatible_set_f = functools.cache(functools.partial(get_model_compatible_set, metadata))
    score = functools.partial(
        _score, null_policy=args.null_policy, missing_attribute_policy=args.missing_attribute_policy,
        missing_segment_policy=args.missing_segment_policy,
        max_block_length_m=args.max_block_length_m, num_resamples=args.bootstrap,
        confidence=args.confidence, seed=args.seed)
    results = [
        score(predictions, evaluation_set, metric_names=metric_names)
        for predictions, metric_names in zip(predictions_seq, file_metric_names, strict=True)
        for evaluation_set in _select_model_evaluation_sets(
            predictions,
            method_context_offsets.get(predictions.header.model.method_name,
                                       predictions.header.context_offsets),
            method_in_split_offsets.get(predictions.header.model.method_name,
                                        predictions.header.in_split_offsets),
            shared_sets_f, model_compatible_set_f, args.missing_segment_policy)]
    if not results:
        raise ValueError("No model has an evaluation set with labels (see the notes above), so"
                         " nothing is scored.")
    for result in results:
        if result.intervals is not None:
            _print_partially_undefined_intervals(
                f"Model {result.model.label!r}, {result.evaluation_set.name} set",
                result.intervals, args.bootstrap)
    # Means over models need 'first_class' (NullPolicy).
    if args.null_policy == "first_class":
        method_average_tables = _compute_method_average_tables(
            results, num_resamples=args.bootstrap, confidence=args.confidence, seed=args.seed)
    else:
        method_average_tables = {}
        if evaluation_report.group_multi_model_methods(results):
            print(f"No means over the models of a method: the null policy {args.null_policy}"
                  f" scores each model on its own segments. Use --null-policy first_class for"
                  f" them.")

    evaluation_report.write_evaluation_reports(results, args.out, table_metrics=args.table_metrics,
                                               method_average_tables=method_average_tables,
                                               write_review_curves=args.write_review_curves)
    if args.write_review_curves and (hard := [r.model.label for r in results
                                              if r.output_kind == "hard"]):
        print(f"No review curves of the hard predictions of {sorted(set(hard))}.")
    metric = args.table_metrics[0]
    evaluation_set_tables = evaluation_report.to_evaluation_set_tables(
        evaluation_report.to_long_table(results), [metric])
    for key, name_to_table in evaluation_set_tables.items():
        dataset, split, evaluation_set = key
        _print_table(f"Attribute averages and totals per model, {dataset}/{split},"
                     f" {evaluation_set} set", name_to_table["averages"])
        if key in method_average_tables:
            _print_table(f"Attribute averages and totals of the methods with several models"
                         f" (means over models), {dataset}/{split}, {evaluation_set} set",
                         method_average_tables[key])
        _print_table(f"{metric} per attribute, {dataset}/{split}, {evaluation_set} set",
                     name_to_table[f"per_attribute_{metric}"])
    print(f"\nWrote the results to {args.out}.")


def run_compare(args: argparse.Namespace) -> None:
    predictions_seq = _read_prediction_files(args.files)
    method_names = {p.header.model.method_name for p in predictions_seq}
    if missing := [n for n in (args.a, args.b) if n not in method_names]:
        raise ValueError(f"No files of the methods {missing}. The files are of"
                         f" {sorted(method_names)}.")
    if other := sorted(method_names - {args.a, args.b}):
        raise ValueError(f"Files of other methods than a and b: {other}.")
    dataset, split = get_common_dataset_and_split(p.header for p in predictions_seq)
    metadata = load_irap_metadata(args.metadata_dir)
    for predictions in predictions_seq:
        check_split_names(predictions.header.model, metadata.splits)
    evaluation_set = get_shared_evaluation_sets(metadata, dataset, split)[args.set]
    for predictions in predictions_seq:
        if missing := set(evaluation_set.segment_ids) - set(predictions.segment_ids):
            hint = (", e.g. since it requires context frames. Compare on the reference set with"
                    " --set reference" if args.set == FULL_SET_NAME else "")
            raise ValueError(f"Model {predictions.header.model.label!r} has no predictions for"
                             f" {len(missing)} of the {evaluation_set.num_segments} segments of"
                             f" the {args.set} set{hint}.")

    def evaluate_models(method_name: str) -> list[EvaluationResult]:
        return [evaluate_predictions(p, evaluation_set, null_policy="first_class",
                                     max_block_length_m=args.max_block_length_m)
                for p in predictions_seq if p.header.model.method_name == method_name]

    models_a, models_b = evaluate_models(args.a), evaluate_models(args.b)
    differences = compare_methods(models_a, models_b, args.metrics, num_resamples=args.bootstrap,
                                  seed=args.seed, confidence=args.confidence)
    _print_table(f"a = {args.a} ({len(models_a)} models), b = {args.b} ({len(models_b)} models),"
                 f" {dataset}/{split}, {args.set} set, {evaluation_set.num_segments} segments,"
                 f" {evaluation_set.segment_placement.num_sequences} road sequences in"
                 f" {models_a[0].num_blocks} blocks, {args.bootstrap} resamples,"
                 f" {args.confidence:.0%} intervals",
                 evaluation_report.to_comparison_table(models_a, models_b, differences))
    for result in (models_a[0], models_b[0]):  # The models of a method use the same splits.
        if note := _explain_split_use(result.model, split):
            print(f"Method {result.model.method_name!r}: {note}")
    _print_partially_undefined_intervals(
        "a - b", map_metric_values(lambda d: d.interval, differences), args.bootstrap)


def run_ensemble(args: argparse.Namespace) -> None:
    predictions_seq = _read_prediction_files(args.files)
    ensemble = ensemble_predictions(
        predictions_seq, args.name, method_display_name=args.display_name, seed=args.model_seed,
        weights=args.weights, segment_combination=args.segment_combination,
        attribute_combination=args.attribute_combination)
    write_predictions(args.output, ensemble)
    print(f"Wrote the mean of {len(predictions_seq)} prediction files as the method"
          f" {ensemble.header.model.method_name!r}"
          f" ({ensemble.num_segments} segments, trained on"
          f" {_format_names(ensemble.header.model.training_splits)}, other training datasets"
          f" {_format_names(ensemble.header.model.other_training_datasets)}) to {args.output}.")


def _copy_prediction_files(sources: T.Sequence[Path], targets: T.Sequence[Path],
                           copy: T.Callable[[Path, Path], None], shared_property: str) -> None:
    """Copy each prediction file to its target with `copy`, after checking that no two targets
    are the same, which two sources with the same `shared_property`, e.g. 'name', would give."""
    if len(set(targets)) < len(targets):
        raise ValueError(f"Two files have the same {shared_property}, so their copies would have"
                         f" the same name.")
    for source, target in zip(sources, targets, strict=True):
        copy(source, target)
        print(f"Wrote {target}.")


def run_set_dataset(args: argparse.Namespace) -> None:
    _copy_prediction_files(
        args.files, [args.output_dir / path.name for path in args.files],
        lambda source, target: copy_predictions_with_fields(
            source, target, {"dataset": args.to}, expected={"dataset": args.from_}),
        "name")


def run_set_method(args: argparse.Namespace) -> None:
    _copy_prediction_files(
        args.files,
        [args.output_dir / make_prediction_file_name(args.method_name, header.model.seed,
                                                     header.split)
         for header in map(read_prediction_header, args.files)],
        lambda source, target: copy_predictions_with_fields(source, target, {
            "method_name": args.method_name,
            **({} if args.method_display_name is None
               else {"method_display_name": args.method_display_name})}),
        "seed and split")


def run_baselines(args: argparse.Namespace) -> None:
    if args.num_prior_random_models < 1:
        raise ValueError(f"--num-prior-random-models must be at least 1, got"
                         f" {args.num_prior_random_models}.")
    metadata = load_irap_metadata(args.metadata_dir)
    prior = compute_class_prior(metadata, args.dataset, args.class_pseudo_count)
    segment_ids = get_full_set(metadata, args.dataset, args.split).segment_ids
    for note in prior.describe_gaps():
        print(note)
    if prior.get_classes_without_training_segments() and prior.class_pseudo_count == 0:
        print("--class-pseudo-count gives them a positive probability.")

    def write(predictions: Predictions) -> None:
        model = predictions.header.model
        write_predictions(args.output_dir / make_prediction_file_name(
            model.method_name, model.seed, args.split), predictions)

    write(make_prior_predictions(prior, args.split, segment_ids))
    for seed in range(args.num_prior_random_models):
        write(make_prior_random_predictions(prior, args.split, segment_ids, seed))
    print(f"Wrote the prior {PRIOR_METHOD_NAME!r} and {args.num_prior_random_models} models"
          f" of {PRIOR_RANDOM_METHOD_NAME!r} (seeds 0 to {args.num_prior_random_models - 1})"
          f" for the {len(segment_ids)} segments of the full set of {args.dataset}/{args.split}"
          f" to {args.output_dir}.")


def run_export_coding_table(args: argparse.Namespace) -> None:
    predictions_seq = [read_predictions(p) for p in args.files]
    metadata = load_irap_metadata(args.metadata_dir)
    for predictions in predictions_seq:
        check_split_names(predictions.header.model, metadata.splits)
    template = coding_tables.load_coding_table_template(args.template)
    table = coding_tables.predictions_to_coding_table(
        predictions_seq, metadata, template,
        coder_name=args.coder_name or predictions_seq[0].header.model.shown_method_name,
        coding_date=args.coding_date)
    confidence_table = (coding_tables.predictions_to_confidence_table(predictions_seq, metadata,
                                                                      template)
                        if args.confidence_table else None)
    for path in coding_tables.write_coding_table(args.output, table, confidence_table):
        print(f"Wrote {path}.")
    attributes = list(dict.fromkeys(a for p in predictions_seq for a in p.attributes))
    if unmapped := coding_tables.get_unmapped_attributes(template, attributes):
        print(f"Predicted attributes without a column (not exported): {unmapped}.")
    print(f"Blank columns: {coding_tables.get_unfilled_columns(template, attributes)}.")


# Argument parsing #################################################################################

def _add_scoring_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--seed", type=int, default=0, help="Bootstrap seed. Default: 0.")
    parser.add_argument("--confidence", type=float, default=0.95,
                        help="Confidence level of the intervals. Default: 0.95.")
    parser.add_argument("--max-block-length-m", type=float, default=DEFAULT_MAX_BLOCK_LENGTH_M,
                        metavar="METRES",
                        help=f"The maximum length of the sequence blocks that the bootstrap"
                             f" resamples: each sequence piece, a part of a road sequence between"
                             f" long gaps, is split into the fewest blocks of equal length up to"
                             f" this length, and inf keeps whole sequence pieces."
                             f" Default: {DEFAULT_MAX_BLOCK_LENGTH_M:g}.")


def make_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="irap-eval", description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)

    validate = commands.add_parser("validate", help="Check prediction files.")
    validate.add_argument("files", nargs="+", type=Path)
    validate.set_defaults(run=run_validate)

    evaluate = commands.add_parser(
        "evaluate", help="Score prediction files on the reference set, on the full set if they"
                         " predict all its segments, and, if the context offsets of a method are"
                         " known, on its model-compatible set. Methods with several models also"
                         " get the means over their models.")
    evaluate.add_argument("metadata_dir", type=Path, help="Metadata directory of the release.")
    evaluate.add_argument("files", nargs="+", type=Path, help="Prediction files.")
    evaluate.add_argument("--out", type=Path, required=True, help="Output directory.")
    evaluate.add_argument("--context-offsets", nargs="*", default=[], metavar="NAME=OFFSETS",
                          help="Context offsets of methods, e.g. resnet=0,-1,-4. They override"
                               " the offsets in the file headers.")
    evaluate.add_argument("--in-split-offsets", nargs="*", default=[], metavar="NAME=OFFSETS",
                          help="In-split offsets of methods, e.g. seq_enh=-1,0,1, or NAME= for"
                               " none: the context offsets whose segments a method uses"
                               " only within the split of the predicted segment. They override"
                               " the in-split offsets in the file headers.")
    evaluate.add_argument("--bootstrap", type=int, default=0, metavar="NUM_RESAMPLES",
                          help="Number of bootstrap resamples for confidence intervals. The"
                               " intervals of a model cover the sequence blocks, those of a method"
                               " with several models also the spread of its models."
                               " Default: 0 (no intervals).")
    evaluate.add_argument("--metric-names", nargs="+", default=None, metavar="METRIC",
                          help="Metrics to compute, e.g. amF1 aminR totnc_{R>0} aMRP80 amJ,"
                               " with the"
                               " per-attribute values of their averages (prefix a) and totals"
                               " (prefix tot) over attributes (see irap_evaluation.metric_names)."
                               " Quote names with {}, < or >. The metrics of distributions need"
                               " probs files. AUROC metrics, e.g. amAUROC, have no bootstrap"
                               " intervals. Default: for each file, the metrics of the iRAP"
                               " protocol for its output kind and, for probs files, aMRP90"
                               " (irap_evaluation.get_default_metric_names).")
    evaluate.add_argument("--table-metrics", nargs="+", default=[IRAP_MAIN_METRIC],
                          metavar="METRIC",
                          help=f"Per-attribute metrics of the per-attribute tables, which end with"
                               f" the attribute average and total of the metric if they are"
                               f" computed. They must be computed (see --metric-names), e.g. mF1"
                               f" for amF1. Default: {IRAP_MAIN_METRIC}.")
    evaluate.add_argument("--missing-attribute-policy", choices=MISSING_ATTRIBUTE_POLICIES,
                          default="error",
                          help="How a selected attribute that a file does not predict is scored."
                               " error: not at all, the command fails. invalid: as if every"
                               " attribute prediction of it were invalid (see --null-policy)."
                               " Default: error.")
    evaluate.add_argument("--missing-segment-policy", choices=MISSING_SEGMENT_POLICIES,
                          default="error",
                          help="How a segment of the model-compatible set that a file does not"
                               " predict is scored, e.g. of a file of an older metadata build."
                               " error: not at all, the command fails. invalid: as if every"
                               " attribute prediction of it were invalid (see --null-policy)."
                               " Default: error.")
    evaluate.add_argument("--null-policy", choices=NULL_POLICIES, default="first_class",
                          help="How the results of the models score invalid attribute"
                               " predictions. first_class:"
                               " as class 0 in the metrics of the predicted classes and as the"
                               " uniform distribution in NLL and Brier. exclude: not scored, so"
                               " each model is scored on its own segments and no means over the"
                               " models of a method are written (see"
                               " irap_evaluation.evaluation.NullPolicy). Default: first_class.")
    evaluate.add_argument("--write-review-curves", action="store_true",
                          help="Also write the review curve of each attribute of each probs file,"
                               " with mF1 over the labeled classes, as"
                               " review_curves_<dataset>_<split>_<set>.csv.")
    _add_scoring_arguments(evaluate)
    evaluate.set_defaults(run=run_evaluate)

    compare = commands.add_parser(
        "compare", help="Compare two methods, each with one or more models, on the full set or"
                        " the reference set, with a bootstrap over sequence blocks and the spread"
                        " of the models. Invalid attribute predictions are scored with the null"
                        " policy first_class.")
    compare.add_argument("metadata_dir", type=Path)
    compare.add_argument("files", nargs="+", type=Path,
                         help="The prediction files of the models of both methods.")
    compare.add_argument("--a", required=True, metavar="METHOD", help="Name of method a.")
    compare.add_argument("--b", required=True, metavar="METHOD", help="Name of method b.")
    compare.add_argument("--set", choices=SHARED_EVALUATION_SET_NAMES, default=FULL_SET_NAME,
                         help=f"The evaluation set, the same for all models. Every file must"
                              f" predict all its segments. A model that requires context frames"
                              f" lacks the first segments of the roads of the full set, so it can"
                              f" only be compared on the reference set. Default:"
                              f" {FULL_SET_NAME}.")
    compare.add_argument("--metrics", nargs="+", default=None,
                         help="Metrics to compare, e.g. amF1 or the per-attribute mF1."
                              " Default: all attribute averages.")
    compare.add_argument("--bootstrap", type=int, default=1000, metavar="NUM_RESAMPLES",
                         help="Number of bootstrap resamples. Default: 1000.")
    _add_scoring_arguments(compare)
    compare.set_defaults(run=run_compare)

    ensemble = commands.add_parser(
        "ensemble", help="Combine prediction files into the weighted mean of their distributions."
                         " The ensemble's training splits are the union of the members' training"
                         " splits.")
    ensemble.add_argument("files", nargs="+", type=Path)
    ensemble.add_argument("--name", default=None,
                          help="Method name of the ensemble. Default: the sorted method names of"
                               " the members with their seeds, e.g. resnet-seq_seeds0-4+vit-l.")
    ensemble.add_argument("--display-name", default=None,
                          help="Method display name of the ensemble. Default: none.")
    ensemble.add_argument("--model-seed", type=int, default=None,
                          help="Seed of the ensemble, if it is one model of a method with several"
                               " models. Default: none.")
    ensemble.add_argument("-o", "--output", type=Path, required=True)
    ensemble.add_argument("--weights", type=float, nargs="+", default=None,
                          help="A positive weight per file. Default: equal weights.")
    for noun in ("segment", "attribute"):
        ensemble.add_argument(f"--{noun}-combination", choices=MEMBER_COMBINATIONS,
                              default="same",
                              help=f"Which {noun}s to combine if the files predict different ones."
                                   f" same: none, the command fails. intersection: those that"
                                   f" every file predicts. union: those that any file predicts,"
                                   f" where a file that does not predict one counts as invalid."
                                   f" Default: same.")
    ensemble.set_defaults(run=run_ensemble)

    export = commands.add_parser("export-coding-table",
                                 help="Write the predictions of a model as an iRAP coding table.")
    export.add_argument("metadata_dir", type=Path)
    export.add_argument("files", nargs="+", type=Path,
                        help="Prediction files of one model on disjoint segments, e.g. one per"
                             " split, which go into one table.")
    export.add_argument("-o", "--output", type=Path, required=True, help="A .xlsx or .csv path.")
    export.add_argument("--coder-name", default=None,
                        help="Default: the method display name, or the method name.")
    export.add_argument("--coding-date", default=date.today().isoformat(),
                        help="YYYY-MM-DD. Default: today.")
    export.add_argument("--confidence-table", action="store_true",
                        help="Also write the probability of each exported code (probs files), as"
                             " a second sheet of a .xlsx file or as <stem>.confidence.csv.")
    export.add_argument("--template", type=Path, default=None,
                        help="A coding-table template JSON. Default: the packaged iRAP layout.")
    export.set_defaults(run=run_export_coding_table)

    set_dataset = commands.add_parser(
        "set-dataset", help="Copy prediction files with another dataset in their headers, e.g."
                            " from the old name 'vietnam' to the build that the files were"
                            " predicted on. Only the dataset changes.")
    set_dataset.add_argument("files", nargs="+", type=Path)
    set_dataset.add_argument("--from", dest="from_", required=True, metavar="DATASET",
                             help="The dataset of the files. A file of another dataset is"
                                  " refused.")
    set_dataset.add_argument("--to", required=True, metavar="DATASET", help="The new dataset.")
    set_dataset.add_argument("-o", "--output-dir", type=Path, required=True,
                             help="The directory of the copies, which keep the file names."
                                  " Existing files are not overwritten.")
    set_dataset.set_defaults(run=run_set_dataset)

    set_method = commands.add_parser(
        "set-method", help="Copy prediction files with another method name, and optionally"
                           " another method display name, in their headers. The copies are named"
                           " <method>[_seed<seed>].<split>.predictions.parquet.")
    set_method.add_argument("files", nargs="+", type=Path)
    set_method.add_argument("--method-name", required=True, help="The new method name.")
    set_method.add_argument("--method-display-name", default=None,
                            help="The new method display name. Default: that of each file.")
    set_method.add_argument("-o", "--output-dir", type=Path, required=True,
                            help="The directory of the copies. Existing files are not"
                                 " overwritten.")
    set_method.set_defaults(run=run_set_method)

    baselines = commands.add_parser(
        "baselines", help=f"Write the prediction files of the uninformed baselines of a split, from"
                          f" the class frequencies of the training split, without images: the"
                          f" method {PRIOR_METHOD_NAME}, a probs file with the frequencies as the"
                          f" distribution of every segment, and the method"
                          f" {PRIOR_RANDOM_METHOD_NAME}, hard files with classes drawn from the"
                          f" frequencies, one per seed. They predict the segments of the full set"
                          f" of the split. set-method renames them.")
    baselines.add_argument("metadata_dir", type=Path, help="Metadata directory of the release.")
    baselines.add_argument("--dataset", required=True,
                           help="The dataset, a key of irap_data.DATASET_PRESETS, e.g."
                                " iRAP-Vietnam-2026-12-13.")
    baselines.add_argument("--split", required=True, help="The predicted split, e.g. test.")
    baselines.add_argument("-o", "--output-dir", type=Path, required=True,
                           help="The directory of the files, which overwrite existing ones.")
    baselines.add_argument("--num-prior-random-models", type=int, default=100,
                           help="The number of prior-random models, with the seeds 0, 1, …."
                                " Default: 100.")
    baselines.add_argument("--class-pseudo-count", type=float, default=0.0,
                           help="A number added to the training support of every class before"
                                " normalizing, e.g. 1, so that a class without training segments"
                                " gets a positive probability. Default: 0.")
    baselines.set_defaults(run=run_baselines)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = make_argument_parser().parse_args(argv)
    try:
        args.run(args)
    except (ValueError, FileNotFoundError, FileExistsError) as e:  # incl. PredictionFormatError
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
