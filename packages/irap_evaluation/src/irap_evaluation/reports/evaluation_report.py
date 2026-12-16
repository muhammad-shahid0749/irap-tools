"""Tables and JSON documents of evaluation results, and the files of `irap-eval evaluate`."""

import collections
import dataclasses as dc
import json
import math
import typing as T
from pathlib import Path

import pandas as pd

from ..bootstrap import BootstrapInterval, MetricDifference
from ..evaluation import (
    ClassMetrics,
    EvaluationResult,
    compute_class_metrics,
    compute_review_curves,
)
from ..file_names import to_valid_file_name
from ..methods import compute_method_metrics, group_models_by_method
from ..metric_names import CLASS_AUROC_METRIC, AttributeAggregation, parse_metric_name
from ..metrics import MetricValues, map_metric_values
from ..prediction_io import make_model_file_name
from ..predictions import ModelInfo

V = T.TypeVar("V")

#: Attribute aggregation -> the `attribute` of its rows in the long table, e.g. 'average' for
#: 'amF1' and 'total' for 'totnc_{R>0}'.
AGGREGATE_ATTRIBUTES: dict[AttributeAggregation, str] = {"a": "average", "tot": "total"}
_ATTRIBUTE_TO_AGGREGATION = {attribute: aggregation
                             for aggregation, attribute in AGGREGATE_ATTRIBUTES.items()}
LONG_TABLE_COLUMNS = ("model", "method", "seed", "dataset", "split", "split_use",
                      "evaluation_set", "context_offsets", "in_split_offsets", "null_policy",
                      "attribute", "metric",
                      "value", "ci_low", "ci_high", "ci_num_undefined")
#: Column-name suffix -> long-table column, of the interval bounds in `to_average_table`.
_INTERVAL_SUFFIX_TO_COLUMN = {" low": "ci_low", " high": "ci_high"}


def _get_identifying_columns(result: EvaluationResult) -> dict[str, T.Any]:
    """Return the columns of the model and the evaluation set of a result, which the long table
    and the review-curve table share."""
    evaluation_set, model = result.evaluation_set, result.model
    return dict(model=model.label, method=model.method_name, seed=model.seed,
                dataset=evaluation_set.dataset, split=evaluation_set.split,
                evaluation_set=evaluation_set.name)


def _to_rows(result: EvaluationResult) -> T.Iterator[dict[str, T.Any]]:
    evaluation_set = result.evaluation_set
    common = dict(_get_identifying_columns(result),
                  split_use=result.model.get_split_use(evaluation_set.split),
                  context_offsets=",".join(map(str, evaluation_set.context_offsets)),
                  in_split_offsets=",".join(map(str, evaluation_set.in_split_offsets)),
                  null_policy=result.null_policy)
    intervals = result.intervals or map_metric_values(lambda _: None, result.metrics)

    def make_row(attribute, metric, value, interval):
        return dict(common, attribute=attribute, metric=metric, value=value,
                    ci_low=math.nan if interval is None else interval.low,
                    ci_high=math.nan if interval is None else interval.high,
                    ci_num_undefined=pd.NA if interval is None else interval.num_undefined)

    for name, value in result.metrics.aggregates.items():
        parsed = parse_metric_name(name)
        yield make_row(AGGREGATE_ATTRIBUTES[parsed.attribute_aggregation], parsed.name, value,
                       intervals.aggregates[name])
    for name, attr_to_value in result.metrics.per_attribute.items():
        for attr, value in attr_to_value.items():
            yield make_row(attr, name, value, intervals.per_attribute[name][attr])


def _is_aggregate_row(long_table: pd.DataFrame) -> pd.Series:
    return long_table["attribute"].isin(list(AGGREGATE_ATTRIBUTES.values()))


def to_long_table(results: T.Iterable[EvaluationResult]) -> pd.DataFrame:
    """Make a table with one row per (result, attribute or attribute aggregate, scalar metric).

    An attribute aggregate, e.g. the average `a<X>` or the total `tot<X>`, gives the row
    (`attribute='average'` or `'total'`, see `AGGREGATE_ATTRIBUTES`, `metric=X`), so that it lines
    up with the per-attribute rows of `X`. `split_use` is `ModelInfo.get_split_use` of the split.
    Without intervals, the confidence bounds are NaN and `ci_num_undefined`
    (`BootstrapInterval.num_undefined`) is missing.
    """
    table = pd.DataFrame([row for r in results for row in _to_rows(r)],
                         columns=list(LONG_TABLE_COLUMNS))
    return table.astype({"ci_num_undefined": "Int64"})


def to_per_attribute_table(long_table: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Make a table of attribute rows × model columns of one metric, with the attribute
    aggregates last, the average before the total (`AGGREGATE_ATTRIBUTES`).

    Args:
        long_table: From `to_long_table`, with one row per (model, attribute) for `metric`,
            e.g. restricted to one evaluation set.
        metric: A per-attribute metric name, e.g. 'mF1'.

    Raises:
        ValueError: If `metric` has no per-attribute rows, or a (model, attribute) pair has
            several rows.
    """
    rows = long_table[long_table["metric"] == metric]
    is_aggregate = _is_aggregate_row(rows)
    if is_aggregate.all():
        per_attribute = long_table.loc[~_is_aggregate_row(long_table), "metric"]
        raise ValueError(f"The table has no per-attribute values of {metric!r}. It has"
                         f" {list(dict.fromkeys(per_attribute))}. The attribute aggregates of X,"
                         f" e.g. aX, are the last rows of the table of X.")
    if rows.duplicated(["model", "attribute"]).any():
        raise ValueError(f"Several rows per (model, attribute) for {metric!r}. Restrict the"
                         f" table to one evaluation set, dataset and split.")
    table = rows.pivot(index="attribute", columns="model", values="value")
    attributes = list(dict.fromkeys(rows.loc[~is_aggregate, "attribute"]))
    aggregates = [a for a in AGGREGATE_ATTRIBUTES.values() if a in table.index]
    return table.loc[attributes + aggregates, list(dict.fromkeys(rows["model"]))]


def to_average_table(long_table: pd.DataFrame, with_intervals: bool = False) -> pd.DataFrame:
    """Make a table of model rows × `split_use` and attribute-aggregate columns, e.g. 'amF1' and
    'totnc_{R>0}', in the metric order of `long_table`.

    Args:
        long_table: From `to_long_table`, restricted to one evaluation set, dataset and split.
        with_intervals: Whether to add `<metric> low` and `<metric> high` columns.

    Raises:
        ValueError: If a (model, metric) pair has several rows.
    """
    rows = long_table[_is_aggregate_row(long_table)]
    # The attribute-aggregate names, e.g. 'amF1' for (`attribute='average'`, `metric='mF1'`).
    rows = rows.assign(metric=rows["attribute"].map(_ATTRIBUTE_TO_AGGREGATION) + rows["metric"])
    if rows.duplicated(["model", "metric"]).any():
        raise ValueError("Several rows per (model, metric). Restrict the table to one evaluation"
                         " set, dataset and split.")
    models, metrics = list(dict.fromkeys(rows["model"])), list(dict.fromkeys(rows["metric"]))
    suffix_to_column = {"": "value", **(_INTERVAL_SUFFIX_TO_COLUMN if with_intervals else {})}
    pivots = {suffix: rows.pivot(index="model", columns="metric", values=column).loc[models]
              for suffix, column in suffix_to_column.items()}
    split_use = rows.drop_duplicates("model").set_index("model")["split_use"].loc[models]
    return pd.DataFrame({"split_use": split_use,
                         **{f"{metric}{suffix}": pivots[suffix][metric]
                            for metric in metrics for suffix in suffix_to_column}}
                        ).rename_axis("model")


REVIEW_CURVE_TABLE_COLUMNS = ("model", "method", "seed", "dataset", "split", "evaluation_set",
                              "attribute", "point", "review_proportion", "macro_f1", "accuracy")


def to_review_curve_table(results: T.Iterable[EvaluationResult]) -> pd.DataFrame:
    """Make a table with one row per point of the review curve (`metrics.ReviewCurve`) of each
    attribute of each result of `probs` predictions, with mF1 over the labeled classes
    (`compute_review_curves`). `point` is the index of the point, from 0, before the review, to
    `metrics.NUM_CONFIDENCE_BINS`, after the review of every segment. Results of hard
    predictions have no rows."""
    def to_rows(result: EvaluationResult) -> T.Iterator[dict[str, T.Any]]:
        common = _get_identifying_columns(result)
        for attr, curve in compute_review_curves(result).items():
            for point, (proportion, macro_f1, accuracy) in enumerate(zip(
                    curve.review_proportions, curve.macro_f1, curve.accuracy)):
                yield dict(common, attribute=attr, point=point, review_proportion=proportion,
                           macro_f1=macro_f1, accuracy=accuracy)

    return pd.DataFrame([row for r in results if r.output_kind == "probs" for row in to_rows(r)],
                        columns=list(REVIEW_CURVE_TABLE_COLUMNS))


def to_class_table(class_metrics: ClassMetrics) -> pd.DataFrame:
    """Make a table of class rows (indexed by iRAP code) with the class value and each metric."""
    return pd.DataFrame({"value": class_metrics.values, **class_metrics.metrics},
                        index=pd.Index(class_metrics.irap_codes, name="irap_code"))


def to_method_average_table(
    method_to_models: T.Mapping[str, T.Sequence[EvaluationResult]],
    method_to_intervals: T.Mapping[str, MetricValues[BootstrapInterval]] | None = None,
) -> pd.DataFrame:
    """Make a table of method rows × attribute-aggregate columns, as in `to_average_table`: the
    number of models, their null policy, what they used the split for (`ModelInfo.get_split_use`,
    the same for all models of a method), and the mean of each metric over the models
    (`methods.compute_method_metrics`).

    Args:
        method_to_models: Method name -> the results of its models on one evaluation set.
        method_to_intervals: Method name -> `bootstrap.compute_bootstrap_intervals` of its
            models, which add `<metric> low` and `<metric> high` columns, or None.
    """
    def make_row(name: str, models: T.Sequence[EvaluationResult]) -> dict[str, T.Any]:
        # `compute_method_metrics` checks that the models share the null policy.
        first = models[0]
        row: dict[str, T.Any] = {
            "models": len(models), "null_policy": first.null_policy,
            "split_use": first.model.get_split_use(first.evaluation_set.split)}
        for metric, value in compute_method_metrics(models).aggregates.items():
            row[metric] = value
            if method_to_intervals is not None:
                interval = method_to_intervals[name].aggregates[metric]
                row[f"{metric} low"], row[f"{metric} high"] = interval.low, interval.high
        return row

    return pd.DataFrame.from_dict(
        {name: make_row(name, models) for name, models in method_to_models.items()},
        orient="index").rename_axis("method")


def to_comparison_table(
    models_a: T.Sequence[EvaluationResult],
    models_b: T.Sequence[EvaluationResult],
    differences: MetricValues[MetricDifference],
) -> pd.DataFrame:
    """Make a table with one row per compared metric (see `to_labeled_metric_values`) with the
    values of both methods (means over their models) and their difference from
    `bootstrap.compare_methods`.

    An `undefined` column with `BootstrapInterval.num_undefined` is added if an interval leaves out
    resamples.
    """
    def make_row(d: MetricDifference, a: float, b: float) -> dict[str, float]:
        return {"a": a, "b": b, "a - b": d.difference, "low": d.interval.low,
                "high": d.interval.high, "undefined": d.interval.num_undefined}

    rows = map_metric_values(make_row, differences, compute_method_metrics(models_a),
                             compute_method_metrics(models_b))
    table = pd.DataFrame.from_dict(to_labeled_metric_values(rows),
                                   orient="index").rename_axis("metric")
    return table if table["undefined"].any() else table.drop(columns="undefined")


def to_labeled_metric_values(values: MetricValues[V]) -> dict[str, V]:
    """Map the label of each metric value to the value. The label is the name of an attribute
    aggregate, or `<name> (<attribute>)` for a per-attribute metric."""
    return {**values.aggregates,
            **{f"{name} ({attr})": value for name, attr_to_value in values.per_attribute.items()
               for attr, value in attr_to_value.items()}}


def get_partially_undefined_intervals(
        intervals: MetricValues[BootstrapInterval]) -> dict[str, int]:
    """Return the `BootstrapInterval.num_undefined` of the intervals that are
    `BootstrapInterval.is_partially_undefined`, by label (see `to_labeled_metric_values`)."""
    return {label: interval.num_undefined
            for label, interval in to_labeled_metric_values(intervals).items()
            if interval.is_partially_undefined}


def to_markdown_table(table: pd.DataFrame, float_format: str = "{:.4f}") -> str:
    """Format `table` as a GitHub-flavored markdown table, including its index."""
    def format_value(value) -> str:
        if isinstance(value, float):
            return "" if math.isnan(value) else float_format.format(value)
        return str(value)

    header = [str(table.index.name or ""), *map(str, table.columns)]
    body = [[str(index), *map(format_value, row)] for index, row in zip(table.index, table.values)]
    lines = [header, ["---"] * len(header), *body]
    return "\n".join("| " + " | ".join(cells) + " |" for cells in lines)


def _to_json_value(value: T.Any) -> T.Any:
    """Return `value` with NaN and infinite floats, also nested, replaced by None, since standard
    JSON has no such numbers."""
    if isinstance(value, T.Mapping):
        return {k: _to_json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_json_value(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def to_json_dict(result: EvaluationResult) -> dict[str, T.Any]:
    """Convert a result to a JSON-compatible document, including, for each attribute (`classes`),
    its per-class scores, its confusion matrix (rows = ground truth) in the order of `irap_codes`,
    and its review curve (`metrics.ReviewCurve`, None for hard predictions).

    Undefined values (NaN, e.g. the MCC of an attribute with one class) are None."""
    evaluation_set = result.evaluation_set
    is_probabilistic = result.output_kind == "probs"
    attr_to_class_metrics = compute_class_metrics(
        result, ["supp", "P", "R", "F1", "J", CLASS_AUROC_METRIC])
    attr_to_review_curve = (compute_review_curves(result) if is_probabilistic
                            else dict.fromkeys(result.attributes))

    def get_class_report(attr: str) -> dict[str, T.Any]:
        class_metrics = attr_to_class_metrics[attr]
        review_curve = attr_to_review_curve[attr]
        return {"irap_codes": list(class_metrics.irap_codes),
                "values": list(class_metrics.values),
                "support": class_metrics.metrics["supp"].tolist(),
                "precision": class_metrics.metrics["P"].tolist(),
                "recall": class_metrics.metrics["R"].tolist(),
                "f1": class_metrics.metrics["F1"].tolist(),
                "informedness": class_metrics.metrics["J"].tolist(),
                "auroc": class_metrics.metrics[CLASS_AUROC_METRIC].tolist(),
                "confusion_matrix": class_metrics.confusion_matrix.tolist(),
                "review_curve": None if review_curve is None else {
                    name: values.tolist() for name, values in dc.asdict(review_curve).items()}}

    return _to_json_value({
        "model": result.model.to_json_dict(),
        "output_kind": result.output_kind,
        "dataset": evaluation_set.dataset,
        "split": evaluation_set.split,
        "split_use": result.model.get_split_use(evaluation_set.split),
        "evaluation_set": evaluation_set.name,
        "context_offsets": list(evaluation_set.context_offsets),
        "in_split_offsets": list(evaluation_set.in_split_offsets),
        "null_policy": result.null_policy,
        "num_segments": evaluation_set.num_segments,
        "num_sequences": evaluation_set.segment_placement.num_sequences,
        "max_block_length_m": result.max_block_length_m,
        "num_blocks": result.num_blocks,
        "attributes": list(result.attributes),
        "missing_attributes": list(result.missing_attributes),
        "missing_segment_ids": list(result.missing_segment_ids),
        "num_invalid": dict(result.num_invalid),
        "metrics": dc.asdict(result.metrics),
        "intervals": None if result.intervals is None else dc.asdict(result.intervals),
        "classes": {attr: get_class_report(attr) for attr in result.attributes},
    })


# Files of `irap-eval evaluate` ####################################################################

#: The long-table columns that identify an evaluation set.
EVALUATION_SET_COLUMNS = ("dataset", "split", "evaluation_set")


def to_evaluation_set_tables(
    long_table: pd.DataFrame,
    table_metrics: T.Sequence[str],
    with_intervals: bool = False,
) -> dict[tuple[str, str, str], dict[str, pd.DataFrame]]:
    """Make the tables of each evaluation set of `long_table`.

    Returns:
        (dataset, split, evaluation set) -> table name -> table: 'averages' from
        `to_average_table`, and 'per_attribute_<metric>' from `to_per_attribute_table` for each
        metric of `table_metrics`.
    """
    return {key: {"averages": to_average_table(table, with_intervals),
                  **{f"per_attribute_{metric}": to_per_attribute_table(table, metric)
                     for metric in table_metrics}}
            for key, table in long_table.groupby(list(EVALUATION_SET_COLUMNS), sort=False)}


def get_model_dir_name(model: ModelInfo) -> str:
    """Return the name of a model's directory in `write_evaluation_reports`: its name in file
    names (`make_model_file_name`), so that a long method name is cut and ends with a hash."""
    return make_model_file_name(model.method_name, model.seed)


def check_model_dir_names(models: T.Iterable[ModelInfo]) -> None:
    """Check that the models get different directories in `write_evaluation_reports`.

    Raises:
        ValueError: If several models (`ModelInfo.label`) map to the same directory name.
    """
    label_to_dir_name = {m.label: get_model_dir_name(m) for m in models}
    num_models_per_dir = collections.Counter(label_to_dir_name.values())
    if clashes := sorted(d for d, n in num_models_per_dir.items() if n > 1):
        raise ValueError(f"Several models map to the output directories {clashes}. Rename the"
                         f" methods.")


def group_multi_model_methods(
    results: T.Iterable[EvaluationResult],
) -> dict[tuple[str, str, str], dict[str, tuple[EvaluationResult, ...]]]:
    """Group results by evaluation set, then by method, keeping the methods with several models
    on that set.

    Returns:
        (dataset, split, evaluation set name) -> method name -> the results of its models.

    Raises:
        ValueError: See `methods.check_method_models`.
    """
    key_to_results: dict[tuple[str, str, str], list[EvaluationResult]] = {}
    for r in results:
        s = r.evaluation_set
        key_to_results.setdefault((s.dataset, s.split, s.name), []).append(r)
    key_to_methods = {key: {name: models for name, models in group_models_by_method(rs).items()
                            if len(models) > 1}
                      for key, rs in key_to_results.items()}
    return {key: methods for key, methods in key_to_methods.items() if methods}


def write_evaluation_reports(
    results: T.Sequence[EvaluationResult],
    out_dir: str | Path,
    *,
    table_metrics: T.Sequence[str],
    method_average_tables: T.Mapping[tuple[str, str, str], pd.DataFrame] | None = None,
    write_review_curves: bool = False,
) -> list[Path]:
    """Write the files of `irap-eval evaluate` (see the package README) to `out_dir`.

    Nothing is written if a check fails.

    Args:
        results: At most one result per model and evaluation set.
        table_metrics: The metrics of the per-attribute tables, e.g. 'mF1'.
        method_average_tables: (dataset, split, evaluation set name) -> a
            `to_method_average_table`, written as `method_averages_<key>.csv`.
        write_review_curves: Whether to write the review curves of the results of `probs`
            predictions (`to_review_curve_table`) as `review_curves_<key>.csv`, one file per
            evaluation set with such results.

    Returns:
        The written files.

    Raises:
        ValueError: If several models map to one directory (see `check_model_dir_names`), two files
            map to one path, e.g. for evaluation sets named 'a b' and 'a_b', a table cannot be
            made (see `to_per_attribute_table` and `to_average_table`), or
            `write_review_curves` is True but no result is of `probs` predictions.
    """
    check_model_dir_names(r.model for r in results)
    out_dir = Path(out_dir)
    with_intervals = any(r.intervals is not None for r in results)
    long_table = to_long_table(results)
    table_files = [(out_dir / "summary_long.csv", long_table.set_index("model"))]
    for key, name_to_table in to_evaluation_set_tables(long_table, table_metrics,
                                                       with_intervals).items():
        table_files += [(out_dir / to_valid_file_name(f"{table_name}_{'_'.join(key)}.csv"), table)
                        for table_name, table in name_to_table.items()]
    table_files += [(out_dir / to_valid_file_name(f"method_averages_{'_'.join(key)}.csv"), table)
                    for key, table in (method_average_tables or {}).items()]
    if write_review_curves:
        curve_table = to_review_curve_table(results)
        if curve_table.empty:
            raise ValueError("No result is of probs predictions, so there are no review curves"
                             " to write.")
        table_files += [
            (out_dir / to_valid_file_name(f"review_curves_{'_'.join(key)}.csv"),
             table.set_index("model"))
            for key, table in curve_table.groupby(list(EVALUATION_SET_COLUMNS), sort=False)]
    json_files = [
        (out_dir / get_model_dir_name(r.model) / to_valid_file_name(
            f"metrics_{r.evaluation_set.dataset}_{r.evaluation_set.split}"
            f"_{r.evaluation_set.name}.json"),
         json.dumps(to_json_dict(r), indent=2, ensure_ascii=False, allow_nan=False))
        for r in results]
    num_files_per_path = collections.Counter(path for path, _ in [*table_files, *json_files])
    if clashes := sorted(str(p) for p, n in num_files_per_path.items() if n > 1):
        raise ValueError(f"Several outputs map to the files {clashes}. Pass at most one result per"
                         f" model and evaluation set, with distinct evaluation-set names.")
    path_to_table, path_to_json = dict(table_files), dict(json_files)

    for path, text in path_to_json.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    out_dir.mkdir(parents=True, exist_ok=True)
    for path, table in path_to_table.items():
        table.to_csv(path)
    return [*path_to_json, *path_to_table]
