# iRAP evaluation

Evaluation of saved iRAP model predictions, as a library with a thin command-line tool, `irap-eval`:

- a [prediction file format](docs/prediction_format.md) for class distributions or hard predictions, with classes identified by iRAP code,
- the [iRAP metrics](docs/evaluation.md), whose macro-averages are over the labeled classes, and their `_lp` variants over the labeled or predicted classes, which equal those of the training-time evaluation in `vidlu_irap_gaim`,
- the [manual review proportion](docs/evaluation.md#manual-review-proportion): the proportion of an attribute's labeled segments that have to be reviewed, least confident first, for its macro F1 to reach a target, by default 0.9,
- the per-class [AUROC and informedness](docs/evaluation.md#auroc-and-informedness),
- the uninformed [baselines](docs/evaluation.md#baselines) as prediction files,
- bootstrap confidence intervals and method comparisons that resample stretches of roads of at most 1 km and include the spread of a method's models (e.g. training seeds),
- ensembling, CSV and markdown tables, and export as iRAP coding tables.

It needs numpy, pandas, pyarrow and the torch-free core of [`irap_data`](../irap_data/), not torch.

## Installation

From the irap-tools checkout:

```bash
uv pip install -e packages/irap_data -e "packages/irap_evaluation[xlsx]"
```

From another project:

```bash
uv pip install "irap-data @ git+https://github.com/Ivan1248/irap-tools#subdirectory=packages/irap_data" \
               "irap-evaluation[xlsx] @ git+https://github.com/Ivan1248/irap-tools#subdirectory=packages/irap_evaluation"
```

The `xlsx` extra (xlsxwriter) is needed only for `.xlsx` coding tables.

## Command-line use

```bash
DATA=/data/iRAP-Vietnam-2026-11-26   # the directory of the dataset, with its metadata

# Check files.
irap-eval validate resnet.val.predictions.parquet vit.val.predictions.parquet

# Ensemble two models (the weighted mean of their distributions). By default, they must predict the
# same segments and attributes; --segment-combination and --attribute-combination can choose their
# intersection or union.
irap-eval ensemble resnet.val.predictions.parquet vit.val.predictions.parquet \
    --name resnet+vit -o resnet+vit.val.predictions.parquet

# Score files, with 95 % bootstrap intervals from 1000 resamples.
irap-eval evaluate $DATA resnet.val.predictions.parquet vit.val.predictions.parquet \
    resnet+vit.val.predictions.parquet --out results/ --bootstrap 1000 --table-metrics mF1 MCC

# Score other metrics than the default ones, e.g. the total over attributes of the number of
# classes with a recall above 0 (see docs/evaluation.md#metrics).
irap-eval evaluate $DATA resnet.val.predictions.parquet --out results/ \
    --metric-names amF1 amR amP amF1_lp 'totnc_{R>0}' aminR aECE aNLL --table-metrics 'nc_{R>0}'

# Compare two methods on the full set (the default), or with --set reference on the reference
# set, e.g. if a model requires context frames and so lacks the first segments of each road. Each
# method has several models: files with the same model.method_name in the header and distinct
# model.seed values.
irap-eval compare $DATA resnet_seed*.val.predictions.parquet vit_seed*.val.predictions.parquet \
    --a resnet --b vit

# Write a model's predictions on two splits as one iRAP coding table, with the probability of each
# code on a second sheet.
irap-eval export-coding-table $DATA resnet+vit.val.predictions.parquet \
    resnet+vit.test.predictions.parquet -o resnet+vit.xlsx --confidence-table

# Copy files of the old dataset name 'vietnam' with the name of the build they were predicted on.
irap-eval set-dataset *.predictions.parquet --from vietnam --to iRAP-Vietnam-2026-10-09 -o renamed/

# Copy the files of a method with another method name, named <method>_seed<seed>.<split>.predictions.parquet.
irap-eval set-method seq_enh_seed*.test.predictions.parquet --method-name ResNet-SE \
    --method-display-name "ResNet + SE" -o renamed/

# Write the baselines of a split from the class frequencies of the training split: the prior
# (Prior_seed0.test.predictions.parquet) and 100 prior-random models (PriorRandom_seed<seed>.…).
irap-eval baselines $DATA --dataset iRAP-Vietnam-2026-11-26 --split test -o baselines/

# Score the manual review proportion for mF1 0.8 and the macro AUROC and informedness, and write
# the review curves.
irap-eval evaluate $DATA resnet.val.predictions.parquet --out results/ --write-review-curves \
    --metric-names amF1 aMRP80 amAUROC amJ
```

Run `irap-eval <command> --help` for all options.

### Outputs of `evaluate`

`evaluate` scores each file on up to three [evaluation sets](docs/evaluation.md#evaluation-sets): `reference`, the same for all models, `full`, all segments with an image, for the models that predict all of them, and `compatible`, which matches the model's context offsets. Nulls in a file are scored according to `--null-policy` ([invalid attribute predictions](docs/evaluation.md#invalid-attribute-predictions)). It also takes the files of a model on several splits, which must agree in the model's training and early stopping splits.

Models are labeled `<method>` or `<method>/seed<seed>`. Every output records `split_use`: whether the model was trained on the scored split, used it for early stopping, may have been trained on it, or held it out ([terms](docs/evaluation.md#terms)). `evaluate` writes to `--out`:

| File | Content |
|---|---|
| `summary_long.csv` | One row per model, evaluation set, attribute (or `average` or `total` for an [attribute aggregate](docs/evaluation.md#metrics), with the metric name without its `a` or `tot` prefix) and metric, with the method, seed, `split_use`, null policy and confidence bounds. `ci_num_undefined` counts the undefined bootstrap resamples, which the bounds leave out. |
| `averages_<dataset>_<split>_<set>.csv` | Model rows × `split_use` and a column per attribute average or total, e.g. `amF1` and `totnc_{R>0}`. |
| `method_averages_<dataset>_<split>_<set>.csv` | Only with `--null-policy first_class` and methods with several models: method rows × the number of models, the null policy, `split_use` and the means of the attribute averages and totals over models. The confidence bounds include the spread of the models. |
| `per_attribute_<metric>_<dataset>_<split>_<set>.csv` | Attribute rows × model columns, with the attribute average and total last, if they are computed. |
| `review_curves_<dataset>_<split>_<set>.csv` | Only with `--write-review-curves`: one row per point of the [review curve](docs/evaluation.md#manual-review-proportion) of each attribute of each `probs` file, with the model, method, seed, `point` (0 before the review to 50 after the review of all segments), `review_proportion`, `macro_f1` (over the labeled classes) and `accuracy`. |
| `<model>/metrics_<dataset>_<split>_<set>.json` | All metrics and intervals, and for each attribute the iRAP codes of its classes, the per-class precision, recall, F1, informedness, AUROC and support, the confusion matrix (rows = ground truth), and for `probs` files the [review curve](docs/evaluation.md#manual-review-proportion). Undefined values are `null`. The directory name is the model's name in file names (`make_model_file_name`): `<method>` or `<method>_seed<seed>`, with characters other than letters, digits, `.` and `-` replaced by `_`, and a method name that would make the name longer than 255 bytes cut and followed by a hash of it, as in prediction file names. |

## Python use

See [`docs/prediction_format.md`](docs/prediction_format.md#examples) for writing prediction files. Scoring:

```python
from irap_data import load_irap_metadata
import irap_evaluation as ie

metadata = load_irap_metadata("/data/iRAP-Vietnam-2026-11-26")
predictions = ie.read_predictions("resnet.predictions.parquet")
reference_set = ie.get_reference_set(metadata, "iRAP-Vietnam-2026-11-26", "val")
result = ie.evaluate_predictions(predictions, reference_set)
intervals = ie.compute_bootstrap_intervals([result], num_resamples=1000)
print(result.metrics.aggregates["amF1"], intervals.aggregates["amF1"])
print(result.metrics.per_attribute["mF1"]["Lane width"])
class_metrics = ie.compute_class_metrics(result)

# Methods with several models: means over models, intervals and differences.
results = [ie.evaluate_predictions(ie.read_predictions(path), reference_set) for path in paths]
method_to_results = ie.group_models_by_method(results)
print(ie.compute_method_metrics(method_to_results["resnet"]).aggregates["amF1"],
      ie.compute_bootstrap_intervals(method_to_results["resnet"]).aggregates["amF1"])
differences = ie.compare_methods(method_to_results["resnet"], method_to_results["vit"], ["amF1"])
print(differences.aggregates["amF1"])  # MetricDifference(difference, interval)

# Other evaluation sets: the full set, the model-compatible set of some context offsets and
# in-split offsets (here none), and a subset, e.g. one region.
full_set = ie.get_full_set(metadata, "iRAP-Vietnam-2026-11-26", "val")
model_compatible_set = ie.get_model_compatible_set(metadata, "iRAP-Vietnam-2026-11-26", "val",
                                                   (0, -1, -4), ())
north_set = ie.select_evaluation_subset(reference_set, is_north, name="north")
```

Tables, JSON documents and the files of `irap-eval evaluate`:

```python
from irap_evaluation.reports import evaluation_report

long_table = evaluation_report.to_long_table([result])
print(evaluation_report.to_average_table(long_table))
evaluation_report.write_evaluation_reports([result], "results/", table_metrics=["mF1"])
```

## Coding tables

`export-coding-table` (`irap_evaluation.reports.coding_tables`) writes one row per predicted segment of the given files of one model, e.g. one file per split. The layout is that of `--template`, by default [`coding_table_template.json`](src/irap_evaluation/reports/data/coding_table_template.json):

- attribute columns: the iRAP code of the most probable class,
- location columns: from the dataset metadata, with the end coordinates from the next segment,
- other columns: blank, with the reason in the template's `_comment`.

A `.csv` file is UTF-8 with a byte order mark, so that Excel shows Vietnamese section names correctly.

## Layout

The layers import only downward:

```
irap_evaluation/
├─ predictions, prediction_io                        The Predictions datatype and the file format
├─ metric_names, metrics                             Metric names, statistics and computation
├─ evaluation_sets, evaluation                       Scoring a model on an evaluation set
├─ methods, bootstrap                                Means over models, intervals and comparisons
├─ ensembling, baselines                             Combining predictions, uninformed baselines
├─ reports/                                          Tables and JSON documents of results
│                                                    (evaluation_report), coding tables
└─ tools/                                            The irap-eval command (cli)
```
