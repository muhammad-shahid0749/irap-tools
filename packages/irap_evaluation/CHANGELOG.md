# Changelog

## 0.10.0 (2026-12-16)

Requires irap_data 0.12.0.

### Breaking changes
- **`MCC` is 0 instead of NaN if all predictions are one class and the labels are not**, so `aMCC` no longer leaves out such attributes.
- `ModelInfo` refuses a blank method name.
- `copy_predictions_with_fields(source, target, {"dataset": new}, expected={"dataset": old})` replaces `copy_predictions_with_dataset`.
- None early stopping splits or in-split offsets raise `PredictionFormatError` instead of `TypeError`.
- `compute_class_metrics(result)` also computes `J` and `cAUROC` by default.
- `MANUAL_REVIEW_METRICS` holds `GENERIC_MANUAL_REVIEW_PROPORTION` (`MRP<NN>`), with which `ParsedMetricName.generic_base` is compared.

### New
- `MRP<NN>`: the manual review proportion for any target from 1 to 100 %, e.g. `aMRP80` (`parse_review_target`).
- `irap-eval evaluate --write-review-curves` writes the review curves as `review_curves_<dataset>_<split>_<set>.csv`.
- `J` and the exact `cAUROC` per class, with aggregations such as `amJ` and `amAUROC`, AUROC also of `hard` files and without bootstrap intervals.
- `irap-eval baselines` writes the prior and prior-random baselines from the training class frequencies (module `baselines`).
- `irap-eval set-method` copies prediction files with another method name.
- `replace_header_fields`, `get_header_field` and `copy_predictions_with_fields` replace or get fields of a header or its model by name.

## 0.9.0 (2026-12-14)

Requires irap_data 0.11.0.

### Breaking changes
- **The bootstrap resamples sequence blocks of at most 1 km**, in sequence pieces split at gaps over 100 m, instead of whole road sequences. The intervals and the fingerprints of all evaluation sets change.
- `EvaluationSet.segment_placement` (`SegmentPlacement`) replaces `sequence_ids`, `segment_sequence_ids` and `segment_sequence_indices`, and `EvaluationResult` has the field `max_block_length_m`.
- **Means over classes are over the labeled classes.** The suffix `_lp` gives the earlier labeled or predicted classes, which equal vidlu's, e.g. `amF1_lp`.
- `class_set` replaces `ignore_missing_classes` of `compute_review_curve`, which `compute_classification_metrics` and `describe_metric` no longer have. `IRAP_IGNORE_MISSING_CLASSES` and `ParsedMetricName.min_class_support` are removed.

### New
- `max_block_length_m` of `evaluate_predictions` (`--max-block-length-m`), the module `sequence_blocks` (`SegmentPlacement`, `compute_segment_placement`, `assign_sequence_blocks`) and `EvaluationResult.num_blocks`.
- The class-set suffixes `_lp` and `_all` (`ClassSet`, `CLASS_SET_SUFFIXES`, `CLASS_SET_METRICS`, `ParsedMetricName.class_set`, `get_class_set_metric_name`).

## 0.8.0 (2026-12-04)

Requires irap_data 0.10.0.

### Breaking changes
- **An evaluation set has only the attributes of its release** (`irap_data.DatasetPreset.attributes`, the 43 canonical attributes). On iRAP-BH, a segment no longer needs the labels of the 9 attributes that only the original build (52 attributes) lists, so its sets grow, e.g. the full set of val from 5,817 to 5,873 segments and of test from 6,577 to 6,610. The fingerprints of all evaluation sets change, also on iRAP-Vietnam, whose metadata lists 52 attributes.
- **`--attributes`, `AttributeSelection` and `ATTRIBUTE_SELECTIONS` are removed.** `select_evaluated_attributes` has no parameter `attributes`: it selects the labeled attributes of the evaluation set. `evaluate_predictions(attributes=...)` still scores given attributes. Predicted attributes outside the evaluation set are ignored, as before.

### Fixes
- `read_predictions`, `read_prediction_header` and `copy_predictions_with_header` raise `PredictionFormatError` for a file that is not a valid Parquet file, e.g. an empty file or a CSV file, rather than pyarrow's `ArrowInvalid`.

## 0.7.0 (2026-12-03)

### Breaking changes
- `ModelInfo` has the keyword field `other_training_datasets`: the datasets other than the predicted one that the model or its initial parameters were trained on, e.g. `("iRAP-BH", "LVD-1689M")`, `()` for none, or `None` if unknown. It is required, so that no caller drops it by omission. It is part of the model's identity: the files of a model and the models of a method must have the same one (`check_method_models`).
- `PredictionHeader` refuses a model whose other training datasets contain its `dataset`.
- Split and dataset names with surrounding whitespace are refused.
- The messages of `check_method_models` and `check_prediction_file_models` name the training data fields that differ.

### New
- The prediction header has the optional field `model.other_training_datasets`. Files without it are read with `None`. See `docs/prediction_format.md#other-training-datasets`.
- `make_composite_model_info` and ensembles take the union of the members' other training datasets, or `None` if a member's are unknown.
- `irap-eval validate` and `ensemble` print the other training datasets.
- `copy_predictions_with_header(source, target, update_header)` copies a prediction file with a changed header. `copy_predictions_with_dataset` uses it.
- `TRAINING_DATA_FIELDS` lists the `ModelInfo` fields of the training data, which the models of a method share. `get_model_field_name` names a field in texts, e.g. "training splits".

## 0.6.0 (2026-12-02)

Requires irap_data 0.7.0.

### Breaking changes
- The `dataset` of a prediction header must be one of the new names of irap_data 0.7.0, e.g. `"iRAP-BH"` or `"iRAP-Vietnam-2026-11-26"`. Files with `"bh"` or `"vietnam"` are refused where a preset is needed, e.g. by `irap-eval evaluate`.
- The file names of `irap-eval evaluate` contain the new names, e.g. `metrics_iRAP-Vietnam-2026-11-26_val_reference.json`.
- `irap-eval compare` compares on the full set by default, not on the reference set. `--set reference` restores the old behaviour.
  - A model that requires context frames lacks the first segments of each road, so it can only be compared on the reference set.
  - The command now refuses such a file with a message that suggests `--set reference`.

### New
- `copy_predictions_with_dataset(source, target, dataset, expected_dataset=...)` copies a prediction file with another dataset in its header. Everything else is kept, including header fields and key-value metadata that this version does not know. The copy is checked against the source.
- `irap-eval set-dataset FILES --from vietnam --to iRAP-Vietnam-2026-10-09 -o OUT_DIR` does this for files, e.g. those of the old name, which get the name of the build that they were predicted on.

## 0.5.0 (2026-11-29)

Requires irap_data 0.6.0.

### Breaking changes
- `get_evaluation_set(metadata, dataset, split, context_window, name)` takes a `ContextWindow` in place of `context_offsets`. It raises `ValueError` if the window has optional offsets.
- `get_model_compatible_set(metadata, dataset, split, context_offsets, in_split_offsets)` requires the in-split offsets. Pass `()` if there are none.
- `make_ensemble_model_info` is renamed to `make_composite_model_info`. It also covers a model trained on another model's outputs.
- `ClassMetrics.support` is removed. Use the per-class metric `metrics["supp"]` instead. The `support` field in the metrics JSON is unchanged.
- `MetricValues.averages` is renamed to `aggregates`. This applies to results, intervals and differences, and the key in the metrics JSON files is renamed the same way.
- `describe_attribute_average(name)` is replaced by `describe_attribute_aggregate(name, aggregation)`.
- **Output files of `irap-eval evaluate`:**
  - `averages_*.csv` columns use the full aggregate names, such as `amF1` and `totnc_{R>0}`.
  - `summary_long.csv` labels a row `average` or `total`.
  - `--table-metrics` accepts any computed metric and is checked against the metrics that were computed.
  - Per-model metrics directories are named with the new `make_model_file_name`, which is also used for prediction file names, so their names can differ from those written by 0.2.0.
- **Prediction header meaning:** `context_offsets` now lists only the offsets whose images the model requires. A model that accepts missing context frames (for example, with padding) should declare `[0]`, so that it is scored on the full set.

### Fixes
- `irap-eval evaluate` failed for method names longer than 255 bytes. In the name of a per-model metrics directory, a long method name is now cut and followed by a hash.

### Changes to evaluation sets
- The model-compatible set follows the new irap_data selection rules: images are required across the whole span of `context_offsets`, and the in-split offsets (see below) restrict it further. Scores on this set can therefore differ from those in 0.2.0.
- The BH reference set changed with irap_data 0.6.0. It now needs images at −14…10, with −10…10 in the split. Before, it needed images at −10…10.
- The reference and full sets also follow the new `NONE` image rule of irap_data 0.6.0.

### New
- **In-split offsets:** every position between the smallest and the largest in-split offset must be in the split of the predicted segment or in its unlabeled split.
  - The prediction header has an optional `in_split_offsets` field.
  - `EvaluationSet.in_split_offsets` holds them, and they select the model-compatible set together with the context offsets.
  - `irap-eval evaluate --in-split-offsets NAME=OFFSETS` overrides the header for a method.
  - An ensemble gets the union of its members' in-split offsets.
- **Minimum and maximum over classes**, for example `minR` and `maxIoU`.
- **Class sums:** the prefix `sum` adds up a per-class metric over classes, for example `sumR`. Over an empty class selection, a sum is 0, while a mean, minimum or maximum is NaN.
- **Attribute totals:** the prefix `tot` adds up the counts `n` and `nc` over attributes, for example `totnc_{R>0}`. Totals are integers. Totals of rates, such as `totmF1`, raise an error.
- **Class conditions** in metric names: `_{<per-class metric><op><number>}`, for example `nc_{R>0}` or `mF1_{supp<10}`. `nc` is now also valid without a support threshold.
- **Calibration error:** the metric `ECE` uses 15 equal-width bins (`NUM_CALIBRATION_BINS`).
- **Support as a metric:** the per-class metric `supp` is the class support.
- `irap-eval evaluate --metric-names` computes the metrics you choose instead of the defaults.
- New names: `ClassCondition`, `NUM_CALIBRATION_BINS`, `check_metric_names`, `can_compute_metric`, `is_count_metric`, `get_attribute_aggregate_name`, `AttributeAggregation`, `ATTRIBUTE_TOTAL_METRICS` and `make_model_file_name`.

## 0.2.0 (2026-11-23)

- The evaluation sets no longer apply the BH N-context filter (the change in irap_data 0.4.0), so BH sets can contain more segments than before. The BH reference set at this version is −10…10.

Changes made before 0.2.0, while the version was 0.1.0, are not listed.
