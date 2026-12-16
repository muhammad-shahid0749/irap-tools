# Changelog

## 0.12.0 (2026-12-16)

### Added
- `make_irap_data(train_subset_unit=..., train_subset_seed=..., train_subset_fraction=...)` trains on a nested random subset of segments or roads.
- `select_segment_subset`, `select_split_subset`, `SubsetUnit`, `SUBSET_UNITS` and the parameter `segment_id_subset` of `select_split_segments` and `IRAPDataset`.
- `TRAINING_SPLIT`, the name of the training split.

## 0.11.0 (2026-12-14)

### Added
- The iRAP-Vietnam build `"iRAP-Vietnam-2026-12-13"`, without the filled-in roadside severity codes.
- `IRAPMetadata.road_id_to_sequence_geometry`: positions along road sequences by chainage (`compute_road_sequence_geometry`, `compute_road_span_m`, `MAX_GAP_WITHIN_SEQUENCE_PIECE_M`).
- `reports.statistics.compute_road_length_m`, `AttributeDistribution.missing_share`, `reports.formatting.format_sequence_length_range` and `format_road_length_km`.

## 0.10.0 (2026-12-04)

### Breaking changes
- **The selections, statistics and segment maps of a release have only its attributes** (`DatasetPreset.attributes`, the 43 canonical attributes): those of `select_preset_split_segments`, `select_reference_split_segments` and `compute_dataset_statistics` (see `get_preset_vocabulary`). Before, a segment of iRAP-BH also needed the labels of the 9 attributes that only the original build lists (52 attributes, against 43 in the FPZ build).
  - On the original iRAP-BH build, the labeled segments grow by 651 / 56 / 33 (train / val / test), e.g. the full set of val from 5,817 to 5,873 and of test from 6,577 to 6,610. The FPZ build and iRAP-Vietnam are unchanged. `make_bh_data` with the default attributes of 0.9.0 already selected these segments.
  - The statistics have no class distributions of the other attributes.
  - A build that lacks an attribute of its release is an error (`KeyError`).
- **`DatasetPreset` has the field `attributes`**, the default `attributes` of `make_bh_data` and `make_vietnam_data`.
- **`make_vietnam_data` takes its defaults from `VIETNAM_PRESET`**, the preset of every iRAP-Vietnam build. `allow_missing_attributes=None` is no longer accepted.
- `SplitSelection` has the field `vocabulary`, the attributes and classes of its labels.
- `reports.statistics.compute_selection_statistics` takes the vocabulary of the labels, e.g. `get_preset_vocabulary`.
- `IRAPMetadata.restrict_to_attributes` is removed. `IRAPDataset` takes `attributes` instead, as `make_irap_data` does.

### Added
- `get_preset_vocabulary`, `compute_preset_split_labels` (the labeled segments of a split as a release selects them) and `VIETNAM_PRESET`.
- The parameter `attributes` of `compute_split_labels`, `select_split_segments` and `IRAPDataset`, the attributes of the labels.

## 0.9.0 (2026-12-04)

### Breaking changes
- **`make_bh_data` and `make_vietnam_data` load the 43 canonical attributes by default** (`attributes=IRAP_BH_ATTRS_TO_INCLUDE`), in the canonical order, instead of every attribute of `attribute_metadata.json` (52 in the original iRAP-BH build and in iRAP-Vietnam). The targets of all builds then have the same attributes in the same order.
  - A segment that lacks only codes of other attributes is now complete. With `allow_missing_attributes=False`, the original iRAP-BH build keeps 651 / 56 / 33 more train / val / test segments.
### Added
- `make_irap_data(attributes=...)` selects the target attributes and their order. The default, None, keeps every attribute.
- `IRAPMetadata.restrict_to_attributes`.

## 0.8.0 (2026-12-03)

### Breaking changes
- `make_missing_frame_like` is removed. A missing frame can be made with `torch.full_like(frame, torch.nan)`.
- `stack_frames` raises a `ValueError` for a present frame with NaN values, as `insert_missing_items` does for any present item.

### Added
- `insert_missing_items` and `compute_item_presence` apply the marker of missing frames to items of any shape, e.g. the per-segment outputs that a sequential model reads. `stack_frames` and `compute_frame_presence` use them. `compute_item_presence` returns its result on the CPU, after a single transfer from the device.
- `get_segment_ids_around` (formerly the private `_get_segment_ids_around`) returns the segments at offsets from a segment in its road sequence, without checking that they are available.
- `get_split_group_segment_ids` returns the segments of the split group of a split.

## 0.7.0 (2026-12-02)

### Breaking changes
- **New dataset names.** Each dataset name now stands for one build of the metadata. This keeps predictions and scores of different builds apart.
  - `DATASET_PRESETS`, `IRAP_DATASET_FACTORIES` and the `dataset_name` in `info` use `"iRAP-BH"` (`BH_DATASET_NAME`) instead of `"bh"`.
  - Each iRAP-Vietnam build has its own name instead of `"vietnam"`: `"iRAP-Vietnam-2026-10-09"` and `"iRAP-Vietnam-2026-11-26"` (`VIETNAM_DATASET_NAMES`). Their presets are equal.
  - The names are not checked against the files of a directory.
- **`make_vietnam_data` requires `dataset_name`,** one of `VIETNAM_DATASET_NAMES`, so that the build is part of every call and experiment string. `make_vietnam_data()` without it now fails.
- **Default directories are named after the datasets.** Each default directory holds the images and the metadata:
  - `$IRAP_HOME/iRAP-BH/` instead of `IRAP_BIH/` with `IRAP_BIH_METADATA/`.
  - `$IRAP_HOME/<Vietnam name>/` instead of `IRAP_Vietnam/`.
  - `get_default_irap_paths(name)` is replaced by `get_default_dataset_dir(name)`.
  - `resolve_irap_paths` and `make_bh_data` default the metadata directory to the dataset directory. For the N-context filter, `seg_to_res/` must be in it.
- The dataset viewer finds the datasets as `<datasets_dir>/<dataset name>/`.

## 0.6.0 (2026-11-29)

### Breaking changes
- **Context windows replace context offsets.** Anywhere you passed `context_offsets`, you now pass one `context_window: ContextWindow`. This affects `IRAPDataset`, `make_irap_data`, `make_bh_data`, `make_vietnam_data`, `InferenceImageDataset` (and its `from_folder`), `select_split_segments`, `select_preset_split_segments` and `compute_segment_context_ids`.
  - Migration: `context_offsets=(0, -1, -4)` becomes `context_window=ContextWindow.required((0, -1, -4))`.
  - `info["context_offsets"]` is now `info["context_window"]`. `dataset.context_offsets` is now a read-only tuple property.
- `select_preset_split_segments` requires a context window. Previously, `context_offsets=None` selected the reference set. To get the reference set, use the new `select_reference_split_segments(metadata, dataset_name, split)`.
  - The reference set of a split is the set of segments of the split that have a complete context window for the reference offsets of the release (`DatasetPreset.reference_context_offsets` and `reference_in_split_offsets`). A model whose context offsets and in-split offsets lie within the reference offsets can predict every segment of the reference set, so the evaluation scores all such models on the same segments.
- `DatasetPreset` has a new required field, `reference_in_split_offsets` (a `range`).
- `compute_num_labeled_per_attribute` takes attribute names instead of a `ClassVocabulary`. In `compute_segment_context_ids`, `sequence_index` can only be passed by keyword.

### Changes to which segments are selected
- **The whole span is now required.** A window now requires images at every position from its smallest to its largest offset. For example, `(0, -1, -4)` now also requires images at −3 and −2. Some segments may drop out.
- **An `rgb` path of `NONE` means no image.** Previously, any entry in `segment_id_to_data_paths_rel.json` counted as an image.
- **The BH reference set has changed.** It is now the set of segments that the sequential enhancement of Kačan et al. can predict: images at −14…10, with −10…10 in the segment's split. Before, it was images at −10…10 with no split requirement. The Vietnam reference offsets have not changed (−4…0, no in-split offsets).

### New
- **In-split offsets:** with `ContextWindow.required(offsets, in_split_offsets=...)`, every position between the smallest and the largest in-split offset must be in the split of the predicted segment or in the matching unlabeled split. For example, `unlabeled_val` counts for `val` (see `get_split_group`). Use in-split offsets for models that read base-model outputs of their context segments, such as sequential enhancement, because those outputs are optimistic on training segments.
- **Optional context frames:** `ContextWindow.optional_except_zero(offsets)` requires only the segment itself. A missing context frame is a frame filled with NaN. Use `compute_frame_presence(frames)` to detect missing frames and `make_missing_frame_like` to create one. Color jitter leaves missing frames unchanged. On iRAP-Vietnam with `(0, -1, -4)`, this keeps about 12% more segments per split.
- `IRAPDataset.restrict_to_segments(segment_ids)` returns a subset whose `info` (`segment_ids`, `attr_to_num_labeled`) describes that subset.
- New names: `DEFAULT_CONTEXT_WINDOW`, `DatasetPreset.reference_context_window`, `NO_DATA_PATH` and `IRAPMetadata.segment_ids_with_image`.
- `InferenceImageDataset` raises an error for an in-split range other than `{0}`, because a folder of images has no splits.

## 0.4.0 (2026-11-23)

### Breaking changes
- `make_bh_data` now requires `use_ncontext_filter`, with no default. Calls that relied on the old default (`True`) now fail instead of silently loading different data. Pass `use_ncontext_filter=True` to keep the old behaviour.
- `make_vietnam_data` no longer accepts `use_ncontext_filter`.
- `DatasetPreset` no longer has a `use_ncontext_filter` field. `reference_context_offsets` is now a `range` with step 1 that contains 0.

### Changes to which segments are selected
- **The BH N-context filter is no longer applied by default.** `DATASET_PRESETS`, `select_preset_split_segments` (and so the evaluation sets) and `IRAP_DATASET_FACTORIES["bh"]` all leave it out. As a result, all labeled BH segments with a complete context window are now available.

Changes before 0.4.0 are not listed.
