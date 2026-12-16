# irap_data

Data access and inspection for iRAP road-attribute datasets iRAP-BH and iRAP-Vietnam, in which each road segment has an image and labels for a set of road attributes.

The code is based on code by Marin Kačan (see [docs/differences-to-the-original-dataset-code.md](docs/differences-to-the-original-dataset-code.md)).

## Installation

```bash
uv pip install -e packages/irap_data           # from an irap-tools checkout
uv pip install "irap-data[torch] @ git+https://github.com/Ivan1248/irap-tools#subdirectory=packages/irap_data"
```

Without extras, the package needs only NumPy, and `import irap_data` does not import PyTorch. The extras add the modules marked in the [package layout](#package-layout): `torch` for the PyTorch datasets, `viewer` for the dataset viewer (includes `torch`), and `report` for the plots of the statistics report (Matplotlib).

## Data layout

Each dataset has a name, a key of `DATASET_PRESETS`: `iRAP-BH` (`BH_DATASET_NAME`), and one name per iRAP-Vietnam build, named by the date of its metadata, e.g. `iRAP-Vietnam-2026-11-26` (`VIETNAM_DATASET_NAMES`). A name stands for one build, so that predictions and scores of different builds are not mixed. The name is not checked against the files.

Set `IRAP_HOME` (or `DATASETS_PATH`) to a directory that contains a directory per dataset, named like the dataset, e.g. `iRAP-BH/` and `iRAP-Vietnam-2026-11-26/`, with the images and the metadata. These are the defaults when no directory is given.

A metadata directory contains `splits.json`, `segment_id_to_data_paths_rel.json`, `segment_id_to_road_data.json`, `attribute_metadata.json` and `road_id_to_segment_id_sequence.json`. The iRAP-BH one also contains `seg_to_res/{train,val,test}.pickle` for the [N-context filter](#segment-selection). An iRAP-Vietnam one can also contain `unlabeled_segment_id_to_location.json`, the coordinates of unlabeled segments.

## Usage

```python
from irap_data import ContextWindow, make_bh_data, make_vietnam_data

# The segment itself, the previous one and the one 4 back, all required (the default).
window = ContextWindow.required((0, -1, -4))
splits = make_bh_data(context_window=window, use_ncontext_filter=False)  # from $IRAP_HOME
train = splits["train"]
print(len(train), train.info.class_counts)

example = train[0]
# {"rgb": (S, 3, H, W) float tensor in [0, 1], "target": (A,) LongTensor (-1 = unlabeled),
#  "segment_id": str, "sequence_id": str}

# Missing attributes become -1, and an empty test split is left out.
vn = make_vietnam_data(dataset_name="iRAP-Vietnam-2026-11-26",
                       dataset_dir="/data/iRAP-Vietnam-2026-11-26")

# Also the segments whose context frames are not all available, with missing frames (all NaN).
vn = make_vietnam_data(dataset_name="iRAP-Vietnam-2026-11-26",  # from $IRAP_HOME
                       context_window=ContextWindow.optional_except_zero((0, -1, -4)))
```

Labels and segment selection without images or PyTorch:

```python
from irap_data import ContextWindow, load_irap_metadata, select_preset_split_segments

metadata = load_irap_metadata("/data/iRAP-Vietnam-2026-11-26")
val = select_preset_split_segments(metadata, "iRAP-Vietnam-2026-11-26", "val",
                                   ContextWindow.required((0, -1, -4)))
print(len(val.segment_ids), metadata.vocabulary.class_counts)
```

A folder of unlabeled images, ordered by file name:

```python
from irap_data import ContextWindow, InferenceImageDataset

ds = InferenceImageDataset.from_folder(
    "/path/to/images", reference_dataset=splits["test"],
    context_window=ContextWindow.required((0, -1, -4)))
```

### Segment selection

`irap_data.metadata.select_split_segments` selects the segments of a split for the datasets and the statistics. It keeps a segment if it has an image (an `rgb` path other than `NONE`), labels, and a complete context window.

- **Labels.** A segment needs a label of every attribute that is read, unless `allow_missing_attributes` (iRAP-Vietnam). A dataset reads its `attributes`, and the evaluation sets and the statistics read those of the release (`DatasetPreset.attributes`, `get_preset_vocabulary`). So the attributes that only the original iRAP-BH build lists, e.g. the speed limits, do not affect these selections.

- **Context window.** A `ContextWindow` has the context offsets of a model in the order of the frames of an example (0 is the segment itself, −1 the previous segment in its road sequence), and two contiguous ranges of positions that start and end at offsets. The window of a segment is complete if:
  - every position in `required_range` is inside the road sequence and has an image, also the positions between frames, since a road sequence has no gaps, e.g. −3 and −2 of `range(-4, 1)` for the offsets (0, −1, −4);
  - every position in `in_split_range`, a part of `required_range`, is in the split group of the segment (see "In-split offsets" below).

  The frames at the other offsets are optional. `ContextWindow.required(offsets, in_split_offsets=())` requires the span of the offsets and keeps the span of the in-split offsets in the split group, and `ContextWindow.optional_except_zero(offsets)` requires only offset 0. `info.context_window` holds the window of a dataset.
- **Optional offsets and missing frames.** With `ContextWindow.optional_except_zero((0, -1, -4))`, every segment with an image, labels and a road sequence is kept. In iRAP-Vietnam this adds the first labeled segments of each road sequence and the short sequences, which `required((0, -1, -4))` leaves out: 1,715 of the 13,663 train segments, 149 of the 1,563 val segments and 135 of the 1,372 test segments (local copy of the 2026-11-11 metadata). A missing context position is None in `segment_id_to_context_ids`, and its frame in `rgb` is all NaN (`irap_data.missing_frames`). The color jitter leaves such frames as they are, and a model recognizes them with `compute_frame_presence`.
- **BH N-context filter.** `make_bh_data` requires `use_ncontext_filter`. With `True`, it restricts each labeled split, as the original code does, to the segments in its `seg_to_res/<split>.pickle` whose 10 preceding and 10 following segments on the road are in the same file (`load_ncontext_segment_ids`). The selected segments are then the same for any context offsets with `max(abs(context_offsets)) ≤ 10`. Recent work does not use the filter, and `DATASET_PRESETS`, the evaluation sets and `IRAP_DATASET_FACTORIES` do not apply it. iRAP-Vietnam has no `seg_to_res` files.
- **Reference set.** The reference set of a split is the segments with a complete `reference_context_window` of the release in `DATASET_PRESETS` (`select_reference_split_segments`), which requires the `reference_context_offsets` and keeps the `reference_in_split_offsets` in the split group. All models whose required and in-split ranges lie within these can be scored on it. For BH, these are the segments that the sequential enhancement of Kačan et al. can predict: images at −14…10, and the −10…10 window of base-model outputs in the segment's split.
- **In-split offsets.** A model that reads base-model outputs of its context segments, like sequential enhancement, uses them only within the split, because the outputs on training segments are optimistic. These positions are the in-split range of its window. A labeled split and its unlabeled split, e.g. `val` and `unlabeled_val`, form a split group and count as one split here (`get_split_group`), since the iRAP-Vietnam frames between the labeled segments of a road are in the unlabeled split. The other context segments, e.g. the frames of a per-segment model, may be in any split.
- **Unlabeled splits.** `splits.json` can contain `unlabeled_train`, `unlabeled_val` and `unlabeled_test` (unlabeled segments from the same sequences or areas as the labeled split) and `unlabeled_unlocated` (segments with an unknown relationship to the other splits). The datasets return them with all targets `-1`. The context-window check applies to them, the N-context filter does not.
- **Segments in no road sequence.** A segment that is in no road sequence has no context window. `select_split_segments` warns about such segments, as they point to incomplete metadata.
- **Subsets.** Indexing, `permute` and `split` keep the `info` of the whole split, so its `segment_ids` and `attr_to_num_labeled` no longer describe the examples. `IRAPDataset.restrict_to_segments(segment_ids)` gives a subset whose `info` does, e.g. for the labeled part of a semi-supervised split.
- **Training subsets.** `make_irap_data` (and so `make_vietnam_data` and `make_bh_data`) restricts the examples of the training split to a random subset of its labeled segments with `train_subset_unit`, `train_subset_seed` and `train_subset_fraction`, e.g. `make_vietnam_data(dataset_name=..., train_subset_unit="segment", train_subset_seed=0, train_subset_fraction=0.25)`. They have no defaults, so that experiment names contain them.
  - The units are permuted by the seed, and the shortest prefix with the given number of labeled segments is kept (`select_split_subset`, `select_segment_subset`). So the subsets of one seed and unit are nested.
  - Unit `"segment"`: single segments, so that a subset spans all roads, and its size is separate from the diversity of the roads. Unit `"road"`: whole road sequences, which exceed the number by less than the last road.
  - The labeled segments are those of the split with road data, an image and a road sequence, so the subset depends neither on the attributes nor on the context window.
  - The other splits are whole. The context frames are not restricted, so a kept segment has the context window of the whole split. `info` describes the subset, e.g. its `segment_ids`, `attr_to_num_labeled` and the class counts of `compute_class_occurrence_counts(info)`.

### Conventions

- Targets use `-1` (`irap_data.metadata.IGNORE_LABEL_INDEX`) for a missing label, as `torch.nn.CrossEntropyLoss(ignore_index=-1)` expects.
- Class indices follow the value order of `attribute_value_to_irap_number` in `attribute_metadata.json` (see `ClassVocabulary`).
- `make_bh_data` and `make_vietnam_data` load the attributes of their release (`DatasetPreset.attributes`, the 43 canonical attributes) as the targets, so all builds have the attributes of the evaluation sets. `attributes=None`, the default of `make_irap_data`, loads every attribute of `attribute_metadata.json`.
- `Dataset.info` is a `LazyDict`: `info["class_counts"]` and `info.class_counts` are equivalent, and `Lazy(...)` entries are computed on first access.
- The datasets do not normalize images. `info.pixel_stats` holds the mean and standard deviation to normalize with, by default `RGB_MEAN` and `RGB_STD` in `irap_data.irap_dataset`. By default, `make_irap_data` fits images to `INPUT_DIM`, (width, height, channels) = (384, 288, 3), by resizing them to the width 384 and padding or cropping the height (`fit_mode="fit_width"`). All releases then keep their full horizontal field of view. iRAP-BH images have exactly this size and pass through unchanged, and 1920×1080 iRAP-Vietnam images become 384×216 with 36 rows of the mean color above and below. `image_utils.fit_to_size` lists the other modes.

## Dataset viewer

```bash
IRAP_HOME=/path/to/IRAP_HOME irap-dataset-viewer
IRAP_HOME=/path/to/IRAP_HOME irap-dataset-viewer --server.port 8502  # options of `streamlit run`
```

The viewer finds the datasets under `$IRAP_HOME`, filters segments by attribute value, and shows the road sequence around each segment.

## Dataset statistics report

`irap-dataset-stats` computes the class frequencies and other statistics of a release from its metadata, without images or PyTorch.

```bash
irap-dataset-stats report iRAP-Vietnam-2026-11-26 -o reports/vietnam
irap-dataset-stats report iRAP-BH --metadata-dir /data/iRAP-BH -o reports/bh --context-offsets 0,-1,-4
irap-dataset-stats plot iRAP-Vietnam-2026-11-26 --split train --sort-attributes imbalance --sort-classes count -o vietnam_skew.pdf
```

`report` writes one report for each selection of segments (see `SELECTION_DESCRIPTIONS` in `irap_data.reports.statistics`):

| Selection | Segments | Report |
|---|---|---|
| `labeled` | With an image and labels | `<dataset>_labeled_segments` |
| `with_context` | With a complete context window for the context offsets of the release (the [reference set](#segment-selection)) | `<dataset>_labeled_segments_with_context` |
| `model` | With a complete context window for `--context-offsets`. Written only if it differs from `with_context` | `<dataset>_labeled_segments_with_context_<offsets>` |

Each report is an HTML page with a class-frequency plot per labeled split (`--plot-format`, `--no-plots`), a segment map `<report>_map.html` (`--no-map`) and a `<report>_class_frequencies.csv` table. It covers split sizes, label coverage, class balance, rare classes (`--rare-fraction`), missing classes and the class frequencies of each attribute. Classes are counted in segments and in road sequences, since segments on the same road are strongly correlated. `<dataset>_statistics.json` holds all statistics.

The segment map shows the segments of all splits, colored by split, and fades those that the selection leaves out. Unlabeled segments are placed by `IRAPMetadata.segment_coordinates`. The page loads Leaflet and its basemap from the web.

`plot` draws the class frequencies of one split in one figure, in the format given by the extension of `-o`. A class without segments is drawn as a short red bar.
