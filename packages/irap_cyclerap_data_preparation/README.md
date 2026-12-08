# CycleRAP data preparation

Turns CycleRAP coding tables and imagery into a dataset that
`irap_gaim.make_cyclerap_data()` loads.

Self-contained alongside `irap_vietnam_data_preparation`: every file this
pipeline writes carries a `_cyclerap` suffix, every code is a CycleRAP CAT ID
from the coding tool, and nothing here reads or writes an iRAP (BiH / Vietnam)
metadata file. The two can sit in the same datasets root without interfering.

## Prerequisites

- `uv pip install pandas openpyxl pyarrow numpy`
- A `CycleRAP_<release>/` dataset root with `_raw/` populated (see Layout).

## Layout

Every script takes a single positional `<data_dir>` — the release root — and
derives all subpaths from `layout_cyclerap.py`.

```
<data_dir>/                                        # e.g. CycleRAP_cityX
  _raw/
    CycleRAP_coding_tool.xlsm                      # the schema, from iRAP
    coding-tables/                                 # or coding-tables.zip
      *.xlsx                                       # the coded locations
  _work/                                           # intermediates, deletable
    rows_cyclerap.parquet
    parse_report_cyclerap.json
    build_report_cyclerap.json
  IMAGES/                                          # imagery, any nesting
  attribute_metadata_cyclerap.json                 # stage 0
  location_id_to_observations_cyclerap.json        # stage 2
  location_id_to_road_data_cyclerap.json
  road_id_to_location_id_sequence_cyclerap.json
  capture_geometry_cyclerap.json
  splits_cyclerap.json
```

## Stage 0 — the attribute schema

```bash
python schema_cyclerap.py $DATA_DIR
```

Reads the `Data Specification` sheet of `CycleRAP_coding_tool.xlsm` and writes
`attribute_metadata_cyclerap.json`: 55 upload columns → 12 location/text fields
and 43 codeable attributes (40 categorical, 3 numeric). It also records each
attribute's CV tier:

| Tier | Meaning | Count |
|---|---|---|
| 1 | direct visual evidence; the class is what the pixels show | 16 |
| 2 | visible, but the class boundary is metric (2 m, 0–1 m vs 1–3 m, 5°) or definitional | 18 |
| 3 | not obtainable from a static capture — flows, speeds, AADT | 9 |

`trained_attributes` is tiers 1 + 2, i.e. 34 attributes. Tier 3 stays in the
target vector so the metadata is complete, and
`get_cyclerap_trained_attribute_indices()` is what restricts the loss and the
metrics to the rest.

`ATTRIBUTE_TIERS` is validated against the coding tool on every run: an
attribute that is in one but not the other raises rather than being silently
dropped. The names contain en-dashes and are easy to mistype.

## Stage 1 — parse the coding tables

```bash
python parse_coding_tables_cyclerap.py $DATA_DIR
python parse_coding_tables_cyclerap.py $DATA_DIR --drop-rows-missing-attributes
```

Reads every Excel file under `_raw/coding-tables/`, finds the header row,
matches column names to the schema (case-, whitespace- and dash-insensitive),
and writes `_work/rows_cyclerap.parquet`.

- **`Image reference` is the join key.** It is what the `location_id` is derived
  from, and the only link between a coded row and its imagery. A row without one
  is dropped.
- Attribute cells may hold the CAT ID (`1`, `2`, …) **or** the option label
  (`Present`, `Not present`, …). Both are accepted and stored as the CAT ID.
- A blank cell becomes `-1`, which the loader maps to the ignore label. A row
  with no coded attribute at all is dropped; a row with *some* blanks is kept.
- The four GPS columns share a header name in the specification, so they are
  resolved by position, not by name.

`parse_report_cyclerap.json` records, per file and overall, what was dropped and
which attributes are blank in how many rows.

## Stage 2 — build the metadata

```bash
python build_metadata_cyclerap.py $DATA_DIR --angles 0,90,180,270
python build_metadata_cyclerap.py $DATA_DIR --angles 0
python build_metadata_cyclerap.py $DATA_DIR --angles 0,90,180,270 --unlabeled
```

### Observations and slots

An **observation** is one image plus its pose: the view angle, and the offset
along the road. A release declares a fixed list of angle **slots** in
`capture_geometry_cyclerap.json`. A location missing one of them keeps the slot,
with no path, and the loader masks it.

This is what lets one loader read both dataset shapes the project has: a
forward-only survey release declares one slot (`a000`), a crash-site capture
declares four (`a000, a090, a180, a270`). Files are matched as `<ref>_<angle>`,
`<ref>-<angle>`, zero-padded variants, an `<angle>/` subdirectory, or — for a
single-slot release — the bare reference.

### Sequences

`--sequence auto` (default) groups rows by road name and keeps a group as a
survey run only when its distances increase with a roughly constant step.
Everything else becomes a single-location road.

A single-location road is not a degenerate case: it is how an isolated
crash-site capture is represented. `make_temporal_data_cyclerap` pads it, and
with `context_length="auto"` collapses the temporal axis to 1 for a release with
no runs at all, so no zero frames are stacked for a context that can never fill.

### Splits

`--splits 0.8,0.1,0.1` assigns **roads**, not locations, so a run never spans
two splits. This is a reproducible placeholder, not a geographic split — for a
real release, replace it with a district- or corridor-level assignment so that
locations a few metres apart cannot land on both sides. It warns when a split
comes out empty, which happens when there are fewer roads than the ratios can
divide.

`--unlabeled` writes `unlabeled_train/val/test` instead, for target-city imagery
with no usable coding.

## Loading

```python
irap_gaim.make_cyclerap_data(dataset_dir=".../CycleRAP_cityX")
irap_gaim.make_cyclerap_data(dataset_dir=..., slots=("a000",))   # forward view only
irap_gaim.make_temporal_data_cyclerap(irap_gaim.make_cyclerap_data(), context_length=5)
```

An example carries `rgb [S, C, H, W]`, `target [A]` and `observation_mask [S]`;
after the temporal wrapper, `rgb [T, S, C, H, W]`, `context_mask [T]` and
`observation_mask [T, S]`.

`slots=("a000",)` is worth noting for the transfer experiments: it is the only
configuration of a four-view release that is directly comparable with a
forward-only release, so it is the honest baseline against which the extra views
have to earn their place.
