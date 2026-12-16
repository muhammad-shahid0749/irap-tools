# Changes after the 2026-11-26 build

Version: 2026-12-13

## Summary

The build `iRAP-Vietnam-2026-12-13` is the 2026-11-26 build with two changes:

- **Filled-in roadside severity codes are ignored.** For whole sections, the QA coding table gives the four roadside severity attributes codes derived from the speed limit, not from the images. The new build sets these codes to -1, the ignore label, in 7,483 of the 18,182 labeled segments.
- **63 segments take their codes from another table row.** Each of these seg_ids has two rows in the coding table, and the build now keeps the other row. So these segments get a different section, map position and attribute codes.

Results on the roadside severity attributes are not comparable with the 2026-11-26 build. These attributes lose 42 % of their labels in train, 24 % in val and 53 % in test. The other attributes change only in the 63 segments. For models with the context offsets 0, -1 and -4, train has 28 more segments, and val and test are unchanged (see [Comparison](#comparison-with-the-2026-11-26-build)).

The coding table, the images and the splits are unchanged. The build is in `~/data/datasets/iRAP-Vietnam-2026-12-13` on daisy, goldberry, strider and rosie.

## Roadside severity labels

The four attributes are `Roadside severity - driver-side distance`, `Roadside severity - driver-side object`, `Roadside severity - passenger-side distance` and `Roadside severity - passenger-side object`. Their labels by split:

| Split | Labeled segments | Set to -1 | Left |
|---|---|---|---|
| train | 14,960 | 6,245 (42 %) | 8,715 |
| val | 1,618 | 388 (24 %) | 1,230 |
| test | 1,604 | 850 (53 %) | 754 |

The 7,483 segments are in 343 sections. They come from the 10,398 table rows of the 425 sections in which every row follows the [fill-in rule](#fill-in-rule). Of these rows, the parser drops 2,632 (2,631 lie more than 5 m from their image, 1 has no seg_id), duplicate resolution drops 75, and the build leaves out 208 with their images.

## Segments from another table row

Where a seg_id has several rows in the coding table, the parser keeps the row with the most coded attributes (README, step 3). A row with filled-in codes now has 4 fewer. So for 63 of the 79 seg_ids with two rows, the build keeps the other row, whose roadside codes are not filled in.

The kept row usually belongs to the section of the segment's own recording, and the dropped row to the section of another recording. So fewer sections are split at gaps. Compared with the 2026-11-26 build, 25 road sequences are gone, 6 are new and 18 have other segments.

## Comparison with the 2026-11-26 build

- Unchanged: the image paths, `attribute_metadata.json`, `splits.json`, the unlabeled segments, and 10,636 of the 18,182 labeled segments.
- `splits.json` lists seg_ids, so each new road sequence has the split of its segments. No road sequence spans two splits.
- Models with the context offsets 0, -1 and -4 can be evaluated on 13,107 train segments (13,079 in the 2026-11-26 build), 1,464 val segments and 1,447 test segments (both unchanged). These are the segments that `irap_data.select_preset_split_segments` selects with `ContextWindow.required((0, -1, -4))`. Train gains 31 segments and loses 3, all in road sequences that changed with the 63 segments.

## Fill-in rule

The QA coding table, `Manual coding master - QA Agustin - filled RapidStars_processed.xlsx` (2026-11-25), is a quality-checked copy of the original AITD coding table, `All coding AITD 2 - Processed_processed.xlsx`. Where a section has no roadside severity codes in the AITD table, the QA table gives every row of the section the same codes, derived from the speed limit:

| Speed limit | Distance, both sides | Object, both sides |
|---|---|---|
| 50 or 60 km/h | 2 (1 to <5 m) | 12 (sign, post or pole) |
| 80 or 90 km/h | 2 (1 to <5 m) | 11 (tree) |

The QA table has only these speed limits. Rows and sections that follow the rule:

- All 7,027 rows that have roadside codes in the QA table but not in the AITD table follow the rule. They are in 286 sections.
- The QA table adds 140 sections. In 132 of them, every row follows the rule. The other 8 have other roadside codes in some rows and keep their codes.
- In 7 more sections, which have roadside codes in the AITD table, every row follows the rule in the QA table. The build treats them as filled in too.

The filled-in codes do not describe the images. Where the AITD coders coded roadside severity, only 5 % of the rows follow the rule, and only 10 of the 491 sections have the same roadside codes in every row.

## Build and files

The build was made on daisy with `parse_coding_tables.py --roadside-fill-as-missing` and `build_metadata.py` (README, steps 3 and 4). It keeps the `splits.json` of the 2026-11-26 build, in which `assign_nearest_splits.py` finds no unassigned sequence.

On each host, the images (`FRAMES/`) are in `iRAP-Vietnam-2026-12-13`. In the 2026-11-26 build, `FRAMES` is a relative symlink to them (`../iRAP-Vietnam-2026-12-13/FRAMES`), so that build still loads.
