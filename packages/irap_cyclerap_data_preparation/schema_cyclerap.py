"""The CycleRAP attribute schema, read from ``CycleRAP_coding_tool.xlsm``.

The coding tool's ``Data Specification`` sheet is the single source of truth for
the CycleRAP upload format: 55 columns, of which 12 are location/text fields and
43 are codeable attributes (40 categorical, 3 numeric). This module reads that
sheet and writes ``attribute_metadata_cyclerap.json``.

CycleRAP codes are CycleRAP's own CAT IDs (``1``/``2``/``3``...). No iRAP code,
vocabulary or crosswalk is involved anywhere in this package: a CycleRAP release
is self-contained.

Run standalone to (re)generate the metadata from a coding tool::

    python schema_cyclerap.py <data_dir>
    python schema_cyclerap.py <data_dir> --coding-tool /path/to/CycleRAP_coding_tool.xlsm
"""

from __future__ import annotations

import argparse
import json
import sys
import typing as T
from pathlib import Path

import openpyxl

import layout_cyclerap as layout

#: Sheet of the coding tool holding the upload specification.
SPEC_SHEET = "Data Specification"

#: Header row of `SPEC_SHEET`; data starts on the next row.
SPEC_HEADER_ROW = 5

#: Code written for an attribute cell that was left blank by the coder. The
#: loader maps it to ``IGNORE_LABEL_INDEX``; it is never a class.
MISSING_ATTR_CODE = -1


# --- CV triage --------------------------------------------------------------
# Which attributes a vision model can be asked to predict from street-level
# imagery. Agreed with the project: tier 1 + tier 2 are trained, tier 3 is
# carried in the metadata but always ignored in the loss.
#
#   1  direct visual evidence; the class is what the pixels show
#   2  visible, but the class boundary is metric (a 2 m threshold, a 0-1 m vs
#      1-3 m band, 5 degrees) or definitional rather than appearance-based
#   3  not obtainable from a static capture (flows, speeds, AADT)

ATTRIBUTE_TIERS: dict[str, int] = {
    # tier 1
    "Area type": 1,
    "Facility type": 1,
    "Loose or slippery surface": 1,
    "Tram or train rails": 1,
    "Major surface deformation or drain opening": 1,
    "Fixed obstacle on facility": 1,
    "Delineation": 1,
    "Light segregation": 1,
    "Adjacent road lane 0-1m": 1,
    "Adjacent vehicle parking 0-1m": 1,
    "Adjacent sidewalk 0-1m": 1,
    "Street lighting": 1,
    "Pedestrian crossing": 1,
    "Intersecting bicycle facility": 1,
    "Intersection or road crossing": 1,
    "Number of lanes – adjacent road": 1,
    # tier 2
    "Facility access": 2,
    "Non-fixed obstacle on facility": 2,
    "Facility width per direction": 2,
    "Flow direction": 2,
    "Width restriction": 2,
    "Adjacent severe hazard 0-1m": 2,
    "Adjacent object or level change 0-1m": 2,
    "Adjacent road lane 1-3m": 2,
    "Adjacent vehicle parking 1-3m": 2,
    "Adjacent severe hazard 1-3m": 2,
    "Adjacent object or level change 1-3m": 2,
    "Adjacent sidewalk 1-3m": 2,
    "Grade": 2,
    "Curvature": 2,
    "Intersection approach": 2,
    "Crossing facility": 2,
    "Number of lanes – intersecting road": 2,
    "Property access": 2,
    # tier 3
    "Peak pedestrian flow along or across facility": 3,
    "Peak bicycle/LV traffic flow": 3,
    "Observed proportion of cargo bikes and mopeds": 3,
    "Bicycle/LV speed – average": 3,
    "Bicycle/LV speed differential": 3,
    "Road AADT": 3,
    "Heavy vehicle flow": 3,
    "Road speed limit": 3,
    "Road operating speed (mean)": 3,
}

#: Tiers whose attributes carry a trained prediction head.
TRAINED_TIERS = (1, 2)


class Column(T.NamedTuple):
    """One column of the CycleRAP upload specification."""

    column_id: int
    column_letter: str
    group: str  # "Location attribute" | "Facility" | "Speed/volume"
    attribute: str
    type: str  # "Text" | "Category" | "Number"
    options: dict[str, int]  # value -> CycleRAP CAT ID; empty for free/numeric

    @property
    def is_categorical(self) -> bool:
        return bool(self.options)

    @property
    def is_location_field(self) -> bool:
        return self.group == "Location attribute" and not self.options


def read_coding_tool(path: str | Path) -> list[Column]:
    """Parse the ``Data Specification`` sheet into one `Column` per upload column.

    Option rows are the continuation rows under an attribute: they carry a CAT ID
    and an option label but no column id.
    """
    path = Path(path)
    workbook = openpyxl.load_workbook(path, data_only=True, read_only=True)
    if SPEC_SHEET not in workbook.sheetnames:
        raise ValueError(
            f"{path.name} has no {SPEC_SHEET!r} sheet; found {workbook.sheetnames}.")
    sheet = workbook[SPEC_SHEET]

    columns: list[Column] = []
    current: dict[str, int] | None = None
    for row in sheet.iter_rows(min_row=SPEC_HEADER_ROW + 1, values_only=True):
        cells = (list(row) + [None] * 7)[:7]
        column_id, column_letter, group, attribute, type_, cat_id, option = cells
        if column_id is not None:
            # The attribute's first option sits on this same row, so `current`
            # is rebound before the option is read below.
            current = {}
            columns.append(Column(
                column_id=int(column_id),
                column_letter=str(column_letter).strip(),
                group=str(group).strip(),
                attribute=str(attribute).strip(),
                type=str(type_).strip(),
                options=current,
            ))
        if current is None or cat_id is None:
            continue
        code = str(cat_id).strip()
        if code in ("", "NA", "None"):
            continue
        try:
            current[str(option).strip()] = int(code)
        except (TypeError, ValueError):
            continue

    if not columns:
        raise ValueError(f"No columns parsed from {path}/{SPEC_SHEET}.")
    return columns


def check_tiers(columns: T.Sequence[Column]) -> None:
    """Every codeable attribute must be assigned exactly one tier.

    Guards against a typo in `ATTRIBUTE_TIERS` silently dropping an attribute --
    the names contain en-dashes and are easy to mistype.
    """
    codeable = {c.attribute for c in columns if not c.is_location_field}
    missing = sorted(codeable - set(ATTRIBUTE_TIERS))
    unknown = sorted(set(ATTRIBUTE_TIERS) - codeable)
    problems = []
    if missing:
        problems.append(f"not assigned a tier: {missing}")
    if unknown:
        problems.append(f"tiered but not in the coding tool: {unknown}")
    if problems:
        raise ValueError("ATTRIBUTE_TIERS is out of step with the coding tool; " +
                         "; ".join(problems))


def build_attribute_metadata(
    columns: T.Sequence[Column],
    *,
    source: str,
    trained_tiers: T.Sequence[int] = TRAINED_TIERS,
) -> dict:
    """Assemble ``attribute_metadata_cyclerap.json``.

    ``attribute_to_idx`` fixes the order of the target vector; it covers the
    *categorical* attributes only, since those are the ones with prediction
    heads. Numeric attributes and location fields are listed separately so the
    prep scripts can carry them without the loader treating them as classes.
    """
    check_tiers(columns)
    categorical = [c for c in columns if c.is_categorical]
    numeric = [c for c in columns
               if not c.is_categorical and not c.is_location_field]
    location_fields = [c for c in columns if c.is_location_field]

    attribute_to_idx = {c.attribute: i for i, c in enumerate(categorical)}
    trained = [c.attribute for c in categorical
               if ATTRIBUTE_TIERS[c.attribute] in trained_tiers]

    return {
        "schema": "cyclerap",
        "source": source,
        "missing_attr_code": MISSING_ATTR_CODE,
        "attribute_to_idx": attribute_to_idx,
        "attribute_value_to_cyclerap_code": {c.attribute: dict(c.options)
                                             for c in categorical},
        "attribute_to_group": {c.attribute: c.group for c in categorical},
        "attribute_to_column_letter": {c.attribute: c.column_letter
                                       for c in categorical},
        "attribute_tiers": {c.attribute: ATTRIBUTE_TIERS[c.attribute]
                            for c in categorical},
        "trained_attributes": trained,
        "numeric_attributes": [c.attribute for c in numeric],
        "location_fields": [c.attribute for c in location_fields],
    }


def load_attribute_metadata(metadata_dir: str | Path) -> dict:
    """Read ``attribute_metadata_cyclerap.json`` from a dataset root."""
    with open(layout.attribute_metadata_path(Path(metadata_dir)), encoding="utf-8") as f:
        return json.load(f)


def ordered_attributes(attribute_metadata: T.Mapping) -> list[str]:
    """Categorical attributes in target-vector order."""
    idx_to_attribute = {v: k for k, v in attribute_metadata["attribute_to_idx"].items()}
    return [idx_to_attribute[i] for i in range(len(idx_to_attribute))]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("data_dir", type=Path, help="CycleRAP dataset root")
    parser.add_argument("--coding-tool", type=Path, default=None,
                        help="override the path to CycleRAP_coding_tool.xlsm")
    args = parser.parse_args(argv)

    source = args.coding_tool or layout.coding_tool_path(args.data_dir)
    if not source.exists():
        parser.error(f"Coding tool not found: {source}")

    columns = read_coding_tool(source)
    metadata = build_attribute_metadata(columns, source=source.name)

    out = layout.attribute_metadata_path(args.data_dir)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    tiers = metadata["attribute_tiers"]
    counts = {t: sum(1 for v in tiers.values() if v == t) for t in (1, 2, 3)}
    print(f"Wrote {out}")
    print(f"  categorical attributes: {len(metadata['attribute_to_idx'])} "
          f"(tier 1: {counts[1]}, tier 2: {counts[2]}, tier 3: {counts[3]})")
    print(f"  trained (tiers {TRAINED_TIERS}): {len(metadata['trained_attributes'])}")
    print(f"  numeric: {len(metadata['numeric_attributes'])}, "
          f"location fields: {len(metadata['location_fields'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
