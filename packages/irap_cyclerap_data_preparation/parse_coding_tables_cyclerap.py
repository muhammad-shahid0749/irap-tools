"""Stage 1 -- parse CycleRAP coding tables into ``_work/rows_cyclerap.parquet``.

Input is one or more coding files under ``<data_dir>/_raw/coding-tables/`` --
``.csv``, ``.tsv``, ``.xlsx``, ``.xlsm`` or ``.xls`` (a ``coding-tables.zip`` is
unzipped automatically). Each file is a CycleRAP coding export: a header row
naming the columns, then one row per coded location.

The CycleRAP tooling exports header names that differ from the coding tool's
upload specification in small, systematic ways -- ``Adjacent road lane - 0-1m``
for ``Adjacent road lane 0-1m``, ``Non fixed`` for ``Non-fixed``,
``Peak bicycle and LV traffic flow`` for ``Peak bicycle/LV traffic flow``. They
are matched by normalising punctuation away, with `ATTRIBUTE_ALIASES` covering
the cases normalisation cannot reach. Headers that match nothing are reported,
never guessed at.

The join key to the imagery is the image column -- ``Image name`` when the
export has one, otherwise ``Image reference``. Exports put a storage UUID in
``Image reference`` and the human-readable file name in ``Image name``, so the
latter is preferred. Everything downstream keys off the ``location_id`` derived
from it here.

Attribute cells may hold either the CycleRAP CAT ID (``1``, ``2``, ...) or the
option label (``Present``, ``Not present``, ...); both are accepted and stored
as the CAT ID. A blank cell becomes ``MISSING_ATTR_CODE`` (-1), which the loader
maps to the ignore label -- it is never a class.

Usage::

    python parse_coding_tables_cyclerap.py <data_dir>
    python parse_coding_tables_cyclerap.py <data_dir> --image-column "Image reference"
    python parse_coding_tables_cyclerap.py <data_dir> --drop-rows-missing-attributes
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import typing as T
import unicodedata
import zipfile
from collections import Counter
from pathlib import Path

import pandas as pd

import layout_cyclerap as layout
from schema_cyclerap import MISSING_ATTR_CODE, load_attribute_metadata, ordered_attributes

#: Rows scanned at the top of a sheet while looking for the header row.
HEADER_SEARCH_ROWS = 15

#: Minimum number of recognised column names for a row to be the header row.
MIN_HEADER_MATCHES = 8

TABLE_SUFFIXES = (".csv", ".tsv", ".xlsx", ".xlsm", ".xls")

#: Export headers whose coding-tool attribute cannot be reached by normalising
#: punctuation alone (``/`` written out as "and", a dropped parenthetical).
ATTRIBUTE_ALIASES = {
    "peakbicycleandlvtrafficflow": "Peak bicycle/LV traffic flow",
    "bicycleandlvspeedaverage": "Bicycle/LV speed – average",
    "bicycleandlvspeeddifferential": "Bicycle/LV speed differential",
    "roadoperatingspeed": "Road operating speed (mean)",
}

#: Header -> parquet column, for the non-attribute fields. Both the upload
#: specification's names and the export's names are listed.
LOCATION_FIELD_ALIASES = {
    "image reference": "image_reference",
    "image name": "image_name",
    "road/facility name or descriptor": "road_name",
    "cycle lane name": "road_name",
    "distance": "distance",
    "length": "length",
    "coder name": "coder_name",
    "coding date": "coding_date",
    "image capture date": "image_capture_date",
    "comments": "comments",
    "project name": "project_name",
    "project city": "project_city",
    "latitude start": "lat_start",
    "longitude start": "lon_start",
    "latitude end": "lat_end",
    "longitude end": "lon_end",
}

#: In the upload specification the four GPS columns share a header name, so they
#: are resolved by position. Exports name them individually (see above).
GPS_HEADER = "gps coordinates"
GPS_FIELDS = ("lat_start", "lon_start", "lat_end", "lon_end")

SCALAR_FIELDS = ("image_reference", "image_name", "road_name", "coder_name",
                 "coding_date", "image_capture_date", "comments",
                 "project_name", "project_city")
FLOAT_FIELDS = ("distance", "length", "lat_start", "lon_start", "lat_end", "lon_end")

#: Columns of the export that are neither location fields nor coding-tool
#: attributes, and are expected rather than suspicious.
IGNORED_HEADERS = {"section score global", "section score vb", "section score bb",
                   "section score bp", "section score sb"}


def normalize(name: object) -> str:
    """Case/whitespace/dash-insensitive form of a column header."""
    text = unicodedata.normalize("NFKC", str(name or ""))
    text = text.replace("–", "-").replace("—", "-").replace("−", "-")
    return re.sub(r"\s+", " ", text).strip().lower()


def loosen(name: object) -> str:
    """Punctuation-free form, for matching export headers to specification names.

    ``Adjacent road lane - 0-1m`` and ``Adjacent road lane 0-1m`` both become
    ``adjacentroadlane01m``; ``Non fixed`` and ``Non-fixed`` both become
    ``nonfixed...``.
    """
    return re.sub(r"[^a-z0-9]+", "", normalize(name))


def canonical(name: object) -> str:
    """Separator-insensitive form of a column header, for fallback matching.

    Exported coding tables rename columns in ways `normalize` does not reach:
    an added " - " before a distance band, a dropped hyphen ("Non fixed"), a
    dropped dash ("Number of lanes adjacent road"), " and " written for "/", or
    a dropped parenthetical. All of those are separator noise, so collapsing
    every separator to a space makes the names comparable.

    Used only after an exact `normalize` match fails, and every fallback match
    is reported, so a renamed column is never matched silently.
    """
    text = normalize(name)
    text = re.sub(r"\([^)]*\)", " ", text)
    text = text.replace("/", " ").replace("-", " ")
    text = re.sub(r"\band\b", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def check_canonical_is_unambiguous(names: T.Sequence[str]) -> None:
    """Fallback matching is only safe while `canonical` stays injective."""
    seen: dict[str, str] = {}
    clashes = []
    for name in names:
        key = canonical(name)
        if key in seen:
            clashes.append((seen[key], name))
        seen[key] = name
    if clashes:
        raise ValueError(
            f"canonical() maps different attributes onto the same key, so fallback "
            f"column matching would be ambiguous: {clashes}")


def sanitize_location_id(reference: str) -> str:
    """Filesystem- and JSON-safe id derived from an image reference."""
    text = unicodedata.normalize("NFKC", str(reference)).strip()
    text = re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("_")
    return text or "unnamed"


def read_table(path: Path, sheet: str | None = None) -> pd.DataFrame:
    """Read a coding file as a headerless frame, so the header row can be found."""
    suffix = path.suffix.lower()
    if suffix in (".csv", ".tsv"):
        return pd.read_csv(path, header=None, dtype=object,
                           sep="\t" if suffix == ".tsv" else ",",
                           encoding="utf-8-sig", keep_default_na=False,
                           na_values=[""], engine="python")
    return pd.read_excel(path, sheet_name=sheet or 0, header=None, dtype=object)


def find_header_row(frame: pd.DataFrame, known: T.Set[str]) -> int:
    """Index of the row whose cells name the coding columns."""
    best, best_row = 0, -1
    for i in range(min(HEADER_SEARCH_ROWS, len(frame))):
        cells = {loosen(v) for v in frame.iloc[i].tolist()}
        hits = len(cells & known)
        if hits > best:
            best, best_row = hits, i
    if best < MIN_HEADER_MATCHES:
        raise ValueError(
            f"No header row found in the first {HEADER_SEARCH_ROWS} rows "
            f"(best match: {best} known column names, need {MIN_HEADER_MATCHES}).")
    return best_row


def build_column_map(
    header: T.Sequence[object],
    attributes: T.Sequence[str],
    numeric_attributes: T.Sequence[str] = (),
) -> tuple[dict[str, int], dict[str, int], list[str]]:
    """Map header cells to attribute columns and location fields.

    `numeric_attributes` are matched into the same ``attribute_columns`` map as
    the categorical ones. They have no class vocabulary, so they carry no
    prediction head, but they are still columns of the coding table: leaving
    them out here is what made ``Road AADT`` and ``Road speed limit`` come
    through as unrecognised columns and land in the metadata as null.

    Returns:
        attribute_columns: attribute name -> column index.
        field_columns: parquet field name -> column index.
        unknown: header cells that matched nothing.
    """
    by_attribute = {loosen(a): a for a in (*attributes, *numeric_attributes)}
    by_field = {loosen(k): v for k, v in LOCATION_FIELD_ALIASES.items()}
    attribute_columns: dict[str, int] = {}
    field_columns: dict[str, int] = {}
    gps_seen = 0
    unknown: list[str] = []

    for index, cell in enumerate(header):
        key, loose = normalize(cell), loosen(cell)
        if not loose:
            continue
        if loose in by_attribute:
            attribute_columns.setdefault(by_attribute[loose], index)
        elif loose in ATTRIBUTE_ALIASES:
            attribute_columns.setdefault(ATTRIBUTE_ALIASES[loose], index)
        elif loose in by_field:
            field_columns.setdefault(by_field[loose], index)
        elif key.startswith(GPS_HEADER):
            if gps_seen < len(GPS_FIELDS):
                field_columns.setdefault(GPS_FIELDS[gps_seen], index)
                gps_seen += 1
        elif loose not in {loosen(h) for h in IGNORED_HEADERS}:
            unknown.append(str(cell))
    return attribute_columns, field_columns, unknown


def code_from_cell(cell: object, options: T.Mapping[str, int]) -> int:
    """CycleRAP CAT ID for one attribute cell, or `MISSING_ATTR_CODE`.

    Accepts the code itself or the option label. An out-of-vocabulary value is
    treated as missing rather than guessed at.
    """
    if cell is None or (isinstance(cell, float) and pd.isna(cell)):
        return MISSING_ATTR_CODE
    text = str(cell).strip()
    if not text or text.lower() in ("na", "n/a", "nan", "-"):
        return MISSING_ATTR_CODE
    valid = set(options.values())
    try:
        value = int(float(text))
    except ValueError:
        pass
    else:
        return value if value in valid else MISSING_ATTR_CODE
    by_label = {loosen(label): code for label, code in options.items()}
    return by_label.get(loosen(text), MISSING_ATTR_CODE)


def numeric_from_cell(cell: object) -> float | None:
    if cell is None or (isinstance(cell, float) and pd.isna(cell)):
        return None
    try:
        return float(str(cell).strip())
    except ValueError:
        return None


def parse_sheet(
    frame: pd.DataFrame,
    *,
    attributes: T.Sequence[str],
    value_to_code: T.Mapping[str, T.Mapping[str, int]],
    numeric_attributes: T.Sequence[str],
    source: str,
    image_column: str | None = None,
) -> tuple[list[dict], dict]:
    """Parse one coding sheet into row dicts, plus a per-file report."""
    known = {loosen(a) for a in attributes} | {loosen(k) for k in LOCATION_FIELD_ALIASES}
    header_row = find_header_row(frame, known)
    header = frame.iloc[header_row].tolist()
    attribute_columns, field_columns, unknown = build_column_map(
        header, attributes, numeric_attributes)

    # The image column is the only hard requirement. Exports put a storage UUID
    # in `Image reference` and the file name in `Image name`, so prefer the
    # latter unless the caller names one.
    if image_column:
        wanted = loosen(image_column)
        index = next((i for i, c in enumerate(header) if loosen(c) == wanted), None)
        if index is None:
            raise ValueError(f"{source}: no column named {image_column!r}.")
        key_field, key_index = "image_name", index
    elif "image_name" in field_columns:
        key_field, key_index = "image_name", field_columns["image_name"]
    elif "image_reference" in field_columns:
        key_field, key_index = "image_reference", field_columns["image_reference"]
    else:
        raise ValueError(
            f"{source}: no 'Image name' or 'Image reference' column; cannot key to "
            f"imagery. Pass --image-column to name the column that does.")

    missing_attributes = sorted(set(attributes) - set(attribute_columns))
    rows: list[dict] = []
    dropped = Counter()

    for _, raw in frame.iloc[header_row + 1:].iterrows():
        cells = raw.tolist()

        def cell(index: int | None):
            return None if index is None or index >= len(cells) else cells[index]

        reference = cell(key_index)
        if reference is None or not str(reference).strip() or str(reference).strip().lower() == "nan":
            dropped["no_image_reference"] += 1
            continue

        row: dict = {"source_file": source,
                     "image_key_column": key_field,
                     "image_key": str(reference).strip()}
        for field in SCALAR_FIELDS:
            value = cell(field_columns.get(field))
            row[field] = None if value is None or pd.isna(value) else str(value).strip()
        for field in FLOAT_FIELDS:
            row[field] = numeric_from_cell(cell(field_columns.get(field)))

        coded = 0
        for attribute in attributes:
            code = code_from_cell(cell(attribute_columns.get(attribute)),
                                  value_to_code[attribute])
            row[attribute] = code
            coded += code != MISSING_ATTR_CODE
        for attribute in numeric_attributes:
            row[attribute] = numeric_from_cell(cell(attribute_columns.get(attribute)))

        if coded == 0:
            dropped["no_coded_attribute"] += 1
            continue
        row["num_coded_attributes"] = coded
        rows.append(row)

    report = {
        "source": source,
        "header_row": int(header_row),
        "image_key_column": key_field,
        "rows_kept": len(rows),
        "rows_dropped": dict(dropped),
        "attributes_not_in_file": missing_attributes,
        "unrecognised_columns": unknown,
    }
    return rows, report


def assign_location_ids(rows: list[dict]) -> dict:
    """Give every row a unique ``location_id``, derived from its image key."""
    used: dict[str, int] = {}
    collisions = 0
    for row in rows:
        base = sanitize_location_id(Path(str(row["image_key"])).stem or row["image_key"])
        count = used.get(base, 0)
        used[base] = count + 1
        if count:
            collisions += 1
            row["location_id"] = f"{base}__{count}"
        else:
            row["location_id"] = base
    return {"num_locations": len(rows), "id_collisions_disambiguated": collisions}


def unzip_coding_tables(data_dir: Path) -> Path:
    """Return the coding-tables directory, unzipping the archive if needed."""
    directory = layout.coding_tables_dir(data_dir)
    archive = layout.coding_tables_zip_path(data_dir)
    if not directory.exists() and archive.exists():
        directory.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(directory)
    if not directory.exists():
        raise FileNotFoundError(
            f"Neither {directory} nor {archive} exists. Put the CycleRAP coding "
            f"files in {directory}.")
    return directory


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("data_dir", type=Path, help="CycleRAP dataset root")
    parser.add_argument("--drop-rows-missing-attributes", action="store_true",
                        help="drop any row with a blank attribute cell instead of "
                             "coding it as missing")
    parser.add_argument("--coding-tables", type=Path, default=None,
                        help="directory of coding files, overriding "
                             "<data_dir>/_raw/coding-tables/")
    parser.add_argument("--image-column", default=None,
                        help="header of the column that names the image file "
                             "(default: 'Image name', else 'Image reference')")
    parser.add_argument("--sheet", default=None,
                        help="sheet name for Excel inputs (default: the first sheet)")
    args = parser.parse_args(argv)

    metadata = load_attribute_metadata(args.data_dir)
    attributes = ordered_attributes(metadata)
    value_to_code = metadata["attribute_value_to_cyclerap_code"]
    numeric_attributes = list(metadata["numeric_attributes"])

    directory = (args.coding_tables if args.coding_tables is not None
                 else unzip_coding_tables(args.data_dir))
    if not directory.is_dir():
        parser.error(f"Coding tables directory not found: {directory}")
    files = sorted(p for p in directory.rglob("*")
                   if p.suffix.lower() in TABLE_SUFFIXES
                   and not p.name.startswith("~$")
                   and p.name != layout.CODING_TOOL_FILENAME)
    if not files:
        parser.error(f"No coding files ({', '.join(TABLE_SUFFIXES)}) under {directory}.")

    all_rows: list[dict] = []
    reports = []
    skipped: list[dict] = []
    for path in files:
        # A directory of coding files can hold things that are not coding
        # tables. One unreadable file is reported and skipped; only a run in
        # which nothing parsed is an error.
        try:
            frame = read_table(path, args.sheet)
            rows, report = parse_sheet(frame, attributes=attributes,
                                       value_to_code=value_to_code,
                                       numeric_attributes=numeric_attributes,
                                       source=path.name, image_column=args.image_column)
        except Exception as error:
            skipped.append({"file": path.name, "reason": str(error)})
            print(f"  {path.name}: SKIPPED -- {error}")
            continue
        all_rows.extend(rows)
        reports.append(report)
        print(f"  {path.name}: {report['rows_kept']} rows "
              f"(dropped {sum(report['rows_dropped'].values())}), "
              f"keyed on {report['image_key_column']}")
        if report["unrecognised_columns"]:
            print(f"    unrecognised columns, not carried into the metadata: "
                  f"{report['unrecognised_columns']}")
        if report["attributes_not_in_file"]:
            print(f"    {len(report['attributes_not_in_file'])} coding-tool attributes "
                  f"absent from this file, coded as missing: "
                  f"{report['attributes_not_in_file']}")

    if not all_rows:
        detail = ("; ".join(f"{s['file']}: {s['reason']}" for s in skipped)
                  if skipped else "every file parsed but produced no usable row")
        parser.error(f"No usable rows parsed. {detail}")

    if args.drop_rows_missing_attributes:
        before = len(all_rows)
        all_rows = [r for r in all_rows
                    if r["num_coded_attributes"] == len(attributes)]
        print(f"  --drop-rows-missing-attributes: {before - len(all_rows)} rows dropped")

    id_report = assign_location_ids(all_rows)
    frame = pd.DataFrame(all_rows)

    missing_per_attribute = {
        a: int((frame[a] == MISSING_ATTR_CODE).sum()) for a in attributes}

    work = layout.work_dir(args.data_dir)
    work.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(layout.rows_path(args.data_dir), index=False)

    report = {
        "num_files": len(files),
        "skipped_files": skipped,
        "num_rows": len(frame),
        **id_report,
        "missing_cells_per_attribute": missing_per_attribute,
        "files": reports,
    }
    with open(layout.parse_report_path(args.data_dir), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(f"Wrote {layout.rows_path(args.data_dir)} ({len(frame)} rows)")
    print(f"Wrote {layout.parse_report_path(args.data_dir)}")
    fully_missing = [a for a, n in missing_per_attribute.items() if n == len(frame)]
    if fully_missing:
        print(f"  note: {len(fully_missing)} attributes are blank in every row "
              f"and will be ignored by the loss: {fully_missing}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
