"""Stage 1 (unlabelled) -- build ``_work/rows_cyclerap.parquet`` from imagery alone.

The counterpart of `parse_coding_tables_cyclerap` for a release that has no
coding table: target-city imagery that the models are to predict on, not learn
from. It produces the same parquet, so `build_metadata_cyclerap` consumes either
without knowing which stage wrote it.

Expected layout -- one directory per location, the four views inside it::

    images/
      1160007922/            <- the location id
        15814_0.jpg          <- heading in the file name, any stem before it
        15814_90.jpg
        15814_180.jpg
        15814_270.jpg

Every attribute is written as ``MISSING_ATTR_CODE`` (-1), which the loader maps
to the ignore label. That is the honest encoding for imagery nobody has coded:
the locations load, carry their observations, and contribute nothing to a loss.

An optional ``--manifest`` CSV supplies per-location fields -- coordinates,
capture month, a cohort label. Columns are matched by name, case- and
punctuation-insensitively, against `MANIFEST_ALIASES`; anything else is carried
through verbatim into ``location_fields`` so nothing in the manifest is lost.

Usage::

    python discover_locations_cyclerap.py <data_dir> --images-dir <data_dir>/images
    python discover_locations_cyclerap.py <data_dir> --images-dir <dir> \\
        --manifest <data_dir>/image_manifest.csv
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import typing as T
from collections import Counter
from pathlib import Path

import pandas as pd

import layout_cyclerap as layout
from parse_coding_tables_cyclerap import loosen, sanitize_location_id
from schema_cyclerap import MISSING_ATTR_CODE, load_attribute_metadata, ordered_attributes

IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff")

#: Trailing ``_<angle>`` / ``-<angle>`` in an image stem.
ANGLE_IN_STEM = re.compile(r"[_-](\d{1,3})$")

#: Manifest column -> location field. Everything not listed is still carried,
#: under a snake_case form of its own header.
MANIFEST_ALIASES = {
    "collisionid": "location_id",
    "locationid": "location_id",
    "id": "location_id",
    "severity": "severity",
    "analysissplit": "analysis_split",
    "panoramaid": "panorama_id",
    "capturemonthyyyymm": "capture_month",
    "requestedlatitudedecimaldegrees": "lat_start",
    "requestedlongitudedecimaldegrees": "lon_start",
    "panoramalatitudedecimaldegrees": "lat_end",
    "panoramalongitudedecimaldegrees": "lon_end",
    "headingdegreesclockwisefromnorth": "heading",
    "originalimagefilename": "image_name",
}


def slug(name: object) -> str:
    """snake_case form of a manifest header, for columns with no alias."""
    text = re.sub(r"\[[^\]]*\]", " ", str(name))
    text = re.sub(r"[^0-9a-zA-Z]+", "_", text).strip("_").lower()
    return text or "field"


def angle_of(path: Path) -> int | None:
    match = ANGLE_IN_STEM.search(path.stem)
    return int(match.group(1)) if match else None


def discover(images_dir: Path) -> tuple[dict[str, dict[int, Path]], list[str], Counter]:
    """``location_id -> {angle: path}`` from one directory per location."""
    found: dict[str, dict[int, Path]] = {}
    without_angle: list[str] = []
    angle_counts: Counter = Counter()

    for directory in sorted(p for p in images_dir.iterdir() if p.is_dir()):
        views: dict[int, Path] = {}
        for path in sorted(directory.iterdir()):
            if not (path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES):
                continue
            angle = angle_of(path)
            if angle is None:
                without_angle.append(str(path.relative_to(images_dir)))
                continue
            views.setdefault(angle % 360, path)
            angle_counts[angle % 360] += 1
        if views:
            found[sanitize_location_id(directory.name)] = views
    return found, without_angle, angle_counts


def read_manifest(path: Path) -> tuple[dict[str, dict], list[str]]:
    """``location_id -> location fields``, collapsed from a per-image manifest.

    A manifest has one row per image; the fields that matter here are the ones
    constant across a location's rows, so rows are grouped by location id and
    per-image columns (heading, file name, hash, size) are dropped rather than
    silently taking the first row's value.
    """
    frame = pd.read_csv(path)
    mapping: dict[str, str] = {}
    for column in frame.columns:
        key = loosen(column).replace(" ", "")
        mapping[column] = MANIFEST_ALIASES.get(key, slug(column))

    id_columns = [c for c, f in mapping.items() if f == "location_id"]
    if not id_columns:
        raise ValueError(
            f"{path.name}: no location id column; expected one of "
            f"{sorted(k for k, v in MANIFEST_ALIASES.items() if v == 'location_id')}.")
    id_column = id_columns[0]

    per_image = {"heading", "image_name", "sha_256", "file_size_bytes",
                 "file_in_image_zip", "original_blob_path", "width_pixels",
                 "height_pixels"}
    out: dict[str, dict] = {}
    varying: set[str] = set()
    for raw_id, group in frame.groupby(id_column):
        lid = sanitize_location_id(str(raw_id))
        fields: dict = {}
        for column, field in mapping.items():
            if field in ("location_id",) or field in per_image:
                continue
            values = group[column].dropna().unique()
            if len(values) == 1:
                value = values[0]
                fields[field] = (value.item() if hasattr(value, "item") else value)
            elif len(values) > 1:
                varying.add(field)
        out[lid] = fields
    return out, sorted(varying)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("data_dir", type=Path, help="CycleRAP dataset root")
    parser.add_argument("--images-dir", type=Path, default=None,
                        help="directory of per-location image folders "
                             "(default: <data_dir>/IMAGES)")
    parser.add_argument("--manifest", type=Path, default=None,
                        help="optional CSV of per-location fields")
    parser.add_argument("--release", default=None,
                        help="release name recorded in the report")
    args = parser.parse_args(argv)

    metadata = load_attribute_metadata(args.data_dir)
    attributes = ordered_attributes(metadata)
    numeric_attributes = list(metadata["numeric_attributes"])

    images_dir = args.images_dir or layout.images_dir(args.data_dir)
    if not images_dir.is_dir():
        parser.error(f"Images directory not found: {images_dir}")

    found, without_angle, angle_counts = discover(images_dir)
    if not found:
        parser.error(
            f"No per-location image folders under {images_dir}. This stage expects "
            f"one directory per location; for a flat directory of images use "
            f"parse_coding_tables_cyclerap.py with a coding table instead.")

    manifest_fields: dict[str, dict] = {}
    varying: list[str] = []
    unmatched: list[str] = []
    if args.manifest is not None:
        if not args.manifest.exists():
            parser.error(f"Manifest not found: {args.manifest}")
        manifest_fields, varying = read_manifest(args.manifest)
        unmatched = sorted(set(manifest_fields) - set(found))

    rows: list[dict] = []
    for lid, views in found.items():
        row: dict = {
            "location_id": lid,
            "image_key": lid,
            "image_key_column": "location_folder",
            "source_file": images_dir.name,
            "image_reference": None,
            "image_name": None,
            "road_name": None,
            "distance": None,
            "length": None,
            "lat_start": None, "lon_start": None, "lat_end": None, "lon_end": None,
            "coder_name": None, "coding_date": None,
            "image_capture_date": None, "comments": None,
            "num_coded_attributes": 0,
            "angles_present": ",".join(str(a) for a in sorted(views)),
            "num_views": len(views),
        }
        row.update({k: v for k, v in manifest_fields.get(lid, {}).items()})
        for attribute in attributes:
            row[attribute] = MISSING_ATTR_CODE
        for attribute in numeric_attributes:
            row.setdefault(attribute, None)
        rows.append(row)

    frame = pd.DataFrame(rows)
    work = layout.work_dir(args.data_dir)
    work.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(layout.rows_path(args.data_dir), index=False)

    view_histogram = Counter(int(r["num_views"]) for r in rows)
    report = {
        "release": args.release or Path(args.data_dir).name,
        "stage": "discover_locations",
        "images_dir": str(images_dir),
        "num_locations": len(rows),
        "num_images": int(sum(angle_counts.values())),
        "angles_seen": {str(a): int(n) for a, n in sorted(angle_counts.items())},
        "views_per_location": {str(k): int(v) for k, v in sorted(view_histogram.items())},
        "images_without_an_angle_in_the_name": without_angle,
        "manifest": str(args.manifest) if args.manifest else None,
        "manifest_locations_not_on_disk": unmatched,
        "manifest_fields_varying_within_a_location_dropped": varying,
        "all_attributes_missing": True,
    }
    with open(layout.parse_report_path(args.data_dir), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(f"Wrote {layout.rows_path(args.data_dir)} ({len(frame)} locations)")
    print(f"  images: {report['num_images']}, angles seen: {report['angles_seen']}")
    print(f"  views per location: {report['views_per_location']}")
    if without_angle:
        print(f"  {len(without_angle)} image(s) have no angle in the file name "
              f"and were skipped: {without_angle[:5]}")
    if unmatched:
        print(f"  {len(unmatched)} manifest location(s) have no image folder: "
              f"{unmatched[:5]}")
    if varying:
        print(f"  manifest fields that vary within a location, so not carried: {varying}")
    print(f"  every attribute is MISSING ({MISSING_ATTR_CODE}); this release is "
          f"for prediction, not training.")
    print(f"Wrote {layout.parse_report_path(args.data_dir)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
