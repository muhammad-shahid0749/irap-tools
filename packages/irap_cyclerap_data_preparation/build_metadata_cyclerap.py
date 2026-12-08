"""Stage 2 -- turn parsed rows plus imagery into the CycleRAP metadata files.

Writes, directly in ``<data_dir>/``:

    location_id_to_observations_cyclerap.json
    location_id_to_road_data_cyclerap.json
    road_id_to_location_id_sequence_cyclerap.json
    capture_geometry_cyclerap.json
    splits_cyclerap.json

An **observation** is one image of a location together with its pose: the view
angle it was taken at and its offset along the road. A CycleRAP release declares
a fixed list of angle *slots* in ``capture_geometry_cyclerap.json``; a location
that is missing one of them keeps the slot, with no path, and the loader masks
it. This is what lets a forward-only release (one slot, ``0``) and a four-view
release (``0, 90, 180, 270``) load through the same code.

Sequence handling is automatic. Locations that form a consecutive run along a
road -- the 10 m coding of a road survey -- get a road sequence, so a temporal
context can be built over them. Isolated locations -- the four-view captures at
crash sites -- each become a single-location road, which the temporal wrapper
pads. Neither case is special-cased anywhere downstream.

Usage::

    python build_metadata_cyclerap.py <data_dir> --angles 0,90,180,270
    python build_metadata_cyclerap.py <data_dir> --angles 0 --sequence auto
    python build_metadata_cyclerap.py <data_dir> --angles 0,90,180,270 --unlabeled
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import typing as T
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

import layout_cyclerap as layout
from parse_coding_tables_cyclerap import normalize
from schema_cyclerap import MISSING_ATTR_CODE, load_attribute_metadata, ordered_attributes

IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff")

#: A step larger than this many times a road's median step ends the run. Survey
#: spacing varies a little from frame to frame; a real break in the survey is an
#: order of magnitude larger, not a few percent.
RUN_BREAK_FACTOR = 3.0


class ImageIndex(T.NamedTuple):
    """Two lookups over the imagery: by whole stem, and by trailing fragment."""

    by_stem: dict[str, list[Path]]
    by_tail: dict[str, list[Path]]


def index_images(images_dir: Path) -> ImageIndex:
    """Index the imagery by normalized stem and by every ``_``-delimited tail.

    The tail index exists because exports and files rarely agree exactly. A
    coding row naming ``picture1_2024-06-20_08-41-30.jpg`` has to find
    ``0001_picture1_2024-06-20_08-41-30.png``: same capture, extra ordinal
    prefix, different extension. Indexing each file under
    ``0001_picture1_...``, ``picture1_...``, ``2024-06-20_...`` and ``08-41-30``
    makes that a lookup rather than a scan.
    """
    by_stem: dict[str, list[Path]] = defaultdict(list)
    by_tail: dict[str, list[Path]] = defaultdict(list)
    for path in images_dir.rglob("*"):
        if not (path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES):
            continue
        stem = normalize(path.stem)
        by_stem[stem].append(path)
        parts = stem.split("_")
        for i in range(1, len(parts)):
            by_tail["_".join(parts[i:])].append(path)
    return ImageIndex(dict(by_stem), dict(by_tail))


def candidate_stems(reference: str, angle: int, single_slot: bool) -> list[str]:
    """Stems to try for one (image reference, angle) pair, most specific first."""
    stem = Path(str(reference)).stem
    stems = [f"{stem}_{angle}", f"{stem}_{angle:03d}",
             f"{stem}-{angle}", f"{stem}-{angle:03d}"]
    if single_slot or angle == 0:
        # A forward-only release names the file by the reference alone.
        stems.append(stem)
    return stems


def resolve_observation(
    reference: str,
    angle: int,
    *,
    index: ImageIndex,
    images_dir: Path,
    single_slot: bool,
) -> tuple[Path | None, bool]:
    """Image file for one (location, angle), and whether it was an exact match.

    Returns ``(None, False)`` when the slot is empty. An inexact match -- one
    found only through the tail index -- is counted separately in the build
    report, because a release where most matches are inexact is a sign the
    naming convention is not what it is assumed to be.
    """
    stems = candidate_stems(reference, angle, single_slot)
    for stem in stems:
        matches = index.by_stem.get(normalize(stem))
        if matches:
            return sorted(matches)[0], True
    for stem in stems:
        matches = index.by_tail.get(normalize(stem))
        if matches:
            return sorted(matches)[0], False
    # Fall back to an ``<angle>/`` subdirectory layout.
    directory = images_dir / str(angle)
    if directory.is_dir():
        for suffix in IMAGE_SUFFIXES:
            candidate = directory / f"{Path(str(reference)).stem}{suffix}"
            if candidate.is_file():
                return candidate, True
    return None, False


ANGLE_IN_STEM = re.compile(r"[_-](\d{1,3})$")


def resolve_in_location_folder(
    location_id: str, angle: int, *, images_dir: Path
) -> tuple[Path | None, bool]:
    """Find one view inside ``<images_dir>/<location_id>/``.

    The per-location layout: a directory per location, the views inside it, the
    heading at the end of each stem (``15814_0.jpg``, ``15814_270.jpg``). The
    file stems bear no relation to the directory name, so the flat resolver's
    stem matching cannot find them -- the directory *is* the key.
    """
    directory = images_dir / location_id
    if not directory.is_dir():
        return None, False
    for path in sorted(directory.iterdir()):
        if not (path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES):
            continue
        match = ANGLE_IN_STEM.search(path.stem)
        if match is not None and int(match.group(1)) % 360 == angle % 360:
            return path, True
    return None, False


def build_observations(
    frame: pd.DataFrame,
    *,
    angles: T.Sequence[int],
    images_dir: Path,
    data_dir: Path,
    image_layout: str = "flat",
) -> tuple[dict[str, list[dict]], list[str], Counter, int]:
    """``location_id -> [observation]``, dropped ids, per-slot counts, inexact count."""
    per_location = image_layout == "per-location"
    index = None if per_location else index_images(images_dir)
    single_slot = len(angles) == 1
    observations: dict[str, list[dict]] = {}
    dropped: list[str] = []
    filled = Counter()
    inexact = 0

    for row in frame.itertuples(index=False):
        slots = []
        for angle in angles:
            if per_location:
                path, exact = resolve_in_location_folder(
                    row.location_id, angle, images_dir=images_dir)
            else:
                path, exact = resolve_observation(
                    row.image_key, angle, index=index, images_dir=images_dir,
                    single_slot=single_slot)
            entry = {"slot": f"a{angle:03d}", "angle": int(angle), "offset": 0}
            if path is not None:
                entry["rgb"] = path.relative_to(data_dir).as_posix()
                filled[angle] += 1
                inexact += not exact
            slots.append(entry)
        if not any("rgb" in s for s in slots):
            dropped.append(row.location_id)
            continue
        observations[row.location_id] = slots
    return observations, dropped, filled, inexact


def build_road_data(
    frame: pd.DataFrame,
    *,
    attributes: T.Sequence[str],
    numeric_attributes: T.Sequence[str],
    keep: T.Set[str],
) -> dict[str, dict]:
    """``location_id -> {attributes, numeric_attributes, location_fields}``."""
    internal = {"location_id", "image_key", "image_key_column", "source_file",
                "num_coded_attributes"}
    known = set(attributes) | set(numeric_attributes) | internal | {
        "image_name", "image_reference", "image_capture_date", "project_name",
        "project_city", "road_name", "distance", "length",
        "lat_start", "lon_start", "lat_end", "lon_end",
        "coder_name", "coding_date", "comments"}
    out: dict[str, dict] = {}
    for row in frame.to_dict("records"):
        if row["location_id"] not in keep:
            continue
        out[row["location_id"]] = {
            "attributes": {a: int(row[a]) for a in attributes},
            "numeric_attributes": {
                a: (None if row.get(a) is None or pd.isna(row.get(a)) else float(row[a]))
                for a in numeric_attributes},
            "location_fields": {
                "image_key": row.get("image_key"),
                "image_name": row.get("image_name"),
                "image_reference": row.get("image_reference"),
                "image_capture_date": row.get("image_capture_date"),
                "project_name": row.get("project_name"),
                "project_city": row.get("project_city"),
                "road_name": row.get("road_name"),
                "distance": _float_or_none(row.get("distance")),
                "length": _float_or_none(row.get("length")),
                "lat_start": _float_or_none(row.get("lat_start")),
                "lon_start": _float_or_none(row.get("lon_start")),
                "lat_end": _float_or_none(row.get("lat_end")),
                "lon_end": _float_or_none(row.get("lon_end")),
                "source_file": row.get("source_file"),
            },
        }
        # Anything else the stage-1 script put in the parquet -- a manifest's
        # severity or cohort split, a release-specific column -- is carried
        # through rather than dropped. Stage 1 owns what a release records; the
        # builder should not be the thing that loses it.
        extra = {
            column: _jsonable(row[column])
            for column in row
            if column not in known and not pd.isna(row[column])
        }
        out[row["location_id"]]["location_fields"].update(extra)
    return out


def _jsonable(value):
    """Plain JSON type for a pandas/numpy scalar."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    if hasattr(value, "item"):
        try:
            return value.item()
        except (AttributeError, ValueError):
            pass
    if isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def _float_or_none(value) -> float | None:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def build_road_sequences(
    frame: pd.DataFrame,
    *,
    mode: str,
) -> tuple[dict[str, list[str]], dict]:
    """``road_id -> [location_id, ...]`` in survey order.

    Built over **every parsed row**, not only the ones whose imagery resolved.
    A coded location with no image still occupies its position on the road, so a
    gap in the imagery shows up as a gap in position, which ``max_gap`` in the
    temporal wrapper then breaks the context at. Compressing those positions
    away would make two locations fifty metres apart look adjacent.

    ``mode='none'`` makes every location its own road. ``mode='auto'`` orders
    each road by distance and splits it into runs wherever the step jumps -- more
    than `RUN_BREAK_FACTOR` times the road's median step, or backwards. A run of
    one location is a singleton road, which is also how an isolated crash-site
    capture is represented; the temporal wrapper pads it.
    """
    rows = frame.to_dict("records")
    if mode == "none":
        sequences = {r["location_id"]: [r["location_id"]] for r in rows}
        return sequences, {"mode": mode, "num_runs": 0, "num_singletons": len(rows),
                           "num_sequenced_locations": len(rows)}

    by_road: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_road[str(row.get("road_name") or row["location_id"])].append(row)

    sequences: dict[str, list[str]] = {}
    runs = singletons = 0
    breaks: list[float] = []
    for road_name, group in by_road.items():
        located = [r for r in group if _float_or_none(r.get("distance")) is not None]
        unlocated = [r for r in group if _float_or_none(r.get("distance")) is None]
        for row in unlocated:
            sequences[row["location_id"]] = [row["location_id"]]
            singletons += 1
        if not located:
            continue
        located.sort(key=lambda r: _float_or_none(r["distance"]))
        steps = [_float_or_none(b["distance"]) - _float_or_none(a["distance"])
                 for a, b in zip(located, located[1:])]
        positive = sorted(s for s in steps if s > 0)
        median = positive[len(positive) // 2] if positive else 0.0
        limit = RUN_BREAK_FACTOR * median if median > 0 else None

        current = [located[0]]
        for step, row in zip(steps, located[1:]):
            if limit is None or step <= 0 or step > limit:
                _emit_run(sequences, road_name, current, runs)
                runs += 1
                singletons += len(current) == 1
                if limit is not None and step > limit:
                    breaks.append(float(step))
                current = [row]
            else:
                current.append(row)
        _emit_run(sequences, road_name, current, runs)
        runs += 1
        singletons += len(current) == 1

    return sequences, {
        "mode": mode,
        "num_runs": runs,
        "num_singletons": singletons,
        "num_sequenced_locations": sum(len(v) for v in sequences.values()),
        "num_gap_breaks": len(breaks),
        "largest_gap_km": max(breaks) if breaks else None,
        "run_break_factor": RUN_BREAK_FACTOR,
    }


def _emit_run(sequences: dict[str, list[str]], road_name: str,
              run: list[dict], index: int) -> None:
    road_id = run[0]["location_id"] if len(run) == 1 else f"{_road_id(road_name)}#{index}"
    sequences[road_id] = [r["location_id"] for r in run]


def _road_id(road_name: str) -> str:
    return normalize(road_name).replace(" ", "_") or "road"


def assign_splits(
    sequences: T.Mapping[str, list[str]],
    *,
    keep: T.Set[str],
    ratios: T.Sequence[float],
    seed: int,
    unlabeled: bool,
) -> dict[str, list[str]]:
    """Grouped train/val/test assignment: a road never spans two splits.

    Roads are the grouping unit, so the assignment is made over the road
    sequences -- which deliberately include coded locations whose imagery is
    missing, to keep positions honest -- but only locations in `keep`, i.e.
    those with at least one resolved observation, are written into the splits.
    A split listing a location the loader cannot load would make the split
    sizes here disagree with the dataset's.

    This is a reproducible placeholder, not a substitute for a geographic split.
    For a real release, replace it with a district-level or corridor-level split
    so that locations a few metres apart cannot land on both sides.
    """
    road_ids = sorted(sequences)
    random.Random(seed).shuffle(road_ids)
    names = ["train", "val", "test"]
    if unlabeled:
        names = [f"unlabeled_{n}" for n in names]

    total = len(road_ids)
    cuts = []
    running = 0.0
    for ratio in ratios[:-1]:
        running += ratio
        cuts.append(int(round(running * total)))
    chunks = []
    previous = 0
    for cut in cuts + [total]:
        chunks.append(road_ids[previous:cut])
        previous = cut

    splits = {name: sorted(lid for rid in chunk for lid in sequences[rid]
                           if lid in keep)
              for name, chunk in zip(names, chunks)}
    empty = [name for name, members in splits.items() if not members]
    if empty:
        print(f"  warning: {empty} ended up empty -- {total} road(s) with "
              f"{len(keep)} imaged location(s) cannot be divided by {list(ratios)}. "
              f"Assign splits geographically instead, or lower the grouping "
              f"granularity.")
    return splits


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("data_dir", type=Path, help="CycleRAP dataset root")
    parser.add_argument("--angles", default="0,90,180,270",
                        help="comma-separated view angles declared by this release")
    parser.add_argument("--sequence", choices=("auto", "none"), default="auto",
                        help="auto: detect survey runs from the distance column; "
                             "none: every location is its own road")
    parser.add_argument("--splits", default="0.8,0.1,0.1",
                        help="train,val,test ratios over roads")
    parser.add_argument("--split-seed", type=int, default=0)
    parser.add_argument("--unlabeled", action="store_true",
                        help="write unlabeled_* splits (target-city imagery with "
                             "no usable coding)")
    parser.add_argument("--image-layout", choices=("flat", "per-location"),
                        default="flat",
                        help="flat: all images in one tree, matched to a row by "
                             "file name. per-location: one directory per location, "
                             "named by the location id, views inside it with the "
                             "heading at the end of each stem.")
    parser.add_argument("--images-dir", type=Path, default=None,
                        help="directory holding the imagery, overriding "
                             "<data_dir>/IMAGES. Must sit inside <data_dir>, so "
                             "that the paths written into the metadata stay "
                             "relative to the dataset root.")
    parser.add_argument("--release", default=None,
                        help="release name recorded in the capture geometry "
                             "(default: the dataset directory name)")
    args = parser.parse_args(argv)

    angles = [int(a) for a in str(args.angles).split(",") if str(a).strip() != ""]
    ratios = [float(r) for r in str(args.splits).split(",")]
    if len(ratios) != 3:
        parser.error("--splits needs three ratios, e.g. 0.8,0.1,0.1")

    metadata = load_attribute_metadata(args.data_dir)
    attributes = ordered_attributes(metadata)
    numeric_attributes = list(metadata["numeric_attributes"])

    rows_path = layout.rows_path(args.data_dir)
    if not rows_path.exists():
        parser.error(f"{rows_path} not found; run parse_coding_tables_cyclerap.py first.")
    frame = pd.read_parquet(rows_path)

    images_dir = (args.images_dir if args.images_dir is not None
                  else layout.images_dir(args.data_dir))
    if not images_dir.is_dir():
        parser.error(f"Images directory not found: {images_dir}")
    # Compared without resolving symlinks, because the relative paths written
    # into the metadata are built from these same unresolved paths. Resolving
    # would reject an images directory that is a symlink into shared storage,
    # which is a normal way to lay out a large release.
    try:
        Path(os.path.abspath(images_dir)).relative_to(
            Path(os.path.abspath(args.data_dir)))
    except ValueError:
        parser.error(f"--images-dir must be inside the dataset root "
                     f"{args.data_dir}; got {images_dir}.")

    print(f"Resolving observations for {len(frame)} locations x {len(angles)} slots...")
    observations, dropped, filled, inexact = build_observations(
        frame, angles=angles, images_dir=images_dir, data_dir=args.data_dir,
        image_layout=args.image_layout)
    keep = set(observations)
    print(f"  kept {len(keep)}, dropped {len(dropped)} with no image in any slot")
    for angle in angles:
        print(f"  slot a{angle:03d}: {filled[angle]}/{len(keep)} filled")
    if inexact:
        print(f"  {inexact} slot(s) matched on a trailing fragment of the image name "
              f"rather than the whole stem")

    road_data = build_road_data(frame, attributes=attributes,
                                numeric_attributes=numeric_attributes, keep=keep)
    sequences, sequence_report = build_road_sequences(frame, mode=args.sequence)
    has_sequence = any(len(v) > 1 for v in sequences.values())
    splits = assign_splits(sequences, keep=keep, ratios=ratios, seed=args.split_seed,
                           unlabeled=args.unlabeled)

    geometry = {
        "release": args.release or Path(args.data_dir).name,
        "schema": "cyclerap",
        "angles": angles,
        "slots": [f"a{a:03d}" for a in angles],
        "num_slots": len(angles),
        "image_layout": args.image_layout,
        "has_sequence": has_sequence,
        "num_locations": len(keep),
        "sequence_detection": sequence_report,
        "unlabeled": bool(args.unlabeled),
    }

    def dump(path: Path, obj) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2, ensure_ascii=False)
        print(f"Wrote {path}")

    dump(layout.location_observations_path(args.data_dir), observations)
    dump(layout.location_road_data_path(args.data_dir), road_data)
    dump(layout.road_sequence_path(args.data_dir), sequences)
    dump(layout.capture_geometry_path(args.data_dir), geometry)
    dump(layout.splits_path(args.data_dir), splits)

    coded = Counter()
    for entry in road_data.values():
        for attribute, code in entry["attributes"].items():
            coded[attribute] += code != MISSING_ATTR_CODE
    report = {
        "num_locations": len(keep),
        "num_dropped_no_image": len(dropped),
        "slots_filled": {f"a{a:03d}": int(filled[a]) for a in angles},
        "inexact_image_matches": int(inexact),
        "num_rows_parsed": int(len(frame)),
        "capture_geometry": geometry,
        "split_sizes": {k: len(v) for k, v in splits.items()},
        "coded_locations_per_attribute": dict(coded),
    }
    dump(layout.build_report_path(args.data_dir), report)
    if dropped:
        dump(layout.unresolved_references_path(args.data_dir), sorted(dropped))

    print(f"  sequence: {sequence_report}, has_sequence={has_sequence}")
    print(f"  splits: {report['split_sizes']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
