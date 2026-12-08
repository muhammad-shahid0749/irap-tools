"""Command-line tool `irap-lidar-data`: from an MLS + ALS survey (folders or zip archives) to an iRAP
dataset that loads like iRAP-BH and iRAP-Vietnam, with LiDAR samples and weak labels.

```bash
D=F:/0.IVORY/Code1/irap-bh-root/vidlu_extension/Lidar-Data      # or the copy on the server
irap-lidar-data inspect  --mls-dir $D/MLS --als-dir $D/ALS
irap-lidar-data metadata --mls-dir $D/MLS --reference-metadata-dir $IRAP_HOME/IRAP_BIH_METADATA \\
    --metadata-dir $D/IRAP_NEWCASTLE_METADATA
irap-lidar-data views    --mls-dir $D/MLS --metadata-dir $D/IRAP_NEWCASTLE_METADATA --dataset-dir $D/IRAP_NEWCASTLE
irap-lidar-data lidar    --mls-dir $D/MLS --als-dir $D/ALS --metadata-dir $D/IRAP_NEWCASTLE_METADATA \\
    --dataset-dir $D/IRAP_NEWCASTLE
irap-lidar-data import-teacher --metadata-dir $D/IRAP_NEWCASTLE_METADATA --dataset-dir $D/IRAP_NEWCASTLE \\
    --name teacher_g4l --predictions preds/*.parquet
irap-lidar-data labels   --metadata-dir $D/IRAP_NEWCASTLE_METADATA --dataset-dir $D/IRAP_NEWCASTLE \\
    --sources teacher_g4l geometry --out-metadata-dir $D/IRAP_NEWCASTLE_METADATA_merged
irap-lidar-data check-consistency --dataset-dir $D/IRAP_NEWCASTLE
```
"""

import argparse
import collections
import json
import logging
import sys
from pathlib import Path

import numpy as np

from .. import chunked_build, pipeline, pseudo_labels, survey, views
from .. import metadata as md


def run_inspect(args) -> None:
    sessions = survey.find_drive_sessions(args.mls_dir)
    edge_to_sessions = survey.group_sessions_by_edge(sessions)
    edge_to_laz = survey.find_edge_laz_files(args.mls_dir)
    images = survey.FileStore.at(args.mls_dir, "images")
    laser = survey.get_laser_store(args.mls_dir)
    print(f"images: folder {images.folder.is_dir()}, archive {images.archive}; "
          f"laser: folder {laser.folder.is_dir()}, archive {laser.archive}")
    num_panoramas = sum(len(s.poses) for s in sessions)
    length_m = sum(float(np.linalg.norm(np.diff(s.poses.xyz[:, :2], axis=0), axis=1).sum()) for s in sessions)
    print(f"Sessions: {len(sessions)} ({dict(collections.Counter(s.direction for s in sessions))}), edges with"
          f" sessions: {len(edge_to_sessions)}, panoramas: {num_panoramas}, driven: {length_m / 1000:.2f} km")
    num_missing = sum(not s.has_panorama(i) for s in sessions for i in range(len(s.poses)))
    print(f"Panorama images in neither the folder nor the archive: {num_missing}")
    print(f"MLS edges: {len(edge_to_laz)}, chunks: {sum(map(len, edge_to_laz.values()))}")
    print(f"Edges with sessions but no MLS: {sorted(set(edge_to_sessions) - set(edge_to_laz))}")
    print(f"MLS edges without a session (no trajectory, not usable): {len(set(edge_to_laz) - set(edge_to_sessions))}")
    for s in sessions:
        missing = set(s.laz_names) - set(edge_to_laz.get(s.edge_id, []))
        if missing:
            print(f"  {s.name}: listed MLS chunks missing: {sorted(missing)}")
    if args.als_dir:
        tiles = survey.index_als_tiles(args.als_dir)
        print(f"ALS tiles: {len(tiles)}, points: {sum(t.num_points for t in tiles) / 1e6:.1f} M")
        uncovered = collections.Counter(s.edge_id for s in sessions for x, y in s.poses.xyz[:, :2]
                                        if not any(t.intersects_box(x, y, x, y) for t in tiles))
        print(f"Panoramas outside the ALS tiles: {sum(uncovered.values())} on edges {dict(uncovered)}")


def run_metadata(args) -> None:
    info = md.build_metadata(args.mls_dir, args.reference_metadata_dir, args.metadata_dir,
                             session_names=args.sessions, dataset_name=args.name)
    print(json.dumps({k: info[k] for k in ("num_sessions", "num_edges", "num_segments", "num_segments_per_split")}))


def run_views(args) -> None:
    written, missing = views.render_views(args.mls_dir, args.metadata_dir, args.dataset_dir,
                                          num_workers=args.workers, overwrite=args.overwrite)
    absent = views.check_views(args.metadata_dir, args.dataset_dir)
    print(f"Views written: {written}; panoramas missing: {missing}; segments without a view: {len(absent)}")


def run_lidar(args) -> None:
    if args.segments_per_chunk is None:
        pipeline.build_lidar(args.mls_dir, args.als_dir, args.metadata_dir, args.dataset_dir, edge_ids=args.edges)
        return
    chunks = chunked_build.ChunkConfig(segments_per_chunk=args.segments_per_chunk, cache_dir=args.cache_dir,
                                       time_budget_s=args.time_budget_s)
    complete = chunked_build.build_lidar_chunked(args.mls_dir, args.als_dir, args.metadata_dir, args.dataset_dir,
                                                 edge_ids=args.edges, chunks=chunks)
    print("LiDAR build complete" if complete else "LiDAR build not complete: run the same command again")


def run_import_teacher(args) -> None:
    codes = md.get_attribute_codes(args.metadata_dir)
    known = set(md.read_json(args.metadata_dir / md.DATA_PATHS))
    source = pseudo_labels.load_teacher_predictions(args.predictions, codes, confidence_scale=args.confidence_scale,
                                                    min_probability=args.min_probability)
    unknown = [s for s in source if s not in known]
    if unknown:
        raise SystemExit(f"{len(unknown)} predicted segments are not in the metadata, e.g. {unknown[:3]}.")
    pseudo_labels.write_label_source(args.dataset_dir / "label_sources" / f"{args.name}.json", source)
    print(f"label_sources/{args.name}.json: {len(source)} segments. Merge it with `labels`.")


def run_labels(args) -> None:
    attributes, _ = md.load_vocabulary(args.metadata_dir)
    ids = list(md.read_json(args.metadata_dir / md.DATA_PATHS))
    sources = pseudo_labels.load_dataset_label_sources(args.dataset_dir, args.sources)
    merged = pseudo_labels.merge_label_sources(sources, ids, attributes, pseudo_labels.MergeConfig(
        min_confidence=args.min_confidence))
    md.write_labeled_metadata(args.metadata_dir, args.out_metadata_dir, merged,
                              description=f"merged from {', '.join(args.sources)}")
    counts = collections.Counter(lab.source for labels in merged.values() for lab in labels.values())
    print(f"{args.out_metadata_dir}: labels by source {dict(counts)}")


def run_check_consistency(args) -> None:
    """Compares measurements of the two directions of each edge at the same place: the left side of
    one direction is the right side of the other."""
    from scipy.spatial import cKDTree

    meas = md.read_json(args.dataset_dir / pipeline.MEASUREMENTS)
    by_edge = collections.defaultdict(lambda: collections.defaultdict(list))
    for m in meas.values():
        by_edge[m["edge_id"]][m["direction"]].append(m)
    diffs = collections.defaultdict(list)
    num_pairs = 0
    for by_dir in by_edge.values():
        if not ({"Up", "Down"} <= set(by_dir)):
            continue
        up, down = by_dir["Up"], by_dir["Down"]
        tree = cKDTree(np.array([m["centre_xy"] for m in down]))
        for m in up:
            dist, j = tree.query(m["centre_xy"])
            o = down[j]
            if dist > args.max_distance_m or m["is_divided"] or o["is_divided"]:
                continue  # each direction of a divided road measures its own carriageway
            num_pairs += 1
            pairs = [("carriageway_width_m", m["carriageway_width_m"], o["carriageway_width_m"])]
            for side, other in (("left", "right"), ("right", "left")):
                for key in ("kerb_height_m", "sidewalk_offset_from_edge_m", "hazard_distance_m"):
                    pairs.append((key, m[side][key], o[other][key]))
            for key, a, b in pairs:
                if isinstance(a, (int, float)) and isinstance(b, (int, float)):
                    diffs[key].append(abs(a - b))
    print(f"Pairs of opposite-direction segments within {args.max_distance_m} m (undivided roads): {num_pairs}")
    for key, v in diffs.items():
        v = np.array(v)
        print(f"  {key:30s} n={len(v):4d}  median |diff| {np.median(v):.2f} m, 90th pct {np.percentile(v, 90):.2f} m")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="irap-lidar-data", description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    def add(name, func, help_text, *arguments):
        p = sub.add_parser(name, help=help_text)
        for flags, kwargs in arguments:
            p.add_argument(*flags, **kwargs)
        p.set_defaults(func=func)

    mls = (("--mls-dir",), dict(type=Path, required=True, help="Folder with images/ or images.zip, laser/ or laser.zip."))
    als = (("--als-dir",), dict(type=Path, help="Folder with the extracted ALS tiles."))
    meta = (("--metadata-dir",), dict(type=Path, required=True, help="The base metadata (e.g. IRAP_NEWCASTLE_METADATA)."))
    data = (("--dataset-dir",), dict(type=Path, required=True, help="Views, LiDAR samples, label sources (IRAP_NEWCASTLE)."))
    add("inspect", run_inspect, "Summarize a survey: sessions, files, ALS coverage.", mls, als)
    add("metadata", run_metadata, "Write the base iRAP metadata of the survey.", mls, meta,
        (("--reference-metadata-dir",), dict(type=Path, required=True, help="Its attribute_metadata.json is used.")),
        (("--sessions",), dict(nargs="*", help="Only these sessions.")),
        (("--name",), dict(default="IRAP_NEWCASTLE")))
    add("views", run_views, "Render the perspective view of every segment.", mls, meta, data,
        (("--workers",), dict(type=int, default=4)), (("--overwrite",), dict(action="store_true")))
    add("lidar", run_lidar, "Measure the segments and write the LiDAR samples and geometric labels.",
        mls, als, meta, data, (("--edges",), dict(nargs="*", help="Only these edges.")),
        (("--segments-per-chunk",), dict(type=int, help="Build in small resumable steps of this many segments "
                                                        "(chunked_build), for shells with a time limit.")),
        (("--time-budget-s",), dict(type=float, help="With --segments-per-chunk: start no step after this time.")),
        (("--cache-dir",), dict(type=Path, help="With --segments-per-chunk: edge caches (default _build/cache).")))
    add("import-teacher", run_import_teacher, "Add an image model's predictions as a label source.", meta, data,
        (("--name",), dict(required=True, help="Source name, e.g. teacher_g4l.")),
        (("--predictions",), dict(type=Path, nargs="+", required=True, help=".parquet or .json of predict_splits.")),
        (("--confidence-scale",), dict(type=float, default=0.8)),
        (("--min-probability",), dict(type=float, default=0.0)))
    add("labels", run_labels, "Merge label sources into a labeled copy of the metadata.", meta, data,
        (("--sources",), dict(nargs="+", required=True, help="Names in label_sources/, in priority order.")),
        (("--out-metadata-dir",), dict(type=Path, required=True)),
        (("--min-confidence",), dict(type=float, default=0.3)))
    add("check-consistency", run_check_consistency, "Compare the measurements of the two directions of edges.",
        data, (("--max-distance-m",), dict(type=float, default=5.0)))

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stdout)
    args.func(args)


if __name__ == "__main__":
    main()
