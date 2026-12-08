# irap_lidar_data_preparation

Builds an iRAP dataset from mobile laser scanning (MLS), airborne laser scanning (ALS) and the 360° panoramas of the MLS survey, in the layout of iRAP-BH and iRAP-Vietnam:

- the **metadata** (`IRAP_NEWCASTLE_METADATA`), which `irap_data.make_irap_data` loads like `IRAP_BIH_METADATA`, from the extracted folders or straight from `images.zip`,
- a perspective **view** per 10 m segment (the image models' input), and per segment a **LiDAR sample** (BEV raster and point sets) and **geometric measurements**,
- **weak labels**: iRAP codes from the geometry, from an image teacher (the iRAP-BH model), and from the review tool (`irap_label_review`), merged into a labeled copy of the metadata.

The survey has no iRAP coding. The training code is `vidlu_irap_gaim/lidar_rap` in the vidlu repository, whose README has the complete commands from the metadata to the test results.

## The Newcastle 2023 delivery

Checked on 2026-11-26 on `vidlu_extension/Lidar-Data`.

| | ALS (`ALS/`) | MLS (`MLS/laser/`) | Panoramas (`MLS/images/`) |
|---|---|---|---|
| Content | 17 tiles of 500 m × 500 m, 8.1 GB | 134 LAZ chunks of 97 edges, 8.4 GB | 3542 equirectangular JPEGs of 7040 × 3520 px in 100 sessions |
| Format | LAS 1.4, point format 6, RIEGL extra bytes (`Amplitude`, `Reflectance`, `Deviation`) | LAS 1.2, point format 3 | One `shp/panoramas.shp` (PointZ with the pose) per session |
| Density | 45–55 points/m² | 750–1200 points/m² within 10 m of the trajectory | One panorama every 5.0 m (5th–95th percentile 4.5–5.4 m) |
| Classes | ASPRS: 1, 2 ground, 3–5 vegetation, 6 building, 7 and 18 noise | None (all class 0) | – |
| Other | GPS time | RGB, intensity, no GPS time (passes merged) | Pose: `X`, `Y`, `Z`, `CAR_DIR`, `CAR_PITCH`, `CAR_ROLL`, `Timestamp` |

- **Coordinate system:** GDA2020 / MGA zone 56 with AHD heights (AUSGeoid2020), in all three. The area is Elermore Vale and Wallsend in Newcastle, NSW (left-hand traffic).
- **Tile names** are `<xmin>_<ymax>` (the upper-left corner), not the lower-left corner. The code reads the bounds from the LAS headers.
- **Edges and sessions:** an edge is the road between two OpenStreetMap nodes (`<node_a>_<node_b>`). A session is one pass in one direction, named `<edge>__<start_km>__<end_km>__<Up|Down>` with `_` as the decimal separator. The MLS of an edge merges all passes, so the `Up` and `Down` sessions share one point cloud.
- **Coverage:** 100 sessions on 64 edges, 17.2 km driven, about 1700 segments of 10 m. 33 MLS edges have no session, so they have no trajectory and are not used. The ALS tiles at E 375000–375500 (`375000_6357000`, `375000_6357500`) are missing, which affects about 130 panoramas. Those edges use a ground model filtered from the MLS.
- **Registration:** the MLS road surface is 3–6 cm below the ALS ground (median per edge, spread 1 cm). The code estimates and removes this offset per edge. The camera is 2.48–2.50 m above the ALS ground.
- **Panorama geometry**, verified by projecting high-intensity MLS points (poles, signs, lane lines) onto the panoramas: the centre column looks along `CAR_DIR` (a compass bearing), azimuth grows to the left, rows are linear in elevation, and `CAR_PITCH` and `CAR_ROLL` enter with negated signs (`panorama.vehicle_to_world_rotation`).
- **Multi-pass noise:** merged passes stack surfaces a few centimetres apart, so every surface looks rough. Thresholds on roughness and greenness are relative to the trajectory lane of the same slice.
- **Intensity:** MLS intensity depends on range. Paint is detected as a ratio to the median road intensity at nearly the same offset.

Run `irap-lidar-data inspect` to recheck these counts after the archives are fully extracted.

## Installation

```bash
pip install -e packages/irap_lidar_data_preparation[teacher]   # numpy, scipy, laspy[lazrs], pyshp, pillow, pyproj, pyarrow
```

## Usage

Every command reads `images/` and `laser/` from the extracted folders or from `images.zip` and `laser.zip` (a file is read from the folder if it is there, from the archive otherwise), so the archives need not be extracted. The ALS tiles are read from `ALS/` (extract `ALS.zip` once: the LAS files are read many times).

```bash
D=F:/0.IVORY/Code1/irap-bh-root/vidlu_extension/Lidar-Data      # or the copy on the training server
BIH_META=vidlu-new/vidlu/.metadata/IRAP_BIH_METADATA            # the vocabulary (43 attributes)

# 1. What is there: sessions, panoramas, MLS chunks, ALS coverage
irap-lidar-data inspect --mls-dir $D/MLS --als-dir $D/ALS

# 2. The metadata (a few minutes: it reads only the shapefiles of images.zip)
irap-lidar-data metadata --mls-dir $D/MLS --reference-metadata-dir $BIH_META --metadata-dir $D/IRAP_NEWCASTLE_METADATA

# 3. The views of the segments (the image models' input), from the panoramas in images.zip
irap-lidar-data views --mls-dir $D/MLS --metadata-dir $D/IRAP_NEWCASTLE_METADATA --dataset-dir $D/IRAP_NEWCASTLE --workers 8

# 4. The LiDAR samples, measurements and geometric labels (resumable per edge)
irap-lidar-data lidar --mls-dir $D/MLS --als-dir $D/ALS --metadata-dir $D/IRAP_NEWCASTLE_METADATA --dataset-dir $D/IRAP_NEWCASTLE

# 5. The image teacher's predictions as a label source (see lidar_rap/README.md for running the teacher)
irap-lidar-data import-teacher --metadata-dir $D/IRAP_NEWCASTLE_METADATA --dataset-dir $D/IRAP_NEWCASTLE \
    --name teacher_g4l --predictions $D/IRAP_NEWCASTLE/predictions/teacher-bih-g4l.*.predictions.parquet

# 6. Merged labels: a labeled copy of the metadata (rerun after each review session to add `verified`)
irap-lidar-data labels --metadata-dir $D/IRAP_NEWCASTLE_METADATA --dataset-dir $D/IRAP_NEWCASTLE \
    --sources verified teacher_g4l geometry --out-metadata-dir $D/IRAP_NEWCASTLE_METADATA_merged

# 7. Repeatability of the measurements between the two directions of each edge
irap-lidar-data check-consistency --dataset-dir $D/IRAP_NEWCASTLE
```

`--sessions` (metadata) and `--edges` (lidar) restrict a run to some sessions or edges. `views --overwrite` renders again. The LiDAR build skips the edges it has finished, extracts the MLS chunks it needs from `laser.zip` to `IRAP_NEWCASTLE/_cache/laser` and deletes them after the edge.

The metadata in `Lidar-Data/IRAP_NEWCASTLE_METADATA` was built on 2026-12-02 from the extracted survey: 100 sessions on 64 edges, 1663 segments (train 1136, val 156, test 267, buffer 104).

## Layout

```
IRAP_NEWCASTLE_METADATA/              loads like IRAP_BIH_METADATA (metadata.py)
    attribute_metadata.json           the iRAP-BH vocabulary (43 attributes), copied
    splits.json                       train / val / test (250 m blocks, 30 m buffer)
    segment_id_to_data_paths_rel.json {'rgb': views/<session>/<id>.jpg, 'lidar': lidar/<session>/<id>.npz}
    segment_id_to_road_data.json      section, edge, direction, chainage (distance_km), lat / lon, x / y,
                                      stations, heading, panorama, required_attributes (empty)
    road_id_to_segment_id_sequence.json  session -> segment IDs in driving order
    road_id_to_trajectory.json        session -> panorama poses (the segment geometry)
    dataset_info.json                 CRS, traffic side, view settings, split settings, counts
IRAP_NEWCASTLE_METADATA_merged/       the same with codes, plus segment_id_to_label_{confidence,source}.json
IRAP_NEWCASTLE/                       the dataset directory
    views/<session>/<segment_id>.jpg  1024 × 768, 90° field of view, mirrored for the right-hand-traffic teacher
    lidar/<session>/<segment_id>.npz  bev (14, 500, 300) uint8, mls_points (32768, 8), als_points (≤ 8192, 8)
    lidar_info.json                   BEV channels, point features, edges built and their terrain source
    segment_id_to_measurements.json   the geometric measurements (distance targets)
    label_sources/<name>.json         geometry, teacher_<name>, verified
    review/                           verified distances, review log, point clouds of the review tool
    features/                         the image teacher's features (lidar_rap/teacher.py)
    point_features.csv, coding_table.csv
```

Segment IDs are `<session>__<index>` (10 m steps from the session start), road IDs are sessions, and the chainage is the session start chainage (from the folder name) plus the station along the trajectory.

## How it works

`metadata.build_metadata` reads the panorama poses of each session (`shp/panoramas.shp`), builds the road frame (station along the trajectory, offset to the left) and cuts it into 10 m segments, each with the panorama nearest to its start. `views` renders that panorama as a 90° perspective view. For each edge, `pipeline.build_edge`:

1. reads the MLS (4 cm voxels) and the ALS within the corridor of the edge's trajectories,
2. builds a 0.5 m terrain model from the ALS ground class (or from the MLS if the ALS covers less than 30% of the trajectory) and removes the MLS–ALS height offset,
3. per session, converts the points to road-frame coordinates (`road_frame`): station along the trajectory, offset (left positive) and height,
4. measures every segment of the metadata (`segment_measurements`):
   - road edges per 2.5 m sub-slice from the cross-section (`cross_section`): kerbs (steps of 6–40 cm), drops, or a change to green or rough surface,
   - a median and an opposite carriageway beyond the right edge (a divided road), and footpaths beyond either edge,
   - lines from paint intensity (`markings`): dashed and continuous lines, edge lines, transverse lines and zebra crossings,
   - objects above the ground (`roadside_objects`): poles (with or without a lighting arm), trees, buildings, walls and fences, barriers, low rigid objects and vehicles, by rules on the footprint, height, canopy, colour and the ALS classes,
   - the nearest roadside hazard per side, from the edge line or, without one, from the edge,
   - grade, curvature, speed humps and kerb cuts (driveways) along the road (`longitudinal`),
5. writes a sample per segment (`samples`): a 14-channel BEV raster at 0.1 m (30 m along × 50 m across) and MLS and ALS point sets.

Then `irap_coding` maps the measurements to iRAP codes with a confidence per rule (`label_sources/geometry.json`), and `pseudo_labels` merges the label sources: `verified` first, then the geometry for the attributes that LiDAR measures and the teacher for the others, with agreeing sources raising the confidence (noisy-OR) and a confident disagreeing source lowering it.

`ept.write_ept` writes a point cloud as Entwine Point Tiles with LAZ nodes for Potree, which the review tool uses.

## Weak labels from geometry

| Attribute | Rule | Confidence |
|---|---|---|
| Carriageway label | Divided (A for `Up`, B for `Down`) or undivided | 0.7 |
| Median type | Divided: median width bands (codes 3–7). Undivided with a centre line: 11 | 0.6 |
| Number of lanes, lane width | Lanes between lines and edge lines, the lane of the vehicle. Unmarked undivided roads: half the width | 0.6–0.7 marked, 0.4 unmarked |
| Curvature, grade | Radius from the heading over 50 m; grade over 50 m | 0.7, 0.8 |
| Roadside severity distance and object (both sides) | Nearest hazard: bands 1, 5, 10 m; object kind to code | 0.6, 0.5 |
| Paved shoulder (both sides) | Edge line to edge: 2.4 / 1.0 m bands; kerb without edge line: None | 0.6, 0.4 |
| Sidewalk (both sides) | Offset bands 1 / 3 m, or None | 0.6, 0.5 |
| Speed management, pedestrian crossing | Speed hump or none; zebra (5) or no facility (7) | 0.5–0.7, 0.4–0.6 |
| Street lighting, vehicle parking, property access, area type | Pole with lighting arm within 30 m; parked vehicles per side; kerb cuts per 100 m; ALS building fraction | 0.3–0.7 |

The confidences are priors, not calibrated probabilities. These thresholds are not in the class names and should be verified against the iRAP coding manual in use (`CodingConfig`): the curvature radii (900 / 500 / 200 m), which direction is carriageway A, how lanes are counted on undivided roads, paved shoulder "None" for kerbed edges without an edge line, fences as semi-rigid structures (code 14), and the choice of the nearest hazard rather than the most severe.

The other attributes (observed flows, roadworks, school zones, upgrade cost, quality attributes, land use, intersection type and channelisation, bicycle facility, skid resistance, road condition, delineation, sight distance) have no geometric rule. They can come from the image teacher or from map data as further label sources.

## Checks on the sample edges

On 4 edges (7 sessions, 42 segments, 2026-11-26), the measurements of the two directions of the same undivided road agree to a median of 0.11 m for the carriageway width (90th percentile 0.49 m), 0.01 m for the kerb height, 0.38 m for the footpath offset and 0.78 m for the hazard distance (90th percentile 3.05 m). The hazard distance is the least repeatable: overhanging vegetation in the stem slice and the object rules move the nearest hazard. Treat these as repeatability, not accuracy: nothing was compared with manual coding.

## Known limitations

- Edges without a session (33) have no trajectory. OpenStreetMap node coordinates of the edge IDs would give one.
- Trees are located by the stem slice (0.5–1.8 m), which includes hedges and low branches, so a tree can be measured closer than its trunk.
- Barrier types and walls versus fences are not distinguished, so those objects give no object code.
- Parked vehicles come from merged passes, so a vehicle parked in any pass counts.
- Curves tighter than the corridor width, roundabouts and intersections are not modelled: the road frame follows the trajectory only.
