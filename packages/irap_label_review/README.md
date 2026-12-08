# irap-label-review

A local web app for checking and correcting the iRAP labels of consecutive 10 m road segments, and for
measuring distances in the segment's MLS point cloud with [Potree](https://github.com/potree/potree) 1.8.2.

![The review tool](docs/review_tool.jpg)

What it shows for each segment of a drive session:

- the segment's perspective view (as driven, also when the stored views are mirrored for the teacher), its
  neighbours, and a strip of all segments of the session;
- for each of the 43 attributes, the proposal of the merged labels (code, confidence, source) and the vote of
  every label source (teacher, geometry, ...), with disagreements in red, and a drop-down to set the verified value;
- the segment's point cloud in Potree, with the automatic two-point measurement of each distance
  (carriageway width, hazard distances, sidewalk offsets, paved shoulders, ...) ready to drag and save, or a new
  measurement by clicking two points.

Where the results go (all in the dataset folder, so the rest of the pipeline reads them directly):

| File | Content |
| --- | --- |
| `label_sources/verified.json` | The verified labels, as a label source with confidence 1. Merge it with `irap-lidar-data labels --sources verified ...` and evaluate against it. |
| `review/verified_distances.json` | Per segment and distance: the two points, `value_m`, its lateral, vertical and 3D parts, the stations and offsets, the reviewer and the time. |
| `review/review_log.jsonl` | Every save, with reviewer and time (for the inter-annotator agreement and the effort reported in the paper). |
| `review/clouds/<segment_id>/` | The segment's point cloud as EPT (LAZ nodes), built on first use from `laser/` or `laser.zip`. |

## Install

```bash
pip install -e irap-tools/packages/irap_lidar_data_preparation -e irap-tools/packages/irap_label_review
```

Potree is not on PyPI: download the 1.8.2 release once and point the server at the extracted folder.

```bash
curl -L -o Potree_1.8.2.zip https://github.com/potree/potree/releases/download/1.8.2/Potree_1.8.2.zip
unzip Potree_1.8.2.zip -d tools/      # gives tools/Potree_1.8.2/build/potree/potree.js
```

## Run

```bash
D=F:/0.IVORY/Code1/irap-bh-root/vidlu_extension/Lidar-Data
irap-label-review \
    --dataset-dir $D/IRAP_NEWCASTLE \
    --metadata-dir $D/IRAP_NEWCASTLE_METADATA \
    --proposals $D/IRAP_NEWCASTLE_METADATA_merged \
    --sources teacher_g4l geometry \
    --mls-dir $D/MLS \
    --potree-dir tools/Potree_1.8.2 \
    --reviewer muhammad
# open http://127.0.0.1:8765
```

- `--proposals` is a labeled metadata copy (from `irap-lidar-data labels`), whose codes are shown as the proposal.
  Without it, only the sources are shown.
- `--sources` are names of `label_sources/<name>.json` shown next to the proposal.
- `--mls-dir` enables the point clouds; without it (or without `--potree-dir`) the LiDAR panel is off.
- Several reviewers can work on the same dataset folder one after the other; each save records the reviewer. For
  the agreement study, give each reviewer a copy of the dataset folder and compare the `verified.json` files.

## Workflow

1. Pick a session. Segments are in driving order; the dots under each thumbnail show whether labels (left) and
   distances (right) are verified.
2. Check the proposals against the view and the neighbours. **Accept all** copies every proposal into the verified
   column, **Copy previous** copies the verified labels of the previous segment (most attributes do not change
   from one 10 m segment to the next), then fix the attributes that differ.
3. **Save & next** (Enter) stores the labels and opens the next segment. Attributes left empty stay unverified.
4. For distances, press **Load point cloud**, pick a distance and press **Use proposal** to show the automatic
   measurement. Drag its end points if needed, or press **Measure** and click two points. **Save measurement**
   stores it. A lateral distance is measured across the road (perpendicular to the trajectory), a vertical one
   (kerb height) as the height difference.

Keyboard: Left and Right arrows go to the previous and next segment, Enter saves and goes on, A accepts all,
C copies the previous segment, M starts a measurement, ? shows the help.

Passenger side is left in Newcastle (left-hand traffic), so `*_passenger_m` distances are on the left of the road
in the direction of driving.

## API

The page talks to a small JSON API, which can also be scripted.

| Method and path | Purpose |
| --- | --- |
| `GET /api/info` | Dataset name, attributes and their classes, sources, distances, features on or off |
| `GET /api/sessions` | Sessions with their numbers of segments and of verified segments |
| `GET /api/sessions/{name}` | The segments of a session |
| `GET /api/segments/{segment_id}` | Labels (proposal, sources, verified), distance proposals and verified distances, camera |
| `POST /api/segments/{segment_id}/labels` | Body `{"codes": {"<attribute>": <code or null>}}` |
| `POST /api/segments/{segment_id}/distances/{name}` | Body `{"points": [[x, y, z], [x, y, z]]}`, map coordinates (EPSG:7856) |
| `DELETE /api/segments/{segment_id}/distances/{name}` | Removes a measurement |
| `POST /api/segments/{segment_id}/cloud` | Builds the segment's point cloud if missing and returns its URL |

## Tests

```bash
pytest irap-tools/packages/irap_label_review/tests
```
