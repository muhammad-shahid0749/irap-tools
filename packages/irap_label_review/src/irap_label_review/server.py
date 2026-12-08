"""The review web app: consecutive segments with their views, proposed labels to accept or correct,
and the segment's point cloud in Potree to measure distances.

```bash
irap-label-review --dataset-dir Lidar-Data/IRAP_NEWCASTLE --metadata-dir Lidar-Data/IRAP_NEWCASTLE_METADATA \\
    --proposals Lidar-Data/IRAP_NEWCASTLE_METADATA_merged --sources teacher_g4l geometry \\
    --mls-dir Lidar-Data/MLS --potree-dir C:/tools/Potree_1.8.2 --reviewer muhammad
# then open http://127.0.0.1:8765
```
"""

import argparse
import logging
from pathlib import Path

from .clouds import CloudConfig, SegmentCloudBuilder
from .store import ReviewConfig, ReviewStore

STATIC_DIR = Path(__file__).parent / "static"
LOG = logging.getLogger(__name__)


def make_app(store: ReviewStore, clouds: SegmentCloudBuilder | None, potree_dir: Path | None):
    """The FastAPI application (`irap-label-review` serves it with uvicorn)."""
    from fastapi import Body, FastAPI, HTTPException
    from fastapi.responses import FileResponse
    from fastapi.staticfiles import StaticFiles
    from irap_lidar_data_preparation.distances import MEASURABLE_DISTANCES

    app = FastAPI(title="iRAP label review")
    dataset_dir = Path(store.config.dataset_dir)

    @app.get("/")
    def index():
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/info")
    def info():
        return dict(name=store.info.get("name"), reviewer=store.config.reviewer, attributes=store.attributes,
                    attribute_values=store.attribute_values, sources=list(store.sources),
                    has_proposals=bool(store.proposals), has_measurements=bool(store.measurements),
                    distances=[dict(name=d.name, kind=d.kind, description=d.description) for d in MEASURABLE_DISTANCES],
                    potree=potree_dir is not None, clouds=clouds is not None,
                    traffic_side=store.info.get("traffic_side"),
                    mirrored_views=bool(store.info.get("view", {}).get("mirror")))

    @app.get("/api/sessions")
    def sessions():
        return store.list_sessions()

    @app.get("/api/sessions/{name}")
    def session_segments(name: str):
        if name not in store.sequences:
            raise HTTPException(404, f"Unknown session {name}.")
        return store.list_session_segments(name)

    @app.get("/api/segments/{sid}")
    def segment(sid: str):
        if sid not in store.segment_to_session:
            raise HTTPException(404, f"Unknown segment {sid}.")
        out = store.get_segment(sid)
        out["cloud"] = f"/data/review/clouds/{sid}/ept.json" if clouds is not None and clouds.has_cloud(sid) else None
        return out

    @app.post("/api/segments/{sid}/labels")
    def save_labels(sid: str, codes: dict = Body(..., embed=True)):
        try:
            return dict(verified=store.save_labels(sid, codes))
        except KeyError as e:
            raise HTTPException(404, str(e)) from e
        except ValueError as e:
            raise HTTPException(400, str(e)) from e

    @app.post("/api/segments/{sid}/distances/{name}")
    def save_distance(sid: str, name: str, points: list = Body(..., embed=True)):
        if sid not in store.segment_to_session:
            raise HTTPException(404, f"Unknown segment {sid}.")
        try:
            return store.save_distance(sid, name, points)
        except (KeyError, ValueError) as e:
            raise HTTPException(400, str(e)) from e

    @app.delete("/api/segments/{sid}/distances/{name}")
    def delete_distance(sid: str, name: str):
        store.delete_distance(sid, name)
        return dict(ok=True)

    @app.post("/api/segments/{sid}/cloud")
    def build_cloud(sid: str):
        if clouds is None:
            raise HTTPException(400, "Start the server with --mls-dir to build point clouds.")
        try:
            return dict(url=f"/data/{clouds.build(sid)}")
        except (KeyError, FileNotFoundError) as e:
            raise HTTPException(404, str(e)) from e

    @app.get("/data/{path:path}")
    def data(path: str):
        # Only the views and the review clouds are served.
        if not (path.startswith("views/") or path.startswith("review/clouds/")):
            raise HTTPException(403, "Not served.")
        file = (dataset_dir / path).resolve()
        if dataset_dir.resolve() not in file.parents or not file.is_file():
            raise HTTPException(404, path)
        return FileResponse(file)

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    if potree_dir is not None:
        app.mount("/potree", StaticFiles(directory=potree_dir), name="potree")
    return app


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="irap-label-review", description=__doc__.split("\n\n")[0])
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--metadata-dir", type=Path, required=True, help="The base metadata.")
    parser.add_argument("--proposals", type=Path, help="A labeled metadata copy whose codes are proposed.")
    parser.add_argument("--sources", nargs="*", default=[], help="Label sources shown next to the proposal.")
    parser.add_argument("--mls-dir", type=Path, help="MLS folder (laser/ or laser.zip) for the point clouds.")
    parser.add_argument("--potree-dir", type=Path, help="An extracted Potree 1.8.2 release.")
    parser.add_argument("--reviewer", default="reviewer")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    if args.potree_dir is not None and not (args.potree_dir / "build" / "potree" / "potree.js").is_file():
        raise SystemExit(f"{args.potree_dir} is not a Potree release (no build/potree/potree.js).")
    store = ReviewStore(ReviewConfig(args.dataset_dir, args.metadata_dir, args.proposals, tuple(args.sources),
                                     args.reviewer))
    clouds = SegmentCloudBuilder(args.mls_dir, args.metadata_dir, args.dataset_dir, CloudConfig()) if args.mls_dir else None
    import uvicorn

    uvicorn.run(make_app(store, clouds, args.potree_dir), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
