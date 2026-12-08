"""Perspective views of the segments, rendered from the panoramas (folders or `images.zip`)."""

import concurrent.futures as cf
import logging
from pathlib import Path

from . import metadata as md
from .panorama import render_perspective_view

LOG = logging.getLogger(__name__)


def _render_session(session, segment_definitions, dataset_dir: Path, view: md.ViewConfig, overwrite: bool) -> tuple[int, int]:
    from PIL import Image

    num_written = num_missing = 0
    for seg in segment_definitions:
        out = Path(dataset_dir) / md.view_relative_path(seg)
        if out.exists() and not overwrite:
            continue
        if not session.has_panorama(seg.panorama_index):
            num_missing += 1
            continue
        image = render_perspective_view(session.read_panorama(seg.panorama_index), pitch_deg=view.pitch_deg,
                                        horizontal_fov_deg=view.horizontal_fov_deg, output_size=tuple(view.size),
                                        mirror=view.mirror)
        out.parent.mkdir(parents=True, exist_ok=True)
        partial = out.with_name(out.name + ".part")  # an interrupted run leaves no broken view
        Image.fromarray(image).save(partial, format="JPEG", quality=92)
        partial.replace(out)
        num_written += 1
    return num_written, num_missing


def render_views(mls_dir: Path, metadata_dir: Path, dataset_dir: Path, *, num_workers: int = 4,
                 overwrite: bool = False) -> tuple[int, int]:
    """Renders the view of every segment of the metadata to `<dataset_dir>/views/` with the
    `view` settings of its `dataset_info.json`. Existing views are kept unless `overwrite`.

    Returns:
        The numbers of views written and of segments whose panorama is missing.
    """
    info = md.read_json(Path(metadata_dir) / md.DATASET_INFO)
    view = md.ViewConfig(**{**info["view"], "size": tuple(info["view"]["size"])})
    definitions = md.load_segment_definitions(metadata_dir)
    sessions = md.find_sessions_of_metadata(mls_dir, metadata_dir)
    num_written = num_missing = 0
    with cf.ThreadPoolExecutor(max_workers=num_workers) as pool:
        futures = {pool.submit(_render_session, s, definitions[s.name], dataset_dir, view, overwrite): s.name
                   for s in sessions}
        for i, future in enumerate(cf.as_completed(futures)):
            written, missing = future.result()
            num_written += written
            num_missing += missing
            LOG.info("[%d/%d] %s: %d views written, %d panoramas missing", i + 1, len(futures),
                     futures[future], written, missing)
    return num_written, num_missing


def check_views(metadata_dir: Path, dataset_dir: Path) -> list[str]:
    """Segment IDs whose view file is missing."""
    paths = md.read_json(Path(metadata_dir) / md.DATA_PATHS)
    return [sid for sid, p in paths.items() if not (Path(dataset_dir) / p["rgb"]).is_file()]

