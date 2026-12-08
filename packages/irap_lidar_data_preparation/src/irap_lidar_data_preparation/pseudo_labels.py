"""Weak label sources and their merging into one label per segment and attribute.

A label source maps segment ID -> attribute -> `(iRAP code, confidence)`. The sources of a dataset
are the files `<dataset_dir>/label_sources/<name>.json`:

```json
{"<segment_id>": {"<attribute>": [<code>, <confidence>], ...}, ...}
```

- `geometry`: the geometric measurements (`irap_coding.code_segment`, written by the LiDAR build),
- `teacher_<name>`: an image model's predictions on the segment views (`load_teacher_predictions`),
- `verified`: labels accepted or corrected in the review tool (confidence 1).

`merge_label_sources` takes, per attribute, the first source in the order of `get_source_order`
that has a label: `verified` first, then `geometry` for the attributes that LiDAR measures
(`GEOMETRY_FIRST_ATTRIBUTES`) and the other sources first for the rest. Agreeing sources raise the
confidence (noisy-OR), and a disagreeing source with at least `min_conflict_confidence`
multiplies it by `conflict_penalty`. Labels below `min_confidence` are dropped.
"""

import dataclasses as dc
import json
import typing as T
from pathlib import Path

import numpy as np

LabelSource = T.Mapping[str, T.Mapping[str, tuple[int, float]]]

VERIFIED_SOURCE = "verified"
GEOMETRY_SOURCE = "geometry"

#: Attributes for which the geometry comes before the image teachers.
GEOMETRY_FIRST_ATTRIBUTES = (
    "Carriageway label", "Number of lanes", "Lane width", "Curvature", "Grade", "Median Type",
    "Roadside severity - driver-side distance", "Roadside severity - passenger-side distance",
    "Paved shoulder - driver-side", "Paved shoulder - passenger-side",
    "Sidewalk - driver-side", "Sidewalk - passanger-side", "Speed management / traffic calming",
)


@dc.dataclass(frozen=True)
class MergedLabel:
    """Attributes:
        code: The iRAP code.
        confidence: In `[0, 1]`.
        source: The source that gave the code.
        agreeing_sources, conflicting_sources: Other sources with the same / a different code.
    """

    code: int
    confidence: float
    source: str
    agreeing_sources: tuple[str, ...] = ()
    conflicting_sources: tuple[str, ...] = ()


@dc.dataclass(frozen=True)
class MergeConfig:
    geometry_first_attributes: tuple[str, ...] = GEOMETRY_FIRST_ATTRIBUTES
    min_confidence: float = 0.3
    min_conflict_confidence: float = 0.5
    conflict_penalty: float = 0.5


def get_source_order(attribute: str, source_names: T.Sequence[str], config: MergeConfig) -> list[str]:
    """`verified`, then `geometry` before or after the other sources (in the given order)."""
    others = [s for s in source_names if s not in (VERIFIED_SOURCE, GEOMETRY_SOURCE)]
    geometry = [GEOMETRY_SOURCE] if GEOMETRY_SOURCE in source_names else []
    verified = [VERIFIED_SOURCE] if VERIFIED_SOURCE in source_names else []
    if attribute in config.geometry_first_attributes:
        return verified + geometry + others
    return verified + others + geometry


def load_label_source(path: Path) -> dict[str, dict[str, tuple[int, float]]]:
    """Reads a label-source JSON file (format in the module docstring).

    Raises:
        ValueError: If a label is not a `[code, confidence]` pair with confidence in `[0, 1]`.
    """
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    out = {}
    for segment_id, labels in raw.items():
        parsed = {}
        for attr, value in labels.items():
            if not (isinstance(value, (list, tuple)) and len(value) == 2):
                raise ValueError(f"{path}: {segment_id}/{attr}: expected [code, confidence], got {value!r}.")
            code, confidence = int(value[0]), float(value[1])
            if not 0.0 <= confidence <= 1.0:
                raise ValueError(f"{path}: {segment_id}/{attr}: confidence {confidence} not in [0, 1].")
            parsed[attr] = (code, confidence)
        out[segment_id] = parsed
    return out


def write_label_source(path: Path, source: LabelSource) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps({s: {a: [int(c), round(float(p), 4)] for a, (c, p) in labels.items()}
                                      for s, labels in source.items()}, indent=1), encoding="utf-8")


def load_dataset_label_sources(dataset_dir: Path, names: T.Sequence[str]) -> dict[str, dict]:
    """`<dataset_dir>/label_sources/<name>.json` for each name.

    Raises:
        FileNotFoundError: If a source file does not exist.
    """
    return {name: load_label_source(Path(dataset_dir) / "label_sources" / f"{name}.json") for name in names}


def merge_label_sources(
    sources: T.Mapping[str, LabelSource],
    segment_ids: T.Iterable[str],
    attributes: T.Sequence[str],
    config: MergeConfig = MergeConfig(),
) -> dict[str, dict[str, MergedLabel]]:
    """Segment ID -> attribute -> merged label, for the labels that pass `min_confidence`.

    `sources` is ordered: its order is the default priority (see `get_source_order`).
    """
    names = list(sources)
    out = {}
    for segment_id in segment_ids:
        labels = {}
        for attr in attributes:
            order = get_source_order(attr, names, config)
            candidates = [(name, sources[name][segment_id][attr]) for name in order
                          if attr in sources[name].get(segment_id, {})]
            if not candidates:
                continue
            (first, (code, confidence)), others = candidates[0], candidates[1:]
            agreeing = tuple(n for n, (c, _) in others if c == code)
            conflicting = tuple(n for n, (c, p) in others if c != code and p >= config.min_conflict_confidence)
            for _, (c, p) in others:
                if c == code:
                    confidence = 1 - (1 - confidence) * (1 - p)
            if conflicting and first != VERIFIED_SOURCE:
                confidence *= config.conflict_penalty
            if confidence >= config.min_confidence:
                labels[attr] = MergedLabel(code, confidence, first, agreeing, conflicting)
        out[segment_id] = labels
    return out


# Image-teacher predictions ########################################################################

PARQUET_HEADER_KEY = b"irap_predictions"


def load_teacher_predictions(
    paths: T.Sequence[Path],
    attribute_codes: T.Mapping[str, T.Sequence[int]],
    *,
    confidence_scale: float = 0.8,
    min_probability: float = 0.0,
) -> dict[str, dict[str, tuple[int, float]]]:
    """A label source from the prediction files of `vidlu_irap_gaim.dinov3_lstm.inference.predict_splits`
    (`.parquet`, or `.json` with `save_json=True`).

    The code of an attribute is that of the most probable class, and the confidence is its
    probability times `confidence_scale` (the teacher was trained in other countries). A `.json`
    file gives class indices, which are mapped with `attribute_codes` (the class order of
    `attribute_metadata.json`); a `.parquet` file carries its own codes in its header.

    Raises:
        ValueError: For a `.parquet` file whose codes differ from `attribute_codes`, or another suffix.
    """
    out: dict[str, dict[str, tuple[int, float]]] = {}
    for path in map(Path, paths):
        if path.suffix == ".json":
            for sid, by_attr in json.loads(path.read_text(encoding="utf-8")).items():
                labels = out.setdefault(sid, {})
                for attr, pred in by_attr.items():
                    if attr in attribute_codes and pred["prob"] >= min_probability:
                        labels[attr] = (int(attribute_codes[attr][int(pred["pred_idx"])]),
                                        float(pred["prob"]) * confidence_scale)
        elif path.suffix == ".parquet":
            import pyarrow.parquet as pq

            table = pq.read_table(path)
            header = json.loads(table.schema.metadata[PARQUET_HEADER_KEY])
            codes = header["attribute_to_irap_codes"]
            ids = [str(s) for s in table.column("segment_id").to_pylist()]
            for attr, attr_codes in codes.items():
                if attr not in attribute_codes:
                    continue
                if list(map(int, attr_codes)) != list(map(int, attribute_codes[attr])):
                    raise ValueError(f"{path}: the codes of {attr!r} differ from the dataset's.")
                probs = np.asarray(table.column(attr).to_pylist(), dtype=np.float64)
                best = probs.argmax(axis=1)
                for sid, k, p in zip(ids, best, probs[np.arange(len(best)), best]):
                    if p >= min_probability:
                        out.setdefault(sid, {})[attr] = (int(attr_codes[k]), float(p) * confidence_scale)
        else:
            raise ValueError(f"Unknown prediction file type: {path}.")
    return out
