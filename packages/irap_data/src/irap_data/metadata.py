"""Torch-free access to iRAP dataset metadata: class vocabularies, labels and segment selection.

`IRAPDataset` uses these functions, and so do tools that need the labels of a split without its
images, such as offline evaluation.
"""

import dataclasses as dc
import functools
import json
import os
import re
import pickle
import typing as T
import warnings
from pathlib import Path

import numpy as np

from .attrs import get_attrs_to_include
from .context_window import ContextWindow

IGNORE_LABEL_INDEX: int = -1


class MetaFiles:
    """File names relative to a dataset metadata directory."""

    ATTRIBUTE_METADATA = "attribute_metadata.json"
    SPLITS = "splits.json"
    SEGMENT_ID_TO_DATA_PATHS = "segment_id_to_data_paths_rel.json"
    SEGMENT_ID_TO_ROAD_DATA = "segment_id_to_road_data.json"
    ROAD_ID_TO_SEGMENT_ID_SEQUENCE = "road_id_to_segment_id_sequence.json"
    UNLABELED_SEGMENT_ID_TO_LOCATION = "unlabeled_segment_id_to_location.json"
    NCONTEXT_SUBDIR = "seg_to_res"


# Dataset presets ##################################################################################

@dc.dataclass(frozen=True)
class DatasetPreset:
    """Loading defaults of an iRAP release.

    Attributes:
        attributes: The attributes of the release, in order: of its datasets, evaluation sets
            and statistics (see `get_preset_vocabulary`). Every build of the release has
            them, while the other attributes of a build, e.g. the speed limits of the original
            iRAP-BH build, differ between builds.
        allow_missing_attributes: Whether to keep a segment that lacks a code of one of the
            attributes, with `IGNORE_LABEL_INDEX` for it (see `compute_segment_labels`).
        reference_context_offsets: The contiguous context offsets of the reference evaluation
            set: the segments whose `reference_context_window` is complete (see
            `select_split_segments`). Every model whose required and in-split ranges lie within
            them can predict all reference segments, so all such models are scored on the same
            segments.
        reference_in_split_offsets: The contiguous part of `reference_context_offsets` whose
            segments must also be in the split group of the reference segment (see
            `get_split_group`). Empty for none.
    """

    attributes: tuple[str, ...]
    allow_missing_attributes: bool
    reference_context_offsets: range
    reference_in_split_offsets: range

    def __post_init__(self):
        if 0 not in self.reference_context_offsets:
            raise ValueError(f"The reference context offsets {self.reference_context_offsets}"
                             f" do not contain 0.")
        # Raises if the offsets are not contiguous or the in-split offsets not within them.
        _ = self.reference_context_window

    @property
    def reference_context_window(self) -> ContextWindow:
        """The context window of the reference evaluation set, with every offset required."""
        return ContextWindow(tuple(self.reference_context_offsets),
                             required_range=self.reference_context_offsets,
                             in_split_range=self.reference_in_split_offsets)


#: The name of the iRAP-BH dataset.
BH_DATASET_NAME = "iRAP-BH"
#: The names of the iRAP-Vietnam datasets, one per build, after the date of its metadata. Separate
#: names keep the predictions and scores of different builds apart.
VIETNAM_DATASET_NAMES: tuple[str, ...] = (
    "iRAP-Vietnam-2026-10-09", "iRAP-Vietnam-2026-11-26", "iRAP-Vietnam-2026-12-13")

# The segments that the sequential enhancement of Kačan et al. can predict. It reads the base model
# outputs at offsets -10 to 10, which must be in the split, as the outputs on training segments are
# optimistic. The base model reads the frames at -1 and -4 of each, in any split, hence -14. Their
# code scores the base model on the same segments (its N-context filter).
_BH_PRESET = DatasetPreset(attributes=get_attrs_to_include(),
                           allow_missing_attributes=False,
                           reference_context_offsets=range(-14, 11),
                           reference_in_split_offsets=range(-10, 11))
#: The preset of every iRAP-Vietnam build. Vietnam road sequences are short (median 29 segments
#: in the 2026-07-31 metadata), so the window covers only the default model offsets (0, -1, -4).
#: No offset needs to be in-split, as no window leaves the split group of its segment
#: (`get_split_group`, 2026-11-11 metadata).
VIETNAM_PRESET = DatasetPreset(attributes=get_attrs_to_include(),
                               allow_missing_attributes=True,
                               reference_context_offsets=range(-4, 1),
                               reference_in_split_offsets=range(0))

#: Presets by dataset name, as in `irap_dataset.IRAP_DATASET_FACTORIES`. Neither they nor the
#: evaluation sets apply the iRAP-BH N-context filter (`load_ncontext_segment_ids`).
DATASET_PRESETS: dict[str, DatasetPreset] = {
    BH_DATASET_NAME: _BH_PRESET,
    **{name: VIETNAM_PRESET for name in VIETNAM_DATASET_NAMES},
}


def get_dataset_preset(dataset_name: str) -> DatasetPreset:
    try:
        return DATASET_PRESETS[dataset_name]
    except KeyError:
        raise ValueError(f"Unknown iRAP dataset {dataset_name!r}."
                         f" Choose from {sorted(DATASET_PRESETS)}.") from None


# Paths ############################################################################################

def resolve_datasets_root() -> Path:
    if v := os.environ.get("IRAP_HOME"):
        return Path(v)
    elif v := os.environ.get("DATASETS_PATH"):
        return Path(v)
    else:
        raise RuntimeError(
            "Cannot resolve datasets root directory. Please set the IRAP_HOME or DATASETS_PATH"
            " environment variable.")


def get_default_dataset_dir(dataset_name: str) -> Path:
    """Return `resolve_datasets_root() / dataset_name`, the default directory of the images and
    metadata of a dataset.

    Raises:
        ValueError: If `dataset_name` is not a key of `DATASET_PRESETS`.
    """
    get_dataset_preset(dataset_name)
    return resolve_datasets_root() / dataset_name


def resolve_irap_paths(
    *,
    dataset_dir: str | Path | None = None,
    metadata_dir: str | Path | None = None,
) -> tuple[Path, Path]:
    """Resolve the iRAP-BH dataset and metadata directories.

    The dataset directory defaults to `get_default_dataset_dir(BH_DATASET_NAME)`, and the
    metadata directory to the dataset directory.

    Returns:
        `(dataset_dir, metadata_dir)`.
    """
    if dataset_dir is None:
        dataset_dir = get_default_dataset_dir(BH_DATASET_NAME)
    if metadata_dir is None:
        metadata_dir = dataset_dir
    return Path(dataset_dir), Path(metadata_dir)


def _load_json(path: Path) -> T.Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _load_optional_json(path: Path) -> T.Any:
    """Load a JSON file, or return an empty dict if it does not exist."""
    return _load_json(path) if path.exists() else {}


# Class vocabulary #################################################################################

def to_irap_code(value: T.Any) -> int | None:
    """Parse an iRAP code, which the metadata stores as an int (Vietnam) or a string (BH).

    Returns:
        The code, or None for a missing code: None, `'None'` or a negative number (the Vietnam
        tables write -1 for a blank cell).

    Raises:
        ValueError: For any other value, e.g. a float or `'N/A'`, so that a malformed code does
            not silently drop the label.
    """
    if value is None or value == "None":
        return None
    if isinstance(value, int) and not isinstance(value, bool):
        code = value
    elif isinstance(value, str) and re.fullmatch(r"\s*-?\d+\s*", value):
        code = int(value)
    else:
        raise ValueError(f"Not an iRAP code: {value!r}. Codes are ints or digit strings, and"
                         f" None, 'None' or a negative number mark a missing code.")
    return code if code >= 0 else None


def validate_irap_codes(attribute: str, codes: T.Sequence[int]) -> None:
    """Check the iRAP codes of the classes of an attribute.

    Raises:
        ValueError: If there are no codes, a code is not an int, or two codes are equal.
    """
    if not codes:
        raise ValueError(f"Attribute {attribute!r} has no classes.")
    if not all(isinstance(c, int) and not isinstance(c, bool) for c in codes):
        raise ValueError(f"Attribute {attribute!r} has iRAP codes that are not ints: {codes}.")
    if len(set(codes)) != len(codes):
        raise ValueError(f"Attribute {attribute!r} has duplicate iRAP codes: {codes}.")


def _get_ordered_attributes(attr_meta: T.Mapping[str, T.Any]) -> list[str]:
    """Return the attributes of `attribute_metadata.json` content, in canonical order."""
    attr_to_idx = attr_meta["attribute_to_idx"]
    return sorted(attr_to_idx, key=attr_to_idx.__getitem__)


@dc.dataclass(frozen=True, eq=False)
class ClassVocabulary:
    """The attributes of a dataset and the classes of each, in class-index order.

    Class `i` of attribute `a` is the `i`-th entry of `attribute_to_value_to_irap_code[a]`: a
    value name and its iRAP code. Attributes follow `attribute_to_idx` of
    `attribute_metadata.json`, and classes follow `attribute_value_to_irap_number`, as do the
    class indices of `IRAPDataset` targets. The `attribute_irap_number_to_class_idx` of some
    metadata files is not read: it orders classes by iRAP code, which differs for the attributes
    whose values are not in code order (both land-use sides and 'Pedestrian crossing - inspected
    road').

    Vocabularies are equal if they have the same attributes, values and codes in the same order,
    since the class order is the column order of predicted probabilities.

    Raises:
        ValueError: If an attribute has no classes or two classes with the same iRAP code.
    """

    attribute_to_value_to_irap_code: T.Mapping[str, T.Mapping[str, int]]

    def __post_init__(self):
        for attr, value_to_code in self.attribute_to_value_to_irap_code.items():
            validate_irap_codes(attr, list(value_to_code.values()))

    def _get_entries(self) -> tuple:
        return tuple((a, tuple(v.items())) for a, v in self.attribute_to_value_to_irap_code.items())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ClassVocabulary):
            return NotImplemented
        return self._get_entries() == other._get_entries()

    __hash__ = None  # The mappings are mutable.

    @classmethod
    def from_attribute_metadata(cls, attr_meta: T.Mapping[str, T.Any]) -> "ClassVocabulary":
        """Build the vocabulary from the content of `attribute_metadata.json`."""
        value_to_number = attr_meta["attribute_value_to_irap_number"]

        def parse_code(attr, value, raw_code):
            code = to_irap_code(raw_code)
            if code is None:
                raise ValueError(f"Attribute {attr!r} value {value!r} has an invalid iRAP code"
                                 f" {raw_code!r}.")
            return code

        return cls({attr: {value: parse_code(attr, value, raw_code)
                           for value, raw_code in value_to_number[attr].items()}
                    for attr in _get_ordered_attributes(attr_meta)})

    @property
    def attribute_names(self) -> tuple[str, ...]:
        return tuple(self.attribute_to_value_to_irap_code)

    @property
    def class_counts(self) -> tuple[int, ...]:
        return tuple(len(v) for v in self.attribute_to_value_to_irap_code.values())

    @property
    def attribute_to_irap_codes(self) -> dict[str, tuple[int, ...]]:
        """Attribute -> the iRAP codes of its classes, in class-index order."""
        return {attr: tuple(value_to_code.values())
                for attr, value_to_code in self.attribute_to_value_to_irap_code.items()}

    @property
    def attr_to_value_to_class_idx(self) -> dict[str, dict[str, int]]:
        return {attr: {value: i for i, value in enumerate(value_to_code)}
                for attr, value_to_code in self.attribute_to_value_to_irap_code.items()}

    def get_values(self, attribute: str) -> tuple[str, ...]:
        return tuple(self.attribute_to_value_to_irap_code[attribute])

    def get_irap_codes(self, attribute: str) -> tuple[int, ...]:
        return tuple(self.attribute_to_value_to_irap_code[attribute].values())

    def get_irap_code_to_class_index(self, attribute: str) -> dict[int, int]:
        return {code: i for i, code in enumerate(self.get_irap_codes(attribute))}

    def restrict_to_attributes(self, attributes: T.Iterable[str]) -> "ClassVocabulary":
        """Return the vocabulary of `attributes`, in the given order.

        Raises:
            KeyError: If an attribute is not in this vocabulary.
        """
        attributes = tuple(attributes)
        unknown = [a for a in attributes if a not in self.attribute_to_value_to_irap_code]
        if unknown:
            raise KeyError(f"Attributes not in the vocabulary: {unknown}.")
        return ClassVocabulary({a: self.attribute_to_value_to_irap_code[a] for a in attributes})


def load_attribute_metadata(
    metadata_dir: str | Path,
) -> tuple[list[str], dict[str, dict[str, T.Any]]]:
    """Load the attributes of `attribute_metadata.json`.

    Returns:
        ordered_attrs: The attribute names in canonical order.
        attribute_value_to_irap_number: Attribute -> value -> iRAP code as stored in the file,
            unparsed (see `ClassVocabulary`).
    """
    attr_meta = _load_json(Path(metadata_dir) / MetaFiles.ATTRIBUTE_METADATA)
    return _get_ordered_attributes(attr_meta), attr_meta["attribute_value_to_irap_number"]


def load_class_vocabulary(metadata_dir: str | Path) -> ClassVocabulary:
    return ClassVocabulary.from_attribute_metadata(
        _load_json(Path(metadata_dir) / MetaFiles.ATTRIBUTE_METADATA))


def get_class_counts(metadata_dir: str | Path) -> tuple[int, ...]:
    """Return the number of classes of each attribute, in canonical order."""
    return load_class_vocabulary(metadata_dir).class_counts


def get_bh_class_counts(metadata_dir: str | Path | None = None) -> tuple[int, ...]:
    _, metadata_dir = resolve_irap_paths(metadata_dir=metadata_dir)
    return get_class_counts(metadata_dir)


def get_bih_class_counts(metadata_dir: str | Path | None = None) -> tuple[int, ...]:
    """Deprecated: use `get_bh_class_counts`."""
    warnings.warn("get_bih_class_counts is deprecated. Use get_bh_class_counts.",
                  DeprecationWarning, stacklevel=2)
    return get_bh_class_counts(metadata_dir)


# Metadata files ###################################################################################

#: The path in `segment_id_to_data_paths_rel.json` of a modality that a segment has no file for.
NO_DATA_PATH: str = "NONE"


@dc.dataclass(frozen=True)
class IRAPMetadata:
    """The content of a dataset metadata directory.

    Attributes:
        metadata_dir: The directory the files were read from.
        vocabulary: From `attribute_metadata.json`.
        splits: Split name -> segment IDs, from `splits.json`.
        segment_id_to_data_paths_rel: Segment ID -> modality -> path relative to the dataset
            directory, or `NO_DATA_PATH`.
        segment_id_to_road_data: Segment ID -> road data, whose `required_attributes` holds the
            iRAP code of each attribute. Unlabeled segments have no entry.
        road_id_to_segment_id_sequence: Road ID -> segment IDs in driving order. Empty if the
            file is absent.

    Files that only some uses need (`unlabeled_segment_id_to_location`, `ncontext_segment_ids`)
    are read, and derived values (`segment_ids_with_image`, `sequence_index`,
    `road_id_to_sequence_geometry`, `segment_coordinates`) computed, on first access. They are
    cached, so that the splits and evaluation sets built from one metadata object share them.
    """

    metadata_dir: Path
    vocabulary: ClassVocabulary
    splits: T.Mapping[str, T.Sequence[str]]
    segment_id_to_data_paths_rel: T.Mapping[str, T.Mapping[str, str]]
    segment_id_to_road_data: T.Mapping[str, T.Mapping[str, T.Any]]
    road_id_to_segment_id_sequence: T.Mapping[str, T.Sequence[str]]

    # `cached_property` writes to the instance `__dict__`, which a frozen dataclass allows.
    @functools.cached_property
    def segment_ids_with_image(self) -> frozenset[str]:
        """The segments with an RGB image: an `rgb` path other than `NO_DATA_PATH`."""
        return frozenset(sid for sid, paths in self.segment_id_to_data_paths_rel.items()
                         if paths.get("rgb", NO_DATA_PATH) != NO_DATA_PATH)

    @functools.cached_property
    def sequence_index(self) -> dict[str, tuple[str, int]]:
        """Segment ID -> (road ID, position in the road sequence), see `index_road_sequences`."""
        return index_road_sequences(self.road_id_to_segment_id_sequence)

    @functools.cached_property
    def ncontext_segment_ids(self) -> set[str]:
        """The N-context subset in the `seg_to_res` subdirectory (see
        `load_ncontext_segment_ids`)."""
        return load_ncontext_segment_ids(self.metadata_dir / MetaFiles.NCONTEXT_SUBDIR,
                                         self.road_id_to_segment_id_sequence)

    @functools.cached_property
    def unlabeled_segment_id_to_location(self) -> dict[str, dict[str, float]]:
        """Segment ID -> `lat` and `lon` in degrees, for the unlabeled segments with a known
        location. Empty if the file is absent."""
        return _load_optional_json(self.metadata_dir / MetaFiles.UNLABELED_SEGMENT_ID_TO_LOCATION)

    @functools.cached_property
    def road_id_to_sequence_geometry(self) -> dict[str, "RoadSequenceGeometry"]:
        """Road ID -> where the segments of its road sequence lie along it
        (`compute_road_sequence_geometry`).

        Raises:
            ValueError: See `compute_road_sequence_geometry`.
        """
        return {road_id: compute_road_sequence_geometry(sequence, self.segment_id_to_road_data)
                for road_id, sequence in self.road_id_to_segment_id_sequence.items()}

    @functools.cached_property
    def segment_coordinates(self) -> dict[str, tuple[float, float]]:
        """Segment ID -> (latitude, longitude) in degrees.

        Known locations come from the road data and `unlabeled_segment_id_to_location`. A segment
        between two located segments of its road sequence is placed by linear interpolation over
        the sequence position, as the segments are evenly spaced (20 m in iRAP-Vietnam). Segments
        before the first or after the last located segment of their sequence are left out.
        """
        coordinates = {}
        for sid, data in self.segment_id_to_road_data.items():
            location = get_segment_location(data)
            coordinates[sid] = (location.latitude_deg, location.longitude_deg)
        for sid, location in self.unlabeled_segment_id_to_location.items():
            coordinates[sid] = (float(location["lat"]), float(location["lon"]))
        for sequence in self.road_id_to_segment_id_sequence.values():
            located = [i for i, sid in enumerate(sequence) if sid in coordinates]
            for start, end in zip(located, located[1:]):
                (lat0, lon0) = coordinates[sequence[start]]
                (lat1, lon1) = coordinates[sequence[end]]
                for i in range(start + 1, end):
                    t = (i - start) / (end - start)
                    coordinates[sequence[i]] = (lat0 + t * (lat1 - lat0), lon0 + t * (lon1 - lon0))
        return coordinates


def load_irap_metadata(metadata_dir: str | Path) -> IRAPMetadata:
    metadata_dir = Path(metadata_dir)
    return IRAPMetadata(
        metadata_dir=metadata_dir,
        vocabulary=load_class_vocabulary(metadata_dir),
        splits=_load_json(metadata_dir / MetaFiles.SPLITS),
        segment_id_to_data_paths_rel=_load_json(metadata_dir / MetaFiles.SEGMENT_ID_TO_DATA_PATHS),
        segment_id_to_road_data=_load_json(metadata_dir / MetaFiles.SEGMENT_ID_TO_ROAD_DATA),
        road_id_to_segment_id_sequence=_load_optional_json(
            metadata_dir / MetaFiles.ROAD_ID_TO_SEGMENT_ID_SEQUENCE),
    )


@dc.dataclass(frozen=True)
class SegmentLocation:
    """Where a segment lies on its road section."""

    section: str
    #: The chainage of the start of the segment along its section. In iRAP-BH, it continues
    #: across the sections of a road sequence.
    distance_m: float
    length_m: float
    latitude_deg: float
    longitude_deg: float


def get_segment_location(road_data: T.Mapping[str, T.Any]) -> SegmentLocation:
    """Read the location from one entry of `segment_id_to_road_data.json`.

    Two layouts exist: the Vietnam one with top-level `section`, `distance_km`, `length_km`,
    `lat` and `lon`, and the BH one with the coding-table fields `Section`, `Distance` and
    `Length` (in km) and `Latitude` and `Longitude` under `metadata`.

    Raises:
        ValueError: If the entry has neither layout.
    """
    if "distance_km" in road_data:
        return SegmentLocation(
            section=str(road_data["section"]),
            distance_m=1000 * float(road_data["distance_km"]),
            length_m=1000 * float(road_data["length_km"]),
            latitude_deg=float(road_data["lat"]), longitude_deg=float(road_data["lon"]))
    if "metadata" in road_data and "Distance" in road_data["metadata"]:
        fields = road_data["metadata"]
        return SegmentLocation(
            section=str(fields["Section"]),
            distance_m=1000 * float(fields["Distance"]),
            length_m=1000 * float(fields["Length"]),
            latitude_deg=float(fields["Latitude"]), longitude_deg=float(fields["Longitude"]))
    raise ValueError(f"Road data without a known location layout. Keys: {sorted(road_data)}.")


#: A gap without coded segments that is longer than this, in metres, splits a road sequence into
#: sequence pieces (`RoadSequenceGeometry`). A shorter gap counts as road.
MAX_GAP_WITHIN_SEQUENCE_PIECE_M = 100.0


@dc.dataclass(frozen=True, eq=False)
class RoadSequenceGeometry:
    """Where the segments of a road sequence lie along it (`compute_road_sequence_geometry`).

    The sequence pieces, the parts of the sequence, are separated by the gaps between
    consecutive segments with road data that are longer than `MAX_GAP_WITHIN_SEQUENCE_PIECE_M`.
    A sequence piece runs from the start of its first segment to the end of its last.

    Attributes:
        starts_m: (L,) float64 start of each segment along the sequence, in its order.
        ends_m: (L,) float64 end of each segment. A segment without road data is a point, whose
            start and end are its position.
        sequence_piece_indices: (L,) int64 non-decreasing index of the sequence piece of each
            segment.
        has_road_data: (L,) bool, True for the segments with road data.
    """

    starts_m: np.ndarray
    ends_m: np.ndarray
    sequence_piece_indices: np.ndarray
    has_road_data: np.ndarray

    @property
    def positions_m(self) -> np.ndarray:
        """(L,) float64 position of the center of each segment."""
        return (self.starts_m + self.ends_m) / 2

    @property
    def num_sequence_pieces(self) -> int:
        return (int(self.sequence_piece_indices[-1]) + 1 if len(self.sequence_piece_indices)
                else 0)

    def get_sequence_piece_extents_m(self) -> tuple[np.ndarray, np.ndarray]:
        """Return the (P,) float64 start and end of each sequence piece."""
        return _compute_group_extents_m(self.sequence_piece_indices, self.starts_m, self.ends_m)

    def get_sequence_piece_positions_m(self) -> tuple[np.ndarray, np.ndarray]:
        """Return the (L,) float64 position of the center of each segment from the start of its
        sequence piece, and the (L,) float64 length of its sequence piece."""
        starts, ends = self.get_sequence_piece_extents_m()
        return (self.positions_m - starts[self.sequence_piece_indices],
                (ends - starts)[self.sequence_piece_indices])

    def compute_span_m(self, segment_indices: T.Iterable[int]) -> float:
        """Return the length of road that segments of the sequence span: the sum over their runs
        of the distance from the start of the first segment of a run to the end of its last.
        A run ends at the end of a sequence piece and before a segment with road data that is not
        among the given ones, e.g. a segment of another split. So the frames without road data
        and the short gaps between the segments of a run count, and the rest of the sequence does
        not.

        Args:
            segment_indices: Indices into the sequence. A repeated index counts once.
        """
        is_given = np.zeros(len(self.starts_m), dtype=bool)
        is_given[np.fromiter(segment_indices, dtype=np.int64)] = True
        is_run_break = ((self.has_road_data & ~is_given)
                        | (np.diff(self.sequence_piece_indices, prepend=-1) != 0))
        run_starts, run_ends = _compute_group_extents_m(
            np.cumsum(is_run_break)[is_given], self.starts_m[is_given], self.ends_m[is_given])
        return float((run_ends - run_starts).sum())


def _compute_group_extents_m(group_keys: np.ndarray, starts_m: np.ndarray,
                             ends_m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the (K,) smallest start and largest end of the segments of each group, in the
    order of the K distinct `group_keys`, one per segment."""
    _, groups = np.unique(group_keys, return_inverse=True)
    num_groups = int(groups.max()) + 1 if groups.size else 0
    starts, ends = np.full(num_groups, np.inf), np.full(num_groups, -np.inf)
    np.minimum.at(starts, groups, starts_m)
    np.maximum.at(ends, groups, ends_m)
    return starts, ends


def compute_road_sequence_geometry(
        segment_ids: T.Sequence[str],
        segment_id_to_road_data: T.Mapping[str, T.Mapping[str, T.Any]]) -> RoadSequenceGeometry:
    """Place the segments of a road sequence along it by the chainage of their road data
    (`get_segment_location`).

    A segment with road data starts at its `distance_m` minus that of the first segment, and is
    `length_m` long. A segment without road data, e.g. an unlabeled frame of iRAP-Vietnam, is a
    point that is interpolated by sequence index between the centers of the segments with road
    data around it, and is in the sequence piece of the one before it, also inside a gap that
    separates sequence pieces. A sequence without road data, e.g. an `unlabeled:*` road of
    iRAP-Vietnam, has all its segments at 0, in one sequence piece of length 0.

    Args:
        segment_ids: The road sequence, in its order.

    Raises:
        ValueError: If the chainage decreases along the sequence, if a sequence with road data
            starts or ends with a segment without, or if the road data of a segment has no
            location.
    """
    num_segments = len(segment_ids)
    located = [i for i, s in enumerate(segment_ids) if s in segment_id_to_road_data]
    if not located:
        zeros = np.zeros(num_segments)
        return RoadSequenceGeometry(zeros, zeros, np.zeros(num_segments, dtype=np.int64),
                                    np.zeros(num_segments, dtype=bool))
    if located[0] != 0 or located[-1] != num_segments - 1:
        raise ValueError(f"The road sequence from {segment_ids[0]!r} to {segment_ids[-1]!r} starts"
                         f" or ends with segments without road data.")
    locations = [get_segment_location(segment_id_to_road_data[segment_ids[i]]) for i in located]
    distances = np.array([location.distance_m for location in locations])
    if (decreasing := np.flatnonzero(np.diff(distances) < 0)).size:
        i = located[decreasing[0]]
        raise ValueError(f"The chainage decreases along the road sequence from"
                         f" {segment_ids[i]!r} to the next segment with road data.")
    located_starts = distances - distances[0]
    located_ends = located_starts + np.array([location.length_m for location in locations])
    starts = np.interp(np.arange(num_segments), located, (located_starts + located_ends) / 2)
    ends = starts.copy()
    starts[located], ends[located] = located_starts, located_ends
    # The tolerance keeps a gap of e.g. 100 m from exceeding the maximum by rounding.
    is_piece_start = (located_starts[1:] - located_ends[:-1]
                      > MAX_GAP_WITHIN_SEQUENCE_PIECE_M * (1 + 1e-9))
    located_pieces = np.concatenate([[0], np.cumsum(is_piece_start)])
    preceding_located = np.searchsorted(located, np.arange(num_segments), side="right") - 1
    has_road_data = np.zeros(num_segments, dtype=bool)
    has_road_data[located] = True
    return RoadSequenceGeometry(starts, ends, located_pieces[preceding_located].astype(np.int64),
                                has_road_data)


def compute_road_span_m(
        road_segments: T.Iterable[tuple[str, int]],
        road_id_to_geometry: T.Mapping[str, RoadSequenceGeometry]) -> float:
    """Return the length of road that segments span (`RoadSequenceGeometry.compute_span_m`),
    summed over their road sequences, so that each sequence counts once.

    Args:
        road_segments: The road ID and the index in its road sequence of each segment, e.g. from
            `IRAPMetadata.sequence_index`. A repeated segment counts once.
        road_id_to_geometry: E.g. `IRAPMetadata.road_id_to_sequence_geometry`.
    """
    road_id_to_indices: dict[str, list[int]] = {}
    for road_id, index in road_segments:
        road_id_to_indices.setdefault(road_id, []).append(index)
    return sum((road_id_to_geometry[road_id].compute_span_m(indices)
                for road_id, indices in road_id_to_indices.items()), 0.0)


# Labels ###########################################################################################

def compute_label_matrix(segment_id_to_labels, segment_ids, num_attributes) -> np.ndarray:
    """Stack the labels of `segment_ids` into an array.

    Args:
        segment_id_to_labels: Segment ID -> one class index per attribute.
        segment_ids: The segments, in row order.
        num_attributes: The number of attributes, for the shape when `segment_ids` is empty.

    Returns:
        `(len(segment_ids), num_attributes)` int64 array, `IGNORE_LABEL_INDEX` where unlabeled.
    """
    return np.array([segment_id_to_labels[sid] for sid in segment_ids],
                    dtype=np.int64).reshape(len(segment_ids), num_attributes)


def compute_num_segments_per_class(class_indices: np.ndarray, num_classes: int) -> np.ndarray:
    """Count the segments of each class of one attribute, excluding `IGNORE_LABEL_INDEX`.

    Args:
        class_indices: (N,) class indices, `IGNORE_LABEL_INDEX` where a segment has no label.
        num_classes: The number of classes of the attribute.

    Returns:
        (num_classes,) int64 array whose element `c` is the number of segments of class `c`.

    Raises:
        ValueError: If a class index is outside `[0, num_classes)` and not the ignore label.
    """
    observed = class_indices[class_indices != IGNORE_LABEL_INDEX]
    if observed.size and (observed.min() < 0 or observed.max() >= num_classes):
        invalid = observed[(observed < 0) | (observed >= num_classes)]
        raise ValueError(f"Class indices outside [0, {num_classes}) and other than the ignore"
                         f" label {IGNORE_LABEL_INDEX}: {sorted(set(invalid.tolist()))}.")
    return np.bincount(observed, minlength=num_classes)


def compute_class_occurrence_counts(
    info,
    segment_ids: T.Sequence[str] | None = None,
) -> dict[str, np.ndarray]:
    """Count, per attribute, the examples of a split that are labeled with each class.

    Args:
        info: Dataset info carrying `segment_ids`, `segment_id_to_labels`, `class_counts`
            and `attr_to_value_to_class_idx`.
        segment_ids: The segments to count, keys of `info.segment_id_to_labels`. None counts
            `info.segment_ids`, the examples of the dataset.

    Returns:
        Attribute -> the counts of `compute_num_segments_per_class`, in vocabulary order.
    """
    labels = compute_label_matrix(
        info.segment_id_to_labels, info.segment_ids if segment_ids is None else segment_ids,
        len(info.class_counts))
    counts = {}
    for attr_index, (attr, num_classes) in enumerate(zip(info.attr_to_value_to_class_idx,
                                                          info.class_counts)):
        try:
            counts[attr] = compute_num_segments_per_class(labels[:, attr_index], num_classes)
        except ValueError as e:
            raise ValueError(f"Attribute {attr!r}: {e}") from e
    return counts


def compute_segment_labels(
    vocabulary: ClassVocabulary,
    segment_id_to_road_data: T.Mapping[str, T.Mapping[str, T.Any]],
    segment_ids: T.Iterable[str],
    allow_missing_attributes: bool,
) -> dict[str, list[int]]:
    """Map the iRAP codes of each segment to class indices in `vocabulary` order.

    A code is missing if the segment has no road data, the attribute has no code, or the code
    is not a class of the attribute (see `to_irap_code`).

    Args:
        allow_missing_attributes: If True, a missing code becomes `IGNORE_LABEL_INDEX`.
            Otherwise a segment with a missing code is left out.

    Returns:
        Segment ID -> one class index per attribute, for the segments that are kept, in the
        order of `segment_ids`.
    """
    attribute_names = vocabulary.attribute_names
    code_to_index = {a: vocabulary.get_irap_code_to_class_index(a) for a in attribute_names}

    def get_labels(road_data) -> list[int] | None:
        codes = road_data.get("required_attributes", {})
        labels = [code_to_index[a].get(to_irap_code(codes.get(a)), IGNORE_LABEL_INDEX)
                  for a in attribute_names]
        return labels if allow_missing_attributes or IGNORE_LABEL_INDEX not in labels else None

    segment_id_to_labels = {sid: get_labels(segment_id_to_road_data.get(sid, {}))
                            for sid in segment_ids}
    return {sid: labels for sid, labels in segment_id_to_labels.items() if labels is not None}


def compute_num_labeled_per_attribute(
    attribute_names: T.Sequence[str],
    segment_id_to_labels: T.Mapping[str, T.Sequence[int]],
    segment_ids: T.Sequence[str],
) -> dict[str, int]:
    """Count the labels other than `IGNORE_LABEL_INDEX` per attribute over `segment_ids`.

    Args:
        attribute_names: All attribute names, in the order of the labels.
    """
    label_matrix = compute_label_matrix(segment_id_to_labels, segment_ids, len(attribute_names))
    num_labeled = (label_matrix != IGNORE_LABEL_INDEX).sum(axis=0)
    return {a: int(n) for a, n in zip(attribute_names, num_labeled)}


# Context and segment selection ####################################################################

def index_road_sequences(
    road_id_to_segment_id_sequence: T.Mapping[str, T.Sequence[str]],
) -> dict[str, tuple[str, int]]:
    """Map each segment ID to (road ID, position in the road sequence).

    A segment can be in several road sequences, e.g. an unlabeled iRAP-Vietnam segment on a
    stretch that two roads cover. It is a context frame in each, but is indexed only in the
    longest (the first of equally long ones), where its context window is the most likely to be
    complete.
    """
    index: dict[str, tuple[str, int]] = {}
    for road_id, sequence in sorted(road_id_to_segment_id_sequence.items(),
                                    key=lambda item: -len(item[1])):
        for i, sid in enumerate(sequence):
            index.setdefault(sid, (road_id, i))
    return index


def get_segment_ids_around(
    road_id_to_segment_id_sequence: T.Mapping[str, T.Sequence[str]],
    sequence_index: T.Mapping[str, tuple[str, int]],
    segment_id: str,
    offsets: T.Iterable[int],
) -> tuple[str | None, ...]:
    """Return the IDs of the segments at `offsets` from `segment_id` in its road sequence (see
    `index_road_sequences`), None at positions outside the sequence.

    Unlike `compute_segment_context_ids`, this does not check that the segments are available.

    Raises:
        KeyError: If `segment_id` is in no road sequence.
    """
    road_id, position = sequence_index[segment_id]
    sequence = road_id_to_segment_id_sequence[road_id]
    return tuple(sequence[i] if 0 <= i < len(sequence) else None
                 for i in (position + offset for offset in offsets))


def compute_segment_context_ids(
    road_id_to_segment_id_sequence: T.Mapping[str, T.Sequence[str]],
    segment_ids: T.Iterable[str],
    context_window: ContextWindow,
    available_segment_ids: T.Container[str],
    *,
    sequence_index: T.Mapping[str, tuple[str, int]] | None = None,
) -> dict[str, tuple[str | None, ...]]:
    """Return the context segment IDs of the segments whose required context positions are
    present.

    A window lies in the road sequence of its segment (see `index_road_sequences`), so it does
    not cross road boundaries. A position is missing if it is outside the sequence or its segment
    is not in `available_segment_ids`, e.g. has no image. A segment is kept if it is in a road
    sequence and no position of `context_window.required_range` is missing, including positions
    that are not frames. `in_split_range` is not checked (see `select_split_segments`).

    Args:
        sequence_index: `index_road_sequences(road_id_to_segment_id_sequence)` if already
            computed, e.g. `IRAPMetadata.sequence_index`.

    Returns:
        Segment ID -> the segment IDs at `context_window.offsets`, None at missing (optional)
        positions, for the kept segments in the order of `segment_ids`.
    """
    if sequence_index is None:
        sequence_index = index_road_sequences(road_id_to_segment_id_sequence)

    def get_available_ids(sid: str, offsets: T.Iterable[int]) -> tuple[str | None, ...]:
        return tuple(i if i is not None and i in available_segment_ids else None
                     for i in get_segment_ids_around(road_id_to_segment_id_sequence,
                                                     sequence_index, sid, offsets))

    def get_context_ids(sid: str) -> tuple[str | None, ...] | None:
        if sid not in sequence_index:
            return None
        if None in get_available_ids(sid, context_window.required_range):
            return None
        return get_available_ids(sid, context_window.offsets)

    segment_id_to_context_ids = {sid: get_context_ids(sid) for sid in segment_ids}
    return {sid: ids for sid, ids in segment_id_to_context_ids.items() if ids is not None}


def load_ncontext_segment_ids(
    seg_to_res_path: T.Union[str, Path],
    road_sequences: T.Union[str, Path, T.Mapping[str, T.Sequence[str]]],
    max_N: int = 10,
    splits: T.Sequence[str] = ("train", "val", "test"),
) -> set[str]:
    """Load the N-context subset: the segments of precomputed split results whose `max_N`
    preceding and `max_N` following segments of their road sequence are in the same split.

    Args:
        seg_to_res_path: Directory of `<split>.pickle` files with `segment_id_to_idx`, the
            segments of each split.
        road_sequences: Road ID -> segment IDs in driving order, or the path of
            `road_id_to_segment_id_sequence.json`.
        max_N: The number of neighbors required on each side.

    Returns:
        The selected segment IDs of all `splits`.
    """
    seg_to_res_path = Path(seg_to_res_path)

    if isinstance(road_sequences, T.Mapping):
        road_id_to_segment_id_sequence = road_sequences
    else:
        road_seq_path = Path(road_sequences)
        if not road_seq_path.exists():
            raise FileNotFoundError(
                f"Road sequence file not found: {road_seq_path}\n"
                f"This file is required for N-context filtering.")
        road_id_to_segment_id_sequence = _load_json(road_seq_path)

    def ncontext_filter_for_split(split_segment_ids: set[str]) -> set[str]:
        """Apply the N-context filter to one split, as `NContextDataset.build_contexts` does."""
        filtered = set()
        for segment_sequence in road_id_to_segment_id_sequence.values():
            n_segments = len(segment_sequence)
            for i in range(max_N, n_segments - max_N):
                current = segment_sequence[i]
                if current not in split_segment_ids:
                    continue
                before = segment_sequence[i - max_N : i]
                after = segment_sequence[i + 1 : i + 1 + max_N]
                if all(seg_id in split_segment_ids for seg_id in list(before) + list(after)):
                    filtered.add(current)
        return filtered

    # Each split is filtered separately, as in the original train_local_rec.py.
    total_from_pickles = 0
    filtered_segment_ids = set()

    for split in splits:
        pickle_path = seg_to_res_path / f"{split}.pickle"
        if not pickle_path.exists():
            raise FileNotFoundError(
                f"Precomputed results file not found: {pickle_path}\n"
                f"This file is required for ncontext_segment_id_subset filtering."
            )

        with open(pickle_path, "rb") as f:
            data = pickle.load(f)

        if "segment_id_to_idx" not in data:
            raise ValueError(
                f"Pickle file {pickle_path} does not contain 'segment_id_to_idx' key. "
                f"Available keys: {list(data.keys())}"
            )

        split_segment_ids = set(data["segment_id_to_idx"].keys())
        total_from_pickles += len(split_segment_ids)
        split_filtered = ncontext_filter_for_split(split_segment_ids)
        filtered_segment_ids.update(split_filtered)

        print(
            f"[load_ncontext_segment_ids] {split}: {len(split_segment_ids)} from pickle, "
            f"{len(split_filtered)} after N-context filter"
        )

    print(
        f"[load_ncontext_segment_ids] Total: {total_from_pickles} from pickles, "
        f"{len(filtered_segment_ids)} after N-context filter (max_N={max_N})"
    )

    return filtered_segment_ids


#: The split whose labels models are trained on.
TRAINING_SPLIT = "train"
_UNLABELED_SPLIT_PREFIX = "unlabeled_"


def is_unlabeled_split(split: str) -> bool:
    """Return whether a split holds unlabeled segments (`unlabeled_train`, ...). They have no road
    data and are not in the N-context subsets."""
    return split.startswith(_UNLABELED_SPLIT_PREFIX)


def get_split_group(split: str) -> tuple[str, str]:
    """Return the labeled and the unlabeled split of the group of `split`, e.g.
    ('val', 'unlabeled_val') for both 'val' and 'unlabeled_val'.

    An unlabeled split holds segments from the same sequences or areas as its labeled split,
    e.g. the iRAP-Vietnam frames between the labeled segments of a road. A release need not have
    both: iRAP-BH has no unlabeled splits, and 'unlabeled_unlocated' has no labeled split.
    """
    labeled_split = split.removeprefix(_UNLABELED_SPLIT_PREFIX)
    return labeled_split, _UNLABELED_SPLIT_PREFIX + labeled_split


def get_split_group_segment_ids(split_to_segment_ids: T.Mapping[str, T.Iterable[str]],
                                split: str) -> set[str]:
    """Return the IDs of the segments in the split group of `split` (see `get_split_group`).

    `split_to_segment_ids` is e.g. `IRAPMetadata.splits`. A split of the group that it lacks
    contributes no segments.
    """
    return {sid for group_split in get_split_group(split)
            for sid in split_to_segment_ids.get(group_split, ())}


@dc.dataclass(frozen=True)
class SplitSelection:
    """The segments of a split that a dataset yields, with their labels and context.

    Attributes:
        vocabulary: The attributes and classes of the labels.
        segment_ids: The selected segments, in `splits.json` order.
        segment_id_to_labels: Labels of the segments of the split that have an image and labels
            (see `compute_split_labels`), before the context-window and N-context filters, so a
            superset of `segment_ids`.
        segment_id_to_context_ids: Context segment IDs of the selected segments, None at
            missing context positions (see `compute_segment_context_ids`).
        attr_to_num_labeled: Attribute -> the number of selected segments labeled for it. It is
            0 for an attribute without labels in the dataset (e.g. the BH-only attributes of
            iRAP-Vietnam), which consumers leave out of evaluation.
    """

    vocabulary: ClassVocabulary
    segment_ids: tuple[str, ...]
    segment_id_to_labels: T.Mapping[str, list[int]]
    segment_id_to_context_ids: T.Mapping[str, tuple[str | None, ...]]
    attr_to_num_labeled: T.Mapping[str, int]


def compute_split_labels(
    metadata: IRAPMetadata,
    split: str,
    *,
    allow_missing_attributes: bool,
    attributes: T.Sequence[str] | None = None,
) -> dict[str, list[int]]:
    """Return the labels (see `compute_segment_labels`) of the segments of `split` that have an
    image (`IRAPMetadata.segment_ids_with_image`).

    Unlabeled splits (`is_unlabeled_split`) have no road data, so their segments are kept with
    all labels `IGNORE_LABEL_INDEX`, whatever `allow_missing_attributes` is.

    Args:
        attributes: The attributes of the labels, in order (see
            `ClassVocabulary.restrict_to_attributes`). None for those of `metadata.vocabulary`.

    Returns:
        Segment ID -> class indices, in `splits.json` order.

    Raises:
        ValueError: If `split` is not in `splits.json`.
        KeyError: If an attribute is not in `metadata.vocabulary`.
    """
    return _compute_split_labels(metadata, _get_label_vocabulary(metadata, attributes), split,
                                 allow_missing_attributes)


def _get_split_segment_ids(metadata: IRAPMetadata, split: str) -> T.Sequence[str]:
    """Return the segments of `split` in `splits.json`.

    Raises:
        ValueError: If `split` is not in `splits.json`.
    """
    if split not in metadata.splits:
        raise ValueError(f"Invalid split {split!r}. Available in splits.json:"
                         f" {', '.join(sorted(metadata.splits))}.")
    return metadata.splits[split]


def _compute_split_labels(metadata: IRAPMetadata, vocabulary: ClassVocabulary, split: str,
                          allow_missing_attributes: bool) -> dict[str, list[int]]:
    return compute_segment_labels(
        vocabulary, metadata.segment_id_to_road_data,
        [sid for sid in _get_split_segment_ids(metadata, split)
         if sid in metadata.segment_ids_with_image],
        allow_missing_attributes or is_unlabeled_split(split))


#: The units of a random subset of the segments of a split (`select_segment_subset`):
#: - 'segment': single segments, so that a subset spans all roads, and its size is separate from
#:   the diversity of the roads.
#: - 'road': whole road sequences.
SubsetUnit = T.Literal["segment", "road"]
SUBSET_UNITS: tuple[str, ...] = T.get_args(SubsetUnit)


def _group_into_subset_units(segment_ids: T.Sequence[str], segment_road_ids: T.Sequence[str],
                             unit: SubsetUnit) -> list[tuple[str, ...]]:
    """Return the units of `select_segment_subset`, sorted, so that their order does not depend on
    the order of the segments."""
    if unit == "segment":
        return [(sid,) for sid in sorted(segment_ids)]
    road_to_segment_ids: dict[str, list[str]] = {}
    for sid, road_id in zip(segment_ids, segment_road_ids, strict=True):
        road_to_segment_ids.setdefault(road_id, []).append(sid)
    return [tuple(sorted(road_to_segment_ids[r])) for r in sorted(road_to_segment_ids)]


def _take_shortest_prefix(ordered_units: T.Iterable[T.Sequence[str]],
                          num_segments: int) -> frozenset[str]:
    """Return the segments of the shortest prefix of `ordered_units` with at least `num_segments`
    segments."""
    selected: list[str] = []
    for unit_segment_ids in ordered_units:
        if len(selected) >= num_segments:
            break
        selected.extend(unit_segment_ids)
    return frozenset(selected)


def select_segment_subset(segment_ids: T.Sequence[str], segment_road_ids: T.Sequence[str],
                          unit: SubsetUnit, num_segments: int, seed: int) -> frozenset[str]:
    """Select a random subset of segments in units of single segments or of whole roads.

    The units are permuted by `seed`, and the shortest prefix of the permutation with at least
    `num_segments` segments is selected: the first `num_segments` segments, or the first roads
    until they hold `num_segments` segments, which they exceed by less than the segments of the
    last selected road. Since the subsets of one seed and unit are prefixes of one order, they are
    nested: a larger `num_segments` selects a superset. The permutation does not depend on the
    order of the segments.

    Args:
        segment_ids: The segments to select from, e.g. of `select_split_subset`.
        segment_road_ids: The road of each segment.
        unit: See `SubsetUnit`.
        num_segments: The number of segments to reach, from 1 to `len(segment_ids)`.
        seed: The seed of the permutation of the units.

    Raises:
        ValueError: For an unknown unit, segments of other numbers than roads, duplicate
            segments, or a `num_segments` outside [1, `len(segment_ids)`].
    """
    if unit not in SUBSET_UNITS:
        raise ValueError(f"The unit of a subset must be one of {SUBSET_UNITS}, got {unit!r}.")
    if len(segment_ids) != len(segment_road_ids):
        raise ValueError(f"{len(segment_ids)} segments, but {len(segment_road_ids)} roads.")
    if len(set(segment_ids)) != len(segment_ids):
        raise ValueError("The segments of a subset selection have duplicates.")
    if not 1 <= num_segments <= len(segment_ids):
        raise ValueError(f"The number of segments of a subset must be from 1 to"
                         f" {len(segment_ids)}, got {num_segments}.")
    units = _group_into_subset_units(segment_ids, segment_road_ids, unit)
    order = np.random.default_rng(seed).permutation(len(units))
    return _take_shortest_prefix((units[i] for i in order), num_segments)


def select_split_subset(metadata: IRAPMetadata, split: str, unit: SubsetUnit, seed: int,
                        fraction: float) -> frozenset[str]:
    """Select a random subset of the labeled segments of a split with `select_segment_subset`,
    e.g. a training split restricted to a fraction of its data.

    The labeled segments are those of the split with road data, an image and a road sequence
    (`IRAPMetadata.sequence_index`), whose road is that of their context windows. So the subset
    depends neither on the attributes nor on the context window of a dataset.

    Args:
        fraction: The fraction of the labeled segments to reach, in (0, 1].

    Returns:
        The IDs of the selected segments, e.g. for `select_split_segments`.

    Raises:
        ValueError: If `split` is not in `splits.json`, `fraction` is not in (0, 1], or see
            `select_segment_subset`.
    """
    split_segment_ids = _get_split_segment_ids(metadata, split)
    if not 0 < fraction <= 1:
        raise ValueError(f"The fraction of a subset must be in (0, 1], got {fraction}.")
    segment_ids = [sid for sid in split_segment_ids
                   if sid in metadata.segment_id_to_road_data
                   and sid in metadata.segment_ids_with_image and sid in metadata.sequence_index]
    # The tolerance keeps e.g. 0.3 * 10 = 3.0000000000000004 from requiring a 4th segment.
    num_segments = max(int(np.ceil(fraction * len(segment_ids) - 1e-9)), 1)
    return select_segment_subset(segment_ids,
                                 [metadata.sequence_index[sid][0] for sid in segment_ids],
                                 unit, num_segments, seed)


def select_split_segments(
    metadata: IRAPMetadata,
    split: str,
    *,
    context_window: ContextWindow,
    allow_missing_attributes: bool,
    attributes: T.Sequence[str] | None = None,
    ncontext_segment_id_subset: T.Container[str] | None = None,
    segment_id_subset: T.Container[str] | None = None,
) -> SplitSelection:
    """Select the segments of `split` that have an image, labels and a complete context window.

    The filters, in order:

    1. The segment has an image and complete labels of `attributes` (`compute_split_labels`).
    2. The positions of `context_window.required_range` have images
       (`compute_segment_context_ids`).
    3. The segments at the positions of `context_window.in_split_range` are in the split group
       (`get_split_group`).
    4. The segment is in `ncontext_segment_id_subset` and in `segment_id_subset`, if given, e.g.
       a subset of `select_split_subset`. Unlike the labeled segments, the context frames are not
       restricted, so the context windows of the kept segments are those of the whole split.

    Raises:
        ValueError: If `split` is not in `splits.json`.
        KeyError: If an attribute is not in `metadata.vocabulary`.
    """
    vocabulary = _get_label_vocabulary(metadata, attributes)
    segment_id_to_labels = _compute_split_labels(metadata, vocabulary, split,
                                                 allow_missing_attributes)
    num_without_sequence = sum(sid not in metadata.sequence_index for sid in segment_id_to_labels)
    if num_without_sequence:
        warnings.warn(f"{num_without_sequence} of the {len(segment_id_to_labels)} segments of"
                      f" split {split!r} that have an image and labels are in no road sequence,"
                      f" so they have no context window and are left out.")
    segment_id_to_context_ids = compute_segment_context_ids(
        metadata.road_id_to_segment_id_sequence, segment_id_to_labels, context_window,
        available_segment_ids=metadata.segment_ids_with_image,
        sequence_index=metadata.sequence_index)
    if context_window.in_split_range:
        split_group_segment_ids = get_split_group_segment_ids(metadata.splits, split)
        segment_id_to_context_ids = {
            sid: ids for sid, ids in segment_id_to_context_ids.items()
            if all(i in split_group_segment_ids for i in get_segment_ids_around(
                metadata.road_id_to_segment_id_sequence, metadata.sequence_index, sid,
                context_window.in_split_range))}
    for subset in (ncontext_segment_id_subset, segment_id_subset):
        if subset is not None:
            segment_id_to_context_ids = {sid: ids for sid, ids in segment_id_to_context_ids.items()
                                         if sid in subset}
    segment_ids = tuple(segment_id_to_context_ids)
    return SplitSelection(
        vocabulary=vocabulary,
        segment_ids=segment_ids,
        segment_id_to_labels=segment_id_to_labels,
        segment_id_to_context_ids=segment_id_to_context_ids,
        attr_to_num_labeled=compute_num_labeled_per_attribute(
            vocabulary.attribute_names, segment_id_to_labels, segment_ids))


def _get_label_vocabulary(metadata: IRAPMetadata,
                          attributes: T.Sequence[str] | None) -> ClassVocabulary:
    return (metadata.vocabulary if attributes is None
            else metadata.vocabulary.restrict_to_attributes(attributes))


def get_preset_vocabulary(metadata: IRAPMetadata, dataset_name: str) -> ClassVocabulary:
    """Return the vocabulary of `metadata` restricted to the attributes of a release
    (`DatasetPreset.attributes`), the vocabulary of the labels that the `*_preset_*` functions
    select.

    Args:
        dataset_name: A key of `DATASET_PRESETS`.

    Raises:
        KeyError: If the metadata lacks an attribute of the release.
    """
    return metadata.vocabulary.restrict_to_attributes(get_dataset_preset(dataset_name).attributes)


def compute_preset_split_labels(
    metadata: IRAPMetadata,
    dataset_name: str,
    split: str,
) -> dict[str, list[int]]:
    """Return the labels of the segments of `split` that have an image, with the attributes and
    `allow_missing_attributes` of a release (see `compute_split_labels`).

    Args:
        dataset_name: A key of `DATASET_PRESETS`.
    """
    preset = get_dataset_preset(dataset_name)
    return compute_split_labels(metadata, split, attributes=preset.attributes,
                                allow_missing_attributes=preset.allow_missing_attributes)


def select_preset_split_segments(
    metadata: IRAPMetadata,
    dataset_name: str,
    split: str,
    context_window: ContextWindow,
) -> SplitSelection:
    """Select the segments of `split` with complete context windows, with the attributes and
    `allow_missing_attributes` of a release (see `select_split_segments`).

    Args:
        dataset_name: A key of `DATASET_PRESETS`.
        context_window: The window of a model.
    """
    preset = get_dataset_preset(dataset_name)
    return select_split_segments(metadata, split, context_window=context_window,
                                 attributes=preset.attributes,
                                 allow_missing_attributes=preset.allow_missing_attributes)


def select_reference_split_segments(
    metadata: IRAPMetadata,
    dataset_name: str,
    split: str,
) -> SplitSelection:
    """Select the segments of `split` with a complete reference context window of a release
    (`DatasetPreset.reference_context_window`).

    Args:
        dataset_name: A key of `DATASET_PRESETS`.
    """
    return select_preset_split_segments(
        metadata, dataset_name, split, get_dataset_preset(dataset_name).reference_context_window)
