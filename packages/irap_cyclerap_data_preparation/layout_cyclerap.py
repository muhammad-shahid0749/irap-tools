"""Standard subdirectory layout under a ``CycleRAP_<release>/`` dataset root.

Mirrors ``irap_vietnam_data_preparation.layout`` in shape, but every generated
metadata file carries the ``_cyclerap`` suffix so a CycleRAP release can sit next
to an iRAP release without either reading the other's files. Nothing here is
shared with the BiH or Vietnam pipeline.

All CycleRAP pipeline scripts take a single positional ``<data_dir>`` argument
(the dataset root) and derive their inputs and outputs from these constants.
"""

from pathlib import Path

RAW_SUBDIR = "_raw"
WORK_SUBDIR = "_work"
IMAGES_SUBDIR = "IMAGES"

# --- inputs, placed in <data_dir>/_raw/ by hand -----------------------------
CODING_TOOL_FILENAME = "CycleRAP_coding_tool.xlsm"
CODING_TABLES_SUBDIR_UNDER_RAW = "coding-tables"
CODING_TABLES_ZIP = "coding-tables.zip"

# --- intermediates, in <data_dir>/_work/ ------------------------------------
ROWS_PARQUET = "rows_cyclerap.parquet"
PARSE_REPORT = "parse_report_cyclerap.json"
BUILD_REPORT = "build_report_cyclerap.json"
UNRESOLVED_REFERENCES = "unresolved_image_references_cyclerap.json"

# --- outputs, directly in <data_dir>/ ---------------------------------------
# These five plus the capture geometry are what `make_cyclerap_data` reads.
ATTRIBUTE_METADATA = "attribute_metadata_cyclerap.json"
SPLITS = "splits_cyclerap.json"
LOCATION_OBSERVATIONS = "location_id_to_observations_cyclerap.json"
LOCATION_ROAD_DATA = "location_id_to_road_data_cyclerap.json"
ROAD_SEQUENCE = "road_id_to_location_id_sequence_cyclerap.json"
CAPTURE_GEOMETRY = "capture_geometry_cyclerap.json"


def raw_dir(data_dir: Path) -> Path:
    return Path(data_dir) / RAW_SUBDIR


def work_dir(data_dir: Path) -> Path:
    return Path(data_dir) / WORK_SUBDIR


def images_dir(data_dir: Path) -> Path:
    return Path(data_dir) / IMAGES_SUBDIR


def metadata_dir(data_dir: Path) -> Path:
    return Path(data_dir)


def coding_tool_path(data_dir: Path) -> Path:
    return raw_dir(data_dir) / CODING_TOOL_FILENAME


def coding_tables_dir(data_dir: Path) -> Path:
    return raw_dir(data_dir) / CODING_TABLES_SUBDIR_UNDER_RAW


def coding_tables_zip_path(data_dir: Path) -> Path:
    return raw_dir(data_dir) / CODING_TABLES_ZIP


def rows_path(data_dir: Path) -> Path:
    return work_dir(data_dir) / ROWS_PARQUET


def parse_report_path(data_dir: Path) -> Path:
    return work_dir(data_dir) / PARSE_REPORT


def build_report_path(data_dir: Path) -> Path:
    return work_dir(data_dir) / BUILD_REPORT


def unresolved_references_path(data_dir: Path) -> Path:
    return work_dir(data_dir) / UNRESOLVED_REFERENCES


def attribute_metadata_path(data_dir: Path) -> Path:
    return metadata_dir(data_dir) / ATTRIBUTE_METADATA


def splits_path(data_dir: Path) -> Path:
    return metadata_dir(data_dir) / SPLITS


def location_observations_path(data_dir: Path) -> Path:
    return metadata_dir(data_dir) / LOCATION_OBSERVATIONS


def location_road_data_path(data_dir: Path) -> Path:
    return metadata_dir(data_dir) / LOCATION_ROAD_DATA


def road_sequence_path(data_dir: Path) -> Path:
    return metadata_dir(data_dir) / ROAD_SEQUENCE


def capture_geometry_path(data_dir: Path) -> Path:
    return metadata_dir(data_dir) / CAPTURE_GEOMETRY
