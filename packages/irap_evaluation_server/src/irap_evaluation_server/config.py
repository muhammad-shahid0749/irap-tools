"""The server configuration, read from a TOML file.

Example::

    data_dir = "/srv/irap_eval"   # the archive
    host = "0.0.0.0"              # optional, default 127.0.0.1
    port = 8600                   # optional
    is_served_over_https = true   # optional, default false
    downloads_dir = "/downloads"  # optional, the dataset downloads (`download_builds`)

    [datasets.iRAP-Vietnam-2026-11-26]   # a key of irap_data.DATASET_PRESETS
    dataset_dir = "/data/iRAP-Vietnam-2026-11-26"
    private_splits = ["test", "unlabeled_test"]   # optional, the default

    [datasets.iRAP-Vietnam-2026-11-26.download]   # optional, offers the dataset for download
    levels = ["standard", "full"]                 # optional, the default

    [datasets.iRAP-BH]
    dataset_dir = "/data/iRAP-BH"

    [datasets.iRAP-BH.download]
    levels = ["full"]
"""

import dataclasses as dc
import tomllib
import typing as T
from pathlib import Path

from irap_data.metadata import DATASET_PRESETS

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8600
DEFAULT_IS_SERVED_OVER_HTTPS = False
#: The private splits of a dataset without `private_splits`. Those that the dataset does not have
#: are left out, e.g. 'unlabeled_test' of iRAP-BH (`datasets.resolve_private_splits`).
DEFAULT_PRIVATE_SPLITS = ("test", "unlabeled_test")

DownloadLevel = T.Literal["standard", "full"]
#: 'standard' is the public splits, and 'full' all splits. 'full' includes 'standard'.
DOWNLOAD_LEVELS: tuple[DownloadLevel, ...] = T.get_args(DownloadLevel)


def check_download_levels(levels: T.Sequence[str]) -> tuple[DownloadLevel, ...]:
    """Return the levels at which a dataset is offered, all of `DOWNLOAD_LEVELS` or only 'full'.

    Raises:
        ValueError: For other levels.
    """
    if tuple(levels) not in (DOWNLOAD_LEVELS, ("full",)):
        raise ValueError(f"Expected the download levels {list(DOWNLOAD_LEVELS)} or ['full'], got"
                         f" {list(levels)}.")
    return T.cast(tuple[DownloadLevel, ...], tuple(levels))


def includes_level(granted: DownloadLevel | None, required: DownloadLevel) -> bool:
    """Return whether a granted level, or None for none, includes a level: 'full' includes
    'standard'."""
    return granted is not None and DOWNLOAD_LEVELS.index(granted) >= DOWNLOAD_LEVELS.index(required)


@dc.dataclass(frozen=True)
class DatasetConfig:
    """A dataset that the server scores submissions on.

    Attributes:
        dataset_dir: The dataset directory, with the metadata files (see
            `irap_data.load_irap_metadata`) and the images, whose paths in the metadata are
            relative to it (`segment_id_to_data_paths_rel.json`).
        private_splits: The splits whose labels and images are kept unseen, e.g. test, or None
            for `DEFAULT_PRIVATE_SPLITS`. All splits are scored (see
            `datasets.DatasetContext.is_private_split`).
        download_levels: The levels at which the dataset is offered for download, always with
            'full', or () if it is not offered. iRAP-BH has only 'full', since its roads cross
            the split boundaries.
    """

    dataset_dir: Path
    private_splits: tuple[str, ...] | None = None
    download_levels: tuple[DownloadLevel, ...] = ()


@dc.dataclass(frozen=True)
class ServerConfig:
    """The configuration of a server instance.

    Attributes:
        data_dir: The directory of the archive (see `archive.ModelArchive`).
        datasets: Dataset name, a key of `irap_data.DATASET_PRESETS` and the `dataset` of the
            prediction headers -> its configuration.
        is_served_over_https: Whether users open the app over HTTPS, e.g. through a reverse
            proxy. Then the browser sends the session cookie, which identifies a signed-in
            account, only over HTTPS.
        downloads_dir: The directory of the dataset downloads (`download_builds`), or None
            without downloads.
    """

    data_dir: Path
    datasets: T.Mapping[str, DatasetConfig]
    host: str = DEFAULT_HOST
    port: int = DEFAULT_PORT
    is_served_over_https: bool = DEFAULT_IS_SERVED_OVER_HTTPS
    downloads_dir: Path | None = None


def _check_keys(table: T.Mapping[str, T.Any], required: set[str], optional: set[str],
                where: str) -> None:
    if missing := required - table.keys():
        raise ValueError(f"{where}: missing {sorted(missing)}.")
    if unknown := table.keys() - required - optional:
        raise ValueError(f"{where}: unknown {sorted(unknown)}.")


def _check_type(value: T.Any, expected_type: type, where: str) -> None:
    # bool is an int subclass, but `port = true` is a mistake.
    if not isinstance(value, expected_type) or (expected_type is int and isinstance(value, bool)):
        raise ValueError(f"{where}: expected {expected_type.__name__}, got {value!r}.")


def _to_strings(value: T.Any, where: str) -> tuple[str, ...]:
    _check_type(value, list, where)
    for item in value:
        _check_type(item, str, where)
    return tuple(value)


def _to_download_levels(table: T.Any, where: str) -> tuple[DownloadLevel, ...]:
    _check_type(table, dict, where)
    _check_keys(table, set(), {"levels"}, where)
    levels = _to_strings(table.get("levels", list(DOWNLOAD_LEVELS)), f"{where}.levels")
    try:
        return check_download_levels(levels)
    except ValueError as e:
        raise ValueError(f"{where}.levels: {e}") from None


def _to_dataset_config(table: T.Any, base_dir: Path, where: str) -> DatasetConfig:
    _check_type(table, dict, where)
    _check_keys(table, {"dataset_dir"}, {"private_splits", "download"}, where)
    _check_type(table["dataset_dir"], str, f"{where}.dataset_dir")
    splits = table.get("private_splits")
    return DatasetConfig(
        dataset_dir=base_dir / table["dataset_dir"],
        private_splits=None if splits is None else _to_strings(splits, f"{where}.private_splits"),
        download_levels=(_to_download_levels(table["download"], f"{where}.download")
                         if "download" in table else ()))


def load_server_config(path: str | Path) -> ServerConfig:
    """Read and check a configuration file (see the module docstring).

    Relative paths are relative to the directory of the file. The private splits are checked
    against the metadata when it is loaded (`datasets.load_dataset_contexts`).

    Raises:
        ValueError: If the file is not valid TOML, a key is missing or unknown, a value has the
            wrong type, there are no datasets, a dataset is not a key of
            `irap_data.DATASET_PRESETS`, or a dataset is offered without `downloads_dir`.
    """
    path = Path(path)
    with path.open("rb") as file:
        table = tomllib.load(file)
    base_dir = path.parent.resolve()
    _check_keys(table, {"data_dir", "datasets"},
                {"host", "port", "is_served_over_https", "downloads_dir"}, str(path))
    _check_type(table["data_dir"], str, f"{path}: data_dir")
    if (downloads_dir := table.get("downloads_dir")) is not None:
        _check_type(downloads_dir, str, f"{path}: downloads_dir")
    _check_type(table.get("host", DEFAULT_HOST), str, f"{path}: host")
    _check_type(table.get("port", DEFAULT_PORT), int, f"{path}: port")
    _check_type(table.get("is_served_over_https", DEFAULT_IS_SERVED_OVER_HTTPS), bool,
                f"{path}: is_served_over_https")
    _check_type(table["datasets"], dict, f"{path}: datasets")
    if not table["datasets"]:
        raise ValueError(f"{path}: no datasets.")
    if unknown := table["datasets"].keys() - DATASET_PRESETS.keys():
        raise ValueError(f"{path}: unknown datasets {sorted(unknown)}."
                         f" Choose from {sorted(DATASET_PRESETS)}.")
    datasets = {name: _to_dataset_config(t, base_dir, f"{path}: datasets.{name}")
                for name, t in table["datasets"].items()}
    if downloads_dir is None and (
            offered := [name for name, d in datasets.items() if d.download_levels]):
        raise ValueError(f"{path}: the datasets {offered} are offered for download, but there is"
                         f" no downloads_dir.")
    return ServerConfig(
        data_dir=base_dir / table["data_dir"],
        datasets=datasets,
        host=table.get("host", DEFAULT_HOST), port=table.get("port", DEFAULT_PORT),
        is_served_over_https=table.get("is_served_over_https", DEFAULT_IS_SERVED_OVER_HTTPS),
        downloads_dir=None if downloads_dir is None else base_dir / downloads_dir)
