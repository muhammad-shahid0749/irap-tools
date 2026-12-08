"""The builds of the dataset downloads that are served, and the checks of a download request,
which Caddy asks the app for before it serves a file (`forward_auth`, see the README).

A build is served only if its manifest matches the server: the dataset is offered, and the
build was made with the configured private splits and levels from the metadata files of the
dataset directory. So a change of the configuration or of the metadata stops a build from being
served until it is built again.
"""

import re
import typing as T
from pathlib import Path

from .config import DownloadLevel, includes_level
from .datasets import DatasetContext
from .download_builds import (
    MANIFEST_FILE_NAME,
    DownloadFile,
    DownloadManifest,
    compute_metadata_sha256,
    read_download_manifest,
)

#: The URL path of the files of a dataset, `/downloads/<dataset>/<file>`, which equals their
#: path under the parent of the downloads directory, so that Caddy serves them without a rewrite.
DOWNLOADS_URL_PREFIX = "/downloads"
#: A dataset or file name in a download URL. Nothing in the URL is decoded, so a '%', '/', '..'
#: or '\' cannot make Caddy, which decodes and cleans the path, serve another file than the one
#: that was checked.
_NAME_PATTERN = r"[A-Za-z0-9][A-Za-z0-9._-]*"
_DOWNLOAD_URI_PATTERN = re.compile(
    rf"{re.escape(DOWNLOADS_URL_PREFIX)}/(?P<dataset>{_NAME_PATTERN})/(?P<file>{_NAME_PATTERN})")
_SAFE_METHODS = frozenset({"GET", "HEAD"})


class DownloadRefusal(Exception):
    """Why a download request is refused, with the HTTP status of the answer."""

    def __init__(self, status_code: int, message: str):
        super().__init__(message)
        self.status_code = status_code


def parse_download_uri(uri: str) -> tuple[str, str] | None:
    """Return the dataset and the file name of the raw request URI of a download, or None if it
    is not `/downloads/<dataset>/<file>` with plain names and without a query."""
    match = _DOWNLOAD_URI_PATTERN.fullmatch(uri)
    return None if match is None else (match["dataset"], match["file"])


def _load_build(build_dir: Path, context: DatasetContext) -> DownloadManifest | str:
    """Return the manifest of the build of an offered dataset if the build matches the server,
    otherwise why it is not served."""
    if not (build_dir / MANIFEST_FILE_NAME).is_file():
        return "It is not built yet."
    try:
        manifest = read_download_manifest(build_dir)
    except (OSError, ValueError):  # Also a malformed manifest (`DownloadManifest.from_json_dict`).
        return "Its manifest cannot be read."
    if (manifest.dataset != context.name
            or frozenset(manifest.private_splits) != frozenset(context.private_splits)
            or manifest.levels != context.config.download_levels
            or manifest.metadata_sha256 != compute_metadata_sha256(context.config.dataset_dir)):
        return "Its build is out of date: it was made from other metadata or with another"\
               " configuration."
    return manifest


class DownloadCatalog:
    """The builds of the offered datasets in the downloads directory, as they are when the server
    starts. A new build is served after a restart of the server."""

    def __init__(self, downloads_dir: Path, dataset_contexts: T.Mapping[str, DatasetContext]):
        """Read the manifests of the builds of the offered datasets, and check them against the
        configuration and the metadata files."""
        self.downloads_dir = downloads_dir
        #: Offered dataset -> the manifest of its build, or why the build is not served.
        self._builds = {name: _load_build(downloads_dir / name, context)
                        for name, context in dataset_contexts.items()
                        if context.config.download_levels}

    @property
    def offered_datasets(self) -> tuple[str, ...]:
        return tuple(self._builds)

    def get_manifest(self, dataset: str) -> DownloadManifest | None:
        """Return the manifest of the build of an offered dataset, or None if the dataset is not
        offered or the build is not served (`describe_problem`)."""
        build = self._builds.get(dataset)
        return build if isinstance(build, DownloadManifest) else None

    def describe_problem(self, dataset: str) -> str | None:
        """Return why the build of a dataset is not served, or None if it is."""
        build = self._builds.get(dataset, "It is not offered for download.")
        return build if isinstance(build, str) else None

    def check_request(self, method: str, uri: str) -> tuple[str, DownloadFile]:
        """Return the dataset and the file of a download request, before its account is checked
        (`check_level`).

        Args:
            method, uri: Of the request to Caddy: the method and the raw URI, with the query.

        Raises:
            DownloadRefusal: If the method is not GET or HEAD (403), or the URI is not that of a
                file of a served build (404).
        """
        if method not in _SAFE_METHODS:
            raise DownloadRefusal(403, f"The method {method!r} is not allowed.")
        if (parsed := parse_download_uri(uri)) is None:
            raise DownloadRefusal(404, "Not a download.")
        dataset, file_name = parsed
        manifest = self.get_manifest(dataset)
        file = None if manifest is None else next(
            (f for f in manifest.files if f.name == file_name), None)
        if file is None:
            raise DownloadRefusal(404, f"The dataset {dataset!r} has no download {file_name!r}.")
        return dataset, file


def check_level(level: DownloadLevel | None, file: DownloadFile) -> None:
    """Check that a level of a dataset, or None for none, includes a file of it.

    Raises:
        DownloadRefusal: If it does not (403).
    """
    if not any(includes_level(level, file_level) for file_level in file.levels):
        raise DownloadRefusal(403, f"Your account cannot download {file.name}. An admin can"
                                   f" grant it.")
