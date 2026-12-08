import dataclasses as dc

import pytest
from download_helpers import (
    build_test_download,
    read_json,
    write_download_source_dir,
    write_json,
)
from irap_data.metadata import MetaFiles
from synthetic_vietnam import DATASET

from irap_evaluation_server.config import DatasetConfig
from irap_evaluation_server.datasets import load_dataset_contexts
from irap_evaluation_server.download_builds import MANIFEST_FILE_NAME
from irap_evaluation_server.download_catalog import (
    DownloadCatalog,
    DownloadRefusal,
    check_level,
    parse_download_uri,
)


@pytest.fixture
def source_dir(tmp_path):
    return write_download_source_dir(tmp_path)


@pytest.fixture
def downloads_dir(tmp_path):
    return tmp_path / "downloads"


def _make_contexts(source_dir, levels=("standard", "full")):
    return load_dataset_contexts({DATASET: DatasetConfig(dataset_dir=source_dir,
                                                         download_levels=levels)})


@pytest.mark.parametrize("uri, expected", [
    (f"/downloads/{DATASET}/metadata-full.tar", (DATASET, "metadata-full.tar")),
    (f"/downloads/{DATASET}/SHA256SUMS-standard", (DATASET, "SHA256SUMS-standard")),
    (f"/downloads/{DATASET}/metadata-full.tar?x=1", None),
    (f"/downloads/{DATASET}/..%2Fmetadata-full.tar", None),
    (f"/downloads/{DATASET}/%2E%2E", None),
    (f"/downloads/{DATASET}/../{DATASET}/metadata-full.tar", None),
    (f"/downloads/{DATASET}//metadata-full.tar", None),
    (f"/downloads/{DATASET}/a\\b", None),
    (f"/downloads/{DATASET}/.building", None),
    (f"/downloads/{DATASET}", None),
    (f"/downloads/{DATASET}/x/metadata-full.tar", None),
    (f"/DOWNLOADS/{DATASET}/metadata-full.tar", None),
    (f"/api/downloads/{DATASET}/metadata-full.tar", None),
])
def test_parse_download_uri(uri, expected):
    assert parse_download_uri(uri) == expected


def test_check_request(source_dir, downloads_dir):
    contexts = _make_contexts(source_dir)
    catalog = DownloadCatalog(downloads_dir, contexts)
    assert catalog.offered_datasets == (DATASET,)
    assert catalog.describe_problem(DATASET) == "It is not built yet."
    uri = f"/downloads/{DATASET}/frames-test-001-of-001.tar"
    with pytest.raises(DownloadRefusal) as refusal:
        catalog.check_request("GET", uri)
    assert refusal.value.status_code == 404

    build_test_download(source_dir, downloads_dir)
    assert catalog.get_manifest(DATASET) is None  # Until the server restarts.
    catalog = DownloadCatalog(downloads_dir, contexts)
    assert catalog.describe_problem(DATASET) is None
    dataset, file = catalog.check_request("GET", uri)
    assert (dataset, file.name, file.levels) == (DATASET, "frames-test-001-of-001.tar", ("full",))
    assert catalog.check_request("HEAD", uri)[1] == file
    for method, refused_uri, status_code in [
            ("POST", uri, 403), ("GET", f"/downloads/{DATASET}/{MANIFEST_FILE_NAME}", 404),
            ("GET", f"/downloads/{DATASET}/frames-x-001-of-001.tar", 404),
            ("GET", "/downloads/iRAP-BH/metadata-full.tar", 404)]:
        with pytest.raises(DownloadRefusal) as refusal:
            catalog.check_request(method, refused_uri)
        assert refusal.value.status_code == status_code


def test_check_level(source_dir, downloads_dir):
    manifest = build_test_download(source_dir, downloads_dir)
    name_to_file = {f.name: f for f in manifest.files}
    check_level("standard", name_to_file["frames-val-001-of-001.tar"])
    check_level("full", name_to_file["frames-test-001-of-001.tar"])
    check_level("full", name_to_file["metadata-standard.tar"])
    for level, name in [("standard", "frames-test-001-of-001.tar"),
                        ("standard", "metadata-full.tar"), (None, "frames-val-001-of-001.tar")]:
        with pytest.raises(DownloadRefusal) as refusal:
            check_level(level, name_to_file[name])
        assert refusal.value.status_code == 403


@pytest.mark.parametrize("change", [
    # Another configuration: other private splits, or other levels.
    lambda contexts: {DATASET: dc.replace(contexts[DATASET], private_splits=("unlabeled_test",
                                                                             "test", "val"))},
    lambda contexts: {DATASET: dc.replace(
        contexts[DATASET], config=dc.replace(contexts[DATASET].config,
                                             download_levels=("full",)))},
])
def test_a_build_of_another_configuration_is_not_served(source_dir, downloads_dir, change):
    build_test_download(source_dir, downloads_dir)
    catalog = DownloadCatalog(downloads_dir, change(_make_contexts(source_dir)))
    assert catalog.get_manifest(DATASET) is None
    assert "out of date" in catalog.describe_problem(DATASET)


def test_a_build_of_other_metadata_is_not_served_until_it_is_built_again(source_dir,
                                                                         downloads_dir):
    build_test_download(source_dir, downloads_dir)
    splits_path = source_dir / MetaFiles.SPLITS
    splits_path.write_text(splits_path.read_text(encoding="utf-8") + " ", encoding="utf-8")
    contexts = _make_contexts(source_dir)
    assert DownloadCatalog(downloads_dir, contexts).get_manifest(DATASET) is None
    manifest = build_test_download(source_dir, downloads_dir)
    assert DownloadCatalog(downloads_dir, contexts).get_manifest(DATASET) == manifest


@pytest.mark.parametrize("change", [
    lambda m: m.update(levels="full"),
    lambda m: m.update(levels=["partial"]),
    lambda m: m["files"][0].update(levels=["partial"]),
    lambda m: m["files"][0].update(size="1"),
    lambda m: m["files"][0].pop("sha256"),
    lambda m: m.update(metadata_sha256=[]),
    lambda m: m.update(format_version=2),
])
def test_a_malformed_manifest_is_not_served(source_dir, downloads_dir, change):
    build_test_download(source_dir, downloads_dir)
    manifest_path = downloads_dir / DATASET / MANIFEST_FILE_NAME
    manifest = read_json(manifest_path)
    change(manifest)
    write_json(manifest_path, manifest)
    catalog = DownloadCatalog(downloads_dir, _make_contexts(source_dir))
    assert catalog.get_manifest(DATASET) is None
    assert catalog.describe_problem(DATASET) == "Its manifest cannot be read."


def test_a_dataset_that_is_not_offered_is_not_served(source_dir, downloads_dir):
    build_test_download(source_dir, downloads_dir)
    catalog = DownloadCatalog(downloads_dir, _make_contexts(source_dir, levels=()))
    assert catalog.offered_datasets == ()
    assert catalog.get_manifest(DATASET) is None
    assert catalog.describe_problem(DATASET) == "It is not offered for download."
