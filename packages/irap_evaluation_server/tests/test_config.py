from pathlib import Path

import pytest

from irap_evaluation_server.config import DEFAULT_HOST, DEFAULT_PORT, load_server_config


def write_config(config_dir: Path, text: str) -> Path:
    config_dir.mkdir(exist_ok=True)
    path = config_dir / "server.toml"
    path.write_text(text, encoding="utf-8")
    return path


VALID_CONFIG = """
data_dir = "data"

[datasets.iRAP-Vietnam-2026-11-26]
dataset_dir = "IRAP_Vietnam"
private_splits = ["val", "unlabeled_val"]

[datasets.iRAP-BH]
dataset_dir = "{bh_dataset_dir}"
"""


def test_load_server_config(tmp_path):
    bh_dataset_dir = tmp_path.resolve() / "elsewhere" / "IRAP_BIH"
    config = load_server_config(write_config(
        tmp_path / "config", VALID_CONFIG.replace("{bh_dataset_dir}", bh_dataset_dir.as_posix())))
    base_dir = (tmp_path / "config").resolve()
    assert config.data_dir == base_dir / "data"
    assert (config.host, config.port) == (DEFAULT_HOST, DEFAULT_PORT)
    assert list(config.datasets) == ["iRAP-Vietnam-2026-11-26", "iRAP-BH"]
    vietnam, bh = config.datasets.values()
    assert vietnam.dataset_dir == base_dir / "IRAP_Vietnam"
    assert vietnam.private_splits == ("val", "unlabeled_val")
    assert bh.dataset_dir == bh_dataset_dir  # An absolute path is kept.
    assert bh.private_splits is None  # The default.
    assert config.downloads_dir is None
    assert vietnam.download_levels == bh.download_levels == ()  # Not offered.


def test_load_server_config_downloads(tmp_path):
    config = load_server_config(write_config(tmp_path, 'downloads_dir = "downloads"\n'
                                             + DOWNLOAD_CONFIG))
    assert config.downloads_dir == tmp_path.resolve() / "downloads"
    vietnam, bh = config.datasets.values()
    assert vietnam.download_levels == ("standard", "full")
    assert bh.download_levels == ("full",)


# The last table of VALID_CONFIG is that of iRAP-BH.
DOWNLOAD_CONFIG = VALID_CONFIG.replace(
    'dataset_dir = "IRAP_Vietnam"',
    'dataset_dir = "IRAP_Vietnam"\ndownload_levels = ["standard", "full"]'
) + 'download_levels = ["full"]\n'


def test_load_server_config_host_and_port(tmp_path):
    config = load_server_config(write_config(
        tmp_path, 'host = "0.0.0.0"\nport = 9000\nis_served_over_https = true\n' + VALID_CONFIG))
    assert (config.host, config.port, config.is_served_over_https) == ("0.0.0.0", 9000, True)


@pytest.mark.parametrize("text, message", [
    (VALID_CONFIG.replace('data_dir = "data"', ""), "missing ['data_dir']"),
    ("colour = 1\n" + VALID_CONFIG, "unknown ['colour']"),
    ("port = true\n" + VALID_CONFIG, "expected int"),
    ('port = "80"\n' + VALID_CONFIG, "expected int"),
    ("is_served_over_https = 1\n" + VALID_CONFIG, "expected bool"),
    (VALID_CONFIG.replace("[datasets.iRAP-BH]", "[datasets.bh]"), "unknown datasets"),
    (VALID_CONFIG.replace('dataset_dir = "IRAP_Vietnam"', 'images_dir = "IRAP_Vietnam"'),
     "missing ['dataset_dir']"),
    (VALID_CONFIG + 'metadata_dir = "m"\n', "unknown ['metadata_dir']"),
    (VALID_CONFIG + 'analysis_splits = ["train", "val"]\n', "unknown ['analysis_splits']"),
    (VALID_CONFIG.replace('private_splits = ["val", "unlabeled_val"]', 'private_splits = "val"'),
     "expected list"),
    (VALID_CONFIG.replace('private_splits = ["val", "unlabeled_val"]', 'private_splits = [1]'),
     "expected str"),
    ('data_dir = "data"\ndatasets = {}\n', "no datasets"),
    ("downloads_dir = 1\n" + VALID_CONFIG, "expected str"),
    (DOWNLOAD_CONFIG.replace('["full"]', '["standard"]'),
     "Expected the download levels ['standard', 'full'] or ['full']"),
    (VALID_CONFIG + "download_levels = true\n", "expected list"),
    (VALID_CONFIG + "\n[datasets.iRAP-BH.download]\n", "unknown ['download']"),
    (DOWNLOAD_CONFIG, "no downloads_dir"),
])
def test_load_server_config_refuses(tmp_path, text, message):
    with pytest.raises(ValueError, match=message.replace("[", r"\[").replace("]", r"\]")):
        load_server_config(write_config(tmp_path, text))
