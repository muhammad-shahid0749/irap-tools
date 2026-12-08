from pathlib import Path

import pytest

from irap_data.metadata import load_irap_metadata
from irap_evaluation.evaluation_sets import get_full_set, get_reference_set

from synthetic_vietnam import (DATASET, SPLIT, make_predictions, use_synthetic_preset,
                               write_metadata_dir)


@pytest.fixture(autouse=True)
def synthetic_preset(monkeypatch):
    use_synthetic_preset(monkeypatch)


@pytest.fixture
def metadata_dir(tmp_path: Path) -> Path:
    return write_metadata_dir(tmp_path / "IRAP_Vietnam")


@pytest.fixture
def metadata(metadata_dir):
    return load_irap_metadata(metadata_dir)


@pytest.fixture
def reference_set(metadata):
    return get_reference_set(metadata, DATASET, SPLIT)


@pytest.fixture
def full_set(metadata):
    return get_full_set(metadata, DATASET, SPLIT)


@pytest.fixture
def predictions(metadata):
    """Make predictions of model 'm' for every segment of the split."""
    return make_predictions(metadata.vocabulary, list(metadata.splits[SPLIT]), name="m", seed=0)
