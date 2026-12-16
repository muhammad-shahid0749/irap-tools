"""Tests of `irap_data.reports.statistics`."""

import dataclasses as dc
import json

import pytest

from irap_data.metadata import MetaFiles, load_irap_metadata
from irap_data.reports.statistics import compute_dataset_statistics, compute_road_length_m


def test_road_length_is_the_span_of_the_segments(metadata):
    # S1..S3 span 20..80 m of r0. "X" is in no road sequence and has no road data, and a
    # repeated segment counts once.
    assert compute_road_length_m(["S1", "S3", "S2", "S3", "X"], metadata) == pytest.approx(60)
    # S1..S4 between S0 and S5 are not selected, so S0 and S5 count 20 m each. T0, in no road
    # sequence here, is a sequence of its own of 20 m.
    road_id_to_segment_id_sequence = {"r0": metadata.road_id_to_segment_id_sequence["r0"]}
    alone = dc.replace(metadata, road_id_to_segment_id_sequence=road_id_to_segment_id_sequence)
    assert compute_road_length_m(["S0", "S5", "T0"], alone) == pytest.approx(60)


@pytest.mark.usefixtures("presets_with_fixture_attributes")
def test_statistics_count_the_segments_that_a_dataset_of_an_unlabeled_split_yields(
        metadata_dir):
    (metadata_dir / MetaFiles.SPLITS).write_text(json.dumps(
        {"val": ["S0", "S1", "S2", "S4", "S5", "T1"], "unlabeled_val": ["T0"]}), encoding="utf-8")
    statistics = compute_dataset_statistics(load_irap_metadata(metadata_dir),
                                            "iRAP-Vietnam-2026-11-26",
                                            model_context_offsets=(0,))
    unlabeled = statistics.splits[1]
    assert unlabeled.selections == {}
    # T0 is the first segment of r1, so only the model window (0,) is complete.
    assert unlabeled.num_selected == {"with_context": 0, "model": 1}
