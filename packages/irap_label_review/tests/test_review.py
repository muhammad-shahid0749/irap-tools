"""Tests of the review store and the API on a tiny synthetic dataset (one straight session)."""

import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from irap_label_review.server import make_app
from irap_label_review.store import ReviewConfig, ReviewStore
from irap_lidar_data_preparation import metadata as md
from irap_lidar_data_preparation import pseudo_labels

SESSION = "1_2__0_000__0_050__Up"
ATTRIBUTES = {"Number of lanes": {"One": "1", "Two": "2"}, "Sidewalk - passenger-side": {"None": "1", "Yes": "3"}}


def _write(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


@pytest.fixture
def dataset(tmp_path):
    meta, data = tmp_path / "META", tmp_path / "DATA"
    _write(meta / md.ATTRIBUTE_METADATA, dict(attribute_to_idx={a: i for i, a in enumerate(ATTRIBUTES)},
                                              attribute_value_to_irap_number=ATTRIBUTES))
    _write(meta / md.DATASET_INFO, dict(name="TEST", traffic_side="left", view=dict(mirror=True)))
    stations = np.arange(0.0, 51.0, 1.0)
    xyz = np.stack([stations, np.zeros_like(stations), np.full_like(stations, 12.49)], axis=1)
    _write(meta / md.TRAJECTORIES, {SESSION: dict(edge_id="1_2", direction="Up", xyz=xyz.tolist(),
                                                  heading_deg=[90.0] * len(stations))})
    ids = [f"{SESSION}__{k:04d}" for k in range(5)]
    _write(meta / md.SEQUENCES, {SESSION: ids})
    _write(meta / md.ROAD_DATA, {sid: dict(section=SESSION, edge_id="1_2", distance_km=k / 100, station_m=[10 * k, 10 * k + 10],
                                           lat=-32.9, lon=151.7, required_attributes={}) for k, sid in enumerate(ids)})
    _write(meta / md.DATA_PATHS, {sid: dict(rgb=f"views/{SESSION}/{sid}.jpg", lidar=f"lidar/{SESSION}/{sid}.npz")
                                  for sid in ids})
    pseudo_labels.write_label_source(data / "label_sources" / "teacher.json", {ids[0]: {"Number of lanes": (2, 0.7)}})
    return meta, data, ids


def test_store_saves_verified_labels_and_distances(dataset):
    meta, data, ids = dataset
    store = ReviewStore(ReviewConfig(data, meta, source_names=("teacher",), reviewer="tester"))
    segment = store.get_segment(ids[0])
    assert segment["labels"]["Number of lanes"]["sources"] == {"teacher": [2, 0.7]}
    assert segment["next_id"] == ids[1] and segment["previous_id"] is None

    assert store.save_labels(ids[0], {"Number of lanes": 2, "Sidewalk - passenger-side": 3}) == {
        "Number of lanes": 2, "Sidewalk - passenger-side": 3}
    with pytest.raises(ValueError):
        store.save_labels(ids[0], {"Number of lanes": 7})
    reread = pseudo_labels.load_label_source(data / "label_sources" / "verified.json")
    assert reread[ids[0]]["Number of lanes"] == (2, 1.0)

    # A lateral distance across the road: 3.5 m between two points on the ground.
    record = store.save_distance(ids[0], "travel_lane_width_m", [[5.0, 0.0, 10.0], [5.0, 3.5, 10.0]])
    assert record["value_m"] == pytest.approx(3.5, abs=1e-3)
    assert json.loads((data / "review" / "verified_distances.json").read_text())[ids[0]]["travel_lane_width_m"]
    store.delete_distance(ids[0], "travel_lane_width_m")
    assert ids[0] not in store.verified_distances
    assert len((data / "review" / "review_log.jsonl").read_text().splitlines()) == 3  # the refused save is not logged


def test_api(dataset):
    meta, data, ids = dataset
    store = ReviewStore(ReviewConfig(data, meta, source_names=("teacher",)))
    client = TestClient(make_app(store, clouds=None, potree_dir=None))
    info = client.get("/api/info").json()
    assert info["attributes"] == list(ATTRIBUTES) and info["mirrored_views"] and not info["potree"]
    assert client.get("/api/sessions").json()[0]["num_segments"] == 5
    assert client.get(f"/api/segments/{ids[2]}").json()["index"] == 2
    assert client.get("/api/segments/unknown").status_code == 404
    response = client.post(f"/api/segments/{ids[1]}/labels", json=dict(codes={"Number of lanes": 1}))
    assert response.status_code == 200
    assert client.post(f"/api/segments/{ids[1]}/labels", json=dict(codes={"Number of lanes": 9})).status_code == 400
    assert client.get("/api/sessions").json()[0]["num_verified_labels"] == 1
    response = client.post(f"/api/segments/{ids[1]}/distances/carriageway_width_m",
                           json=dict(points=[[15.0, -3.0, 10.0], [15.0, 4.0, 10.0]]))
    assert response.json()["value_m"] == pytest.approx(7.0, abs=1e-3)
    assert client.get("/data/../META/splits.json").status_code in (403, 404)
    assert client.get("/").status_code == 200
