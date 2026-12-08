"""Tests of the metadata builder (sessions in `images.zip`), the EPT writer and the label sources."""

import io
import json
import zipfile

import laspy
import numpy as np
import pytest
import shapefile
from irap_lidar_data_preparation import ept, pseudo_labels, survey
from irap_lidar_data_preparation import metadata as md

EDGE = "100_200"
SESSIONS = (f"{EDGE}__0_000__0_060__Up", f"{EDGE}__0_000__0_060__Down")
VOCABULARY = {"Number of lanes": {"One": "1", "Two": "2"}, "Grade": {"0% to <7.5%": "1", "7.5% to <10%": "4"}}


def _shapefile_bytes(xy, heading_deg):
    shp, shx, dbf = io.BytesIO(), io.BytesIO(), io.BytesIO()
    with shapefile.Writer(shp=shp, shx=shx, dbf=dbf, shapeType=shapefile.POINTZ) as w:
        for name, kind, size, dec in (("ImageFile", "C", 32, 0), ("SEQ_NUMBER", "N", 10, 0), ("X", "N", 16, 4),
                                      ("Y", "N", 16, 4), ("Z", "N", 12, 4), ("CAR_DIR", "N", 12, 5),
                                      ("CAR_PITCH", "N", 12, 5), ("CAR_ROLL", "N", 12, 5), ("Timestamp", "N", 18, 4)):
            w.field(name, kind, size, dec)
        for k, (x, y) in enumerate(xy):
            w.pointz(x, y, 12.5)
            w.record(f"{k:010d}.jpg", k, x, y, 12.5, heading_deg, 0.0, 0.0, 1000.0 + k)
    return shp.getvalue(), shx.getvalue(), dbf.getvalue()


@pytest.fixture
def survey_dir(tmp_path):
    """An MLS folder with only `images.zip`: two opposite 60 m passes along grid north (x = 374000)."""
    mls = tmp_path / "MLS"
    mls.mkdir()
    north = [(374000.0, 6357000.0 + 5 * k) for k in range(13)]
    with zipfile.ZipFile(mls / "images.zip", "w") as z:
        for session, xy, heading in ((SESSIONS[0], north, 0.0), (SESSIONS[1], north[::-1], 180.0)):
            base = f"images/{EDGE}/{session}"
            for ext, data in zip(("shp", "shx", "dbf"), _shapefile_bytes(xy, heading)):
                z.writestr(f"{base}/shp/panoramas.{ext}", data)
            z.writestr(f"{base}/shp/las_files_list.txt", f"\\\\server\\share/laser/{EDGE}_0.laz\n")
    reference = tmp_path / "REFERENCE"
    reference.mkdir()
    (reference / md.ATTRIBUTE_METADATA).write_text(json.dumps(dict(
        attribute_to_idx={a: i for i, a in enumerate(VOCABULARY)}, attribute_value_to_irap_number=VOCABULARY)))
    return mls, reference


def test_sessions_are_read_from_the_zip(survey_dir):
    mls, _ = survey_dir
    sessions = survey.find_drive_sessions(mls)
    assert [s.name for s in sessions] == sorted(SESSIONS)
    up = next(s for s in sessions if s.direction == "Up")
    assert len(up.poses) == 13 and up.laz_names == (f"{EDGE}_0.laz",)
    assert up.poses.image_names[0] == "0000000000.jpg"


def test_build_metadata(survey_dir, tmp_path):
    mls, reference = survey_dir
    out = tmp_path / "META"
    info = md.build_metadata(mls, reference, out)
    assert info["num_sessions"] == 2 and info["num_segments"] == 12  # 60 m / 10 m per pass
    sequences = json.loads((out / md.SEQUENCES).read_text())
    up = sequences[SESSIONS[0]]
    assert up[0] == f"{SESSIONS[0]}__0000" and len(up) == 6
    road = json.loads((out / md.ROAD_DATA).read_text())[up[1]]
    assert road["station_m"] == [10.0, 20.0] and road["distance_km"] == pytest.approx(0.01)
    assert road["required_attributes"] == {} and road["heading_deg"] == pytest.approx(0.0, abs=1e-6)
    paths = json.loads((out / md.DATA_PATHS).read_text())[up[1]]
    assert paths == {"rgb": f"views/{SESSIONS[0]}/{up[1]}.jpg", "lidar": f"lidar/{SESSIONS[0]}/{up[1]}.npz"}
    splits = json.loads((out / md.SPLITS).read_text())
    assert sorted(s for ids in splits.values() for s in ids) == sorted(i for ids in sequences.values() for i in ids)
    assert json.loads((out / md.ATTRIBUTE_METADATA).read_text())["attribute_value_to_irap_number"] == VOCABULARY

    # A labeled copy keeps the vocabulary's string codes.
    labels = {up[0]: {"Number of lanes": pseudo_labels.MergedLabel(2, 0.7, "geometry", (), ())}}
    md.write_labeled_metadata(out, tmp_path / "META_merged", labels, description="test")
    labeled = json.loads((tmp_path / "META_merged" / md.ROAD_DATA).read_text())
    assert labeled[up[0]]["required_attributes"] == {"Number of lanes": "2"}


def test_ept_nodes_are_laz_with_all_points(tmp_path):
    rng = np.random.default_rng(0)
    xyz = rng.uniform([374000, 6357000, 10], [374020, 6357030, 15], size=(20000, 3))
    rgb = rng.integers(0, 256, size=(20000, 3), dtype=np.uint8)
    num_nodes = ept.write_ept(tmp_path / "cloud", xyz, intensity=np.full(20000, 100.0), rgb=rgb, span=16,
                              max_depth=3, srs_epsg="7856")
    meta = json.loads((tmp_path / "cloud" / "ept.json").read_text())
    hierarchy = json.loads((tmp_path / "cloud" / "ept-hierarchy" / "0-0-0-0.json").read_text())
    assert meta["dataType"] == "laszip" and meta["points"] == 20000 and len(hierarchy) == num_nodes
    total = 0
    for key, count in hierarchy.items():
        las = laspy.read(tmp_path / "cloud" / "ept-data" / f"{key}.laz")
        assert len(las.points) == count
        total += count
    assert total == 20000
    root = laspy.read(tmp_path / "cloud" / "ept-data" / "0-0-0-0.laz")
    assert np.all(root.x >= meta["bounds"][0]) and np.all(root.x <= meta["bounds"][3])


def test_merge_prefers_verified_labels(tmp_path):
    sources = {
        "verified": {"s1": {"Grade": (4, 1.0)}},
        "teacher": {"s1": {"Grade": (1, 0.8), "Number of lanes": (2, 0.6)}},
    }
    merged = pseudo_labels.merge_label_sources(sources, ["s1"], list(VOCABULARY))
    assert merged["s1"]["Grade"].code == 4 and merged["s1"]["Grade"].source == "verified"
    assert merged["s1"]["Grade"].confidence == pytest.approx(1.0)
    assert merged["s1"]["Number of lanes"].code == 2

    predictions = tmp_path / "teacher.test.json"
    predictions.write_text(json.dumps({"s1": {"Number of lanes": {"pred_idx": 1, "prob": 0.9}}}))
    codes = {"Number of lanes": [1, 2], "Grade": [1, 4]}
    source = pseudo_labels.load_teacher_predictions([predictions], codes, confidence_scale=0.5)
    assert source == {"s1": {"Number of lanes": (2, pytest.approx(0.45))}}
