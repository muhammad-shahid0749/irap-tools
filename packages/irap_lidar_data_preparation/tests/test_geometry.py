"""Tests on synthetic roads: road frame, edges, sidewalks, markings, coding, splits, projection."""

import numpy as np
import pytest
from irap_lidar_data_preparation import cross_section as cs
from irap_lidar_data_preparation import irap_coding, markings, panorama, splits
from irap_lidar_data_preparation.road_frame import RoadFrame


def make_straight_frame(length_m=100.0, heading_deg=0.0):
    s = np.arange(0, length_m + 1e-9, 5.0)
    bearing = np.deg2rad(heading_deg)
    xyz = np.stack([1000 + s * np.sin(bearing), 2000 + s * np.cos(bearing), np.zeros_like(s)], axis=1)
    return RoadFrame.from_poses(xyz, np.full(len(s), heading_deg))


def test_station_offset_round_trip_and_left_is_positive():
    frame = make_straight_frame(heading_deg=90.0)  # driving east, left is north
    s, t = frame.to_station_offset(np.array([[1030.0, 2004.0]]))
    assert s[0] == pytest.approx(30.0) and t[0] == pytest.approx(4.0)
    back = frame.to_xy(np.array([30.0]), np.array([4.0]))
    assert back[0] == pytest.approx([1030.0, 2004.0])


def test_curvature_sign_and_radius():
    radius = 200.0
    angles = np.linspace(0, 0.5, 60)  # counter-clockwise circle: turning left
    xy = np.stack([radius * np.sin(angles), radius * (1 - np.cos(angles))], axis=1)
    bearing = 90.0 - np.degrees(angles)  # compass bearing of the tangent
    frame = RoadFrame.from_poses(np.column_stack([xy, np.zeros(len(xy))]), bearing)
    curvature = frame.compute_curvature_per_m(frame.length_m / 2, 40.0)
    assert curvature == pytest.approx(1 / radius, rel=0.05)


def make_synthetic_slice(rng, *, kerb_left=3.0, kerb_right=-4.0, kerb_height=0.15, footpath=(5.0, 6.5)):
    """Points of a 10 m slice of a kerbed road with a footpath on the left and grass elsewhere."""
    n = 60000
    s = rng.uniform(0, 10, n)
    t = rng.uniform(-12, 12, n)
    z = -0.02 * np.abs(t)  # crossfall
    rgb = np.tile([90, 90, 90], (n, 1)).astype(np.uint8)
    outside = (t > kerb_left) | (t < kerb_right)
    z[outside] = kerb_height
    grass = outside & ~((t >= footpath[0]) & (t <= footpath[1]))
    rgb[grass] = [60, 120, 50]
    z[grass] += rng.uniform(0, 0.08, grass.sum())
    rgb[(t >= footpath[0]) & (t <= footpath[1])] = [170, 170, 165]
    z += rng.normal(0, 0.005, n)
    intensity = np.full(n, 1000.0)
    return s, t, z, intensity, rgb


def test_edges_and_sidewalk_of_synthetic_road():
    rng = np.random.default_rng(0)
    s, t, z, intensity, rgb = make_synthetic_slice(rng)
    profile = cs.compute_cross_section_profile(s, t, z, intensity, rgb, half_width_m=12.0)
    left = cs.detect_road_edge(profile, cs.LEFT)
    right = cs.detect_road_edge(profile, cs.RIGHT)
    assert left.kind == "kerb" and left.offset_m == pytest.approx(3.0, abs=0.2)
    assert right.kind == "kerb" and right.offset_m == pytest.approx(-4.0, abs=0.2)
    assert left.step_height_m == pytest.approx(0.15 + 0.06, abs=0.06)
    sidewalk = cs.detect_sidewalk(profile, cs.LEFT, left)
    assert sidewalk is not None
    assert sidewalk.offset_from_edge_m == pytest.approx(2.0, abs=0.25)
    assert sidewalk.width_m == pytest.approx(1.5, abs=0.25)
    assert cs.detect_sidewalk(profile, cs.RIGHT, right) is None
    assert cs.detect_opposite_carriageway(profile, cs.RIGHT, right) is None


def test_dashed_and_continuous_lines():
    rng = np.random.default_rng(1)
    n = 40000
    s = rng.uniform(0, 12, n)
    t = rng.uniform(-4, 4, n)
    painted = np.zeros(n, dtype=bool)
    painted |= (np.abs(t - 1.5) < 0.05) & (s % 12 < 3)  # dashed lane line, 3 m dashes
    painted |= np.abs(t + 3.0) < 0.07                    # continuous edge line
    result = markings.detect_slice_markings(s, t, painted, [(-4.0, 4.0)], [], markings.MarkingConfig(gutter_width_m=0.0))
    offsets = {round(ln.offset_m, 1): ln for ln in result.lines}
    assert len(result.lines) == 2
    dashed = min(result.lines, key=lambda ln: abs(ln.offset_m - 1.5))
    continuous = min(result.lines, key=lambda ln: abs(ln.offset_m + 3.0))
    assert not dashed.is_continuous and continuous.is_continuous, offsets
    assert not result.has_zebra_crossing


def test_coding_bands():
    config = irap_coding.CodingConfig()
    assert irap_coding._code_curvature(1000.0, config) == 1
    assert irap_coding._code_curvature(600.0, config) == 2
    assert irap_coding._code_curvature(300.0, config) == 3
    assert irap_coding._code_curvature(100.0, config) == 4
    assert irap_coding._band(3.3, config.lane_width_bounds_m, (1, 2, 3)) == 1
    assert irap_coding._band(3.0, config.lane_width_bounds_m, (1, 2, 3)) == 2
    assert irap_coding._band(2.0, config.lane_width_bounds_m, (1, 2, 3)) == 3
    assert irap_coding._band(0.5, config.roadside_distance_bounds_m[::-1], (4, 3, 2, 1)) == 1
    assert irap_coding._band(7.0, config.roadside_distance_bounds_m[::-1], (4, 3, 2, 1)) == 3
    assert irap_coding._band(12.0, config.roadside_distance_bounds_m[::-1], (4, 3, 2, 1)) == 4
    assert irap_coding._band(8.0, config.grade_bounds_percent[::-1], (5, 4, 1)) == 4


def test_spatial_splits_keep_edges_together():
    rng = np.random.default_rng(0)
    ids, edges, centres = [], [], []
    for e in range(40):
        origin = rng.uniform(0, 3000, 2)
        for k in range(10):
            ids.append(f"e{e}__{k}")
            edges.append(f"e{e}")
            centres.append(origin + [10 * k, 0])
    out = splits.compute_spatial_splits(ids, edges, np.array(centres), splits.SplitConfig(buffer_m=0))
    edge_split = {}
    for name in splits.SPLIT_NAMES:
        for i in out[name]:
            edge = i.split("__")[0]
            assert edge_split.setdefault(edge, name) == name
    assert sum(len(v) for v in out.values()) == len(ids)


def test_point_ahead_projects_to_image_centre():
    rotation = panorama.vehicle_to_world_rotation(heading_deg=30.0, pitch_deg=0.0, roll_deg=0.0)
    camera = np.array([0.0, 0.0, 2.5])
    ahead = camera + 10 * np.array([np.sin(np.deg2rad(30)), np.cos(np.deg2rad(30)), 0.0])
    left = camera + 10 * np.array([np.sin(np.deg2rad(-60)), np.cos(np.deg2rad(-60)), 0.0])
    u, v, r = panorama.project_to_panorama(np.stack([ahead, left]), camera, rotation, (7040, 3520))
    assert u[0] == pytest.approx(3520) and v[0] == pytest.approx(1760) and r[0] == pytest.approx(10)
    assert u[1] == pytest.approx(3520 - 7040 / 4)  # 90 degrees to the left is a quarter to the left
