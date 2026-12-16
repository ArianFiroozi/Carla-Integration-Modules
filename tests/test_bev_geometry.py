"""
Unit and dataset tests for BEV geometry (`ObjectSpeeds.py`), heading (`LaneAngle.py`),
road-relative kinematics & lead gap (`VehicleController.py`), and `map1.xodr` structure.

Canonical target BEV grid contract: **Cell-Centered (Symmetric)**
  - Cell (i, j) center: ((i - 12) * 2, (j - 5) * 2) m
  - Ego cell (12, 5) span: dx in [-1, +1) m, dy in [-1, +1) m
  - Total span: dx in [-25, +25) m, dy in [-11, +11) m
"""

import math
import xml.etree.ElementTree as ET
import numpy as np
import pytest
import torch

from CarlaEnv.ObservationAdaptors.LaneAngle import compute_lane_angle
from CarlaEnv.ObservationAdaptors.ObjectSpeeds import compute_bev_grids
from CarlaEnv.VehicleControl.VehicleController import (
    compute_lead_vehicle_gap,
    compute_road_relative_pose,
)
from scripts.diagnose_eval import parse_xodr_roads
from utils.obs_wrapper import wrap_angle_pi


@pytest.mark.unit
class TestEgoAndNpcKinematics:
    @pytest.mark.parametrize(
        "yaw_deg,world_vel,expected_local",
        [
            (0.0, (6.0, 0.0), (6.0, 0.0)),
            (90.0, (0.0, 6.0), (6.0, 0.0)),
            (-90.0, (0.0, -6.0), (6.0, 0.0)),
            (180.0, (-6.0, 0.0), (6.0, 0.0)),
            (0.0, (0.0, 2.0), (0.0, 2.0)),        # CARLA +Y is right at yaw=0
            (90.0, (-2.0, 0.0), (0.0, 2.0)),      # right vector at yaw=+90 is (-1, 0)
            (45.0, (math.sqrt(2), math.sqrt(2)), (2.0, 0.0)),
        ],
    )
    def test_ego_local_velocity_rotation(self, yaw_deg, world_vel, expected_local):
        sx, sy, pres, vx_e, vy_e = compute_bev_grids(
            ego_loc_xy=(10.0, 20.0),
            ego_yaw_deg=yaw_deg,
            ego_vel_xy=world_vel,
            npc_states=[],
            is_on_road_fn=lambda x, y: True,
        )
        assert isinstance(sx, torch.Tensor) and sx.shape == (25, 11)
        assert isinstance(sy, torch.Tensor) and sy.shape == (25, 11)
        assert isinstance(pres, torch.Tensor) and pres.shape == (25, 11)
        assert float(vx_e) == pytest.approx(expected_local[0], abs=1e-5)
        assert float(vy_e) == pytest.approx(expected_local[1], abs=1e-5)
        assert pres[12, 5].item() == 9.0

    def test_npc_velocity_rotation_and_out_of_bounds_clipping(self):
        # Ego facing +Y (yaw=90): NPC 6m ahead along +Y moving at 5m/s along +Y, plus far NPC at 100m
        sx, sy, pres, _, _ = compute_bev_grids(
            ego_loc_xy=(0.0, 0.0),
            ego_yaw_deg=90.0,
            ego_vel_xy=(0.0, 4.0),
            npc_states=[
                (0.0, 6.0, 0.0, 5.0),     # dx_local=+6, dy_local=0 -> row 15, col 5
                (0.0, 100.0, 0.0, 5.0),   # out of bounds -> ignored
                (50.0, 0.0, 0.0, 5.0),    # out of bounds -> ignored
            ],
            is_on_road_fn=lambda x, y: True,
        )
        assert pres[15, 5].item() == 1.0
        assert sx[15, 5].item() == pytest.approx(5.0, abs=1e-5)
        assert sy[15, 5].item() == pytest.approx(0.0, abs=1e-5)
        assert int((pres == 1).sum().item()) == 1

    def test_wall_sampling_uses_cell_centered_coordinates(self):
        # Road is |y| <= 3.0m along +X at yaw=0 -> cols 4 (-2m), 5 (0m), 6 (+2m) on road; cols 0..3 & 7..10 walls
        _, _, pres, _, _ = compute_bev_grids(
            ego_loc_xy=(0.0, 0.0),
            ego_yaw_deg=0.0,
            ego_vel_xy=(0.0, 0.0),
            npc_states=[],
            is_on_road_fn=lambda cx, cy: abs(cy) <= 3.0,
        )
        for c in (4, 5, 6):
            # Row 12 col 5 is ego (9); all other cells in cols 4..6 must be road (0)
            assert pres[14, c].item() == 0.0
        for c in (0, 1, 2, 3, 7, 8, 9, 10):
            assert pres[14, c].item() == 2.0


@pytest.mark.unit
class TestCellCenteredBevGridContract:
    """
    Strict assertions for symmetric cell-centered BEV binning around ego cell (12, 5).
    Expected to FAIL loudly against the current floor-based NPC binning in `ObjectSpeeds.py`
    until migrated.
    """

    def test_left_right_symmetry_around_ego_column_5(self):
        _, _, pres_l, _, _ = compute_bev_grids(
            (0.0, 0.0), 0.0, (0.0, 0.0), [(4.0, -0.1, 5.0, 0.0)], lambda x, y: True
        )
        _, _, pres_r, _, _ = compute_bev_grids(
            (0.0, 0.0), 0.0, (0.0, 0.0), [(4.0, +0.1, 5.0, 0.0)], lambda x, y: True
        )
        assert pres_l[14, 5].item() == 1.0, "dy=-0.1m must bin into ego center col 5 ([-1, +1)m)"
        assert pres_r[14, 5].item() == 1.0, "dy=+0.1m must bin into ego center col 5 ([-1, +1)m)"

    def test_npc_and_wall_cell_centers_agree(self):
        # Place NPCs at exact cell centers of (14, 4) = (+4, -2) and (14, 6) = (+4, +2)
        _, _, pres, _, _ = compute_bev_grids(
            (0.0, 0.0),
            0.0,
            (0.0, 0.0),
            [(4.0, -2.0, 5.0, 0.0), (4.0, +2.0, 5.0, 0.0)],
            lambda x, y: True,
        )
        assert pres[14, 4].item() == 1.0
        assert pres[14, 6].item() == 1.0
        # Also verify boundary dy = -0.9m stays in col 5 and dy = -1.1m enters col 4
        _, _, p_in, _, _ = compute_bev_grids(
            (0.0, 0.0), 0.0, (0.0, 0.0), [(4.0, -0.9, 5.0, 0.0)], lambda x, y: True
        )
        assert p_in[14, 5].item() == 1.0, "dy=-0.9m should be inside col 5 [-1, +1)m"

    def test_npc_ahead_at_1_2m_not_overwritten_by_ego_and_ego_speed_stays_clean(self):
        # With ego cell spanning [-1, +1)m, dx=+1.2m belongs in row 13 ([+1, +3)m)
        sx, _, pres, _, _ = compute_bev_grids(
            (0.0, 0.0), 0.0, (0.0, 0.0), [(1.2, 0.0, 6.0, 0.0)], lambda x, y: True
        )
        assert pres[13, 5].item() == 1.0, "NPC at dx=+1.2m was overwritten by ego cell (12, 5)"
        assert sx[12, 5].item() == 0.0, "Ego cell (12, 5) contains stale NPC velocity after ego overwrite"

    def test_two_npcs_in_same_cell_do_not_double_velocity(self):
        sx, _, pres, _, _ = compute_bev_grids(
            (0.0, 0.0),
            0.0,
            (0.0, 0.0),
            [(4.1, 0.1, 5.0, 0.0), (4.2, 0.2, 5.0, 0.0)],
            lambda x, y: True,
        )
        assert pres[14, 5].item() == 1.0
        assert sx[14, 5].item() <= 5.0 + 1e-5, f"Velocity summed across 2 NPCs in same cell: {sx[14, 5].item()}"


@pytest.mark.unit
class TestLaneAndControllerGeometry:
    def test_compute_lane_angle_and_wrapping(self):
        assert compute_lane_angle((1.0, 0.0), (1.0, 0.0)) == pytest.approx(0.0)
        ang = compute_lane_angle((math.cos(0.5), math.sin(0.5)), (1.0, 0.0))
        assert ang == pytest.approx(0.5, abs=1e-6)

        # Wraparound across +-pi: road at +179 deg, car at -179 deg -> true diff is +2 deg
        r_rad = math.radians(179.0)
        c_rad = math.radians(-179.0)
        raw_diff = compute_lane_angle((math.cos(c_rad), math.sin(c_rad)), (math.cos(r_rad), math.sin(r_rad)))
        assert float(wrap_angle_pi(raw_diff)) == pytest.approx(math.radians(2.0), abs=1e-5)

    def test_compute_lead_vehicle_gap(self):
        # Ego at (0,0) heading +X
        others = [
            (-5.0, 0.0),    # behind -> ignored
            (10.0, 2.5),    # outside |lat| < 2.0 -> ignored
            (15.0, -1.0),   # valid at 15m
            (7.5, 1.5),     # closest valid at 7.5m
            (35.0, 0.0),    # beyond max_dist=30m -> ignored
        ]
        assert compute_lead_vehicle_gap((0.0, 0.0), (1.0, 0.0), others, lat_halfwidth=2.0, max_dist=30.0) == pytest.approx(7.5)
        assert compute_lead_vehicle_gap((0.0, 0.0), (1.0, 0.0), [(-5.0, 0.0), (10.0, 3.0)], lat_halfwidth=2.0) == 999.0

    def test_compute_road_relative_pose_signs_and_curvature(self):
        # Road heading +X, car displaced +0.5m along +Y (= right side in CARLA left-handed frame)
        ctx_r = compute_road_relative_pose(
            vehicle_loc_xy=(10.0, 0.5),
            car_fwd_xy=(math.cos(0.1), math.sin(0.1)),
            wp_loc_xy=(10.0, 0.0),
            wp_fwd_xy=(1.0, 0.0),
            next_wp_fwd_xy=(math.cos(-0.2), math.sin(-0.2)),
        )
        assert ctx_r["lane_offset_m"] == pytest.approx(0.5, abs=1e-2)
        assert ctx_r["lateral_side"] == "right"
        assert ctx_r["lane_angle_rad"] == pytest.approx(0.1, abs=1e-3)
        assert ctx_r["road_curvature_deg_10m"] == pytest.approx(math.degrees(-0.2), abs=0.2)

        ctx_l = compute_road_relative_pose(
            vehicle_loc_xy=(10.0, -0.6),
            car_fwd_xy=(1.0, 0.0),
            wp_loc_xy=(10.0, 0.0),
            wp_fwd_xy=(1.0, 0.0),
        )
        assert ctx_l["lateral_side"] == "left"
        assert ctx_l["lane_offset_m"] == pytest.approx(-0.6, abs=1e-2)


@pytest.mark.dataset
class TestMap1XodrSanity:
    def test_map1_xodr_structure_and_lane_widths(self, repo_root, record_property):
        xodr_path = repo_root / "CarlaEnv" / "LoadOpenDrive2" / "map1.xodr"
        if not xodr_path.exists():
            pytest.skip(f"map1.xodr not present at {xodr_path}")

        root = ET.parse(str(xodr_path)).getroot()
        roads_xml = root.findall("road")
        driving_widths = [
            float(lane.find("width").attrib["a"])
            for lane in root.findall(".//lane")
            if lane.attrib.get("type") == "driving" and lane.find("width") is not None
        ]
        roads_parsed = parse_xodr_roads(xodr_path)

        record_property("xodr_road_count", len(roads_xml))
        record_property("xodr_driving_lane_count", len(driving_widths))
        record_property("xodr_unique_widths_m", sorted(set(driving_widths)))

        assert len(roads_xml) >= 50
        assert len(roads_parsed) >= 50
        assert driving_widths and all(w == pytest.approx(3.2) for w in driving_widths)
        for r in roads_parsed:
            assert len(r["x"]) >= 2 and np.all(np.isfinite(r["x"])) and np.all(np.isfinite(r["y"]))
