"""
Live CARLA 0.9.15 environment, physics, sensor, BEV, teardown, reward-audit,
and determinism verification suite.

All tests are marked `@pytest.mark.carla` and enforce:
  - Serial-only execution + exclusive per-endpoint lockfile (via `tests/conftest.py`)
  - Safe-fail precondition check for zero pre-existing foreign dynamic actors
  - Actor-ownership cleanup and exact restoration of original WorldSettings & TM sync mode
  - Zero writes inside `experiments/` (rollout traces go strictly to gitignored `extra_stats/test_runs/`)
"""

import math
from typing import Any, Dict, List, Tuple

import carla
import numpy as np
import pytest

from CarlaEnv.LoadOpenDrive2.LoadOpenDriveMap import load_opendrive_map
from CarlaEnv.ObservationAdaptors.ObjectSpeeds import compute_bev_grids, is_on_road
from CarlaEnv.env import CarlaEnv
from config import general_config
from tests.conftest import restore_world_settings, snapshot_world_settings
from utils.obs_wrapper import wrap_angle_pi
from utils.reward_compiler import compile_reward

pytestmark = pytest.mark.carla

# Verified straight 46.7m non-junction 4-lane road in map1.xodr:
#   center lane 0: solid | lanes -1,-2,-3: broken | lane -4: solid | 1.0m static walls 0.6m outside outer edges
STRAIGHT_ROAD_ID = 308


# ---------------------------------------------------------------------------
# Module-scoped map loader (loads map1.xodr once for all tests in this module)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def map1_loaded_world(carla_endpoint: Tuple[str, int, int]) -> Tuple[str, int, int]:
    host, port, tm_port = carla_endpoint
    client = carla.Client(host, port)
    client.set_timeout(120.0)
    world = client.get_world()
    orig_settings = snapshot_world_settings(world.get_settings())

    # Load map1.xodr once if road 308 is not already present on the active map
    need_load = True
    try:
        wp = world.get_map().get_waypoint_xodr(STRAIGHT_ROAD_ID, -2, 3.0)
        if wp is not None:
            need_load = False
    except Exception:
        need_load = True

    if need_load:
        load_opendrive_map(general_config.CARLA_MAP_PATH, client)
        world = client.get_world()
        restore_world_settings(world, orig_settings)
        try:
            tm = client.get_trafficmanager(tm_port)
            tm.set_synchronous_mode(bool(orig_settings["synchronous_mode"]))
        except Exception:
            pass

    yield host, port, tm_port

    # Restore original settings on module exit
    try:
        world = client.get_world()
        restore_world_settings(world, orig_settings)
        tm = client.get_trafficmanager(tm_port)
        tm.set_synchronous_mode(bool(orig_settings["synchronous_mode"]))
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_env(
    endpoint: Tuple[str, int, int],
    vehicles_count: int = 0,
    max_steps: int = 500,
    init_speed: float = 0.0,
    random_ego_spawn: bool = True,
    random_vehicle_spawn: bool = True,
) -> CarlaEnv:
    host, port, tm_port = endpoint
    return CarlaEnv(
        map_path=None,
        walkers_count=0,
        vehicles_count=vehicles_count,
        max_steps=max_steps,
        init_speed=init_speed,
        action_mode="continuous",
        random_ego_spawn=random_ego_spawn,
        random_vehicle_spawn=random_vehicle_spawn,
        no_rendering=True,
        host=host,
        port=port,
        tm_port=tm_port,
    )


def _ego_speed_ms(vehicle: carla.Actor) -> float:
    vel = vehicle.get_velocity()
    return float(math.sqrt(vel.x ** 2 + vel.y ** 2 + vel.z ** 2))


def _place_ego_at_xodr_waypoint(
    env: CarlaEnv,
    road_id: int = STRAIGHT_ROAD_ID,
    lane_id: int = -2,
    s: float = 3.0,
) -> carla.Transform:
    """
    Deterministically place ego at a verified map1.xodr waypoint, zero all velocity
    and angular velocity, settle suspension for 15 sync ticks with hand-brake engaged,
    clear sensor flags, and verify standstill (< 0.05 m/s).
    """
    wp = env.world.get_map().get_waypoint_xodr(road_id, lane_id, s)
    assert wp is not None, f"Waypoint not found for road={road_id}, lane={lane_id}, s={s} (is map1.xodr loaded?)"

    target_tr = carla.Transform(
        carla.Location(
            x=wp.transform.location.x,
            y=wp.transform.location.y,
            z=wp.transform.location.z + 0.20,
        ),
        wp.transform.rotation,
    )
    ego = env.ego_vehicle
    ego.set_transform(target_tr)
    ego.set_target_velocity(carla.Vector3D(0.0, 0.0, 0.0))
    ego.set_target_angular_velocity(carla.Vector3D(0.0, 0.0, 0.0))
    ego.apply_control(carla.VehicleControl(throttle=0.0, brake=1.0, steer=0.0, hand_brake=True))
    for _ in range(15):
        env.world.tick()
    ego.set_target_velocity(carla.Vector3D(0.0, 0.0, 0.0))
    ego.set_target_angular_velocity(carla.Vector3D(0.0, 0.0, 0.0))
    ego.apply_control(carla.VehicleControl(throttle=0.0, brake=0.0, steer=0.0, hand_brake=False))
    env.world.tick()

    # Clear controller state after placement settling ticks
    vc = env.vehicle_controller
    vc.collision_happened = False
    vc.lane_invaded = False
    vc.last_collision = None
    vc.prev_steer = 0.0
    vc.prev_throttle = 0.0
    vc.control = carla.VehicleControl(throttle=0.0, brake=0.0, steer=0.0)
    env.current_step = 0

    spd = _ego_speed_ms(ego)
    assert spd < 0.05, f"Ego did not settle to standstill after placement: speed={spd:.3f} m/s"
    return ego.get_transform()


def _scripted_lane_follower(obs: Dict[str, Any], target_speed: float = 6.0) -> np.ndarray:
    lane_angle = float(wrap_angle_pi(float(obs["lane_angle"][0])))
    lane_pos = float(obs["ego_in_lane_position_x"][0])
    vx = float(obs["ego_speed_x"][0])
    presence = np.asarray(obs["presence"])

    # In CARLA left-handed frame: +lane_angle / +lane_pos mean right of lane -> negative steer corrects left
    steer = float(np.clip(-0.6 * lane_angle - 0.25 * lane_pos, -0.8, 0.8))

    # Brake gently if a lead NPC is within 14m in forward ego corridor
    corridor = presence[13:20, 4:7]
    if np.any(corridor == 1):
        throttle, brake = 0.0, 0.35
    elif vx < target_speed:
        throttle = float(np.clip(0.25 + 0.12 * (target_speed - vx), 0.14, 0.65))
        brake = 0.0
    else:
        throttle, brake = 0.0, 0.0

    return np.array([throttle, brake, steer], dtype=np.float32)


def _obs_to_reward_dict(
    obs: Dict[str, Any],
    prev_obs: Dict[str, Any],
    terminated: bool,
) -> Dict[str, Any]:
    return {
        "obs_ego_speed_x": float(obs["ego_speed_x"][0]),
        "obs_ego_speed_y": float(obs["ego_speed_y"][0]),
        "obs_lane_angle": float(obs["lane_angle"][0]),
        "obs_ego_in_lane_position_x": float(obs["ego_in_lane_position_x"][0]),
        "obs_throttle": float(obs["throttle"][0]),
        "obs_brake": float(obs["brake"][0]),
        "obs_reverse": float(obs["reverse"][0]),
        "terminated": float(terminated),
        "steer_change": abs(float(obs["steering_angle"][0]) - float(prev_obs["steering_angle"][0])),
        "throttle_change": abs(float(obs["throttle"][0]) - float(prev_obs["throttle"][0])),
        "obs_presence": np.asarray(obs["presence"]),
    }


# ---------------------------------------------------------------------------
# Group 1: Live Actuator Physics (Throttle Launch, Braking, Pedal Overlap)
# ---------------------------------------------------------------------------


class TestLiveActuatorPhysics:
    def test_throttle_launch_curve_and_floor_physics(
        self, map1_loaded_world, carla_ownership_guard, record_property
    ):
        env = _make_env(map1_loaded_world, vehicles_count=0, init_speed=0.0, random_ego_spawn=False)
        env.reset(seed=101)
        settings = env.world.get_settings()
        assert settings.synchronous_mode is True
        assert settings.fixed_delta_seconds == pytest.approx(0.05)

        # Include 0.04 (strictly below 0.05 even in float32; note float32(0.05) = 0.0500000007 > 0.05)
        raw_throttles = [0.0, 0.04, 0.10, 0.13, 0.18, 0.25, 0.50]
        curve = {}

        for raw_thr in raw_throttles:
            start_tr = _place_ego_at_xodr_waypoint(env, road_id=STRAIGHT_ROAD_ID, lane_id=-2, s=3.0)
            init_spd = _ego_speed_ms(env.ego_vehicle)
            assert init_spd < 0.05

            exec_thr = None
            ctrl_thr = None
            terminated = False
            for _ in range(30):  # 30 * 0.05s = 1.5s sim time
                obs, _, term, _, info = env.step(np.array([raw_thr, 0.0, 0.0], dtype=np.float32))
                exec_thr = float(info["executed_action"][0])
                ctrl_thr = float(env.ego_vehicle.get_control().throttle)
                if term:
                    terminated = True
                    break

            end_loc = env.ego_vehicle.get_transform().location
            dist = float(math.hypot(end_loc.x - start_tr.location.x, end_loc.y - start_tr.location.y))
            final_spd = _ego_speed_ms(env.ego_vehicle)
            assert not terminated, f"Unexpected crash during straight launch sweep at raw_thr={raw_thr}"

            curve[str(raw_thr)] = {
                "raw_throttle": raw_thr,
                "executed_throttle": round(exec_thr, 4),
                "carla_control_throttle": round(ctrl_thr, 4),
                "speed_after_1_5s_ms": round(final_spd, 3),
                "dist_traveled_m": round(dist, 3),
            }

        record_property("throttle_launch_curve", curve)

        # Verify raw -> env-processed -> CARLA control chain and launch physics invariants
        assert curve["0.0"]["speed_after_1_5s_ms"] < 0.2
        assert curve["0.04"]["executed_throttle"] == pytest.approx(0.04, abs=1e-4)
        assert curve["0.04"]["carla_control_throttle"] == pytest.approx(0.04, abs=1e-3)
        assert curve["0.1"]["executed_throttle"] == pytest.approx(0.13, abs=1e-4)
        assert curve["0.1"]["carla_control_throttle"] == pytest.approx(0.13, abs=1e-3)
        assert curve["0.1"]["speed_after_1_5s_ms"] == pytest.approx(
            curve["0.13"]["speed_after_1_5s_ms"], abs=0.25
        )
        assert curve["0.5"]["speed_after_1_5s_ms"] > curve["0.25"]["speed_after_1_5s_ms"]
        assert curve["0.25"]["speed_after_1_5s_ms"] > curve["0.0"]["speed_after_1_5s_ms"] + 0.5

    def test_braking_deceleration_curve_from_cruise_speed(
        self, map1_loaded_world, carla_ownership_guard, record_property
    ):
        env = _make_env(map1_loaded_world, vehicles_count=0, init_speed=0.0, random_ego_spawn=False)
        env.reset(seed=102)

        brake_levels = [0.0, 0.1, 0.3, 0.6, 1.0]
        curve = {}
        entry_speeds = []

        for raw_brk in brake_levels:
            _place_ego_at_xodr_waypoint(env, road_id=STRAIGHT_ROAD_ID, lane_id=-2, s=3.0)
            obs = env._get_observation()

            # Accelerate uniformly on the straight runway until >= 6.0 m/s
            for _ in range(80):
                lane_ang = float(wrap_angle_pi(float(obs["lane_angle"][0])))
                lane_pos = float(obs["ego_in_lane_position_x"][0])
                steer = float(np.clip(-0.5 * lane_ang - 0.2 * lane_pos, -0.3, 0.3))
                obs, _, term, _, _ = env.step(np.array([0.65, 0.0, steer], dtype=np.float32))
                assert not term, "Unexpected crash while accelerating to cruise speed"
                if _ego_speed_ms(env.ego_vehicle) >= 6.0:
                    break

            v_init = _ego_speed_ms(env.ego_vehicle)
            assert v_init >= 5.8, f"Failed to reach cruise speed before braking sweep (got {v_init:.2f} m/s)"
            entry_speeds.append(v_init)

            exec_brk = None
            ctrl_brk = None
            speed_0_25s = None
            stop_time_s = None
            for tick_i in range(1, 21):  # 20 * 0.05s = 1.0s braking window
                obs, _, term, _, info = env.step(np.array([0.0, raw_brk, 0.0], dtype=np.float32))
                exec_brk = float(info["executed_action"][1])
                ctrl_brk = float(env.ego_vehicle.get_control().brake)
                assert not term, f"Unexpected crash during braking sweep at brake={raw_brk}"
                cur_spd = _ego_speed_ms(env.ego_vehicle)
                if tick_i == 5:
                    speed_0_25s = cur_spd
                if stop_time_s is None and cur_spd < 0.1:
                    stop_time_s = tick_i * 0.05

            v_final = _ego_speed_ms(env.ego_vehicle)
            delta_v = v_init - v_final
            eff_time = stop_time_s if stop_time_s is not None else 1.0
            curve[str(raw_brk)] = {
                "raw_brake": raw_brk,
                "executed_brake": round(exec_brk, 4),
                "carla_control_brake": round(ctrl_brk, 4),
                "initial_speed_ms": round(v_init, 3),
                "speed_after_0_25s_ms": round(speed_0_25s, 3),
                "final_speed_ms": round(v_final, 3),
                "stopping_time_s": round(stop_time_s, 2) if stop_time_s is not None else None,
                "effective_decel_mps2": round(delta_v / eff_time, 3),
            }

        record_property("braking_deceleration_curve", curve)

        # Comparable cruise speeds across all sweeps
        assert max(entry_speeds) - min(entry_speeds) <= 0.6, f"Inconsistent brake entry speeds: {entry_speeds}"
        assert curve["1.0"]["final_speed_ms"] < 0.5, f"Full brake did not stop car: {curve['1.0']}"
        # Light brake=0.1 must physically decelerate more than coasting=0.0
        assert curve["0.1"]["final_speed_ms"] < curve["0.0"]["final_speed_ms"], (
            f"Light brake=0.1 did not slow car more than coasting: {curve['0.1']} vs {curve['0.0']}"
        )
        # Moderate brake=0.3 must decelerate substantially more than light brake=0.1
        assert curve["0.3"]["final_speed_ms"] < curve["0.1"]["final_speed_ms"], (
            f"Moderate brake=0.3 did not slow car more than brake=0.1: {curve['0.3']} vs {curve['0.1']}"
        )
        # Full brake=1.0 must reach standstill at least as fast as moderate brake=0.3 (and faster at 0.25s)
        assert curve["1.0"]["stopping_time_s"] is not None and curve["0.3"]["stopping_time_s"] is not None
        assert curve["1.0"]["stopping_time_s"] <= curve["0.3"]["stopping_time_s"], (
            f"Full brake stopped slower than 0.3 brake: {curve['1.0']} vs {curve['0.3']}"
        )
        assert curve["1.0"]["speed_after_0_25s_ms"] <= curve["0.3"]["speed_after_0_25s_ms"] < curve["0.0"]["speed_after_0_25s_ms"]

    def test_pedal_overlap_executes_net_control_and_flags_reward_penalty(
        self, map1_loaded_world, carla_ownership_guard
    ):
        env = _make_env(map1_loaded_world, vehicles_count=0, init_speed=0.0, random_ego_spawn=False)
        env.reset(seed=103)
        _place_ego_at_xodr_waypoint(env, road_id=STRAIGHT_ROAD_ID, lane_id=-2, s=3.0)

        # Throttle-dominant overlap: raw [0.6, 0.2, 0.0] -> net [0.4, 0.0, 0.0] + overlap flag
        # Apply for 2 ticks so CARLA's async apply_control is guaranteed settled on tick 2
        for _ in range(2):
            obs1, _, _, _, info1 = env.step(np.array([0.6, 0.2, 0.0], dtype=np.float32))
            assert info1["is_pedal_overlap"] == 1
            np.testing.assert_allclose(info1["executed_action"], [0.4, 0.0, 0.0], atol=1e-5)
        ctrl1 = env.ego_vehicle.get_control()
        assert ctrl1.throttle == pytest.approx(0.4, abs=1e-3)
        assert ctrl1.brake == pytest.approx(0.0, abs=1e-3)
        assert float(obs1["throttle"][0]) == pytest.approx(0.4, abs=1e-3)
        assert float(obs1["brake"][0]) == pytest.approx(0.0, abs=1e-3)

        # Brake-dominant overlap: raw [0.2, 0.6, 0.0] -> net [0.0, 0.4, 0.0] + overlap flag
        for _ in range(2):
            obs2, _, _, _, info2 = env.step(np.array([0.2, 0.6, 0.0], dtype=np.float32))
            assert info2["is_pedal_overlap"] == 1
            np.testing.assert_allclose(info2["executed_action"], [0.0, 0.4, 0.0], atol=1e-5)
        ctrl2 = env.ego_vehicle.get_control()
        assert ctrl2.throttle == pytest.approx(0.0, abs=1e-3)
        assert ctrl2.brake == pytest.approx(0.4, abs=1e-3)
        assert float(obs2["brake"][0]) == pytest.approx(0.4, abs=1e-3)


# ---------------------------------------------------------------------------
# Group 2: Live BEV & Sensors Ground Truth
# ---------------------------------------------------------------------------


class TestLiveBEVAndSensorsGroundTruth:
    def test_live_bev_matches_carla_actors_walls_and_lead_gap(
        self, map1_loaded_world, carla_ownership_guard, record_property
    ):
        env = _make_env(map1_loaded_world, vehicles_count=0, init_speed=0.0, random_ego_spawn=False)
        env.reset(seed=104)
        ego_tr = _place_ego_at_xodr_waypoint(env, road_id=STRAIGHT_ROAD_ID, lane_id=-2, s=5.0)

        # Spawn one controlled test NPC directly ahead at unambiguous cell center (dx=+6.0m, dy=0.0m)
        theta = math.radians(ego_tr.rotation.yaw)
        fwd_x, fwd_y = math.cos(theta), math.sin(theta)
        right_x, right_y = -math.sin(theta), math.cos(theta)

        bp = env.world.get_blueprint_library().filter("vehicle.*model3*")[0]
        npc_tr = carla.Transform(
            carla.Location(
                x=ego_tr.location.x + 6.0 * fwd_x,
                y=ego_tr.location.y + 6.0 * fwd_y,
                z=ego_tr.location.z + 0.20,
            ),
            ego_tr.rotation,
        )
        npc = env.world.try_spawn_actor(bp, npc_tr)
        assert npc is not None, "Failed to spawn controlled test NPC at dx=+6.0m ahead of ego"
        carla_ownership_guard.register_actor(npc)

        npc.apply_control(carla.VehicleControl(throttle=0.0, brake=1.0, steer=0.0, hand_brake=True))
        env.ego_vehicle.apply_control(carla.VehicleControl(throttle=0.0, brake=1.0, steer=0.0, hand_brake=True))
        for _ in range(5):
            env.world.tick()

        # Refresh controller's cached vehicle list so it sees our post-reset test NPC
        env.vehicle_controller._nearby_vehicles = None
        obs = env._get_observation()
        presence = np.asarray(obs["presence"])

        assert presence[12, 5] == 9, f"Expected ego marker 9 at (12, 5), got {presence[12, 5]}"
        assert int((presence == 2).sum()) > 0, "Expected off-road wall cells (2) outside map1 4-lane road"
        assert presence[15, 5] == 1, f"Expected live NPC at (15, 5), found NPC cells={np.argwhere(presence == 1).tolist()}"

        # Cross-check live obs against pure compute_bev_grids on live CARLA transforms/velocities
        e_tr = env.ego_vehicle.get_transform()
        e_vel = env.ego_vehicle.get_velocity()
        n_tr = npc.get_transform()
        n_vel = npc.get_velocity()
        sx_ref, sy_ref, p_ref, vx_ref, vy_ref = compute_bev_grids(
            ego_loc_xy=(e_tr.location.x, e_tr.location.y),
            ego_yaw_deg=e_tr.rotation.yaw,
            ego_vel_xy=(e_vel.x, e_vel.y),
            npc_states=[(n_tr.location.x, n_tr.location.y, n_vel.x, n_vel.y)],
            is_on_road_fn=lambda cx, cy: is_on_road(carla.Location(x=cx, y=cy), env.world),
        )
        np.testing.assert_allclose(np.asarray(obs["presence"]), p_ref.numpy(), atol=1e-6)
        np.testing.assert_allclose(np.asarray(obs["speed_x"]), sx_ref.numpy(), atol=1e-5)
        np.testing.assert_allclose(np.asarray(obs["speed_y"]), sy_ref.numpy(), atol=1e-5)
        assert float(obs["ego_speed_x"][0]) == pytest.approx(float(vx_ref), abs=1e-4)

        # Verify live lead_vehicle_gap matches exact longitudinal displacement
        dx = n_tr.location.x - e_tr.location.x
        dy = n_tr.location.y - e_tr.location.y
        e_theta = math.radians(e_tr.rotation.yaw)
        dx_local = dx * math.cos(e_theta) + dy * math.sin(e_theta)
        gap_m = env.vehicle_controller._lead_vehicle_gap()
        assert abs(gap_m - dx_local) < 0.25, f"lead_vehicle_gap={gap_m:.3f}m vs true dx_local={dx_local:.3f}m"

        # Diagnostic check: move NPC to (dx=+6.0m, dy=-0.2m) and record which column live ObjectSpeeds bins it into
        npc.set_transform(
            carla.Transform(
                carla.Location(
                    x=e_tr.location.x + 6.0 * math.cos(e_theta) - 0.2 * (-math.sin(e_theta)),
                    y=e_tr.location.y + 6.0 * math.sin(e_theta) - 0.2 * math.cos(e_theta),
                    z=e_tr.location.z + 0.35,
                ),
                e_tr.rotation,
            )
        )
        env.world.tick()
        obs_shifted = env._get_observation()
        npc_cells = np.argwhere(np.asarray(obs_shifted["presence"]) == 1).tolist()
        record_property("live_lead_gap_error_m", round(abs(gap_m - dx_local), 4))
        record_property("live_npc_at_dx6_dy_neg0_2_cells", npc_cells)

    def test_live_sensors_fire_on_deliberate_lane_invasion_and_collision(
        self, map1_loaded_world, carla_ownership_guard, record_property
    ):
        env = _make_env(map1_loaded_world, vehicles_count=0, init_speed=0.0, random_ego_spawn=False)
        env.reset(seed=105)
        # Start on verified straight road=308, interior lane=-3:
        #   steering right crosses broken mark into lane=-4, then solid mark + 1.0m static wall
        _place_ego_at_xodr_waypoint(env, road_id=STRAIGHT_ROAD_ID, lane_id=-3, s=5.0)

        # Phase A: steer right across broken marking into lane -4
        lane_invasion_step = None
        obs = env._get_observation()
        for step_i in range(1, 70):
            obs, _, term, _, info = env.step(np.array([0.35, 0.0, 0.25], dtype=np.float32))
            assert not term, f"Crashed prematurely at step {step_i} before crossing broken lane marking"
            if info.get("is_lane_invaded", 0) == 1:
                lane_invasion_step = step_i
                break
        assert lane_invasion_step is not None, "sensor.other.lane_invasion did not fire when crossing lane -3 -> -4"

        # Phase B: straighten inside lane -4 and verify one-step pulse resets back to 0
        non_invasion_seen = False
        for _ in range(8):
            lane_ang = float(wrap_angle_pi(float(obs["lane_angle"][0])))
            steer = float(np.clip(-0.6 * lane_ang, -0.4, 0.4))
            obs, _, term, _, info = env.step(np.array([0.25, 0.0, steer], dtype=np.float32))
            if info.get("is_lane_invaded", 0) == 0:
                non_invasion_seen = True
            if term:
                break
        assert non_invasion_seen, "is_lane_invaded flag never reset to 0 after crossing marking"

        # Phase C: steer steadily right across lane -4's solid marking into the 1.0m OpenDRIVE static barrier
        crash_info = None
        crash_reward = None
        for _ in range(120):
            obs, reward, term, _, info = env.step(np.array([0.45, 0.0, 0.35], dtype=np.float32))
            if term:
                crash_info = info
                crash_reward = float(reward)
                break

        assert crash_info is not None, "Did not trigger terminal static wall collision within 120 ticks"
        assert crash_info.get("is_terminal_crash") == 1
        assert crash_reward == pytest.approx(general_config.PENALTY_TERMINAL_CRASH, abs=1e-5)

        forensics = crash_info.get("collision_forensics")
        assert isinstance(forensics, dict), f"Missing collision_forensics dict in terminal info: {crash_info.keys()}"
        record_property("sensor_test_lane_invasion_step", lane_invasion_step)
        record_property("sensor_test_collision_forensics", forensics)

        assert forensics.get("verdict") == "at_fault_static", f"Expected at_fault_static, got {forensics}"
        assert forensics.get("is_spawn_artifact") is False
        for key in ("ego_speed_ms", "loc_x", "loc_y", "lane_offset_m"):
            assert key in forensics and math.isfinite(float(forensics[key]))


# ---------------------------------------------------------------------------
# Group 3: Multi-Reset Spawn Stability & Teardown Contracts
# ---------------------------------------------------------------------------


class TestLiveResetSpawnAndTeardownStability:
    def test_multi_reset_spawn_stability_and_zero_actor_leak(
        self, map1_loaded_world, carla_ownership_guard, record_property
    ):
        env = _make_env(map1_loaded_world, vehicles_count=30, max_steps=100, init_speed=0.0)

        veh_counts: List[int] = []
        sensor_counts: List[int] = []
        spawn_artifact_crashes = 0

        for i in range(12):
            env.reset(seed=200 + i)
            owned = carla_ownership_guard.list_owned_actors(world=env.world)
            n_veh = sum(1 for a in owned if a.type_id.startswith("vehicle."))
            n_sns = sum(1 for a in owned if a.type_id.startswith("sensor."))
            veh_counts.append(n_veh)
            sensor_counts.append(n_sns)

            for _ in range(15):
                _, _, term, _, info = env.step(np.array([0.20, 0.0, 0.0], dtype=np.float32))
                if term:
                    forensics = info.get("collision_forensics") or {}
                    if forensics.get("is_spawn_artifact"):
                        spawn_artifact_crashes += 1
                    break

        record_property("multi_reset_count", 12)
        record_property("multi_reset_min_vehicles", min(veh_counts))
        record_property("multi_reset_max_vehicles", max(veh_counts))
        record_property("multi_reset_sensor_counts", sensor_counts)
        record_property("multi_reset_spawn_artifact_crashes", spawn_artifact_crashes)

        assert all(c == 2 for c in sensor_counts), f"Sensor leak or mismatch across resets: {sensor_counts}"
        assert max(veh_counts) <= 31, f"Vehicle accumulation across resets: {veh_counts}"
        assert min(veh_counts) >= 26, f"Too few NPC vehicles spawned (<26): {veh_counts}"
        assert spawn_artifact_crashes == 0, f"Detected {spawn_artifact_crashes}/12 spawn-artifact crashes"

    def test_env_close_reverts_sync_mode_and_cleans_up_actors_and_sensors(
        self, map1_loaded_world, carla_ownership_guard, record_property
    ):
        """
        Strict contract: `CarlaEnv.close()` must revert synchronous mode AND stop/destroy
        all vehicles and sensors created by the environment (checked BEFORE fixture ownership
        cleanup runs).
        """
        host, port, _ = map1_loaded_world
        env = _make_env(map1_loaded_world, vehicles_count=10, max_steps=100, init_speed=0.0)
        env.reset(seed=77)

        owned_before = carla_ownership_guard.list_owned_actors(world=env.world)
        veh_before = [a for a in owned_before if a.type_id.startswith("vehicle.")]
        sns_before = [a for a in owned_before if a.type_id.startswith("sensor.")]
        assert len(veh_before) >= 8
        assert len(sns_before) == 2
        assert env.world.get_settings().synchronous_mode is True

        env.close()

        # Check immediately after env.close() BEFORE carla_ownership_guard.__exit__ cleans up
        raw_client = carla.Client(host, port)
        raw_client.set_timeout(5.0)
        raw_world = raw_client.get_world()
        sync_after = bool(raw_world.get_settings().synchronous_mode)
        if not sync_after:
            raw_world.wait_for_tick(5.0)

        owned_after = carla_ownership_guard.list_owned_actors(world=raw_world)
        leaked_veh = [a for a in owned_after if a.type_id.startswith("vehicle.")]
        leaked_sns = [a for a in owned_after if a.type_id.startswith("sensor.")]

        record_property("post_close_sync_mode", sync_after)
        record_property("post_close_leaked_vehicles", len(leaked_veh))
        record_property("post_close_leaked_sensors", len(leaked_sns))

        assert sync_after is False, "CarlaEnv.close() failed to revert synchronous_mode=False"
        assert len(leaked_veh) == 0 and len(leaked_sns) == 0, (
            f"CarlaEnv.close() leaked {len(leaked_veh)} vehicles and {len(leaked_sns)} listening sensors on the server"
        )


# ---------------------------------------------------------------------------
# Group 4: Live Scripted Rollout info-vs-obs Reward Audit
# ---------------------------------------------------------------------------


class TestLiveRolloutInfoVsObsRewardAudit:
    def test_scripted_rollout_obs_space_controls_and_info_vs_obs_reward_audit(
        self, map1_loaded_world, carla_ownership_guard, record_property, test_run_dir
    ):
        env = _make_env(map1_loaded_world, vehicles_count=30, max_steps=200, init_speed=0.0)
        obs, _ = env.reset(seed=303)

        speeds = []
        r_env_list = []
        r_obs_list = []
        r_diff_non_inv = []
        lane_inv_steps = 0
        prox_mismatch_steps = 0
        control_race_lag_steps = 0
        prev_exec_act = None
        terminated = False

        for _ in range(150):
            prev_obs = obs
            raw_act = _scripted_lane_follower(obs, target_speed=6.0)
            obs, reward, term, trunc, info = env.step(raw_act)

            # 1. Observation validity & shape checks
            pres = np.asarray(obs["presence"])
            assert pres.shape == (25, 11)
            assert set(np.unique(pres).tolist()).issubset({0, 1, 2, 9})
            for key, arr in obs.items():
                assert np.all(np.isfinite(np.asarray(arr))), f"Non-finite observation in key {key}"

            # 2. Control parity:
            #   - VehicleController.control must match info["executed_action"] on 100% of steps
            #   - obs control fields must match ego.get_control() on 100% of steps
            #   - ego.get_control() matches current executed_action (or 1-tick prev_exec_act on rare
            #     CARLA async apply_control vs world.tick() TCP race; tracked in control_race_lag_steps)
            exec_act = np.asarray(info["executed_action"], dtype=np.float32)
            vc_ctrl = env.vehicle_controller.control
            assert vc_ctrl.throttle == pytest.approx(float(exec_act[0]), abs=1e-4)
            assert vc_ctrl.brake == pytest.approx(float(exec_act[1]), abs=1e-4)
            assert vc_ctrl.steer == pytest.approx(float(exec_act[2]), abs=1e-4)

            ctrl = env.ego_vehicle.get_control()
            assert float(obs["throttle"][0]) == pytest.approx(float(ctrl.throttle), abs=1e-4)
            assert float(obs["brake"][0]) == pytest.approx(float(ctrl.brake), abs=1e-4)
            assert float(obs["steering_angle"][0]) == pytest.approx(float(ctrl.steer), abs=1e-4)

            obs_ctrl_vec = np.array(
                [float(obs["throttle"][0]), float(obs["brake"][0]), float(obs["steering_angle"][0])],
                dtype=np.float32,
            )
            matches_curr = bool(np.allclose(obs_ctrl_vec, exec_act, atol=1e-3))
            matches_prev = prev_exec_act is not None and bool(np.allclose(obs_ctrl_vec, prev_exec_act, atol=1e-3))
            if not matches_curr:
                assert matches_prev, (
                    f"obs control {obs_ctrl_vec.tolist()} matched neither current executed_action "
                    f"{exec_act.tolist()} nor previous {prev_exec_act.tolist() if prev_exec_act is not None else None}"
                )
                control_race_lag_steps += 1
            prev_exec_act = exec_act.copy()

            # 3. Online info-mode reward must match env.step return value exactly
            r_info, m_info = compile_reward(info, general_config, mode="info", is_tensor=False)
            assert float(reward) == pytest.approx(float(r_info), abs=1e-5)

            # 4. Empirical comparison against offline obs-mode reward recompilation
            obs_r_dict = _obs_to_reward_dict(obs, prev_obs, term)
            r_obs, m_obs = compile_reward(obs_r_dict, general_config, mode="obs", is_tensor=False)

            speeds.append(float(obs["ego_speed_x"][0]))
            r_env_list.append(float(reward))
            r_obs_list.append(float(r_obs))
            if info.get("is_lane_invaded", 0) == 1:
                lane_inv_steps += 1
            else:
                r_diff_non_inv.append(abs(float(reward) - float(r_obs)))
            if abs(float(m_info.get("penalty_proximity", 0.0)) - float(m_obs.get("penalty_proximity", 0.0))) > 0.05:
                prox_mismatch_steps += 1

            if term or trunc:
                terminated = bool(term)
                break

        steps_run = len(r_env_list)
        r_env_arr = np.asarray(r_env_list, dtype=np.float32)
        r_obs_arr = np.asarray(r_obs_list, dtype=np.float32)
        diffs = np.abs(r_env_arr - r_obs_arr)

        # Save lightweight trace into gitignored extra_stats/test_runs/<timestamp>/ (never experiments/)
        trace_path = test_run_dir / "live_rollout_reward_audit.npz"
        np.savez_compressed(
            trace_path,
            speeds=np.asarray(speeds, dtype=np.float32),
            reward_info=r_env_arr,
            reward_obs=r_obs_arr,
        )

        record_property("rollout_steps", steps_run)
        record_property("rollout_terminated", terminated)
        record_property("rollout_mean_speed_ms", round(float(np.mean(speeds)), 3))
        record_property("rollout_lane_invasion_steps", lane_inv_steps)
        record_property("info_vs_obs_reward_mae", round(float(np.mean(diffs)), 4))
        record_property("info_vs_obs_reward_max_diff", round(float(np.max(diffs)), 4))
        record_property(
            "info_vs_obs_non_invasion_mae",
            round(float(np.mean(r_diff_non_inv)), 4) if r_diff_non_inv else 0.0,
        )
        record_property("info_vs_obs_proximity_mismatch_steps", prox_mismatch_steps)
        record_property("control_async_race_lag_steps", control_race_lag_steps)

        assert steps_run >= 40, f"Scripted lane-follower terminated too early at step {steps_run}"
        assert float(np.mean(speeds)) > 1.5, f"Scripted follower failed to cruise: mean_speed={np.mean(speeds):.2f} m/s"
        assert control_race_lag_steps <= max(3, int(0.05 * steps_run)), (
            f"Too many 1-tick apply_control race lags: {control_race_lag_steps}/{steps_run}"
        )


# ---------------------------------------------------------------------------
# Group 5: Seed Determinism (Empty Map & 30-NPC Traffic Manager)
# ---------------------------------------------------------------------------


class TestLiveSeedDeterminism:
    def test_seed_determinism_empty_map_spawns_and_trajectory(
        self, map1_loaded_world, carla_ownership_guard
    ):
        env = _make_env(map1_loaded_world, vehicles_count=0, max_steps=100, init_speed=0.0, random_ego_spawn=True)

        runs = []
        for _ in range(2):
            env.reset(seed=42)
            tr0 = env.ego_vehicle.get_transform()
            init_pose = (tr0.location.x, tr0.location.y, tr0.rotation.yaw)
            for _ in range(25):
                _, _, term, _, _ = env.step(np.array([0.40, 0.0, 0.05], dtype=np.float32))
                if term:
                    break
            trf = env.ego_vehicle.get_transform()
            final_pose = (trf.location.x, trf.location.y, _ego_speed_ms(env.ego_vehicle))
            runs.append((init_pose, final_pose))

        (x0_a, y0_a, yaw0_a), (xf_a, yf_a, vf_a) = runs[0]
        (x0_b, y0_b, yaw0_b), (xf_b, yf_b, vf_b) = runs[1]

        assert math.hypot(x0_a - x0_b, y0_a - y0_b) < 1e-3
        assert abs(yaw0_a - yaw0_b) < 1e-2
        assert math.hypot(xf_a - xf_b, yf_a - yf_b) < 0.05
        assert abs(vf_a - vf_b) < 0.05

    def test_seed_determinism_with_traffic_initial_spawns_and_multistep_tm(
        self, map1_loaded_world, carla_ownership_guard, record_property
    ):
        """
        Strict contract: `CarlaEnv.reset(seed=42)` itself (with zero manual Traffic Manager
        seeding in the test) must establish reproducible initial spawns AND reproducible
        multi-step NPC trajectories under synchronous mode (`dt=0.05`, substepping).
        """
        env = _make_env(
            map1_loaded_world,
            vehicles_count=30,
            max_steps=200,
            init_speed=0.0,
            random_ego_spawn=True,
            random_vehicle_spawn=True,
        )
        settings = env.world.get_settings()
        assert settings.synchronous_mode is True
        assert settings.fixed_delta_seconds == pytest.approx(0.05)
        assert settings.substepping is True

        run_results = []
        for _ in range(2):
            obs, _ = env.reset(seed=42)
            ego_tr0 = env.ego_vehicle.get_transform()
            npc_init = [(v.get_transform().location.x, v.get_transform().location.y) for v in env.vehicles]

            steps_taken = 0
            for _ in range(160):  # 160 * 0.05s = 8.0s sim time (NPCs traverse map1 junctions)
                act = _scripted_lane_follower(obs, target_speed=5.0)
                obs, _, term, _, _ = env.step(act)
                steps_taken += 1
                if term:
                    break

            ego_trf = env.ego_vehicle.get_transform()
            npc_final = [(v.get_transform().location.x, v.get_transform().location.y) for v in env.vehicles]
            run_results.append(
                {
                    "ego_init": (ego_tr0.location.x, ego_tr0.location.y, ego_tr0.rotation.yaw),
                    "ego_final": (ego_trf.location.x, ego_trf.location.y),
                    "npc_init": npc_init,
                    "npc_final": npc_final,
                    "steps": steps_taken,
                }
            )

        r1, r2 = run_results
        assert len(r1["npc_init"]) == len(r2["npc_init"]) >= 25

        init_npc_diffs = [
            math.hypot(x1 - x2, y1 - y2)
            for (x1, y1), (x2, y2) in zip(r1["npc_init"], r2["npc_init"])
        ]
        final_npc_diffs = [
            math.hypot(x1 - x2, y1 - y2)
            for (x1, y1), (x2, y2) in zip(r1["npc_final"], r2["npc_final"])
        ]
        init_max_diff = max(init_npc_diffs)
        final_max_npc_diff = max(final_npc_diffs)
        final_ego_diff = math.hypot(
            r1["ego_final"][0] - r2["ego_final"][0],
            r1["ego_final"][1] - r2["ego_final"][1],
        )

        record_property("tm_spawn_count", len(r1["npc_init"]))
        record_property("tm_ticks_run", [r1["steps"], r2["steps"]])
        record_property("tm_init_max_diff_m", round(init_max_diff, 5))
        record_property("tm_final_max_npc_diff_m", round(final_max_npc_diff, 4))
        record_property("tm_final_ego_diff_m", round(final_ego_diff, 4))

        # Initial spawns must be deterministic
        assert init_max_diff < 1e-3, f"Initial NPC spawns differed across seed=42: {init_max_diff:.4f}m"
        assert math.hypot(r1["ego_init"][0] - r2["ego_init"][0], r1["ego_init"][1] - r2["ego_init"][1]) < 1e-3

        # Multi-step Traffic Manager trajectories must also be deterministic
        assert final_max_npc_diff < 0.25 and final_ego_diff < 0.10, (
            f"Traffic Manager multi-step trajectories diverged across identical env.reset(seed=42) runs: "
            f"max_npc_diff={final_max_npc_diff:.3f}m, ego_diff={final_ego_diff:.3f}m "
            "(CarlaEnv.reset does not call tm.set_random_device_seed)"
        )
