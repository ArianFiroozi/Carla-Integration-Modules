"""
100% offline unit & contract tests for `CarlaEnv`, `VehicleController`, spawners
(`PedstrianSpawner`, `EgoVehicleSpawner`, `VehicleSpawner`), and `LaneAngle` using
the lightweight `tests/fake_carla.py` harness (no running CARLA server required).
"""

import math
import random
import warnings

import numpy as np
import pytest

from CarlaEnv.ObjectSpawn.PedstrianSpawner import spawn_pedestrians, step_peds
from CarlaEnv.ObservationAdaptors.LaneAngle import compute_lane_angle
from CarlaEnv.VehicleControl.VehicleController import VehicleController
from CarlaEnv.env import CarlaEnv
from tests.factories import make_reward_cfg
from tests.fake_carla import (
    FakeActor,
    FakeBlueprintLibrary,
    FakeClient,
    FakeCollisionEvent,
    FakeControl,
    FakeLocation,
    FakeMap,
    FakeRotation,
    FakeTransform,
    FakeVector3D,
    FakeWorld,
)


def _make_offline_env(tmp_path, world=None, **kwargs):
    client = FakeClient(world=world)
    defaults = dict(
        map_path="",
        walkers_count=0,
        vehicles_count=0,
        max_steps=50,
        init_speed=0.0,
        action_mode="continuous",
        random_ego_spawn=True,
        random_vehicle_spawn=True,
        no_rendering=True,
        client=client,
        runtime_dir=tmp_path / "runtime",
    )
    defaults.update(kwargs)
    env = CarlaEnv(**defaults)
    return env, client


@pytest.mark.unit
class TestCarlaEnvOfflineContracts:
    def test_carla_env_executed_action_respects_new_action_mode_override(self, tmp_path):
        """Regression test: `info['executed_action']` must check local `action_mode` override."""
        env, _ = _make_offline_env(tmp_path, action_mode="continuous")
        env.reset(seed=1)

        _, _, _, _, info_cont = env.step(np.array([0.10, 0.0, 0.2], dtype=np.float32))
        assert "executed_action" in info_cont
        np.testing.assert_allclose(info_cont["executed_action"], [0.13, 0.0, 0.2], atol=1e-5)

        # DAgger takeover: continuous env stepped with discrete override must NOT emit continuous executed_action
        _, _, _, _, info_disc = env.step([0, 3], new_action_mode="discrete")
        assert "executed_action" not in info_disc
        env.close()

    def test_carla_env_transient_single_tick_failure_recovers_with_fresh_reset_obs(self, tmp_path):
        """Regression test: a single transient tick failure returns fresh reset_obs + truncated=True."""
        env, client = _make_offline_env(tmp_path, action_mode="continuous")
        env.reset(seed=2)
        env.ego_vehicle._velocity = FakeVector3D(8.5, 0.0, 0.0)

        # Fail the single world.tick() inside step(), while reset()'s ticks succeed
        client.get_world().tick_failures_remaining = 1
        obs, reward, terminated, truncated, info = env.step(np.array([0.4, 0.0, 0.0], dtype=np.float32))

        assert reward == 0.0
        assert terminated is False and truncated is True
        assert info == {"tick_failed_recovery": True}
        # Freshly spawned ego after reset() starts at 0 m/s, NOT stale 8.5 m/s prev_obs
        assert float(obs["ego_speed_x"][0]) == pytest.approx(0.0, abs=1e-5)
        env.close()

    def test_carla_env_wedged_server_reaches_3x_guard_when_reset_ticks_also_fail(self, tmp_path):
        """
        Strict contract: when the CARLA server is wedged (`world.tick()` fails repeatedly),
        `CarlaEnv.step()` must increment `_tick_fail_count` up to the 3x wedged-server guard
        (`RuntimeError: ... 3x in a row`) rather than crashing unprotected inside `self.reset()`
        on the very first failure.
        """
        env, client = _make_offline_env(tmp_path, action_mode="continuous")
        env.reset(seed=3)
        client.get_world().always_fail_ticks = True

        # Attempts 1 & 2 should not crash with an unhandled raw CARLA tick error before hitting 3x guard
        raised_3x = False
        for attempt in range(3):
            try:
                env.step(np.array([0.3, 0.0, 0.0], dtype=np.float32))
            except RuntimeError as exc:
                if "3x in a row" in str(exc):
                    raised_3x = True
                    assert attempt == 2, f"3x guard fired early on attempt {attempt + 1}"
                    break
                pytest.fail(
                    f"Unhandled error bypassed the 3x wedged-server guard on attempt {attempt + 1}: {exc}"
                )
        assert raised_3x, "Expected RuntimeError('... 3x in a row ...') on the 3rd consecutive tick failure"

        # If a transient 2-tick outage breaks both step() and its recovery reset(), the next
        # step after ticks resume must cleanly respawn ego and return a valid recovery obs.
        env2, client2 = _make_offline_env(tmp_path / "recover", action_mode="continuous")
        env2.reset(seed=30)
        client2.get_world().tick_failures_remaining = 2
        obs1, rew1, term1, trunc1, info1 = env2.step(np.array([0.3, 0.0, 0.0], dtype=np.float32))
        assert rew1 == 0.0 and term1 is False and trunc1 is True and info1 == {"tick_failed_recovery": True}
        assert obs1 is not None and env2.ego_vehicle is None

        obs2, rew2, term2, trunc2, info2 = env2.step(np.array([0.3, 0.0, 0.0], dtype=np.float32))
        assert rew2 == 0.0 and term2 is False and trunc2 is True and info2 == {"tick_failed_recovery": True}
        assert env2.ego_vehicle is not None and env2.ego_vehicle.is_alive
        assert env2.observation_space.contains(obs2)
        env2.close()

    def test_carla_env_autopilot_and_dagger_keep_vehicle_controller_controls_in_sync(self, tmp_path):
        """
        Strict contract:
          1. Autopilot (`env.step(None)`) must sync `vehicle_controller.control` from `ego.get_control()`
             so `info['steer_change']` and `info['throttle_change']` are nonzero when autopilot acts.
          2. DAgger takeover (`new_action_mode='discrete'` after an overlapping continuous AI step)
             must NOT leave stale `raw_throttle`/`raw_brake` charging phantom `is_pedal_overlap=1`.
        """
        env, _ = _make_offline_env(tmp_path, action_mode="continuous")
        env.reset(seed=4)

        # 1. Autopilot step: ego applies steering & throttle externally (Traffic Manager)
        env.ego_vehicle._control = FakeControl(throttle=0.5, brake=0.0, steer=0.35, reverse=False)
        _, _, _, _, info_auto = env.step(None)
        assert info_auto["throttle_change"] == pytest.approx(0.5, abs=1e-5), (
            f"Autopilot env.step(None) reported stale throttle_change={info_auto['throttle_change']} (expected 0.5)"
        )
        assert info_auto["steer_change"] == pytest.approx(0.35, abs=1e-5), (
            f"Autopilot env.step(None) reported stale steer_change={info_auto['steer_change']} (expected 0.35)"
        )

        # Subsequent autopilot step measures delta from the previous autopilot control
        env.ego_vehicle._control = FakeControl(throttle=0.2, brake=0.0, steer=0.15, reverse=False)
        _, _, _, _, info_auto_2 = env.step(None)
        assert info_auto_2["throttle_change"] == pytest.approx(0.3, abs=1e-5)
        assert info_auto_2["steer_change"] == pytest.approx(0.2, abs=1e-5)

        # 2. DAgger takeover: continuous step with pedal overlap followed by clean discrete human step
        env.step(np.array([0.5, 0.4, 0.0], dtype=np.float32))
        _, _, _, _, info_human = env.step([0, 3], new_action_mode="discrete")
        assert info_human["is_pedal_overlap"] == 0, (
            "Discrete DAgger takeover inherited stale raw_throttle/raw_brake pedal overlap from prior continuous AI step"
        )

        # Autopilot step after continuous pedal overlap also clears stale raw_throttle/raw_brake
        env.step(np.array([0.5, 0.4, 0.0], dtype=np.float32))
        env.ego_vehicle._control = FakeControl(throttle=0.4, brake=0.0, steer=0.0, reverse=False)
        _, _, _, _, info_auto_clean = env.step(None)
        assert info_auto_clean["is_pedal_overlap"] == 0
        env.close()

    def test_carla_env_reset_clears_settling_tick_sensor_flags_and_accepts_options(self, tmp_path):
        """
        Strict contract:
          1. `CarlaEnv.reset(seed=..., options=...)` must follow the Gymnasium API signature.
          2. Collision / lane-invasion sensor events firing during `reset()`'s settling tick must
             be cleared before `reset()` returns so step 1 does not start with a phantom crash/invasion.
        """
        world = FakeWorld()
        env, _ = _make_offline_env(tmp_path, world=world, action_mode="continuous")

        def _fire_sensors_on_settling_tick(w: FakeWorld):
            for a in w.get_actors():
                if a.type_id == "sensor.other.collision":
                    a.emit(FakeCollisionEvent(other_actor=None))
                elif a.type_id == "sensor.other.lane_invasion":
                    a.emit(object())

        world.on_tick = _fire_sensors_on_settling_tick
        try:
            env.reset(seed=5, options={})
        except TypeError as exc:
            pytest.fail(f"CarlaEnv.reset() violates Gymnasium signature (missing options=None): {exc}")

        world.on_tick = None
        assert env.vehicle_controller.collision_happened is False
        assert env.vehicle_controller.lane_invaded is False
        assert env.vehicle_controller.last_collision is None
        _, _, terminated, _, info = env.step(np.array([0.2, 0.0, 0.0], dtype=np.float32))
        assert terminated is False and info["is_terminal_crash"] == 0, (
            "Settling-tick collision during reset() leaked into step 1 as an immediate crash"
        )
        assert info["is_lane_invaded"] == 0, (
            "Settling-tick lane invasion during reset() leaked into step 1"
        )
        env.close()

    def test_carla_env_observation_space_contains_returned_obs(self, tmp_path):
        """
        Strict contract: observations returned by `CarlaEnv.reset()` / `step()` must satisfy
        `env.observation_space.contains(obs)` (correct dtypes incl. float32 `traffic_signs`
        and `lane_angle` wrapped within `[-pi, pi]`).
        """
        world = FakeWorld(world_map=FakeMap(road_yaw_deg=179.0))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", UserWarning)
            env, _ = _make_offline_env(tmp_path, world=world, action_mode="continuous")
            reset_obs, _ = env.reset(seed=6)
            assert env.observation_space.contains(reset_obs), (
                "Observation returned by reset() failed env.observation_space.contains(obs)"
            )
            # Put ego across the +-180 deg seam relative to road_yaw=179 deg
            env.ego_vehicle._transform.rotation.yaw = -179.0
            obs, _, _, _, _ = env.step(np.array([0.2, 0.0, 0.0], dtype=np.float32))
            assert env.observation_space.contains(obs), "Returned obs failed env.observation_space.contains(obs)"

        assert not caught, f"Unexpected Gymnasium warnings: {[str(w.message) for w in caught]}"
        assert isinstance(obs["speed_x"], np.ndarray) and obs["speed_x"].dtype == np.float32
        assert isinstance(obs["speed_y"], np.ndarray) and obs["speed_y"].dtype == np.float32
        assert isinstance(obs["presence"], np.ndarray) and obs["presence"].dtype == np.int64
        assert obs["traffic_signs"].dtype == np.float32, (
            f"obs['traffic_signs'] has dtype {obs['traffic_signs'].dtype}, expected float32"
        )
        assert -math.pi <= float(obs["lane_angle"][0]) <= math.pi, (
            f"obs['lane_angle'] = {float(obs['lane_angle'][0]):.4f} outside [-pi, pi]"
        )
        env.close()


@pytest.mark.unit
class TestVehicleControllerAndSpawnersOffline:
    def test_vehicle_controller_exec_command_and_continuous_clipping(self):
        world = FakeWorld()
        ego = FakeActor(1, "vehicle.tesla.model3", world)
        world._actors.append(ego)
        vc = VehicleController(world, ego, cfg=make_reward_cfg())

        vc.exec_command(vc.speed_action_convertor(0))  # SPEED_UP
        assert vc.control.throttle > 0.0 and vc.control.brake == 0.0
        vc.exec_command(vc.turn_action_convertor(0))   # TURN_RIGHT
        assert vc.control.steer > 0.0
        vc.exec_command(vc.turn_action_convertor(3))   # GO_STRAIGHT
        assert vc.control.steer == 0.0
        vc.exec_command(vc.speed_action_convertor(2))  # STOP
        assert vc.control.throttle == 0.0 and vc.control.brake == 1.0

        vc.exec_continuous_command(1.5, -0.3, -2.0)
        assert vc.control.throttle == 1.0 and vc.control.brake == 0.0 and vc.control.steer == -1.0

    def test_vehicle_controller_collision_verdicts_and_callback_ordering(self):
        """
        Strict contract: `collision_callback` runs on CARLA's sensor thread and must populate
        `self.last_collision` BEFORE flipping `self.collision_happened = True`, so the main
        thread never observes `collision_happened=True` with `last_collision=None` (which
        misclassifies real collisions as `off_map_fall`).
        """
        world = FakeWorld()
        ego = FakeActor(1, "vehicle.tesla.model3", world, transform=FakeTransform(FakeLocation(0.0, 0.0, 0.5)))
        npc_front = FakeActor(2, "vehicle.audi.a2", world, transform=FakeTransform(FakeLocation(4.0, 0.0, 0.5)))
        world._actors.extend([ego, npc_front])
        vc = VehicleController(world, ego, cfg=make_reward_cfg())

        observed_flag_mid_callback = []
        ego.on_get_transform = lambda: observed_flag_mid_callback.append(vc.collision_happened)

        vc.sensor_c.emit(FakeCollisionEvent(other_actor=npc_front))
        ego.on_get_transform = None

        assert vc.collision_happened is True
        assert vc.last_collision is not None and vc.last_collision["verdict"] == "at_fault_front"
        assert observed_flag_mid_callback and observed_flag_mid_callback[0] is False, (
            "collision_callback set self.collision_happened=True BEFORE computing self.last_collision "
            "(sensor-thread race condition mislabels crashes as off_map_fall)"
        )

        # Verify remaining collision verdict classifications and exception-fallback ordering
        npc_rear = FakeActor(3, "vehicle.audi.a2", world, transform=FakeTransform(FakeLocation(-4.0, 0.0, 0.5)))
        npc_side = FakeActor(4, "vehicle.audi.a2", world, transform=FakeTransform(FakeLocation(0.2, 1.8, 0.5)))
        wall_obj = FakeActor(5, "static.wall", world, transform=FakeTransform(FakeLocation(3.0, 0.0, 0.5)))
        for other_actor, expected_verdict in (
            (npc_rear, "npc_rear_end"),
            (npc_side, "side_contact"),
            (wall_obj, "at_fault_static"),
        ):
            vc.collision_happened = False
            vc.last_collision = None
            vc.sensor_c.emit(FakeCollisionEvent(other_actor=other_actor))
            assert vc.collision_happened is True
            assert vc.last_collision is not None and vc.last_collision["verdict"] == expected_verdict

        # If forensics RPC fails mid-callback, fallback dict is still populated before flag flips
        vc.collision_happened = False
        vc.last_collision = None

        def _boom():
            assert vc.collision_happened is False
            raise RuntimeError("transient RPC error")

        ego.on_get_transform = _boom
        vc.sensor_c.emit(FakeCollisionEvent(other_actor=npc_front))
        ego.on_get_transform = None
        assert vc.collision_happened is True
        assert vc.last_collision == {"verdict": "unknown", "other_type": "unknown"}

    def test_vehicle_controller_lead_gap_invalidates_destroyed_npc_actor(self):
        """
        Strict contract: if one cached NPC actor is destroyed mid-episode, `_lead_vehicle_gap()`
        must skip/refresh dead actors rather than catching the exception and permanently returning 999.0.
        """
        world = FakeWorld()
        ego = FakeActor(1, "vehicle.tesla.model3", world, transform=FakeTransform(FakeLocation(0.0, 0.0, 0.5)))
        npc_dead = FakeActor(2, "vehicle.audi.a2", world, transform=FakeTransform(FakeLocation(20.0, 0.0, 0.5)))
        npc_live = FakeActor(3, "vehicle.audi.a2", world, transform=FakeTransform(FakeLocation(8.0, 0.0, 0.5)))
        world._actors.extend([ego, npc_dead, npc_live])
        vc = VehicleController(world, ego, cfg=make_reward_cfg())

        assert vc._lead_vehicle_gap() == pytest.approx(8.0, abs=1e-4)
        # Destroy the distant NPC mid-episode; the live NPC at 8m ahead must still be detected!
        npc_dead.destroy()
        gap_after = vc._lead_vehicle_gap()
        assert gap_after == pytest.approx(8.0, abs=1e-4), (
            f"Destroying one cached NPC broke _lead_vehicle_gap() for all remaining live NPCs (got {gap_after})"
        )
        assert all(a.is_alive for a in vc._nearby_vehicles)

        # Destroying all remaining NPCs must cleanly report clear road (999.0)
        npc_live.destroy()
        assert vc._lead_vehicle_gap() == 999.0
        assert vc._nearby_vehicles == []

    def test_pedestrian_spawner_filters_only_pedestrians_and_bounds_retries(self):
        """
        Strict contracts for `PedstrianSpawner.spawn_pedestrians`:
          1. Must filter `walker.pedestrian.*` and never spawn `controller.ai.walker`.
          2. Must terminate with bounded retries when all spawn points are occupied (never hang).
        """
        # 1. Blueprint library contains controller.ai.walker alongside pedestrians
        world = FakeWorld(blueprint_library=FakeBlueprintLibrary(["controller.ai.walker", "walker.pedestrian.0001"]))
        walkers = spawn_pedestrians(world, num_pedestrians=10, seed=0)
        assert all(w.type_id.startswith("walker.pedestrian.") for w in walkers), (
            f"spawn_pedestrians spawned non-pedestrian actor(s): {[w.type_id for w in walkers]}"
        )

        # 2. All spawn points occupied -> must terminate cleanly instead of infinite loop
        full_world = FakeWorld()
        full_world.spawn_always_fail = True
        full_world.max_try_spawn_calls = 200
        assert spawn_pedestrians(full_world, num_pedestrians=3, seed=0) == []
        assert spawn_pedestrians(full_world, num_pedestrians=0, seed=0) == []

    def test_step_peds_controls_newly_respawned_walker_not_destroyed_actor(self):
        """
        Strict contract: when a walker falls below z < -10 and is respawned in `step_peds`,
        control must be applied to the newly spawned walker (filtering only pedestrians,
        with bounded respawn retries).
        """
        world = FakeWorld(
            blueprint_library=FakeBlueprintLibrary(["controller.ai.walker", "walker.pedestrian.0001"])
        )
        fallen = FakeActor(1, "walker.pedestrian.0001", world, transform=FakeTransform(FakeLocation(0.0, 0.0, -15.0)))
        world._actors.append(fallen)
        walkers = [fallen]

        step_peds(world, walkers, rng=random.Random(0))
        new_walker = walkers[0]
        assert new_walker is not fallen and new_walker.is_alive
        assert new_walker.type_id.startswith("walker.pedestrian.")
        assert len(new_walker.applied_controls) == 1, (
            "step_peds applied WalkerControl to the destroyed old walker instead of the respawned new_guy"
        )

        # Bounded retries when respawn spawn points are all occupied (must not hang)
        blocked_world = FakeWorld()
        blocked_world.spawn_always_fail = True
        blocked_world.max_try_spawn_calls = 50
        stuck = FakeActor(
            2, "walker.pedestrian.0001", blocked_world, transform=FakeTransform(FakeLocation(0.0, 0.0, -15.0))
        )
        blocked_world._actors.append(stuck)
        step_peds(blocked_world, [stuck], rng=random.Random(0))
        assert len(stuck.applied_controls) == 0

        # Empty walkers list is a clean no-op
        step_peds(world, [], rng=random.Random(0))

    def test_lane_angle_wraps_output_within_minus_pi_to_pi(self):
        """
        Strict contract: `compute_lane_angle()` must return a wrapped heading difference
        in `[-pi, pi]` even when car and road headings straddle the +-180 deg seam.
        """
        r_rad = math.radians(179.0)
        c_rad = math.radians(-179.0)
        diff = compute_lane_angle((math.cos(c_rad), math.sin(c_rad)), (math.cos(r_rad), math.sin(r_rad)))
        assert -math.pi <= diff <= math.pi, (
            f"compute_lane_angle returned unwrapped angle {diff:.4f} rad outside [-pi, pi]"
        )
        assert diff == pytest.approx(math.radians(2.0), abs=1e-5)

        # Symmetric reverse seam crossing: road=-179 deg, car=+179 deg -> -2 deg
        diff_rev = compute_lane_angle((math.cos(r_rad), math.sin(r_rad)), (math.cos(c_rad), math.sin(c_rad)))
        assert -math.pi <= diff_rev <= math.pi
        assert diff_rev == pytest.approx(math.radians(-2.0), abs=1e-5)

        # Opposite headings (+180 deg) remain inside [-pi, pi]
        diff_opp = compute_lane_angle((-1.0, 0.0), (1.0, 0.0))
        assert -math.pi <= diff_opp <= math.pi
        assert abs(diff_opp) == pytest.approx(math.pi, abs=1e-5)
