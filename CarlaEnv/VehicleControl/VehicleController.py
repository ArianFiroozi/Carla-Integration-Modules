import carla
import json
import math
import numpy as np
from pathlib import Path
from config import general_config as config
from utils.reward_compiler import compile_reward
# The Progress Engine
TARGET_SPEED_MS = config.TARGET_SPEED_MS       
WEIGHT_PROGRESS = config.WEIGHT_PROGRESS         

# The Alignment Engine
WEIGHT_CENTERING = config.WEIGHT_CENTERING
LANE_ALPHA = config.LANE_ALPHA             
WEIGHT_HEADING = config.WEIGHT_HEADING         

# The Control Penalty (Shock Absorbers)
PENALTY_STEER_DELTA = config.PENALTY_STEER_DELTA     
PENALTY_THROTTLE_DELTA = config.PENALTY_THROTTLE_DELTA  
PENALTY_PEDAL_OVERLAP = config.PENALTY_PEDAL_OVERLAP  

# Terminals and Violations (Safety Net)
PENALTY_TERMINAL_CRASH =config.PENALTY_TERMINAL_CRASH
PENALTY_LANE_INVASION = config.PENALTY_LANE_INVASION
PENALTY_ROLLING_BACKWARD = config.PENALTY_ROLLING_BACKWARD
STALL_SPEED_THRESHOLD = config.STALL_SPEED_THRESHOLD
PENALTY_STALLING = config.PENALTY_STALLING

# ==============================================================================
# ACTION SPACE CONSTANTS
# ==============================================================================
SPEED_UP = 0
SPEED_DOWN = 1
STOP = 2
REVERSE = 3
CONSTANT = 4

TURN_RIGHT = 0
TURN_LEFT = 1
DO_NOT_TURN = 2
GO_STRAIGHT = 3

THROTTLE_STEP = 0.05        
MAX_THROTTLE = 1.0         
BRAKE_TAP = 0.10            
BRAKE_FULL = 1.00           
REVERSE_THROTTLE = 0.30     

STEER_STEP = 0.05           
MAX_STEER = 1.0         


def compute_lead_vehicle_gap(
    ego_loc_xy,
    ego_fwd_xy,
    other_locs_xy,
    lat_halfwidth=config.PROXIMITY_LAT_HALFWIDTH_M,
    max_dist=30.0,
):
    """
    Pure math helper computing center-to-center longitudinal distance (m) to the
    nearest vehicle ahead inside |lateral| < lat_halfwidth. Returns 999.0 if clear.
    """
    ex, ey = float(ego_loc_xy[0]), float(ego_loc_xy[1])
    fx, fy = float(ego_fwd_xy[0]), float(ego_fwd_xy[1])
    best = None
    for ox, oy in other_locs_xy:
        dx, dy = ox - ex, oy - ey
        lon = dx * fx + dy * fy
        lat = -dx * fy + dy * fx
        if 0.0 < lon < max_dist and abs(lat) < lat_halfwidth:
            if best is None or lon < best:
                best = lon
    return float(best) if best is not None else 999.0


def compute_road_relative_pose(
    vehicle_loc_xy,
    car_fwd_xy,
    wp_loc_xy,
    wp_fwd_xy,
    next_wp_fwd_xy=None,
):
    """
    Pure math helper computing road-frame lateral offset, wrapped lane angle,
    lateral side label, and optional 10 m curvature in degrees.
    """
    dx = float(vehicle_loc_xy[0]) - float(wp_loc_xy[0])
    dy = float(vehicle_loc_xy[1]) - float(wp_loc_xy[1])
    wfx, wfy = float(wp_fwd_xy[0]), float(wp_fwd_xy[1])
    cfx, cfy = float(car_fwd_xy[0]), float(car_fwd_xy[1])

    # In CARLA's left-handed frame, right unit vector is (-wp_fwd.y, wp_fwd.x).
    lat_offset = -dx * wfy + dy * wfx
    car_yaw = math.atan2(cfy, cfx)
    road_yaw = math.atan2(wfy, wfx)
    lane_angle = ((car_yaw - road_yaw + math.pi) % (2.0 * math.pi)) - math.pi

    if lat_offset > 0.35:
        side = "right"
    elif lat_offset < -0.35:
        side = "left"
    else:
        side = "center"

    out = {
        "lane_offset_m": round(float(lat_offset), 2),
        "lane_angle_rad": round(float(lane_angle), 3),
        "lateral_side": side,
    }
    if next_wp_fwd_xy is not None:
        n_yaw = math.atan2(float(next_wp_fwd_xy[1]), float(next_wp_fwd_xy[0]))
        curv_rad = ((n_yaw - road_yaw + math.pi) % (2.0 * math.pi)) - math.pi
        out["road_curvature_deg_10m"] = round(float(math.degrees(curv_rad)), 1)
    return out


class VehicleController():
    def __init__(self, world, vehicle=None, cfg=None):
        self.world = world
        self.cfg = cfg if cfg is not None else config
        self.blueprint_library = world.get_blueprint_library()
        self.vehicle = vehicle
        if vehicle is not None:
            self.__init_control()
        else:
            self.__spawn_vehicle()
        self.__init_reward_sensors()

        # State trackers for smoothness penalties
        self.prev_steer = 0.0
        self.prev_throttle = 0.0
        # Per-episode cache of other vehicles for the lead-gap scan (the controller is
        # recreated on every env.reset, so the actor list is stable for its lifetime)
        self._nearby_vehicles = None
        # Raw (pre-exclusivity) policy pedals; env.step sets these each tick so the reward can
        # punish a throttle+brake hedge before the env zeroes the throttle.
        self.raw_throttle = 0.0
        self.raw_brake = 0.0

    def __init_control(self):
        self.control = carla.VehicleControl()
        self.control.throttle = 0.0
        self.control.steer = 0.0
        self.control.brake = 0.0

    def __spawn_vehicle(self):
        try:
            vehicle_bp = self.blueprint_library.filter('vehicle.tesla.model3')[0]
            spawn_point = self.world.get_map().get_spawn_points()[0]
            spawn_point.rotation.yaw += 180
            self.vehicle = self.world.spawn_actor(vehicle_bp, spawn_point)
            self.__init_control()
        except:
            print("Unknown error occured during spawn")

    def __init_reward_sensors(self):
        blueprint_library = self.world.get_blueprint_library()

        self.collision_happened = False
        self.lane_invaded = False
        self.last_collision = None   # forensics dict describing the most recent impact

        def collision_callback(event):
            # COLLISION FORENSICS (headless debugging): classify who caused the impact so the
            # episode JSONs distinguish at-fault crashes (policy's problem) from NPC-caused
            # ones (environment's problem). Runs on the sensor thread — never raise from here.
            # Populate `self.last_collision` BEFORE flipping `self.collision_happened = True`
            # so the main thread never observes a collision with `last_collision=None`.
            try:
                other = event.other_actor
                other_type = other.type_id if other is not None else "unknown"
                ego_tr = self.vehicle.get_transform()
                fwd = ego_tr.get_forward_vector()
                eloc = ego_tr.location
                oloc = other.get_location() if other is not None else eloc
                dx, dy = oloc.x - eloc.x, oloc.y - eloc.y
                lon = dx * fwd.x + dy * fwd.y   # impact source position along ego heading
                vel = self.vehicle.get_velocity()
                ego_speed = (vel.x ** 2 + vel.y ** 2 + vel.z ** 2) ** 0.5
                imp = getattr(event, "normal_impulse", None)
                imp_mag = ((imp.x ** 2 + imp.y ** 2 + imp.z ** 2) ** 0.5) if imp is not None else None

                if not other_type.startswith("vehicle."):
                    verdict = "at_fault_static"   # wall / pole / off-road object: lane-keeping failure
                elif lon > 1.0:
                    verdict = "at_fault_front"    # we drove into a vehicle ahead: following/merging failure
                elif lon < -1.0:
                    verdict = "npc_rear_end"      # a vehicle drove into our rear: likely blameless
                else:
                    verdict = "side_contact"      # lateral scrape: lane-change conflict, ambiguous

                road_ctx = self._compute_road_context(eloc, ego_tr, ego_speed=ego_speed)
                self.last_collision = {
                    "verdict": verdict,
                    "other_type": other_type,
                    "impact_lon_m": round(float(lon), 2),
                    "impulse_mag": round(float(imp_mag), 1) if imp_mag is not None else None,
                    "ego_speed_ms": round(float(ego_speed), 2),
                    "loc_x": round(float(eloc.x), 1),
                    "loc_y": round(float(eloc.y), 1),
                    **road_ctx,
                }
            except Exception:
                self.last_collision = {"verdict": "unknown", "other_type": "unknown"}
            finally:
                self.collision_happened = True

        def lane_callback(event):
            self.lane_invaded = True

        collision_sensor = blueprint_library.find('sensor.other.collision')
        lane_sensor = blueprint_library.find('sensor.other.lane_invasion')

        self.sensor_c = self.world.spawn_actor(collision_sensor, carla.Transform(), attach_to=self.vehicle)
        self.sensor_l = self.world.spawn_actor(lane_sensor, carla.Transform(), attach_to=self.vehicle)

        self.sensor_c.listen(collision_callback)
        self.sensor_l.listen(lane_callback)


    def get_reward(self, observation=None):
        info = {}

        # --- TELEMETRY GATHERING ---
        velocity = self.vehicle.get_velocity()
        transform = self.vehicle.get_transform()
        car_forward = transform.get_forward_vector()
        
        waypoint = self.world.get_map().get_waypoint(self.vehicle.get_location())
        wp_forward = waypoint.transform.get_forward_vector()
        lane_center = waypoint.transform.location
        vehicle_loc = self.vehicle.get_location()

        # --- POPULATE RAW FACTS  ---
        # Terminals & Violations
        info['is_terminal_crash'] = int(self.collision_happened or vehicle_loc.z <= -5)
        info['is_lane_invaded'] = int(self.lane_invaded)
        # Judge pedal overlap on the RAW policy action (before the env zeroed the throttle), so
        # the agent is punished for the throttle+brake hedge instead of escaping it for free.
        info['is_pedal_overlap'] = int(self.raw_throttle > 0.1 and self.raw_brake > 0.1)
        
        # Vectors (Saved as raw lists/arrays)
        info['velocity_x'] = float(velocity.x)
        info['velocity_y'] = float(velocity.y)
        info['velocity_z'] = float(velocity.z)
        
        info['car_forward_x'] = float(car_forward.x)
        info['car_forward_y'] = float(car_forward.y)
        info['car_forward_z'] = float(car_forward.z)
        
        info['road_forward_x'] = float(wp_forward.x)
        info['road_forward_y'] = float(wp_forward.y)
        
        # Positions
        info['vehicle_loc_x'] = float(vehicle_loc.x)
        info['vehicle_loc_y'] = float(vehicle_loc.y)
        info['lane_center_x'] = float(lane_center.x)
        info['lane_center_y'] = float(lane_center.y)
        
        # Controls
        info['steer_change'] = float(abs(self.control.steer - self.prev_steer))
        info['throttle_change'] = float(abs(self.control.throttle - self.prev_throttle))

        # Proximity shaping input: center-to-center distance to the nearest vehicle in the
        # forward ego-lane corridor (see PROXIMITY_* in general_config). 999 = nothing ahead.
        info['lead_gap_m'] = self._lead_vehicle_gap()

        # Attach collision forensics on the terminal step (see collision_callback)
        if info['is_terminal_crash'] == 1:
            if self.last_collision is not None:
                info['collision_forensics'] = dict(self.last_collision)
            else:
                ego_speed = (velocity.x ** 2 + velocity.y ** 2 + velocity.z ** 2) ** 0.5
                road_ctx = self._compute_road_context(vehicle_loc, transform, ego_speed=ego_speed)
                info['collision_forensics'] = {
                    "verdict": "unknown",
                    "other_type": "off_map_fall",
                    "ego_speed_ms": round(float(ego_speed), 2),
                    "loc_x": round(float(vehicle_loc.x), 1),
                    "loc_y": round(float(vehicle_loc.y), 1),
                    **road_ctx,
                }
            self.last_collision = None

        # --- RESET SENSORS & STATE ---
        if info['is_terminal_crash'] == 1:
            self.collision_happened = False
            self.lane_invaded = False
        if info['is_lane_invaded'] == 1:
            self.lane_invaded = False
            
        self.prev_steer = self.control.steer
        self.prev_throttle = self.control.throttle

        # --- CALL THE COMPILER ---
        reward , _ = compile_reward(info, self.cfg, is_tensor=False)
        
        return reward, info

    def _compute_road_context(self, vehicle_loc, ego_transform, ego_speed=None):
        """
        Compute road-relative terminal forensics (called ONLY on crash/fall steps).
        Returns lateral offset/side in road frame, heading error, z, yaw, and 10m road curvature.
        """
        ctx = {
            "loc_z": round(float(vehicle_loc.z), 2),
            "yaw_deg": round(float(ego_transform.rotation.yaw), 1),
        }
        if ego_speed is not None:
            ctx["ego_speed_ms"] = round(float(ego_speed), 2)
        try:
            world_map = self.world.get_map()
            wp = world_map.get_waypoint(vehicle_loc, project_to_road=True)
            if wp is not None:
                wp_loc = wp.transform.location
                wp_fwd = wp.transform.get_forward_vector()
                car_fwd = ego_transform.get_forward_vector()
                next_wps = wp.next(10.0)
                next_fwd_xy = None
                if next_wps:
                    n_fwd = next_wps[0].transform.get_forward_vector()
                    next_fwd_xy = (n_fwd.x, n_fwd.y)
                ctx.update(
                    compute_road_relative_pose(
                        (vehicle_loc.x, vehicle_loc.y),
                        (car_fwd.x, car_fwd.y),
                        (wp_loc.x, wp_loc.y),
                        (wp_fwd.x, wp_fwd.y),
                        next_wp_fwd_xy=next_fwd_xy,
                    )
                )
        except Exception:
            pass
        return ctx
    def _refresh_nearby_vehicles(self):
        """Populate cached non-ego live vehicle handles from the world."""
        self._nearby_vehicles = [
            a for a in self.world.get_actors().filter("vehicle.*")
            if a.id != self.vehicle.id and getattr(a, "is_alive", True)
        ]

    def _lead_vehicle_gap(self, max_dist=30.0):
        """
        Center-to-center longitudinal distance (m) to the nearest other vehicle inside the
        forward corridor (|lateral| < PROXIMITY_LAT_HALFWIDTH_M). Returns 999.0 when the
        corridor is clear (beyond max_dist the proximity penalty is zero anyway).
        """
        try:
            if self._nearby_vehicles is None:
                self._refresh_nearby_vehicles()
            if not self._nearby_vehicles:
                return 999.0

            tr = self.vehicle.get_transform()
            loc = tr.location
            fwd = tr.get_forward_vector()

            other_locs = []
            stale_cache = False
            for v in self._nearby_vehicles:
                if not getattr(v, "is_alive", True):
                    stale_cache = True
                    continue
                try:
                    v_loc = v.get_location()
                    other_locs.append((v_loc.x, v_loc.y))
                except Exception:
                    stale_cache = True

            if stale_cache:
                self._refresh_nearby_vehicles()
                other_locs = []
                for v in self._nearby_vehicles:
                    try:
                        v_loc = v.get_location()
                        other_locs.append((v_loc.x, v_loc.y))
                    except Exception:
                        continue

            if not other_locs:
                return 999.0

            return compute_lead_vehicle_gap(
                (loc.x, loc.y),
                (fwd.x, fwd.y),
                other_locs,
                lat_halfwidth=self.cfg.PROXIMITY_LAT_HALFWIDTH_M,
                max_dist=max_dist,
            )
        except Exception:
            self._nearby_vehicles = None
            return 999.0   # actor churn mid-query: no penalty rather than a crashed step

    # ==============================================================================
    # ACTION EXECUTION METHODS
    # ==============================================================================

    def speed_action_convertor(self, speed_action):
        if speed_action == SPEED_UP:
            return 0
        elif speed_action == SPEED_DOWN:
            return 1
        elif speed_action == STOP:
            return 4
        elif speed_action == REVERSE:
            return 7
        elif speed_action == CONSTANT:
            return 8
        else:
            print(f"speed_action unknown: {speed_action}")
            return -1
        
    def turn_action_convertor(self, turn_action):
        if turn_action == TURN_RIGHT:
            return 2
        elif turn_action == TURN_LEFT:
            return 3
        elif turn_action == DO_NOT_TURN:
            return 5
        elif turn_action == GO_STRAIGHT:
            return 6
        else:
            print(f"turn_action unknown: {turn_action}")
            return -1

    def exec_command(self, command):
        if command == 0:  # SPEED_UP
            self.control.throttle = min(self.control.throttle + THROTTLE_STEP, MAX_THROTTLE)
            self.control.brake = 0.0
            self.control.reverse = False
        elif command == 1:  # SPEED_DOWN
            self.control.throttle = max(self.control.throttle - THROTTLE_STEP, 0.0)
            self.control.brake = BRAKE_TAP
            self.control.reverse = False
        elif command == 4:  # STOP
            self.control.reverse = False
            self.control.throttle = 0.0
            self.control.brake = BRAKE_FULL
        elif command == 7:  # REVERSE
            self.control.reverse = True
            self.control.throttle = REVERSE_THROTTLE
            self.control.brake = 0.0
        elif command == 8:  # CONSTANT_SPEED
            self.control.brake = 0.0
        elif command == 2:  # TURN_RIGHT
            self.control.steer = min(self.control.steer + STEER_STEP, MAX_STEER)
        elif command == 3:  # TURN_LEFT
            self.control.steer = max(self.control.steer - STEER_STEP, -MAX_STEER)
        elif command == 5:  # DO_NOT_TURN
            pass
        elif command == 6:  # GO_STRAIGHT
            self.control.steer = 0.0
        else:
            print(f"Unknown command : {command}")

        self.vehicle.apply_control(self.control)

    def exec_continuous_command(self, throttle, brake, steer):
        """Cleanly execute a direct continuous action array from CarlaEnv"""
        self.control.throttle = float(np.clip(throttle, 0.0, 1.0))
        self.control.brake = float(np.clip(brake, 0.0, 1.0))
        self.control.steer = float(np.clip(steer, -1.0, 1.0))
        self.control.reverse = False  
        
        self.vehicle.apply_control(self.control)
        
    def exec_delta_command(self, throttle_action, steer_action):
        throttle = self.control.throttle
        throttle_change = throttle_action * 0.092
        
        if (not self.control.reverse and throttle + throttle_change < 0):
            self.control.throttle = -(throttle + throttle_change)
            self.control.reverse = True 
        elif (not self.control.reverse):
            self.control.throttle = throttle + throttle_change
        elif (self.control.reverse and throttle_change >= 0):
            if (throttle_change >= throttle):
                self.control.throttle = throttle_change - throttle
                self.control.reverse = False
            else: 
                self.control.throttle = throttle - throttle_change
        elif (self.control.reverse and throttle_change < 0):
            throttle = throttle - throttle_change
            
        self.control.throttle = min(self.control.throttle, 0.92)
        
        new_steer = self.control.steer + steer_action * 0.04
        self.control.steer = max(min(new_steer, 0.4), -0.4)
        
        self.vehicle.apply_control(self.control)