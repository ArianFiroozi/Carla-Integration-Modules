"""
Lightweight pure-Python fake CARLA simulation stack for 100% offline unit tests.

Matches the CARLA 0.9.15 Python API surface used by `CarlaEnv`, `VehicleController`,
`ObjectSpeeds`, `LaneAngle`, `TrafficSigns`, and the spawner modules without requiring
a running `CarlaUE4.exe` server.
"""

import fnmatch
import math
from typing import Any, Callable, List, Optional, Tuple


class FakeVector3D:
    def __init__(self, x: float = 0.0, y: float = 0.0, z: float = 0.0):
        self.x = float(x)
        self.y = float(y)
        self.z = float(z)

    def __mul__(self, scalar: float) -> "FakeVector3D":
        return FakeVector3D(self.x * float(scalar), self.y * float(scalar), self.z * float(scalar))

    def __rmul__(self, scalar: float) -> "FakeVector3D":
        return self.__mul__(scalar)

    def __add__(self, other: Any) -> "FakeVector3D":
        return FakeVector3D(self.x + float(other.x), self.y + float(other.y), self.z + float(other.z))

    def __sub__(self, other: Any) -> "FakeVector3D":
        return FakeVector3D(self.x - float(other.x), self.y - float(other.y), self.z - float(other.z))


class FakeLocation(FakeVector3D):
    pass


class FakeRotation:
    def __init__(self, pitch: float = 0.0, yaw: float = 0.0, roll: float = 0.0):
        self.pitch = float(pitch)
        self.yaw = float(yaw)
        self.roll = float(roll)


class FakeTransform:
    def __init__(self, location: Optional[FakeLocation] = None, rotation: Optional[FakeRotation] = None):
        self.location = location if location is not None else FakeLocation()
        self.rotation = rotation if rotation is not None else FakeRotation()

    def get_forward_vector(self) -> FakeVector3D:
        rad = math.radians(self.rotation.yaw)
        return FakeVector3D(math.cos(rad), math.sin(rad), 0.0)

    def get_right_vector(self) -> FakeVector3D:
        rad = math.radians(self.rotation.yaw)
        return FakeVector3D(-math.sin(rad), math.cos(rad), 0.0)


class FakeControl:
    def __init__(self, throttle: float = 0.0, brake: float = 0.0, steer: float = 0.0, reverse: bool = False):
        self.throttle = float(throttle)
        self.brake = float(brake)
        self.steer = float(steer)
        self.reverse = bool(reverse)


class FakeBlueprint:
    def __init__(self, bp_id: str):
        self.id = bp_id
        self.attrs = {}

    def set_attribute(self, key: str, value: str) -> None:
        self.attrs[key] = value


class FakeBlueprintLibrary:
    def __init__(self, bp_ids: Optional[List[str]] = None):
        default_ids = [
            "vehicle.tesla.model3",
            "vehicle.audi.a2",
            "walker.pedestrian.0001",
            "walker.pedestrian.0002",
            "controller.ai.walker",
            "sensor.other.collision",
            "sensor.other.lane_invasion",
            "sensor.camera.rgb",
        ]
        self._bps = [FakeBlueprint(bid) for bid in (bp_ids if bp_ids is not None else default_ids)]

    def find(self, bp_id: str) -> FakeBlueprint:
        for bp in self._bps:
            if bp.id == bp_id:
                return bp
        raise KeyError(f"Blueprint not found: {bp_id}")

    def filter(self, pattern: str) -> List[FakeBlueprint]:
        # CARLA's BlueprintLibrary.filter uses wildcard matching when '*' is present
        # and substring matching otherwise (e.g. filter('walker') matches controller.ai.walker).
        if "*" in pattern or "?" in pattern:
            return [bp for bp in self._bps if fnmatch.fnmatch(bp.id, pattern)]
        return [bp for bp in self._bps if pattern in bp.id]


class FakeActorList(list):
    def filter(self, pattern: str) -> "FakeActorList":
        if "*" in pattern or "?" in pattern:
            return FakeActorList(a for a in self if fnmatch.fnmatch(a.type_id, pattern))
        return FakeActorList(a for a in self if pattern in a.type_id)


class FakeActor:
    def __init__(
        self,
        actor_id: int,
        type_id: str,
        world: "FakeWorld",
        transform: Optional[FakeTransform] = None,
        velocity: Optional[FakeVector3D] = None,
    ):
        self.id = actor_id
        self.type_id = type_id
        self._world = world
        self._transform = transform if transform is not None else FakeTransform()
        self._velocity = velocity if velocity is not None else FakeVector3D()
        self._control = FakeControl()
        self.is_alive = True
        self.autopilot = False
        self.applied_controls: List[Any] = []
        self.on_get_transform: Optional[Callable[[], None]] = None

    def get_world(self) -> "FakeWorld":
        return self._world

    def get_transform(self) -> FakeTransform:
        if not self.is_alive:
            raise RuntimeError(f"Actor {self.id} ({self.type_id}) has been destroyed")
        if self.on_get_transform is not None:
            self.on_get_transform()
        return self._transform

    def get_location(self) -> FakeLocation:
        if not self.is_alive:
            raise RuntimeError(f"Actor {self.id} ({self.type_id}) has been destroyed")
        return self._transform.location

    def get_velocity(self) -> FakeVector3D:
        if not self.is_alive:
            raise RuntimeError(f"Actor {self.id} ({self.type_id}) has been destroyed")
        return self._velocity

    def get_control(self) -> FakeControl:
        return self._control

    def apply_control(self, control: Any) -> None:
        if not self.is_alive:
            raise RuntimeError(f"Cannot apply_control on destroyed actor {self.id}")
        if self.type_id.startswith("controller."):
            raise RuntimeError(f"Controller actor {self.type_id} cannot receive WalkerControl")
        self.applied_controls.append(control)
        if hasattr(control, "throttle"):
            self._control = FakeControl(
                throttle=float(control.throttle),
                brake=float(control.brake),
                steer=float(control.steer),
                reverse=bool(getattr(control, "reverse", False)),
            )

    def set_autopilot(self, enabled: bool, tm_port: int = 8000) -> None:
        self.autopilot = bool(enabled)

    def destroy(self) -> bool:
        self.is_alive = False
        self._world._remove_actor(self.id)
        return True


class FakeSensor(FakeActor):
    def __init__(self, actor_id: int, type_id: str, world: "FakeWorld", transform: Optional[FakeTransform] = None):
        super().__init__(actor_id, type_id, world, transform=transform)
        self.is_listening = False
        self._callback: Optional[Callable[[Any], None]] = None

    def listen(self, callback: Callable[[Any], None]) -> None:
        self._callback = callback
        self.is_listening = True

    def stop(self) -> None:
        self.is_listening = False

    def emit(self, event: Any) -> None:
        if self.is_listening and self._callback is not None:
            self._callback(event)


class FakeCollisionEvent:
    def __init__(self, other_actor: Optional[FakeActor], impulse: Optional[FakeVector3D] = None):
        self.other_actor = other_actor
        self.normal_impulse = impulse if impulse is not None else FakeVector3D(100.0, 0.0, 0.0)


class FakeWaypoint:
    def __init__(
        self,
        location: Optional[FakeLocation] = None,
        yaw_deg: float = 0.0,
        landmarks: Optional[List[Any]] = None,
    ):
        self.transform = FakeTransform(location or FakeLocation(), FakeRotation(yaw=yaw_deg))
        self._landmarks = landmarks or []

    def next(self, distance: float) -> List["FakeWaypoint"]:
        fwd = self.transform.get_forward_vector()
        loc = FakeLocation(
            self.transform.location.x + fwd.x * distance,
            self.transform.location.y + fwd.y * distance,
            self.transform.location.z,
        )
        return [FakeWaypoint(loc, yaw_deg=self.transform.rotation.yaw)]

    def get_landmarks(self, distance: float, stop_at_junction: bool = False) -> List[Any]:
        return list(self._landmarks)


class FakeMap:
    def __init__(
        self,
        name: str = "FakeMap",
        spawn_points: Optional[List[FakeTransform]] = None,
        road_yaw_deg: float = 0.0,
    ):
        self.name = name
        self.road_yaw_deg = float(road_yaw_deg)
        self._spawn_points = (
            spawn_points
            if spawn_points is not None
            else [FakeTransform(FakeLocation(x=10.0 * i, y=0.0, z=0.5), FakeRotation(yaw=road_yaw_deg)) for i in range(10)]
        )

    def get_spawn_points(self) -> List[FakeTransform]:
        return [
            FakeTransform(
                FakeLocation(sp.location.x, sp.location.y, sp.location.z),
                FakeRotation(sp.rotation.pitch, sp.rotation.yaw, sp.rotation.roll),
            )
            for sp in self._spawn_points
        ]

    def get_waypoint(self, location: Any, project_to_road: bool = True) -> Optional[FakeWaypoint]:
        # Straight road along road_yaw_deg passing through origin, half-width 4.0m
        rad = math.radians(self.road_yaw_deg)
        fx, fy = math.cos(rad), math.sin(rad)
        lon = float(location.x) * fx + float(location.y) * fy
        lat = -float(location.x) * fy + float(location.y) * fx
        if not project_to_road and abs(lat) > 4.0:
            return None
        return FakeWaypoint(FakeLocation(lon * fx, lon * fy, 0.0), yaw_deg=self.road_yaw_deg)


class FakeSettings:
    def __init__(self):
        self.synchronous_mode = False
        self.fixed_delta_seconds = None
        self.no_rendering_mode = False
        self.substepping = False
        self.max_substep_delta_time = 0.01
        self.max_substeps = 10


class FakeDebug:
    def __init__(self):
        self.lines = []

    def draw_line(self, *args, **kwargs) -> None:
        self.lines.append((args, kwargs))


class FakeTrafficManager:
    def __init__(self, port: int = 8000):
        self.port = int(port)
        self.synchronous_mode = False
        self.hybrid_physics = False
        self.hybrid_radius = 0.0

    def get_port(self) -> int:
        return self.port

    def set_synchronous_mode(self, enabled: bool) -> None:
        self.synchronous_mode = bool(enabled)

    def set_hybrid_physics_mode(self, enabled: bool) -> None:
        self.hybrid_physics = bool(enabled)

    def set_hybrid_physics_radius(self, radius: float) -> None:
        self.hybrid_radius = float(radius)

    def set_random_device_seed(self, seed: int) -> None:
        self.seed = int(seed)

    def auto_lane_change(self, *args, **kwargs) -> None:
        pass

    def distance_to_leading_vehicle(self, *args, **kwargs) -> None:
        pass

    def ignore_lights_percentage(self, *args, **kwargs) -> None:
        pass

    def vehicle_percentage_speed_difference(self, *args, **kwargs) -> None:
        pass

    def vehicle_lane_offset(self, *args, **kwargs) -> None:
        pass


class FakeSpectator:
    def __init__(self):
        self.transform = FakeTransform()

    def set_transform(self, tf: Any) -> None:
        self.transform = tf


class FakeWorld:
    def __init__(
        self,
        world_map: Optional[FakeMap] = None,
        blueprint_library: Optional[FakeBlueprintLibrary] = None,
    ):
        self._map = world_map if world_map is not None else FakeMap()
        self._bp_lib = blueprint_library if blueprint_library is not None else FakeBlueprintLibrary()
        self._settings = FakeSettings()
        self._actors: List[FakeActor] = []
        self._next_id = 1
        self.debug = FakeDebug()
        self._spectator = FakeSpectator()

        # Controllable hooks for deterministic offline fault injection
        self.tick_count = 0
        self.tick_failures_remaining = 0
        self.always_fail_ticks = False
        self.on_tick: Optional[Callable[["FakeWorld"], None]] = None
        self.spawn_always_fail = False
        self.try_spawn_calls = 0
        self.max_try_spawn_calls: Optional[int] = None

    def get_map(self) -> FakeMap:
        return self._map

    def get_blueprint_library(self) -> FakeBlueprintLibrary:
        return self._bp_lib

    def get_settings(self) -> FakeSettings:
        return self._settings

    def apply_settings(self, settings: FakeSettings) -> None:
        self._settings = settings

    def get_spectator(self) -> FakeSpectator:
        return self._spectator

    def get_actors(self) -> FakeActorList:
        return FakeActorList(a for a in self._actors if a.is_alive)

    def _remove_actor(self, actor_id: int) -> None:
        self._actors = [a for a in self._actors if a.id != actor_id]

    def _create_actor(self, bp: FakeBlueprint, transform: Any) -> FakeActor:
        aid = self._next_id
        self._next_id += 1
        loc = getattr(transform, "location", FakeLocation())
        rot = getattr(transform, "rotation", FakeRotation())
        tf = FakeTransform(
            FakeLocation(getattr(loc, "x", 0.0), getattr(loc, "y", 0.0), getattr(loc, "z", 0.0)),
            FakeRotation(getattr(rot, "pitch", 0.0), getattr(rot, "yaw", 0.0), getattr(rot, "roll", 0.0)),
        )
        if bp.id.startswith("sensor."):
            actor: FakeActor = FakeSensor(aid, bp.id, self, transform=tf)
        else:
            actor = FakeActor(aid, bp.id, self, transform=tf)
        self._actors.append(actor)
        return actor

    def spawn_actor(self, bp: FakeBlueprint, transform: Any, attach_to: Optional[FakeActor] = None) -> FakeActor:
        return self._create_actor(bp, transform)

    def try_spawn_actor(self, bp: FakeBlueprint, transform: Any) -> Optional[FakeActor]:
        self.try_spawn_calls += 1
        if self.max_try_spawn_calls is not None and self.try_spawn_calls > self.max_try_spawn_calls:
            raise AssertionError(
                f"Unbounded retry loop detected: try_spawn_actor called >{self.max_try_spawn_calls} times"
            )
        if self.spawn_always_fail:
            return None
        return self._create_actor(bp, transform)

    def tick(self) -> int:
        self.tick_count += 1
        if self.always_fail_ticks or self.tick_failures_remaining > 0:
            if self.tick_failures_remaining > 0:
                self.tick_failures_remaining -= 1
            raise RuntimeError("Simulated CARLA world.tick() timeout")
        if self.on_tick is not None:
            self.on_tick(self)
        return self.tick_count


class FakeClient:
    def __init__(self, world: Optional[FakeWorld] = None):
        self._world = world if world is not None else FakeWorld()
        self._tms = {}
        self.timeout = 10.0

    def set_timeout(self, timeout: float) -> None:
        self.timeout = float(timeout)

    def get_world(self) -> FakeWorld:
        return self._world

    def get_trafficmanager(self, port: int = 8000) -> FakeTrafficManager:
        if port not in self._tms:
            self._tms[port] = FakeTrafficManager(port=port)
        return self._tms[port]

    def apply_batch(self, commands: List[Any]) -> None:
        for cmd in commands:
            aid = getattr(cmd, "actor_id", None)
            if aid is not None:
                for a in list(self._world._actors):
                    if a.id == aid:
                        a.destroy()

    def apply_batch_sync(self, commands: List[Any], do_tick: bool = False) -> None:
        self.apply_batch(commands)
        if do_tick:
            self._world.tick()
