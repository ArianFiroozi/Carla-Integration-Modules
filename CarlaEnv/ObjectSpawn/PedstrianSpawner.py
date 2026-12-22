import carla
import random


def spawn_pedestrians(world, num_pedestrians=1, seed=None, max_attempts=None):
    """
    Spawn pedestrian actors (`walker.pedestrian.*`) with bounded retries so occupied
    spawn points never cause an infinite loop.
    """
    num_pedestrians = int(num_pedestrians)
    if num_pedestrians <= 0:
        return []

    rng = random.Random(seed)
    walker_bps = list(world.get_blueprint_library().filter("walker.pedestrian.*"))
    spawn_points = list(world.get_map().get_spawn_points())
    if not walker_bps or not spawn_points:
        return []

    attempts_limit = (
        int(max_attempts)
        if max_attempts is not None
        else max(10, num_pedestrians * 10)
    )
    walkers = []
    for _ in range(attempts_limit):
        if len(walkers) >= num_pedestrians:
            break
        bp = rng.choice(walker_bps)
        spawn_point = rng.choice(spawn_points)
        pedestrian = world.try_spawn_actor(bp, spawn_point)
        if pedestrian is not None:
            walkers.append(pedestrian)
    return walkers


def step_peds(world, walkers, rng=None, max_respawn_attempts=20):
    """
    Step pedestrians with random walker control, respawning any walker that fell
    below z < -10 with bounded retries and applying control to the live actor.

    Args:
        world: CARLA world
        walkers: list of walker actors
        rng: random.Random instance (optional). If None, uses global random.
        max_respawn_attempts: upper bound on respawn attempts per fallen walker.
    """
    if not walkers:
        return

    if rng is None:
        rng = random  # fall back to global random module

    walker_bps = None
    spawn_points = None
    control = carla.WalkerControl()
    for i, pedestrian in enumerate(walkers):
        if pedestrian is None or not getattr(pedestrian, "is_alive", True):
            continue

        try:
            z_pos = pedestrian.get_location().z
        except Exception:
            continue

        if z_pos < -10:
            if walker_bps is None:
                walker_bps = list(world.get_blueprint_library().filter("walker.pedestrian.*"))
                spawn_points = list(world.get_map().get_spawn_points())
            if not walker_bps or not spawn_points:
                continue

            new_guy = None
            for _ in range(int(max_respawn_attempts)):
                bp = rng.choice(walker_bps)
                spawn_point = rng.choice(spawn_points)
                new_guy = world.try_spawn_actor(bp, spawn_point)
                if new_guy is not None:
                    break

            if new_guy is None:
                continue

            try:
                walkers[i].destroy()
            except Exception:
                pass
            walkers[i] = new_guy
            pedestrian = new_guy

        try:
            control.speed = rng.uniform(0.5, 1.0)
            control.direction.y = rng.choice([1, -1])
            control.direction.x = rng.choice([1, -1])
            control.direction.z = 0
            pedestrian.apply_control(control)
        except Exception:
            pass