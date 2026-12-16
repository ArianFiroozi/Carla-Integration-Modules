import carla
import numpy as np
import torch
import math

def compute_bev_grids(
    ego_loc_xy,
    ego_yaw_deg,
    ego_vel_xy,
    npc_states,
    is_on_road_fn,
    matrix_length=25,
    matrix_width=11,
    cell_width=2.0,
    cell_length=2.0,
):
    """
    Pure math helper generating ego-aligned BEV speed and presence grids.

    Args:
        ego_loc_xy: (x, y) world position of ego vehicle.
        ego_yaw_deg: ego yaw in degrees (CARLA left-handed frame).
        ego_vel_xy: (vx, vy) world velocity of ego vehicle.
        npc_states: iterable of (x, y, vx, vy) tuples for non-ego vehicles.
        is_on_road_fn: callable(cell_x, cell_y) -> bool.
    """
    x_speed_matrix = torch.zeros((matrix_length, matrix_width))
    y_speed_matrix = torch.zeros((matrix_length, matrix_width))
    presence_matrix = torch.zeros((matrix_length, matrix_width))

    ego_x, ego_y = float(ego_loc_xy[0]), float(ego_loc_xy[1])
    vx_ego, vy_ego = float(ego_vel_xy[0]), float(ego_vel_xy[1])
    theta = math.radians(ego_yaw_deg)
    vx_local_ego = vx_ego * np.cos(theta) + vy_ego * np.sin(theta)  # Forward speed (local x)
    vy_local_ego = -vx_ego * np.sin(theta) + vy_ego * np.cos(theta)

    for obj_x, obj_y, vx, vy in npc_states:
        # Calculate global displacement
        dx = obj_x - ego_x
        dy = obj_y - ego_y

        # Rotate to local coordinates
        dx_local = dx * math.cos(theta) + dy * math.sin(theta)
        dy_local = -dx * math.sin(theta) + dy * math.cos(theta)

        # Calculate x_idx (lateral)
        x_offset = (matrix_width // 2) * cell_width
        x_idx = int((dy_local + x_offset) // cell_width)
        if x_idx < 0 or x_idx >= matrix_width:
            continue

        # Calculate y_idx (longitudinal)
        y_offset = (matrix_length // 2) * cell_length
        y_idx = int((dx_local + y_offset) // cell_length)
        if y_idx < 0 or y_idx >= matrix_length:
            continue

        # Rotate velocity to local coordinates
        vx_local = vx * math.cos(theta) + vy * math.sin(theta)
        vy_local = -vx * math.sin(theta) + vy * math.cos(theta)

        x_speed_matrix[y_idx, x_idx] += vx_local
        y_speed_matrix[y_idx, x_idx] += vy_local
        presence_matrix[y_idx, x_idx] = 1

    # Mark off-road cells
    for i in range(matrix_length):
        for j in range(matrix_width):
            if presence_matrix[i, j] == 0:
                # Local cell position
                dx_cell_local = (i - matrix_length // 2) * cell_length
                dy_cell_local = (j - matrix_width // 2) * cell_width

                # Rotate to global coordinates
                dx_global = dx_cell_local * math.cos(theta) - dy_cell_local * math.sin(theta)
                dy_global = dx_cell_local * math.sin(theta) + dy_cell_local * math.cos(theta)

                cell_x = ego_x + dx_global
                cell_y = ego_y + dy_global

                if not is_on_road_fn(cell_x, cell_y):
                    presence_matrix[i, j] = 2

    # Mark ego vehicle's position
    presence_matrix[matrix_length // 2, matrix_width // 2] = 9

    return x_speed_matrix, y_speed_matrix, presence_matrix, vx_local_ego, vy_local_ego


def get_speed_matrices(ego_vehicle, matrix_length=25, matrix_width=11, cell_width=2.0, cell_length=2.0):
    """
    Generate speed matrices aligned with the ego vehicle's heading.
    """
    ego_transform = ego_vehicle.get_transform()
    ego_location = ego_transform.location
    ego_velocity = ego_vehicle.get_velocity()
    ego_yaw = ego_transform.rotation.yaw

    world = ego_vehicle.get_world()
    actors = world.get_actors()
    dynamic_objects = actors.filter('vehicle.*')

    npc_states = []
    for obj in dynamic_objects:
        if obj.id == ego_vehicle.id:
            continue
        obj_loc = obj.get_transform().location
        obj_vel = obj.get_velocity()
        npc_states.append((obj_loc.x, obj_loc.y, obj_vel.x, obj_vel.y))

    return compute_bev_grids(
        ego_loc_xy=(ego_location.x, ego_location.y),
        ego_yaw_deg=ego_yaw,
        ego_vel_xy=(ego_velocity.x, ego_velocity.y),
        npc_states=npc_states,
        is_on_road_fn=lambda cx, cy: is_on_road(carla.Location(x=cx, y=cy), world),
        matrix_length=matrix_length,
        matrix_width=matrix_width,
        cell_width=cell_width,
        cell_length=cell_length,
    )

def is_on_road(location, world):
    waypoint = world.get_map().get_waypoint(location, project_to_road=False)
    return waypoint is not None