import numpy as np


def compute_lane_angle(car_fwd_xy, road_fwd_xy):
    """Compute wrapped heading difference (car_heading - road_angle) in [-pi, pi] radians."""
    road_angle = np.arctan2(road_fwd_xy[1], road_fwd_xy[0])
    car_heading = np.arctan2(car_fwd_xy[1], car_fwd_xy[0])
    diff = float(car_heading - road_angle)
    return float(((diff + np.pi) % (2.0 * np.pi)) - np.pi)


def get_lane_angle(ego_vehicle, world_map):
    """
    Get lane angle relative to ego vehicle heading 

    Args:
        ego_vehicle: The ego vehicle actor.
    
    Returns:
        float: relative angle between road and vehicle heading in radians
    """

    ego_transform = ego_vehicle.get_transform()
    ego_location = ego_vehicle.get_location()
    ego_waypoint = world_map.get_waypoint(ego_location)

    lane_vector = ego_waypoint.transform.get_forward_vector()
    car_forward_vector = ego_transform.get_forward_vector()

    return compute_lane_angle(
        (car_forward_vector.x, car_forward_vector.y),
        (lane_vector.x, lane_vector.y),
    )
