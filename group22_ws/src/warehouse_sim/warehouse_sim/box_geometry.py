"""Localise RGB box candidates using measured laser returns on the warehouse robot."""
import math

import numpy as np


def box_surfaces(scan_xyz, camera_xyz, calibration, rectangles):
    """Return one scan-frame surface sample per supported RGB bounding rectangle."""
    fx, fy, cx, cy = calibration
    if not all(map(math.isfinite, calibration)) or min(fx, fy) <= 0:
        return []
    forward = camera_xyz[:, 0] > 0.01
    samples = scan_xyz[forward]
    x, y, z = camera_xyz[forward].T
    u = cx - fx * y / x
    v = cy - fy * z / x
    result = []
    for center_x, center_y, width, height in rectangles:
        # Use the central half-width to reduce returns from beside the object.
        inside = (abs(u - center_x) <= width / 4) & (abs(v - center_y) <= height / 2)
        indices = np.flatnonzero(inside)
        if len(indices) < 3:
            continue
        depths = x[indices]
        median = np.median(depths)
        consistent = abs(depths - median) <= 0.15
        if consistent.sum() < max(3, len(indices) * 0.7):
            continue
        candidates = indices[consistent]
        middle = candidates[np.argmin(abs(u[candidates] - center_x))]
        result.append(samples[middle])
    return result


class BoxSightings:
    """Confirm repeated observations, tracking visible surfaces in local odometry."""

    def __init__(self):
        self.previous = []
        self.previous_s = -math.inf
        self.reported = []

    def update(self, stamp_s, positions):
        """Return newly confirmed positions from distinct, nearby scan times."""
        if stamp_s <= self.previous_s:
            return []
        discoveries = []
        for point in positions:
            repeated = (stamp_s - self.previous_s <= 0.4 and
                        any(math.dist(point, old) < 0.35 for old in self.previous))
            if repeated and all(math.dist(point, old) > 0.75 for old in self.reported):
                self.reported.append(point)
                discoveries.append(point)
        self.previous_s = stamp_s
        self.previous = positions
        return discoveries


def world_box_index(point, boxes, origin):
    """Match an odometry surface to exactly one spawned centre for simulation scoring."""
    x, y, yaw = origin
    c, s = math.cos(yaw), math.sin(yaw)
    world = (x + c * point[0] - s * point[1], y + s * point[0] + c * point[1])
    # The current box visual (0.73 x 0.58 m, models/box) has a horizontal half
    # diagonal of 0.47 m, so any visible surface point lies within 0.50 m.
    matches = [i for i, box in enumerate(boxes, 1) if math.dist(box, world) <= 0.50]
    return matches[0] if len(matches) == 1 else None
