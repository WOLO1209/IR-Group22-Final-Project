"""Select a reachable observation pose on the known side of a SLAM frontier."""

from collections import deque
from dataclasses import dataclass, replace
import math
from typing import Optional

import numpy as np
from scipy import ndimage


@dataclass(frozen=True)
class GridFrame:
    """Convert occupancy-grid cells and map-frame metres, including origin rotation."""

    x: float
    y: float
    yaw: float
    resolution: float

    def cell(self, x, y):
        """Return row and column for a map-frame point."""
        dx, dy = x - self.x, y - self.y
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return (math.floor((-s * dx + c * dy) / self.resolution),
                math.floor((c * dx + s * dy) / self.resolution))

    def point(self, row, col):
        """Return the map-frame centre of a cell."""
        dx, dy = (col + 0.5) * self.resolution, (row + 0.5) * self.resolution
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return self.x + c * dx - s * dy, self.y + s * dx + c * dy


@dataclass(frozen=True)
class FrontierGoal:
    """A known-free viewpoint facing a boundary between free and unknown space."""

    x: float
    y: float
    yaw: float
    route_m: float
    boundary_cells: int
    # Recovery only: the route-departure evidence that let this goal pass the screen.
    departure: Optional['Departure'] = None


# Thermal recovery departure screen (development constants, not validated):
# the first DEPARTURE_PREFIX_M of the grid route (or the whole route if shorter)
# must end at least DEPARTURE_MIN_M from the start, within DEPARTURE_HALF_ANGLE
# of the reverse observed axis, and no prefix cell may lie more than one grid
# resolution ahead of the start along the observed axis.
DEPARTURE_PREFIX_M = 0.5
DEPARTURE_MIN_M = 0.20
DEPARTURE_HALF_ANGLE = math.radians(60.0)


@dataclass(frozen=True)
class Departure:
    """Route-prefix evidence of a candidate that passed the recovery screen."""

    prefix_m: float
    displacement_m: float
    angle_from_reverse_deg: float
    max_forward_m: float
    rejected_candidates: int


def departure_check(points, axis_yaw, resolution):
    """
    Screen a route prefix against the reverse of the observed axis.

    points: map-frame cell centres from the start cell along the route prefix.
    Return a Departure (rejected_candidates=0) or None if the prefix fails.
    """
    ux, uy = math.cos(axis_yaw), math.sin(axis_yaw)
    x0, y0 = points[0]
    forward = max((x - x0) * ux + (y - y0) * uy for x, y in points)
    if forward > resolution + 1e-9:
        return None  # the prefix first heads towards the observed sector
    dx, dy = points[-1][0] - x0, points[-1][1] - y0
    length = math.hypot(dx, dy)
    if length < DEPARTURE_MIN_M:
        return None  # zero or degenerate displacement
    cosine = max(-1.0, min(1.0, -(dx * ux + dy * uy) / length))
    angle = math.acos(cosine)
    if angle > DEPARTURE_HALF_ANGLE + 1e-9:
        return None
    return Departure((len(points) - 1) * resolution, length, math.degrees(angle), forward, 0)


def select_goal(grid, frame, robot_xy, attempted=(), radius=0.22, departure_axis=None):
    """
    Choose the nearest eligible approach by four-connected travel distance.

    departure_axis (recovery only): map-frame yaw of the observed thermal axis.
    Candidates are then visited in the same order, but one is returned only if
    the first DEPARTURE_PREFIX_M of its breadth-first route passes
    departure_check; failing candidates are skipped and the search continues.
    This screens the grid route's initial departure, not the path Nav2 will
    actually plan. Without departure_axis the selection is unchanged.
    """
    free = grid == 0
    edge = free & ndimage.binary_dilation(grid == -1)  # four-connected by default
    labels, count = ndimage.label(edge, structure=np.ones((3, 3)))
    if not count:
        return None
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    edge = sizes[labels] >= max(1, math.ceil(0.20 / frame.resolution))
    if not np.any(edge):
        return None

    # Treat unknown cells and the outside of the map as obstacles for the footprint.
    clearance = ndimage.distance_transform_edt(np.pad(free, 1))[1:-1, 1:-1]
    safe = (clearance - math.sqrt(0.5)) * frame.resolution >= radius
    start = frame.cell(*robot_xy)
    height, width = grid.shape
    if not (0 <= start[0] < height and 0 <= start[1] < width and safe[start]):
        raise ValueError('Robot pose lacks mapped footprint clearance. Check /map and TF.')

    distance, nearest = ndimage.distance_transform_edt(~edge, return_indices=True)
    # Leave additional clearance around frontier goals.
    goal_clearance = (clearance - math.sqrt(0.5)) * frame.resolution
    candidates = (goal_clearance >= radius + 0.05) & (
        distance * frame.resolution <= radius + 0.25
    )
    rows, cols = np.nonzero(candidates)
    # A thin wall can separate a goal from a nearby frontier. Check the sight line.
    er, ec = nearest[:, rows, cols]
    visible = np.ones(len(rows), dtype=bool)
    for t in np.linspace(0, 1, math.ceil(2 * (radius + 0.25) / frame.resolution) + 1):
        rr = np.rint(rows + t * (er - rows)).astype(int)
        cc = np.rint(cols + t * (ec - cols)).astype(int)
        visible &= free[rr, cc]
    xs, ys = frame.point(rows, cols)
    visible &= np.hypot(xs - robot_xy[0], ys - robot_xy[1]) >= 0.40
    for x, y in attempted:
        visible &= np.hypot(xs - x, ys - y) > 0.50
    candidates[rows, cols] = visible
    if not np.any(visible):
        return None

    # Breadth-first search avoids selecting free pockets behind walls or cutting corners.
    queue = deque([(start[0], start[1], 0)])
    safe[start] = False
    parent = {} if departure_axis is not None else None
    rejected = 0
    prefix_steps = max(1, int(round(DEPARTURE_PREFIX_M / frame.resolution)))
    while queue:
        row, col, steps = queue.popleft()
        if candidates[row, col]:
            evidence = None
            if parent is not None:
                route = [(row, col)]
                while route[-1] != start:
                    route.append(parent[route[-1]])
                route.reverse()
                prefix = [frame.point(r, c) for r, c in route[:prefix_steps + 1]]
                evidence = departure_check(prefix, departure_axis, frame.resolution)
                if evidence is None:
                    rejected += 1
                else:
                    evidence = replace(evidence, rejected_candidates=rejected)
            if parent is None or evidence is not None:
                fr, fc = nearest[:, row, col]
                x, y = frame.point(row, col)
                fx, fy = frame.point(fr, fc)
                return FrontierGoal(x, y, math.atan2(fy - y, fx - x),
                                    steps * frame.resolution, int(sizes[labels[fr, fc]]),
                                    evidence)
        for nr, nc in ((row - 1, col), (row + 1, col), (row, col - 1), (row, col + 1)):
            if 0 <= nr < height and 0 <= nc < width and safe[nr, nc]:
                safe[nr, nc] = False
                if parent is not None:
                    parent[(nr, nc)] = (row, col)
                queue.append((nr, nc, steps + 1))
    return None
