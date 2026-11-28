import os
import random

import yaml

BOX_HALF_SIZE = (0.365, 0.3)
FIRE_HALF_SIZE = (0.25, 0.25)

DEFAULT_MARGIN = 0.2  # free gap kept around every obstacle (m)
DEFAULT_ROBOT_CLEARANCE = 1.0  # no spawn within this distance of the start pose (m)
DEFAULT_SPACING = 0.8  # minimum centre distance between two spawned objects (m)
DEFAULT_MAX_TRIES = 100


def world_key(world):
    """Turn 'warehouse_a.sdf', 'warehouse_a' or 'a' into 'a'."""
    name = os.path.basename(str(world)).lower()
    if name.endswith('.sdf'):
        name = name[:-4]
    if name.startswith('warehouse_'):
        name = name[len('warehouse_'):]
    return name


def ground_truth_path(world):
    """Return the installed ground_truth yaml for this world."""
    from ament_index_python.packages import get_package_share_directory
    share = get_package_share_directory('warehouse_sim')
    return os.path.join(share, 'config', f'ground_truth_{world_key(world)}.yaml')


def load_ground_truth(world, yaml_path=None):
    """Read the ground-truth yaml of a world (yaml_path overrides the lookup)."""
    path = yaml_path or ground_truth_path(world)
    with open(path, encoding='utf-8') as yaml_file:
        return yaml.safe_load(yaml_file)


class SafeSpawnArea:

    def __init__(self, world, robot_xy=None, margin=DEFAULT_MARGIN,
                 robot_clearance=DEFAULT_ROBOT_CLEARANCE, yaml_path=None):
        data = load_ground_truth(world, yaml_path)
        self.world = data.get('world', world)
        self.interior_x = tuple(float(v) for v in data['interior']['x'])
        self.interior_y = tuple(float(v) for v in data['interior']['y'])
        # Each obstacle as (name, xmin, xmax, ymin, ymax).
        self.obstacles = [
            (o['name'], float(o['x'][0]), float(o['x'][1]),
             float(o['y'][0]), float(o['y'][1]))
            for o in data['obstacles']]
        if robot_xy is None:
            start = data.get('default_start', {'x': 0.0, 'y': 0.0})
            robot_xy = (float(start['x']), float(start['y']))
        self.robot_xy = (float(robot_xy[0]), float(robot_xy[1]))
        self.margin = float(margin)
        self.robot_clearance = float(robot_clearance)

    def blocked_by(self, x, y, half_size=BOX_HALF_SIZE, avoid=(),
                   spacing=DEFAULT_SPACING):
        hx = half_size[0] + self.margin
        hy = half_size[1] + self.margin
        # 1. The whole footprint (plus margin) must be inside the warehouse.
        if (x - hx < self.interior_x[0] or x + hx > self.interior_x[1]
                or y - hy < self.interior_y[0] or y + hy > self.interior_y[1]):
            return 'outside interior'
        # 2. Rectangle overlap test against every rack, pallet stack and wall.
        for name, xmin, xmax, ymin, ymax in self.obstacles:
            if x + hx > xmin and x - hx < xmax and y + hy > ymin and y - hy < ymax:
                return name
        # 3. Not on top of the robot.
        rx, ry = self.robot_xy
        if (x - rx) ** 2 + (y - ry) ** 2 < self.robot_clearance ** 2:
            return 'robot start'
        # 4. Not on top of something already spawned.
        for ox, oy in avoid:
            if (x - ox) ** 2 + (y - oy) ** 2 < spacing ** 2:
                return 'spawned object'
        return None

    def is_free(self, x, y, half_size=BOX_HALF_SIZE, avoid=(),
                spacing=DEFAULT_SPACING):
        return self.blocked_by(x, y, half_size, avoid, spacing) is None

    def sample(self, half_size=BOX_HALF_SIZE, avoid=(), spacing=DEFAULT_SPACING,
               max_tries=DEFAULT_MAX_TRIES, rng=random):
        for _ in range(max_tries):
            x = rng.uniform(*self.interior_x)
            y = rng.uniform(*self.interior_y)
            if self.is_free(x, y, half_size, avoid, spacing):
                return x, y
        return None
