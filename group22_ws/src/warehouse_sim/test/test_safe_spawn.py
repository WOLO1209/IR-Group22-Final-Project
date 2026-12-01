import os
import random

import pytest
from warehouse_sim.safe_spawn import (BOX_HALF_SIZE, DEFAULT_SPACING, FIRE_HALF_SIZE,
                                      ground_truth_path, SafeSpawnArea, world_key)

CONFIG = os.path.join(os.path.dirname(__file__), '..', 'config')


def area(world, **kwargs):
    path = os.path.join(CONFIG, f'ground_truth_{world_key(world)}.yaml')
    return SafeSpawnArea(world, yaml_path=path, **kwargs)


def test_world_key():
    assert world_key('warehouse_a.sdf') == 'a'
    assert world_key('warehouse_b') == 'b'
    assert world_key('a') == 'a'


@pytest.mark.parametrize('world', ['warehouse_a.sdf', 'warehouse_b.sdf'])
@pytest.mark.parametrize('half_size', [BOX_HALF_SIZE, FIRE_HALF_SIZE])
def test_samples_never_touch_obstacles(world, half_size):
    sampler = area(world)
    rng = random.Random(0)
    placed = []
    for _ in range(300):
        xy = sampler.sample(half_size=half_size, rng=rng)
        assert xy is not None
        x, y = xy
        hx, hy = half_size
        for name, xmin, xmax, ymin, ymax in sampler.obstacles:
            overlap = x + hx > xmin and x - hx < xmax and y + hy > ymin and y - hy < ymax
            assert not overlap, f'{name} at ({x:.2f}, {y:.2f})'
        rx, ry = sampler.robot_xy
        assert (x - rx) ** 2 + (y - ry) ** 2 >= sampler.robot_clearance ** 2
        placed.append(xy)


def test_known_positions():
    sampler = area('warehouse_a.sdf', robot_xy=(-4.0, 0.0))
    assert sampler.blocked_by(1.5, 0.0) == 'rack_1'  # on a rack
    assert sampler.blocked_by(-5.5, 2.8) == 'pallet_stack_1'
    assert sampler.blocked_by(-6.9, 0.0) == 'outside interior'
    assert sampler.blocked_by(-4.2, 0.1) == 'robot start'
    assert sampler.is_free(-1.0, 0.0)  # open floor
    assert not sampler.is_free(-1.0, 0.0, avoid=[(-1.2, 0.2)])


def test_gives_up_when_nothing_is_free():
    sampler = area('warehouse_a.sdf', margin=10.0)
    assert sampler.sample(max_tries=20, rng=random.Random(1)) is None


class ScriptedRng:
    """An ``rng`` for SafeSpawnArea.sample that returns declared candidates in order."""

    def __init__(self, candidates):
        self._values = [v for xy in candidates for v in xy]
        self.draws = []  # (low, high) per uniform() call

    def uniform(self, low, high):
        self.draws.append((low, high))
        value = self._values.pop(0)
        assert low <= value <= high
        return value


def test_rejected_candidates_are_skipped_until_a_free_one():
    sampler = area('warehouse_a.sdf', robot_xy=(-4.0, 0.0))
    rng = ScriptedRng([(1.5, 0.0), (-4.2, 0.1), (-6.9, 0.0), (-1.0, 0.0), (3.0, 3.0)])
    assert sampler.sample(rng=rng) == (-1.0, 0.0)
    # rack_1, robot start and outside interior rejected; nothing drawn after success.
    interior = [sampler.interior_x, sampler.interior_y]
    assert rng.draws == interior * 4


def test_previous_placements_are_avoided():
    sampler = area('warehouse_a.sdf', robot_xy=(-4.0, 0.0))
    previous = [(-1.0, 0.0)]
    rng = ScriptedRng([(-1.2, 0.2), (-1.0, 2.5)])
    assert sampler.blocked_by(-1.2, 0.2, avoid=previous) == 'spawned object'
    assert sampler.sample(avoid=previous, rng=rng) == (-1.0, 2.5)
    assert len(rng.draws) == 4
    # A candidate exactly at the spacing distance is accepted (strict <).
    assert sampler.is_free(-1.0, 0.8, half_size=FIRE_HALF_SIZE, avoid=previous)


def test_exhaustion_returns_none_after_exactly_max_tries():
    sampler = area('warehouse_a.sdf', robot_xy=(-4.0, 0.0))
    rng = ScriptedRng([(1.5, 0.0), (-4.2, 0.1), (-1.0, 0.0)])
    assert sampler.sample(avoid=[(-1.0, 0.0)], max_tries=3, rng=rng) is None
    assert len(rng.draws) == 6


def test_seeded_samples_respect_previous_placements():
    sampler = area('warehouse_a.sdf')
    rng = random.Random(3)
    placed = []
    for _ in range(10):
        xy = sampler.sample(half_size=FIRE_HALF_SIZE, avoid=placed, rng=rng)
        assert xy is not None
        assert all((xy[0] - x) ** 2 + (xy[1] - y) ** 2 >= DEFAULT_SPACING ** 2
                   for x, y in placed)
        placed.append(xy)


@pytest.mark.parametrize('world_file, world_name', [('warehouse_a.sdf', 'warehouse_a'),
                                                    ('warehouse_b.sdf', 'warehouse_b')])
def test_installed_configuration_lookup(world_file, world_name):
    from ros_stand_ins import any_stand_ins_installed
    if any_stand_ins_installed():
        pytest.skip('requires a built and sourced ROS 2 workspace')
    from ament_index_python.packages import get_package_share_directory
    path = ground_truth_path(world_file)
    share = get_package_share_directory('warehouse_sim')
    assert path == os.path.join(share, 'config', f'ground_truth_{world_key(world_file)}.yaml')
    with open(path, 'rb') as installed, open(
            os.path.join(CONFIG, os.path.basename(path)), 'rb') as source:
        assert installed.read() == source.read(), 'installed config differs from the source'
    sampler = SafeSpawnArea(world_file)  # the spawner's lookup: no yaml_path
    assert sampler.world == world_name
    assert sampler.robot_xy == (-4.0, 0.0) and sampler.obstacles
