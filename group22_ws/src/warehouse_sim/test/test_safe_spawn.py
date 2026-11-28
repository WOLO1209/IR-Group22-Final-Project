import os
import random

import pytest
from warehouse_sim.safe_spawn import (BOX_HALF_SIZE, FIRE_HALF_SIZE, SafeSpawnArea,
                                      world_key)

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
