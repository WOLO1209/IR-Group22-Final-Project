import copy
import json
import math
import os
import subprocess
import sys

import pytest
from ros_stand_ins import any_stand_ins_installed

# evaluation/check_rays.py: the offline acceptance check of recorded thermal
# observations against their bearing rays, run as a script. The recordings
# here are synthetic; the replay of the archived historical captures is not
# part of this suite (see evaluation/README.md).
CHECK_RAYS = os.path.join(os.path.dirname(__file__), '..', 'evaluation', 'check_rays.py')

# R1-validated thermal intrinsics and thermal_link in base_link.
FX = FY = 277.19135641132203
CX, CY = 159.5, 119.5
ORIGIN = [0.185, -0.04, 0.13]


def _ray(index, u, v):
    d = (1.0, (CX - u) / FX, (CY - v) / FY)
    n = math.sqrt(sum(c * c for c in d))
    return [index, *ORIGIN, *(c / n for c in d)]


def _frame(centroids):
    regions = [[int(u) - 2, int(v) - 3, 5, 7, u, v, 30, 158] for u, v in centroids]
    observation = {'frame_id': 'thermal_link', 'threshold': 155, 'min_area_px': 4,
                   'hot': 30 * len(centroids), 'regions': regions}
    rays = {'frame_id': 'base_link', 'source_frame': 'thermal_link', 'n': len(centroids),
            'rays': [_ray(i, u, v) for i, (u, v) in enumerate(centroids)]}
    return observation, rays


def _recording():
    """Cold, one-region and two-region frames, joined by stamp as rec.py does."""
    scenes = [[], [], [(159.5, 119.5)], [(120.25, 118.0)], [(120.25, 118.0), (40.5, 100.0)],
              [(300.0, 10.5), (5.0, 230.0)], []]
    frames = [_frame(c) for c in scenes]
    return {'stamps': [10_000_000_000 + 100_000_000 * i for i in range(len(scenes))],
            'live_obs': [o for o, _ in frames], 'live_rays': [r for _, r in frames],
            'rays_without_obs': 0}


def _check_rays(*args):
    result = subprocess.run([sys.executable, CHECK_RAYS, *args], capture_output=True, text=True)
    return result.returncode, result.stdout


def _totals(stdout):
    return json.loads(stdout[:stdout.index('\n}') + 2])['totals']


def _check_record(tmp_path, record, *flags):
    path = tmp_path / 'live.json'
    path.write_text(json.dumps(record))
    return _check_rays(*flags, str(path))


def test_valid_recording_passes(tmp_path):
    code, out = _check_record(tmp_path, _recording())
    assert code == 0, out
    totals = _totals(out)
    assert totals['matched_frame_pairs'] == 7 and totals['empty_frames'] == 3
    assert totals['multi_region_frames'] == 2 and totals['rays'] == 6


def test_startup_gap_needs_an_explicit_allowance(tmp_path):
    record = _recording()
    for i in range(2):
        record['live_rays'][i] = None
    code, out = _check_record(tmp_path, record)
    assert code == 1 and 'no ray frame' in out
    code, out = _check_record(tmp_path, record, '--startup-missing', '2')
    assert code == 0, out
    assert _totals(out)['documented_startup_missing'] == 2
    record['live_rays'][4] = None  # an interior gap is never allowed
    code, out = _check_record(tmp_path, record, '--startup-missing', '5')
    assert code == 1 and 'no ray frame' in out


def _hot_frame(record):
    return next(i for i, o in enumerate(record['live_obs']) if len(o['regions']) >= 2)


def _corrupt(record, how):
    record = copy.deepcopy(record)
    i = _hot_frame(record)
    rays = record['live_rays'][i]['rays']
    if how == 'direction':
        rays[1][5] += 1e-6  # out of tolerance (1e-9)
    elif how == 'non_finite':
        rays[0][4] = float('nan')
    elif how == 'structure':
        record['live_rays'][i]['rays'] = rays[:1]  # one ray for two regions
    elif how == 'missing_frame':
        record['live_rays'][i] = None
    elif how == 'origin':
        rays[0][1] += 1e-3
    elif how == 'order':
        rays[0][0], rays[1][0] = 1, 0
    elif how == 'empty':
        record.update(stamps=[], live_obs=[], live_rays=[])
    elif how == 'lengths':
        record['live_rays'].pop()
    return record


@pytest.mark.parametrize('how, message', [
    ('direction', 'direction err'),
    ('non_finite', 'non-finite'),
    ('structure', ' rays, n='),
    ('missing_frame', 'no ray frame'),
    ('origin', 'origin err'),
    ('order', 'has index'),
    ('empty', 'no frames'),
    ('lengths', 'ray frames'),
])
def test_corrupted_copies_fail(tmp_path, how, message):
    code, out = _check_record(tmp_path, _corrupt(_recording(), how))
    assert code == 1, out
    assert message in out


MAX_STAMP_NS = (2**31 - 1) * 1_000_000_000 + 999_999_999


def _with_stamp(record, index, value):
    record = copy.deepcopy(record)
    record['stamps'][index] = value
    return record


@pytest.mark.parametrize('index, value', [
    (0, -1), (0, False), (0, True), (0, 1.5e9), (0, '1000'), (0, None),
    (-1, MAX_STAMP_NS + 1),
])
def test_invalid_join_key_stamps_fail(tmp_path, index, value):
    record = _with_stamp(_recording(), index, value)
    code, out = _check_record(tmp_path, record)
    assert code == 1, out
    assert 'is not an int in [0, ' in out


@pytest.mark.parametrize('index, value', [(0, 0), (-1, MAX_STAMP_NS)])
def test_boundary_join_key_stamps_pass(tmp_path, index, value):
    record = _with_stamp(_recording(), index, value)
    code, out = _check_record(tmp_path, record)
    assert code == 0, out


def test_duplicate_join_key_stamps_still_fail(tmp_path):
    record = _recording()
    record = _with_stamp(record, 1, record['stamps'][0])
    code, out = _check_record(tmp_path, record)
    assert code == 1 and 'not unique, increasing' in out


@pytest.mark.skipif(any_stand_ins_installed(), reason='needs the built ROS message packages')
def test_offline_stamp_bound_matches_the_operational_contract():
    import importlib.util

    from warehouse_sim.thermal_observation_ros import MAX_STAMP_NS as operational

    spec = importlib.util.spec_from_file_location('check_rays', CHECK_RAYS)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.MAX_STAMP_NS == operational == MAX_STAMP_NS


def test_missing_input_does_not_pass_vacuously(tmp_path):
    assert _check_rays(str(tmp_path / 'absent.json'))[0] == 1
    assert _check_rays()[0] == 2
