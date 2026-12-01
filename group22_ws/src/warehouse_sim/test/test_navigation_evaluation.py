"""Navigation evaluation: hand-calculated metrics and fake-world failure paths."""
import copy
import hashlib
import importlib.machinery
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
import time

import pytest
from ros_stand_ins import any_stand_ins_installed

EVALUATION = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'evaluation')
PACKAGE = os.path.join(EVALUATION, '..')
S = 1_000_000_000
MS = 1_000_000


def _load(name):
    loader = importlib.machinery.SourceFileLoader(name, os.path.join(EVALUATION, name + '.py'))
    spec = importlib.util.spec_from_loader(name, loader)
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, EVALUATION)
    try:
        loader.exec_module(module)
    finally:
        sys.path.remove(EVALUATION)
    return module


nm = _load('navigation_metrics')
ne = _load('navigation_eval')
SMOKE = os.path.join(EVALUATION, 'scenarios', 'navigation_eval_smoke.json')


def score(samples, start=0, end=4 * S, gap=100 * MS, centre=(0.0, 0.0), radius=1.0, speed=0.01):
    return nm.trajectory_metrics(samples, start, end, max_gap_ns=gap, speed_tolerance_mps=speed,
                                 thermal_centre=centre, zone_radius_m=radius)


def line(t0, t1, p0, p1, step=100 * MS):
    """Return samples every step from (t0, p0) to (t1, p1), straight and uniform."""
    n = (t1 - t0) // step
    return [(t0 + i * step, p0[0] + (p1[0] - p0[0]) * i / n, p0[1] + (p1[1] - p0[1]) * i / n)
            for i in range(n + 1)]


def ok(result):
    assert result['status'] == 'complete', result['problems']
    return result['metrics']


# --- Hand-calculated metrics -----------------------------------------------------------------

def test_four_second_traversal_through_a_unit_circle():
    # (-2, 0) -> (2, 0) in 4 s past a unit circle at the origin: inside for x in (-1, 1).
    m = ok(score(line(0, 4 * S, (-2.0, 0.0), (2.0, 0.0))))
    assert m['min_thermal_distance_m'] == pytest.approx(0.0, abs=1e-12)
    assert m['thermal_exposure_s'] == pytest.approx(2.0, abs=1e-9)
    assert m['thermal_entries'] == 1 and m['starts_inside'] is False
    assert m['distance_travelled_m'] == pytest.approx(4.0, abs=1e-9)
    assert m['stationary_s'] == 0.0 and m['duration_s'] == 4.0


def test_crossing_between_two_outside_samples_counts():
    m = ok(score([(0, -1.5, 0.0), (3 * S, 1.5, 0.0)], end=3 * S, gap=3 * S))
    assert m['min_thermal_distance_m'] == pytest.approx(0.0, abs=1e-12)
    assert m['thermal_exposure_s'] == pytest.approx(2.0, abs=1e-9)
    assert m['thermal_entries'] == 1


def test_tangent_is_no_entry_and_no_exposure():
    m = ok(score(line(0, 4 * S, (-2.0, 1.0), (2.0, 1.0))))
    assert m['min_thermal_distance_m'] == pytest.approx(1.0)
    assert m['thermal_exposure_s'] == 0.0 and m['thermal_entries'] == 0
    # Touching the circle at a vertex from outside is a tangent too.
    v = ok(score([(0, -1.0, 2.0), (S, 0.0, 1.0), (2 * S, 1.0, 2.0)], end=2 * S, gap=S))
    assert v['thermal_exposure_s'] == 0.0 and v['thermal_entries'] == 0
    assert v['min_thermal_distance_m'] == pytest.approx(1.0)


def test_initial_occupancy_is_not_an_entry():
    m = ok(score(line(0, 2 * S, (0.0, 0.0), (2.0, 0.0)), end=2 * S))
    assert m['starts_inside'] is True and m['thermal_entries'] == 0
    assert m['thermal_exposure_s'] == pytest.approx(1.0, abs=1e-9)


def test_exit_and_reentry_count_one_entry_and_shared_vertices_merge():
    out = line(0, 2 * S, (0.0, 0.0), (2.0, 0.0))
    samples = out + line(2 * S, 4 * S, (2.0, 0.0), (0.0, 0.0))[1:]
    m = ok(score(samples))
    assert m['starts_inside'] is True and m['thermal_entries'] == 1
    assert m['thermal_exposure_s'] == pytest.approx(2.0, abs=1e-9)


def test_pause_then_motion_without_a_thermal_source():
    pause = line(0, 2 * S, (-3.0, 0.0), (-3.0, 0.0))
    samples = pause + line(2 * S, 3 * S, (-3.0, 0.0), (-2.0, 0.0))[1:]
    result = score(samples, end=3 * S, centre=None, radius=None)
    m = ok(result)
    assert m['stationary_s'] == pytest.approx(2.0) and m['distance_travelled_m'] == \
        pytest.approx(1.0)
    # Control without a thermal source: distance unavailable, exposure and entries zero.
    assert m['min_thermal_distance_m'] is None
    assert m['thermal_exposure_s'] == 0.0 and m['thermal_entries'] == 0


def test_pure_rotation_is_translationally_stationary():
    rows = [[i * 100 * MS, 0, -4.0, 0.0, 0.3 * i] for i in range(21)]  # recorder rows
    m = ok(score(ne.pose_samples(rows), end=2 * S))
    assert m['distance_travelled_m'] == 0.0 and m['stationary_s'] == pytest.approx(2.0)


def test_horizon_clipping_interpolates_inside_segments():
    samples = [(i * S, -2.0 + i, 0.0) for i in range(5)]  # 1 s apart along x = -2 + t
    m = ok(score(samples, start=S // 4, end=15 * S // 4, gap=S))
    assert m['distance_travelled_m'] == pytest.approx(3.5)
    assert m['thermal_exposure_s'] == pytest.approx(2.0) and m['thermal_entries'] == 1
    inner = ok(score(samples, start=3 * S // 2, end=5 * S // 2, gap=S))
    assert inner['starts_inside'] is True and inner['thermal_entries'] == 0
    assert inner['thermal_exposure_s'] == pytest.approx(1.0)
    assert inner['distance_travelled_m'] == pytest.approx(1.0)


@pytest.mark.parametrize('samples, reason', [
    ([(0, 0.0, 0.0), (2 * S, 1.0, 0.0), (S, 2.0, 0.0)], 'clock reset'),
    ([(0, 0.0, 0.0), (0, 0.5, 0.0), (S, 1.0, 0.0)], 'conflicting duplicate'),
    ([(0.0, 0.0, 0.0), (S, 1.0, 0.0)], 'not integer ns'),
    ([(0, 0.0, 0.0), (S // 2, math.nan, 0.0), (S, 1.0, 0.0)], 'not finite'),
    ([(0, 0.0, 0.0), (S // 2, 0.0, math.inf), (S, 1.0, 0.0)], 'not finite'),
    ([(0, True, 0.0), (S, 0.0, 0.0)], 'not finite'),
    ([(True, 0.0, 0.0), (S, 0.0, 0.0)], 'not integer ns'),
    (None, 'samples must be a list'),
    (5, 'samples must be a list'),
    ('abc', 'samples must be a list'),
    ([(0, 0.0)], 'is not (t_ns, x, y)'),
    ([None], 'is not (t_ns, x, y)'),
    ([{'t': 0, 'x': 0.0, 'y': 0.0}], 'is not (t_ns, x, y)'),
])
def test_invalid_samples_are_a_structured_invalid_result(samples, reason):
    result = score(samples, end=S, gap=S)
    assert result['status'] == 'invalid' and result['metrics'] is None
    assert reason in result['problems'][0]
    json.dumps(result)


def test_agreeing_duplicates_are_merged():
    samples = line(0, 4 * S, (-2.0, 0.0), (2.0, 0.0))
    doubled = samples[:10] + [samples[9]] + samples[10:]
    result = score(doubled)
    assert result['coverage']['duplicates_merged'] == 1
    assert result['metrics'] == score(samples)['metrics']


def test_bad_interval_is_invalid():
    assert score(line(0, S, (0, 0), (1, 0)), start=S, end=S)['status'] == 'invalid'


def test_missing_tail_and_head_are_incomplete_not_zero():
    samples = line(0, 4 * S, (-2.0, 0.0), (2.0, 0.0))
    tail = score(samples[:-1])  # last sample at 3.9 s, interval ends at 4 s
    assert tail['status'] == 'incomplete' and tail['metrics'] is None
    assert 'interval end' in tail['problems'][0]
    head = score(samples[1:])
    assert head['status'] == 'incomplete' and 'interval start' in head['problems'][0]


def test_excessive_gap_is_incomplete_and_the_limit_is_inclusive():
    samples = line(0, 4 * S, (-2.0, 0.0), (2.0, 0.0))
    gapped = score(samples[:15] + samples[16:])  # 200 ms gap
    assert gapped['status'] == 'incomplete' and 'exceeds' in gapped['problems'][0]
    assert gapped['coverage']['largest_gap_in_interval_ns'] == 200 * MS
    assert score(samples)['coverage']['largest_gap_in_interval_ns'] == 100 * MS
    # A large gap entirely before the interval does not matter.
    early = [(-5 * S, -2.0, 0.0)] + samples
    assert score(early)['status'] == 'complete'


@pytest.mark.parametrize('kwargs, reason', [
    ({'speed': True}, 'speed tolerance'),
    ({'speed': math.inf}, 'speed tolerance'),
    ({'speed': math.nan}, 'speed tolerance'),
    ({'radius': True}, 'zone radius'),
    ({'radius': math.inf}, 'zone radius'),
    ({'radius': math.nan}, 'zone radius'),
    ({'centre': (0.0, math.nan)}, 'thermal centre'),
    ({'centre': (True, 0.0)}, 'thermal centre'),
    ({'centre': (0.0,)}, 'thermal centre'),
    ({'centre': 5.0}, 'thermal centre'),
    ({'centre': 'ab'}, 'thermal centre'),
    ({'centre': (0.0, 0.0), 'radius': None}, 'thermal centre'),
    ({'gap': True}, 'max_gap_ns'),
    ({'start': True}, 'interval'),
])
def test_malformed_configuration_is_a_structured_invalid_result(kwargs, reason):
    result = score(line(0, 4 * S, (-2.0, 0.0), (2.0, 0.0)), **kwargs)
    assert result['status'] == 'invalid' and result['metrics'] is None
    assert reason in result['problems'][0], result['problems']
    json.dumps(result)  # structured and serialisable


def test_accepted_finite_inputs_keep_their_conventions():
    integral = ok(score(line(0, 4 * S, (-2, 0), (2, 0)), centre=[0, 0], radius=1, speed=0))
    assert integral == ok(score(line(0, 4 * S, (-2.0, 0.0), (2.0, 0.0)), speed=0.0))


# --- Fake world for setup and capture ----------------------------------------------------------

class FakeWorld:
    """Gazebo stand-in with GzWorld's interface; each snapshot advances 0.8 s."""

    world_name = 'warehouse_a'

    def __init__(self, models=None):
        self.models = {'ground_plane': [{'entity': 1, 'parent': 0, 'pose': [0.0] * 6}],
                       'warehouse_robot': [{'entity': 9, 'parent': 0,
                                            'pose': [-4.0, 0.0, 0.0, 0.0, 0.0, 0.0]}]}
        self.models.update(models or {})
        self.kelvin = {}
        self.sim_ns = 2 * S
        self.next_entity = 100
        self.created = []
        self.down = False
        self.on_snapshot = None
        self.snapshots = 0
        self.create_result = None  # entity id to report instead of a new one
        self.create_error = None

    def snapshot(self):
        if self.down:
            raise RuntimeError('state: no reply')
        self.snapshots += 1
        if self.on_snapshot:
            self.on_snapshot(self)
        self.sim_ns += 800 * MS
        return {'sim_ns': self.sim_ns, 'paused': False,
                'models': copy.deepcopy(self.models),
                'thermal_kelvin': copy.deepcopy(self.kelvin)}

    def create(self, sdf, name, x, y, z, yaw):
        self.created.append(name)
        if self.create_error:
            raise RuntimeError(self.create_error)
        if self.create_result is not None:
            return self.create_result
        self.next_entity += 1
        self.models[name] = [{'entity': self.next_entity, 'parent': 0,
                              'pose': [x, y, z, 0.0, 0.0, yaw]}]
        if '<temperature>' in sdf:
            self.kelvin[name] = [float(sdf.split('<temperature>')[1].split('<')[0])]
        return self.next_entity

    def scene(self):
        out = {}
        for name, entries in self.models.items():
            visuals = ([{'type': 'CONE', 'radius': 0.25, 'length': 0.6}] if name in self.kelvin
                       else [{'type': 'BOX', 'size': [0.73, 0.58, 0.3]}])
            out[name] = {'id': entries[0]['entity'], 'pose': entries[0]['pose'][:3],
                         'visuals': visuals}
        return out


def scenario():
    return ne.load_scenario(SMOKE)[0]


def run_setup(world, sc=None, rows=None):
    rows = [] if rows is None else rows
    record = {}
    try:
        ne.setup_fixtures(world, sc or scenario(), PACKAGE, rows.append, record)
    finally:
        run_setup.last = record
    return record, rows


def test_smoke_scenario_is_valid_and_in_free_space():
    from warehouse_sim.safe_spawn import SafeSpawnArea
    sc = scenario()
    area = SafeSpawnArea('warehouse_a', robot_xy=(-4.0, 0.0),
                         yaml_path=os.path.join(PACKAGE, 'config', 'ground_truth_a.yaml'))
    assert ne.validate_scenario(sc, area) == []
    assert ne.launch_arguments(sc).split() == [
        'world:=warehouse_a.sdf', 'x:=-4.0', 'y:=0.0', 'yaw:=0.0', 'random_hazards:=false',
        'hazard_discovery:=false', 'box_discovery:=false', 'thermal_shadow_supervisor:=true',
        'thermal_threshold:=155']


@pytest.mark.parametrize('change, problem', [
    (lambda s: s.update(world='warehouse_b'), 'not supported live'),
    (lambda s: s['launch'].update(world='warehouse_b.sdf'), 'launch world'),
    (lambda s: s['fixtures'][0].update(name='fire_hazard_001'), 'fixture names must match'),
    (lambda s: s['fixtures'][1].update(kind='thermal_source', kelvin=400.0), 'at most one'),
    (lambda s: s['fixtures'][1].update(x=1.5, y=0.0), 'not in verified free space (rack_1)'),
    (lambda s: s['launch'].update(x=-3.0), 'differ from robot_start'),
])
def test_scenario_problems_are_rejected(change, problem):
    from warehouse_sim.safe_spawn import SafeSpawnArea
    sc = scenario()
    change(sc)
    area = SafeSpawnArea('warehouse_a', robot_xy=(-4.0, 0.0),
                         yaml_path=os.path.join(PACKAGE, 'config', 'ground_truth_a.yaml'))
    assert any(problem in p for p in ne.validate_scenario(sc, area)), \
        ne.validate_scenario(sc, area)


def test_setup_creates_and_verifies_both_fixtures():
    world = FakeWorld()
    record, rows = run_setup(world)
    assert record['complete'] is True and world.created == ['nav_eval_thermal_1',
                                                            'nav_eval_box_1']
    fire, box = record['fixtures']
    assert fire['verified']['kelvin'] == [473.15] and box['verified']['kelvin'] == []
    assert fire['entity'] == 101 and box['entity'] == 102
    assert [r['phase'] for r in rows] == ['pre_setup', 'post_setup']
    with open(os.path.join(PACKAGE, 'models', 'box', 'model.sdf'), 'rb') as stream:
        assert box['asset']['sha256'] == hashlib.sha256(stream.read()).hexdigest()
    assert record['robot']['verified']['entity'] == 9


@pytest.mark.parametrize('models, reason', [
    ({'nav_eval_thermal_1': [{'entity': 50, 'parent': 0, 'pose': [-2.0, 0.5, 0, 0, 0, 0]}]},
     'not fresh'),
    ({'fire_hazard_001': [{'entity': 50, 'parent': 0, 'pose': [0.0] * 6}]}, 'not fresh'),
    ({'nav_eval_other': [{'entity': 50, 'parent': 0, 'pose': [0.0] * 6}]}, 'not fresh'),
])
def test_pre_existing_models_are_never_adopted(models, reason):
    world = FakeWorld(models)
    with pytest.raises(ne.AcquisitionError) as error:
        run_setup(world)
    assert error.value.status == 'invalid' and reason in error.value.reason
    assert world.created == [], 'nothing is created in a world that is not fresh'


def test_create_resolving_to_a_pre_existing_entity_is_invalid():
    world = FakeWorld()
    world.create_result = 9  # the robot's entity
    with pytest.raises(ne.AcquisitionError) as error:
        run_setup(world)
    assert 'pre-existing entity' in error.value.reason


def test_ambiguous_create_keeps_partial_diagnostics():
    world = FakeWorld()
    world.create_error = 'create/blocking: no reply'
    with pytest.raises(ne.AcquisitionError) as error:
        run_setup(world)
    assert error.value.status == 'invalid' and 'relaunch' in error.value.reason
    assert run_setup.last['complete'] is False
    assert run_setup.last['fixtures'][0]['name'] == 'nav_eval_thermal_1'
    assert run_setup.last['fixtures'][0]['entity'] is None


def test_absent_or_mismatched_world_is_invalid():
    world = FakeWorld()
    world.down = True
    with pytest.raises(ne.AcquisitionError) as error:
        run_setup(world)
    assert 'did not answer' in error.value.reason and world.created == []


@pytest.mark.parametrize('pose, reason', [
    ([-3.5, 0.0, 0.0, 0.0, 0.0, 0.0], 'robot at'),
    ([math.nan, 0.0, 0.0, 0.0, 0.0, 0.0], 'finite pose'),
])
def test_robot_start_evidence_must_match_the_scenario(pose, reason):
    world = FakeWorld({'warehouse_robot': [{'entity': 9, 'parent': 0, 'pose': pose}]})
    with pytest.raises(ne.AcquisitionError, match=reason) as error:
        run_setup(world)
    assert error.value.status == 'invalid' and world.created == []


def _hotter(world, original):
    return lambda sdf, *args: original(sdf.replace('473.15', '500.0'), *args)


def _nan_kelvin(world, original):
    def created(sdf, name, *args):
        entity = original(sdf, name, *args)
        if name in world.kelvin:
            world.kelvin[name] = [math.nan]
        return entity
    return created


def _misplaced_box(world, original):
    return lambda sdf, name, x, *args: original(
        sdf, name, x + (0.1 if name == 'nav_eval_box_1' else 0.0), *args)


@pytest.mark.parametrize('create, reason', [
    (_hotter, 'nav_eval_thermal_1 thermal temperature'),
    (_nan_kelvin, 'nav_eval_thermal_1 thermal temperature'),
    (_misplaced_box, 'nav_eval_box_1 moved: xy 0.1000 m'),
])
def test_setup_rejects_unverified_fixture_evidence(create, reason):
    world = FakeWorld()
    world.create = create(world, world.create)
    with pytest.raises(ne.AcquisitionError, match=reason) as error:
        run_setup(world)
    assert error.value.status == 'invalid'
    assert run_setup.last['complete'] is False


def test_wrong_visual_asset_is_invalid():
    world = FakeWorld()
    world.scene = lambda: {n: {'id': e[0]['entity'], 'pose': [0, 0, 0],
                               'visuals': [{'type': 'SPHERE'}]} for n, e in world.models.items()}
    with pytest.raises(ne.AcquisitionError, match='commanded asset'):
        run_setup(world)


# --- Capture: live abort/continue per finding ----------------------------------------------------

def _measure(world, record, rows, sc=None, **kwargs):
    capture = {}
    kwargs.setdefault('sleep', lambda s: None)
    try:
        ne.measure(world, record['fixtures'], sc or scenario(), rows.append, record=capture,
                   **kwargs)
    finally:
        _measure.last = capture
    return capture


def test_capture_checks_bracket_the_horizon():
    world = FakeWorld()
    record, rows = run_setup(world)
    capture = _measure(world, record, rows)
    assert capture['end_ns'] - capture['start_ns'] == 12 * S
    phases = [r['phase'] for r in rows[2:]]
    assert phases[0] == 'before' and phases[-1] == 'after'
    assert set(phases[1:-1]) == {'during', 'tail'} and phases[-2] == 'tail'
    assert rows[-2]['sim_ns'] >= capture['end_ns'] > rows[-3]['sim_ns']
    assert rows[-1]['sim_ns'] >= capture['end_ns'] + S // 2


# Snapshots: 1 pre-setup (2.8 s), 2 post-setup (3.6 s), 3 the start check (4.4 s, 'before'),
# then one per 0.8 s; the interval is [4.4, 16.4) s, snapshot 18 (16.4 s) is the tail
# and snapshot 19 (17.2 s) the final 'after' check.
START_SNAPSHOT, MID_SNAPSHOT, TAIL_SNAPSHOT, LAST_SNAPSHOT = 3, 8, 18, 19


def at_snapshot(number, change, until=None):
    def edit(world):
        def inject(w):
            if w.snapshots == number:
                change(w)
            if until is not None and w.snapshots == until:
                change.restore(w)
        world.on_snapshot = inject
    return edit


def push_box(dx=0.1):
    def change(w):
        w.models['nav_eval_box_1'][0]['pose'][0] += dx
    return change


def with_policy(policy):
    sc = scenario()
    sc['box_displacement'] = policy
    return sc


@pytest.mark.parametrize('snapshot, change, category, kind, phase', [
    (MID_SNAPSHOT, lambda w: w.models.pop('nav_eval_box_1'), 'fixture_missing', 'invalid',
     'during'),
    (MID_SNAPSHOT, lambda w: w.models['nav_eval_box_1'][0].update(entity=777),
     'identity_changed', 'invalid', 'during'),
    (MID_SNAPSHOT, lambda w: w.models['nav_eval_thermal_1'][0].update(entity=777),
     'identity_changed', 'invalid', 'during'),
    (MID_SNAPSHOT, lambda w: w.models['nav_eval_thermal_1'][0]['pose'].__setitem__(1, 0.6),
     'thermal_source_moved', 'invalid', 'during'),
    (MID_SNAPSHOT, lambda w: w.kelvin.update(nav_eval_thermal_1=[300.0]),
     'thermal_temperature_mismatch', 'invalid', 'during'),
    (MID_SNAPSHOT, lambda w: w.kelvin.update(nav_eval_thermal_1=[math.nan]),
     'thermal_temperature_mismatch', 'invalid', 'during'),
    (MID_SNAPSHOT, lambda w: w.models.update(box_hazard_001=[{'entity': 600, 'parent': 0,
                                                              'pose': [0.0] * 6}]),
     'operational_hazard_present', 'invalid', 'during'),
    (START_SNAPSHOT, push_box(), 'box_displaced', 'invalid', 'before'),
    (MID_SNAPSHOT, push_box(), 'box_displaced', 'deviation', 'during'),
    (TAIL_SNAPSHOT, push_box(), 'box_displaced', 'deviation', 'tail'),
])
def test_each_fixture_finding_aborts_or_continues_the_capture(snapshot, change, category, kind,
                                                              phase):
    sc = with_policy('record_deviation')
    world = FakeWorld()
    record, rows = run_setup(world, sc)
    at_snapshot(snapshot, change)(world)
    if kind == 'invalid':
        with pytest.raises(ne.AcquisitionError) as error:
            _measure(world, record, rows, sc=sc)
        assert error.value.status == 'invalid' and f'({phase})' in error.value.reason
        assert len(_measure.last['checks']) == snapshot - 2  # kept up to the failing check
    else:
        _measure(world, record, rows, sc=sc)
        assert rows[-1]['phase'] == 'after', 'the capture continued to the declared horizon'
    row = rows[snapshot - 1]
    assert row['phase'] == phase
    found = ne.check_findings(row, record['fixtures'], sc['fixture_tolerance'])
    assert [(f['category'], ne.disposition(f, phase)) for f in found] == [(category, kind)]


def test_unavailable_checks_end_in_a_bounded_incomplete_capture():
    world = FakeWorld()
    record, rows = run_setup(world)
    world.down = True
    sc = scenario()
    sc['capture']['wall_timeout_s'] = 0.3
    sc['capture']['check_period_s'] = 0.05
    with pytest.raises(ne.AcquisitionError) as error:
        _measure(world, record, rows, sc=sc, sleep=time.sleep)
    assert error.value.status == 'incomplete'
    assert all(r['error'] for r in rows[2:]) and _measure.last['start_ns'] is None


# --- Offline summary and replay ----------------------------------------------------------------

MODES = ('detection', 'motion', 'motion_direction')
FINALIZED, PROVISIONAL = 2, 4


def advisory_group(seq, decision, recommendations=('no_request',) * 3, onset=(), modes=MODES,
                   count=3, session=1, prev=None, kind=FINALIZED, expires=None, mono=None):
    """One published advisory event: one message per mode, all with the same sequence."""
    return [{'k': 'advisory', 'mono': decision if mono is None else mono, 'clock': decision,
             'session': session, 'seq': seq, 'prev': seq - 1 if prev is None else prev,
             'count': count, 'kind': kind, 'mode': mode, 'decision': decision,
             'recommendation': rec, 'has_expiry': expires is not None,
             'expires': 0 if expires is None else expires, 'onset': mode in onset}
            for mode, rec in zip(modes, recommendations)]


READY = {'k': 'ready', 'mono': 0, 'clock': 0, 'first_clock': 0, 'expect_advisory': True,
         'advisory_publishers': 1, 'advisory_event': None,
         'conditions': {'clock_advancing': True, 'advisory_publisher_matched': True,
                        'advisory_group_received': True}}


def ros_stream(end, observations=True, regions=0):
    """Observer rows: /clock every 10 ms and one no-request advisory event every 100 ms."""
    ros = [READY, {'k': 'graph', 'label': 'start', 'mono': 0, 'clock': 0,
                   'nodes': ['/thermal_shadow_supervisor', '/navigation_eval_observer'],
                   'own_publishers': ['/parameter_events', '/rosout'],
                   'publishers': {'/cmd_vel': 0}, 'subscribers': {}}]
    for i, t in enumerate(range(0, end + S, 10 * MS)):
        ros.append({'k': 'clock', 'mono': i * 10 * MS, 'clock': t})
        if i % 10 == 0:
            ros.extend(advisory_group(i // 10 + 1, t))
            if observations:
                ros.append({'k': 'observation', 'mono': i * 10 * MS, 'clock': t,
                            'stamp': t, 'threshold': 155, 'regions': regions})
    return ros + [dict(ros[1], label='end'), {'k': 'end', 'mono': 0}]


def attempt(tmp_path, observations=True, tail=True, sc=None, world_edit=None, ros_edit=None):
    """Write a complete synthetic attempt to tmp_path; return (record, sidecars)."""
    sc = sc or scenario()
    world = FakeWorld()
    record, rows = run_setup(world, sc)
    if world_edit:
        world_edit(world)
    capture = _measure(world, record, rows, sc=sc)
    end = capture['end_ns']
    ros = ros_stream(end, observations)
    if ros_edit:
        ros = ros_edit(ros)
    last = end + S if tail else end - S
    poses = [[t, 0, -4.0, 0.0, 0.0] for t in range(0, last, 10 * MS)]
    sidecars = {
        'checks.jsonl': ''.join(json.dumps(r) + '\n' for r in rows).encode(),
        'poses.jsonl': ''.join(json.dumps(r) + '\n' for r in poses).encode(),
        'ros.jsonl': ''.join(json.dumps(r) + '\n' for r in ros).encode()}
    full = {'schema': ne.SCHEMA, 'scenario': {'sha256': 'x', 'content': sc},
            'readiness': {'observer': READY, 'mono_ns': 1,
                          'pose': {'rows': 2, 'first_sim_ns': 0, 'last_sim_ns': 10 * MS,
                                   'last_mono_ns': 1}},
            'setup': record, 'capture': capture, 'failure': None,
            'children': {'ros_observer': {'returncode': 0}, 'pose_recorder': {'returncode': 0}},
            'sidecars': {n: {'sha256': hashlib.sha256(b).hexdigest()}
                         for n, b in sidecars.items()}}
    for name, data in sidecars.items():
        (tmp_path / name).write_bytes(data)
    (tmp_path / 'capture.json').write_text(json.dumps(full))
    (tmp_path / 'summary.json').write_text(json.dumps(ne.summarise(full, sidecars)))
    return full, sidecars


def states(coverage):
    return {mode: item['state'] for mode, item in coverage['initial_state'].items()}


def test_valid_attempt_without_detections_or_requests_is_a_valid_measurement(tmp_path):
    record, sidecars = attempt(tmp_path)
    summary = ne.summarise(record, sidecars)
    assert summary['acquisition'] == {'status': 'valid',
                                      'problems': {'invalid': [], 'incomplete': []}}
    assert summary['valid_measurement'] is True
    m = summary['trajectory']['metrics']
    assert m['distance_travelled_m'] == 0.0 and m['stationary_s'] == 12.0
    assert m['min_thermal_distance_m'] == pytest.approx(math.hypot(2.0, 0.5))
    assert summary['ros']['observation']['with_regions'] == 0  # a miss is no exclusion
    assert summary['settings']['thermal_threshold']['status'] == 'verified'
    checks = summary['fixture_checks']
    assert checks['covers_interval'] is True and checks['count'] == 17
    assert checks['findings'] == [] and checks['scenario_deviations'] == []
    assert checks['box_policy'] == 'require_fixed'
    coverage = summary['advisory_coverage']
    assert coverage['status'] == 'complete'
    assert states(coverage) == dict.fromkeys(MODES, 'no_request')
    assert coverage['subscriber_before_boundary'] == 'readiness'
    assert summary['boundary']['ready_before_fixture_creation'] is True
    assert summary['mission_timing']['status'] == 'monotonic'


def test_box_proximity_is_never_thermal_exposure(tmp_path):
    record, sidecars = attempt(tmp_path)
    box_only = copy.deepcopy(record)
    box_only['setup']['fixtures'] = [f for f in box_only['setup']['fixtures']
                                     if f['kind'] == 'physical_box']
    trajectory = ne.summarise(box_only, sidecars)['trajectory']
    assert trajectory['parameters']['thermal_centre'] is None
    m = trajectory['metrics']
    assert m['min_thermal_distance_m'] is None
    assert m['thermal_exposure_s'] == 0.0 and m['thermal_entries'] == 0


def test_missing_pose_tail_is_an_incomplete_measurement_not_a_zero(tmp_path):
    record, sidecars = attempt(tmp_path, tail=False)
    summary = ne.summarise(record, sidecars)
    assert summary['acquisition']['status'] == 'valid'
    assert summary['trajectory']['status'] == 'incomplete'
    assert summary['trajectory']['metrics'] is None and summary['valid_measurement'] is False


def test_unverified_threshold_and_failed_children_are_incomplete(tmp_path):
    record, sidecars = attempt(tmp_path, observations=False)
    record['children']['pose_recorder']['returncode'] = -9
    summary = ne.summarise(record, sidecars)
    problems = summary['acquisition']['problems']['incomplete']
    assert summary['acquisition']['status'] == 'incomplete'
    assert 'setting thermal_threshold unverified' in problems
    assert 'pose_recorder exited with -9' in problems


@pytest.mark.parametrize('snapshot, first, last_conforming', [
    (MID_SNAPSHOT, ('during', 8_400_000_000), ('during', 7_600_000_000)),
    (TAIL_SNAPSHOT, ('tail', 16_400_000_000), ('during', 15_600_000_000)),
])
def test_box_deviation_after_the_start_keeps_a_valid_measurement(tmp_path, snapshot, first,
                                                                 last_conforming):
    record, sidecars = attempt(tmp_path, sc=with_policy('record_deviation'),
                               world_edit=at_snapshot(snapshot, push_box()))
    summary = ne.summarise(record, sidecars)
    assert summary['acquisition']['status'] == 'valid', summary['acquisition']
    assert summary['valid_measurement'] is True
    assert summary['trajectory']['metrics']['stationary_s'] == 12.0
    deviation, = summary['fixture_checks']['scenario_deviations']
    assert deviation['fixture'] == 'nav_eval_box_1' and deviation['cause'] == 'unknown'
    assert (deviation['first_observed']['phase'], deviation['first_observed']['sim_ns']) == first
    assert (deviation['last_conforming']['phase'], deviation['last_conforming']['sim_ns']) == \
        last_conforming
    assert deviation['first_observed']['displacement_xy_z_yaw'][0] == pytest.approx(0.1)
    assert deviation['max_displacement_xy_z_yaw'][0] == pytest.approx(0.1)
    assert deviation['observations'] == LAST_SNAPSHOT - snapshot + 1
    assert {(f['category'], f['disposition']) for f in summary['fixture_checks']['findings']} \
        == {('box_displaced', 'deviation')}


def test_fixed_box_conformance_keeps_the_evidence_but_fails_the_attempt(tmp_path):
    record, sidecars = attempt(tmp_path, world_edit=at_snapshot(MID_SNAPSHOT, push_box()))
    assert scenario()['box_displacement'] == 'require_fixed'  # the development smoke
    summary = ne.summarise(record, sidecars)
    assert summary['acquisition']['problems']['invalid'] == [
        'fixed-box conformance required by the scenario: nav_eval_box_1 displaced (first '
        'observed at check 7, during)']
    assert summary['trajectory']['status'] == 'complete', 'geometry is still computed'
    assert summary['fixture_checks']['scenario_deviations'][0]['first_observed']['check'] == 7


def test_unavailable_fixture_pose_during_the_mission_is_incomplete(tmp_path):
    saved = {}

    def hide(w):
        saved['pose'] = w.models['nav_eval_box_1'][0]['pose']
        w.models['nav_eval_box_1'][0]['pose'] = None

    hide.restore = lambda w: w.models['nav_eval_box_1'][0].update(pose=saved['pose'])
    record, sidecars = attempt(tmp_path, sc=with_policy('record_deviation'),
                               world_edit=at_snapshot(MID_SNAPSHOT, hide, until=MID_SNAPSHOT + 1))
    summary = ne.summarise(record, sidecars)
    assert summary['acquisition']['problems']['incomplete'] == [
        'pose_unavailable nav_eval_box_1: 1 check(s), first check 7 (during)']
    assert summary['fixture_checks']['scenario_deviations'] == []


def test_replay_is_read_only_and_identical(tmp_path, capsys):
    attempt(tmp_path, sc=with_policy('record_deviation'),
            world_edit=at_snapshot(MID_SNAPSHOT, push_box()))
    before = {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in tmp_path.iterdir()}
    os.chmod(tmp_path, 0o555)
    try:
        assert ne.replay(str(tmp_path)) == 0
    finally:
        os.chmod(tmp_path, 0o755)
    assert {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in tmp_path.iterdir()} == before
    out = json.loads(capsys.readouterr().out)
    assert out['replay'] == 'identical'
    assert out['scenario_deviations'][0]['first_observed']['phase'] == 'during'
    assert out['advisory_coverage']['status'] == 'complete'


def test_replay_detects_tampering_and_other_summary_versions(tmp_path, capsys):
    attempt(tmp_path)
    stored = json.loads((tmp_path / 'summary.json').read_text())
    stored.pop('summary_schema')  # as stored by an earlier evaluator version
    (tmp_path / 'summary.json').write_text(json.dumps(stored))
    assert ne.replay(str(tmp_path)) == 1
    out = json.loads(capsys.readouterr().out)
    assert (out['replay'], out['stored_summary_schema']) == ('not_comparable', None)
    stored['summary_schema'] = ne.SUMMARY_SCHEMA
    (tmp_path / 'summary.json').write_text(json.dumps(stored))
    poses = (tmp_path / 'poses.jsonl').read_bytes()
    (tmp_path / 'poses.jsonl').write_bytes(poses.replace(b'-4.0', b'-3.0', 1))
    assert ne.replay(str(tmp_path)) == 1
    out = json.loads(capsys.readouterr().out)
    assert out['replay'] == 'differs'
    assert out['acquisition']['problems']['invalid'] == [
        'poses.jsonl does not match its recorded digest']


def test_old_capture_records_still_summarise(tmp_path):
    record, sidecars = attempt(tmp_path)
    record['schema'] = 'navigation_eval_capture/1'
    record['scenario']['content'].pop('box_displacement')
    record.pop('readiness')
    summary = ne.summarise(record, sidecars)
    assert summary['fixture_checks']['box_policy'] == 'require_fixed'
    assert summary['advisory_coverage']['status'] == 'incomplete'
    assert summary['boundary']['ready_before_fixture_creation'] is False


# --- Advisory coverage (pure reasoning on advisory events) ---------------------------------------

def test_duplicated_modes_never_count_as_a_complete_group():
    event, = ne.advisory_events(advisory_group(3, S, modes=('motion', 'motion', 'detection')))
    assert event['n'] == event['count'] == 3 and event['complete'] is False
    assert event['duplicated_modes'] is True


def groups(first, last, onset_at=None, standing_from=None, skip=()):
    """Advisory events every 100 ms in [first, last] s (decision times)."""
    out = []
    for i in range(int(round(first * 10)), int(round(last * 10)) + 1):
        t = i * 100 * MS
        recs = ('request_reassessment', 'monitor', 'monitor') \
            if standing_from is not None and t >= standing_from * S else ('no_request',) * 3
        if i not in skip:
            out.append(advisory_group(i + 1, t, recs,
                                      ('detection',) if onset_at == t / S else ()))
    return out


def edges(before=S, after=S + 10 * MS, ready=True):
    """Boundary edges: receipts with mono < before precede the start check."""
    return {'ready_before_fixture_creation': ready, 'advisory_ready': ready,
            'ready_mono_ns': None, 'start_check_before_mono_ns': before,
            'start_check_after_mono_ns': after}


def cover(events, start=S, end=3 * S, boundary=None, clock_resets=0):
    messages = [message for event in events for message in event]
    return ne.advisory_coverage(ne.advisory_events(messages), start, end, True,
                                boundary or edges(), clock_resets)


NO_ONSETS: dict = {'before_start': {}, 'in_window': {}, 'after_end': {}}
REQUESTED = {'detection': 'reassessment_requested', 'motion': 'monitoring',
             'motion_direction': 'monitoring'}


@pytest.mark.parametrize('events, initial, onsets', [
    (groups(0.0, 4.0), dict.fromkeys(MODES, 'no_request'), NO_ONSETS),
    (groups(0.0, 4.0, onset_at=2.0, standing_from=2.0), dict.fromkeys(MODES, 'no_request'),
     dict(NO_ONSETS, in_window={'detection': [2 * S]})),
    # A standing request before the start is no new onset.
    (groups(0.0, 4.0, onset_at=0.5, standing_from=0.5), REQUESTED,
     dict(NO_ONSETS, before_start={'detection': [S // 2]})),
    # All modes monitoring: zero standing requests.
    ([advisory_group(i + 1, i * 100 * MS, ('monitor',) * 3) for i in range(41)],
     dict.fromkeys(MODES, 'monitoring'), NO_ONSETS),
])
def test_complete_coverage_initial_state_and_onsets(events, initial, onsets):
    result = cover(events)
    assert result['status'] == 'complete', result['problems']
    assert states(result) == initial and result['onsets'] == onsets
    assert result['subscriber_before_boundary'] == 'receipt'
    assert result['initial_state']['detection']['message']['delivered_before_boundary'] is True


def test_advice_expiring_exactly_at_the_start_is_unknown():
    def events(expiry):
        out = [advisory_group(i + 1, i * 100 * MS, ('monitor',) * 3) for i in range(9)]
        # The last event before the start: detection expires at `expiry`.
        out += [advisory_group(10, 900 * MS, ('monitor',), modes=('detection',), count=1,
                               expires=expiry)]
        return out + [advisory_group(i + 1, i * 100 * MS, ('monitor',) * 3)
                      for i in range(10, 41)]

    at_start = cover(events(S))
    detection = at_start['initial_state']['detection']
    assert detection['state'] == 'unknown' and 'expired' in detection['reason']
    assert detection['message']['expires_ns'] == S
    assert states(at_start) == dict.fromkeys(MODES, 'monitoring') | {'detection': 'unknown'}
    assert at_start['status'] == 'incomplete'
    later = cover(events(S + 1))  # still valid at the start
    assert states(later) == dict.fromkeys(MODES, 'monitoring')
    assert later['status'] == 'complete', later['problems']


def test_provisional_preview_never_overwrites_an_active_request():
    request = ('request_reassessment', 'monitor', 'monitor')
    events = [advisory_group(1, 200 * MS, ('no_request',) * 3),
              advisory_group(2, 500 * MS, request, onset=('detection',)),
              # A partial (one-mode) provisional preview, then one flagged as an onset.
              advisory_group(3, 800 * MS, ('no_request',), modes=('detection',), count=1,
                             kind=PROVISIONAL),
              advisory_group(4, 900 * MS, ('request_reassessment',), modes=('detection',),
                             count=1, kind=PROVISIONAL, onset=('detection',))]
    events += [advisory_group(i - 5, i * 100 * MS, request) for i in range(10, 33)]
    result = cover(events)
    assert states(result) == REQUESTED
    assert result['initial_state']['detection']['message']['seq'] == 2
    assert result['onsets'] == dict(NO_ONSETS, before_start={'detection': [500 * MS]})
    assert [f['seq'] for f in result['onset_flags_not_counted']] == [4]
    assert result['status'] == 'complete', result['problems']


def test_pre_start_decision_received_after_the_boundary():
    late = 5 * S  # every receipt after the boundary check
    events = [advisory_group(i + 1, i * 100 * MS, ('monitor',) * 3, mono=late + i)
              for i in range(41)]
    result = cover(events)
    assert states(result) == dict.fromkeys(MODES, 'monitoring')  # decision time decides
    message = result['initial_state']['detection']['message']
    assert message['decision_ns'] == 900 * MS and message['delivered_before_boundary'] is False
    assert result['subscriber_before_boundary'] == 'unknown'
    assert result['problems'] == ['subscriber availability before the mission boundary unknown']
    # Earlier receipts precede the boundary; only the holding message arrives late.
    mixed = [advisory_group(i + 1, i * 100 * MS, ('monitor',) * 3) for i in range(9)]
    mixed += [advisory_group(10, 900 * MS, ('monitor',) * 3, mono=late)]
    mixed += [advisory_group(i + 1, i * 100 * MS, ('monitor',) * 3) for i in range(10, 41)]
    result = cover(mixed)
    assert result['subscriber_before_boundary'] == 'receipt'
    assert result['initial_state']['motion']['message']['delivered_before_boundary'] is False
    between = cover(mixed, boundary=edges(after=late + 1))
    assert between['initial_state']['motion']['message']['delivered_before_boundary'] == \
        'indeterminate'


@pytest.mark.parametrize('events, reason', [
    # First receipt after the start, already maintaining a request (the retained smoke).
    (groups(1.5, 4.0, standing_from=0.0), 'no authoritative message decided before the start'),
    # The event decided at the start is lost: a pre-start update cannot be excluded.
    (groups(0.0, 4.0, skip=(10,)), 'lost update'),
])
def test_initial_state_unknown(events, reason):
    result = cover(events)
    assert states(result) == dict.fromkeys(MODES, 'unknown')
    assert reason in result['initial_state']['motion']['reason']
    assert result['onsets']['in_window'] == {}, 'a maintained request is no onset'
    assert result['status'] == 'incomplete'


@pytest.mark.parametrize('events, kwargs, problem', [
    (groups(0.0, 2.5), {}, 'does not reach the mission end'),
    (groups(0.0, 4.0, skip=(20,)), {}, 'sequence gaps'),
    (groups(0.0, 1.9) + [advisory_group(21, 2 * S, modes=('detection', 'detection', 'motion'))]
     + groups(2.1, 4.0), {}, '1 with duplicated modes, 0 redelivered'),
    # Event 20 delivered again after event 21.
    (groups(0.0, 2.0) + [advisory_group(20, 1.9 * S)] + groups(2.1, 4.0), {},
     '0 with duplicated modes, 1 redelivered'),
    (groups(0.0, 4.0), {'boundary': edges(ready=False)}, 'ready before fixture creation'),
    (groups(0.0, 4.0), {'clock_resets': 1}, 'clock reset'),
    (groups(0.0, 2.0) + [advisory_group(1, 2.1 * S, session=2, prev=0)], {}, 'clock reset'),
])
def test_incomplete_advisory_coverage(events, kwargs, problem):
    result = cover(events, **kwargs)
    assert result['status'] == 'incomplete'
    assert any(problem in p for p in result['problems']), result['problems']


def test_coverage_is_not_applicable_without_the_supervisor():
    result = ne.advisory_coverage([], S, 2 * S, False, edges())
    assert result == {'status': 'not_applicable', 'problems': []}


def test_incomplete_advisory_coverage_leaves_a_valid_geometric_measurement(tmp_path):
    def late_start(ros):  # drop every advisory decided before 6 s (after the 4.4 s start)
        return [r for r in ros if r['k'] != 'advisory' or r['decision'] >= 6 * S]

    record, sidecars = attempt(tmp_path, ros_edit=late_start)
    summary = ne.summarise(record, sidecars)
    assert summary['valid_measurement'] is True
    assert summary['acquisition']['status'] == 'valid'
    assert summary['advisory_coverage']['status'] == 'incomplete'
    assert states(summary['advisory_coverage']) == dict.fromkeys(MODES, 'unknown')
    advisory = summary['ros']['advisory']
    # Kept: 6.0 .. 17.3 s every 100 ms; the window [4.4, 16.4) s holds 6.0 .. 16.3 s.
    assert advisory['full_capture']['events'] == 114
    assert advisory['window_by_decision_time']['events'] == 104
    assert advisory['window_by_decision_time']['messages'] == 312


def test_clock_reset_qualifies_mission_timing(tmp_path):
    def reset(ros):
        i = next(i for i, r in enumerate(ros) if r['k'] == 'clock' and r['clock'] == 8 * S)
        return ros[:i] + [{'k': 'clock', 'mono': 0, 'clock': S}] + ros[i:]

    record, sidecars = attempt(tmp_path, ros_edit=reset)
    summary = ne.summarise(record, sidecars)
    assert summary['mission_timing']['status'] == 'qualified_by_clock_reset'
    assert summary['mission_timing']['ros_clock_decreases'] == 1
    assert summary['advisory_coverage']['status'] == 'incomplete'
    assert summary['valid_measurement'] is True  # Gazebo pose and check times are monotonic


# --- Readiness, bounded waits and owned children -------------------------------------------------

def test_readiness_needs_advancing_clock_and_a_usable_advisory_transport():
    group = advisory_group(5, 3 * S)
    ready = ne.readiness_conditions
    assert ready([], group, 1, True)[0] is False                    # no /clock yet
    assert ready([2 * S, 2 * S], group, 1, True)[0] is False        # clock not advancing
    assert ready([2 * S, 3 * S], group, 0, True)[0] is False        # publisher not matched
    assert ready([2 * S, 3 * S], group[:2], 1, True)[0] is False    # partial group
    duplicated = advisory_group(5, 3 * S, modes=('detection', 'detection', 'motion'))
    assert ready([2 * S, 3 * S], duplicated, 1, True)[0] is False
    # A normal no-request group suffices; no detection, request or onset is needed.
    assert ready([2 * S, 3 * S], group, 1, True) == (True, {
        'clock_advancing': True, 'advisory_publisher_matched': True,
        'advisory_group_received': True})
    assert ready([2 * S, 3 * S], [], 0, False) == (True, {'clock_advancing': True})


def _printing_child(*lines):
    script = ''.join(f'print({line!r}, flush=True)\n' for line in lines) + \
        'import time\ntime.sleep(30)\n'
    return subprocess.Popen([sys.executable, '-c', script], stdout=subprocess.PIPE, text=True)


def _poses(path, times):
    path.write_text(''.join(json.dumps([t, 1000 + t, -4.0, 0.0, 0.0]) + '\n' for t in times))


@pytest.mark.parametrize('lines, reason', [
    ((), 'last status: None'),                       # silent observer
    (('waiting ' + json.dumps({'clock_advancing': False,
                               'advisory_publisher_matched': False}),),
     "'advisory_publisher_matched': False"),
])
def test_observer_readiness_wait_is_bounded(tmp_path, lines, reason):
    child = _printing_child(*lines)
    try:
        with pytest.raises(ne.AcquisitionError) as error:
            ne.wait_ready(child, str(tmp_path / 'poses.jsonl'), 0.5)
        assert error.value.status == 'incomplete' and reason in error.value.reason
    finally:
        assert ne._stop_child(child, timeout_s=5) is not None


def test_wait_ready_needs_advancing_pose_coverage(tmp_path):
    poses = tmp_path / 'poses.jsonl'
    for times, expected in (([5 * S], None), ([5 * S, 5 * S + 14 * MS], 2)):
        _poses(poses, times)
        child = _printing_child('ready ' + json.dumps(dict(READY, mono=7)))
        try:
            if expected is None:
                with pytest.raises(ne.AcquisitionError, match='pose coverage'):
                    ne.wait_ready(child, str(poses), 0.5)
            else:
                evidence = ne.wait_ready(child, str(poses), 5)
                assert evidence['observer']['mono'] == 7
                assert evidence['pose']['rows'] == expected
                assert evidence['pose']['last_sim_ns'] == 5 * S + 14 * MS
        finally:
            ne._stop_child(child, timeout_s=5)


def test_a_child_ignoring_sigint_is_killed_and_reaped():
    child = subprocess.Popen([sys.executable, '-c',
                              'import signal, sys, time\n'
                              'signal.signal(signal.SIGINT, signal.SIG_IGN)\n'
                              'print("up", flush=True); time.sleep(30)'],
                             stdout=subprocess.PIPE, text=True)
    assert child.stdout.readline() == 'up\n'
    assert ne._stop_child(child, timeout_s=0.5) == -9 and child.poll() == -9


def test_evaluation_code_has_no_motion_or_world_control_authority():
    with open(os.path.join(EVALUATION, 'navigation_eval.py')) as stream:
        source = stream.read()
    with open(os.path.join(EVALUATION, 'navigation_metrics.py')) as stream:
        source += stream.read()
    for forbidden in ('create_publisher', 'Twist', 'ActionClient', 'set_parameters',
                      'set_pose', 'control(', 'remove(', 'publish_discovery', 'advertise',
                      '.publish('):
        assert forbidden not in source, forbidden


# --- Protected outputs ---------------------------------------------------------------------------

def _driver(*args, cwd=None):
    env = dict(os.environ, ROS_DOMAIN_ID='231', ROS_AUTOMATIC_DISCOVERY_RANGE='LOCALHOST',
               GZ_PARTITION='navigation_eval_test', PYTHONDONTWRITEBYTECODE='1')
    return subprocess.run([sys.executable, os.path.join(EVALUATION, 'navigation_eval.py'),
                           *map(str, args)], capture_output=True, text=True, timeout=60,
                          env=env, cwd=cwd)


def test_outputs_inside_the_evaluation_folder_are_refused(tmp_path):
    alias = tmp_path / 'alias'
    alias.symlink_to(os.path.realpath(EVALUATION), target_is_directory=True)
    for out in (os.path.join(EVALUATION, 'results', 'nav'),
                tmp_path / '..' / os.path.relpath(os.path.join(EVALUATION, 'nav'),
                                                  tmp_path.parent),
                alias / 'nav'):
        result = _driver(SMOKE, out)
        assert result.returncode == 2 and 'inside the protected evaluation folder' in \
            result.stderr, result.stderr
    result = _driver('--ros', alias / 'ros.jsonl')
    assert result.returncode == 2
    assert not os.path.exists(os.path.join(EVALUATION, 'nav'))
    assert not os.path.exists(os.path.join(EVALUATION, 'results', 'nav'))


@pytest.mark.skipif(any_stand_ins_installed(), reason='the driver imports the installed package')
def test_existing_output_directory_or_symlink_is_refused(tmp_path):
    existing = tmp_path / 'existing'
    existing.mkdir()
    link = tmp_path / 'link'
    link.symlink_to(tmp_path / 'elsewhere')
    for out in (existing, link):
        result = _driver(SMOKE, out)
        assert result.returncode == 2 and 'already exists' in result.stderr, result.stderr
    assert list(existing.iterdir()) == [] and not (tmp_path / 'elsewhere').exists()


def test_mismatched_world_is_rejected_before_anything_runs(tmp_path):
    if any_stand_ins_installed():
        pytest.skip('the driver imports the installed package')
    sc = scenario()
    sc['world'] = 'warehouse_b'
    sc['launch']['world'] = 'warehouse_b.sdf'
    path = tmp_path / 'b.json'
    path.write_text(json.dumps(sc))
    result = _driver(path, tmp_path / 'out')
    assert result.returncode == 2 and 'not supported live' in result.stderr
    assert not (tmp_path / 'out').exists()


@pytest.fixture
def disposable_repo(tmp_path):
    """Return a disposable checkout: a '.git' marker above a copy of evaluation/."""
    repo = tmp_path / 'repo'
    (repo / '.git').mkdir(parents=True)
    evaluation = repo / 'group22_ws' / 'src' / 'warehouse_sim' / 'evaluation'
    shutil.copytree(EVALUATION, evaluation, ignore=shutil.ignore_patterns('__pycache__'))
    alias = tmp_path / 'alias'
    alias.symlink_to(repo, target_is_directory=True)
    return repo, evaluation, alias


def _copy_driver(evaluation, *args):
    env = dict(os.environ, ROS_DOMAIN_ID='231', ROS_AUTOMATIC_DISCOVERY_RANGE='LOCALHOST',
               GZ_PARTITION='navigation_eval_test', PYTHONDONTWRITEBYTECODE='1')
    return subprocess.run([sys.executable, str(evaluation / 'navigation_eval.py'),
                           *map(str, args)], capture_output=True, text=True, timeout=60, env=env)


def test_driver_and_observer_refuse_outputs_inside_the_repository(disposable_repo, tmp_path):
    repo, evaluation, alias = disposable_repo
    scenario_path = evaluation / 'scenarios' / 'navigation_eval_smoke.json'
    before = sorted(str(p.relative_to(repo)) for p in repo.rglob('*'))
    for out in (repo / 'nav_out',                                   # repository root
                repo / 'group22_ws' / 'nav_out',                    # beside the package
                tmp_path / 'x' / '..' / 'repo' / 'nav_out',          # traversal
                alias / 'group22_ws' / 'nav_out'):                   # symlinked parent
        result = _copy_driver(evaluation, scenario_path, out)
        assert result.returncode == 2, result.stderr
        assert 'inside the source repository' in result.stderr, result.stderr
        result = _copy_driver(evaluation, '--ros', out / 'ros.jsonl', '--advisory')
        assert result.returncode == 2 and 'inside the source repository' in result.stderr
    assert sorted(str(p.relative_to(repo)) for p in repo.rglob('*')) == before


def test_repository_guard_accepts_external_outputs_only(disposable_repo, tmp_path):
    repo, evaluation, alias = disposable_repo
    loader = importlib.machinery.SourceFileLoader('outputs_copy', str(evaluation / 'outputs.py'))
    spec = importlib.util.spec_from_loader('outputs_copy', loader)
    outputs = importlib.util.module_from_spec(spec)
    loader.exec_module(outputs)
    assert outputs.REPOSITORY == os.path.realpath(repo)
    external = tmp_path / 'external' / 'capture'
    assert outputs.output_path(str(external), external=True) == os.path.realpath(external)
    for path in (repo / 'a', alias / 'a', tmp_path / 'external' / '..' / 'repo' / 'a'):
        with pytest.raises(SystemExit) as error:
            outputs.output_path(str(path), external=True)
        assert error.value.code == 2
        # The existing evaluation-folder contract for the other drivers is unchanged.
        assert outputs.output_path(str(path)) == os.path.realpath(path)
