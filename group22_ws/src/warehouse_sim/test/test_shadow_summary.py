"""Scorer tests (evaluation/shadow_summary.py) on hand-calculated synthetic timelines."""
import copy
import hashlib
import importlib.machinery
import importlib.util
import json
import math
import os
import subprocess
import sys
from types import SimpleNamespace as NS

import pytest

pytest.importorskip('hazard_awareness')

from warehouse_sim.thermal_shadow_coordinator import (  # noqa: E402,I100
    CoordinatorSettings,
    ShadowCoordinator,
)

EVALUATION = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'evaluation')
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


ss = _load('shadow_summary')
REQ = ss.REQUEST
with open(os.path.join(EVALUATION, 'scenarios', 'shadow_dev.json')) as _f:
    RULES = json.load(_f)['rules']


def d(rec=REQ, expires=None, onset=False, mode='detection'):
    return {'mode': mode, 'recommendation': rec, 'expires': expires, 'onset': onset,
            'reasons': []}


# --- Interval arithmetic --------------------------------------------------------------------

def test_union_does_not_double_count_renewals():
    assert ss.union_length([(0, 10), (5, 15), (15, 20), (30, 40)], 0, 35) == 25
    assert ss.union_length([(0, 10)], 10, 20) == 0  # half-open


def test_request_holds_until_expiry_supersession_or_capture_end():
    states = [(0, d(expires=30, onset=True)),  # expires between events
              (50, d(expires=200)),  # superseded by the 80 ms decision
              (80, d('monitor', expires=300)),
              (100, d(expires=150, onset=True)),
              (100, d(expires=400)),  # same-time event: the later one stands
              (120, d(expires=500))]  # renewal: one interval continues, no onset
    assert ss.request_intervals(states, capture_end=250) == [
        (0, 30, True), (50, 80, False), (100, 100, True), (100, 120, False),
        (120, 250, False)]


def test_window_boundaries_carry_in_onsets_and_latency():
    spans = [(0, 30, True), (50, 80, False), (100, 120, True), (120, 250, False)]
    m = ss.window_metrics(spans, 100, 200)  # onset exactly at the window start
    assert (m['valid_ns'], m['coverage'], m['carry_in']) == (100, 1.0, False)
    assert m['new_onsets'] == 1
    assert m['latency_ns'] == 0  # new exactly at the start
    m = ss.window_metrics(spans, 60, 110)  # carry-in that lapses, then a new onset
    assert (m['valid_ns'], m['carry_in'], m['new_onsets']) == (30, True, 1)
    m = ss.window_metrics(spans, 85, 100)  # onset at the window end is excluded
    assert (m['valid_ns'], m['any'], m['new_onsets'], m['latency_ns']) == (0, False, 0, None)
    m = ss.window_metrics(spans, 90, 140)
    assert (m['coverage'], m['carry_in'], m['latency_ns']) == (0.8, False, 10)
    assert ss.window_metrics([], 0, 100)['coverage'] == 0.0


# --- Delivered groups -----------------------------------------------------------------------

def _event(seq, kind, ros, decisions, published=True):
    return {'t': 'event', 'seq': seq, 'session': 1, 'kind': kind, 'ros': ros,
            'steady': 100 + ros / S, 'published': published, 'decisions': decisions}


def _receipt(event, decision, steady_ns):
    return {'steady': steady_ns, 'clock': None, 'session': 1, 'seq': event['seq'],
            'prev': 0, 'kind': ss.KIND_CODES[event['kind']], 'count': len(event['decisions']),
            'mode': decision['mode'], 'decision': event['ros'],
            'expires': decision['expires'], 'recommendation': decision['recommendation'],
            'onset': decision['onset'], 'reasons': []}


def _three(rec=REQ, expires=None, onset=False):
    return [d(rec, expires, onset, m) for m in ss.MODE_NAMES]


CLOCK = [[100 * S + t * MS, t * MS] for t in range(0, 2000)]  # 1 ms observer samples


def test_groups_complete_with_duplicates_provisional_and_suppressed_events():
    events = [_event(1, 'finalized', 100 * MS, _three(expires=400 * MS, onset=True)),
              _event(2, 'provisional', 120 * MS, _three('monitor', 420 * MS)[1:]),
              _event(3, 'tick', 150 * MS, _three(expires=400 * MS), published=False),
              _event(4, 'tick', 200 * MS, _three(expires=500 * MS))]
    receipts = []
    for event in (events[0], events[1], events[3]):
        for k, dec in enumerate(event['decisions']):
            receipts.append(_receipt(event, dec, 100 * S + event['ros'] + (2 + k) * MS))
    receipts.append(dict(receipts[0]))  # duplicate delivery
    groups, problems, notes = ss.delivered_groups(events, receipts, CLOCK, 0, 300 * MS)
    assert problems == [] and notes == {'duplicate_receipts': 1}
    assert [g['seq'] for g in groups] == [1, 2, 4]  # suppressed tick: no wire group
    first = groups[0]  # completes at the last message (4 ms), first clock sample at/after it
    assert (first['lower'], first['upper']) == (104 * MS, 104 * MS)
    states = ss.delivered_states(groups)
    assert [t for t, _ in states['motion']] == [104 * MS, 204 * MS]  # preview not scored


def test_missing_message_tail_group_and_unknown_receipts_are_problems():
    events = [_event(1, 'finalized', 100 * MS, _three(expires=400 * MS, onset=True)),
              _event(2, 'tick', 250 * MS, _three(expires=500 * MS))]
    receipts = [_receipt(events[0], dec, 100 * S + 101 * MS) for dec in events[0]['decisions']]
    receipts.pop()  # one mode of the group never arrived
    _, problems, _ = ss.delivered_groups(events, receipts, CLOCK, 0, 300 * MS)
    assert problems == ['2 published groups missing or incomplete (first 1)']
    # Before the capture start the state is unknown, not a problem.
    _, problems, _ = ss.delivered_groups(events[1:], [], CLOCK, 0, 200 * MS)
    assert problems == []
    stray = dict(_receipt(events[0], events[0]['decisions'][0], 100 * S), seq=9)
    _, problems, _ = ss.delivered_groups(events[:1], [stray], CLOCK, 200 * MS, 300 * MS)
    assert problems == ['receipt for unpublished event 1/9']


def test_late_receipt_earns_nothing_but_supersedes():
    events = [_event(1, 'finalized', 100 * MS, _three(expires=400 * MS, onset=True)),
              _event(2, 'finalized', 200 * MS, _three(expires=300 * MS))]
    receipts = [_receipt(events[0], dec, 100 * S + 110 * MS) for dec in events[0]['decisions']]
    receipts += [_receipt(events[1], dec, 100 * S + 350 * MS) for dec in events[1]['decisions']]
    groups, problems, _ = ss.delivered_groups(events, receipts, CLOCK, 0, 600 * MS)
    spans = ss.request_intervals(ss.delivered_states(groups)['detection'], 600 * MS)
    assert spans == [(110 * MS, 350 * MS, True)]  # the stale renewal ends the credit at receipt


# --- End-to-end synthetic trials (coordinator-generated trace) --------------------------------

def _stamp(ns):
    return NS(sec=ns // S, nanosec=ns % S)


def _obs(ns, positive):
    regions = [NS(bbox_x=155, bbox_y=100, bbox_width=10, bbox_height=40, centroid_x=159.5,
                  centroid_y=119.5, area_px=400, mean_intensity=200.0, max_intensity=200,
                  touches_image_boundary=False)] if positive else []
    return NS(header=NS(stamp=_stamp(ns), frame_id='thermal_link'), image_width=320,
              image_height=240, threshold=155, min_area_px=1, connectivity=8,
              hot_pixel_count=400 * len(regions), regions=regions)


def _rays(o):
    items = [NS(region_index=i, centroid_x=r.centroid_x, centroid_y=r.centroid_y,
                touches_image_boundary=r.touches_image_boundary,
                origin=NS(x=0.185, y=-0.04, z=0.13), direction=NS(x=1.0, y=0.0, z=0.0))
             for i, r in enumerate(o.regions)]
    return NS(header=NS(stamp=o.header.stamp, frame_id='base_link'),
              source_frame_id='thermal_link', image_width=320, image_height=240, rays=items)


def _odom(ns, v):
    return NS(header=NS(stamp=_stamp(ns), frame_id='odom'), child_frame_id='base_link',
              pose=NS(pose=NS(position=NS(x=v * ns / S, y=0.0, z=0.0),
                              orientation=NS(x=0.0, y=0.0, z=0.0, w=1.0))),
              twist=NS(twist=NS(linear=NS(x=float(v), y=0.0, z=0.0),
                                angular=NS(x=0.0, y=0.0, z=0.0))))


START_X, SPEED, MOVE_AT = -3.5, 0.5, 500 * MS  # entry (distance 1 m) at 5.5 s


def _x(t):
    return START_X + SPEED * max(0, t - MOVE_AT) / S


TRIAL = {'family': 'direct_approach', 'label': 'positive',
         'start': {'x': START_X, 'y': 0.0, 'yaw': 0.0},
         'fixture': {'x': 0.0, 'y': 0.0, 'kelvin': 473.15},
         'segments': [{'label': 'cold', 's': 0.4}, {'label': 'create_fixture'},
                      {'label': 'advance', 's': 6.5, 'v': SPEED}],
         'window': {'kind': 'entry'}}


def synthetic(positive_from=1000 * MS, end=7000 * MS, v=SPEED, backward_at=None, trial=TRIAL,
              receipt_delay=MS):
    """Run the real coordinator on a synthetic drive; return (trace rows, driver record)."""
    rows = []
    c = ShadowCoordinator(CoordinatorSettings(), trace=rows.append)
    receipts = []

    def deliver(events, ros, steady):
        for e in events:
            c.record_publication(e.sequence, ros, steady)
            for k, dec in enumerate(e.decisions):
                receipts.append({
                    'steady': int(round(steady * S)) + receipt_delay + k * 1000, 'clock': None,
                    'session': e.session, 'seq': e.sequence, 'prev': e.previous_published,
                    'kind': e.kind, 'count': len(e.decisions), 'mode': dec.mode.value,
                    'decision': dec.decision_time_ns, 'expires': dec.expires_at_ns,
                    'recommendation': dec.recommendation.value, 'onset': dec.episode_onset,
                    'reasons': [r.value for r in dec.reasons]})
    t = 0
    while t <= end + 1000 * MS:
        ros = t if backward_at is None or t < backward_at else t - 2000 * MS
        steady = 100 + t / S
        deliver(c.on_odometry(_odom(ros, v if ros >= MOVE_AT else 0.0), ros, steady), ros,
                steady)
        if ros % (100 * MS) == 0:
            o = _obs(ros, ros >= positive_from)
            steady2 = steady + 0.005
            deliver(c.on_observation(o, ros + 5 * MS, steady2), ros + 5 * MS, steady2)
            deliver(c.on_rays(_rays(o), ros + 5 * MS, steady2), ros + 5 * MS, steady2)
        t += 50 * MS
    poses = [[k * 16 * MS, int((100 + k * 0.016) * S), _x(k * 16 * MS), 0.0, 0.0]
             for k in range(int((end + 1000 * MS) / (16 * MS)))]
    driver = {
        'trial_id': 'synthetic', 'trial': trial,
        'marks': [['cold', 100 * MS, 0], ['create_fixture', 500 * MS, 0],
                  ['fixture_verified', 500 * MS, 0], ['advance', 500 * MS, 0],
                  ['end', end, 0]],
        'clock': [[100 * S + t * MS, t * MS] for t in range(0, int(end / MS) + 1500)],
        'poses': poses, 'receipts': receipts,
        'fixture': {'name': ss.FIXTURE, 'entity': 1, **trial['fixture']},
        'checks': {'cmd_vel_publishers_start': 1, 'cmd_vel_publishers_end': 1,
                   'paused_start': False, 'paused_end': False, 'heated_models_start': [],
                   'heated_models_end': [ss.FIXTURE],
                   'fixture_present_end': trial['fixture']['kelvin']}}
    return rows, driver


def test_positive_approach_with_carry_in_for_every_mode():
    rows, driver = synthetic()
    r = ss.score_trial(rows, driver, RULES)
    assert r['valid'], r['invalid_reasons']
    assert r['truth']['entry_ns'] == 5500 * MS
    assert r['window'] == [2500 * MS, 5000 * MS]
    for mode in ss.MODE_NAMES:
        m = r['modes'][mode]
        assert m['outcome'] == 'timely_carry_in' and m['delivered']['coverage'] == 1.0
        assert m['delivered']['new_onsets'] == 0 and m['policy_time']['coverage'] == 1.0
    assert r['episodes_whole_trial']['motion'] == {'onsets': 1, 'endings': {}}


def test_new_onset_inside_the_window_reports_latency_from_window_start():
    rows, driver = synthetic(positive_from=3000 * MS)
    r = ss.score_trial(rows, driver, RULES)
    m = r['modes']['detection']['delivered']
    # Second positive frame 3.1 s, finalized at 3.105 s; the group completes 1.002 ms later
    # (third message) and is credited at the first observer clock sample after it, 3.107 s.
    assert (m['carry_in'], m['new_onsets']) == (False, 1)
    assert m['latency_ns'] == 3107 * MS - 2500 * MS
    assert m['coverage'] == pytest.approx((5000 - 3107) / 2500)
    assert r['modes']['detection']['policy_time']['latency_ns'] == 3105 * MS - 2500 * MS
    assert r['modes']['detection']['outcome'] == 'timely_new'


def test_late_only_and_missed_positives_are_valid_outcomes_with_zero_coverage():
    rows, driver = synthetic(positive_from=5000 * MS)  # onset 5.105 s, after the window
    r = ss.score_trial(rows, driver, RULES)
    assert r['valid']
    assert r['modes']['motion']['outcome'] == 'late_only'
    assert r['modes']['motion']['delivered']['coverage'] == 0.0
    rows, driver = synthetic(positive_from=10**12)  # never visible
    r = ss.score_trial(rows, driver, RULES)
    assert r['valid'] and r['modes']['detection']['outcome'] == 'absent'
    assert r['modes']['detection']['delivered']['coverage'] == 0.0
    assert r['modes']['detection']['delivered']['latency_ns'] is None


def test_negative_stationary_exposure_counts_nuisance_seconds():
    trial = copy.deepcopy(TRIAL)
    trial.update(label='negative', family='stationary_exposure',
                 start={'x': -3.0, 'y': 0.0, 'yaw': 0.0},
                 segments=[{'label': 'cold', 's': 0.4}, {'label': 'create_fixture'},
                           {'label': 'advance', 's': 6.5}],
                 window={'kind': 'fixed', 'segment': 'advance', 'offset_s': 1.5})
    global START_X, SPEED
    saved = START_X, SPEED
    START_X, SPEED = -3.0, 0.0
    try:
        rows, driver = synthetic(v=0.0, trial=trial, end=8000 * MS)
    finally:
        START_X, SPEED = saved
    r = ss.score_trial(rows, driver, RULES)
    assert r['valid'], r['invalid_reasons']
    assert r['window'] == [2000 * MS, 4500 * MS]
    assert r['modes']['detection']['outcome'] == 'nuisance'
    assert r['modes']['detection']['delivered']['coverage'] == 1.0
    assert r['modes']['detection']['delivered']['carry_in']
    for mode in ('motion', 'motion_direction'):
        assert r['modes'][mode]['outcome'] == 'clear'
        assert r['modes'][mode]['delivered']['valid_ns'] == 0
    summary = ss.aggregate([r])
    assert summary['modes']['detection']['nuisance_active_per_negative_s'] == 1.0
    assert summary['modes']['motion']['nuisance_active_per_negative_s'] == 0.0
    pair = summary['pairs']['motion_vs_detection']
    assert pair['discordant'] == {'motion_only': 0, 'detection_only': 1}
    assert pair['trials'][0]['coverage_difference'] == -1.0


def test_invalid_run_rules_are_independent_of_policy_outputs():
    rows, driver = synthetic(backward_at=3000 * MS)
    assert 'reset' in ss.score_trial(rows, driver, RULES)['invalid_reasons'][0]
    rows, driver = synthetic()
    tail = rows[:next(i for i, r in enumerate(rows) if r.get('t') == 'event'
                      and r['ros'] > 6000 * MS)]
    assert 'missing tail' in ss.score_trial(tail, driver, RULES)['invalid_reasons'][0]
    short = copy.deepcopy(driver)
    short['marks'][-1][1] = 6000 * MS  # ends before entry + end guard (6.5 s)
    assert 'truncated' in ss.score_trial(rows, short, RULES)['invalid_reasons'][0]
    lost = copy.deepcopy(driver)
    lost['receipts'] = [m for m in lost['receipts'] if m['seq'] != 60]
    assert 'missing or incomplete' in ss.score_trial(rows, lost, RULES)['invalid_reasons'][0]
    ambiguous = copy.deepcopy(driver)
    ambiguous['checks']['heated_models_end'] = [ss.FIXTURE, 'fire_hazard_001']
    assert 'ambiguous fixture' in ss.score_trial(rows, ambiguous, RULES)['invalid_reasons'][0]
    off = copy.deepcopy(driver)
    for p in off['poses']:
        p[3] = 0.5 * math.sin(p[0] / S)  # weaving 0.5 m off the scripted line
    assert 'off-script' in ss.score_trial(rows, off, RULES)['invalid_reasons'][0]
    paused = copy.deepcopy(driver)
    paused['clock'] = [c if c[1] < 3000 * MS else [c[0] + 2 * S, c[1]] for c in paused['clock']]
    assert 'unplanned pause' in ss.score_trial(rows, paused, RULES)['invalid_reasons'][0]


def test_receipt_clock_bounds_drive_sensitivity_and_resolution_validity():
    rows, driver = synthetic(positive_from=3000 * MS)
    coarse = copy.deepcopy(driver)
    coarse['clock'] = [c for c in coarse['clock'] if c[1] % (10 * MS) == 0]  # 10 ms samples
    r = ss.score_trial(rows, coarse, RULES)
    m = r['modes']['detection']
    assert m['delivered']['latency_ns'] == 3110 * MS - 2500 * MS  # upper bound
    assert m['delivered_lower_bound']['latency_ns'] == 3105 * MS - 2500 * MS  # decision time
    assert r['timing']['receipt_clock_uncertainty_ms']['max'] == 10.0
    coarse['clock'] = [c for c in coarse['clock'] if c[1] % (500 * MS) == 0]
    assert 'too coarse' in ss.score_trial(rows, coarse, RULES)['invalid_reasons'][0]


def test_development_scenarios_fit_the_warehouse_geometry():
    yaml = pytest.importorskip('yaml')
    with open(os.path.join(EVALUATION, '..', 'config', 'ground_truth_a.yaml')) as f:
        world = yaml.safe_load(f)
    obstacles = [o for o in world['obstacles'] if o['type'] != 'wall']
    for path in ('shadow_dev.json', 'r64_protocol.json'):
        with open(os.path.join(EVALUATION, 'scenarios', path)) as f:
            spec = json.load(f)
        for name, trial in spec['trials'].items():
            if trial['window']['kind'] == 'none':
                continue
            problems, _ = ss.check_geometry(trial, spec['rules'], obstacles, world['interior'])
            assert problems == [], (path, name)


def test_stale_delivery_and_boundary_renewal():
    assert ss.window_metrics([(10, 10, True)], 0, 20)['new_onsets'] == 0
    assert ss.window_metrics([(0, 10, True), (10, 20, False)], 10, 20)['carry_in']


def test_partial_trace_metadata_cannot_inherit_default():
    rows, _ = synthetic()
    del rows[0]['policy']['current_motion_freshness_ns']
    with pytest.raises(ValueError, match='policy fields'):
        ss.trace_events(rows)


def test_full_scoring_rejects_different_scenario():
    rows, driver = synthetic()
    with pytest.raises(ss.InvalidTrial, match='selected scenario'):
        ss.score_recording('{"trials":{}}'.encode(), rows, driver)


def test_guard_coverage_is_required_after_entry():
    rows, driver = synthetic()
    driver['poses'] = [p for p in driver['poses'] if p[0] < 5600 * MS]
    assert not ss.score_trial(rows, driver, RULES)['valid']


def test_duplicate_valid_trials_cannot_inflate_denominator():
    r = {'valid': True, 'trial_id': 'direct_1'}
    with pytest.raises(ss.InvalidTrial, match='multiple valid attempts'):
        ss.aggregate([r, r])


def test_motion_and_truth_must_conform_between_endpoints():
    rows, driver = synthetic()
    driver['poses'][220][4] = math.pi
    assert 'off-script' in ss.score_trial(rows, driver, RULES)['invalid_reasons'][0]
    driver['poses'][220][4] = math.nan
    assert 'world poses' in ss.score_trial(rows, driver, RULES)['invalid_reasons'][0]


def test_request_followed_by_new_request_counts_elapsed_support_gap():
    old = dict(d(expires=75, onset=True), source=0)
    new = dict(d(expires=190, onset=True), source=100)
    states = {'motion': [(10, old), (110, new)]}
    assert ss.episodes(states, 0, 150, 300)['motion'] == {
        'onsets': 2, 'endings': {'motion_support_lapse': 1}}


def test_command_line_writes_reports_only_to_the_named_files(tmp_path):
    rows, driver = synthetic()
    scenarios = tmp_path / 'scenarios.json'
    scenarios.write_text(json.dumps({'rules': RULES, 'trials': {'synthetic': TRIAL}}))
    driver['scenarios_sha256'] = hashlib.sha256(scenarios.read_bytes()).hexdigest()
    trace, record = tmp_path / 'trace.jsonl', tmp_path / 'driver.json'
    trace.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    record.write_text(json.dumps(driver))
    script = os.path.join(EVALUATION, 'shadow_summary.py')

    def run(*args):
        return subprocess.run([sys.executable, script, *map(str, args)], capture_output=True,
                              text=True, env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'))
    report = tmp_path / 'report.json'
    result = run(scenarios, trace, record, report)
    assert (result.returncode, result.stdout, result.stderr) == (0, '', '')
    expected = json.loads(json.dumps(ss.score_trial(rows, driver, RULES)))
    assert json.loads(report.read_text()) == expected
    result = run('--aggregate', tmp_path / 'aggregate.json', report)
    assert (result.returncode, result.stdout) == (0, '')
    assert json.loads((tmp_path / 'aggregate.json').read_text())['valid'] == 1
    result = run('--segments', tmp_path / 'segments.json', trace, record)
    assert (result.returncode, result.stdout) == (0, '')
    assert set(json.loads((tmp_path / 'segments.json').read_text())) == {
        'cold', 'create_fixture', 'fixture_verified', 'advance', 'whole_trace'}
    record.write_text(json.dumps(dict(driver, checks={})))  # invalid: still reported, status 1
    assert run(scenarios, trace, record, report).returncode == 1
    assert not json.loads(report.read_text())['valid']
    assert run(scenarios, trace, record).returncode == 1  # no output file named
