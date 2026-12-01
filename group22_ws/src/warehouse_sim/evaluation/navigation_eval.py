from collections import deque
import hashlib
import json
import math
import os
import re
import select
import signal
import subprocess
import sys
import time

import navigation_metrics as nm
from outputs import open_output, output_path

HERE = os.path.dirname(os.path.abspath(__file__))
SCHEMA = 'navigation_eval_capture/2'
# Version of the summary computed from a capture; replay equality is defined only
# between summaries of the same version (see replay()).
SUMMARY_SCHEMA = 'navigation_eval_summary/4'
SCENARIO_SCHEMA = 'navigation_eval_scenario/2'
LIVE_WORLD = 'warehouse_a'  # gzsim.WORLD and the pose topic are bound to this world
ROBOT = 'warehouse_robot'
FIXTURE_PREFIX = 'nav_eval_'
RESERVED_PREFIXES = ('fire_hazard_', 'box_hazard_')  # hazard_spawner's namespaces
NAME_PATTERN = re.compile(r'^nav_eval_[a-z0-9_]{1,40}$')
NS = nm.NS
SIDECARS = ('checks.jsonl', 'poses.jsonl', 'ros.jsonl')
# kind -> (installed model directory, template model name, expected visual geometry)
ASSETS = {
    'thermal_source': ('fire', 'fire_hazard', {'type': 'CONE', 'radius': 0.25, 'length': 0.6}),
    'physical_box': ('box', 'box_hazard', {'type': 'BOX', 'size': [0.73, 0.58, 0.3]}),
}
HALF_SIZE = {'thermal_source': (0.25, 0.25), 'physical_box': (0.365, 0.3)}  # safe_spawn
# What a measured, out-of-tolerance displacement of the same physical box after the
# mission start means: 'record_deviation' keeps the capture (a scenario deviation of
# unknown cause); 'require_fixed' (fixed-box conformance) makes the attempt invalid.
BOX_POLICIES = ('record_deviation', 'require_fixed')
LEGACY_BOX_POLICY = 'require_fixed'  # scenario/1 captures: any movement was invalid
OWN_PUBLISHERS_ALLOWED = {'/rosout', '/parameter_events'}
ADVISORY_TOPIC = '/hazard_awareness/advisory'
NO_REQUEST = 'no_request'
REQUEST = 'request_reassessment'
MODES = ('detection', 'motion', 'motion_direction')  # ThermalHazardAdvisory MODE_*
# ThermalHazardAdvisory event_kind codes. As in the R6 scorer, session start,
# finalized and tick events are authoritative; provisional previews never vote,
# set state or start an episode.
EVENT_KINDS = {1: 'session_start', 2: 'finalized', 3: 'tick', 4: 'provisional'}
AUTHORITATIVE_KINDS = (1, 2, 3)
RECOMMENDATION_STATES = {NO_REQUEST: 'no_request', 'monitor': 'monitoring',
                         REQUEST: 'reassessment_requested'}
WATCHED_TOPICS = ('/cmd_vel', ADVISORY_TOPIC, '/hazards/poses', '/boxes/poses',
                  '/hazards/discovered', '/boxes/discovered')
CONVENTIONS = {
    'robot_reference_point': f'{ROBOT} model frame origin, Gazebo world frame, planar x/y '
                             f'(SceneBroadcaster /world/{LIVE_WORLD}/dynamic_pose/info)',
    'pose_time': 'Gazebo simulation time of the pose message header (ns)',
    'check_time': 'Gazebo simulation time reported by /world/<world>/state (ns); checks are '
                  'samples, not continuous observation',
    'check_phase': 'before: sim <= start; during: start < sim < end; tail: end <= sim < '
                   'end + tail; after: sim >= end + tail',
    'ros_clock': 'last /clock value the observer had received before a receipt; it does not '
                 'bound the simulator instant of publication or any owner action',
    'advisory_time': 'decision_time_ns assigned by the supervisor (ROS time from /clock); '
                     'places advisory events relative to the mission interval',
    'monotonic': 'local CLOCK_MONOTONIC ns, for receipt ordering, diagnostics and bounded '
                 'waits only',
    'interval': 'half-open [start_ns, end_ns) in Gazebo simulation time',
}


class AcquisitionError(Exception):
    """Setup or capture cannot yield a valid measurement; status is invalid/incomplete."""

    def __init__(self, status, reason):
        super().__init__(reason)
        self.status = status
        self.reason = reason


def sha256(data):
    return hashlib.sha256(data).hexdigest()


# --- Scenario ----------------------------------------------------------------------------

def load_scenario(path):
    with open(path, 'rb') as stream:
        raw = stream.read()
    return json.loads(raw), sha256(raw)


def _finite(*values):
    return all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
               for v in values)


def rotated_half_size(half, yaw):
    """Axis-aligned half extents of a rotated rectangle footprint."""
    c, s = abs(math.cos(yaw)), abs(math.sin(yaw))
    return (half[0] * c + half[1] * s, half[0] * s + half[1] * c)


def validate_scenario(scenario, area=None):
    """Return a list of problems (empty if usable). area: optional SafeSpawnArea."""
    problems = []
    if scenario.get('schema') != SCENARIO_SCHEMA:
        problems.append(f'schema must be {SCENARIO_SCHEMA!r}')
    if scenario.get('world') != LIVE_WORLD:
        problems.append(f'world {scenario.get("world")!r} is not supported live: the Gazebo '
                        f'helper and pose topic are bound to {LIVE_WORLD!r}')
    if scenario.get('box_displacement') not in BOX_POLICIES:
        problems.append(f'box_displacement must be one of {BOX_POLICIES}')
    launch = scenario.get('launch', {})
    if launch.get('world') != f'{LIVE_WORLD}.sdf':
        problems.append(f'launch world must be {LIVE_WORLD}.sdf')
    start = scenario.get('robot_start', {})
    if not _finite(start.get('x'), start.get('y'), start.get('yaw'),
                   start.get('tolerance_m'), start.get('tolerance_rad')):
        problems.append('robot_start needs finite x, y, yaw, tolerance_m, tolerance_rad')
    elif any(launch.get(k) != start[k] for k in ('x', 'y', 'yaw')):
        problems.append('launch x/y/yaw differ from robot_start')
    fixtures = scenario.get('fixtures', [])
    names = [f.get('name') for f in fixtures]
    if len(set(names)) != len(names):
        problems.append('fixture names must be unique')
    kinds = [f.get('kind') for f in fixtures]
    if kinds.count('thermal_source') > 1:
        problems.append('at most one thermal source per scored scenario')
    tolerances = scenario.get('fixture_tolerance', {})
    for fixture in fixtures:
        name, kind = fixture.get('name'), fixture.get('kind')
        if kind not in ASSETS:
            problems.append(f'{name}: unknown kind {kind!r}')
            continue
        if not isinstance(name, str) or not NAME_PATTERN.match(name) \
                or name.startswith(RESERVED_PREFIXES):
            problems.append(f'{name!r}: fixture names must match {NAME_PATTERN.pattern}')
        if not _finite(fixture.get('x'), fixture.get('y'), fixture.get('z'), fixture.get('yaw')):
            problems.append(f'{name}: x, y, z, yaw must be finite')
            continue
        if kind == 'thermal_source' and not (_finite(fixture.get('kelvin'))
                                             and fixture['kelvin'] > 0):
            problems.append(f'{name}: a thermal source needs a positive kelvin')
        tol = tolerances.get(kind, {})
        if not _finite(tol.get('xy_m'), tol.get('z_m'), tol.get('yaw_rad')) or (
                kind == 'thermal_source' and not _finite(tol.get('kelvin'))):
            problems.append(f'fixture_tolerance.{kind} is incomplete')
        if area is not None:
            others = [(o['x'], o['y']) for o in fixtures if o is not fixture
                      and _finite(o.get('x'), o.get('y'))]
            blocked = area.blocked_by(fixture['x'], fixture['y'],
                                      rotated_half_size(HALF_SIZE[kind], fixture['yaw']),
                                      avoid=others)
            if blocked is not None:
                problems.append(f'{name}: not in verified free space ({blocked})')
    capture = scenario.get('capture', {})
    keys = ('horizon_s', 'tail_s', 'check_period_s', 'max_check_gap_s', 'wall_timeout_s',
            'recorder_ready_s')
    if not _finite(*(capture.get(k) for k in keys)) or not all(capture[k] > 0 for k in keys):
        problems.append(f'capture needs positive {", ".join(keys)}')
    elif capture['max_check_gap_s'] <= capture['check_period_s']:
        problems.append('max_check_gap_s must exceed check_period_s')
    metrics = scenario.get('metrics', {})
    if not _finite(metrics.get('zone_radius_m'), metrics.get('max_pose_gap_s'),
                   metrics.get('speed_tolerance_mps')) or metrics['zone_radius_m'] <= 0 \
            or metrics['max_pose_gap_s'] <= 0 or metrics['speed_tolerance_mps'] < 0:
        problems.append('metrics needs zone_radius_m > 0, max_pose_gap_s > 0, '
                        'speed_tolerance_mps >= 0')
    return problems


def launch_arguments(scenario):
    launch = scenario['launch']
    return ' '.join(f'{k}:={str(v).lower() if isinstance(v, bool) else v}'
                    for k, v in launch.items())


def expects_advisory(scenario):
    """Return True when the launch runs the thermal shadow supervisor (advisory transport)."""
    return scenario['launch'].get('thermal_shadow_supervisor') is True


# --- Gazebo access (this process: service requests only) ---------------------------------

def parse_pose(raw):
    """Gazebo Pose component text 'x y z roll pitch yaw' -> six floats, or None."""
    try:
        values = [float(v) for v in raw.decode().split()]
    except (AttributeError, UnicodeDecodeError, ValueError):
        return None
    return values if len(values) == 6 else None


class GzWorld:
    """Native Gazebo service requests to the live world (imports gzsim lazily)."""

    def __init__(self, request_timeout_ms=3000):
        import gzsim  # creates this process's gz-transport node
        self.gz = gzsim
        self.world_name = gzsim.WORLD
        self.timeout_ms = request_timeout_ms

    def snapshot(self):
        """Return one state sample; raises RuntimeError when the world does not reply."""
        g = self.gz
        reply = g._request('state', g.Empty(), g.Empty, g.SerializedStepMap, self.timeout_ms)
        entities = {eid: {c.type: c.component for c in ent.components.values()}
                    for eid, ent in reply.state.entities.items()}
        models = {}
        for eid, ent in entities.items():
            if g.TYPE['Model'] in ent:
                models.setdefault(g._name(ent), []).append({
                    'entity': eid, 'parent': g._parent(ent),
                    'pose': parse_pose(ent.get(g.TYPE['Pose']))})
        thermal = {}
        for eid, ent in entities.items():
            raw = ent.get(g.TYPE['Temperature'])
            if raw is not None:
                thermal.setdefault(g.model_of(entities, eid), []).append(float(raw.decode()))
        t = reply.stats.sim_time
        return {'sim_ns': t.sec * NS + t.nsec, 'paused': bool(reply.stats.paused),
                'models': models, 'thermal_kelvin': thermal}

    def scene(self):
        """Return {model name: {'id', 'pose', 'visuals'}} from scene/info."""
        g = self.gz
        from gz.msgs10.geometry_pb2 import Geometry
        from gz.msgs10.scene_pb2 import Scene
        reply = g._request('scene/info', g.Empty(), g.Empty, Scene, self.timeout_ms)
        out = {}
        for model in reply.model:
            visuals = []
            for link in model.link:
                for visual in link.visual:
                    geometry = visual.geometry
                    entry = {'type': Geometry.Type.Name(geometry.type)}
                    if entry['type'] == 'BOX':
                        size = geometry.box.size
                        entry['size'] = [size.x, size.y, size.z]
                    elif entry['type'] == 'CONE':
                        entry['radius'] = geometry.cone.radius
                        entry['length'] = geometry.cone.length
                    visuals.append(entry)
            p = model.pose.position
            out[model.name] = {'id': model.id, 'pose': [p.x, p.y, p.z], 'visuals': visuals}
        return out

    def create(self, sdf, name, x, y, z, yaw):
        """Return the entity id of the created model (gzsim.create_verified)."""
        return self.gz.create_verified(sdf, name, x, y, z, yaw)


def fixture_sdf(kind, kelvin, share):
    """Return (sdf text with a placeholder model name, asset record)."""
    directory, template_name, _ = ASSETS[kind]
    path = os.path.join(share, 'models', directory, 'model.sdf')
    with open(path, 'rb') as stream:
        raw = stream.read()
    text = raw.decode()
    if kind == 'thermal_source':
        text = text.replace('@INITIAL_TEMPERATURE_K@', repr(float(kelvin)))
    if text.count(f'<model name="{template_name}">') != 1:
        raise AcquisitionError('invalid', f'{path} does not declare model {template_name!r}')
    return text, {'path': path, 'sha256': sha256(raw), 'template_model_name': template_name}


# --- Checks (pure) ---------------------------------------------------------------------------

def check_row(index, phase, world, fixture_names):
    """Take one snapshot; return the raw row written to checks.jsonl (never raises)."""
    row = {'i': index, 'phase': phase, 'mono_sent_ns': time.monotonic_ns()}
    try:
        snap = world.snapshot()
    except Exception as error:  # noqa: BLE001 - an unavailable check is recorded, not fatal
        row.update({'mono_done_ns': time.monotonic_ns(), 'error': str(error)})
        return row
    row['mono_done_ns'] = time.monotonic_ns()
    models = snap['models']
    row.update({
        'sim_ns': snap['sim_ns'], 'paused': snap['paused'], 'error': None,
        'fixtures': {n: {'models': models.get(n, []),
                         'kelvin': snap['thermal_kelvin'].get(n, [])} for n in fixture_names},
        'robot': models.get(ROBOT, []),
        'reserved_models': sorted(n for n in models if n and n.startswith(RESERVED_PREFIXES)),
        'evaluation_models': sorted(n for n in models if n and n.startswith(FIXTURE_PREFIX)),
        'model_entities': sorted(m['entity'] for ms in models.values() for m in ms),
    })
    return row


def _yaw_error(a, b):
    return abs(math.remainder(a - b, 2 * math.pi))


def _pose_ok(pose):
    return isinstance(pose, (list, tuple)) and len(pose) == 6 and _finite(*pose)


def check_findings(row, fixtures, tolerances):
    """
    Classified findings of one check row against the verified fixtures (pure).

    Each finding is {'category', 'fixture', 'detail'}, plus 'displacement' (xy m,
    z m, yaw rad from the requested pose) for a measured movement. Categories:
    check_unavailable, operational_hazard_present, unexpected_evaluation_model,
    fixture_missing, identity_changed, pose_unavailable, thermal_source_moved,
    box_displaced, thermal_temperature_mismatch, box_has_temperature.
    """
    if row.get('error') is not None:
        return [{'category': 'check_unavailable', 'fixture': None,
                 'detail': f'check unavailable: {row["error"]}'}]
    out = []

    def add(category, fixture, detail, **extra):
        out.append({'category': category, 'fixture': fixture, 'detail': detail, **extra})

    if row['reserved_models']:
        add('operational_hazard_present', None,
            f'operational hazard models present: {row["reserved_models"]}')
    unexpected = sorted(set(row['evaluation_models']) - {f['name'] for f in fixtures})
    if unexpected:
        add('unexpected_evaluation_model', None,
            f'unexpected evaluation models present: {unexpected}')
    for fixture in fixtures:
        name, kind, tol = fixture['name'], fixture['kind'], tolerances[fixture['kind']]
        seen = row['fixtures'].get(name, {}).get('models', [])
        if not seen:
            add('fixture_missing', name, f'{name} missing')
            continue
        if len(seen) != 1 or seen[0]['entity'] != fixture['entity']:
            add('identity_changed', name, f'{name} identity changed: '
                f'{[m["entity"] for m in seen]} != {fixture["entity"]}')
            continue
        if not _pose_ok(seen[0]['pose']):
            add('pose_unavailable', name, f'{name} pose unavailable')
            continue
        moved = displacement(row, fixture)
        if moved[0] > tol['xy_m'] or moved[1] > tol['z_m'] or moved[2] > tol['yaw_rad']:
            add('thermal_source_moved' if kind == 'thermal_source' else 'box_displaced', name,
                f'{name} moved: xy {moved[0]:.4f} m, z {moved[1]:.4f} m, '
                f'yaw {moved[2]:.4f} rad', displacement=moved)
        kelvins = row['fixtures'][name]['kelvin']
        if kind == 'thermal_source':
            if len(kelvins) != 1 or not _finite(kelvins[0]) or \
                    abs(kelvins[0] - fixture['requested']['kelvin']) > tol['kelvin']:
                add('thermal_temperature_mismatch', name, f'{name} thermal temperature '
                    f'{kelvins} != {fixture["requested"]["kelvin"]} K')
        elif kelvins:
            add('box_has_temperature', name,
                f'{name} unexpectedly has a thermal temperature {kelvins}')
    return out


def fixture_problems(row, fixtures, tolerances):
    """Every finding of one check row as text (strict: setup and pre-mission checks)."""
    return [f['detail'] for f in check_findings(row, fixtures, tolerances)]


def displacement(row, fixture):
    """(xy m, z m, yaw rad) from the requested pose, or None."""
    seen = row.get('fixtures', {}).get(fixture['name'], {}).get('models', [])
    if len(seen) != 1 or not _pose_ok(seen[0]['pose']):
        return None
    pose, requested = seen[0]['pose'], fixture['requested']
    return [math.hypot(pose[0] - requested['x'], pose[1] - requested['y']),
            abs(pose[2] - requested['z']), _yaw_error(pose[5], requested['yaw'])]


def phase_of(sim_ns, start_ns, end_ns, tail_ns):
    """Phase of a check at sim_ns relative to the mission interval [start_ns, end_ns)."""
    if sim_ns <= start_ns:
        return 'before'
    if sim_ns < end_ns:
        return 'during'
    return 'tail' if sim_ns < end_ns + tail_ns else 'after'


MISSION_PHASES = ('during', 'tail', 'after')


def disposition(finding, phase):
    """
    'invalid', 'incomplete' or 'deviation' for one finding at one check phase.

    Before the mission (setup and 'before' checks) every finding except an
    unavailable check is invalid: identity, placement and stability are strict.
    After the start, a measured out-of-tolerance displacement of the same
    physical box is a scenario deviation of unknown cause; an unavailable check
    or fixture pose leaves the attempt incomplete; anything else (disappearance,
    identity change, thermal-source movement or temperature, operational or
    unexpected models) is invalid.
    """
    category = finding['category']
    if category == 'check_unavailable':
        return 'incomplete'
    if phase not in MISSION_PHASES:
        return 'invalid'
    if category == 'pose_unavailable':
        return 'incomplete'
    if category == 'box_displaced':
        return 'deviation'
    return 'invalid'


# --- Setup ------------------------------------------------------------------------------------

def setup_fixtures(world, scenario, share, write_check, record=None):
    """
    Create and verify the scenario's fixtures in a fresh world; return the setup record.

    record (filled in place, so a failed setup keeps its diagnostics) gets
    'complete': True only when every fixture is verified. Raises
    AcquisitionError('invalid') when the world or a fixture is not as
    required, or when a create is partial or ambiguous (relaunch before any
    further attempt). Never adopts an existing model.
    """
    record = {} if record is None else record
    record.update({'complete': False, 'robot': None, 'fixtures': []})
    fixtures = scenario['fixtures']
    names = [f['name'] for f in fixtures]
    pre = check_row(0, 'pre_setup', world, names)
    write_check(pre)
    if pre['error'] is not None:
        raise AcquisitionError('invalid', f'world {world.world_name} did not answer a state '
                                          f'request ({pre["error"]}): wrong or absent world')
    present = [n for n in names if pre['fixtures'][n]['models']]
    if present or pre['evaluation_models'] or pre['reserved_models']:
        raise AcquisitionError('invalid', f'world is not fresh: fixtures {present}, evaluation '
                                          f'models {pre["evaluation_models"]}, operational '
                                          f'hazards {pre["reserved_models"]}')
    start = scenario['robot_start']
    if len(pre['robot']) != 1 or not _pose_ok(pre['robot'][0]['pose']):
        raise AcquisitionError('invalid', f'{ROBOT} not found exactly once with a finite pose')
    rx, ry, _, _, _, ryaw = pre['robot'][0]['pose']
    record['robot'] = {'requested': {k: start[k] for k in ('x', 'y', 'yaw')},
                       'verified': {'entity': pre['robot'][0]['entity'], 'x': rx, 'y': ry,
                                    'yaw': ryaw, 'sim_ns': pre['sim_ns']}}
    if math.hypot(rx - start['x'], ry - start['y']) > start['tolerance_m'] or \
            _yaw_error(ryaw, start['yaw']) > start['tolerance_rad']:
        raise AcquisitionError('invalid', f'robot at {(rx, ry, ryaw)}, not {start}')
    pre_entities = set(pre['model_entities'])
    record['pre_setup_sim_ns'] = pre['sim_ns']
    for fixture in fixtures:
        sdf, asset = fixture_sdf(fixture['kind'], fixture.get('kelvin'), share)
        sdf = sdf.replace(f'<model name="{asset["template_model_name"]}">',
                          f'<model name="{fixture["name"]}">')
        asset['sent_sha256'] = sha256(sdf.encode())
        requested = {k: fixture[k] for k in ('x', 'y', 'z', 'yaw')}
        if fixture['kind'] == 'thermal_source':
            requested['kelvin'] = fixture['kelvin']
        entry = {'name': fixture['name'], 'kind': fixture['kind'], 'requested': requested,
                 'asset': asset, 'entity': None}
        record['fixtures'].append(entry)
        try:
            entry['entity'] = world.create(sdf, fixture['name'], *(requested[k] for k in
                                                                   ('x', 'y', 'z', 'yaw')))
        except Exception as error:  # noqa: BLE001 - every failure here is a setup failure
            raise AcquisitionError('invalid', f'create {fixture["name"]} failed or is ambiguous '
                                              f'({error}); relaunch before retrying')
        if entry['entity'] in pre_entities:
            raise AcquisitionError('invalid', f'{fixture["name"]} resolved to a pre-existing '
                                              f'entity {entry["entity"]}')
    post = check_row(1, 'post_setup', world, names)
    write_check(post)
    tolerances = scenario['fixture_tolerance']
    problems = fixture_problems(post, record['fixtures'], tolerances)
    if problems:
        raise AcquisitionError('invalid', '; '.join(problems))
    try:
        scene = world.scene()
    except Exception as error:  # noqa: BLE001
        raise AcquisitionError('invalid', f'scene/info unavailable: {error}')
    for entry in record['fixtures']:
        seen = post['fixtures'][entry['name']]['models'][0]
        entry['verified'] = {'pose': seen['pose'], 'sim_ns': post['sim_ns'],
                             'kelvin': post['fixtures'][entry['name']]['kelvin'],
                             'displacement': displacement(post, entry)}
        model = scene.get(entry['name'])
        expected = ASSETS[entry['kind']][2]
        if model is None or model['id'] != entry['entity']:
            raise AcquisitionError('invalid', f'{entry["name"]} not in scene/info as entity '
                                              f'{entry["entity"]}')
        entry['verified']['visuals'] = model['visuals']
        if not any(_geometry_matches(v, expected) for v in model['visuals']):
            raise AcquisitionError('invalid', f'{entry["name"]} visuals {model["visuals"]} do '
                                              f'not match the commanded asset {expected}')
    record['complete'] = True
    return record


def _geometry_matches(visual, expected, tol=1e-6):
    if visual.get('type') != expected['type']:
        return False
    if expected['type'] == 'BOX':
        return all(abs(a - b) <= tol for a, b in zip(visual['size'], expected['size']))
    return (abs(visual['radius'] - expected['radius']) <= tol
            and abs(visual['length'] - expected['length']) <= tol)


# --- Measurement --------------------------------------------------------------------------------

def measure(world, fixtures, scenario, write_check, start_ns=None, record=None, first_index=2,
            sleep=time.sleep, on_start=None):
    """
    Check the fixtures before, periodically during and after a fixed horizon.

    Fixture checks only (see the module docstring for the recorders). fixtures:
    setup records (name, kind, entity, requested). start_ns: the mission start
    in simulation ns; by default the simulation time of the first check (the
    post-verification mark). on_start(boundary) is called once, after the first
    available check has passed. Returns the capture record (record, filled in
    place so a failed capture keeps its diagnostics). Findings are handled by
    disposition(): a box displacement after the start or an unavailable fixture
    pose lets the capture continue to the horizon (summarise_checks derives
    them offline from the written rows). Raises AcquisitionError('invalid') at
    the first invalid finding or a decrease of simulation time between checks,
    and AcquisitionError('incomplete') when the horizon is not reached in time.
    """
    capture = scenario['capture']
    tolerances = scenario['fixture_tolerance']
    names = [f['name'] for f in fixtures]
    horizon_ns = int(round(capture['horizon_s'] * NS))
    tail_ns = int(round(capture['tail_s'] * NS))
    deadline = time.monotonic() + capture['wall_timeout_s']
    index = first_index
    record = {} if record is None else record
    record.update({'start_ns': start_ns, 'end_ns': None, 'horizon_ns': horizon_ns,
                   'start_source': 'supplied' if start_ns is not None
                   else 'post_verification_check', 'checks': []})
    last_sim = None
    started = False
    while True:
        row = check_row(index, None, world, names)
        index += 1
        if row.get('error') is None:
            if record['start_ns'] is None:
                record['start_ns'] = row['sim_ns']
            if record['end_ns'] is None:
                record['end_ns'] = record['start_ns'] + horizon_ns
            row['phase'] = phase_of(row['sim_ns'], record['start_ns'], record['end_ns'],
                                    tail_ns)
        write_check(row)
        record['checks'].append(row['i'])
        if row.get('error') is None:
            if last_sim is not None and row['sim_ns'] < last_sim:
                raise AcquisitionError('invalid', f'check {row["i"]}: simulation time '
                                                  f'decreased ({last_sim} -> {row["sim_ns"]})')
            last_sim = row['sim_ns']
            invalid = [f['detail'] for f in check_findings(row, fixtures, tolerances)
                       if disposition(f, row['phase']) == 'invalid']
            if invalid:
                raise AcquisitionError('invalid', f'check {row["i"]} ({row["phase"]}): '
                                                  f'{"; ".join(invalid)}')
            if not started:
                started = True
                if on_start is not None:
                    on_start({'start_ns': record['start_ns'], 'end_ns': record['end_ns'],
                              'start_source': record['start_source'], 'check': row['i'],
                              'check_sim_ns': row['sim_ns'],
                              'check_mono_done_ns': row['mono_done_ns']})
            if row['phase'] == 'after':
                return record
        if time.monotonic() >= deadline:
            raise AcquisitionError('incomplete', f'horizon not reached within '
                                                 f'{capture["wall_timeout_s"]} s wall time')
        sleep(capture['check_period_s'])


# --- Advisory receipts (pure) -------------------------------------------------------------------

def advisory_events(advisories):
    """
    Group contiguous advisory receipts into events, one per (session, event_sequence).

    An event is complete only when it holds exactly event_message_count
    messages with distinct modes: duplicated modes never make a group complete.
    Each event keeps its raw messages for state derivation.
    """
    events = []
    for r in advisories:
        key = (r['session'], r['seq'])
        if not events or events[-1]['key'] != key:
            events.append({'key': key, 'session': r['session'], 'seq': r['seq'],
                           'prev': r['prev'], 'count': r['count'], 'kind': r.get('kind'),
                           'decision': r.get('decision'), 'messages': []})
        events[-1]['messages'].append(r)
    seen = set()
    for event in events:
        rows = event['messages']
        modes = [r['mode'] for r in rows]
        event.update({
            'n': len(rows), 'modes': modes,
            'duplicated_modes': len(set(modes)) != len(modes),
            'redelivered': event['key'] in seen,
            'authoritative': event['kind'] in AUTHORITATIVE_KINDS,
            'recommendations': {r['mode']: r['recommendation'] for r in rows},
            'onset_modes': sorted({r['mode'] for r in rows if r.get('onset')}),
            'mono': rows[-1]['mono'], 'clock': rows[-1].get('clock')})
        event['complete'] = event['n'] == event['count'] and not event['duplicated_modes'] \
            and not event['redelivered']
        seen.add(event['key'])
    return events


def readiness_conditions(clock_values, advisories, advisory_publishers, expect_advisory):
    """
    Return (ready?, conditions) from what the observer has received (pure).

    clock_values: the first and the latest /clock received. With the advisory
    transport expected, a matched publisher and one complete advisory group of
    any content (a normal no-request group suffices) are required; a detection,
    request or onset never is.
    """
    conditions = {'clock_advancing': len(clock_values) >= 2
                  and clock_values[-1] > clock_values[0]}
    if expect_advisory:
        conditions['advisory_publisher_matched'] = advisory_publishers >= 1
        conditions['advisory_group_received'] = any(
            e['complete'] for e in advisory_events(advisories))
    return all(conditions.values()), conditions


# --- ROS observer (separate process) ---------------------------------------------------------

def observe(path, expect_advisory=False, status_period_s=1.0):
    """Passively record /clock, advisories, thermal observations and graph snapshots."""
    import rclpy
    from hazard_interfaces.msg import ThermalFrameObservation, ThermalHazardAdvisory
    from rclpy.qos import qos_profile_sensor_data
    from rclpy.signals import SignalHandlerOptions
    from rosgraph_msgs.msg import Clock

    stream = open_output(path, 'x', external=True)
    stop = []
    signal.signal(signal.SIGINT, lambda *_: stop.append(1))
    signal.signal(signal.SIGTERM, lambda *_: stop.append(1))
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = rclpy.create_node('navigation_eval_observer')
    last = {'clock': None, 'clock_mono': None, 'first_clock': None}
    recent = deque(maxlen=12)

    def write(rec):
        stream.write(json.dumps(rec, separators=(',', ':')) + '\n')

    def stamp(header):
        return header.stamp.sec * NS + header.stamp.nanosec

    def on_clock(msg):
        mono = time.monotonic_ns()
        last['clock'], last['clock_mono'] = msg.clock.sec * NS + msg.clock.nanosec, mono
        if last['first_clock'] is None:
            last['first_clock'] = last['clock']
        write({'k': 'clock', 'mono': mono, 'clock': last['clock']})

    def on_advisory(m):
        rec = {'k': 'advisory', 'mono': time.monotonic_ns(), 'clock': last['clock'],
               'clock_mono': last['clock_mono'], 'stamp': stamp(m.header),
               'session': m.session, 'seq': m.event_sequence,
               'prev': m.previous_published_sequence, 'count': m.event_message_count,
               'kind': m.event_kind, 'mode': m.mode, 'decision': m.decision_time_ns,
               'has_source': m.has_source_time, 'source': m.source_time_ns,
               'has_expiry': m.has_expiry, 'expires': m.expires_at_ns,
               'evidence': m.evidence, 'recommendation': m.recommendation,
               'reasons': list(m.reasons), 'onset': m.episode_onset}
        write(rec)
        recent.append(rec)

    def on_observation(m):
        write({'k': 'observation', 'mono': time.monotonic_ns(), 'clock': last['clock'],
               'stamp': stamp(m.header), 'threshold': m.threshold, 'regions': len(m.regions)})

    def graph(label):
        own = sorted(t for t, _ in node.get_publisher_names_and_types_by_node(
            node.get_name(), node.get_namespace()))
        write({'k': 'graph', 'label': label, 'mono': time.monotonic_ns(),
               'clock': last['clock'],
               'nodes': sorted(f'{ns.rstrip("/")}/{n}' for n, ns in
                               node.get_node_names_and_namespaces()),
               'own_publishers': own,
               'publishers': {t: node.count_publishers(t) for t in WATCHED_TOPICS},
               'subscribers': {t: node.count_subscribers(t) for t in WATCHED_TOPICS}})

    node.create_subscription(Clock, '/clock', on_clock, qos_profile_sensor_data)
    node.create_subscription(ThermalHazardAdvisory, ADVISORY_TOPIC, on_advisory, 100)
    node.create_subscription(ThermalFrameObservation, '/thermal/observations',
                             on_observation, 50)
    try:
        ready = False
        next_status = time.monotonic()
        next_flush = time.monotonic() + 0.25
        while not stop:
            rclpy.spin_once(node, timeout_sec=0.05)
            now = time.monotonic()
            if not ready:
                clocks = [] if last['first_clock'] is None else \
                    [last['first_clock'], last['clock']]
                publishers = node.count_publishers(ADVISORY_TOPIC) if expect_advisory else 0
                ready, conditions = readiness_conditions(clocks, list(recent), publishers,
                                                         expect_advisory)
                if ready:
                    complete = [e for e in advisory_events(list(recent)) if e['complete']]
                    evidence = {'k': 'ready', 'mono': time.monotonic_ns(),
                                'clock': last['clock'], 'first_clock': last['first_clock'],
                                'expect_advisory': expect_advisory,
                                'advisory_publishers': publishers, 'conditions': conditions,
                                'advisory_event': {k: complete[-1][k] for k in (
                                    'session', 'seq', 'kind', 'decision', 'modes',
                                    'recommendations', 'mono', 'clock')} if complete else None}
                    write(evidence)
                    graph('start')
                    stream.flush()
                    print('ready ' + json.dumps(evidence), flush=True)
                elif now >= next_status:
                    print('waiting ' + json.dumps(conditions), flush=True)
                    next_status = now + status_period_s
            if now >= next_flush:
                stream.flush()
                next_flush = now + 0.25
        graph('end')
        write({'k': 'end', 'mono': time.monotonic_ns()})
    finally:
        stream.close()
        node.destroy_node()
        rclpy.try_shutdown()


# --- Offline summary (pure: also used by --replay) ------------------------------------------

def parse_jsonl(data):
    """Return (rows, partial trailing line?) from bytes read once."""
    text = data.decode()
    lines = text.split('\n')
    partial = lines[-1] != ''
    return [json.loads(line) for line in lines[:-1] if line], partial


def pose_samples(rows):
    """Pose recorder rows [sim_ns, mono_ns, x, y, yaw] -> planar (sim_ns, x, y); yaw ignored."""
    return [(r[0], r[2], r[3]) for r in rows]


def _mark(row, phase):
    return {'check': row['i'], 'sim_ns': row['sim_ns'], 'phase': phase}


def summarise_checks(capture, checks, fixtures, tolerances, tail_ns, box_policy):
    """
    Derive fixture validity once from the raw check rows (pure).

    Phases are recomputed from simulation time and the recorded interval. Every
    finding is classified by check_findings and disposition; a deviation (a
    same-entity box displacement after the start) is summarised per fixture
    with its first observation, the last conforming check and the largest
    displacement. The cause is never inferred.
    """
    by_index = {row['i']: row for row in checks}
    rows = [by_index[i] for i in capture.get('checks', []) if i in by_index]
    start, end = capture.get('start_ns'), capture.get('end_ns')
    times, findings, deviations = [], [], {}
    conforming = {f['name']: None for f in fixtures}
    worst = {f['name']: None for f in fixtures}
    time_decreased = False
    for row in rows:
        ok = row.get('error') is None
        phase = phase_of(row['sim_ns'], start, end, tail_ns) \
            if ok and start is not None and end is not None else row.get('phase')
        if ok:
            time_decreased = time_decreased or bool(times and row['sim_ns'] < times[-1])
            times.append(row['sim_ns'])
            for fixture in fixtures:
                moved = displacement(row, fixture)
                if moved is not None:
                    before = worst[fixture['name']] or [0.0, 0.0, 0.0]
                    worst[fixture['name']] = [max(a, b) for a, b in zip(before, moved)]
        flagged = set()
        for finding in check_findings(row, fixtures, tolerances):
            kind = disposition(finding, phase)
            name = finding['fixture']
            flagged.add(name)
            findings.append({'check': row['i'], 'phase': phase, 'category': finding['category'],
                             'fixture': name, 'disposition': kind, 'detail': finding['detail']})
            if kind == 'deviation':
                deviation = deviations.setdefault(name, {
                    'fixture': name, 'cause': 'unknown',
                    'first_observed': dict(_mark(row, phase),
                                           displacement_xy_z_yaw=finding['displacement']),
                    'last_conforming': conforming[name], 'observations': 0,
                    'max_displacement_xy_z_yaw': [0.0, 0.0, 0.0]})
                deviation['observations'] += 1
                deviation['max_displacement_xy_z_yaw'] = [
                    max(a, b) for a, b in zip(deviation['max_displacement_xy_z_yaw'],
                                              finding['displacement'])]
        if ok and None not in flagged:
            for name in conforming:
                if name not in flagged:
                    conforming[name] = _mark(row, phase)
    gaps = [b - a for a, b in zip(times, times[1:])]
    return {
        'count': len(rows), 'unavailable': len(rows) - len(times),
        'paused_any': any(r.get('paused') for r in rows if r.get('error') is None),
        'first_sim_ns': times[0] if times else None, 'last_sim_ns': times[-1] if times else None,
        'covers_interval': bool(times) and start is not None and end is not None
        and times[0] <= start and times[-1] >= end,
        'largest_gap_ns': max(gaps) if gaps else None,
        'max_duration_ms': max((r['mono_done_ns'] - r['mono_sent_ns']) / 1e6 for r in rows)
        if rows else None,
        'time_decreased': time_decreased,
        'max_displacement_xy_z_yaw': worst,
        'findings': findings,
        'box_policy': box_policy,
        'scenario_deviations': list(deviations.values()),
    }


def check_problems(checks, max_gap_ns):
    """Acquisition problems from the fixture-check result: one line per finding kind."""
    invalid, incomplete = [], []
    grouped = {}
    for finding in checks['findings']:
        if finding['disposition'] != 'deviation':
            key = (finding['disposition'], finding['category'], finding['fixture'])
            grouped.setdefault(key, []).append(finding)
    for (kind, category, fixture), found in grouped.items():
        (invalid if kind == 'invalid' else incomplete).append(
            f'{category}{" " + fixture if fixture else ""}: {len(found)} check(s), first '
            f'check {found[0]["check"]} ({found[0]["phase"]})')
    if checks['time_decreased']:
        invalid.append('simulation time decreased between fixture checks')
    if checks['box_policy'] == 'require_fixed':
        for d in checks['scenario_deviations']:
            invalid.append(f'fixed-box conformance required by the scenario: {d["fixture"]} '
                           f'displaced (first observed at check {d["first_observed"]["check"]}, '
                           f'{d["first_observed"]["phase"]})')
    if not checks['covers_interval']:
        incomplete.append('fixture checks do not bracket the interval')
    if checks['largest_gap_ns'] is None or checks['largest_gap_ns'] > max_gap_ns:
        incomplete.append(f'largest check gap {checks["largest_gap_ns"]} ns exceeds '
                          f'{max_gap_ns} ns')
    return invalid, incomplete


def _advisory_counts(events):
    """Message and event counts of a list of advisory events."""
    gaps = sum(1 for a, b in zip(events, events[1:])
               if a['session'] == b['session'] and b['prev'] != a['seq'])
    kinds, modes = {}, {}
    for event in events:
        name = EVENT_KINDS.get(event['kind'], str(event['kind']))
        kinds[name] = kinds.get(name, 0) + 1
        for message in event['messages']:
            mode = modes.setdefault(message['mode'], {'messages': 0, 'onset_flags': 0,
                                                      'recommendations': {}})
            mode['messages'] += 1
            mode['onset_flags'] += int(bool(message.get('onset')))
            recommendation = message['recommendation']
            mode['recommendations'][recommendation] = \
                mode['recommendations'].get(recommendation, 0) + 1
    return {'messages': sum(e['n'] for e in events), 'events': len(events),
            'sessions': sorted({e['session'] for e in events}), 'by_kind': kinds,
            'unexplained_sequence_gaps': gaps,
            'incomplete_event_groups': sum(1 for e in events if not e['complete']),
            'duplicated_mode_groups': sum(1 for e in events if e['duplicated_modes']),
            'redelivered_events': sum(1 for e in events if e['redelivered']),
            'by_mode': modes}


def summarise_ros(rows, events, interval=(None, None)):
    """
    Summarise the observer's receipts (pure).

    advisory.full_capture is transport accounting over the whole observer run
    (previews, redeliveries and receipts before readiness included; onset_flags
    are raw flags). advisory.window_by_decision_time covers the events whose
    supervisor decision time lies in [start, end).
    """
    clock = [r for r in rows if r['k'] == 'clock']
    observations = [r for r in rows if r['k'] == 'observation']
    values = [r['clock'] for r in clock]
    receipt_gaps = [b['mono'] - a['mono'] for a, b in zip(clock, clock[1:])]
    start, end = interval
    in_interval = [b['mono'] - a['mono'] for a, b in zip(clock, clock[1:])
                   if start is not None and start <= a['clock'] and b['clock'] < end]
    window = [e for e in events if start is not None and end is not None
              and e['decision'] is not None and start <= e['decision'] < end]
    return {
        'clock': {'receipts': len(clock), 'first_ns': values[0] if values else None,
                  'last_ns': values[-1] if values else None,
                  'decreases': sum(1 for a, b in zip(values, values[1:]) if b < a),
                  'largest_receipt_gap_ms': max(receipt_gaps) / 1e6 if receipt_gaps else None,
                  'largest_receipt_gap_in_interval_ms': max(in_interval) / 1e6
                  if in_interval else None},
        'advisory': {'full_capture': _advisory_counts(events),
                     'window_by_decision_time': _advisory_counts(window)},
        'observation': {'messages': len(observations),
                        'thresholds': sorted({r['threshold'] for r in observations}),
                        'with_regions': sum(1 for r in observations if r['regions'] > 0)},
        'ended_cleanly': bool(rows) and rows[-1]['k'] == 'end',
    }


def boundary(record, checks):
    """
    Order readiness, fixture creation and the mission start (pure).

    The start-check marks are the monotonic send time of the last available
    check at or before the start (simulation time then was <= start) and the
    completion time of the first one at or after it (simulation time >= start).
    """
    readiness = record.get('readiness') or {}
    observer = readiness.get('observer')
    by_index = {row['i']: row for row in checks}
    pre, post = by_index.get(0), by_index.get(1)
    capture = record.get('capture') or {}
    start = capture.get('start_ns')
    rows = [by_index[i] for i in capture.get('checks', [])
            if i in by_index and by_index[i].get('error') is None]
    before = [r for r in rows if start is not None and r['sim_ns'] <= start]
    after = [r for r in rows if start is not None and r['sim_ns'] >= start]
    ready_mono = readiness.get('mono_ns') if observer and readiness.get('pose') else None
    creation_mono = pre['mono_sent_ns'] if pre else None
    return {
        'ready_mono_ns': ready_mono,
        'ready_clock_ns': observer.get('clock') if observer else None,
        'advisory_ready': bool(observer and observer.get('conditions', {}).get(
            'advisory_group_received')),
        'fixture_creation_mono_ns': creation_mono,
        'fixtures_verified_sim_ns': post.get('sim_ns') if post else None,
        'ready_before_fixture_creation': ready_mono is not None and creation_mono is not None
        and ready_mono < creation_mono,
        'start_check_before_mono_ns': before[-1]['mono_sent_ns'] if before else None,
        'start_check_after_mono_ns': after[0]['mono_done_ns'] if after else None,
    }


def _delivery(mono, edges):
    """Whether a receipt at mono was delivered before the observed mission boundary."""
    before, after = edges['start_check_before_mono_ns'], edges['start_check_after_mono_ns']
    if before is not None and mono < before:
        return True
    if after is not None and mono > after:
        return False
    return 'unknown' if before is None and after is None else 'indeterminate'


def _unknown(reason):
    return {'state': 'unknown', 'reason': reason, 'message': None}


def mode_states_at(events, start_ns, modes=MODES):
    """
    Per-mode advisory state holding at start_ns, from authoritative events (pure).

    Events are walked in receipt order up to the first one decided at or after
    start_ns. Only authoritative events (session start, finalized, tick) set a
    mode's state; provisional previews never do. A mode becomes unknown when an
    unexplained sequence gap or session change could hide a lost update, when
    an incomplete authoritative group may have lost its message, or when its
    message is duplicated. A message stops holding at its first invalid
    instant, expires_at_ns, so advice with expires_at_ns <= start_ns is
    unknown at the start. States: unknown, no_request, monitoring,
    reassessment_requested.
    """
    state = {m: _unknown('no authoritative message decided before the start was received')
             for m in modes}
    previous = None
    for event in events:
        if event['redelivered']:
            continue
        before = event['decision'] is not None and event['decision'] < start_ns
        if previous is not None and (event['session'] != previous['session']
                                     or event['prev'] != previous['seq']):
            for m in modes:
                state[m] = _unknown(f'unexplained gap or session change before event '
                                    f'{event["session"]}/{event["seq"]}: a lost update '
                                    f'decided before the start cannot be excluded')
        if not before:
            break
        previous = event
        if not event['authoritative']:
            continue
        present = {}
        for message in event['messages']:
            present.setdefault(message['mode'], []).append(message)
        for m in modes:
            found = present.get(m, [])
            if len(found) > 1:
                state[m] = _unknown(f'mode duplicated in event {event["seq"]}')
            elif found:
                message = found[0]
                recommendation = message['recommendation']
                state[m] = {
                    'state': RECOMMENDATION_STATES.get(recommendation, 'unknown'),
                    'reason': None if recommendation in RECOMMENDATION_STATES
                    else f'unrecognised recommendation {recommendation!r}',
                    'message': {
                        'session': event['session'], 'seq': event['seq'],
                        'kind': EVENT_KINDS.get(event['kind'], event['kind']),
                        'decision_ns': message.get('decision'),
                        'expires_ns': message.get('expires') if message.get('has_expiry')
                        else None,
                        'recommendation': recommendation,
                        'receipt_mono_ns': message['mono']}}
            elif event['n'] < event['count']:
                state[m] = _unknown(f'event {event["seq"]} is incomplete; this mode\'s '
                                    f'message may have been lost')
    for m in modes:
        message = state[m]['message']
        if message and message['expires_ns'] is not None and message['expires_ns'] <= start_ns:
            state[m] = dict(_unknown(f'advice expired at {message["expires_ns"]} ns, at or '
                                     f'before the start, and was not renewed'),
                            message=message)
    return state


def authoritative_onsets(events):
    """
    Return the genuine onsets and the onset flags not counted (pure).

    A genuine onset is authoritative, recommends a reassessment, is flagged as
    the episode onset and holds for a positive time (until the earlier of the
    expiry and the mode's next authoritative state), as in the R6 scorer.

    Returns (onsets [(mode, decision_ns, seq)], flags not counted [{...}]).
    """
    states = {}
    rejected = []
    for event in events:
        if event['redelivered']:
            continue
        for message in event['messages']:
            if not message.get('onset'):
                continue
            if not event['authoritative']:
                rejected.append({'mode': message['mode'], 'seq': event['seq'],
                                 'decision_ns': event['decision'],
                                 'why': f'{EVENT_KINDS.get(event["kind"], event["kind"])} '
                                        f'event is not authoritative'})
            elif message['recommendation'] != REQUEST:
                rejected.append({'mode': message['mode'], 'seq': event['seq'],
                                 'decision_ns': event['decision'],
                                 'why': 'onset flag without a reassessment request'})
        if event['authoritative']:
            for message in event['messages']:
                states.setdefault(message['mode'], []).append((event, message))
    onsets = []
    for mode, ordered in states.items():
        for i, (event, message) in enumerate(ordered):
            if not (message.get('onset') and message['recommendation'] == REQUEST):
                continue
            ends = [message['expires']] if message.get('has_expiry') else []
            if i + 1 < len(ordered):
                ends.append(ordered[i + 1][0]['decision'])
            if not ends or min(ends) > event['decision']:
                onsets.append((mode, event['decision'], event['seq']))
            else:
                rejected.append({'mode': mode, 'seq': event['seq'],
                                 'decision_ns': event['decision'],
                                 'why': 'request held for no time (expired or superseded '
                                        'at its decision instant)'})
    return sorted(onsets, key=lambda o: (o[1], o[0])), rejected


def subscriber_before_boundary(events, edges):
    """Return how the subscriber is shown to deliver before the boundary, or 'unknown'."""
    before = edges['start_check_before_mono_ns']
    if before is None:
        return 'unknown'
    if edges['advisory_ready'] and edges['ready_mono_ns'] is not None \
            and edges['ready_mono_ns'] < before:
        return 'readiness'
    if events and events[0]['messages'][0]['mono'] < before:
        return 'receipt'
    return 'unknown'


def advisory_coverage(events, start_ns, end_ns, expected, edges, clock_resets=0):
    """
    Advisory coverage of the mission interval (pure); separate from geometry.

    events: advisory_events() of the observer's receipts, built once per summary.
    The initial state is reported per mode (mode_states_at); each holding
    message carries its decision time and whether it was delivered before the
    observed boundary (edges, from boundary()). Onsets are genuine
    authoritative onsets placed by decision time. Coverage is complete when the
    transport was ready before fixture creation, the subscriber is shown to
    deliver before the boundary, every mode's initial state is known, the
    events from the earliest holding message through the first complete group
    decided at or after end_ns are complete, distinct-mode groups without
    unexplained sequence gaps, and no clock reset was observed.
    """
    if not expected:
        return {'status': 'not_applicable', 'problems': []}
    problems = []
    if not (edges['ready_before_fixture_creation'] and edges['advisory_ready']):
        problems.append('no evidence that the advisory transport was ready before fixture '
                        'creation')
    if start_ns is None or end_ns is None:
        return {'status': 'incomplete', 'problems': problems + ['no mission interval']}
    subscriber = subscriber_before_boundary(events, edges)
    if subscriber == 'unknown':
        problems.append('subscriber availability before the mission boundary unknown')
    modes = mode_states_at(events, start_ns)
    for item in modes.values():
        if item['message']:
            item['message']['delivered_before_boundary'] = _delivery(
                item['message']['receipt_mono_ns'], edges)
    unknown = sorted(m for m, v in modes.items() if v['state'] == 'unknown')
    if unknown:
        problems.append(f'initial advisory state unknown for {unknown}')
    holding = [v['message']['seq'] for v in modes.values()
               if v['message'] and v['state'] != 'unknown']
    first = next((i for i, e in enumerate(events) if holding and e['seq'] == min(holding)), 0)
    after_end = [i for i, e in enumerate(events) if i >= first and e['complete']
                 and e['decision'] is not None and e['decision'] >= end_ns]
    span = _advisory_counts(events[first:(after_end[0] if after_end else len(events)) + 1])
    if not after_end:
        problems.append('advisory coverage does not reach the mission end (no complete group '
                        'decided at or after it)')
    if span['unexplained_sequence_gaps']:
        problems.append(f'{span["unexplained_sequence_gaps"]} unexplained advisory sequence '
                        f'gaps in the mission span')
    if span['incomplete_event_groups']:
        problems.append(f'{span["incomplete_event_groups"]} incomplete advisory groups in the '
                        f'mission span ({span["duplicated_mode_groups"]} with duplicated '
                        f'modes, {span["redelivered_events"]} redelivered)')
    if clock_resets or len(span['sessions']) > 1:
        problems.append(f'clock reset during the capture ({clock_resets} /clock decreases, '
                        f'advisory sessions {span["sessions"]}): advisory timing unreliable')
    genuine, not_counted = authoritative_onsets(events)
    onsets = {'before_start': {}, 'in_window': {}, 'after_end': {}}
    for mode, decision, _ in genuine:
        where = 'before_start' if decision < start_ns else \
            'in_window' if decision < end_ns else 'after_end'
        onsets[where].setdefault(mode, []).append(decision)
    return {'status': 'incomplete' if problems else 'complete', 'problems': problems,
            'initial_state': modes, 'subscriber_before_boundary': subscriber,
            'onsets': onsets, 'onset_flags_not_counted': not_counted}


def mission_timing(capture, ros, checks):
    """Mission interval, qualified when any clock reset was observed (pure)."""
    resets = ros['clock']['decreases']
    sessions = ros['advisory']['full_capture']['sessions']
    check_decrease = bool(checks and checks['time_decreased'])
    qualified = resets > 0 or len(sessions) > 1 or check_decrease
    return {'interval_ns': [capture.get('start_ns'), capture.get('end_ns')],
            'start_source': capture.get('start_source'),
            'ros_clock_decreases': resets, 'advisory_sessions': sessions,
            'check_time_decreased': check_decrease,
            'status': 'qualified_by_clock_reset' if qualified else 'monotonic'}


def verify_settings(scenario, setup, ros, graphs):
    """Compare the requested launch settings with what was actually verified (pure)."""
    launch = scenario['launch']
    nodes = set().union(*(set(g['nodes']) for g in graphs)) if graphs else None

    def node_absent(name):
        if nodes is None:
            return 'unverified', None
        return ('verified' if f'/{name}' not in nodes else 'mismatch'), f'/{name}' in nodes

    out = {}
    thresholds = ros['observation']['thresholds']
    out['thermal_threshold'] = {
        'requested': launch.get('thermal_threshold'), 'observed': thresholds,
        'status': 'unverified' if not thresholds else
        'verified' if thresholds == [launch.get('thermal_threshold')] else 'mismatch'}
    for arg, node in (('random_hazards', 'hazard_spawner'),
                      ('hazard_discovery', 'hazard_discovery'),
                      ('box_discovery', 'box_discovery')):
        status, running = node_absent(node)
        if launch.get(arg) is not False:
            status = 'mismatch'
        out[arg] = {'requested': launch.get(arg), 'node_seen': running, 'status': status}
    if nodes is None:
        status, running = 'unverified', None
    else:
        running = '/thermal_shadow_supervisor' in nodes
        status = 'verified' if running and launch.get('thermal_shadow_supervisor') is True \
            and ros['advisory']['full_capture']['messages'] > 0 else 'mismatch'
    out['thermal_shadow_supervisor'] = {'requested': launch.get('thermal_shadow_supervisor'),
                                        'node_seen': running, 'status': status}
    robot = (setup or {}).get('robot')  # the world answered with the robot at its start
    out['robot_start'] = {'status': 'verified' if robot else 'unverified'}
    out['world'] = {'status': 'verified' if robot else 'unverified'}
    own = sorted(set().union(*(set(g['own_publishers']) for g in graphs))) if graphs else None
    out['observer_publishers'] = {
        'own': own, 'status': 'unverified' if own is None else
        'verified' if set(own) <= OWN_PUBLISHERS_ALLOWED else 'mismatch'}
    return out


def summarise(record, sidecars):
    """Recompute the full summary from capture.json and the raw sidecar bytes (pure)."""
    scenario = record['scenario']['content']
    setup = record.get('setup') if (record.get('setup') or {}).get('complete') else None
    fixtures = (setup or {}).get('fixtures', [])
    capture = record.get('capture') or {}
    box_policy = scenario.get('box_displacement', LEGACY_BOX_POLICY)
    tail_ns = int(round(scenario['capture']['tail_s'] * NS))
    problems = {'invalid': [], 'incomplete': []}
    failure = record.get('failure')
    if failure:
        problems[failure['status']].append(failure['reason'])
    parsed = {}
    for name in SIDECARS:
        data = sidecars.get(name)
        if data is None:
            problems['incomplete'].append(f'{name} missing')
            parsed[name] = ([], False)
            continue
        if sha256(data) != record['sidecars'].get(name, {}).get('sha256'):
            problems['invalid'].append(f'{name} does not match its recorded digest')
        parsed[name] = parse_jsonl(data)
    for name, child in record.get('children', {}).items():
        if child.get('returncode') != 0:
            problems['incomplete'].append(f'{name} exited with {child.get("returncode")}')
    check_rows = parsed['checks.jsonl'][0]
    checks = summarise_checks(capture, check_rows, fixtures, scenario['fixture_tolerance'],
                              tail_ns, box_policy) if setup and capture else None
    if checks:
        invalid, incomplete = check_problems(
            checks, int(round(scenario['capture']['max_check_gap_s'] * NS)))
        problems['invalid'].extend(invalid)
        problems['incomplete'].extend(incomplete)
    ros_rows = parsed['ros.jsonl'][0]
    events = advisory_events([r for r in ros_rows if r['k'] == 'advisory'])
    interval = (capture.get('start_ns'), capture.get('end_ns'))
    ros = summarise_ros(ros_rows, events, interval)
    if not ros['ended_cleanly']:
        problems['incomplete'].append('ROS observer did not end cleanly')
    settings = verify_settings(scenario, record.get('setup'), ros,
                               [r for r in ros_rows if r['k'] == 'graph'])
    for name, item in settings.items():
        if item['status'] == 'mismatch':
            problems['invalid'].append(f'setting {name} mismatch')
        elif item['status'] == 'unverified':
            problems['incomplete'].append(f'setting {name} unverified')
    edges = boundary(record, check_rows)
    coverage = advisory_coverage(events, *interval, expects_advisory(scenario), edges,
                                 ros['clock']['decreases'])
    pose_rows, pose_partial = parsed['poses.jsonl']
    thermal = [f for f in fixtures if f['kind'] == 'thermal_source']
    metrics_cfg = scenario['metrics']
    trajectory = None
    if interval[0] is not None and interval[1] is not None:
        centre = tuple(thermal[0]['verified']['pose'][:2]) if thermal else None
        trajectory = nm.trajectory_metrics(
            pose_samples(pose_rows), interval[0], interval[1],
            max_gap_ns=int(round(metrics_cfg['max_pose_gap_s'] * NS)),
            speed_tolerance_mps=metrics_cfg['speed_tolerance_mps'],
            thermal_centre=centre, zone_radius_m=metrics_cfg['zone_radius_m'])
    status = 'invalid' if problems['invalid'] else \
        'incomplete' if problems['incomplete'] else 'valid'
    return {
        'summary_schema': SUMMARY_SCHEMA, 'capture_schema': record.get('schema'),
        'scenario_id': scenario['id'], 'scenario_sha256': record['scenario']['sha256'],
        'acquisition': {'status': status, 'problems': problems},
        'valid_measurement': status == 'valid' and bool(trajectory)
        and trajectory['status'] == 'complete',
        'trajectory': trajectory,
        'pose_rows': {'rows': len(pose_rows), 'partial_trailing_line': pose_partial},
        'fixture_checks': checks,
        'advisory_coverage': coverage,
        'boundary': edges,
        'mission_timing': mission_timing(capture, ros, checks),
        'ros': ros,
        'settings': settings,
        'metric_conventions': nm.METRIC_CONVENTIONS,
    }


def brief(summary):
    """Return the short result printed live and on replay."""
    coverage = summary['advisory_coverage']
    return {
        'acquisition': summary['acquisition'],
        'valid_measurement': summary['valid_measurement'],
        'metrics': (summary['trajectory'] or {}).get('metrics'),
        'scenario_deviations': (summary['fixture_checks'] or {}).get('scenario_deviations'),
        'advisory_coverage': {'status': coverage['status'], 'problems': coverage['problems']},
    }


# --- Driver -----------------------------------------------------------------------------------

def _stop_child(child, timeout_s=10.0):
    """Stop and reap one owned child; return its exit status."""
    if child.poll() is None:
        child.send_signal(signal.SIGINT)
        try:
            child.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait(timeout=timeout_s)
    return child.returncode


def _pose_rows(path):
    try:
        with open(path, 'rb') as stream:
            data = stream.read()
    except FileNotFoundError:
        return []
    return parse_jsonl(data)[0]


def wait_ready(observer, pose_path, timeout_s):
    """
    Wait, bounded, for the observer's readiness and advancing pose coverage.

    Readiness is observable: the observer reports it (advancing /clock and, when
    expected, a matched advisory publisher and one complete advisory group),
    and the pose recorder has written two poses with increasing simulation
    time. Returns the evidence; raises AcquisitionError('incomplete').
    """
    deadline = time.monotonic() + timeout_s
    status, evidence = None, None
    while evidence is None:
        left = deadline - time.monotonic()
        if left <= 0 or observer.poll() is not None:
            raise AcquisitionError('incomplete', f'ROS observer not ready within {timeout_s} s '
                                                 f'(last status: {status})')
        if select.select([observer.stdout], [], [], min(left, 0.2))[0]:
            line = observer.stdout.readline()
            if line.startswith('ready '):
                evidence = json.loads(line[len('ready '):])
            elif line.startswith('waiting '):
                status = json.loads(line[len('waiting '):])
    while True:
        rows = _pose_rows(pose_path)
        if len(rows) >= 2 and rows[-1][0] > rows[0][0]:
            pose = {'rows': len(rows), 'first_sim_ns': rows[0][0], 'last_sim_ns': rows[-1][0],
                    'last_mono_ns': rows[-1][1]}
            break
        if time.monotonic() >= deadline:
            raise AcquisitionError('incomplete', f'robot pose coverage not advancing within '
                                                 f'{timeout_s} s ({len(rows)} rows)')
        time.sleep(0.05)
    return {'observer': evidence, 'pose': pose, 'mono_ns': time.monotonic_ns()}


def _emit(event, data):
    """One boundary line on stdout for an external observer of this run."""
    print(json.dumps({'event': event, **data}, separators=(',', ':')), flush=True)


def run(world, scenario, scenario_sha256, scenario_path, out, share):
    """Set up, capture and summarise one attempt in the new directory out."""
    paths = {name: os.path.join(out, name) for name in SIDECARS}
    record = {'schema': SCHEMA,
              'scenario': {'path': os.path.abspath(scenario_path), 'sha256': scenario_sha256,
                           'content': scenario},
              'requested': {'launch': scenario['launch'], 'launch_arguments':
                            launch_arguments(scenario)},
              'world': world.world_name, 'readiness': None, 'setup': None, 'capture': None,
              'failure': None, 'children': {}, 'sidecars': {}, 'conventions': CONVENTIONS,
              'mono_start_ns': time.monotonic_ns()}
    checks = open_output(paths['checks.jsonl'], 'x', external=True)

    def write_check(row):
        checks.write(json.dumps(row, separators=(',', ':')) + '\n')
        checks.flush()

    children = {}
    try:
        children['ros_observer'] = subprocess.Popen(
            [sys.executable, os.path.abspath(__file__), '--ros', paths['ros.jsonl']]
            + (['--advisory'] if expects_advisory(scenario) else []),
            stdout=subprocess.PIPE, text=True)
        children['pose_recorder'] = subprocess.Popen(
            [sys.executable, os.path.join(HERE, 'shadow_trial.py'), '--poses',
             paths['poses.jsonl']], stdout=subprocess.DEVNULL)
        record['readiness'] = wait_ready(children['ros_observer'], paths['poses.jsonl'],
                                         scenario['capture']['recorder_ready_s'])
        _emit('ready', {'observer_clock_ns': record['readiness']['observer']['clock'],
                        'pose_sim_ns': record['readiness']['pose']['last_sim_ns']})
        record['setup'] = {}
        setup_fixtures(world, scenario, share, write_check, record['setup'])
        record['capture'] = {}
        measure(world, record['setup']['fixtures'], scenario, write_check,
                record=record['capture'], on_start=lambda b: _emit('mission_start', b))
    except AcquisitionError as error:
        record['failure'] = {'status': error.status, 'reason': error.reason}
    except KeyboardInterrupt:
        record['failure'] = {'status': 'incomplete', 'reason': 'interrupted'}
    finally:
        for name, child in children.items():
            record['children'][name] = {'pid': child.pid, 'returncode': _stop_child(child)}
        checks.close()
        record['mono_end_ns'] = time.monotonic_ns()
    sidecars = {}
    for name, path in paths.items():
        if os.path.exists(path):
            with open(path, 'rb') as stream:
                sidecars[name] = stream.read()
            record['sidecars'][name] = {'sha256': sha256(sidecars[name]),
                                        'bytes': len(sidecars[name])}
    summary = summarise(record, sidecars)
    with open_output(os.path.join(out, 'capture.json'), 'x', external=True) as stream:
        json.dump(record, stream, indent=1)
    with open_output(os.path.join(out, 'summary.json'), 'x', external=True) as stream:
        json.dump(summary, stream, indent=1)
    print(json.dumps({**brief(summary), 'out': out}, indent=1))
    return 0 if summary['valid_measurement'] else 1


def replay(out):
    """
    Recompute the summary from capture.json and the sidecars (read only).

    Equality is defined only between summaries of the same SUMMARY_SCHEMA. Exit
    0 when the stored summary has the current schema and is identical; a
    summary stored by another version is reported as not comparable (exit 1).
    """
    with open(os.path.join(out, 'capture.json'), encoding='utf-8') as stream:
        record = json.load(stream)
    sidecars = {}
    for name in SIDECARS:
        path = os.path.join(out, name)
        if os.path.exists(path):
            with open(path, 'rb') as stream:
                sidecars[name] = stream.read()
    summary = json.loads(json.dumps(summarise(record, sidecars)))
    with open(os.path.join(out, 'summary.json'), encoding='utf-8') as stream:
        stored = json.load(stream)
    stored_schema = stored.get('summary_schema')
    result = 'not_comparable' if stored_schema != SUMMARY_SCHEMA else \
        'identical' if summary == stored else 'differs'
    print(json.dumps({'replay': result, 'stored_summary_schema': stored_schema,
                      'current_summary_schema': SUMMARY_SCHEMA, **brief(summary)}, indent=1))
    return 0 if result == 'identical' else 1


def main(argv):
    if argv[:1] == ['--ros'] and len(argv) in (2, 3) and argv[2:] in ([], ['--advisory']):
        observe(output_path(argv[1], external=True), expect_advisory=argv[2:] == ['--advisory'])
        return 0
    if argv[:1] == ['--replay'] and len(argv) == 2:
        return replay(argv[1])
    if argv[:1] == ['--launch-args'] and len(argv) == 2:
        print(launch_arguments(load_scenario(argv[1])[0]))
        return 0
    if len(argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    scenario_path, requested = argv
    out = output_path(requested, external=True)
    for name in SIDECARS + ('capture.json', 'summary.json'):
        output_path(os.path.join(out, name), external=True)
    scenario, digest = load_scenario(scenario_path)
    from ament_index_python.packages import get_package_share_directory
    from warehouse_sim.safe_spawn import SafeSpawnArea
    share = get_package_share_directory('warehouse_sim')
    problems = validate_scenario(scenario)
    if not problems:  # free space from the installed ground truth of the launched world
        area = SafeSpawnArea(scenario['launch']['world'], robot_xy=(
            scenario['robot_start']['x'], scenario['robot_start']['y']))
        problems = validate_scenario(scenario, area)
    if problems:
        print('navigation_eval: ' + '; '.join(problems), file=sys.stderr)
        return 2
    try:
        # The path as given, not its resolution: an existing path, including a
        # (dangling) symlink, is refused rather than followed.
        os.mkdir(requested)
    except FileExistsError:
        print(f'navigation_eval: {requested} already exists; use a new directory',
              file=sys.stderr)
        return 2
    out = output_path(requested, external=True)  # re-check after creation
    return run(GzWorld(), scenario, digest, scenario_path, out, share)


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
