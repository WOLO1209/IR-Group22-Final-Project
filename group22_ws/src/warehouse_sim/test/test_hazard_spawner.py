import math
import subprocess
import time
from typing import NamedTuple

import pytest
from ros_stand_ins import any_stand_ins_installed

if any_stand_ins_installed():
    # hazard_spawner imports geometry_msgs and ament_index_python, which have
    # no stand-ins. In strict mode stand-ins are forbidden, so this never skips.
    pytest.skip('requires a built and sourced ROS 2 workspace', allow_module_level=True)

from warehouse_sim import hazard_spawner  # noqa: E402
from warehouse_sim.hazard_spawner import HazardSpawner  # noqa: E402
from warehouse_sim.safe_spawn import BOX_HALF_SIZE, FIRE_HALF_SIZE  # noqa: E402

DDS_TEST_DOMAIN_ID = 78
TIMEOUT_SEC = 10.0
FIRE_TOPIC = '/hazards/poses'
BOX_TOPIC = '/boxes/poses'
WORLD = 'warehouse_a'


class Schedule:
    """
    A declared spawn schedule: [(hazard_type, x, y), ...] in spawn order.

    It feeds both seams the spawner draws from, so a transaction test fixes
    every input: ``ScriptedRandom`` (the spawner's ``random`` module: type,
    temperature, delays) and ``ScriptedSpawnArea`` (``spawn_area.sample``:
    the exact position). An entry with x = None makes the sampler report
    that no free position exists.
    """

    def __init__(self, spawns):
        self._spawns = list(spawns)
        self.chosen = None  # type drawn for the attempt in progress

    def choose(self, options):
        hazard_type = self._spawns[0][0]
        assert hazard_type in options
        self.chosen = hazard_type
        return hazard_type

    def position(self):
        hazard_type, x, y = self._spawns.pop(0)
        assert self.chosen == hazard_type, 'the type is drawn before the position'
        self.chosen = None
        return None if x is None else (x, y)


class ScriptedRandom:
    """Replaces the spawner's ``random`` module: type, temperature and delays."""

    def __init__(self, schedule):
        self._schedule = schedule

    def choice(self, options):
        return self._schedule.choose(options)

    def uniform(self, low, high):
        # Positions come from spawn_area.sample (ScriptedSpawnArea), never from here.
        if (low, high) == (150.0, 250.0):
            return 200.0  # fire temperature, °C
        if (low, high) == (20.0, 60.0):
            return 60.0  # next spawn delay; the tests never wait for it
        raise AssertionError(f'unexpected uniform({low}, {high})')

    def randint(self, low, high):
        return high


class ScriptedSpawnArea:
    """Stands in for SafeSpawnArea; ``sample`` returns the scheduled position."""

    def __init__(self, schedule, world, robot_xy):
        self._schedule = schedule
        self.world = world
        self.robot_xy = robot_xy
        self.calls = []  # (half_size, avoid) per sample() call

    def sample(self, half_size, avoid=()):
        self.calls.append((half_size, list(avoid)))
        expected = BOX_HALF_SIZE if self._schedule.chosen == 'box' else FIRE_HALF_SIZE
        assert half_size == expected, 'the footprint must match the hazard type'
        return self._schedule.position()


class FakeWorld:
    """
    Deterministic fault-injection stand-in for one Gazebo world.

    It models both clients the spawner has used: the R5 ``ros2 run ros_gz_sim
    create`` subprocess (async /create: exit 0 once the request is queued,
    whatever happens next) and the native blocking client (executed result,
    or no reply). ``script`` gives the server behaviour for each create:

    execute      create unless the name is taken; reply True, or False if taken
    reject       create nothing; reply False (e.g. an SDF Gazebo cannot load)
    lose_reply   create now, but the reply is lost (None)
    late:N       reply lost; the model appears after N further world listings
    never        reply lost; the model never appears
    wrong_shape  reply lost; a model with the name appears with other geometry
    at:X,Y       reply lost; the model appears with the right geometry at (X, Y)
                 (float() syntax, so nan and inf are allowed)

    The world always lists a top-level ``warehouse_robot``. Its /state entry
    is ``robot`` (a FakeRobotState); ``robot`` = None means no state reply, and
    ``state_delay_s`` delays each reply in wall time.
    """

    def __init__(self, script=(), models=None):
        self.world_name = None
        self.script = list(script)
        self.models = dict(models or {})  # name -> WorldModel
        self.models.setdefault('warehouse_robot', hazard_spawner_world_model(
            ROBOT_ENTITY, 0.0, 0.0, 'BOX'))
        # The robot's current world pose (start pose by default).
        self.robot = FakeRobotState(self.models['warehouse_robot'].entity_id, *START)
        self.state_delay_s = 0.0
        self.state_queries = []  # (entity_id, timeout_s)
        self._checked = False  # a state query since the last create
        self.service_up = True
        self.listing_failures = 0  # the next N listings get no reply
        self.requests = []
        self.listings = 0
        self._late = None
        self._next_id = 100
        self.on_create = None  # optional hook called during each create

    # -- server ----------------------------------------------------------
    def _add(self, name, x, y, geometry):
        self._next_id += 1
        self.models[name] = hazard_spawner_world_model(self._next_id, x, y, geometry)

    def _execute(self, name, x, y, sdf, action):
        geometry = 'CONE' if '<cone>' in sdf else 'BOX'
        if action == 'reject':
            return False
        if action == 'execute':
            if name in self.models:
                return False
            self._add(name, x, y, geometry)
            return True
        if action == 'lose_reply':
            self._add(name, x, y, geometry)
        elif action.startswith('late:'):
            self._late = [int(action[5:]), name, x, y, geometry]
        elif action == 'wrong_shape':
            self._add(name, x, y, 'SPHERE')
        elif action.startswith('at:'):
            self._add(name, *map(float, action[3:].split(',')), geometry)
        return None

    # -- blocking client (GazeboWorldClient interface) --------------------
    def service_available(self, service):
        assert service == 'create/blocking'
        return self.service_up

    def create(self, sdf, name, x, y, timeout_s):
        assert 0.0 < timeout_s <= hazard_spawner.CREATE_TIMEOUT_S
        assert self._checked, 'every create follows its own robot-state check'
        self._checked = False
        self.requests.append({'client': 'blocking', 'world': self.world_name, 'name': name,
                              'x': x, 'y': y, 'sdf': sdf, 'timeout_s': timeout_s})
        if self.on_create is not None:
            self.on_create()
        return self._execute(name, x, y, sdf, self.script.pop(0) if self.script else 'execute')

    def top_level_models(self, timeout_s):
        assert 0.0 <= timeout_s <= hazard_spawner.QUERY_TIMEOUT_S
        self.listings += 1
        if self._late is not None:
            self._late[0] -= 1
            if self._late[0] < 0:
                _, name, x, y, geometry = self._late
                self._add(name, x, y, geometry)
                self._late = None
        if self.listing_failures:
            self.listing_failures -= 1
            return None
        return dict(self.models)

    def model_state(self, entity_id, timeout_s):
        assert 0.0 < timeout_s <= hazard_spawner.ROBOT_STATE_MAX_AGE_S
        self.state_queries.append((entity_id, timeout_s))
        self._checked = True
        if self.state_delay_s:
            time.sleep(self.state_delay_s)
        robot = self.robot
        if robot is None:
            return None
        if entity_id != robot.entity_id:
            return FakeModelState(robot.sim_ns, robot.paused, False, None, None)
        return FakeModelState(robot.sim_ns, robot.paused, robot.is_model, robot.name,
                              (robot.x, robot.y, 0.0, 0.0, 0.0, robot.yaw))

    # -- R5 CLI path (``ros2 run ros_gz_sim create``) ----------------------
    def cli_run(self, command, **kwargs):
        name = command[command.index('-name') + 1]
        with open(command[command.index('-file') + 1], encoding='utf-8') as model_file:
            sdf = model_file.read()
        x = float(command[command.index('-x') + 1])
        y = float(command[command.index('-y') + 1])
        self.requests.append({'client': 'cli', 'world': command[command.index('-world') + 1],
                              'name': name, 'x': x, 'y': y, 'sdf': sdf})
        action = self.script.pop(0) if self.script else 'execute'
        if action == 'execute' and name not in self.models:
            self._add(name, x, y, 'CONE' if '<cone>' in sdf else 'BOX')
        # The async service replies True once queued, so the CLI reports success.
        return subprocess.CompletedProcess(command, 0, stdout='Entity creation successful',
                                           stderr='')


class FakeModel(NamedTuple):
    # Same fields as hazard_spawner.WorldModel (defined here so the regression
    # tests also run against the R5 module, which has no WorldModel).
    entity_id: int
    x: float
    y: float
    geometries: frozenset


class FakeModelState(NamedTuple):
    # Same fields as hazard_spawner.ModelState.
    sim_ns: int
    paused: bool
    is_model: bool
    name: object
    pose: object


class FakeRobotState(NamedTuple):
    entity_id: int
    x: float
    y: float
    yaw: float = 0.0
    sim_ns: int = 60_000_000_000
    paused: bool = False
    is_model: bool = True
    name: str = 'warehouse_robot'


ROBOT_ENTITY = 2
START = (-4.0, 0.0)  # the spawner's default robot_spawn_x/y


def hazard_spawner_world_model(entity_id, x, y, geometry):
    return FakeModel(entity_id, x, y, frozenset({geometry}))


class RecordingPublisher:
    """Wraps a real publisher and records (topic, poses) for each publish."""

    def __init__(self, publisher, log):
        self._publisher = publisher
        self._log = log

    def publish(self, message):
        assert message.header.frame_id == 'world'
        self._log.append((self._publisher.topic_name, _points(message)))
        self._publisher.publish(message)


def _points(message):
    return [(p.position.x, p.position.y) for p in message.poses]


@pytest.fixture
def ros_context(monkeypatch):
    import rclpy

    monkeypatch.setenv('ROS_AUTOMATIC_DISCOVERY_RANGE', 'LOCALHOST')
    rclpy.init(domain_id=DDS_TEST_DOMAIN_ID)
    try:
        yield
    finally:
        rclpy.try_shutdown()


def _forbid(*args, **kwargs):
    raise AssertionError('the spawner must not start a subprocess or write a temporary file')


def _install_world(monkeypatch, world):
    def factory(world_name):
        world.world_name = world_name
        return world

    # raising=False: the R5 module has no GazeboWorldClient and calls the CLI.
    monkeypatch.setattr(hazard_spawner, 'GazeboWorldClient', factory, raising=False)


def _install_schedule(monkeypatch, spawns):
    """Script the spawner's random module and its spawn area; return the areas built."""
    schedule = Schedule(spawns)
    areas = []

    def area_factory(world_file, robot_xy):
        areas.append(ScriptedSpawnArea(schedule, world_file, robot_xy))
        return areas[-1]

    monkeypatch.setattr(hazard_spawner, 'random', ScriptedRandom(schedule))
    monkeypatch.setattr(hazard_spawner, 'SafeSpawnArea', area_factory)
    return areas


def _spawner(monkeypatch, spawns, world=None, cli=False):
    """Return (node, world, log); cli=True also routes the R5 CLI path to world."""
    world = world if world is not None else FakeWorld()
    _install_schedule(monkeypatch, spawns)
    _install_world(monkeypatch, world)
    monkeypatch.setattr(subprocess, 'run', world.cli_run if cli else _forbid)
    if not cli:
        import tempfile
        monkeypatch.setattr(tempfile, 'NamedTemporaryFile', _forbid)
    node = HazardSpawner()
    log = []
    node.hazard_publisher = RecordingPublisher(node.hazard_publisher, log)
    node.box_publisher = RecordingPublisher(node.box_publisher, log)
    return node, world, log


def _timer_count(node):
    return len([t for t in node.timers if not t.is_canceled()])


FIRE_A, FIRE_B = (1.0, 2.0), (-3.5, 1.5)
BOX_A, BOX_B = (4.0, -2.0), (-1.0, -3.0)


def _scenery():
    # Unrelated top-level models never block spawning.
    return {name: hazard_spawner_world_model(i, 0.0, 0.0, 'BOX')
            for i, name in enumerate(('ground_plane', 'warehouse_robot'), start=1)}


# --- Regressions: these fail against the R5 CLI spawner ---------------------

def test_cli_success_for_a_rejected_duplicate_is_not_published(ros_context, monkeypatch):
    # A fire_hazard_001 left in the world by an earlier session. Gazebo will not
    # create a second one, but the CLI still exits 0 ("Entity creation successful").
    world = FakeWorld(models={'fire_hazard_001': hazard_spawner_world_model(
        7, -2.0, 3.0, 'CONE'), **_scenery()})
    node, world, log = _spawner(monkeypatch, [('fire', *FIRE_A)], world, cli=True)
    try:
        node.spawn_hazard()
        assert world.models['fire_hazard_001'].entity_id == 7  # original unchanged
        assert log == [], 'published a fire Gazebo did not create'
        assert (node.fire_count, node.fire_hazards) == (0, [])
    finally:
        node.destroy_node()


def test_queued_create_that_never_executes_is_not_published(ros_context, monkeypatch):
    # The async service replies True when the request is queued, even if Gazebo
    # then fails to create the model.
    world = FakeWorld(script=['reject'], models=_scenery())
    node, world, log = _spawner(monkeypatch, [('box', *BOX_A)], world, cli=True)
    try:
        node.spawn_hazard()
        assert 'box_hazard_001' not in world.models
        assert log == [], 'published a box Gazebo did not create'
        assert (node.box_count, node.box_hazards) == (0, [])
    finally:
        node.destroy_node()


# --- Normal path --------------------------------------------------------------

def test_publishers_use_the_documented_topics(ros_context, monkeypatch):
    node, _, _ = _spawner(monkeypatch, [])
    try:
        assert node.hazard_publisher._publisher.topic_name == FIRE_TOPIC
        assert node.box_publisher._publisher.topic_name == BOX_TOPIC
        assert node.world_name == WORLD
        assert _timer_count(node) == 1  # the first scheduled attempt
    finally:
        node.destroy_node()


def test_box_spawn_is_published_on_the_box_topic_only(ros_context, monkeypatch):
    node, _, log = _spawner(monkeypatch, [('box', *BOX_A)])
    try:
        node.spawn_hazard()
        assert log == [(BOX_TOPIC, [BOX_A])], 'box poses must not reach /hazards/poses'
    finally:
        node.destroy_node()


@pytest.mark.parametrize('order, expected', [
    (
        [('fire', *FIRE_A), ('box', *BOX_A), ('fire', *FIRE_B)],
        [(FIRE_TOPIC, [FIRE_A]), (BOX_TOPIC, [BOX_A]), (FIRE_TOPIC, [FIRE_A, FIRE_B])],
    ),
    (
        [('box', *BOX_A), ('fire', *FIRE_A), ('box', *BOX_B)],
        [(BOX_TOPIC, [BOX_A]), (FIRE_TOPIC, [FIRE_A]), (BOX_TOPIC, [BOX_A, BOX_B])],
    ),
], ids=['fire_box_fire', 'box_fire_box'])
def test_each_topic_carries_its_own_ordered_cumulative_spawns(
        ros_context, monkeypatch, order, expected):
    node, world, log = _spawner(monkeypatch, order, FakeWorld(models=_scenery()))
    try:
        for step in range(len(order)):
            node.spawn_hazard()
            # Exactly one publication per successful spawn, on its own topic.
            assert log == expected[:step + 1]
            assert _timer_count(node) == 1  # no timer accumulation
        fires = [r['name'] for r in world.requests if r['name'].startswith('fire_')]
        boxes = [r['name'] for r in world.requests if r['name'].startswith('box_')]
        assert fires == [f'fire_hazard_{i:03d}' for i in range(1, len(fires) + 1)]
        assert boxes == [f'box_hazard_{i:03d}' for i in range(1, len(boxes) + 1)]
        assert node.fire_count == len(node.fire_hazards) == len(fires)
        assert node.box_count == len(node.box_hazards) == len(boxes)
        assert {(r['client'], r['world']) for r in world.requests} == {('blocking', WORLD)}
        # Each published pose is the requested pose of a model that exists.
        for index, point in enumerate(node.fire_hazards, start=1):
            model = world.models[f'fire_hazard_{index:03d}']
            assert (model.x, model.y) == point
        for index, point in enumerate(node.box_hazards, start=1):
            model = world.models[f'box_hazard_{index:03d}']
            assert (model.x, model.y) == point
        assert node.pending is None and node.inhibited is None
        # The sampler got each type's footprint and every earlier placement to avoid.
        placed = {'fire': [], 'box': []}
        expected_calls = []
        for hazard_type, x, y in order:
            expected_calls.append((FIRE_HALF_SIZE if hazard_type == 'fire' else BOX_HALF_SIZE,
                                   placed['fire'] + placed['box']))
            placed[hazard_type] = placed[hazard_type] + [(x, y)]
        assert node.spawn_area.calls == expected_calls
    finally:
        node.destroy_node()


def test_no_free_position_skips_the_round_without_consuming_a_name(ros_context, monkeypatch):
    node, world, log = _spawner(monkeypatch, [('fire', None, None), ('fire', *FIRE_A)])
    try:
        node.spawn_hazard()
        assert world.requests == [] and log == [] and node.fire_count == 0
        assert node.inhibited is None and _timer_count(node) == 1
        node.spawn_hazard()
        assert [r['name'] for r in world.requests] == ['fire_hazard_001']
        assert log == [(FIRE_TOPIC, [FIRE_A])]
    finally:
        node.destroy_node()


def test_fire_model_sdf_is_sent_in_memory_with_its_temperature(ros_context, monkeypatch):
    node, world, _ = _spawner(monkeypatch, [('fire', *FIRE_A), ('box', *BOX_A)])
    try:
        node.spawn_hazard()
        node.spawn_hazard()
        fire, box = world.requests
        assert '<temperature>473.15</temperature>' in fire['sdf']
        assert '@INITIAL_TEMPERATURE_K@' not in fire['sdf']
        with open(node.box_model, encoding='utf-8') as model_file:
            assert box['sdf'] == model_file.read()
    finally:
        node.destroy_node()


# --- Definite failures ----------------------------------------------------------

def test_rejected_create_changes_no_state_and_a_retry_succeeds(ros_context, monkeypatch):
    spawns = [('fire', *FIRE_A), ('fire', 0.5, 0.5), ('box', *BOX_A), ('fire', *FIRE_B)]
    world = FakeWorld(script=['execute', 'reject', 'reject', 'execute'])
    node, world, log = _spawner(monkeypatch, spawns, world)
    try:
        for _ in spawns:
            node.spawn_hazard()
        assert [r['name'] for r in world.requests] == [
            'fire_hazard_001', 'fire_hazard_002', 'box_hazard_001', 'fire_hazard_002']
        # The rejected fire_hazard_002 at (0.5, 0.5) and the rejected box left no
        # trace; list index i + 1 still names the fire at position i.
        assert log == [(FIRE_TOPIC, [FIRE_A]), (FIRE_TOPIC, [FIRE_A, FIRE_B])]
        assert (node.fire_count, node.fire_hazards) == (2, [FIRE_A, FIRE_B])
        assert (node.box_count, node.box_hazards) == (0, [])
        assert node.inhibited is None and _timer_count(node) == 1
    finally:
        node.destroy_node()


def test_unavailable_service_is_not_submitted_and_the_next_attempt_succeeds(
        ros_context, monkeypatch):
    node, world, log = _spawner(monkeypatch, [('fire', *FIRE_A), ('fire', *FIRE_B)])
    try:
        world.service_up = False
        node.spawn_hazard()
        assert world.requests == [] and log == [] and node.fire_count == 0
        assert node.inhibited is None and _timer_count(node) == 1
        world.service_up = True
        node.spawn_hazard()
        assert [r['name'] for r in world.requests] == ['fire_hazard_001']
        assert log == [(FIRE_TOPIC, [FIRE_B])]
    finally:
        node.destroy_node()


def test_unavailable_world_listing_is_not_submitted(ros_context, monkeypatch):
    node, world, log = _spawner(monkeypatch, [('box', *BOX_A), ('box', *BOX_B)])
    try:
        world.listing_failures = 1
        node.spawn_hazard()
        assert world.requests == [] and log == [] and node.inhibited is None
        node.spawn_hazard()
        assert log == [(BOX_TOPIC, [BOX_B])] and node.box_count == 1
    finally:
        node.destroy_node()


def test_rejection_by_an_occupied_name_inhibits_spawning(ros_context, monkeypatch):
    # Another client creates the name between the listing and the create.
    world = FakeWorld(script=['execute'])
    node, world, log = _spawner(monkeypatch, [('fire', *FIRE_A), ('fire', *FIRE_B)], world)
    try:
        world.on_create = lambda: world._add('fire_hazard_001', 9.0, 9.0, 'CONE')
        node.spawn_hazard()
        assert world.models['fire_hazard_001'].x == 9.0  # not adopted, not renamed
        assert log == [] and node.fire_count == 0
        assert 'already uses that name' in node.inhibited
        assert _timer_count(node) == 0
        node.spawn_hazard()  # no new coordinates are tried under the occupied name
        assert len(world.requests) == 1
    finally:
        node.destroy_node()


# --- Submitted, outcome unknown (deterministic reply loss) ---------------------

def test_lost_reply_with_creation_commits_exactly_once(ros_context, monkeypatch):
    world = FakeWorld(script=['lose_reply', 'execute'])
    node, world, log = _spawner(monkeypatch, [('fire', *FIRE_A), ('box', *BOX_A)], world)
    try:
        node.spawn_hazard()
        assert log == [(FIRE_TOPIC, [FIRE_A])] and node.fire_count == 1
        assert node.pending is None and node.inhibited is None
        node.spawn_hazard()  # resumes normally
        assert log[-1] == (BOX_TOPIC, [BOX_A])
        assert [r['name'] for r in world.requests] == ['fire_hazard_001', 'box_hazard_001']
    finally:
        node.destroy_node()


def test_late_creation_after_a_lost_reply_commits_exactly_once(ros_context, monkeypatch):
    monkeypatch.setattr(hazard_spawner, 'RECONCILE_POLL_S', 0.01)
    world = FakeWorld(script=['late:3'])
    node, world, log = _spawner(monkeypatch, [('box', *BOX_A)], world)
    try:
        node.spawn_hazard()
        assert world.listings >= 4  # absent on the first listings, then present
        assert log == [(BOX_TOPIC, [BOX_A])] and node.box_count == 1
        assert len(world.requests) == 1, 'no fresh request was sent for the name'
    finally:
        node.destroy_node()


@pytest.mark.parametrize('action, listing_failures, reason', [
    ('never', 0, 'model absent'),
    ('never', 10 ** 6, 'world listing unavailable'),
    ('wrong_shape', 0, 'not a fire model'),
])
def test_unresolved_create_inhibits_without_publishing(
        ros_context, monkeypatch, action, listing_failures, reason):
    budget = 1.5  # > MIN_SUBMIT_BUDGET_S, so the request is submitted
    monkeypatch.setattr(hazard_spawner, 'ATTEMPT_BUDGET_S', budget)
    monkeypatch.setattr(hazard_spawner, 'RECONCILE_POLL_S', 0.05)
    world = FakeWorld(script=[action])
    node, world, log = _spawner(monkeypatch, [('fire', *FIRE_A), ('fire', *FIRE_B)], world)
    try:
        world.on_create = lambda: setattr(world, 'listing_failures', listing_failures)
        started = time.monotonic()
        node.spawn_hazard()
        elapsed = time.monotonic() - started
        assert elapsed < budget + 0.3, f'budget {budget} s, took {elapsed:.2f} s'
        if action == 'never':  # absence is not final until the budget ends
            assert elapsed > budget - 0.1
        assert log == [] and node.fire_count == 0 and node.fire_hazards == []
        assert node.pending == (WORLD, 'fire', 'fire_hazard_001', *FIRE_A)
        assert reason in node.inhibited and 'full relaunch' in node.inhibited
        assert _timer_count(node) == 0
        node.spawn_hazard()
        assert len(world.requests) == 1, 'an ambiguous name was reused'
    finally:
        node.destroy_node()


@pytest.mark.parametrize('at', [
    f'nan,{FIRE_A[1]}', f'{FIRE_A[0]},nan', f'inf,{FIRE_A[1]}', f'{FIRE_A[0]},-inf',
    f'{FIRE_A[0] + 0.06},{FIRE_A[1]}',  # finite, outside the 0.05 m fire tolerance
])
def test_reconciliation_rejects_a_non_finite_or_displaced_pose(ros_context, monkeypatch, at):
    monkeypatch.setattr(hazard_spawner, 'ATTEMPT_BUDGET_S', 1.5)
    world = FakeWorld(script=[f'at:{at}'])
    node, world, log = _spawner(monkeypatch, [('fire', *FIRE_A), ('fire', *FIRE_B)], world)
    try:
        node.spawn_hazard()
        assert log == [] and node.fire_count == 0 and node.fire_hazards == []
        assert node.pending == (WORLD, 'fire', 'fire_hazard_001', *FIRE_A)
        expected = 'not finite' if ('nan' in at or 'inf' in at) else 'from the requested pose'
        assert expected in node.inhibited and 'full relaunch' in node.inhibited
        assert _timer_count(node) == 0
    finally:
        node.destroy_node()


def test_reconciliation_accepts_a_finite_pose_within_tolerance(ros_context, monkeypatch):
    world = FakeWorld(script=[f'at:{FIRE_A[0] + 0.04},{FIRE_A[1] - 0.04}'])
    node, world, log = _spawner(monkeypatch, [('fire', *FIRE_A)], world)
    try:
        node.spawn_hazard()
        assert log == [(FIRE_TOPIC, [FIRE_A])] and node.fire_count == 1
        assert node.pending is None and node.inhibited is None
    finally:
        node.destroy_node()


@pytest.mark.parametrize('requested', [(math.nan, 0.0), (0.0, math.inf), (-math.inf, 0.0)])
def test_identity_check_rejects_a_non_finite_requested_pose(requested):
    model = hazard_spawner_world_model(7, 0.0, 0.0, 'CONE')
    problem = HazardSpawner._identity_problem('fire', model, *requested)
    assert problem is not None and 'not finite' in problem


# --- Sessions, worlds and shutdown --------------------------------------------------

def test_restarted_spawner_does_not_adopt_an_earlier_sessions_models(ros_context, monkeypatch):
    world = FakeWorld(models=_scenery())
    first, world, _ = _spawner(monkeypatch, [('fire', *FIRE_A)], world)
    first.spawn_hazard()
    first.destroy_node()
    assert 'fire_hazard_001' in world.models

    node, world, log = _spawner(monkeypatch, [('box', *BOX_A)], world)
    try:
        node.spawn_hazard()
        assert [r['name'] for r in world.requests] == ['fire_hazard_001']  # nothing new
        assert log == [] and (node.fire_count, node.box_count) == (0, 0)
        assert 'fire_hazard_001' in node.inhibited and 'full relaunch' in node.inhibited
        assert _timer_count(node) == 0
    finally:
        node.destroy_node()


def _reinit_with_world(world_file):
    import rclpy

    rclpy.try_shutdown()
    rclpy.init(args=['--ros-args', '-p', f'world:={world_file}'],
               domain_id=DDS_TEST_DOMAIN_ID)


UNSUPPORTED_WORLD = 'warehouse_c.sdf'


def test_unsupported_world_disables_random_spawning(ros_context, monkeypatch):
    assert UNSUPPORTED_WORLD not in hazard_spawner.SUPPORTED_WORLDS
    _reinit_with_world(UNSUPPORTED_WORLD)
    constructed = []
    areas = []
    monkeypatch.setattr(hazard_spawner, 'GazeboWorldClient', constructed.append)
    monkeypatch.setattr(hazard_spawner, 'SafeSpawnArea', lambda *a, **k: areas.append(a))
    node = HazardSpawner()
    try:
        assert constructed == [], 'no Gazebo client for an unsupported world'
        assert areas == [], 'no spawn area for an unsupported world'
        assert node.world_name is None and UNSUPPORTED_WORLD in node.inhibited
        assert _timer_count(node) == 0
        node.spawn_hazard()
        assert node.fire_count == node.box_count == 0
    finally:
        node.destroy_node()


@pytest.mark.parametrize('world_file, world_name', sorted(hazard_spawner.SUPPORTED_WORLDS.items()))
def test_supported_world_selects_its_gazebo_world_and_spawn_area(
        ros_context, monkeypatch, world_file, world_name):
    assert (world_file, world_name) in [('warehouse_a.sdf', 'warehouse_a'),
                                        ('warehouse_b.sdf', 'warehouse_b')]
    _reinit_with_world(world_file)
    world = FakeWorld()
    areas = _install_schedule(monkeypatch, [])
    _install_world(monkeypatch, world)
    node = HazardSpawner()
    try:
        assert node.world_name == world.world_name == world_name
        assert [(a.world, a.robot_xy) for a in areas] == [(world_file, (-4.0, 0.0))]
        assert node.spawn_area is areas[0]
        assert node.inhibited is None and _timer_count(node) == 1
    finally:
        node.destroy_node()


def test_shutdown_during_an_attempt_publishes_nothing_and_rearms_nothing(
        ros_context, monkeypatch):
    import rclpy

    node, world, log = _spawner(monkeypatch, [('fire', *FIRE_A)])
    try:
        world.on_create = rclpy.shutdown
        node.spawn_hazard()
        assert log == []
        assert _timer_count(node) == 0
    finally:
        node.destroy_node()


def test_real_client_reports_an_absent_world_within_its_deadline(monkeypatch):
    # Real Gazebo Transport, isolated partition, no simulator. The first
    # service lookup in a process waits for discovery to initialise (2.0 s
    # measured); the spawner's client is created >= 30 s before its first use.
    monkeypatch.setenv('GZ_PARTITION', f'r5_1_absent_{time.monotonic_ns()}')
    client = hazard_spawner.GazeboWorldClient('no_such_world')
    started = time.monotonic()
    assert client.service_available('create/blocking') is False
    lookup = time.monotonic() - started
    started = time.monotonic()
    assert client.top_level_models(0.3) is None
    listing = time.monotonic() - started
    started = time.monotonic()
    assert client.create('<sdf version="1.9"/>', 'fire_hazard_001', 0.0, 0.0, 0.3) is None
    create = time.monotonic() - started
    started = time.monotonic()
    assert client.model_state(2, hazard_spawner.ROBOT_STATE_MAX_AGE_S) is None
    state = time.monotonic() - started
    assert lookup < 2.5 and listing < 0.6 and create < 0.6, (lookup, listing, create)
    assert state < 0.5, state


def test_box_spawn_does_not_replace_the_discovery_fire_list(ros_context, monkeypatch):
    # Real spawner and discovery nodes over DDS: a box spawned between two
    # observations of a fire must not change the list discovery matches against.
    from rclpy.executors import SingleThreadedExecutor
    from warehouse_sim.hazard_discovery import HazardDiscovery

    node, _, log = _spawner(monkeypatch, [('fire', *FIRE_A), ('box', *BOX_A)])
    discovery = HazardDiscovery()
    executor = SingleThreadedExecutor()
    try:
        executor.add_node(node)
        executor.add_node(discovery)

        def spin_until(condition):
            deadline = time.monotonic() + TIMEOUT_SEC
            while not condition() and time.monotonic() < deadline:
                executor.spin_once(timeout_sec=0.05)
            return condition()

        assert spin_until(lambda: node.hazard_publisher._publisher.get_subscription_count() > 0)
        node.spawn_hazard()
        assert spin_until(lambda: discovery._hazards == [FIRE_A])
        node.spawn_hazard()
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline:
            executor.spin_once(timeout_sec=0.05)
        assert discovery._hazards == [FIRE_A], 'a box replaced the fire list'
        assert log[-1] == (BOX_TOPIC, [BOX_A])
    finally:
        executor.shutdown()
        discovery.destroy_node()
        node.destroy_node()


def test_late_box_discovery_gets_the_committed_list_and_names_each_box_once(
        ros_context, monkeypatch):
    # Real spawner and box_discovery nodes over DDS. Both boxes are committed
    # before the adapter exists, so only a transient-local /boxes/poses reaches
    # it. Observed surfaces in odom (spawned at (-4, 0), yaw pi/2) name each
    # box by its 1-based spawn order, once.
    from geometry_msgs.msg import PointStamped
    import rclpy
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.parameter import Parameter
    from rclpy.qos import DurabilityPolicy, HistoryPolicy, ReliabilityPolicy
    from std_msgs.msg import String
    from warehouse_sim.box_discovery import BOX_POSES_QOS, BoxDiscovery

    node, _, log = _spawner(monkeypatch, [('box', *BOX_A), ('box', *BOX_B)])
    qos = node.box_publisher._publisher.qos_profile
    assert (qos.history, qos.depth, qos.reliability, qos.durability) == (
        HistoryPolicy.KEEP_LAST, 1, ReliabilityPolicy.RELIABLE, DurabilityPolicy.TRANSIENT_LOCAL)
    assert (qos.history, qos.depth, qos.reliability, qos.durability) == (
        BOX_POSES_QOS.history, BOX_POSES_QOS.depth,
        BOX_POSES_QOS.reliability, BOX_POSES_QOS.durability)
    fire_qos = node.hazard_publisher._publisher.qos_profile
    assert (fire_qos.depth, fire_qos.durability) == (10, DurabilityPolicy.VOLATILE)
    node.spawn_hazard()
    node.spawn_hazard()
    assert log == [(BOX_TOPIC, [BOX_A]), (BOX_TOPIC, [BOX_A, BOX_B])]

    discovery = BoxDiscovery(parameter_overrides=[
        Parameter('robot_spawn_x', value=-4.0), Parameter('robot_spawn_y', value=0.0),
        Parameter('robot_spawn_yaw', value=math.pi / 2)])
    harness = rclpy.create_node('box_discovery_harness')
    surfaces = harness.create_publisher(PointStamped, '/boxes/observed_surface', 10)
    names = []
    harness.create_subscription(String, '/boxes/discovered', lambda m: names.append(m.data), 10)
    executor = SingleThreadedExecutor()
    try:
        for each in (node, discovery, harness):
            executor.add_node(each)

        def spin_until(condition, timeout=TIMEOUT_SEC):
            deadline = time.monotonic() + timeout
            while not condition() and time.monotonic() < deadline:
                executor.spin_once(timeout_sec=0.05)
            return condition()

        assert spin_until(lambda: discovery.boxes == [BOX_A, BOX_B]), 'late joiner got no list'
        assert spin_until(lambda: surfaces.get_subscription_count() > 0
                          and harness.count_publishers('/boxes/discovered') > 0)

        def observe(world_x, world_y, frame='odom'):
            # World -> odom for a robot spawned at (-4, 0) facing +y, 0.3 m west of
            # the centre, as a face return would be. Ignoring the yaw would miss.
            msg = PointStamped()
            msg.header.frame_id = frame
            msg.point.x, msg.point.y = world_y, -(world_x + 4.0) + 0.3
            surfaces.publish(msg)

        observe(*BOX_B, frame='base_link')  # not odom: ignored
        for _ in range(3):
            observe(*BOX_B)
        assert spin_until(lambda: names == ['box_hazard_002'])
        observe(*BOX_A)
        observe(*BOX_B)
        assert spin_until(lambda: len(names) == 2)
        spin_until(lambda: len(names) > 2, timeout=0.5)
        assert names == ['box_hazard_002', 'box_hazard_001']
    finally:
        executor.shutdown()
        harness.destroy_node()
        discovery.destroy_node()
        node.destroy_node()


# --- Current robot clearance (pre-submit /state veto) ---------------------------

MOVED = (2.5, 0.0)  # the robot's current world pose, in the aisle beside rack_1
NEAR_MOVED = (2.5, 0.8)  # free floor 0.8 m from the moved robot, 6.6 m from the start
CLEAR_OF_MOVED = (2.5, 1.2)  # free floor 1.2 m from the moved robot


def _unchanged(node, world, log, requests=0):
    """Assert a skipped round left no transaction, name or publisher state behind."""
    assert len(world.requests) == requests and log == []
    assert node.pending is None and node.inhibited is None
    assert node.owned_names == set()
    assert (node.fire_count, node.box_count) == (0, 0)
    assert node.fire_hazards == node.box_hazards == []
    assert _timer_count(node) == 1  # the normal schedule tries again later


@pytest.mark.parametrize('kind', ['fire', 'box'])
def test_hazard_near_the_moved_robot_skips_the_round_and_keeps_its_name(
        ros_context, monkeypatch, kind):
    spawns = [(kind, *NEAR_MOVED), (kind, *CLEAR_OF_MOVED)]
    node, world, log = _spawner(monkeypatch, spawns, FakeWorld(models=_scenery()))
    try:
        world.robot = world.robot._replace(x=MOVED[0], y=MOVED[1], yaw=1.2)
        node.spawn_hazard()
        _unchanged(node, world, log)
        assert world.state_queries == [(ROBOT_ENTITY, hazard_spawner.ROBOT_STATE_MAX_AGE_S)]
        node.spawn_hazard()  # same moved robot, a point 1.2 m away
        name = f'{kind}_hazard_001'
        topic = FIRE_TOPIC if kind == 'fire' else BOX_TOPIC
        assert [(r['name'], r['x'], r['y']) for r in world.requests] == [
            (name, *CLEAR_OF_MOVED)]
        assert log == [(topic, [CLEAR_OF_MOVED])] and node.owned_names == {name}
        assert len(world.state_queries) == 2
    finally:
        node.destroy_node()


def test_exactly_the_clearance_from_the_moved_robot_is_allowed(ros_context, monkeypatch):
    node, world, log = _spawner(monkeypatch, [('box', MOVED[0], MOVED[1] + 1.0)])
    try:
        world.robot = world.robot._replace(x=MOVED[0], y=MOVED[1])
        node.spawn_hazard()
        assert log == [(BOX_TOPIC, [(MOVED[0], MOVED[1] + 1.0)])]
    finally:
        node.destroy_node()


def test_custom_start_and_yaw_use_the_robot_world_pose(ros_context, monkeypatch):
    import rclpy
    from warehouse_sim.safe_spawn import SafeSpawnArea

    start, moved, yaw = (-1.0, -2.0), (0.5, 2.0), -2.3
    rclpy.try_shutdown()
    rclpy.init(args=['--ros-args', '-p', f'robot_spawn_x:={start[0]}',
                     '-p', f'robot_spawn_y:={start[1]}'], domain_id=DDS_TEST_DOMAIN_ID)
    near_robot, near_start = (0.5, 2.6), (-1.0, -2.6)
    node, world, log = _spawner(monkeypatch, [('fire', *near_robot), ('box', *near_start)])
    try:
        assert node.spawn_area.robot_xy == start
        world.robot = world.robot._replace(x=moved[0], y=moved[1], yaw=yaw)
        node.spawn_hazard()
        _unchanged(node, world, log)
        # The robot is 4.6 m away, so only the start exclusion (SafeSpawnArea,
        # unchanged and here scripted) could refuse this point.
        node.spawn_hazard()
        assert log == [(BOX_TOPIC, [near_start])]
    finally:
        node.destroy_node()
    area = SafeSpawnArea('warehouse_a.sdf', robot_xy=start)
    assert area.blocked_by(*near_start, half_size=BOX_HALF_SIZE) == 'robot start'
    assert area.blocked_by(*near_robot, half_size=FIRE_HALF_SIZE) is None


@pytest.mark.parametrize('fault, reason', [
    ('no_reply', 'no reply from /world/warehouse_a/state'),
    ('absent', "'warehouse_robot' is not in the world"),
    ('wrong_entity', 'not the top-level model'),
    ('wrong_name', 'not the top-level model'),
    ('not_a_model', 'not the top-level model'),
    ('nan_pose', 'is not valid'),
    ('zero_time', 'simulation time 0 ns is not valid'),
    ('paused', 'the world is paused'),
    ('stale', 'robot state took'),
])
@pytest.mark.parametrize('kind', ['fire', 'box'])
def test_unconfirmed_robot_state_skips_the_round(ros_context, monkeypatch, kind, fault, reason):
    # The hazard is 6.6 m from the start: only the current robot state is in doubt.
    node, world, log = _spawner(monkeypatch, [(kind, *NEAR_MOVED), (kind, *NEAR_MOVED)])
    healthy = world.robot._replace(x=-4.0, y=-3.0)
    world.robot = {
        'no_reply': None,
        'absent': healthy,
        'wrong_entity': healthy._replace(entity_id=ROBOT_ENTITY + 40),
        'wrong_name': healthy._replace(name='fire_hazard_001'),
        'not_a_model': healthy._replace(is_model=False),
        'nan_pose': healthy._replace(x=math.nan),
        'zero_time': healthy._replace(sim_ns=0),
        'paused': healthy._replace(paused=True),
        'stale': healthy,
    }[fault]
    if fault == 'absent':
        del world.models['warehouse_robot']
    if fault == 'stale':
        world.state_delay_s = hazard_spawner.ROBOT_STATE_MAX_AGE_S + 0.05
    warnings = []
    logger = node.get_logger()
    monkeypatch.setattr(node, 'get_logger', lambda: _Recorder(logger, warnings))
    try:
        node.spawn_hazard()
        _unchanged(node, world, log)
        assert any(reason in w and 'skipping this round' in w for w in warnings), warnings
        # A later round with a confirmed, distant robot creates the same name.
        world.models.setdefault('warehouse_robot', hazard_spawner_world_model(
            ROBOT_ENTITY, 0.0, 0.0, 'BOX'))
        world.robot, world.state_delay_s = healthy, 0.0
        node.spawn_hazard()
        assert [r['name'] for r in world.requests] == [f'{kind}_hazard_001']
        assert log == [(FIRE_TOPIC if kind == 'fire' else BOX_TOPIC, [NEAR_MOVED])]
    finally:
        node.destroy_node()


class _Recorder:
    """Logger wrapper that keeps warning texts."""

    def __init__(self, logger, warnings):
        self._logger, self._warnings = logger, warnings

    def warning(self, text, **kwargs):
        self._warnings.append(text)
        return self._logger.warning(text, **kwargs)

    def __getattr__(self, name):
        return getattr(self._logger, name)


def test_budget_spent_on_the_robot_state_is_not_submitted(ros_context, monkeypatch):
    # A fresh state that leaves less than MIN_SUBMIT_BUDGET_S of the attempt
    # budget must not lead to a create.
    clock = [1000.0]
    fake_time = type('FakeTime', (), {'monotonic': staticmethod(lambda: clock[0]),
                                      'sleep': staticmethod(lambda s: None)})
    node, world, log = _spawner(monkeypatch, [('fire', *FIRE_A)])
    monkeypatch.setattr(hazard_spawner, 'time', fake_time)
    try:
        listing, state = world.top_level_models, world.model_state

        def slow_listing(timeout_s):
            clock[0] += hazard_spawner.ATTEMPT_BUDGET_S - hazard_spawner.MIN_SUBMIT_BUDGET_S - 0.1
            return listing(timeout_s)

        def slow_state(entity_id, timeout_s):
            clock[0] += 0.2  # fresh (within 0.25 s), but the budget is now 0.9 s
            return state(entity_id, timeout_s)
        world.top_level_models, world.model_state = slow_listing, slow_state
        node.spawn_hazard()
        _unchanged(node, world, log)
        assert len(world.state_queries) == 1
    finally:
        node.destroy_node()


def test_launch_forwards_the_typed_start_to_the_spawner_and_both_adapters():
    import importlib.util
    from pathlib import Path

    from launch import LaunchContext
    from launch_ros.actions import Node as LaunchNode
    from launch_ros.utilities import evaluate_parameters

    path = Path(__file__).parents[1] / 'launch' / 'warehouse_robot.launch.py'
    spec = importlib.util.spec_from_file_location('warehouse_robot_launch', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    description = module.generate_launch_description()
    context = LaunchContext()
    for entity in description.entities:
        if type(entity).__name__ == 'DeclareLaunchArgument':
            context.launch_configurations[entity.name] = ''.join(
                s.perform(context) for s in entity.default_value)
    context.launch_configurations.update(x='1.5', y='-2', yaw='0.7')
    names = ('hazard_spawner', 'hazard_discovery', 'box_discovery')
    parameters = {e.node_executable: evaluate_parameters(context, e._Node__parameters)[0]
                  for e in description.entities
                  if isinstance(e, LaunchNode) and e.node_executable in names}
    assert parameters['hazard_spawner'] == {
        'world': 'warehouse_a.sdf', 'robot_spawn_x': 1.5, 'robot_spawn_y': -2.0}
    for adapter in ('hazard_discovery', 'box_discovery'):
        assert {k: parameters[adapter][k] for k in (
            'robot_spawn_x', 'robot_spawn_y', 'robot_spawn_yaw')} == {
            'robot_spawn_x': 1.5, 'robot_spawn_y': -2.0, 'robot_spawn_yaw': 0.7}
