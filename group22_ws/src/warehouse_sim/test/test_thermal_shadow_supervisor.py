"""Real ROS 2 tests of the thermal shadow supervisor: interface, graph, QoS and DDS delivery."""
import importlib.util
import json
import math
from pathlib import Path
import time

import pytest
from ros_stand_ins import any_stand_ins_installed

if any_stand_ins_installed():
    # Needs rclpy and generated messages, which have no stand-ins; strict mode never skips.
    pytest.skip('requires a built and sourced ROS 2 workspace', allow_module_level=True)

from hazard_awareness import Evidence, Mode, Recommendation  # noqa: E402,I100
from hazard_interfaces.msg import ThermalFrameObservation as ThermalFrameObservationMsg  # noqa: E402,E501
from hazard_interfaces.msg import ThermalHazardAdvisory, ThermalRayFrame  # noqa: E402
from nav_msgs.msg import Odometry  # noqa: E402
import rclpy  # noqa: E402
from rclpy.executors import SingleThreadedExecutor  # noqa: E402
from rclpy.node import Node  # noqa: E402
from rclpy.parameter import Parameter  # noqa: E402
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy  # noqa: E402
from rclpy.serialization import deserialize_message, serialize_message  # noqa: E402
from rosgraph_msgs.msg import Clock  # noqa: E402
from warehouse_sim import thermal_shadow_coordinator as coordinator  # noqa: E402
from warehouse_sim.thermal_shadow_supervisor import (  # noqa: E402
    advisory_message,
    ADVISORY_QOS_DEPTH,
    ThermalShadowSupervisor,
)

DOMAIN_ID = 77
WAIT_SEC = 5.0
MS = 1_000_000
CENTRED = (155, 100, 10, 40)
MSG_DIR = Path(__file__).resolve().parents[2] / 'hazard_interfaces' / 'msg'
RELIABLE = QoSProfile(reliability=ReliabilityPolicy.RELIABLE,
                      durability=DurabilityPolicy.VOLATILE,
                      history=HistoryPolicy.KEEP_LAST, depth=50)


def _msg_fields(name):
    fields, constants = {}, {}
    for line in (MSG_DIR / f'{name}.msg').read_text().splitlines():
        line = line.split('#', 1)[0].strip()
        if not line:
            continue
        field_type, rest = line.split(None, 1)
        if '=' in rest:
            key, value = rest.split('=', 1)
            constants[key.strip()] = value.strip().strip('"')
        else:
            fields[rest] = field_type
    return fields, constants


# --- Generated interface -------------------------------------------------------------------

def test_generated_advisory_matches_the_msg_file_and_has_type_support():
    from rclpy.type_support import check_for_type_support
    check_for_type_support(ThermalHazardAdvisory)
    fields, _ = _msg_fields('ThermalHazardAdvisory')
    generated = ThermalHazardAdvisory.get_fields_and_field_types()
    assert list(generated) == list(fields)
    spelled = {'int64': 'int64', 'uint64': 'uint64', 'uint32': 'uint32', 'uint8': 'uint8',
               'bool': 'boolean', 'string': 'string', 'string[]': 'sequence<string>',
               'std_msgs/Header': 'std_msgs/Header'}
    assert generated == {name: spelled[t] for name, t in fields.items()}


def test_wire_constants_are_exactly_the_policy_and_coordinator_values():
    _, constants = _msg_fields('ThermalHazardAdvisory')
    for prefix, enum in (('MODE_', Mode), ('EVIDENCE_', Evidence),
                         ('RECOMMENDATION_', Recommendation)):
        wire = {k[len(prefix):]: v for k, v in constants.items() if k.startswith(prefix)}
        assert wire == {member.name: member.value for member in enum}
        for name, value in wire.items():
            assert getattr(ThermalHazardAdvisory, prefix + name) == value
    kinds = {k: int(v) for k, v in constants.items() if k.startswith('EVENT_')}
    assert kinds == {'EVENT_SESSION_START': coordinator.SESSION_START,
                     'EVENT_FINALIZED': coordinator.FINALIZED,
                     'EVENT_TICK': coordinator.TICK,
                     'EVENT_PROVISIONAL': coordinator.PROVISIONAL}


def test_zero_times_survive_mapping_and_serialization_with_presence_flags():
    from hazard_awareness import Decision, Reason
    decision = Decision(Mode.MOTION_DIRECTION, 0, 0, Evidence.FRESH_POSITIVE,
                        Recommendation.MONITOR, (Reason.OFF_AXIS,), 0, 300 * MS, False)
    event = coordinator.AdvisoryEvent(coordinator.FINALIZED, 1, 7, 6, (decision,), 0,
                                      'matched', None, None)
    msg = deserialize_message(serialize_message(advisory_message(event, decision, 0)),
                              ThermalHazardAdvisory)
    assert (msg.has_source_time, msg.source_time_ns, msg.has_frame_time, msg.frame_time_ns) == (
        True, 0, True, 0)
    assert (msg.has_region_index, msg.region_index, msg.has_expiry, msg.expires_at_ns) == (
        True, 0, True, 300 * MS)
    assert (msg.has_acquisition_motion_time, msg.has_decision_motion_time) == (False, False)
    assert list(msg.reasons) == ['off_axis'] and msg.mode == 'motion_direction'
    assert (msg.session, msg.event_sequence, msg.previous_published_sequence,
            msg.event_message_count) == (1, 7, 6, 1)
    none = Decision(Mode.DETECTION, 5, None, Evidence.NONE, Recommendation.NO_REQUEST,
                    (Reason.NO_EVIDENCE,))
    msg = advisory_message(coordinator.AdvisoryEvent(coordinator.TICK, 1, 1, 0, (none,)),
                           none, 5)
    assert (msg.has_source_time, msg.has_expiry, msg.has_region_index, msg.has_frame_time) == (
        False, False, False, False)


# --- Real node over DDS --------------------------------------------------------------------

@pytest.fixture
def ros(monkeypatch):
    monkeypatch.setenv('ROS_AUTOMATIC_DISCOVERY_RANGE', 'LOCALHOST')
    rclpy.init(domain_id=DOMAIN_ID)
    try:
        yield
    finally:
        rclpy.try_shutdown()


def _stamp(msg, ns):
    msg.sec, msg.nanosec = divmod(ns, 1_000_000_000)


def observation(ns, *boxes):
    msg = ThermalFrameObservationMsg()
    _stamp(msg.header.stamp, ns)
    msg.header.frame_id = 'thermal_link'
    msg.image_width, msg.image_height = 320, 240
    msg.threshold, msg.min_area_px, msg.connectivity = 155, 1, 8
    from hazard_interfaces.msg import ThermalRegion
    for x, y, w, h in boxes:
        msg.regions.append(ThermalRegion(
            bbox_x=x, bbox_y=y, bbox_width=w, bbox_height=h, centroid_x=x + (w - 1) / 2,
            centroid_y=y + (h - 1) / 2, area_px=w * h, mean_intensity=200.0, max_intensity=200,
            touches_image_boundary=x == 0 or y == 0 or x + w == 320 or y + h == 240))
    msg.hot_pixel_count = sum(r.area_px for r in msg.regions)
    return msg


def ray_frame(obs, bearing_deg=0.0):
    from hazard_interfaces.msg import ThermalRegionRay
    msg = ThermalRayFrame()
    msg.header.stamp = obs.header.stamp
    msg.header.frame_id, msg.source_frame_id = 'base_link', 'thermal_link'
    msg.image_width, msg.image_height = obs.image_width, obs.image_height
    a = math.radians(bearing_deg)
    for i, r in enumerate(obs.regions):
        ray = ThermalRegionRay(region_index=i, centroid_x=r.centroid_x, centroid_y=r.centroid_y,
                               touches_image_boundary=r.touches_image_boundary)
        ray.origin.x, ray.origin.y, ray.origin.z = 0.185, -0.04, 0.13
        ray.direction.x, ray.direction.y = math.cos(a), math.sin(a)
        msg.rays.append(ray)
    return msg


def odometry(ns, v=0.3):
    msg = Odometry()
    _stamp(msg.header.stamp, ns)
    msg.header.frame_id, msg.child_frame_id = 'odom', 'base_link'
    msg.pose.pose.position.x = v * ns / 1e9
    msg.pose.pose.orientation.w = 1.0
    msg.twist.twist.linear.x = v
    return msg


class Rig:
    """The supervisor plus a harness node that publishes its inputs and the clock."""

    def __init__(self, **parameters):
        overrides = [Parameter('use_sim_time', value=True)]
        overrides += [Parameter(k, value=v) for k, v in parameters.items()]
        self.node = ThermalShadowSupervisor(parameter_overrides=overrides)
        self.harness = Node('r62_test_harness')
        self.received = []
        self.subscription = self.harness.create_subscription(
            ThermalHazardAdvisory, '/hazard_awareness/advisory', self.received.append, RELIABLE)
        self.obs = self.harness.create_publisher(ThermalFrameObservationMsg,
                                                 '/thermal/observations', RELIABLE)
        self.rays = self.harness.create_publisher(ThermalRayFrame, '/thermal/rays', RELIABLE)
        self.odom = self.harness.create_publisher(Odometry, '/odom', RELIABLE)
        self.clock = self.harness.create_publisher(Clock, '/clock', 10)
        self.executor = SingleThreadedExecutor()
        self.executor.add_node(self.node)
        self.executor.add_node(self.harness)
        assert self.spin_until(lambda: (
            self.obs.get_subscription_count() > 0 and self.rays.get_subscription_count() > 0
            and self.odom.get_subscription_count() > 0 and self.clock.get_subscription_count() > 0
            and self.node.publisher.get_subscription_count() > 0)), 'endpoints did not match'

    def spin_until(self, condition, timeout=WAIT_SEC):
        deadline = time.monotonic() + timeout
        while not condition():
            if time.monotonic() >= deadline:
                return False
            self.executor.spin_once(timeout_sec=0.01)
        return True

    def set_clock(self, ns):
        msg = Clock()
        _stamp(msg.clock, ns)
        self.clock.publish(msg)
        assert self.spin_until(lambda: self.node._clock_seen
                               and self.node.get_clock().now().nanoseconds == ns), 'no clock'

    def send(self, publisher, msg, kind=None, count=3):
        before = len(self.received)
        publisher.publish(msg)
        if kind is None:
            self.spin_until(lambda: False, timeout=0.2)
            return self.received[before:]
        assert self.spin_until(lambda: len([m for m in self.received[before:]
                                            if m.event_kind == kind]) >= count), 'no advisory'
        return [m for m in self.received[before:] if m.event_kind == kind]

    def close(self):
        self.executor.shutdown()
        self.node.destroy_node()
        self.harness.destroy_node()


@pytest.fixture
def rig(ros):
    rigs = []

    def make(**parameters):
        rigs.append(Rig(**parameters))
        return rigs[-1]

    yield make
    for r in rigs:
        r.close()


def test_graph_endpoints_qos_and_no_motion_authority(rig):
    r = rig()
    node_name, namespace = 'thermal_shadow_supervisor', '/'
    assert r.spin_until(lambda: any(
        t == '/hazard_awareness/advisory' for t, _ in
        r.harness.get_publisher_names_and_types_by_node(node_name, namespace)))
    publishers = {t for t, _ in r.harness.get_publisher_names_and_types_by_node(
        node_name, namespace)}
    subscriptions = {t for t, _ in r.harness.get_subscriber_names_and_types_by_node(
        node_name, namespace)}
    assert publishers == {'/hazard_awareness/advisory', '/rosout', '/parameter_events'}
    assert subscriptions == {'/thermal/observations', '/thermal/rays', '/odom', '/clock'}
    # No service or action clients: no simulator, motion-control or navigation calls.
    assert r.harness.get_client_names_and_types_by_node(node_name, namespace) == []
    assert list(r.node.clients) == []
    (info,) = r.harness.get_publishers_info_by_topic('/hazard_awareness/advisory')
    assert info.qos_profile.reliability == ReliabilityPolicy.RELIABLE
    assert info.qos_profile.durability == DurabilityPolicy.VOLATILE
    assert r.node.publisher.qos_profile.depth == ADVISORY_QOS_DEPTH
    for topic in ('/thermal/observations', '/thermal/rays', '/odom'):
        (sub,) = [i for i in r.harness.get_subscriptions_info_by_topic(topic)
                  if i.node_name == node_name]
        assert sub.qos_profile.reliability == ReliabilityPolicy.RELIABLE


def test_zero_stamped_frame_is_finalized_once_for_three_grouped_modes(rig):
    r = rig()
    r.set_clock(0)
    assert r.spin_until(lambda: len(r.received) >= 3)
    start = r.received[:3]
    assert {m.event_kind for m in start} == {ThermalHazardAdvisory.EVENT_SESSION_START}
    o = observation(0, CENTRED)
    r.obs.publish(o)
    finalized = r.send(r.rays, ray_frame(o), ThermalHazardAdvisory.EVENT_FINALIZED)
    assert [m.mode for m in finalized] == ['detection', 'motion', 'motion_direction']
    assert len({(m.session, m.event_sequence, m.decision_time_ns) for m in finalized}) == 1
    for m in finalized:
        assert (m.has_source_time, m.source_time_ns, m.has_frame_time, m.frame_time_ns) == (
            True, 0, True, 0)
        assert m.join_outcome == 'matched' and m.event_message_count == 3
        assert m.evidence == 'fresh_positive' and m.has_expiry
    assert finalized[0].previous_published_sequence == start[0].event_sequence


def test_onset_and_renewed_expiry_reach_a_separate_subscriber(rig):
    r = rig()
    r.set_clock(0)
    finalized = []
    for t in range(0, 251, 50):
        r.set_clock(t * MS)
        r.send(r.odom, odometry(t * MS))
        if t in (100, 200):
            o = observation(t * MS, CENTRED)
            r.obs.publish(o)
            finalized += r.send(r.rays, ray_frame(o), ThermalHazardAdvisory.EVENT_FINALIZED)
    onsets = [m for m in finalized if m.episode_onset]
    assert sorted(m.mode for m in onsets) == ['detection', 'motion', 'motion_direction']
    assert {m.frame_time_ns for m in onsets} == {200 * MS}
    ticks = [m for m in r.received if m.event_kind == ThermalHazardAdvisory.EVENT_TICK
             and m.mode == 'motion' and m.decision_time_ns == 250 * MS]
    assert ticks and ticks[-1].recommendation == 'request_reassessment'
    assert ticks[-1].expires_at_ns == 325 * MS + 1  # renewed by the 250 ms odometry
    assert ticks[-1].decision_motion_time_ns == 250 * MS


def test_backward_clock_publishes_a_new_session(rig):
    r = rig()
    r.set_clock(5_000 * MS)
    assert r.spin_until(lambda: len(r.received) >= 3)
    before = len(r.received)
    r.set_clock(1_000 * MS)
    assert r.spin_until(lambda: len(r.received) >= before + 3)
    new = r.received[before:before + 3]
    assert {(m.event_kind, m.session, m.evidence) for m in new} == {
        (ThermalHazardAdvisory.EVENT_SESSION_START, 2, 'none')}


def test_trace_file_replays_and_records_publication_times(rig, tmp_path):
    path = tmp_path / 'trace.jsonl'
    r = rig(trace_path=str(path))
    r.set_clock(0)
    for t in (0, 50, 100):
        r.set_clock(t * MS)
        r.send(r.odom, odometry(t * MS))
        o = observation(t * MS, CENTRED)
        r.obs.publish(o)
        r.send(r.rays, ray_frame(o), ThermalHazardAdvisory.EVENT_FINALIZED)
    r.node.destroy_node()
    records = [json.loads(line) for line in path.read_text().splitlines()]
    assert coordinator.replay_trace(records) == []
    meta = records[0]
    assert meta['t'] == 'meta' and meta['policy']['current_motion_freshness_ns'] == 75 * MS
    assert meta['policy']['motion_alignment_ns'] == 50 * MS
    assert meta['node'] == {'housekeeping_period_sec': 0.02, 'use_sim_time': True,
                            'advisory_topic': '/hazard_awareness/advisory',
                            'advisory_qos_depth': 30, 'input_qos_depth': 20}
    published = {rec['seq'] for rec in records if rec.get('t') == 'event' and rec['published']}
    assert published == {rec['seq'] for rec in records if rec.get('t') == 'pub'}
    with pytest.raises(FileExistsError):
        ThermalShadowSupervisor(parameter_overrides=[Parameter('trace_path', value=str(path))])


def test_relative_trace_path_is_refused(ros):
    with pytest.raises(ValueError, match='absolute'):
        ThermalShadowSupervisor(parameter_overrides=[Parameter('trace_path', value='t.jsonl')])


# --- Launch ----------------------------------------------------------------------------------

@pytest.mark.parametrize('value, started', [(None, False), ('false', False), ('true', True)])
def test_launch_starts_the_supervisor_only_on_opt_in(value, started):
    from launch import LaunchContext
    from launch_ros.actions import Node as LaunchNode
    path = Path(__file__).parents[1] / 'launch' / 'warehouse_robot.launch.py'
    spec = importlib.util.spec_from_file_location('warehouse_robot_launch', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    description = module.generate_launch_description()
    context = LaunchContext()
    for entity in description.entities:
        if type(entity).__name__ == 'DeclareLaunchArgument':
            context.launch_configurations[entity.name] = (
                value if entity.name == 'thermal_shadow_supervisor' and value is not None
                else ''.join(s.perform(context) for s in entity.default_value))
    nodes = [e for e in description.entities if isinstance(e, LaunchNode)
             and e.node_executable == 'thermal_shadow_supervisor']
    assert len(nodes) == 1
    condition = nodes[0].condition
    assert (condition is None or condition.evaluate(context)) is started


def test_clock_rewind_is_seen_even_if_next_policy_time_has_caught_up(rig):
    r = rig()
    r.set_clock(100 * MS)
    r.node._on_housekeeping()
    previous = r.node.coordinator.session.number
    r.set_clock(10 * MS)
    r.set_clock(120 * MS)
    r.node._on_housekeeping()
    assert r.node.coordinator.session.number > previous
