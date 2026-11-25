import json
import math
import os
import time

from hazard_interfaces.msg import ThermalFrameObservation as ThermalFrameObservationMsg
from hazard_interfaces.msg import ThermalHazardAdvisory, ThermalRayFrame
from nav_msgs.msg import Odometry
from rcl_interfaces.msg import ParameterDescriptor
import rclpy
from rclpy.clock import Clock, ClockChange, ClockType, JumpThreshold
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from rosgraph_msgs.msg import Clock as ClockMsg
from warehouse_sim.thermal_observation_ros import NS_PER_SECOND
from warehouse_sim.thermal_shadow_coordinator import (
    CoordinatorSettings,
    ShadowCoordinator,
)

# Shadow supervisor (R6.2): runs the three hazard_awareness comparison policies
# (DETECTION, MOTION, MOTION_DIRECTION) on the live thermal observations, the
# calibrated rays and measured wheel odometry, and publishes their advice. It
# has NO motion authority: it publishes only advisories, subscribes only to its
# three sensor inputs and the clock, and creates no service or action clients.
# Join, odometry, session and publication rules: thermal_shadow_coordinator.py.
#
# - Inputs: thermal/observations, thermal/rays, odom (all relative, so they can
#   be remapped) and the ROS clock. Never /cmd_vel, images, RGB detections,
#   discovery outputs, simulator state, hazard poses, maps or navigation.
# - Output: hazard_awareness/advisory (ThermalHazardAdvisory), reliable,
#   volatile, keep last ADVISORY_QOS_DEPTH: no latching of old advice.
# - One single-threaded executor serializes every callback. Each callback (and
#   each steady housekeeping tick) reads the ROS time once; that is the decision
#   time of everything it produces.
# - Clock: with use_sim_time, the ROS time counts as unavailable until a /clock
#   message has been received (a received time of zero is valid). A backward
#   ROS time starts a new session; a clock-source change does too.
# - Liveness: while ROS time advances, a heartbeat TICK is published at least
#   every heartbeat_period_sec of steady time. A frozen clock produces nothing
#   (no manufactured time); a throttled warning reports it. A consumer that
#   sees no advisory for longer than about twice that period while /clock
#   advances has lost the supervisor; if /clock is frozen too, simulation time
#   has stalled.
# - Trace: opt-in JSON Lines at trace_path (absolute, must not exist), buffered,
#   flushed every 2 s and at shutdown. It records every input with its outcome,
#   every event (published or not) with its policy inputs and decisions, and the
#   ROS time right after each publication. replay_trace() re-runs it.

ADVISORY_TOPIC = 'hazard_awareness/advisory'
ADVISORY_QOS_DEPTH = 30  # ten events of three modes
INPUT_QOS_DEPTH = 20
LOG_INTERVAL_SEC = 5.0
STALL_WARNING_SEC = 2.0
TRACE_FLUSH_SEC = 2.0


def advisory_message(event, decision, header_ns: int) -> ThermalHazardAdvisory:
    """Build the wire message for one mode's decision in an event."""
    msg = ThermalHazardAdvisory()
    msg.header.stamp.sec, msg.header.stamp.nanosec = divmod(header_ns, NS_PER_SECOND)
    msg.event_kind = event.kind
    msg.session = event.session
    msg.event_sequence = event.sequence
    msg.previous_published_sequence = event.previous_published
    msg.event_message_count = len(event.decisions)
    msg.mode = decision.mode.value
    msg.decision_time_ns = decision.decision_time_ns
    msg.has_source_time = decision.source_time_ns is not None
    msg.source_time_ns = decision.source_time_ns or 0
    msg.has_expiry = decision.expires_at_ns is not None
    msg.expires_at_ns = decision.expires_at_ns or 0
    msg.evidence = decision.evidence.value
    msg.recommendation = decision.recommendation.value
    msg.reasons = [reason.value for reason in decision.reasons]
    msg.episode_onset = decision.episode_onset
    msg.has_region_index = decision.region_index is not None
    msg.region_index = decision.region_index or 0
    msg.has_frame_time = event.frame_time_ns is not None
    msg.frame_time_ns = event.frame_time_ns or 0
    msg.join_outcome = event.join_outcome
    acq, dec = event.acquisition_motion, event.decision_motion
    msg.has_acquisition_motion_time = acq is not None
    msg.acquisition_motion_time_ns = acq.stamp_ns if acq is not None else 0
    msg.has_decision_motion_time = dec is not None
    msg.decision_motion_time_ns = dec.stamp_ns if dec is not None else 0
    return msg


class ThermalShadowSupervisor(Node):

    def __init__(self, **node_kwargs):
        super().__init__('thermal_shadow_supervisor', **node_kwargs)
        settings = CoordinatorSettings(
            camera_frame=self._parameter('camera_frame', 'thermal_link'),
            ray_frame=self._parameter('ray_frame', 'base_link'),
            odom_frame=self._parameter('odom_frame', 'odom'),
            base_frame=self._parameter('base_frame', 'base_link'),
            join_timeout_sec=self._parameter('join_timeout_sec', 0.1),
            preview_after_sec=self._parameter('preview_after_sec', 0.05),
            max_pending_observations=self._parameter('max_pending_observations', 4),
            max_early_rays=self._parameter('max_early_rays', 8),
            heartbeat_period_sec=self._parameter('heartbeat_period_sec', 0.5),
        )
        period = self._parameter('housekeeping_period_sec', 0.02)
        if type(period) is not float or not 0.0 < period <= settings.join_timeout_sec:
            raise ValueError('housekeeping_period_sec must be a positive float no larger '
                             'than join_timeout_sec')
        trace_path = self._parameter('trace_path', '')
        self._trace_file = None
        if trace_path:
            if not os.path.isabs(trace_path):
                raise ValueError(f'trace_path must be absolute, not {trace_path!r}')
            self._trace_file = open(trace_path, 'x', encoding='utf-8', buffering=1 << 16)
        self._last_flush = time.monotonic()
        self.coordinator = ShadowCoordinator(
            settings, trace=self._write_trace if self._trace_file else None)

        self._use_sim_time = self.get_parameter('use_sim_time').value
        self._clock_seen = not self._use_sim_time
        self._last_logged = {}

        self.publisher = self.create_publisher(
            ThermalHazardAdvisory, ADVISORY_TOPIC,
            QoSProfile(reliability=ReliabilityPolicy.RELIABLE,
                       durability=DurabilityPolicy.VOLATILE,
                       history=HistoryPolicy.KEEP_LAST, depth=ADVISORY_QOS_DEPTH))
        reliable = QoSProfile(reliability=ReliabilityPolicy.RELIABLE,
                              durability=DurabilityPolicy.VOLATILE,
                              history=HistoryPolicy.KEEP_LAST, depth=INPUT_QOS_DEPTH)
        self.create_subscription(ThermalFrameObservationMsg, 'thermal/observations',
                                 self._on_observation, reliable)
        self.create_subscription(ThermalRayFrame, 'thermal/rays', self._on_rays, reliable)
        self.create_subscription(Odometry, 'odom', self._on_odometry, reliable)
        self._clock_reset_pending = False
        # Only to know that simulation time has started; the ROS clock itself
        # is read through get_clock().
        self.create_subscription(
            ClockMsg, '/clock', self._on_clock,
            QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, depth=1))
        self._jump_handle = self.get_clock().create_jump_callback(
            JumpThreshold(min_forward=None, min_backward=Duration(nanoseconds=-1),
                          on_clock_change=True),
            post_callback=self._on_clock_jump)
        self.create_timer(period, self._on_housekeeping,
                          clock=Clock(clock_type=ClockType.STEADY_TIME))
        self.get_logger().info(
            f'Thermal shadow supervisor started (advisory only): join {settings.join_timeout_sec}'
            f' s, preview after {settings.preview_after_sec} s, trace '
            f'{trace_path or "off"}')

    def _parameter(self, name, default):
        return self.declare_parameter(
            name, default, ParameterDescriptor(read_only=True)).value

    # --- Callbacks (serialized by the single-threaded executor) ----------------------------

    def _now(self):
        if self._clock_reset_pending:
            self.coordinator.on_clock_change(None, time.monotonic())
            self._clock_reset_pending = False
        if not self._clock_seen:
            return None
        return self.get_clock().now().nanoseconds

    def _on_clock(self, msg):
        clock = self.get_clock()
        if clock.ros_time_is_active and (clock.now().nanoseconds != 0 or
                                         (msg.clock.sec == 0 and msg.clock.nanosec == 0)):
            self._clock_seen = True

    def _on_observation(self, msg):
        self._publish(self.coordinator.on_observation(msg, self._now(), time.monotonic()))

    def _on_rays(self, msg):
        self._publish(self.coordinator.on_rays(msg, self._now(), time.monotonic()))

    def _on_odometry(self, msg):
        self._publish(self.coordinator.on_odometry(msg, self._now(), time.monotonic()))

    def _on_clock_jump(self, jump):
        # Do not read the ROS clock or publish from inside its jump callback.
        self._clock_reset_pending = True
        if jump.clock_change == ClockChange.ROS_TIME_ACTIVATED:
            self._clock_seen = False
        elif jump.clock_change == ClockChange.ROS_TIME_DEACTIVATED:
            self._clock_seen = True

    def _on_housekeeping(self):
        steady = time.monotonic()
        self._publish(self.coordinator.on_housekeeping(self._now(), steady))
        advanced = self.coordinator.last_clock_advance_steady
        if self._clock_seen and advanced is not None and steady - advanced >= STALL_WARNING_SEC:
            self._warn('clock', f'ROS time has not advanced for {steady - advanced:.1f} s; '
                                'policy ages are frozen until it does')
        seen = self.coordinator.last_input_steady.get('observation')
        if seen is not None and steady - seen >= STALL_WARNING_SEC:
            self._warn('observations', f'no thermal observation for {steady - seen:.1f} s')
        for key, text in self.coordinator.diagnostics:
            self._warn(key, text)
        self.coordinator.diagnostics.clear()
        if self._trace_file is not None and steady - self._last_flush >= TRACE_FLUSH_SEC:
            self._trace_file.flush()
            self._last_flush = steady

    # --- Output ------------------------------------------------------------------------------

    def _publish(self, events):
        for event in events:
            for decision in event.decisions:
                self.publisher.publish(advisory_message(event, decision,
                                                        decision.decision_time_ns))
            self.coordinator.record_publication(event.sequence, self._now(), time.monotonic())

    def _write_trace(self, record):
        self._trace_file.write(json.dumps(record, separators=(',', ':'),
                                          allow_nan=False) + '\n')

    def _warn(self, key, text):
        now = time.monotonic()
        if now - self._last_logged.get(key, -math.inf) >= LOG_INTERVAL_SEC:
            self._last_logged[key] = now
            counts = ', '.join(f'{k}={v}' for k, v in sorted(self.coordinator.counts.items()))
            self.get_logger().warning(f'{text} [counts: {counts}]')

    def destroy_node(self):
        if self._trace_file is not None:
            self._trace_file.close()
            self._trace_file = None
        return super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = ThermalShadowSupervisor()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except Exception:
        if rclpy.ok():
            raise
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
