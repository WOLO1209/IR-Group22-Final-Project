"""
Preview frontier goals or drive to them one at a time with Nav2.

Thermal response (startup ROS parameters, read once):
  stop_on_thermal_advisory (bool, default false)   master enable
  thermal_response ('stop' | 'recover', default 'stop')
  thermal_advisory_mode ('detection' | 'motion' | 'motion_direction',
                         default 'motion_direction')
  goal_timeout_s (float > 0, default 240.0)         ordinary Nav2 result timeout

The explorer is the only NavigateToPose owner. The advisory callback only
records decisions (ThermalLatch) and the acquisition-time camera axis; the
exploration loop acts on them at send boundaries and while it waits for a
result. 'stop' ends exploration at the first accepted encounter. 'recover'
cancels the owned goal, waits for its confirmed terminal status and a fresh
map, and dispatches at most one replacement frontier whose grid route first
departs away from the thermal camera's acquisition-time viewing axis
(frontiers.select_goal departure_axis). The advisory has no range or bearing;
the axis is a coarse directional cue, not a hazard location. Compact JSON log
events start with 'R74 '.
"""

import argparse
from dataclasses import dataclass
import json
import math
import signal
import time
from types import SimpleNamespace
from typing import Optional

from action_msgs.msg import GoalStatus
from action_msgs.srv import CancelGoal
from hazard_interfaces.msg import ThermalHazardAdvisory
from nav2_msgs.action import ComputePathToPose, FollowPath, NavigateToPose
from nav_msgs.msg import OccupancyGrid
import numpy as np
import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rclpy.signals import SignalHandlerOptions
from rclpy.time import Time
from rclpy.utilities import remove_ros_args
from tf2_ros import Buffer, TransformException, TransformListener

from . import frontiers
from .frontiers import GridFrame, select_goal

THERMAL_RESPONSES = ('stop', 'recover')
ADVISORY_MODES = ('detection', 'motion', 'motion_direction')
TERMINAL = {GoalStatus.STATUS_SUCCEEDED: 'SUCCEEDED', GoalStatus.STATUS_ABORTED: 'ABORTED',
            GoalStatus.STATUS_CANCELED: 'CANCELED'}
# Bounds (development choices, not validated).
MAX_THERMAL_REPLACEMENTS = 3   # replacements per mission; bounds oscillation
CUE_MAX_TRANSLATION_M = 1.0    # the acquisition-time axis applies only this close to its pose
ACCEPT_TIMEOUT_S = 15.0        # goal acknowledgement
CANCEL_ACK_TIMEOUT_S = 8.0     # cancel acknowledgement (or a racing result)
CANCEL_RESULT_TIMEOUT_S = 8.0  # terminal result after a cancel response
CUE_RETRY_S = 2.0              # historical TF not yet buffered at receipt
MAP_UPDATE_S = 15.0
CAMERA_FRAME = 'thermal_link'  # 60 deg thermal camera; its +x axis is the viewing axis
ROBOT_FRAME = 'base_link'
AUTHORITATIVE = (ThermalHazardAdvisory.EVENT_SESSION_START, ThermalHazardAdvisory.EVENT_FINALIZED,
                 ThermalHazardAdvisory.EVENT_TICK)
REQUEST = ThermalHazardAdvisory.RECOMMENDATION_REQUEST_REASSESSMENT


def yaw(q):
    """Return planar heading from a ROS quaternion."""
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y ** 2 + q.z ** 2))


def uuid_hex(uuid):
    """Return a goal UUID (array, list or bytes) as hex."""
    return bytes(bytearray(uuid)).hex()


class WaitTimeout(RuntimeError):
    """A ROS operation did not complete before its wall-clock deadline."""


class OwnershipUnresolved(RuntimeError):
    """The owned goal has no confirmed terminal status; no further goal may be sent."""


def validate_settings(response, mode, goal_timeout_s):
    """Raise ValueError for an invalid thermal response, advisory mode or timeout."""
    if response not in THERMAL_RESPONSES:
        raise ValueError(f'thermal_response must be one of {THERMAL_RESPONSES}, '
                         f'not {response!r}')
    if mode not in ADVISORY_MODES:
        raise ValueError(f'thermal_advisory_mode must be one of {ADVISORY_MODES}, '
                         f'not {mode!r}')
    if not (isinstance(goal_timeout_s, (int, float)) and math.isfinite(goal_timeout_s)
            and goal_timeout_s > 0):
        raise ValueError(f'goal_timeout_s must be a positive number, not {goal_timeout_s!r}')


@dataclass
class Encounter:
    """One accepted thermal reassessment episode, latched until the loop acts on it."""

    episode: int
    session: int
    sequence: int
    mode: str
    decision_ns: int
    source_ns: Optional[int]
    expires_ns: int
    receipt_ns: int
    onset: bool
    discontinuities: int
    cue: Optional[SimpleNamespace] = None
    cue_reason: str = 'not captured'

    def fields(self):
        """Return the identifying fields for log events."""
        return {'episode': self.episode, 'session': self.session, 'seq': self.sequence,
                'mode': self.mode, 'decision_ns': self.decision_ns, 'source_ns': self.source_ns,
                'expires_ns': self.expires_ns, 'receipt_ns': self.receipt_ns,
                'onset': self.onset}


class ThermalLatch:
    """
    Turn advisories of one mode into encounters (pure; no ROS calls).

    Only FINALIZED or TICK REQUEST_REASSESSMENT messages with a valid decision
    time and an expiry still in the future at receipt (ROS simulation time) are
    accepted. Session and event sequence order publications: older or
    duplicate events are ignored; a higher session or a backward receipt clock
    is a discontinuity that ends the tracked episode and discards a pending
    encounter's geometry. Sequence gaps are not episode changes (one event
    publishes several modes and unchanged ticks are not published). A request
    starts a new episode when none is tracked (also the first live standing
    request after a missed onset), on episode_onset, or when the tracked
    request lapsed before its decision time; otherwise it is a renewal. Any
    authoritative non-request ends the tracked episode. Expiry, stopping or a
    non-request never clears a latched pending encounter.
    """

    def __init__(self, mode):
        """Track advisories of the given mode only."""
        self.mode = mode
        self.session = None
        self.sequence = None
        self.last_receipt_ns = None
        self.active_expires_ns = None
        self.episode = 0
        self.discontinuities = 0
        self.pending = None
        self.counts = {}

    def _count(self, key):
        self.counts[key] = self.counts.get(key, 0) + 1

    def _discontinuity(self, reason):
        self.discontinuities += 1
        self._count(f'discontinuity_{reason}')
        self.active_expires_ns = None
        self.sequence = None
        if self.pending is not None:
            self.pending.cue = None
            self.pending.cue_reason = f'discarded after advisory {reason}'

    def offer(self, msg, receipt_ns):
        """Return 'new' for a new episode, 'renewal', or None (ignored or not a request)."""
        if msg.mode != self.mode:
            return None
        if self.last_receipt_ns is not None and receipt_ns < self.last_receipt_ns:
            self._discontinuity('clock_backward')
        self.last_receipt_ns = receipt_ns
        if self.session is not None and msg.session < self.session:
            self._count('ignored_old_session')
            return None
        if self.session is None or msg.session > self.session:
            if self.session is not None:
                self._discontinuity('new_session')
            self.session = msg.session
            self.sequence = None
        if self.sequence is not None and msg.event_sequence <= self.sequence:
            self._count('ignored_old_or_duplicate')
            return None
        self.sequence = msg.event_sequence
        if msg.event_kind not in AUTHORITATIVE:
            self._count('ignored_provisional')
            return None
        if msg.recommendation != REQUEST:
            self.active_expires_ns = None
            return None
        if msg.event_kind == ThermalHazardAdvisory.EVENT_SESSION_START:
            self._count('ignored_not_decision')
            return None
        if not msg.has_expiry or msg.decision_time_ns >= msg.expires_at_ns:
            self._count('ignored_invalid_time')
            return None
        if receipt_ns >= msg.expires_at_ns:
            self._count('ignored_expired_at_receipt')
            return None
        new = (self.active_expires_ns is None or msg.episode_onset
               or msg.decision_time_ns >= self.active_expires_ns)
        if not new:
            self.active_expires_ns = max(self.active_expires_ns, msg.expires_at_ns)
            self._count('renewal')
            return 'renewal'
        self.active_expires_ns = msg.expires_at_ns
        self.episode += 1
        self._count('accepted')
        return 'new'


class FrontierExplorer(Node):
    """Run a sensor-map exploration session in a single ROS executor."""

    def __init__(self):
        """Subscribe to the live map and TF; create the Nav2 action client."""
        super().__init__('frontier_explorer', parameter_overrides=[
            Parameter('use_sim_time', value=True)])
        self.latest_map = None
        self.stopping = False
        self.buffer = Buffer()
        self.listener = TransformListener(self.buffer, self)
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(OccupancyGrid, '/map', self.on_map, qos)
        self.nav = ActionClient(self, NavigateToPose, '/navigate_to_pose')
        self.declare_parameter('goal_timeout_s', 240.0)
        self.declare_parameter('stop_on_thermal_advisory', False)
        self.declare_parameter('thermal_response', 'stop')
        self.declare_parameter('thermal_advisory_mode', 'motion_direction')
        self.configure(self.get_parameter('stop_on_thermal_advisory').value,
                       self.get_parameter('thermal_response').value,
                       self.get_parameter('thermal_advisory_mode').value,
                       self.get_parameter('goal_timeout_s').value)
        if self.thermal_enabled:
            self.thermal_subscription = self.create_subscription(
                ThermalHazardAdvisory, '/hazard_awareness/advisory', self.on_thermal_advisory,
                QoSProfile(depth=30, reliability=ReliabilityPolicy.RELIABLE))

    def configure(self, enabled, response, mode, goal_timeout_s):
        """Validate and store the startup settings (no ROS calls except logging)."""
        validate_settings(response, mode, goal_timeout_s)
        self.thermal_enabled = bool(enabled)
        self.thermal_response = response
        self.goal_timeout_s = float(goal_timeout_s)
        self.latch = ThermalLatch(mode) if self.thermal_enabled else None
        self.mission = SimpleNamespace(sent=0, reached=0, encounters=0, replacements_sent=0,
                                       replacements_reached=0, post_recovery_successes=0)
        self.event('settings', stop_on_thermal_advisory=self.thermal_enabled,
                   thermal_response=response, thermal_advisory_mode=mode,
                   goal_timeout_s=self.goal_timeout_s,
                   max_thermal_replacements=MAX_THERMAL_REPLACEMENTS,
                   cue_max_translation_m=CUE_MAX_TRANSLATION_M,
                   departure_prefix_m=frontiers.DEPARTURE_PREFIX_M,
                   departure_min_m=frontiers.DEPARTURE_MIN_M,
                   departure_half_angle_deg=math.degrees(frontiers.DEPARTURE_HALF_ANGLE))

    # --- small seams (overridden by tests) ---------------------------------------------------

    def now_ns(self):
        """Return the ROS (simulation) clock in ns."""
        return self.get_clock().now().nanoseconds

    def monotonic(self):
        """Return local monotonic seconds for wall-clock deadlines."""
        return time.monotonic()

    def spin(self, timeout_s):
        """Process callbacks once."""
        rclpy.spin_once(self, timeout_sec=timeout_s)

    def event(self, name, **fields):
        """Log one compact, sim-time-stamped JSON event."""
        try:
            sim_ns = self.now_ns()
        except Exception:  # noqa: B902 - a log line must never fail
            sim_ns = None
        self.get_logger().info('R74 ' + json.dumps({'ev': name, 'sim_ns': sim_ns, **fields},
                                                   separators=(',', ':'), default=str))

    # --- callbacks: record decisions only ----------------------------------------------------

    def on_map(self, msg):
        """Store the latest complete map."""
        self.latest_map = msg

    def on_thermal_advisory(self, msg):
        """Record an accepted encounter and its acquisition-time camera axis."""
        receipt = self.now_ns()
        verdict = self.latch.offer(msg, receipt)
        if verdict != 'new':
            return
        encounter = Encounter(
            self.latch.episode, msg.session, msg.event_sequence, msg.mode, msg.decision_time_ns,
            msg.source_time_ns if msg.has_source_time else None, msg.expires_at_ns, receipt,
            bool(msg.episode_onset), self.latch.discontinuities)
        self.capture_cue(encounter)
        if self.latch.pending is not None:
            self.event('encounter_superseded', superseded=self.latch.pending.episode,
                       by=encounter.episode)
        self.latch.pending = encounter
        self.mission.encounters += 1
        self.get_logger().warn(f'Thermal advisory received (episode {encounter.episode}).')
        self.event('thermal_accepted', **encounter.fields(), cue=self.cue_fields(encounter))

    # --- directional cue ---------------------------------------------------------------------

    def capture_cue(self, encounter, retry=False):
        """
        Look up the camera axis and robot position at the source acquisition time.

        tf2 treats time zero as 'latest', so a zero or absent source time is
        refused rather than silently replaced by the latest transform. A
        transform not buffered yet is retried later (retry=True) within a bound.
        """
        if encounter.source_ns is None:
            encounter.cue_reason = 'advisory has no source time'
            return
        if encounter.source_ns <= 0:
            encounter.cue_reason = 'source time 0 would request the latest TF'
            return
        if self.latest_map is None:
            encounter.cue_reason = 'no map frame yet'
            return
        frame = self.latest_map.header.frame_id
        stamp = Time(nanoseconds=encounter.source_ns)

        def available():
            return (self.buffer.can_transform(frame, CAMERA_FRAME, stamp)
                    and self.buffer.can_transform(frame, ROBOT_FRAME, stamp))

        if retry:
            try:
                self.wait(available, CUE_RETRY_S, 'acquisition-time TF', False)
            except WaitTimeout:
                pass
        if not available():
            encounter.cue_reason = (f'no {frame} TF at source time {encounter.source_ns}'
                                    + (' after retry' if retry else ' at receipt'))
            return
        try:
            camera = self.buffer.lookup_transform(frame, CAMERA_FRAME, stamp).transform
            robot = self.buffer.lookup_transform(frame, ROBOT_FRAME, stamp).transform
        except TransformException as exc:
            encounter.cue_reason = f'TF lookup failed: {exc}'
            return
        encounter.cue = SimpleNamespace(frame=frame, axis_yaw=yaw(camera.rotation),
                                        robot_x=robot.translation.x,
                                        robot_y=robot.translation.y)
        encounter.cue_reason = 'captured'

    @staticmethod
    def cue_fields(encounter):
        """Return the cue for a log event."""
        cue = encounter.cue
        if cue is None:
            return {'available': False, 'reason': encounter.cue_reason}
        return {'available': True, 'frame': cue.frame, 'axis_yaw': round(cue.axis_yaw, 4),
                'robot_xy': [round(cue.robot_x, 3), round(cue.robot_y, 3)]}

    # --- waits and selection -----------------------------------------------------------------

    def wait(self, condition, seconds, description, allow_stop=True):
        """Spin until ready, using monotonic time for startup and cancellation deadlines."""
        deadline = self.monotonic() + seconds
        while not condition():
            if allow_stop and self.stopping:
                raise InterruptedError
            if self.monotonic() >= deadline:
                raise WaitTimeout(f'Timed out waiting for {description}.')
            self.spin(0.1)

    def robot_pose(self, frame):
        """Return the current robot position in frame (latest TF)."""
        self.wait(lambda: self.buffer.can_transform(frame, ROBOT_FRAME, Time()),
                  10, f'{frame} to {ROBOT_FRAME}')
        return self.buffer.lookup_transform(frame, ROBOT_FRAME, Time()).transform.translation

    def choose(self, attempted, departure_axis=None):
        """Locate the robot at decision time and select a viewpoint in the map frame."""
        msg = self.latest_map
        frame = msg.header.frame_id
        pose = self.robot_pose(frame)
        origin = msg.info.origin
        geometry = GridFrame(origin.position.x, origin.position.y,
                             yaw(origin.orientation), msg.info.resolution)
        grid = np.asarray(msg.data, dtype=np.int8).reshape(msg.info.height, msg.info.width)
        return frame, select_goal(grid, geometry, (pose.x, pose.y), attempted,
                                  departure_axis=departure_axis)

    # --- owned navigation --------------------------------------------------------------------

    def thermal_interrupt(self, thermal, discontinuities):
        """
        Return 'thermal' / 'discontinuity' if the owned goal must be given up, else None.

        A latched encounter is cleared when the loop takes it, so any pending
        encounter is a new, unhandled episode; renewals never latch one.
        """
        if self.latch is None:
            return None
        if thermal and self.latch.pending is not None:
            return 'thermal'
        if discontinuities is not None and self.latch.discontinuities > discontinuities:
            return 'discontinuity'
        return None

    def navigate(self, frame, point, kind='ordinary', thermal=True, discontinuities=None):
        """
        Own one NavigateToPose goal until its terminal status is confirmed.

        thermal: a pending (new) thermal encounter interrupts this goal.
        discontinuities: an advisory discontinuity after
        this count also interrupts it. Pending operator or thermal state at the
        send boundary suppresses the dispatch (sent=False). Returns an outcome
        with the actual status, error code, cause ('result', 'thermal',
        'discontinuity', 'operator' or 'timeout') and cancel disposition.
        Raises OwnershipUnresolved when ownership cannot be settled.
        """
        if self.stopping:
            return SimpleNamespace(sent=False, cause='operator')
        before = self.thermal_interrupt(thermal, discontinuities)
        if before is not None:
            return SimpleNamespace(sent=False, cause=before)
        goal = NavigateToPose.Goal()
        goal.pose.header.frame_id = frame
        goal.pose.pose.position.x = point.x
        goal.pose.pose.position.y = point.y
        goal.pose.pose.orientation.z = math.sin(point.yaw / 2)
        goal.pose.pose.orientation.w = math.cos(point.yaw / 2)
        pending = self.nav.send_goal_async(goal)
        # Hold ownership while acceptance is in flight, whatever arrives meanwhile.
        try:
            self.wait(pending.done, ACCEPT_TIMEOUT_S,
                      'Nav2 goal acknowledgement; check Nav2 status', False)
            handle = pending.result()
        except Exception as exc:  # noqa: B902 - deadline or transport failure
            raise OwnershipUnresolved(f'goal acknowledgement unresolved: {exc}') from exc
        if not handle.accepted:
            raise RuntimeError('Nav2 rejected the goal. Check its lifecycle state.')
        goal_id = uuid_hex(handle.goal_id.uuid)
        self.event('goal_sent', kind=kind, goal=goal_id, x=round(point.x, 3),
                   y=round(point.y, 3), yaw=round(point.yaw, 3))
        result = handle.get_result_async()
        cause = 'result'
        deadline = self.monotonic() + self.goal_timeout_s
        while not result.done():
            if self.stopping:
                cause = 'operator'
            else:
                cause = self.thermal_interrupt(thermal, discontinuities) or 'result'
                if cause == 'result' and self.monotonic() >= deadline:
                    cause = 'timeout'
                    self.get_logger().warn('Nav2 result timed out. Cancelling the active goal.')
            if cause != 'result':
                break
            self.spin(0.1)
        disposition = 'not_requested'
        if not result.done():
            disposition = self.cancel_owned(handle, result, goal_id)
        try:
            response = result.result()
            status = response.status
        except Exception as exc:  # noqa: B902
            raise OwnershipUnresolved(f'goal {goal_id} result unreadable: {exc}') from exc
        if status not in TERMINAL:
            raise OwnershipUnresolved(f'Nav2 returned an unconfirmed terminal status: {status}.')
        outcome = SimpleNamespace(sent=True, status=status, error_code=response.result.error_code,
                                  error_msg=response.result.error_msg, cause=cause,
                                  goal_id=goal_id, cancel=disposition, kind=kind)
        self.event('goal_result', kind=kind, goal=goal_id, status=TERMINAL[status],
                   error_code=outcome.error_code, cause=cause, cancel=disposition)
        return outcome

    def cancel_owned(self, handle, result, goal_id):
        """
        Cancel the owned goal once and wait for this handle's terminal result.

        A cancel response is not terminal proof. Returns the disposition;
        raises OwnershipUnresolved if no terminal result follows in time.
        """
        try:
            cancel = handle.cancel_goal_async()
        except Exception as exc:  # noqa: B902
            cancel, disposition = None, f'request_failed: {exc}'
        deadline = self.monotonic() + CANCEL_ACK_TIMEOUT_S
        while cancel is not None and not (cancel.done() or result.done()):
            if self.monotonic() >= deadline:
                break
            self.spin(0.1)
        if cancel is None:
            pass
        elif result.done() and not cancel.done():
            disposition = 'result_before_ack'
        elif not cancel.done():
            disposition = 'ack_deadline'
        else:
            try:
                response = cancel.result()
                code = response.return_code
                ours = any(uuid_hex(g.goal_id.uuid) == goal_id for g in response.goals_canceling)
            except Exception as exc:  # noqa: B902
                disposition = f'ack_exception: {exc}'
            else:
                accepted = 'accepted' if ours else 'accepted_without_goal'
                disposition = {
                    CancelGoal.Response.ERROR_NONE: accepted,
                    CancelGoal.Response.ERROR_REJECTED: 'rejected',
                    CancelGoal.Response.ERROR_UNKNOWN_GOAL_ID: 'unknown_goal',
                    CancelGoal.Response.ERROR_GOAL_TERMINATED: 'already_terminated',
                }.get(code, f'code_{code}')
        deadline = self.monotonic() + CANCEL_RESULT_TIMEOUT_S
        while not result.done() and self.monotonic() < deadline:
            self.spin(0.1)
        if not result.done():
            self.event('ownership_unresolved', goal=goal_id, cancel=disposition)
            raise OwnershipUnresolved(f'goal {goal_id}: no terminal result after cancellation '
                                      f'({disposition}); sending no further goals.')
        return disposition

    def wait_for_tf_recovery(self, frame):
        """Wait for a transform at a post-abort sim timestamp, including fresh odometry."""
        clock = self.get_clock()
        failed_at = clock.now()
        self.wait(lambda: clock.now() > failed_at, 10, 'the clock to advance after TF failure')
        target = clock.now()
        self.wait(lambda: self.buffer.can_transform(frame, 'base_link', target),
                  10, f'{frame} to base_link at post-abort time {target.nanoseconds * 1e-9:.3f}')

    # --- exploration -------------------------------------------------------------------------

    def take_encounter(self):
        """Return and clear the latched encounter, if any."""
        if self.latch is None or self.latch.pending is None:
            return None
        encounter, self.latch.pending = self.latch.pending, None
        return encounter

    def finish(self, reason, **fields):
        """Log the end of exploration and return its reason."""
        self.event('explorer_end', reason=reason, **vars(self.mission), **fields)
        return reason

    def recover(self, encounter, interrupted, attempted, limit):
        """
        Dispatch at most one replacement for this encounter.

        Returns None after a successful replacement (ordinary exploration
        resumes) or the reason exploration must stop unresolved.
        """
        mission = self.mission
        self.event('recovery_start', episode=encounter.episode,
                   interrupted=None if interrupted is None else
                   [round(interrupted.x, 3), round(interrupted.y, 3)])
        if mission.replacements_sent >= MAX_THERMAL_REPLACEMENTS:
            return 'thermal replacement cap reached'
        if encounter.discontinuities != self.latch.discontinuities:
            return 'advisory discontinuity since the encounter'
        if encounter.cue is None and encounter.cue_reason.startswith('no '):
            self.capture_cue(encounter, retry=True)
            self.event('cue_retry', episode=encounter.episode, cue=self.cue_fields(encounter))
        if encounter.cue is None:
            return f'directional cue unavailable: {encounter.cue_reason}'
        previous = self.latest_map
        try:
            self.wait(lambda: self.latest_map is not previous, MAP_UPDATE_S,
                      'a map update after the thermal intervention')
        except WaitTimeout:
            return 'no map update after the thermal intervention'
        frame = self.latest_map.header.frame_id
        if frame != encounter.cue.frame:
            return f'map frame changed from {encounter.cue.frame} to {frame}'
        try:
            pose = self.robot_pose(frame)
        except WaitTimeout:
            return f'no current {frame} to {ROBOT_FRAME} transform'
        moved = math.hypot(pose.x - encounter.cue.robot_x, pose.y - encounter.cue.robot_y)
        if moved > CUE_MAX_TRANSLATION_M:
            return f'directional cue not applicable: robot moved {moved:.2f} m since acquisition'
        _, point = self.choose(attempted, departure_axis=encounter.cue.axis_yaw)
        if point is None:
            self.event('replacement_unavailable', episode=encounter.episode,
                       moved_m=round(moved, 3))
            return 'no suitable alternative frontier'
        dep = point.departure
        self.event('replacement_selected', episode=encounter.episode, x=round(point.x, 3),
                   y=round(point.y, 3), route_m=round(point.route_m, 3),
                   moved_since_acquisition_m=round(moved, 3),
                   departure={'prefix_m': round(dep.prefix_m, 3),
                              'displacement_m': round(dep.displacement_m, 3),
                              'angle_from_reverse_deg': round(dep.angle_from_reverse_deg, 1),
                              'max_forward_m': round(dep.max_forward_m, 3),
                              'rejected_candidates': dep.rejected_candidates})
        outcome = self.navigate(frame, point, 'replacement',
                                discontinuities=encounter.discontinuities)
        if not outcome.sent:
            if outcome.cause == 'operator':
                raise InterruptedError
            return f'replacement not sent: {outcome.cause} before dispatch'
        mission.sent += 1
        mission.replacements_sent += 1
        attempted.append((point.x, point.y))
        if outcome.status == GoalStatus.STATUS_SUCCEEDED:
            mission.reached += 1
        if outcome.cause == 'operator':
            raise InterruptedError
        if outcome.cause == 'thermal':
            return 'a new thermal intervention interrupted the replacement'
        if outcome.cause == 'discontinuity':
            return 'advisory discontinuity during the replacement'
        if outcome.status != GoalStatus.STATUS_SUCCEEDED:
            return (f'replacement ended {TERMINAL[outcome.status]} '
                    f'(error {outcome.error_code}, cause {outcome.cause})')
        mission.replacements_reached += 1
        self.event('recovered', episode=encounter.episode, goal=outcome.goal_id)
        return None

    def handle_encounter(self, encounter, interrupted, attempted, limit):
        """Apply the configured response; return a stop reason or None to resume."""
        self.event('intervention', response=self.thermal_response, episode=encounter.episode,
                   during_goal=interrupted is not None)
        if self.thermal_response == 'stop':
            self.get_logger().warn('Thermal advisory received. Stopping exploration.')
            return 'thermal stop'
        if limit and self.mission.sent >= limit:
            self.event('recovery_skipped', episode=encounter.episode, reason='attempt limit')
            return 'attempt limit'
        try:
            reason = self.recover(encounter, interrupted, attempted, limit)
        except InterruptedError:
            self.event('recovery_interrupted', episode=encounter.episode, cause='operator')
            raise
        if reason is not None:
            self.get_logger().warn(f'Thermal recovery unresolved: {reason}. Stopping.')
            return f'recovery unresolved: {reason}'
        return None

    def explore(self, execute, limit):
        """Preview once, or navigate until stopped, exhausted, or the attempt limit is hit."""
        mission = self.mission
        attempted = []
        retrying_tf = False
        resumed_after = None  # episode of the last successful recovery, until resumption
        self.wait(lambda: self.latest_map is not None, 15, 'a live /map')
        if execute:
            self.wait(self.nav.server_is_ready, 15, 'the Nav2 action server')
        interrupted = None
        while not self.stopping:
            encounter = self.take_encounter() if execute else None
            if encounter is not None:
                reason = self.handle_encounter(encounter, interrupted, attempted, limit)
                interrupted = None
                if reason is not None:
                    return self.finish(reason)
                resumed_after = encounter.episode
                if limit and mission.sent >= limit:
                    self.get_logger().info(f'Attempt limit reached: {mission.reached}/{limit} '
                                           'goals reached.')
                    return self.finish('attempt limit')
                continue
            frame, point = self.choose(attempted)
            if point is None:
                self.get_logger().info(f'No further eligible reachable frontier. '
                                       f'{mission.reached}/{mission.sent} goals reached.')
                return self.finish('no frontier')
            self.get_logger().info(
                f'Frontier approach in {frame}: x={point.x:.2f}, y={point.y:.2f}, '
                f'yaw={point.yaw:.2f}, grid route={point.route_m:.2f} m, '
                f'boundary={point.boundary_cells} cells.')
            if not execute:
                self.get_logger().info('Preview complete. No navigation goal sent.')
                return 'preview'
            outcome = self.navigate(frame, point, 'ordinary')
            if not outcome.sent:
                if outcome.cause == 'operator':
                    raise InterruptedError
                self.event('dispatch_suppressed', cause=outcome.cause)
                continue
            mission.sent += 1
            sent = mission.sent
            if resumed_after is not None:
                self.event('resumed_ordinary_exploration', after_episode=resumed_after,
                           goal=outcome.goal_id)
                resumed_after = None
            if outcome.status == GoalStatus.STATUS_SUCCEEDED:
                mission.reached += 1
                if mission.replacements_reached:
                    mission.post_recovery_successes += 1
            if outcome.cause == 'operator':
                raise InterruptedError
            code = outcome.error_code
            if outcome.cause == 'thermal':
                attempted.append((point.x, point.y))
                interrupted = point
                retrying_tf = False
                continue
            if outcome.status == GoalStatus.STATUS_ABORTED and code == FollowPath.Result.TF_ERROR:
                if retrying_tf or (limit and sent >= limit):
                    raise RuntimeError(f'Nav2 TF error {code} on attempt {sent}; '
                                       f'no retry remaining. {outcome.error_msg}')
                self.get_logger().warn(f'Nav2 TF error {code} on attempt {sent}. '
                                       'Waiting for fresh TF before selecting once more.')
                retrying_tf = True
                self.wait_for_tf_recovery(frame)
                previous = self.latest_map
                self.wait(lambda: self.latest_map is not previous, 15,
                          'a map update after TF recovery')
                continue
            attempted.append((point.x, point.y))
            retrying_tf = False
            if outcome.status == GoalStatus.STATUS_SUCCEEDED:
                self.get_logger().info(f'Reached frontier approach {sent}.')
            elif outcome.cause == 'timeout' and outcome.status == GoalStatus.STATUS_CANCELED:
                self.get_logger().warn(
                    f'Frontier approach {sent} timed out and is cancelled. Trying elsewhere.')
            elif (outcome.status == GoalStatus.STATUS_ABORTED and
                  code in (FollowPath.Result.INVALID_PATH,
                           FollowPath.Result.PATIENCE_EXCEEDED,
                           FollowPath.Result.FAILED_TO_MAKE_PROGRESS,
                           FollowPath.Result.NO_VALID_CONTROL,
                           ComputePathToPose.Result.NO_VALID_PATH,
                           ComputePathToPose.Result.GOAL_OCCUPIED)):
                self.get_logger().warn(f'Approach unavailable (Nav2 {code}); trying elsewhere.')
            else:
                raise RuntimeError(f'Nav2 stopped: status={outcome.status}, error={code}, '
                                   f'{outcome.error_msg}')
            if limit and sent >= limit:
                self.get_logger().info(f'Attempt limit reached: {mission.reached}/{limit} '
                                       'goals reached.')
                return self.finish('attempt limit')
            previous = self.latest_map
            self.wait(lambda: self.latest_map is not previous, 15, 'a map update after navigation')
        raise InterruptedError


def forward_approach(node, distance):
    """Send one goal this far ahead; return the process exit status."""
    node.wait(lambda: node.latest_map is not None, 15, 'a live /map')
    node.wait(node.nav.server_is_ready, 15, 'the Nav2 action server')
    frame = node.latest_map.header.frame_id
    node.wait(lambda: node.buffer.can_transform(frame, 'base_link', Time()),
              10, f'{frame} to base_link')
    pose = node.buffer.lookup_transform(frame, 'base_link', Time()).transform
    heading = yaw(pose.rotation)
    point = SimpleNamespace(
        x=pose.translation.x + distance * math.cos(heading),
        y=pose.translation.y + distance * math.sin(heading),
        yaw=heading,
    )
    outcome = node.navigate(frame, point, 'forward')
    if outcome.sent:
        node.mission.sent += 1
    if outcome.cause == 'operator':
        raise InterruptedError
    if outcome.cause == 'thermal':
        node.get_logger().warn('Thermal advisory received. Stopping exploration.')
        if outcome.sent:
            node.get_logger().info(f'Controlled approach ended with status {outcome.status} '
                                   'after a thermal intervention.')
        node.finish('thermal stop')
        return 0
    node.get_logger().info(f'Controlled approach ended with status {outcome.status}.')
    if outcome.status == GoalStatus.STATUS_SUCCEEDED:
        node.mission.reached += 1
    node.finish('forward approach complete')
    return 0 if outcome.status == GoalStatus.STATUS_SUCCEEDED else 1


def main(args=None):
    """Start the explorer. Default to a read-only preview."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--navigate', action='store_true', help='send goals to Nav2')
    parser.add_argument('--max-goals', type=int, default=0,
                        help='maximum goal attempts (0 runs to exhaustion)')
    parser.add_argument('--test-forward-m', type=float,
                        help='send one goal this far ahead in Gazebo')
    options = parser.parse_args(remove_ros_args(args=args)[1:])
    if options.max_goals < 0:
        parser.error('--max-goals must be nonnegative')
    if options.test_forward_m is not None:
        if not options.navigate or not 0.0 < options.test_forward_m <= 3.0:
            parser.error('--test-forward-m requires --navigate and a distance '
                         'above 0 and up to 3 m')

    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    try:
        node = FrontierExplorer()
    except ValueError as exc:
        print(f'frontier_explorer: invalid settings: {exc}', flush=True)
        rclpy.shutdown()
        return 2

    def stop(signum, frame):
        node.stopping = True

    previous = {sig: signal.signal(sig, stop) for sig in (signal.SIGINT, signal.SIGTERM)}
    status = 0
    try:
        if options.test_forward_m is None:
            reason = node.explore(options.navigate, options.max_goals)
            status = 3 if reason.startswith('recovery unresolved') else 0
        else:
            status = forward_approach(node, options.test_forward_m)
    except InterruptedError:
        node.get_logger().info('Exploration interrupted.')
        node.finish('operator stop')
    except (RuntimeError, TransformException, ValueError) as exc:
        node.get_logger().error(str(exc))
        node.finish('error', error=str(exc))
        status = 1
    finally:
        node.destroy_node()
        rclpy.shutdown()
        for sig, handler in previous.items():
            signal.signal(sig, handler)
    return status
