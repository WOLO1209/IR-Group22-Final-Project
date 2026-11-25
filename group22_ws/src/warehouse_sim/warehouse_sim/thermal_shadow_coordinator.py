"""
Serialized coordinator behind the thermal shadow supervisor (no rclpy).

It turns validated /thermal/observations, /thermal/rays and /odom messages,
plus the ROS (simulation) time and a steady time supplied by the caller, into
advisory events of the accepted hazard_awareness policy, for three persistent
policy instances (DETECTION, MOTION, MOTION_DIRECTION) that share one
PolicyConfig. Every call is one serialized event: one ROS time is captured by
the caller and used as the decision time for all three modes. The supervisor
has no motion authority; nothing here commands the robot.

Join (one decision opportunity per observation; a ray frame alone never makes one)
- Observations and ray frames are keyed by their exact acquisition stamp.
  Either may arrive first. Early ray frames wait in a small cache
  (max_early_rays, oldest dropped and counted, early_ray_ttl_sec); admitted
  observations wait in a bounded queue (max_pending_observations).
- An observation is finalized once, in increasing stamp order, when it is
  ready: its ray frame was matched or found inconsistent, it is empty (no rays
  needed), its stamp became ambiguous, or its steady-time join deadline
  (admission + join_timeout_sec) has passed. The deadline is inclusive: at
  steady >= deadline the entry has expired. Expiry is checked before any
  input is handled, so a ray arriving at or after the deadline is late and
  can no longer be joined. A ready observation behind an earlier unready one
  waits for it, at most until that one's deadline (head of line).
- The join wait never grants freshness: the policy judges the age of the
  acquisition stamp at the decision time, which is the ROS time of the event
  that finalizes it. A frame also waits (within its deadline) while the ROS
  clock is unavailable or behind its stamp; if the deadline passes first it is
  dropped and counted.
- Rays are used only if the whole ray frame is consistent with the
  observation: frames (ray_frame, camera_frame), exact stamp, image size,
  array length, region indices 0..n-1, exact centroids and boundary flags,
  finite origins and unit directions (hazard_perception CameraRay). Otherwise
  every direction is unavailable; nothing is salvaged. A positive observation
  without usable rays is still finalized (outcome no_rays, rays_inconsistent,
  ambiguous or capacity), so the first two modes keep the opportunity.
- Duplicates: an identical repeat of a pending or finalized observation (or
  ray frame) is ignored and counted. A conflicting second observation or ray
  frame for a pending stamp is counted: conflicting observations are discarded
  without a policy vote, conflicting rays disable direction only. Observations at or before
  the finalized watermark (late or duplicate) and rays for finalized stamps are counted and
  ignored; they never rewind or amend the policy. A stamp more than
  future_tolerance_ns ahead of the ROS time is rejected and does not touch
  the watermark.
- Buffer pressure: when a new observation finds the queue full, the oldest
  pending observation is finalized at once without directions (outcome
  capacity) rather than erased; it is dropped (and counted) only if the clock
  cannot finalize it yet.

Odometry
- nav_msgs/Odometry is validated (frames odom -> base_link, stamp, finite
  planar position and twist, unit quaternion) and kept in a short history in
  sorted stamp order: a repeated or already superseded usable stamp is rejected and
  counted, so a delayed message never replaces newer motion. A stamp more
  than future_tolerance_ns ahead of ROS time is rejected; a sample slightly
  ahead is kept but used only once ROS time reaches it.
- At finalization, among samples already received and stamped at or before the
  decision time: acquisition motion is the sample nearest the acquisition
  stamp (tie: the earlier); decision motion is the newest. The policy decides
  whether they are aligned. Missing motion is passed as None, never invented.
- Each newly usable sample triggers one tick of all three policies with that
  sample (its own stamp, used once). If a clock advance makes several samples
  usable together, only the newest represents current motion.

Time and sessions
- The first event with an available ROS time starts session 1. A decrease of
  ROS time (or a clock-source change reported by the caller) starts a new
  session: policies, queues, ray cache, odometry, watermark and preview
  bookkeeping are cleared first and a SESSION_START event (no-evidence advice
  for each mode) is published. An old sensor stamp alone is never a reset.
- Housekeeping (a steady timer in the node) expires joins, issues previews,
  ticks when the earliest expiry or freshness boundary is due, and publishes a
  heartbeat tick every heartbeat_period_sec of steady time, but only when ROS
  time has advanced: a frozen clock produces no events.
- Ticks that change no mode's advice are processed and traced but not
  published. Everything that changes evidence, recommendation, reasons,
  source time, representative region or expiry (onsets, downgrades, expiries
  and renewals) is published for all three modes.

Previews: an observation still waiting preview_after_sec after admission, and
fresh and positive at that ROS time, is previewed once with policy.provisional().
Only modes that return a result are published (PROVISIONAL); the preview does
not vote, change state, count as an opportunity or start an episode.
"""
from collections import deque
from dataclasses import dataclass, field
import math
from typing import Any, Callable, Dict, List, Optional, Tuple

from hazard_awareness import (
    Decision,
    Evidence,
    Mode,
    MotionSample,
    Observation,
    PolicyConfig,
    ReassessmentPolicy,
    RegionSummary,
)
from hazard_perception.camera_geometry import (
    CameraGeometryError,
    CameraRay,
    QUATERNION_NORM_TOLERANCE,
)
from hazard_perception.thermal_rays import _validated_region
from warehouse_sim.thermal_observation_ros import (
    message_to_observation,
    ObservationConversionError,
    stamp_to_ns,
)

MODES = (Mode.DETECTION, Mode.MOTION, Mode.MOTION_DIRECTION)

# Event kinds (values of ThermalHazardAdvisory.event_kind).
SESSION_START = 1
FINALIZED = 2
TICK = 3
PROVISIONAL = 4
EVENT_NAMES = {SESSION_START: 'session_start', FINALIZED: 'finalized', TICK: 'tick',
               PROVISIONAL: 'provisional'}

# Join outcomes of a finalized frame.
MATCHED = 'matched'
EMPTY = 'empty'
NO_RAYS = 'no_rays'
RAYS_INCONSISTENT = 'rays_inconsistent'
AMBIGUOUS = 'ambiguous'
CAPACITY = 'capacity'


class InputError(ValueError):
    """An input message is malformed or inconsistent with the contract."""


@dataclass(frozen=True)
class CoordinatorSettings:
    camera_frame: str = 'thermal_link'
    ray_frame: str = 'base_link'
    odom_frame: str = 'odom'
    base_frame: str = 'base_link'
    join_timeout_sec: float = 0.1  # steady; normal ray latency is a few ms
    preview_after_sec: float = 0.05  # steady wait before previewing an unjoined frame
    max_pending_observations: int = 4
    max_early_rays: int = 8
    early_ray_ttl_sec: float = 1.0
    odometry_history: int = 40  # 2 s at 20 Hz
    future_tolerance_ns: int = 500_000_000
    heartbeat_period_sec: float = 0.5

    def __post_init__(self):
        for name in ('camera_frame', 'ray_frame', 'odom_frame', 'base_frame'):
            if not isinstance(getattr(self, name), str) or not getattr(self, name):
                raise ValueError(f'{name} must be a non-empty string')
        for name in ('join_timeout_sec', 'early_ray_ttl_sec', 'heartbeat_period_sec'):
            value = getattr(self, name)
            if type(value) is not float or not 0.0 < value < math.inf:
                raise ValueError(f'{name} must be a positive finite float, not {value!r}')
        if type(self.preview_after_sec) is not float or not 0.0 <= self.preview_after_sec:
            raise ValueError('preview_after_sec must be a non-negative float (inf disables)')
        for name in ('max_pending_observations', 'max_early_rays', 'odometry_history',
                     'future_tolerance_ns'):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f'{name} must be a positive int, not {value!r}')


# --- Input validation (duck-typed: works on generated messages) ----------------------------

@dataclass(frozen=True)
class FrameRecord:
    """A validated observation: what the join and the policy need."""

    stamp_ns: int
    width: int
    height: int
    centroids: Tuple[Tuple[float, float], ...]
    touches: Tuple[bool, ...]
    clipped: Tuple[bool, ...]  # bbox touches the left or right image edge
    content: Any  # the converted observation, for duplicate comparison


@dataclass(frozen=True)
class RayFrameRecord:
    stamp_ns: int
    width: int
    height: int
    centroids: Tuple[Tuple[float, float], ...]
    touches: Tuple[bool, ...]
    directions: Tuple[Tuple[float, float, float], ...]
    origins: Tuple[Tuple[float, float, float], ...]


def frame_from_observation(msg, camera_frame: str) -> FrameRecord:
    """Validate a ThermalFrameObservation message (raises InputError)."""
    try:
        observation = message_to_observation(msg)
    except ObservationConversionError as error:
        raise InputError(str(error)) from None
    if observation.source_frame_id != camera_frame:
        raise InputError(f'frame {observation.source_frame_id!r} is not {camera_frame!r}')
    extraction = observation.extraction
    width, height = extraction.image_width, extraction.image_height
    centroids, touches, clipped = [], [], []
    for index, region in enumerate(extraction.regions):
        try:
            centroid, touch = _validated_region(index, region, width, height)
        except CameraGeometryError as error:
            raise InputError(str(error)) from None
        x, _, w, _ = region.bbox_xywh
        centroids.append(centroid)
        touches.append(touch)
        clipped.append(x == 0 or x + w == width)
    return FrameRecord(observation.source_stamp_ns, width, height, tuple(centroids),
                       tuple(touches), tuple(clipped), observation)


def ray_stamp(msg) -> int:
    try:
        return stamp_to_ns(msg.header.stamp)
    except (TypeError, ValueError) as error:
        raise InputError(f'invalid ray frame stamp: {error}') from None


def rays_from_message(msg, ray_frame: str, camera_frame: str) -> RayFrameRecord:
    """Validate a ThermalRayFrame on its own (raises InputError)."""
    stamp = ray_stamp(msg)
    if msg.header.frame_id != ray_frame:
        raise InputError(f'ray frame_id {msg.header.frame_id!r} is not {ray_frame!r}')
    if msg.source_frame_id != camera_frame:
        raise InputError(f'ray source_frame_id {msg.source_frame_id!r} is not {camera_frame!r}')
    width, height = msg.image_width, msg.image_height
    if type(width) is not int or type(height) is not int or width < 1 or height < 1:
        raise InputError(f'ray image size {width!r} x {height!r} is not positive')
    centroids, touches, directions = [], [], []
    origins: List[Tuple[float, float, float]] = []
    for position, item in enumerate(msg.rays):
        if type(item.region_index) is not int or item.region_index != position:
            raise InputError(f'rays[{position}].region_index={item.region_index!r}; '
                             'indices must be 0..n-1 in order')
        if type(item.touches_image_boundary) is not bool:
            raise InputError(f'rays[{position}].touches_image_boundary is not a bool')
        try:
            ray = CameraRay(ray_frame,
                            (item.origin.x, item.origin.y, item.origin.z),
                            (item.direction.x, item.direction.y, item.direction.z))
        except CameraGeometryError as error:
            raise InputError(f'rays[{position}]: {error}') from None
        centroids.append((item.centroid_x, item.centroid_y))
        touches.append(item.touches_image_boundary)
        directions.append(ray.direction)
        if origins and origins[0] != ray.origin:
            raise InputError('rays in one camera frame have different origins')
        origins.append(ray.origin)
    return RayFrameRecord(stamp, width, height, tuple(centroids), tuple(touches),
                          tuple(directions), tuple(origins))


def ray_mismatch(frame: FrameRecord, rays: RayFrameRecord) -> Optional[str]:
    """Return why rays do not belong to frame, or None if they correspond exactly."""
    if rays.stamp_ns != frame.stamp_ns:
        return f'stamp {rays.stamp_ns} is not {frame.stamp_ns}'
    if (rays.width, rays.height) != (frame.width, frame.height):
        return f'image {rays.width} x {rays.height} is not {frame.width} x {frame.height}'
    if len(rays.centroids) != len(frame.centroids):
        return f'{len(rays.centroids)} rays for {len(frame.centroids)} regions'
    if rays.centroids != frame.centroids:
        return 'centroids differ from the observation'
    if rays.touches != frame.touches:
        return 'boundary flags differ from the observation'
    return None


def motion_from_odometry(msg, odom_frame: str, base_frame: str) -> MotionSample:
    """Validate nav_msgs/Odometry and return a policy MotionSample (raises InputError)."""
    if msg.header.frame_id != odom_frame or msg.child_frame_id != base_frame:
        raise InputError(f'odometry frames {msg.header.frame_id!r} -> {msg.child_frame_id!r} '
                         f'are not {odom_frame!r} -> {base_frame!r}')
    try:
        stamp = stamp_to_ns(msg.header.stamp)
    except (TypeError, ValueError) as error:
        raise InputError(f'invalid odometry stamp: {error}') from None
    pose, twist = msg.pose.pose, msg.twist.twist
    values = (pose.position.x, pose.position.y, pose.orientation.x, pose.orientation.y,
              pose.orientation.z, pose.orientation.w, twist.linear.x, twist.angular.z)
    if not all(type(v) is float and math.isfinite(v) for v in values):
        raise InputError('odometry position, orientation or twist is not finite')
    qx, qy, qz, qw = values[2:6]
    if abs(math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw) - 1.0) > QUATERNION_NORM_TOLERANCE:
        raise InputError('odometry orientation is not a unit quaternion')
    yaw = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
    return MotionSample(stamp, pose.position.x, pose.position.y, yaw,
                        twist.linear.x, twist.angular.z)


# --- Events and trace encoding --------------------------------------------------------------

@dataclass(frozen=True)
class AdvisoryEvent:
    """One published event: the decisions of the modes it publishes."""

    kind: int
    session: int
    sequence: int
    previous_published: int
    decisions: Tuple[Decision, ...]
    frame_time_ns: Optional[int] = None
    join_outcome: str = ''
    acquisition_motion: Optional[MotionSample] = None
    decision_motion: Optional[MotionSample] = None


def decision_record(d: Decision) -> Dict[str, Any]:
    return {'mode': d.mode.value, 'evidence': d.evidence.value,
            'recommendation': d.recommendation.value,
            'reasons': [r.value for r in d.reasons], 'source': d.source_time_ns,
            'expires': d.expires_at_ns, 'region': d.region_index, 'onset': d.episode_onset,
            'decision': d.decision_time_ns}


def motion_record(m: Optional[MotionSample]) -> Optional[List[Any]]:
    if m is None:
        return None
    return [m.stamp_ns, m.x_m, m.y_m, m.yaw_rad, m.forward_speed_mps, m.yaw_rate_radps]


def _motion(values) -> Optional[MotionSample]:
    return None if values is None else MotionSample(*values)


def replay_trace(records, config: Optional[PolicyConfig] = None) -> List[str]:
    """
    Re-run the policies on a supervisor trace; return mismatches (empty if exact).

    Each 'event' record carries the normalized policy inputs it used (frame
    regions, clipping and directions, the motion samples and the decision time),
    so the processed order can be replayed without the original messages.
    """
    policies = {m: ReassessmentPolicy(m, config) for m in MODES}
    problems = []
    for record in records:
        if record.get('t') != 'event':
            continue
        kind, now = record['kind'], record['ros']
        if kind == 'session_start':
            for policy in policies.values():
                policy.reset()
            results = [policies[m].on_tick(now) for m in MODES]
        elif kind == 'finalized':
            frame = Observation(record['frame'], tuple(
                RegionSummary(i, clipped, None if direction is None else tuple(direction))
                for i, (clipped, direction) in enumerate(record['regions'])))
            acq, dec = _motion(record['acq']), _motion(record['dec'])
            results = [policies[m].on_frame(now, frame, acq, dec) for m in MODES]
        elif kind == 'tick':
            dec = _motion(record['dec'])
            results = [policies[m].on_tick(now, dec) for m in MODES]
        else:  # provisional
            results = [policies[m].provisional(now, record['frame'], record['count'])
                       for m in MODES]
        replayed = [decision_record(d) for d in results if d is not None]
        if replayed != record['decisions']:
            problems.append(f'event {record["seq"]}: replay {replayed} != {record["decisions"]}')
    return problems


# --- Coordinator ------------------------------------------------------------------------------

@dataclass
class _Pending:
    frame: FrameRecord
    admitted: float  # steady s
    deadline: float  # steady s, inclusive
    outcome: Optional[str] = None  # set when ready; None while waiting for rays
    directions: Optional[Tuple[Tuple[float, float, float], ...]] = None
    conflicting_observation: bool = False
    rays: Any = None  # the RayFrameRecord (or error text) joined, for duplicate checks
    previewed: bool = False


@dataclass
class _EarlyRays:
    rays: Any  # RayFrameRecord, or an InputError text for a structurally invalid frame
    arrived: float
    conflict: bool = False


@dataclass
class _Session:
    number: int
    watermark: Optional[int] = None
    pending: Dict[int, _Pending] = field(default_factory=dict)
    early: Dict[int, _EarlyRays] = field(default_factory=dict)
    odometry: deque = field(default_factory=deque)
    ticked_odometry_ns: Optional[int] = None


def _material(d: Decision):
    return (d.evidence, d.recommendation, d.reasons, d.source_time_ns, d.region_index,
            d.expires_at_ns)


class ShadowCoordinator:
    """Three persistent policies behind one serialized join; see the module docstring."""

    def __init__(self, settings: Optional[CoordinatorSettings] = None,
                 config: Optional[PolicyConfig] = None,
                 trace: Optional[Callable[[Dict[str, Any]], None]] = None):
        self.settings = settings or CoordinatorSettings()
        self.config = config or PolicyConfig()
        self.policies = {m: ReassessmentPolicy(m, self.config) for m in MODES}
        self._trace = trace
        self.counts: Dict[str, int] = {}
        self.diagnostics: List[Tuple[str, str]] = []  # (key, text), drained by the node
        self.sequence = 0
        self.last_published = 0
        self.session: Optional[_Session] = None
        self._sessions = 0
        self._clock_ns: Optional[int] = None
        self._latest: Dict[Mode, Decision] = {}
        self._published: Dict[Mode, Decision] = {}
        self._last_publish_steady = -math.inf
        self._last_publish_ros: Optional[int] = None
        self._new_session_ns: Optional[int] = None
        self.last_clock_advance_steady: Optional[float] = None
        self.last_input_steady: Dict[str, float] = {}

    # -- entry points (each one serialized event) -----------------------------------------

    def on_observation(self, msg, ros_ns: Optional[int], steady: float) -> List[AdvisoryEvent]:
        events = self._begin(ros_ns, steady)
        self.last_input_steady['observation'] = steady
        events += self._drain(ros_ns, steady)  # expired joins first
        try:
            frame = frame_from_observation(msg, self.settings.camera_frame)
        except InputError as error:
            self._input('obs', None, ros_ns, steady, 'malformed', str(error))
            return _published(events + self._service(ros_ns, steady))
        session = self._session_for_inputs()
        result = self._admit(session, frame, ros_ns, steady, events)
        self._input('obs', frame.stamp_ns, ros_ns, steady, result,
                    regions=len(frame.centroids))
        return _published(events + self._service(ros_ns, steady))

    def on_rays(self, msg, ros_ns: Optional[int], steady: float) -> List[AdvisoryEvent]:
        events = self._begin(ros_ns, steady)
        self.last_input_steady['rays'] = steady
        # Deadlines first: a ray at or after its observation's deadline is late.
        events += self._drain(ros_ns, steady)
        try:
            stamp = ray_stamp(msg)
        except InputError as error:
            self._input('rays', None, ros_ns, steady, 'malformed', str(error))
            return _published(events + self._service(ros_ns, steady))
        try:
            rays: Any = rays_from_message(msg, self.settings.ray_frame, self.settings.camera_frame)
        except InputError as error:
            rays = f'invalid: {error}'
        session = self._session_for_inputs()
        result = self._join_rays(session, stamp, rays, ros_ns, steady)
        self._input('rays', stamp, ros_ns, steady, result,
                    detail=rays if isinstance(rays, str) else None)
        return _published(events + self._service(ros_ns, steady))

    def on_odometry(self, msg, ros_ns: Optional[int], steady: float) -> List[AdvisoryEvent]:
        events = self._begin(ros_ns, steady)
        self.last_input_steady['odometry'] = steady
        events += self._drain(ros_ns, steady)  # expired joins first
        try:
            sample = motion_from_odometry(msg, self.settings.odom_frame, self.settings.base_frame)
        except InputError as error:
            self._input('odom', None, ros_ns, steady, 'malformed', str(error))
            return _published(events + self._service(ros_ns, steady))
        session = self._session_for_inputs()
        history = session.odometry
        same = next((s for s in history if s.stamp_ns == sample.stamp_ns), None)
        current = self._decision_motion(session, ros_ns) if ros_ns is not None else None
        if same is not None:
            result = 'duplicate' if same == sample else 'conflicting_odometry'
        elif current is not None and sample.stamp_ns < current.stamp_ns:
            result = 'out_of_order'
        elif ros_ns is not None and sample.stamp_ns > ros_ns + self.settings.future_tolerance_ns:
            result = 'future'
        else:
            # A slightly future sample cannot supersede a still-current measurement.
            if not history or sample.stamp_ns > history[-1].stamp_ns:
                history.append(sample)
            else:
                history.insert(next(i for i, s in enumerate(history)
                                    if s.stamp_ns > sample.stamp_ns), sample)
            while len(history) > self.settings.odometry_history:
                history.popleft()
            result = 'accepted'
        self._input('odom', sample.stamp_ns, ros_ns, steady, result,
                    motion=motion_record(sample))
        return _published(events + self._service(ros_ns, steady))

    def on_housekeeping(self, ros_ns: Optional[int], steady: float) -> List[AdvisoryEvent]:
        unchanged = ros_ns is not None and ros_ns == self._clock_ns
        events = self._begin(ros_ns, steady)
        session = self.session
        if session is not None:
            ttl = self.settings.early_ray_ttl_sec
            for stamp in [s for s, e in session.early.items() if steady - e.arrived >= ttl]:
                del session.early[stamp]
                self._count('early_rays_expired', stamp)
            if unchanged and ros_ns is not None:
                for stamp, entry in list(session.pending.items()):
                    if steady >= entry.deadline and stamp > ros_ns:
                        del session.pending[stamp]
                        self._count('dropped_clock_behind', stamp)
                # No new input or simulation time. Outstanding work is bounded;
                # the first resumed event applies the original steady deadlines.
                return _published(events)
        return _published(events + self._service(ros_ns, steady, housekeeping=True))

    def on_clock_change(self, ros_ns: Optional[int], steady: float) -> List[AdvisoryEvent]:
        """Start a new session because the ROS clock source changed (e.g. to sim time)."""
        if self.session is not None:
            self._reset('clock_source_changed', ros_ns, steady)
        self._clock_ns = None
        return _published(self._begin(ros_ns, steady))

    def record_publication(self, sequence: int, ros_ns: Optional[int], steady: float) -> None:
        """Trace the ROS time immediately after the node published an event."""
        if self._trace is not None:
            self._trace({'t': 'pub', 'seq': sequence, 'ros': ros_ns, 'steady': steady})

    # -- time and sessions ------------------------------------------------------------------

    def _begin(self, ros_ns, steady) -> List[AdvisoryEvent]:
        if ros_ns is None:
            return []
        if type(ros_ns) is not int or ros_ns < 0:
            raise ValueError(f'ROS time must be a non-negative int, not {ros_ns!r}')
        if self._clock_ns is not None and ros_ns < self._clock_ns:
            self._reset('ros_time_backwards', ros_ns, steady)
        if self._clock_ns is None or ros_ns > self._clock_ns:
            self.last_clock_advance_steady = steady
        self._clock_ns = ros_ns
        if self._new_session_ns is None:  # startup, or after a reset
            return self._start_session(ros_ns, steady)
        return []

    def _session_for_inputs(self) -> _Session:
        # Inputs that arrive before the clock is available are kept for session 1.
        if self.session is None:
            self._sessions += 1
            self.session = _Session(self._sessions)
        return self.session

    def _start_session(self, ros_ns, steady) -> List[AdvisoryEvent]:
        session = self._session_for_inputs()
        while session.odometry and session.odometry[-1].stamp_ns > (
                ros_ns + self.settings.future_tolerance_ns):
            self._count('future_preclock_odometry', session.odometry.pop().stamp_ns)
        self._new_session_ns = ros_ns
        if self._trace is not None:
            self._trace({'t': 'session', 'session': session.number, 'ros': ros_ns,
                         'steady': steady})
        for policy in self.policies.values():
            policy.reset()
        decisions = tuple(self.policies[m].on_tick(ros_ns) for m in MODES)
        return [self._emit(SESSION_START, decisions, ros_ns, steady, publish=True)]

    def _reset(self, reason, ros_ns, steady) -> None:
        old = self.session
        dropped = {}
        if old is not None:
            dropped = {'pending': len(old.pending), 'early_rays': len(old.early),
                       'odometry': len(old.odometry)}
            for _ in old.pending:
                self._count('dropped_by_reset', None)
        self._count(f'reset_{reason}', None)
        self.diagnostics.append(('reset', f'new session ({reason}): cleared {dropped}'))
        if self._trace is not None:
            self._trace({'t': 'reset', 'reason': reason, 'ros': ros_ns, 'steady': steady,
                         'cleared': dropped})
        self._sessions += 1
        self.session = _Session(self._sessions)
        self._new_session_ns = None
        self.last_input_steady.clear()
        self.last_clock_advance_steady = None
        self._latest.clear()
        self._published.clear()

    # -- join -------------------------------------------------------------------------------

    def _admit(self, session, frame, ros_ns, steady, events) -> str:
        stamp = frame.stamp_ns
        if session.watermark is not None and stamp <= session.watermark:
            return self._count('duplicate_finalized' if stamp == session.watermark
                               else 'late_after_watermark', stamp)
        if ros_ns is not None and stamp > ros_ns + self.settings.future_tolerance_ns:
            return self._count('future_observation', stamp)
        entry = session.pending.get(stamp)
        if entry is not None:
            if entry.frame.content == frame.content:
                return self._count('duplicate_pending', stamp)
            entry.conflicting_observation = True
            entry.outcome, entry.directions = AMBIGUOUS, None
            return self._count('conflicting_observation', stamp)
        # Under pressure, finalize the oldest admitted frame without rays instead of erasing it.
        while len(session.pending) >= self.settings.max_pending_observations:
            oldest = min(session.pending)
            if stamp < oldest or (ros_ns is not None and stamp > ros_ns >= oldest):
                return self._count('dropped_capacity', stamp)
            victim = session.pending.pop(oldest)
            if ros_ns is not None and ros_ns >= oldest and self._new_session_ns is not None:
                if victim.conflicting_observation:
                    session.watermark = oldest
                    self._count('discarded_conflict', oldest)
                    continue
                if victim.outcome != EMPTY:
                    victim.outcome, victim.directions = CAPACITY, None
                events.append(self._finalize(session, victim, ros_ns, steady))
            else:
                self._count('dropped_capacity', oldest)
        entry = _Pending(frame, steady, steady + self.settings.join_timeout_sec)
        session.pending[stamp] = entry
        if not frame.centroids:
            entry.outcome = EMPTY
            session.early.pop(stamp, None)
            return 'admitted_empty'
        early = session.early.pop(stamp, None)
        if early is not None and steady - early.arrived >= self.settings.early_ray_ttl_sec:
            self._count('early_rays_expired', stamp)
            early = None
        if early is not None:
            self._attach(entry, early.rays, early.conflict)
            return f'admitted_{entry.outcome}'
        return 'admitted'

    def _join_rays(self, session, stamp, rays, ros_ns, steady) -> str:
        if session.watermark is not None and stamp <= session.watermark:
            return self._count('late_rays', stamp)
        entry = session.pending.get(stamp)
        if entry is not None:
            if steady >= entry.deadline:
                return self._count('late_rays', stamp)
            if entry.outcome == EMPTY or entry.outcome == AMBIGUOUS:
                return self._count('rays_unneeded', stamp)
            if entry.rays is not None:
                if entry.rays == rays:
                    return self._count('duplicate_rays', stamp)
                entry.outcome, entry.directions = AMBIGUOUS, None
                return self._count('conflicting_rays', stamp)
            self._attach(entry, rays, False)
            return entry.outcome
        if ros_ns is not None and stamp > ros_ns + self.settings.future_tolerance_ns:
            return self._count('future_rays', stamp)
        early = session.early.get(stamp)
        if early is not None and steady - early.arrived >= self.settings.early_ray_ttl_sec:
            del session.early[stamp]
            self._count('early_rays_expired', stamp)
            early = None
        if early is not None:
            if early.rays == rays:
                return self._count('duplicate_rays', stamp)
            early.conflict = True
            return self._count('conflicting_rays', stamp)
        while len(session.early) >= self.settings.max_early_rays:
            oldest = min(session.early, key=lambda s: (session.early[s].arrived, s))
            del session.early[oldest]
            self._count('early_rays_overflow', oldest)
        session.early[stamp] = _EarlyRays(rays, steady)
        return 'early'

    @staticmethod
    def _attach(entry, rays, conflict):
        entry.rays = rays
        if conflict:
            entry.outcome = AMBIGUOUS
        elif isinstance(rays, str):
            entry.outcome = RAYS_INCONSISTENT
        elif ray_mismatch(entry.frame, rays) is not None:
            entry.outcome = RAYS_INCONSISTENT
        else:
            entry.outcome, entry.directions = MATCHED, rays.directions

    def _drain(self, ros_ns, steady) -> List[AdvisoryEvent]:
        """Finalize ready frames in stamp order; the head of line waits until its deadline."""
        events: List[AdvisoryEvent] = []
        session = self.session
        if session is None:
            return events
        while session.pending:
            stamp = min(session.pending)
            entry = session.pending[stamp]
            expired = steady >= entry.deadline
            if entry.outcome is None and not expired:
                break
            if ros_ns is None or ros_ns < stamp or self._new_session_ns is None:
                if not expired:
                    break  # wait for the clock, within the deadline
                del session.pending[stamp]
                self._count('dropped_clock_unavailable' if ros_ns is None
                            else 'dropped_clock_behind', stamp)
                continue
            del session.pending[stamp]
            if entry.conflicting_observation:
                session.watermark = stamp  # retire the key; neither version is evidence
                self._count('discarded_conflict', stamp)
                continue
            if entry.outcome is None:
                entry.outcome = NO_RAYS
            events.append(self._finalize(session, entry, ros_ns, steady))
        return events

    def _finalize(self, session, entry, ros_ns, steady) -> AdvisoryEvent:
        frame = entry.frame
        acq, dec = self._acquisition_motion(session, frame.stamp_ns, ros_ns), \
            self._decision_motion(session, ros_ns)
        directions = entry.directions if entry.outcome == MATCHED else None
        regions = tuple(RegionSummary(i, clipped, None if directions is None else directions[i])
                        for i, clipped in enumerate(frame.clipped))
        observation = Observation(frame.stamp_ns, regions)
        decisions = tuple(self.policies[m].on_frame(ros_ns, observation, acq, dec)
                          for m in MODES)
        session.watermark = frame.stamp_ns
        for stamp in [s for s in session.early if s <= frame.stamp_ns]:
            del session.early[stamp]
            self._count('orphan_rays', stamp)
        if dec is not None:
            session.ticked_odometry_ns = max(dec.stamp_ns, session.ticked_odometry_ns or 0)
        self._count(f'finalized_{entry.outcome}', None)
        return self._emit(
            FINALIZED, decisions, ros_ns, steady, publish=True, frame_time=frame.stamp_ns,
            join=entry.outcome, acq=acq, dec=dec,
            extra={'regions': [[r.horizontally_clipped,
                                None if r.direction is None else list(r.direction)]
                               for r in regions],
                   'waited': steady - entry.admitted})

    # -- motion -----------------------------------------------------------------------------

    @staticmethod
    def _available(session, ros_ns):
        return [s for s in session.odometry if s.stamp_ns <= ros_ns]

    def _acquisition_motion(self, session, source_ns, ros_ns) -> Optional[MotionSample]:
        candidates = self._available(session, ros_ns)
        if not candidates:
            return None
        return min(candidates, key=lambda s: (abs(s.stamp_ns - source_ns), s.stamp_ns))

    def _decision_motion(self, session, ros_ns) -> Optional[MotionSample]:
        candidates = self._available(session, ros_ns)
        return candidates[-1] if candidates else None

    # -- servicing: joins, previews, motion ticks, due ticks, heartbeat ---------------------

    def _service(self, ros_ns, steady, housekeeping=False) -> List[AdvisoryEvent]:
        events = self._drain(ros_ns, steady)
        if ros_ns is None or self.session is None or self._new_session_ns is None:
            return events
        session = self.session
        events += self._previews(session, ros_ns, steady)
        sample = self._decision_motion(session, ros_ns)
        if sample is not None and (session.ticked_odometry_ns is None
                                   or sample.stamp_ns > session.ticked_odometry_ns):
            session.ticked_odometry_ns = sample.stamp_ns
            events += self._tick(ros_ns, steady, sample, 'odometry')
        elif self._due(ros_ns):
            events += self._tick(ros_ns, steady, None, 'due')
        elif housekeeping and steady - self._last_publish_steady \
                >= self.settings.heartbeat_period_sec \
                and self._last_publish_ros is not None and ros_ns > self._last_publish_ros:
            events += self._tick(ros_ns, steady, None, 'heartbeat', force=True)
        return events

    def _due(self, ros_ns) -> bool:
        for d in self._latest.values():
            if d.expires_at_ns is not None and ros_ns >= d.expires_at_ns:
                return True
            if d.evidence in (Evidence.FRESH_EMPTY, Evidence.FRESH_POSITIVE) and \
                    ros_ns >= d.source_time_ns + self.config.max_age_ns:
                return True
        return False

    def _tick(self, ros_ns, steady, sample, cause, force=False) -> List[AdvisoryEvent]:
        decisions = tuple(self.policies[m].on_tick(ros_ns, sample) for m in MODES)
        changed = force or any(
            m not in self._published or _material(d) != _material(self._published[m])
            for m, d in zip(MODES, decisions))
        return [self._emit(TICK, decisions, ros_ns, steady, publish=changed, dec=sample,
                           extra={'cause': cause})]

    def _previews(self, session, ros_ns, steady) -> List[AdvisoryEvent]:
        events = []
        for stamp in sorted(session.pending):
            entry = session.pending[stamp]
            if entry.previewed or entry.outcome is not None or not entry.frame.centroids:
                continue
            if steady - entry.admitted < self.settings.preview_after_sec or ros_ns < stamp:
                continue
            entry.previewed = True
            count = len(entry.frame.centroids)
            results = [self.policies[m].provisional(ros_ns, stamp, count) for m in MODES]
            decisions = tuple(d for d in results if d is not None)
            events.append(self._emit(PROVISIONAL, decisions, ros_ns, steady,
                                     publish=bool(decisions), frame_time=stamp,
                                     extra={'count': count}))
        return events

    # -- output -----------------------------------------------------------------------------

    def _emit(self, kind, decisions, ros_ns, steady, *, publish, frame_time=None, join='',
              acq=None, dec=None, extra=None) -> AdvisoryEvent:
        self.sequence += 1
        session = self._session_for_inputs()
        previous = self.last_published
        if kind != PROVISIONAL:
            for d in decisions:
                self._latest[d.mode] = d
        if publish:
            self.last_published = self.sequence
            self._last_publish_steady = steady
            self._last_publish_ros = ros_ns
            if kind != PROVISIONAL:
                for d in decisions:
                    self._published[d.mode] = d
        if self._trace is not None:
            record = {'t': 'event', 'seq': self.sequence, 'session': session.number,
                      'kind': EVENT_NAMES[kind], 'ros': ros_ns, 'steady': steady,
                      'published': publish, 'prev_pub': previous, 'frame': frame_time,
                      'join': join, 'acq': motion_record(acq), 'dec': motion_record(dec),
                      'decisions': [decision_record(d) for d in decisions]}
            record.update(extra or {})
            self._trace(record)
        return AdvisoryEvent(kind, session.number, self.sequence, previous,
                             decisions if publish else (), frame_time, join, acq, dec)

    def _count(self, key, stamp) -> str:
        self.counts[key] = self.counts.get(key, 0) + 1
        if self._trace is not None and stamp is not None and not key.startswith('finalized'):
            self._trace({'t': 'count', 'key': key, 'stamp': stamp})
        return key

    def _input(self, kind, stamp, ros_ns, steady, result, detail=None, **extra):
        if result == 'malformed':
            self._count(f'malformed_{kind}', None)
            self.diagnostics.append((f'malformed_{kind}', f'{kind} rejected: {detail}'))
        if self._trace is not None:
            record = {'t': 'in', 'kind': kind, 'stamp': stamp, 'ros': ros_ns, 'steady': steady,
                      'result': result}
            if detail is not None:
                record['detail'] = detail
            record.update(extra)
            self._trace(record)


def _published(events) -> List[AdvisoryEvent]:
    return [event for event in events if event.decisions]
