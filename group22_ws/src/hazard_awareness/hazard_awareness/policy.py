"""
Advisory thermal reassessment policy (pure Python: no ROS, Gazebo, NumPy or OpenCV).

One ``ReassessmentPolicy`` instance serves one session in one comparison mode.
It turns finalized thermal frames, measured motion and the passage of time into
an advisory ``Decision``: NO_REQUEST, MONITOR or REQUEST_REASSESSMENT. Nothing
here commands the robot; NO_REQUEST says nothing about clearance.

Usage (all times are integer simulation nanoseconds on one clock)::

    policy = ReassessmentPolicy(Mode.MOTION_DIRECTION)
    frame = Observation(source_time_ns=1_000_000_000, regions=(
        RegionSummary(index=0, horizontally_clipped=False, direction=(1.0, 0.0, 0.0)),))
    decision = policy.on_frame(1_020_000_000, frame, acquisition_motion, decision_motion)
    decision = policy.on_tick(1_150_000_000, latest_motion)   # time passes, no frame
    policy.reset()                                             # new session

Inputs, as the ROS adapter (R6.2) must supply them
---------------------------------------------------
- ``Observation``: one *finalized* frame, passed to ``on_frame`` exactly once.
  ``source_time_ns`` is the image acquisition stamp. Regions are the frame's
  regions in message order (``index`` 0..n-1, a position in this frame only,
  never an identity). ``horizontally_clipped`` is True when the bounding box
  touches the left or right image edge (``bbox_x == 0`` or
  ``bbox_x + bbox_width == image_width``); top/bottom contact is not reported.
  ``direction`` is the matched ray's unit direction in base_link (REP 103:
  x forward, y left) for that region, or None when no consistent ray frame
  was joined for the observation (missing calibration or TF, mismatched
  count, order or dimensions). A positive frame without directions is still
  valid evidence.
- ``MotionSample``: one odometry message (``/odom``, frame odom, child
  base_link): its header stamp, planar pose of base_link in odom, signed
  forward speed (twist.linear.x, m/s) and yaw rate (twist.angular.z, rad/s).
  ``acquisition_motion`` is the sample nearest the frame's acquisition time;
  ``decision_motion`` is the newest sample at the decision time. Pass None
  when no sample is available; never substitute ``/cmd_vel``.

Provisional reporting: before the ray join finishes, ``provisional`` may report
MONITOR for a fresh positive frame. It never changes state and casts no vote;
the frame is then finalized once with ``on_frame``. A frame is never amended.

Semantics (exact; see ``PolicyConfig`` for defaults and units)
---------------------------------------------------------------
- Freshness: an accepted observation is evidence for decision times in the
  half-open interval [source_time_ns, source_time_ns + max_age_ns).
  ``expires_at_ns`` is the first time it no longer counts. A source stamp after
  the decision time is rejected and does not move the watermark.
- Ordering: only a frame strictly newer than every accepted frame is a new
  decision opportunity. Duplicates (equal stamp) and older frames are rejected
  without voting; elapsed time and current motion still apply. Decision times must not
  decrease; after a clock
  reset or any backward jump the caller must ``reset()`` (a decreasing decision
  time raises ValueError). An old source stamp is never treated as a reset.
- Motion: a sample is usable when it is finite and aligned: for acquisition,
  ``|stamp - source_time| <= motion_alignment_ns`` and not after the decision
  time; for the decision, ``decision_time - motion_alignment_ns <= stamp <=
  decision_time``, and not before the acquisition sample. It is forward when
  ``forward_speed_mps > min_forward_speed_mps`` and ``|yaw_rate_radps| <=
  max_yaw_rate_radps``.
- Qualifying frame: a fresh, positive frame that meets the mode's condition
  (see ``Mode``). Directional regions are considered together; at most one
  vote per frame.
- Persistence: entry needs a qualifying current frame and ``required_votes``
  still-fresh entry votes among the last ``window_frames`` accepted opportunities whose
  source times are within ``persistence_span_ns`` of the current one.
  Opportunities are accepted frames only; a tick never adds an opportunity.
- Hysteresis (MOTION_DIRECTION): a region can start a request only within
  ``entry_half_angle_rad``. While a request is active, each new frame must
  qualify within ``maintenance_half_angle_rad`` to keep it. Every asserted
  request is supported by its current frame.
- Episode: ``episode_onset`` is True on the decision that enters
  REQUEST_REASSESSMENT. Any exit (an unsupporting frame, an empty or stale
  frame, expiry, or revocation by motion) clears the vote window, so re-entry
  needs ``required_votes`` new entry votes.
- Ticks: ``on_tick`` reports the standing advice. It can expire it, and a
  supplied decision-time motion sample can revoke an active request or renew
  its odometry validity within the source age budget. Call on_tick on odometry
  arrivals, including between camera frames. An active motion-mode request
  lapses at the earlier of thermal expiry and odometry stamp + alignment + 1 ns
  (alignment is inclusive). A sample arriving after lapse cannot bridge the gap.
  Ticks never vote or promote. A stateless provisional result is a preview only;
  serialize calls in decision-time order, and score finalized/tick outputs only.
- ``reset()``: clears votes, the active request, the standing advice, the
  stamp watermark and the decision clock.

Limits: the endpoint motion checks and the age bound only limit when an
acquisition-time bearing is reused. They do not establish the path between the
samples or bound parallax for a source of unknown range. No range, position,
identity, track, risk or safety boundary is inferred. A vertically clipped
centroid may itself be shifted. Brightness and region size are ignored.
"""
from collections import deque
from dataclasses import dataclass, replace
import enum
import math
from typing import Optional, Tuple

# Fixed choices (not experimental parameters).
DIRECTION_NORM_TOLERANCE = 1e-6  # |direction| must be 1 within this
MIN_HORIZONTAL_NORM = 0.5  # hypot(dx, dy) of a unit direction: elevation <= 60 deg
DEG = math.pi / 180.0


class Mode(enum.Enum):
    """Comparison mode: the only thing that differs is what qualifies a frame."""

    # A fresh frame with at least one region. Odometry, rays and clipping unused.
    DETECTION = 'detection'
    # DETECTION plus forward motion at acquisition and at decision.
    MOTION = 'motion'
    # MOTION plus endpoint pose change within bounds and one region with a
    # usable, horizontally unclipped bearing within the angular gate.
    MOTION_DIRECTION = 'motion_direction'


class Recommendation(enum.Enum):
    NO_REQUEST = 'no_request'
    MONITOR = 'monitor'
    REQUEST_REASSESSMENT = 'request_reassessment'


class Evidence(enum.Enum):
    NONE = 'none'  # nothing accepted since construction or reset
    FRESH_EMPTY = 'fresh_empty'  # latest accepted frame is fresh and has no regions
    FRESH_POSITIVE = 'fresh_positive'  # latest accepted frame is fresh and has regions
    STALE = 'stale'  # latest accepted frame is outside its age interval


class Reason(enum.Enum):
    """Stable explanation codes, reported in this order."""

    NO_EVIDENCE = 'no_evidence'
    EMPTY_FRAME = 'empty_frame'
    EVIDENCE_EXPIRED = 'evidence_expired'
    FRAME_DUPLICATE = 'frame_duplicate'
    FRAME_OUT_OF_ORDER = 'frame_out_of_order'
    FRAME_FROM_FUTURE = 'frame_from_future'
    # Missing inputs (unknown), as opposed to the known ineligibility below.
    MOTION_UNAVAILABLE = 'motion_unavailable'
    DIRECTION_UNAVAILABLE = 'direction_unavailable'
    # Known ineligibility.
    MOTION_STOPPED = 'motion_stopped'
    MOTION_REVERSE = 'motion_reverse'
    MOTION_TURNING = 'motion_turning'
    EXCESSIVE_ROTATION = 'excessive_rotation'
    EXCESSIVE_TRANSLATION = 'excessive_translation'
    LATERAL_CLIPPING = 'lateral_clipping'
    OFF_AXIS = 'off_axis'
    # Outcome.
    PERSISTENCE_PENDING = 'persistence_pending'
    ESCALATION_SATISFIED = 'escalation_satisfied'
    REQUEST_MAINTAINED = 'request_maintained'
    REQUEST_ENDED = 'request_ended'
    PROVISIONAL = 'provisional'


_REASON_ORDER = {reason: i for i, reason in enumerate(Reason)}


@dataclass(frozen=True)
class PolicyConfig:
    """
    Provisional development defaults for the 10 Hz thermal camera and 20 Hz odometry.

    None of these values has been validated experimentally; freeze them before
    held-out evaluation.
    """

    # Evidence age budget, all modes (ns). 3 camera periods: tolerates one lost
    # frame and the ray join delay; a stalled camera stream expires within 0.3 s.
    max_age_ns: int = 300_000_000
    # Odometry alignment (ns): one 20 Hz odometry period.
    motion_alignment_ns: int = 50_000_000
    # Forward-motion deadband (m/s); the drive's limit is 0.5 m/s.
    min_forward_speed_mps: float = 0.05
    # Gentle-turn limit (rad/s); the drive's limit is 1.0 rad/s. At 0.2 rad/s
    # the heading changes by about 3.4 deg within the age budget.
    max_yaw_rate_radps: float = 0.2
    # Directional endpoint bounds between acquisition and decision samples.
    # 5 deg exceeds a gentle turn over the age budget (about 3.4 deg); 0.20 m
    # exceeds full speed over it (0.15 m). Larger changes mean the endpoint
    # speeds missed a turn or a pose jump.
    max_heading_change_rad: float = 5.0 * DEG
    max_displacement_m: float = 0.20
    # Angular gates on |azimuth| (rad): entry inside the central half of the
    # 60 deg field of view, maintenance 5 deg wider against bearing jitter.
    entry_half_angle_rad: float = 15.0 * DEG
    maintenance_half_angle_rad: float = 20.0 * DEG
    # Persistence: required_votes of the last window_frames opportunities,
    # within persistence_span_ns of the current source time (3 frame periods).
    required_votes: int = 2
    window_frames: int = 3
    persistence_span_ns: int = 300_000_000

    def __post_init__(self):
        for name in ('max_age_ns', 'motion_alignment_ns', 'persistence_span_ns',
                     'required_votes', 'window_frames'):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f'{name} must be a positive int, not {value!r}')
        for name in ('min_forward_speed_mps', 'max_yaw_rate_radps', 'max_heading_change_rad',
                     'max_displacement_m', 'entry_half_angle_rad',
                     'maintenance_half_angle_rad'):
            value = getattr(self, name)
            if not _finite(value) or value <= 0:
                raise ValueError(f'{name} must be a positive finite number, not {value!r}')
        if self.entry_half_angle_rad > self.maintenance_half_angle_rad:
            raise ValueError('entry_half_angle_rad must not exceed maintenance_half_angle_rad')
        if self.maintenance_half_angle_rad >= math.pi / 2:
            raise ValueError('maintenance_half_angle_rad must be below pi/2')
        if self.required_votes > self.window_frames:
            raise ValueError('required_votes must not exceed window_frames')
        if self.max_heading_change_rad >= math.pi:
            raise ValueError('max_heading_change_rad must be below pi')


@dataclass(frozen=True)
class RegionSummary:
    index: int  # position in this frame's region order; not an identity
    horizontally_clipped: bool  # bbox touches the left or right image edge
    direction: Optional[Tuple[float, float, float]] = None  # matched ray, base_link

    def __post_init__(self):
        if isinstance(self.direction, list):
            object.__setattr__(self, 'direction', tuple(self.direction))


@dataclass(frozen=True)
class Observation:
    source_time_ns: int  # acquisition stamp (sim ns); 0 is valid
    regions: Tuple[RegionSummary, ...] = ()

    def __post_init__(self):
        _require_time('source_time_ns', self.source_time_ns)
        if not isinstance(self.regions, (tuple, list)):
            raise TypeError('regions must be an ordered sequence of region summaries')
        regions = tuple(self.regions)
        object.__setattr__(self, 'regions', regions)
        for position, region in enumerate(regions):
            if not isinstance(region, RegionSummary):
                raise TypeError(f'regions[{position}] is not a RegionSummary')
            if type(region.index) is not int or region.index != position:
                raise ValueError(f'regions[{position}] has index {region.index!r}; '
                                 'indices must be 0..n-1 in frame order')
            if type(region.horizontally_clipped) is not bool:
                raise TypeError(f'regions[{position}].horizontally_clipped must be a bool')


@dataclass(frozen=True)
class MotionSample:
    stamp_ns: int  # odometry header stamp (sim ns), same clock as observations
    x_m: float  # base_link position in odom
    y_m: float
    yaw_rad: float  # base_link heading in odom
    forward_speed_mps: float  # twist.linear.x in base_link, signed
    yaw_rate_radps: float  # twist.angular.z


@dataclass(frozen=True)
class Decision:
    mode: Mode
    decision_time_ns: int
    source_time_ns: Optional[int]  # latest accepted acquisition time; None if none
    evidence: Evidence
    recommendation: Recommendation
    reasons: Tuple[Reason, ...]
    region_index: Optional[int] = None  # representative region of source frame only
    expires_at_ns: Optional[int] = None  # advice lapses at this time unless renewed
    episode_onset: bool = False  # this decision entered REQUEST_REASSESSMENT


def _finite(value):
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def azimuth(direction) -> Optional[float]:
    """Return atan2(dy, dx) (rad, positive left) of a valid unit direction, else None."""
    if not isinstance(direction, (tuple, list)) or len(direction) != 3:
        return None
    if not all(_finite(c) for c in direction):
        return None
    dx, dy, dz = map(float, direction)
    if abs(math.sqrt(dx * dx + dy * dy + dz * dz) - 1.0) > DIRECTION_NORM_TOLERANCE:
        return None
    if math.hypot(dx, dy) < MIN_HORIZONTAL_NORM:
        return None
    return math.atan2(dy, dx)


def wrap_angle(angle: float) -> float:
    """Wrap to (-pi, pi]."""
    wrapped = math.remainder(angle, 2.0 * math.pi)
    return math.pi if wrapped == -math.pi else wrapped


def _require_time(name, value):
    if type(value) is not int:
        raise TypeError(f'{name} must be an int (ns), not {type(value).__name__}')
    if value < 0:
        raise ValueError(f'{name} must not be negative')


def _sorted(reasons):
    return tuple(sorted(set(reasons), key=_REASON_ORDER.__getitem__))


_MOTION_REASON = {'stopped': Reason.MOTION_STOPPED, 'reverse': Reason.MOTION_REVERSE,
                  'turning': Reason.MOTION_TURNING, 'unavailable': Reason.MOTION_UNAVAILABLE}


class ReassessmentPolicy:
    """Deterministic per-session policy; one instance per mode and run."""

    def __init__(self, mode: Mode, config: Optional[PolicyConfig] = None):
        if not isinstance(mode, Mode):
            raise TypeError(f'mode must be a Mode, not {mode!r}')
        if config is not None and not isinstance(config, PolicyConfig):
            raise TypeError('config must be a PolicyConfig')
        self.mode = mode
        self.config = config or PolicyConfig()
        self.reset()

    def reset(self) -> None:
        """Start a new session: clear votes, advice, stamps and motion history."""
        self._last_decision_ns: Optional[int] = None
        self._watermark_ns: Optional[int] = None
        self._standing: Optional[Decision] = None  # advice from the latest accepted frame
        self._votes: deque = deque(maxlen=self.config.window_frames)  # (source ns, vote)
        self._active = False
        self._support_motion: Optional[MotionSample] = None  # acquisition sample of support

    # -- public API -----------------------------------------------------------

    def on_frame(self, decision_time_ns: int, observation: Observation,
                 acquisition_motion: Optional[MotionSample] = None,
                 decision_motion: Optional[MotionSample] = None) -> Decision:
        """Evaluate one finalized frame (once per frame) at decision_time_ns."""
        if not isinstance(observation, Observation):
            raise TypeError('observation must be an Observation')
        self._advance_clock(decision_time_ns)
        source = observation.source_time_ns
        rejection = None
        if source > decision_time_ns:
            rejection = Reason.FRAME_FROM_FUTURE
        elif self._watermark_ns is not None and source == self._watermark_ns:
            rejection = Reason.FRAME_DUPLICATE
        elif self._watermark_ns is not None and source < self._watermark_ns:
            rejection = Reason.FRAME_OUT_OF_ORDER
        if rejection is not None:
            current = self.on_tick(decision_time_ns, decision_motion)
            return replace(current, reasons=_sorted(current.reasons + (rejection,)))

        self._current(decision_time_ns)  # lapse old support before applying hysteresis
        self._watermark_ns = source
        was_active = self._active
        expires = source + self.config.max_age_ns

        if decision_time_ns >= expires:  # stale on arrival: an opportunity without a vote
            self._votes.append((source, False))
            return self._settle(self._make(decision_time_ns, source, Evidence.STALE,
                                           Recommendation.NO_REQUEST,
                                           [Reason.EVIDENCE_EXPIRED]), was_active)
        if not observation.regions:
            self._votes.append((source, False))
            return self._settle(self._make(decision_time_ns, source, Evidence.FRESH_EMPTY,
                                           Recommendation.NO_REQUEST, [Reason.EMPTY_FRAME]),
                                was_active)

        motion_reasons = self._motion_reasons(source, decision_time_ns,
                                              acquisition_motion, decision_motion)
        entry_ok, entry_index, entry_reasons = self._region_support(
            observation, self.config.entry_half_angle_rad)
        entry_vote = not motion_reasons and entry_ok
        self._votes.append((source, entry_vote))

        request_expiry = expires
        if self.mode is not Mode.DETECTION and not motion_reasons and decision_motion is not None:
            request_expiry = min(expires, self._motion_expiry(decision_motion))
        if was_active:
            keep_ok, index, region_reasons = self._region_support(
                observation, self.config.maintenance_half_angle_rad)
            if not motion_reasons and keep_ok:
                self._support_motion = acquisition_motion
                return self._settle(self._make(
                    decision_time_ns, source, Evidence.FRESH_POSITIVE,
                    Recommendation.REQUEST_REASSESSMENT, [Reason.REQUEST_MAINTAINED],
                    index, request_expiry), was_active)
            return self._settle(self._make(
                decision_time_ns, source, Evidence.FRESH_POSITIVE, Recommendation.MONITOR,
                motion_reasons + region_reasons, index, expires), was_active)

        if entry_vote:
            votes = sum(1 for stamp, vote in self._votes
                        if vote and source - stamp <= self.config.persistence_span_ns
                        and decision_time_ns - stamp < self.config.max_age_ns)
            if votes >= self.config.required_votes:
                self._support_motion = acquisition_motion
                return self._settle(self._make(
                    decision_time_ns, source, Evidence.FRESH_POSITIVE,
                    Recommendation.REQUEST_REASSESSMENT, [Reason.ESCALATION_SATISFIED],
                    entry_index, request_expiry), was_active)
            reasons = [Reason.PERSISTENCE_PENDING]
        else:
            reasons = motion_reasons + entry_reasons
        return self._settle(self._make(
            decision_time_ns, source, Evidence.FRESH_POSITIVE, Recommendation.MONITOR,
            reasons, entry_index, expires), was_active)

    def on_tick(self, decision_time_ns: int,
                decision_motion: Optional[MotionSample] = None) -> Decision:
        """
        Advance time without a frame.

        The standing advice can expire, and a supplied motion sample can revoke an
        active request in the motion modes. A tick never votes or promotes.
        """
        self._advance_clock(decision_time_ns)
        current = self._current(decision_time_ns)
        if (decision_motion is None or not self._active or self.mode is Mode.DETECTION
                or current.recommendation is not Recommendation.REQUEST_REASSESSMENT):
            return current
        reasons = self._motion_reasons(current.source_time_ns, decision_time_ns,
                                       self._support_motion, decision_motion,
                                       acquisition_checked=True)
        if not reasons:
            expires = min(current.source_time_ns + self.config.max_age_ns,
                          self._motion_expiry(decision_motion))
            renewed = replace(current, expires_at_ns=expires)
            self._standing = renewed
            return renewed
        revoked = replace(current, recommendation=Recommendation.MONITOR,
                          reasons=_sorted(reasons + [Reason.REQUEST_ENDED]),
                          expires_at_ns=current.source_time_ns + self.config.max_age_ns)
        self._standing = replace(revoked, episode_onset=False)
        self._end_episode()
        return revoked

    def provisional(self, decision_time_ns: int, source_time_ns: int,
                    region_count: int) -> Optional[Decision]:
        """
        Return an immediate MONITOR for a fresh positive frame before it is finalized.

        Does not change state or vote, and does not advance the decision clock.
        Returns None when there is nothing new to report provisionally: no
        regions, a frame on_frame would reject or that is already stale, or a
        request is still active (it stands until the finalized frame or expiry).
        """
        _require_time('decision_time_ns', decision_time_ns)
        _require_time('source_time_ns', source_time_ns)
        if type(region_count) is not int or region_count < 0:
            raise ValueError('region_count must be a non-negative int')
        if self._last_decision_ns is not None and decision_time_ns < self._last_decision_ns:
            raise ValueError('decision time went backwards; call reset() for a new session')
        expires = source_time_ns + self.config.max_age_ns
        standing = self._standing
        request_stands = (self._active and standing is not None
                          and standing.expires_at_ns is not None
                          and decision_time_ns < standing.expires_at_ns)
        if (region_count == 0 or source_time_ns > decision_time_ns
                or decision_time_ns >= expires or request_stands
                or (self._watermark_ns is not None and source_time_ns <= self._watermark_ns)):
            return None
        return Decision(self.mode, decision_time_ns, source_time_ns, Evidence.FRESH_POSITIVE,
                        Recommendation.MONITOR, (Reason.PROVISIONAL,), None, expires)

    # -- internals ------------------------------------------------------------

    def _motion_expiry(self, motion):
        return motion.stamp_ns + self.config.motion_alignment_ns + 1

    def _advance_clock(self, decision_time_ns):
        _require_time('decision_time_ns', decision_time_ns)
        if self._last_decision_ns is not None and decision_time_ns < self._last_decision_ns:
            raise ValueError('decision time went backwards; call reset() for a new session')
        self._last_decision_ns = decision_time_ns

    def _make(self, decision_time_ns, source, evidence, recommendation, reasons,
              index=None, expires=None):
        return Decision(self.mode, decision_time_ns, source, evidence, recommendation,
                        _sorted(reasons), index,
                        expires if recommendation is not Recommendation.NO_REQUEST else None)

    def _settle(self, decision, was_active):
        """Record a frame decision as the standing advice and update the episode."""
        if decision.recommendation is Recommendation.REQUEST_REASSESSMENT:
            if not was_active:
                decision = replace(decision, episode_onset=True)
                self._active = True
        elif was_active:
            decision = replace(decision, reasons=_sorted(decision.reasons
                                                         + (Reason.REQUEST_ENDED,)))
            self._end_episode()
        self._standing = replace(decision, episode_onset=False)
        return decision

    def _end_episode(self):
        self._active = False
        self._support_motion = None
        self._votes.clear()

    def _current(self, decision_time_ns):
        """Return the standing advice at decision_time_ns, expiring it if due."""
        standing = self._standing
        if standing is None:
            return Decision(self.mode, decision_time_ns, None, Evidence.NONE,
                            Recommendation.NO_REQUEST, (Reason.NO_EVIDENCE,))
        if standing.evidence is not Evidence.STALE and \
                decision_time_ns >= standing.source_time_ns + self.config.max_age_ns:
            reasons = [Reason.EVIDENCE_EXPIRED]
            if self._active:
                reasons.append(Reason.REQUEST_ENDED)
                self._end_episode()
            standing = self._make(decision_time_ns, standing.source_time_ns, Evidence.STALE,
                                  Recommendation.NO_REQUEST, reasons)
            self._standing = replace(standing, reasons=(Reason.EVIDENCE_EXPIRED,))
            return standing
        if self._active and decision_time_ns >= standing.expires_at_ns:
            self._end_episode()
            standing = replace(standing, decision_time_ns=decision_time_ns,
                               recommendation=Recommendation.MONITOR,
                               reasons=(Reason.MOTION_UNAVAILABLE, Reason.REQUEST_ENDED),
                               expires_at_ns=standing.source_time_ns + self.config.max_age_ns)
            self._standing = replace(standing, reasons=(Reason.MOTION_UNAVAILABLE,))
            return standing
        return replace(standing, decision_time_ns=decision_time_ns, episode_onset=False)

    def _motion_reasons(self, source, decision_time_ns, acquisition, decision,
                        acquisition_checked=False):
        """Return motion problems for this mode ([] when the motion condition holds)."""
        if self.mode is Mode.DETECTION:
            return []
        reasons = []
        if acquisition_checked and acquisition is not None:
            acq_state = 'forward'  # validated when the supporting frame was accepted
        else:
            acq_state = self._classify(acquisition, source, decision_time_ns,
                                       aligned_to='acquisition')
        dec_state = self._classify(decision, decision_time_ns, decision_time_ns,
                                   aligned_to='decision')
        for state in (acq_state, dec_state):
            if state != 'forward':
                reasons.append(_MOTION_REASON[state])
        if acq_state != 'unavailable' and dec_state != 'unavailable' \
                and decision.stamp_ns < acquisition.stamp_ns:
            reasons.append(Reason.MOTION_UNAVAILABLE)  # not comparable
        if self.mode is Mode.MOTION_DIRECTION and acquisition is not None \
                and decision is not None and acq_state != 'unavailable' \
                and dec_state != 'unavailable':
            delta = wrap_angle(decision.yaw_rad) - wrap_angle(acquisition.yaw_rad)
            heading = abs(wrap_angle(delta))
            if heading > self.config.max_heading_change_rad:
                reasons.append(Reason.EXCESSIVE_ROTATION)
            if math.hypot(decision.x_m - acquisition.x_m, decision.y_m - acquisition.y_m) \
                    > self.config.max_displacement_m:
                reasons.append(Reason.EXCESSIVE_TRANSLATION)
        return reasons

    def _classify(self, sample, reference_ns, decision_time_ns, aligned_to):
        if not isinstance(sample, MotionSample) or type(sample.stamp_ns) is not int \
                or sample.stamp_ns < 0:
            return 'unavailable'
        values = (sample.x_m, sample.y_m, sample.yaw_rad, sample.forward_speed_mps,
                  sample.yaw_rate_radps)
        if not all(_finite(v) for v in values):
            return 'unavailable'
        tolerance = self.config.motion_alignment_ns
        if sample.stamp_ns > decision_time_ns:
            return 'unavailable'  # from the future
        if aligned_to == 'acquisition' and abs(sample.stamp_ns - reference_ns) > tolerance:
            return 'unavailable'
        if aligned_to == 'decision' and decision_time_ns - sample.stamp_ns > tolerance:
            return 'unavailable'  # too old to count as current
        if abs(sample.yaw_rate_radps) > self.config.max_yaw_rate_radps:
            return 'turning'
        if sample.forward_speed_mps < -self.config.min_forward_speed_mps:
            return 'reverse'
        if sample.forward_speed_mps <= self.config.min_forward_speed_mps:
            return 'stopped'
        return 'forward'

    def _region_support(self, observation, half_angle):
        """
        Return (qualifies, representative index, reasons) for the frame's regions.

        DETECTION and MOTION need any region (representative: index 0).
        MOTION_DIRECTION needs a region with a usable, horizontally unclipped
        bearing within half_angle; the representative is the smallest |azimuth|,
        then the lowest index.
        """
        if self.mode is not Mode.MOTION_DIRECTION:
            return True, observation.regions[0].index, []
        best = None
        reasons = []
        for region in observation.regions:
            bearing = azimuth(region.direction) if region.direction is not None else None
            if bearing is None:
                reasons.append(Reason.DIRECTION_UNAVAILABLE)
            elif region.horizontally_clipped:
                reasons.append(Reason.LATERAL_CLIPPING)
            elif abs(bearing) > half_angle:
                reasons.append(Reason.OFF_AXIS)
            elif best is None or abs(bearing) < best[0]:
                best = (abs(bearing), region.index)
        if best is None:
            return False, None, reasons
        return True, best[1], []
