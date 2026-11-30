"""Advisory thermal reassessment policy (pure Python); nothing here commands the robot."""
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
    # Acquisition alignment (ns): one 20 Hz odometry period between the frame's
    # acquisition stamp and the sample that describes motion at acquisition.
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
    # Current-motion freshness (ns): the maximum age, at the decision time, of
    # the sample that describes current motion. 1.5 odometry periods, so one
    # 20 Hz sample processed shortly after its successor's stamp is not a gap.
    # Separate from motion_alignment_ns (last field, so positional meanings of
    # the fields above are unchanged).
    current_motion_freshness_ns: int = 75_000_000

    def __post_init__(self):
        for name in ('max_age_ns', 'motion_alignment_ns', 'persistence_span_ns',
                     'required_votes', 'window_frames', 'current_motion_freshness_ns'):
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
        return motion.stamp_ns + self.config.current_motion_freshness_ns + 1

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
        if sample.stamp_ns > decision_time_ns:
            return 'unavailable'  # from the future
        if aligned_to == 'acquisition' and \
                abs(sample.stamp_ns - reference_ns) > self.config.motion_alignment_ns:
            return 'unavailable'
        if aligned_to == 'decision' and \
                decision_time_ns - sample.stamp_ns > self.config.current_motion_freshness_ns:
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
