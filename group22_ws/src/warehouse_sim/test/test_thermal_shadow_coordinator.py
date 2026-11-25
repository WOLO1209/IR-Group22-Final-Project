"""Deterministic tests of the shadow supervisor's coordinator (no ROS graph needed)."""
import math
from types import SimpleNamespace as NS

import pytest

pytest.importorskip('hazard_awareness')

from dataclasses import asdict  # noqa: E402,I100

from hazard_awareness import (  # noqa: E402
    Evidence,
    Mode,
    MotionSample,
    Observation,
    PolicyConfig,
    Reason,
    ReassessmentPolicy,
    Recommendation,
    RegionSummary,
)
from warehouse_sim.thermal_shadow_coordinator import (  # noqa: E402
    CoordinatorSettings,
    FINALIZED,
    LEGACY_POLICY_CONFIG,
    motion_from_odometry,
    PROVISIONAL,
    replay_trace,
    SESSION_START,
    ShadowCoordinator,
    TICK,
)

MS = 1_000_000
REQ = Recommendation.REQUEST_REASSESSMENT
MON = Recommendation.MONITOR
NO = Recommendation.NO_REQUEST
MODES = (Mode.DETECTION, Mode.MOTION, Mode.MOTION_DIRECTION)

CENTRED = (155, 100, 10, 40)  # centroid (159.5, 119.5), no edge
LEFT_EDGE = (0, 100, 4, 10)  # touches the left edge: horizontally clipped
TOP_EDGE = (150, 0, 10, 10)  # touches the top edge only: not horizontally clipped


# --- Message builders (duck-typed like the generated messages) ------------------------------

def stamp(ns):
    return NS(sec=ns // 1_000_000_000, nanosec=ns % 1_000_000_000)


def region(x, y, w, h, width=320, height=240):
    return NS(bbox_x=x, bbox_y=y, bbox_width=w, bbox_height=h,
              centroid_x=x + (w - 1) / 2, centroid_y=y + (h - 1) / 2, area_px=w * h,
              mean_intensity=200.0, max_intensity=200,
              touches_image_boundary=x == 0 or y == 0 or x + w == width or y + h == height)


def obs(ns, *boxes, frame='thermal_link', width=320, height=240):
    regions = [region(*b, width=width, height=height) for b in boxes]
    return NS(header=NS(stamp=stamp(ns), frame_id=frame), image_width=width,
              image_height=height, threshold=155, min_area_px=1, connectivity=8,
              hot_pixel_count=sum(r.area_px for r in regions), regions=regions)


def rays(observation, *bearings_deg, frame='base_link', source='thermal_link'):
    items = []
    for i, (r, b) in enumerate(zip(observation.regions, bearings_deg)):
        a = math.radians(b)
        items.append(NS(region_index=i, centroid_x=r.centroid_x, centroid_y=r.centroid_y,
                        touches_image_boundary=r.touches_image_boundary,
                        origin=NS(x=0.185, y=-0.04, z=0.13),
                        direction=NS(x=math.cos(a), y=math.sin(a), z=0.0)))
    return NS(header=NS(stamp=observation.header.stamp, frame_id=frame), source_frame_id=source,
              image_width=observation.image_width, image_height=observation.image_height,
              rays=items)


def odom(ns, v=0.3, w=0.0, x=None, y=0.0, yaw=0.0, frame='odom', child='base_link'):
    x = v * ns / 1e9 if x is None else x
    return NS(header=NS(stamp=stamp(ns), frame_id=frame), child_frame_id=child,
              pose=NS(pose=NS(position=NS(x=float(x), y=float(y), z=0.0),
                              orientation=NS(x=0.0, y=0.0, z=math.sin(yaw / 2),
                                             w=math.cos(yaw / 2)))),
              twist=NS(twist=NS(linear=NS(x=float(v), y=0.0, z=0.0),
                                angular=NS(x=0.0, y=0.0, z=float(w)))))


class Rig:
    """A coordinator, its trace and a controllable steady clock."""

    def __init__(self, config=None, **settings):
        self.trace = []
        self.c = ShadowCoordinator(CoordinatorSettings(**settings), config,
                                   trace=self.trace.append)
        self.steady = 100.0
        self.events = []

    def _run(self, method, msg, ros, steady):
        if steady is not None:
            self.steady = steady
        args = (ros, self.steady) if msg is None else (msg, ros, self.steady)
        events = getattr(self.c, method)(*args)
        self.events += events
        return events

    def obs(self, msg, ros, steady=None):
        return self._run('on_observation', msg, ros, steady)

    def rays(self, msg, ros, steady=None):
        return self._run('on_rays', msg, ros, steady)

    def odom(self, msg, ros, steady=None):
        return self._run('on_odometry', msg, ros, steady)

    def tick(self, ros, steady=None):
        return self._run('on_housekeeping', None, ros, steady)

    def frame(self, ns, *boxes, bearings=None, delay=20 * MS, rays_too=True):
        """Deliver an observation and (unless rays_too is False) its rays, delay ns later."""
        o = obs(ns, *boxes)
        out = self.obs(o, ns + delay)
        if rays_too:
            out += self.rays(rays(o, *(bearings or [0.0] * len(boxes))), ns + delay)
        return [e for e in out if e.kind == FINALIZED]

    def finalized(self):
        return [e for e in self.events if e.kind == FINALIZED]


def by_mode(event):
    return {d.mode: d for d in event.decisions}


def recs(event):
    d = by_mode(event)
    return tuple(d[m].recommendation for m in MODES)


def forward(rig, start_ns, end_ns, v=0.3, w=0.0):
    for t in range(start_ns, end_ns + 1, 50 * MS):
        rig.odom(odom(t, v=v, w=w), t + 2 * MS)


def drive(rig, end_ms, frames, delay_ms=5, bearing=0.0, with_rays=True, box=CENTRED,
          steady_step=0.05):
    """Forward odometry every 50 ms (processed at its own stamp) and frames at the given times."""
    for t in range(0, end_ms + 1, 50):
        rig.odom(odom(t * MS), t * MS, steady=10.0 + t / 1000)
        if t in frames:
            o = obs(t * MS, box)
            rig.obs(o, (t + delay_ms) * MS, steady=10.0 + (t + delay_ms) / 1000)
            if with_rays:
                rig.rays(rays(o, bearing), (t + delay_ms) * MS,
                         steady=10.0 + (t + delay_ms) / 1000)
            else:
                rig.tick((t + delay_ms + 1) * MS, steady=10.0 + (t + delay_ms) / 1000 + 0.2)


# --- Join: arrival orders, missing and mismatched rays ------------------------------------------

def test_startup_publishes_one_session_start_for_each_mode():
    rig = Rig()
    (event,) = rig.tick(0)
    assert event.kind == SESSION_START and event.session == 1 and event.sequence == 1
    assert [d.mode for d in event.decisions] == list(MODES)
    assert all(d.evidence is Evidence.NONE and d.recommendation is NO
               and d.reasons == (Reason.NO_EVIDENCE,) and d.decision_time_ns == 0
               for d in event.decisions)


@pytest.mark.parametrize('ray_first', [False, True])
def test_either_arrival_order_finalizes_once_with_directions(ray_first):
    rig = Rig()
    rig.tick(0)
    o = obs(100 * MS, CENTRED)
    if ray_first:
        assert not [e for e in rig.rays(rays(o, 3.0), 105 * MS) if e.kind == FINALIZED]
        out = rig.obs(o, 110 * MS)
    else:
        assert not [e for e in rig.obs(o, 105 * MS) if e.kind == FINALIZED]
        out = rig.rays(rays(o, 3.0), 110 * MS)
    (event,) = [e for e in out if e.kind == FINALIZED]
    assert event.join_outcome == 'matched' and event.frame_time_ns == 100 * MS
    assert {d.decision_time_ns for d in event.decisions} == {110 * MS}
    assert {d.source_time_ns for d in event.decisions} == {100 * MS}
    md = by_mode(event)[Mode.MOTION_DIRECTION]
    assert md.region_index == 0 and Reason.DIRECTION_UNAVAILABLE not in md.reasons
    rig.rays(rays(o, 3.0), 120 * MS)  # a repeat cannot make a second opportunity
    rig.tick(130 * MS, steady=200.0)
    assert len(rig.finalized()) == 1


def test_missing_rays_finalize_at_the_inclusive_deadline_without_directions():
    rig = Rig(join_timeout_sec=0.1)
    rig.tick(0)
    rig.obs(obs(100 * MS, CENTRED), 105 * MS, steady=10.0)
    assert not [e for e in rig.tick(150 * MS, steady=10.0999) if e.kind == FINALIZED]
    (event,) = [e for e in rig.tick(160 * MS, steady=10.1) if e.kind == FINALIZED]
    assert event.join_outcome == 'no_rays' and event.decisions[0].decision_time_ns == 160 * MS
    d = by_mode(event)
    assert d[Mode.MOTION_DIRECTION].reasons == (Reason.MOTION_UNAVAILABLE,
                                                Reason.DIRECTION_UNAVAILABLE)
    assert d[Mode.MOTION].reasons == (Reason.MOTION_UNAVAILABLE,)
    assert d[Mode.DETECTION].reasons == (Reason.PERSISTENCE_PENDING,)


def test_ray_arriving_exactly_at_the_deadline_is_late_and_not_joined():
    rig = Rig(join_timeout_sec=0.1)
    rig.tick(0)
    o = obs(100 * MS, CENTRED)
    rig.obs(o, 105 * MS, steady=10.0)
    out = rig.rays(rays(o, 0.0), 150 * MS, steady=10.1)
    (event,) = [e for e in out if e.kind == FINALIZED]
    assert event.join_outcome == 'no_rays'
    assert rig.c.counts['late_rays'] == 1
    assert len(rig.finalized()) == 1


def test_forward_stream_with_late_rays_keeps_two_modes_and_explains_the_third():
    rig = Rig()
    rig.tick(0)
    drive(rig, 300, (100, 200, 300), with_rays=False)
    last = rig.finalized()[-1]
    assert [e.join_outcome for e in rig.finalized()] == ['no_rays'] * 3
    assert recs(last)[:2] == (REQ, REQ) and recs(last)[2] is MON
    assert Reason.DIRECTION_UNAVAILABLE in by_mode(last)[Mode.MOTION_DIRECTION].reasons


@pytest.mark.parametrize('spoil', [
    lambda r: setattr(r, 'rays', r.rays[:1]),  # one ray for two regions
    lambda r: setattr(r.rays[1], 'centroid_x', r.rays[1].centroid_x + 1.0),
    lambda r: setattr(r.rays[1], 'touches_image_boundary', True),
    lambda r: setattr(r.rays[1], 'region_index', 0),
    lambda r: setattr(r.rays[0].direction, 'x', 2.0),  # not unit length
    lambda r: setattr(r.rays[0].origin, 'z', math.nan),
    lambda r: setattr(r.header, 'frame_id', 'odom'),
    lambda r: setattr(r, 'source_frame_id', 'camera_link'),
    lambda r: setattr(r, 'image_width', 640),
])
def test_inconsistent_ray_frame_gives_no_directions_at_all(spoil):
    rig = Rig()
    rig.tick(0)
    forward(rig, 0, 100 * MS)
    o = obs(100 * MS, CENTRED, (200, 100, 10, 10))
    r = rays(o, 0.0, 1.0)
    spoil(r)
    rig.obs(o, 105 * MS)
    (event,) = [e for e in rig.rays(r, 106 * MS) if e.kind == FINALIZED]
    assert event.join_outcome == 'rays_inconsistent'
    md = by_mode(event)[Mode.MOTION_DIRECTION]
    assert Reason.DIRECTION_UNAVAILABLE in md.reasons and md.region_index is None
    regions = [rec for rec in rig.trace if rec.get('kind') == 'finalized'][-1]['regions']
    assert all(direction is None for _, direction in regions)  # nothing salvaged


@pytest.mark.parametrize('box, clipped', [(LEFT_EDGE, True), ((316, 100, 4, 10), True),
                                          (TOP_EDGE, False), ((150, 230, 10, 10), False)])
def test_only_left_or_right_contact_is_horizontal_clipping(box, clipped):
    rig = Rig()
    rig.tick(0)
    forward(rig, 0, 100 * MS)
    rig.frame(100 * MS, box)
    regions = [rec for rec in rig.trace if rec.get('kind') == 'finalized'][-1]['regions']
    assert regions[0][0] is clipped
    reasons = by_mode(rig.finalized()[-1])[Mode.MOTION_DIRECTION].reasons
    assert (Reason.LATERAL_CLIPPING in reasons) is clipped


# --- Observation validation, empty frames, duplicates, order ---------------------------------

@pytest.mark.parametrize('spoil', [
    lambda o: setattr(o.regions[0], 'centroid_x', 400.0),  # outside its bbox
    lambda o: setattr(o.regions[0], 'touches_image_boundary', True),  # inconsistent flag
    lambda o: setattr(o.regions[0], 'bbox_x', 315),  # extends outside the image
    lambda o: setattr(o.header, 'frame_id', 'camera_link'),
    lambda o: setattr(o, 'image_width', 0),
    lambda o: setattr(o.header.stamp, 'nanosec', 1_000_000_000),
])
def test_malformed_observation_is_rejected_and_counted(spoil):
    rig = Rig()
    rig.tick(0)
    o = obs(100 * MS, CENTRED)
    spoil(o)
    assert rig.obs(o, 105 * MS) == []
    assert rig.c.counts['malformed_obs'] == 1 and rig.c.diagnostics
    rig.tick(500 * MS, steady=200.0)
    assert rig.finalized() == []


def test_valid_empty_frame_finalizes_at_once_and_its_late_empty_ray_is_ignored():
    rig = Rig()
    rig.tick(0)
    o = obs(100 * MS)
    (event,) = [e for e in rig.obs(o, 105 * MS) if e.kind == FINALIZED]
    assert event.join_outcome == 'empty'
    assert all(d.evidence is Evidence.FRESH_EMPTY and d.recommendation is NO
               for d in event.decisions)
    assert [e for e in rig.rays(rays(o), 110 * MS) if e.kind == FINALIZED] == []
    assert rig.c.counts['late_rays'] == 1 and len(rig.finalized()) == 1


def test_duplicates_late_and_future_observations_never_rewind_or_poison():
    rig = Rig()
    rig.tick(0)
    o = obs(200 * MS, CENTRED)
    rig.obs(o, 205 * MS)
    rig.obs(o, 206 * MS)  # identical, pending
    rig.rays(rays(o, 0.0), 207 * MS)
    rig.obs(o, 208 * MS)  # identical, finalized
    rig.obs(obs(100 * MS, CENTRED), 209 * MS)  # older, unseen, after the watermark
    rig.obs(obs(900 * MS, CENTRED), 210 * MS)  # clearly future (> 0.5 s ahead)
    counts = rig.c.counts
    assert (counts['duplicate_pending'], counts['duplicate_finalized'],
            counts['late_after_watermark'], counts['future_observation']) == (1, 1, 1, 1)
    assert [e.frame_time_ns for e in rig.finalized()] == [200 * MS]
    rig.frame(300 * MS, CENTRED)  # the rejected future stamp left the watermark alone
    assert [e.frame_time_ns for e in rig.finalized()] == [200 * MS, 300 * MS]


def test_conflicting_duplicate_observation_makes_the_stamp_ambiguous():
    rig = Rig()
    rig.tick(0)
    rig.obs(obs(100 * MS, CENTRED), 105 * MS)
    out = rig.obs(obs(100 * MS, CENTRED, (200, 100, 10, 10)), 106 * MS)
    assert not any(e.kind == FINALIZED for e in out)
    assert rig.c.counts['discarded_conflict'] == 1
    assert rig.frame(100 * MS, CENTRED) == []  # a third copy cannot vote
    assert recs(rig.frame(200 * MS, CENTRED)[0]) == (MON, MON, MON)


def test_conflicting_ray_frames_for_one_stamp_are_never_used():
    rig = Rig()
    rig.tick(0)
    o = obs(100 * MS, CENTRED)
    rig.rays(rays(o, 0.0), 101 * MS)
    rig.rays(rays(o, 10.0), 102 * MS)
    (event,) = [e for e in rig.obs(o, 105 * MS) if e.kind == FINALIZED]
    assert event.join_outcome == 'ambiguous'


def test_ready_frames_drain_in_stamp_order_behind_a_bounded_head_of_line_wait():
    rig = Rig(join_timeout_sec=0.1)
    rig.tick(0)
    first, second = obs(100 * MS, CENTRED), obs(200 * MS, CENTRED)
    rig.obs(first, 105 * MS, steady=10.0)
    rig.obs(second, 205 * MS, steady=10.05)
    assert [e for e in rig.rays(rays(second, 0.0), 206 * MS, steady=10.06)
            if e.kind == FINALIZED] == []
    out = rig.tick(250 * MS, steady=10.1)
    assert [(e.frame_time_ns, e.join_outcome) for e in out if e.kind == FINALIZED] == [
        (100 * MS, 'no_rays'), (200 * MS, 'matched')]


def test_buffer_pressure_finalizes_the_oldest_without_directions_instead_of_erasing():
    rig = Rig(max_pending_observations=2)
    rig.tick(0)
    rig.obs(obs(100 * MS, CENTRED), 105 * MS)
    rig.obs(obs(200 * MS, CENTRED), 205 * MS)
    out = rig.obs(obs(300 * MS, CENTRED), 305 * MS)
    (event,) = [e for e in out if e.kind == FINALIZED]
    assert (event.frame_time_ns, event.join_outcome) == (100 * MS, 'capacity')
    assert 'dropped_capacity' not in rig.c.counts


def test_early_ray_cache_is_bounded():
    rig = Rig(max_early_rays=2)
    rig.tick(0)
    for t in (100, 200, 300):
        rig.rays(rays(obs(t * MS, CENTRED), 0.0), (t + 1) * MS)
    assert rig.c.counts['early_rays_overflow'] == 1
    assert sorted(rig.c.session.early) == [200 * MS, 300 * MS]


def test_one_finalized_event_per_observation_with_shared_times_across_modes():
    rig = Rig()
    rig.tick(0)
    drive(rig, 500, (100, 200, 300, 400, 500))
    events = rig.finalized()
    assert [e.frame_time_ns for e in events] == [t * MS for t in range(100, 600, 100)]
    sequences = [e.sequence for e in events]
    assert len(set(sequences)) == len(sequences)
    for e in events:
        assert len(e.decisions) == 3
        assert len({(d.decision_time_ns, d.source_time_ns) for d in e.decisions}) == 1
    assert sum(d.episode_onset for e in events for d in e.decisions) == 3  # one per mode


# --- Odometry -------------------------------------------------------------------------------

def test_acquisition_motion_is_the_causally_nearest_sample_with_earlier_tie_break():
    rig = Rig()
    rig.tick(0)
    rig.odom(odom(80 * MS), 81 * MS)
    rig.odom(odom(120 * MS), 121 * MS)  # equidistant from 100 ms: earlier wins
    rig.odom(odom(130 * MS), 131 * MS)
    o = obs(100 * MS, CENTRED)
    rig.obs(o, 135 * MS)
    (event,) = rig.rays(rays(o, 0.0), 136 * MS)[-1:]
    assert event.acquisition_motion.stamp_ns == 80 * MS
    assert event.decision_motion.stamp_ns == 130 * MS


def test_a_sample_after_acquisition_but_received_before_decision_can_be_used():
    rig = Rig()
    rig.tick(0)
    rig.odom(odom(40 * MS), 41 * MS)
    rig.odom(odom(110 * MS), 111 * MS)
    o = obs(100 * MS, CENTRED)
    rig.obs(o, 112 * MS)
    event = [e for e in rig.rays(rays(o, 0.0), 113 * MS) if e.kind == FINALIZED][0]
    assert event.acquisition_motion.stamp_ns == 110 * MS


def test_odometry_ahead_of_the_clock_is_not_used_until_ros_time_reaches_it():
    rig = Rig()
    rig.tick(0)
    rig.odom(odom(90 * MS), 91 * MS)
    rig.odom(odom(140 * MS), 105 * MS)  # 35 ms ahead of the clock: kept, not yet usable
    o = obs(100 * MS, CENTRED)
    rig.obs(o, 106 * MS)
    event = [e for e in rig.rays(rays(o, 0.0), 107 * MS) if e.kind == FINALIZED][0]
    assert event.decision_motion.stamp_ns == 90 * MS
    rig.tick(140 * MS)
    ticks = [r for r in rig.trace if r.get('kind') == 'tick']
    assert ticks[-1]['dec'][0] == 140 * MS and ticks[-1]['ros'] == 140 * MS


@pytest.mark.parametrize('msg, reason', [
    (odom(100 * MS, frame='map'), 'malformed'),
    (odom(100 * MS, child='thermal_link'), 'malformed'),
    (odom(100 * MS, v=math.nan), 'malformed'),
    (odom(100 * MS, w=math.inf), 'malformed'),
    (odom(900 * MS), 'future'),
])
def test_malformed_and_clearly_future_odometry_is_rejected(msg, reason):
    rig = Rig()
    rig.tick(0)
    rig.odom(msg, 105 * MS)
    record = [r for r in rig.trace if r.get('t') == 'in'][-1]
    assert record['result'] == reason
    assert not rig.c.session.odometry


def test_non_unit_quaternion_is_rejected():
    msg = odom(100 * MS)
    msg.pose.pose.orientation.w = 0.5
    with pytest.raises(ValueError):
        motion_from_odometry(msg, 'odom', 'base_link')


def test_a_delayed_older_sample_never_replaces_newer_motion():
    rig = Rig()
    rig.tick(0)
    rig.odom(odom(100 * MS, v=0.3), 101 * MS)
    rig.odom(odom(80 * MS, v=0.0), 102 * MS)
    rig.odom(odom(100 * MS, v=0.0), 103 * MS)
    assert [s.stamp_ns for s in rig.c.session.odometry] == [100 * MS]
    assert [r['result'] for r in rig.trace if r.get('t') == 'in'][-2:] == [
        'out_of_order', 'conflicting_odometry']


def test_yaw_is_derived_from_the_quaternion_and_wraps():
    sample = motion_from_odometry(odom(0, yaw=math.pi - 0.01), 'odom', 'base_link')
    assert sample.yaw_rad == pytest.approx(math.pi - 0.01)
    sample = motion_from_odometry(odom(0, yaw=-math.pi + 0.01), 'odom', 'base_link')
    assert sample.yaw_rad == pytest.approx(-math.pi + 0.01)


@pytest.mark.parametrize('early_ns, motion_ok', [(50 * MS, True), (50 * MS - 1, False)])
def test_acquisition_alignment_is_inclusive_at_50_ms(early_ns, motion_ok):
    # Nearest available sample to the 100 ms frame: early_ns (50 ms or 50 ms + 1 ns
    # before it) rather than the 151 ms one; the 151 ms sample is current.
    rig = Rig()
    rig.tick(0)
    rig.odom(odom(early_ns), early_ns)
    rig.odom(odom(151 * MS), 151 * MS)
    o = obs(100 * MS, CENTRED)
    rig.obs(o, 160 * MS)
    (event,) = [e for e in rig.rays(rays(o, 0.0), 160 * MS) if e.kind == FINALIZED]
    assert (event.acquisition_motion.stamp_ns, event.decision_motion.stamp_ns) == (
        early_ns, 151 * MS)
    reasons = by_mode(event)[Mode.MOTION].reasons
    assert (Reason.MOTION_UNAVAILABLE not in reasons) is motion_ok


@pytest.mark.parametrize('decision_offset, motion_ok', [(75 * MS, True), (75 * MS + 1, False)])
def test_current_motion_freshness_is_inclusive_at_75_ms(decision_offset, motion_ok):
    rig = Rig()
    rig.tick(0)
    rig.odom(odom(100 * MS), 100 * MS)
    o = obs(100 * MS, CENTRED)
    rig.obs(o, 100 * MS + decision_offset)
    (event,) = [e for e in rig.rays(rays(o, 0.0), 100 * MS + decision_offset)
                if e.kind == FINALIZED]
    assert event.acquisition_motion == event.decision_motion  # the same 100 ms sample
    reasons = by_mode(event)[Mode.MOTION].reasons
    assert (Reason.MOTION_UNAVAILABLE not in reasons) is motion_ok


def test_a_current_sample_too_far_from_acquisition_is_not_acquisition_motion():
    rig = Rig()
    rig.tick(0)
    rig.odom(odom(40 * MS), 40 * MS)  # 70 ms old at 110 ms: current; 60 ms from the frame
    (event,) = rig.frame(100 * MS, CENTRED, delay=10 * MS)
    assert event.acquisition_motion.stamp_ns == event.decision_motion.stamp_ns == 40 * MS
    for mode in (Mode.MOTION, Mode.MOTION_DIRECTION):
        assert by_mode(event)[mode].reasons == (Reason.MOTION_UNAVAILABLE,)
    assert by_mode(event)[Mode.DETECTION].reasons == (Reason.PERSISTENCE_PENDING,)


def _active_request(rig):
    rig.tick(0)
    drive(rig, 200, (100, 200))
    last = rig.finalized()[-1]
    assert recs(last) == (REQ, REQ, REQ)
    return last


def test_motion_request_lapses_at_the_first_invalid_nanosecond():
    rig = Rig()
    last = _active_request(rig)
    # Last odometry at 200 ms: motion support ends at min(200+300, 200+75+1) ms.
    assert by_mode(last)[Mode.MOTION].expires_at_ns == 275 * MS + 1
    assert by_mode(last)[Mode.DETECTION].expires_at_ns == 500 * MS
    assert rig.tick(275 * MS) == []  # still valid at the inclusive boundary
    (event,) = rig.tick(275 * MS + 1)
    assert event.kind == TICK
    d = by_mode(event)
    assert d[Mode.DETECTION].recommendation is REQ
    for mode in (Mode.MOTION, Mode.MOTION_DIRECTION):
        assert d[mode].recommendation is MON
        assert d[mode].reasons == (Reason.MOTION_UNAVAILABLE, Reason.REQUEST_ENDED)


@pytest.mark.parametrize('processed_ns, renewed', [(275 * MS, True), (275 * MS + 1, False)])
def test_renewal_on_either_side_of_expiry(processed_ns, renewed):
    # 20 Hz odometry processed up to 25 ms after its stamp renews the request; one
    # nanosecond later the prior expiry is processed first and the sample cannot bridge it.
    rig = Rig()
    _active_request(rig)
    (event,) = rig.odom(odom(250 * MS), processed_ns)
    d = by_mode(event)[Mode.MOTION]
    if renewed:
        assert recs(event) == (REQ, REQ, REQ) and d.expires_at_ns == 325 * MS + 1
    else:
        assert recs(event) == (REQ, MON, MON)
        assert d.reasons == (Reason.MOTION_UNAVAILABLE, Reason.REQUEST_ENDED)


def test_late_odometry_cannot_bridge_an_expired_motion_request():
    rig = Rig()
    _active_request(rig)
    rig.tick(280 * MS)  # lapsed at 275 ms + 1 ns
    rig.odom(odom(270 * MS), 281 * MS)  # forward and still fresh, but after the lapse
    assert by_mode(rig.events[-1])[Mode.MOTION].recommendation is MON


def test_each_new_odometry_sample_renews_the_published_expiry_from_its_own_stamp():
    rig = Rig()
    _active_request(rig)
    (event,) = rig.odom(odom(250 * MS), 260 * MS)  # processed 10 ms late
    assert event.kind == TICK and event.decision_motion.stamp_ns == 250 * MS
    assert by_mode(event)[Mode.MOTION].expires_at_ns == 325 * MS + 1  # not 335 ms
    assert by_mode(event)[Mode.MOTION].recommendation is REQ


@pytest.mark.parametrize('v, w, reason', [(0.0, 0.0, Reason.MOTION_STOPPED),
                                          (0.3, 0.5, Reason.MOTION_TURNING)])
def test_processed_stop_or_turn_revokes_immediately(v, w, reason):
    rig = Rig()
    _active_request(rig)  # the 200 ms sample would support the request until 275 ms
    (event,) = rig.odom(odom(250 * MS, v=v, w=w, x=0.06), 251 * MS)
    assert recs(event) == (REQ, MON, MON)
    for mode in (Mode.MOTION, Mode.MOTION_DIRECTION):
        assert by_mode(event)[mode].reasons == (reason, Reason.REQUEST_ENDED)


def test_complete_odometry_loss_expires_at_the_exact_bound_on_a_later_tick():
    rig = Rig()
    last = _active_request(rig)
    o = obs(300 * MS, CENTRED)  # frames continue, odometry has stopped
    events = rig.obs(o, 305 * MS) + rig.rays(rays(o, 0.0), 305 * MS)
    (event,) = [e for e in events if e.kind in (TICK, FINALIZED)][:1]
    assert event.decisions[0].decision_time_ns == 305 * MS  # notified after the bound
    assert by_mode(last)[Mode.MOTION].expires_at_ns == 275 * MS + 1  # credit ends exactly
    assert recs(event) == (REQ, MON, MON)
    assert Reason.REQUEST_ENDED in by_mode(event)[Mode.MOTION].reasons


def test_thermal_evidence_expires_at_300_ms_during_source_loss_with_odometry_flowing():
    rig = Rig()
    _active_request(rig)
    for t in range(250, 551, 50):
        rig.odom(odom(t * MS), t * MS)  # renewals until the thermal limit
    ticks = [e for e in rig.events if e.kind == TICK]
    at_limit = [e for e in ticks if e.decisions[0].decision_time_ns >= 500 * MS][0]
    assert all(d.evidence is Evidence.STALE and d.recommendation is NO
               for d in at_limit.decisions)
    before = [e for e in ticks if e.decisions[0].decision_time_ns < 500 * MS][-1]
    assert recs(before) == (REQ, REQ, REQ)


# --- Ticks, pause, heartbeat, reset ----------------------------------------------------------

def test_unchanged_ticks_are_traced_but_not_published():
    rig = Rig()
    rig.tick(0)
    rig.odom(odom(0, v=0.0), 1 * MS)
    rig.odom(odom(50 * MS, v=0.0), 51 * MS)
    traced = [r for r in rig.trace if r.get('t') == 'event' and r['kind'] == 'tick']
    assert traced and not any(r['published'] for r in traced)
    assert [e.kind for e in rig.events] == [SESSION_START]


def test_frozen_clock_produces_no_events_and_resumed_clock_re_evaluates():
    rig = Rig(heartbeat_period_sec=0.5)
    rig.tick(0)
    rig.frame(100 * MS, CENTRED, delay=5 * MS)
    for k in range(10):
        assert rig.tick(105 * MS, steady=200.0 + k) == []  # paused: same ROS time
    (event,) = rig.tick(450 * MS, steady=211.0)
    assert all(d.evidence is Evidence.STALE for d in event.decisions)


def test_heartbeat_is_published_only_while_ros_time_advances():
    rig = Rig(heartbeat_period_sec=0.5)
    rig.tick(0, steady=10.0)
    assert rig.tick(1 * MS, steady=10.4) == []
    (beat,) = rig.tick(2 * MS, steady=10.5)
    assert beat.kind == TICK and len(beat.decisions) == 3
    assert rig.tick(2 * MS, steady=11.5) == []


def test_reset_on_backward_time_clears_queued_work_and_starts_a_new_session():
    rig = Rig()
    rig.tick(5_000 * MS)
    rig.odom(odom(5_000 * MS), 5_001 * MS)
    rig.obs(obs(5_000 * MS, CENTRED), 5_002 * MS, steady=10.0)  # pending, no rays
    rig.rays(rays(obs(5_100 * MS, CENTRED), 0.0), 5_003 * MS)  # early ray
    out = rig.tick(100 * MS, steady=10.01)
    (start,) = out
    assert start.kind == SESSION_START and start.session == 2
    assert all(d.evidence is Evidence.NONE for d in start.decisions)
    session = rig.c.session
    assert not session.pending and not session.early and not session.odometry
    assert rig.c.counts['reset_ros_time_backwards'] == 1
    rig.tick(150 * MS, steady=11.0)  # the old frame's deadline passes: nothing appears
    assert rig.finalized() == []
    rig.frame(200 * MS, CENTRED)  # new-session frames are accepted from scratch
    assert [e.session for e in rig.finalized()] == [2]


def test_clock_source_change_starts_a_new_session():
    rig = Rig()
    rig.tick(0)
    (start,) = rig.c.on_clock_change(1_000 * MS, 1.0)
    assert start.kind == SESSION_START and start.session == 2


def test_clock_unavailable_is_distinct_from_a_received_zero_stamp():
    rig = Rig()
    o = obs(0, CENTRED)
    assert rig.obs(o, None, steady=10.0) == []  # no clock yet: admitted, not decided
    assert rig.rays(rays(o, 0.0), None, steady=10.01) == []
    out = rig.tick(0, steady=10.02)  # /clock received: time zero is valid
    assert [e.kind for e in out] == [SESSION_START, FINALIZED]
    event = out[1]
    assert all(d.source_time_ns == 0 and d.decision_time_ns == 0 for d in event.decisions)


def test_frame_whose_clock_never_arrives_is_dropped_and_counted():
    rig = Rig(join_timeout_sec=0.1)
    rig.obs(obs(0, CENTRED), None, steady=10.0)
    rig.tick(None, steady=10.2)
    assert rig.c.counts['dropped_clock_unavailable'] == 1


# --- Previews and agreement with the accepted policy ----------------------------------------

def _stream(rig, preview):
    rig.tick(0)
    steady = 10.0
    for t in range(0, 301, 50):
        rig.odom(odom(t * MS), t * MS, steady=steady)
        if t in (100, 200, 300):
            o = obs(t * MS, CENTRED)
            rig.obs(o, t * MS + 5 * MS, steady=steady)
            if preview:
                rig.tick(t * MS + 6 * MS, steady=steady + 0.06)
            rig.rays(rays(o, 2.0), t * MS + 7 * MS, steady=steady + 0.07)
        steady += 1.0


def test_previews_are_labelled_and_do_not_change_finalized_outputs():
    plain, previewed = Rig(), Rig()
    _stream(plain, preview=False)
    _stream(previewed, preview=True)
    previews = [e for e in previewed.events if e.kind == PROVISIONAL]
    assert previews and all(d.reasons == (Reason.PROVISIONAL,) and d.recommendation is MON
                            and not d.episode_onset for e in previews for d in e.decisions)
    # While requests stand the policy returns no preview, and none is synthesized.
    assert 300 * MS not in [e.frame_time_ns for e in previews]
    silent = [r for r in previewed.trace
              if r.get('kind') == 'provisional' and r['frame'] == 300 * MS]
    assert silent and silent[0]['decisions'] == [] and not silent[0]['published']

    def finalized(rig):
        return [(e.frame_time_ns, [(d.recommendation, d.reasons, d.expires_at_ns, d.episode_onset)
                                   for d in e.decisions]) for e in rig.finalized()]
    assert finalized(plain) == finalized(previewed)


def test_published_decisions_equal_direct_calls_of_the_accepted_policy():
    # Reference: the accepted policy called directly with independently built inputs
    # (one tick per odometry sample, one on_frame per frame), not a replayed trace.
    rig = Rig()
    rig.tick(0)
    direct = {m: ReassessmentPolicy(m) for m in MODES}
    expected = []
    for m in MODES:
        direct[m].on_tick(0)
    bearings = {100: 25.0, 200: 8.0, 300: 6.0}
    for t in range(0, 301, 50):
        sample = MotionSample(t * MS, 0.3 * t / 1000, 0.0, 0.0, 0.3, 0.0)
        rig.odom(odom(t * MS), t * MS)
        for m in MODES:
            direct[m].on_tick(t * MS, sample)
        if t in bearings:
            rig.frame(t * MS, CENTRED, bearings=[bearings[t]], delay=10 * MS)
            a = math.radians(bearings[t])
            frame = Observation(t * MS, (RegionSummary(0, False, (math.cos(a), math.sin(a),
                                                                  0.0)),))
            expected.append(tuple(direct[m].on_frame(t * MS + 10 * MS, frame, sample, sample)
                                  for m in MODES))
    assert [e.decisions for e in rig.finalized()] == expected
    assert [recs(e) for e in rig.finalized()][-1] == (REQ, REQ, REQ)


def test_trace_replays_exactly_and_records_every_input():
    rig = Rig()
    _stream(rig, preview=True)
    o = obs(300 * MS, CENTRED)
    rig.obs(o, 450 * MS)  # duplicate after finalization: traced as an input
    rig.tick(700 * MS, steady=50.0)
    assert replay_trace(rig.trace) == []
    inputs = [r for r in rig.trace if r.get('t') == 'in']
    assert [r['result'] for r in inputs if r['kind'] == 'obs'][-1] == 'duplicate_finalized'
    assert {r['kind'] for r in inputs} == {'obs', 'rays', 'odom'}
    tampered = [dict(r) for r in rig.trace]
    first = next(r for r in tampered if r.get('kind') == 'finalized')
    first['regions'] = [[True, None]]
    assert replay_trace(tampered)


def _late_odometry_stream(rig):
    rig.tick(0)
    drive(rig, 200, (100, 200))
    rig.odom(odom(250 * MS), 260 * MS)  # 10 ms late: lapses only with 50 ms freshness
    rig.frame(300 * MS, CENTRED, delay=5 * MS)


def test_trace_records_the_effective_config_and_replays_with_it():
    rig = Rig(join_timeout_sec=0.2)
    _late_odometry_stream(rig)
    meta = rig.trace[0]
    assert meta['t'] == 'meta' and meta['format'] == 2
    assert meta['policy'] == asdict(PolicyConfig())
    assert meta['policy']['current_motion_freshness_ns'] == 75 * MS
    assert meta['settings']['join_timeout_sec'] == 0.2
    assert meta['modes'] == [m.value for m in MODES]
    assert replay_trace(rig.trace) == [] and replay_trace(rig.trace, PolicyConfig()) == []
    with pytest.raises(ValueError, match='differs from the recorded'):
        replay_trace(rig.trace, LEGACY_POLICY_CONFIG)
    with pytest.raises(ValueError, match='exactly one metadata record'):
        replay_trace(rig.trace + [meta])


def test_headerless_r62_trace_replays_with_the_legacy_50_50_300_settings():
    assert (LEGACY_POLICY_CONFIG.motion_alignment_ns,
            LEGACY_POLICY_CONFIG.current_motion_freshness_ns,
            LEGACY_POLICY_CONFIG.max_age_ns) == (50 * MS, 50 * MS, 300 * MS)
    legacy, current = Rig(LEGACY_POLICY_CONFIG), Rig()
    for rig in (legacy, current):
        _late_odometry_stream(rig)
    headerless = legacy.trace[1:]  # the R6.2 format had no metadata record
    assert replay_trace(headerless) == []
    with pytest.raises(ValueError):
        replay_trace(headerless, PolicyConfig())
    late = [e for e in legacy.events if e.kind == TICK and e.decision_motion is not None
            and e.decision_motion.stamp_ns == 250 * MS]
    assert recs(late[0]) == (REQ, MON, MON)  # the R6.2 fragmentation, faithfully replayed
    (renewal,) = [e for e in current.events if e.kind == TICK and e.decision_motion
                  is not None and e.decision_motion.stamp_ns == 250 * MS]
    assert recs(renewal) == (REQ, REQ, REQ)


def test_previous_published_sequence_exposes_suppressed_ticks_versus_loss():
    rig = Rig()
    _stream(rig, preview=False)
    published = list(rig.events)
    for before, after in zip(published, published[1:]):
        assert after.previous_published == before.sequence
    assert published[-1].sequence > len(published)  # suppressed ticks consumed numbers


@pytest.mark.parametrize('settings', [
    {'join_timeout_sec': 0.0}, {'join_timeout_sec': 1}, {'max_pending_observations': 0},
    {'camera_frame': ''}, {'preview_after_sec': -1.0},
])
def test_invalid_settings_are_rejected(settings):
    with pytest.raises(ValueError):
        CoordinatorSettings(**settings)


def test_capacity_does_not_finalize_an_older_arrival_after_newer_frame():
    rig = Rig(max_pending_observations=1)
    rig.obs(obs(100 * MS, CENTRED), 110 * MS)
    rig.obs(obs(50 * MS, CENTRED), 110 * MS)
    rig.tick(120 * MS, steady=101)
    assert [e.frame_time_ns for e in rig.finalized()] == [100 * MS]
    assert rig.c.counts['dropped_capacity'] == 1


def test_blocked_frame_cannot_accept_ray_after_its_own_deadline():
    rig = Rig()
    later = obs(20 * MS, CENTRED)
    rig.obs(later, 21 * MS, 10.0)
    rig.obs(obs(10 * MS, CENTRED), 22 * MS, 10.05)
    rig.rays(rays(later, 0), 23 * MS, 10.1)
    rig.tick(24 * MS, 10.2)
    assert [e.join_outcome for e in rig.finalized()] == ['no_rays', 'no_rays']


def test_future_odometry_does_not_mask_current_stop():
    rig = Rig()
    rig.odom(odom(100 * MS), 100 * MS)
    rig.odom(odom(170 * MS), 109 * MS)
    rig.odom(odom(110 * MS, v=0), 110 * MS)
    event = rig.frame(112 * MS, CENTRED)[0]
    assert event.decision_motion.stamp_ns == 110 * MS
    assert Reason.MOTION_STOPPED in by_mode(event)[Mode.MOTION].reasons


def test_paused_housekeeping_does_not_create_positive_votes():
    rig = Rig()
    rig.obs(obs(0, CENTRED), 0, 10.0)
    assert rig.tick(0, steady=10.3) == []
    assert rig.tick(0, steady=13.0) == []
    assert rig.tick(400 * MS, steady=13.01)[0].decisions[0].evidence is Evidence.STALE


def test_early_ray_expires_even_without_a_housekeeping_callback():
    rig = Rig()
    o = obs(100 * MS, CENTRED)
    rig.rays(rays(o, 0), 100 * MS, 10.0)
    assert not rig.obs(o, 101 * MS, 11.0)
    assert rig.tick(120 * MS, 11.2)[0].join_outcome == 'no_rays'


def test_conflicting_ray_origins_are_not_identical_duplicates():
    rig = Rig()
    o = obs(0, CENTRED)
    first, second = rays(o, 0), rays(o, 0)
    second.rays[0].origin.x += 1
    rig.rays(first, 0)
    rig.rays(second, 0)
    assert rig.obs(o, 0)[0].join_outcome == 'ambiguous'


def test_future_stamp_under_pressure_cannot_force_present_decision():
    rig = Rig(max_pending_observations=1)
    current = obs(100 * MS, CENTRED)
    rig.obs(current, 110 * MS)
    rig.obs(obs(300 * MS, CENTRED), 110 * MS)
    assert not rig.finalized()
    assert rig.rays(rays(current, 0), 111 * MS)[0].join_outcome == 'matched'


def test_multiple_rays_must_share_the_acquisition_camera_origin():
    rig = Rig()
    observation = obs(0, CENTRED, LEFT_EDGE)
    msg = rays(observation, 0, 22)
    msg.rays[1].origin.y += 0.1
    rig.obs(observation, 0)
    assert rig.rays(msg, 0)[0].join_outcome == 'rays_inconsistent'
