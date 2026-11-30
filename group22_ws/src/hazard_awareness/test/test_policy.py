import math
import os
import subprocess
import sys

from hazard_awareness.policy import (
    azimuth,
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
import pytest

# Synthetic streams: the camera at 10 Hz (frames every 100 ms), decisions 20 ms
# after acquisition, odometry samples exactly where needed.
MS = 1_000_000
NO, MON, REQ = (Recommendation.NO_REQUEST, Recommendation.MONITOR,
                Recommendation.REQUEST_REASSESSMENT)
ALL_MODES = list(Mode)


def ms(value):
    return int(value * MS)


def moving(at_ms, v=0.3, w=0.0, yaw=0.0):
    """Odometry for straight travel along odom x at v m/s."""
    return MotionSample(ms(at_ms), v * at_ms / 1000.0, 0.0, yaw, v, w)


def stopped(at_ms):
    return MotionSample(ms(at_ms), 1.0, 0.0, 0.0, 0.0, 0.0)


def ray(deg, elevation_deg=0.0):
    a, e = math.radians(deg), math.radians(elevation_deg)
    return (math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e))


def region(i, deg=None, clipped=False, direction=None):
    return RegionSummary(i, clipped, ray(deg) if deg is not None else direction)


def frame(at_ms, *regions):
    return Observation(ms(at_ms), tuple(regions))


def step(policy, at_ms, *regions, delay=20, motion=moving):
    """Finalize one frame acquired at at_ms, decided delay ms later."""
    return policy.on_frame(ms(at_ms + delay), frame(at_ms, *regions),
                           motion(at_ms), motion(at_ms + delay))


def centred(i=0):
    return region(i, 0.0)


# --- Evidence semantics ----------------------------------------------------------

@pytest.mark.parametrize('mode', ALL_MODES)
def test_no_input_is_no_evidence(mode):
    d = ReassessmentPolicy(mode).on_tick(0)
    assert (d.evidence, d.recommendation, d.reasons) == (Evidence.NONE, NO,
                                                         (Reason.NO_EVIDENCE,))
    assert d.source_time_ns is None and d.expires_at_ns is None


@pytest.mark.parametrize('mode', ALL_MODES)
def test_valid_empty_frame_is_fresh_empty(mode):
    d = step(ReassessmentPolicy(mode), 0)
    assert (d.evidence, d.recommendation, d.reasons) == (Evidence.FRESH_EMPTY, NO,
                                                         (Reason.EMPTY_FRAME,))
    assert d.source_time_ns == 0


@pytest.mark.parametrize('mode', ALL_MODES)
def test_fresh_positive_is_monitor_pending(mode):
    d = step(ReassessmentPolicy(mode), 0, centred())
    assert (d.evidence, d.recommendation, d.reasons) == (
        Evidence.FRESH_POSITIVE, MON, (Reason.PERSISTENCE_PENDING,))
    assert d.region_index == 0 and d.expires_at_ns == ms(300)


def test_missing_ray_keeps_the_detection_reportable():
    p = ReassessmentPolicy(Mode.MOTION_DIRECTION)
    for t in (0, 100):
        d = step(p, t, region(0))  # no matched direction
    assert (d.evidence, d.recommendation) == (Evidence.FRESH_POSITIVE, MON)
    assert d.reasons == (Reason.DIRECTION_UNAVAILABLE,) and d.region_index is None


def test_missing_odometry_is_unavailable_not_ineligible():
    p = ReassessmentPolicy(Mode.MOTION)
    d = p.on_frame(ms(20), frame(0, centred()), None, moving(20))
    assert d.recommendation is MON and d.reasons == (Reason.MOTION_UNAVAILABLE,)


@pytest.mark.parametrize('mode', ALL_MODES)
def test_expiry_is_anchored_to_acquisition_time(mode):
    p = ReassessmentPolicy(mode)
    step(p, 0, centred())
    step(p, 100, centred())
    for t in range(170, 380, 50):  # keep the independent odometry stream live
        p.on_tick(ms(t), moving(t))
    assert p.on_tick(ms(399)).recommendation is REQ  # age 299 ms: fresh
    d = p.on_tick(ms(400))  # age 300 ms: [0, max_age) has ended
    assert (d.evidence, d.recommendation) == (Evidence.STALE, NO)
    assert d.reasons == (Reason.EVIDENCE_EXPIRED, Reason.REQUEST_ENDED)
    assert p.on_tick(ms(900)).reasons == (Reason.EVIDENCE_EXPIRED,)


def test_missing_input_never_becomes_fresh_empty():
    p = ReassessmentPolicy(Mode.DETECTION)
    step(p, 0)
    assert p.on_tick(ms(299)).evidence is Evidence.FRESH_EMPTY
    d = p.on_tick(ms(300))
    assert d.evidence is Evidence.STALE and d.reasons == (Reason.EVIDENCE_EXPIRED,)


# --- Comparison fairness -----------------------------------------------------------

def _run_modes(stream):
    """Replay one stream through a fresh instance of every mode."""
    results = {}
    for mode in ALL_MODES:
        p = ReassessmentPolicy(mode)
        results[mode] = []
        for t, regions, motion in stream:
            if t:
                p.on_tick(ms(t - 30), motion(t - 30))
            results[mode].append(p.on_frame(ms(t + 20), frame(t, *regions),
                                            motion(t), motion(t + 20)))
    return results


SCENES = {
    # Robot stopped facing a source: only the detection baseline escalates.
    'stationary_centred': ([centred()], stopped,
                           {Mode.DETECTION: [MON, REQ, REQ], Mode.MOTION: [MON, MON, MON],
                            Mode.MOTION_DIRECTION: [MON, MON, MON]}),
    # Driving past a source 40 deg to the left: direction is what separates them.
    'side_while_forward': ([region(0, 40.0)], moving,
                           {Mode.DETECTION: [MON, REQ, REQ], Mode.MOTION: [MON, REQ, REQ],
                            Mode.MOTION_DIRECTION: [MON, MON, MON]}),
    # Driving towards a centred source: all three agree.
    'centred_while_forward': ([centred()], moving,
                              {Mode.DETECTION: [MON, REQ, REQ], Mode.MOTION: [MON, REQ, REQ],
                               Mode.MOTION_DIRECTION: [MON, REQ, REQ]}),
    # The same drive without rays: only the direction mode is affected.
    'centred_forward_no_ray': ([region(0)], moving,
                               {Mode.DETECTION: [MON, REQ, REQ], Mode.MOTION: [MON, REQ, REQ],
                                Mode.MOTION_DIRECTION: [MON, MON, MON]}),
}


@pytest.mark.parametrize('scene', sorted(SCENES))
def test_modes_share_opportunities_and_differ_only_in_qualifying_evidence(scene):
    regions, motion, expected = SCENES[scene]
    results = _run_modes([(t, regions, motion) for t in (0, 100, 200)])
    assert {m: [d.recommendation for d in ds] for m, ds in results.items()} == expected
    times = {m: [(d.decision_time_ns, d.source_time_ns) for d in ds]
             for m, ds in results.items()}
    assert len({tuple(v) for v in times.values()}) == 1  # identical opportunities
    onsets = {m: [d.episode_onset for d in ds] for m, ds in results.items()}
    for mode, recs in expected.items():
        assert onsets[mode] == [False, recs[1] is REQ, False]


def test_divergence_is_explained():
    side = _run_modes([(t, [region(0, 40.0)], moving) for t in (0, 100)])
    assert side[Mode.MOTION_DIRECTION][1].reasons == (Reason.OFF_AXIS,)
    still = _run_modes([(t, [centred()], stopped) for t in (0, 100)])
    assert still[Mode.MOTION][1].reasons == (Reason.MOTION_STOPPED,)
    no_ray = _run_modes([(t, [region(0)], moving) for t in (0, 100)])
    assert no_ray[Mode.MOTION_DIRECTION][1].reasons == (Reason.DIRECTION_UNAVAILABLE,)


# --- Directional decisions ----------------------------------------------------------

def _two(p, *regions):
    step(p, 0, *regions)
    return step(p, 100, *regions)


@pytest.mark.parametrize('deg, expected', [(10.0, REQ), (-10.0, REQ), (30.0, MON),
                                           (-30.0, MON), (14.99, REQ), (-14.99, REQ),
                                           (15.01, MON), (-15.01, MON)])
def test_entry_gate_is_symmetric(deg, expected):
    d = _two(ReassessmentPolicy(Mode.MOTION_DIRECTION), region(0, deg))
    assert d.recommendation is expected
    if expected is MON:
        assert d.reasons == (Reason.OFF_AXIS,)


def test_maintenance_band_cannot_initiate():
    p = ReassessmentPolicy(Mode.MOTION_DIRECTION)
    for t in (0, 100, 200, 300):
        d = step(p, t, region(0, -17.0))
    assert d.recommendation is MON and d.reasons == (Reason.OFF_AXIS,)


@pytest.mark.parametrize('deg, kept', [(19.99, True), (-19.99, True), (20.01, False),
                                       (-20.01, False)])
def test_active_request_is_maintained_within_the_wider_gate(deg, kept):
    p = ReassessmentPolicy(Mode.MOTION_DIRECTION)
    assert _two(p, centred()).recommendation is REQ
    p.on_tick(ms(170), moving(170))
    d = step(p, 200, region(0, deg))
    assert d.recommendation is (REQ if kept else MON)
    assert d.reasons == ((Reason.REQUEST_MAINTAINED,) if kept
                         else (Reason.OFF_AXIS, Reason.REQUEST_ENDED))
    assert not d.episode_onset


def test_lateral_clipping_cannot_escalate_but_stays_reportable():
    d = _two(ReassessmentPolicy(Mode.MOTION_DIRECTION), region(0, 0.0, clipped=True))
    assert d.recommendation is MON and d.reasons == (Reason.LATERAL_CLIPPING,)


def test_vertical_clipping_alone_qualifies_from_the_centroid_bearing():
    # Top/bottom contact is not a lateral clip, so the adapter reports False.
    up = RegionSummary(0, False, ray(5.0, elevation_deg=20.0))
    assert _two(ReassessmentPolicy(Mode.MOTION_DIRECTION), up).recommendation is REQ


def test_a_second_eligible_region_can_qualify_the_frame():
    d = _two(ReassessmentPolicy(Mode.MOTION_DIRECTION),
             region(0, 0.0, clipped=True), region(1, 40.0), region(2, -8.0))
    assert d.recommendation is REQ and d.region_index == 2


def test_competing_regions_pick_the_smallest_bearing_then_lowest_index():
    d = _two(ReassessmentPolicy(Mode.MOTION_DIRECTION),
             region(0, 12.0), region(1, -3.0), region(2, 3.0))
    assert d.region_index == 1


def test_several_good_regions_in_one_frame_are_one_vote():
    p = ReassessmentPolicy(Mode.MOTION_DIRECTION)
    d = step(p, 0, region(0, 1.0), region(1, -2.0), region(2, 4.0))
    assert d.recommendation is MON and d.reasons == (Reason.PERSISTENCE_PENDING,)


@pytest.mark.parametrize('direction', [
    (0.0, 0.0, 1.0),                   # straight up: no horizontal projection
    ray(0.0, elevation_deg=70.0),      # elevation above 60 deg
    (2.0, 0.0, 0.0),                   # not a unit vector
    (math.nan, 0.0, 0.0),
    (math.inf, 0.0, 0.0),
    (1.0, 0.0),                        # malformed
    'abc',
])
def test_unusable_directions_are_unavailable(direction):
    assert azimuth(direction) is None
    d = _two(ReassessmentPolicy(Mode.MOTION_DIRECTION), region(0, direction=direction))
    assert d.recommendation is MON and d.reasons == (Reason.DIRECTION_UNAVAILABLE,)


def test_azimuth_follows_rep103_positive_left():
    assert azimuth(ray(25.0)) == pytest.approx(math.radians(25.0))
    assert azimuth(ray(-25.0)) == pytest.approx(math.radians(-25.0))


# --- Acquisition versus decision motion ------------------------------------------------

def _decide(mode, acq, dec, regions=(centred(),)):
    """Second of two frames; the first is a clean qualifying frame."""
    p = ReassessmentPolicy(mode)
    step(p, 0, *regions)
    return p.on_frame(ms(120), frame(100, *regions), acq, dec)


def _sample(at_ms, x=0.0, y=0.0, yaw_deg=0.0, v=0.3, w=0.0):
    return MotionSample(ms(at_ms), x, y, math.radians(yaw_deg), v, w)


MOTION_CASES = {
    'compatible': (_sample(100), _sample(120, x=0.006), None),
    'gentle_turn': (_sample(100, w=0.15), _sample(120, w=-0.15), None),
    'forward_then_stop': (_sample(100), _sample(120, v=0.0), Reason.MOTION_STOPPED),
    'reverse': (_sample(100, v=-0.2), _sample(120, v=-0.2), Reason.MOTION_REVERSE),
    'turning': (_sample(100, w=0.5), _sample(120, w=0.5), Reason.MOTION_TURNING),
    'stale_decision_sample': (_sample(100), _sample(69), Reason.MOTION_UNAVAILABLE),
    'future_decision_sample': (_sample(100), _sample(121), Reason.MOTION_UNAVAILABLE),
    'misaligned_acquisition': (_sample(40), _sample(120), Reason.MOTION_UNAVAILABLE),
    'missing_decision': (_sample(100), None, Reason.MOTION_UNAVAILABLE),
    'non_finite_speed': (_sample(100, v=math.nan), _sample(120), Reason.MOTION_UNAVAILABLE),
    'non_finite_pose': (_sample(100), _sample(120, x=math.inf), Reason.MOTION_UNAVAILABLE),
    'decision_before_acquisition': (_sample(115), _sample(110), Reason.MOTION_UNAVAILABLE),
}


@pytest.mark.parametrize('case', sorted(MOTION_CASES))
@pytest.mark.parametrize('mode', [Mode.MOTION, Mode.MOTION_DIRECTION])
def test_motion_at_acquisition_and_decision(mode, case):
    acq, dec, reason = MOTION_CASES[case]
    d = _decide(mode, acq, dec)
    if reason is None:
        assert d.recommendation is REQ
    else:
        assert d.recommendation is MON and reason in d.reasons
        assert Reason.REQUEST_MAINTAINED not in d.reasons


@pytest.mark.parametrize('case', sorted(MOTION_CASES))
def test_detection_baseline_ignores_motion(case):
    acq, dec, _ = MOTION_CASES[case]
    assert _decide(Mode.DETECTION, acq, dec).recommendation is REQ


@pytest.mark.parametrize('acq, dec, reason', [
    # Same forward speed at both ends, but the measured pose jumped.
    (_sample(100), _sample(120, x=0.5), Reason.EXCESSIVE_TRANSLATION),
    (_sample(100), _sample(120, y=-0.25), Reason.EXCESSIVE_TRANSLATION),
    (_sample(100, yaw_deg=0.0), _sample(120, yaw_deg=10.0), Reason.EXCESSIVE_ROTATION),
    (_sample(100, yaw_deg=179.0), _sample(120, yaw_deg=-170.0), Reason.EXCESSIVE_ROTATION),
])
def test_pose_change_gates_only_the_direction_mode(acq, dec, reason):
    d = _decide(Mode.MOTION_DIRECTION, acq, dec)
    assert d.recommendation is MON and d.reasons == (reason,)
    assert _decide(Mode.MOTION, acq, dec).recommendation is REQ  # documented mode gate


def test_heading_change_wraps_at_pi():
    d = _decide(Mode.MOTION_DIRECTION, _sample(100, yaw_deg=179.0),
                _sample(120, yaw_deg=-179.0))  # 2 deg, not 358
    assert d.recommendation is REQ


# --- Time and state ---------------------------------------------------------------------

def test_stamp_zero_is_valid():
    p = ReassessmentPolicy(Mode.DETECTION)
    d = p.on_frame(0, frame(0, centred()))
    assert d.source_time_ns == 0 and d.evidence is Evidence.FRESH_POSITIVE
    assert p.on_frame(ms(100), frame(100, centred())).recommendation is REQ


def test_duplicate_frames_cannot_vote():
    p = ReassessmentPolicy(Mode.DETECTION)
    step(p, 0, centred())
    d = step(p, 0, centred(), delay=50)
    assert Reason.FRAME_DUPLICATE in d.reasons and d.recommendation is MON
    assert d.source_time_ns == 0 and Reason.PERSISTENCE_PENDING in d.reasons


def test_out_of_order_frame_cannot_vote_or_replace_a_newer_decision():
    p = ReassessmentPolicy(Mode.DETECTION)
    step(p, 200)  # empty
    d = p.on_frame(ms(230), frame(100, centred()))
    assert Reason.FRAME_OUT_OF_ORDER in d.reasons
    assert d.source_time_ns == ms(200) and d.evidence is Evidence.FRESH_EMPTY
    assert step(p, 300, centred()).recommendation is MON  # the old frame left no vote


def test_future_frame_is_rejected_without_moving_the_watermark():
    p = ReassessmentPolicy(Mode.DETECTION)
    step(p, 0, centred())
    d = p.on_frame(ms(50), frame(500, centred()))
    assert Reason.FRAME_FROM_FUTURE in d.reasons and d.source_time_ns == 0
    d = p.on_frame(ms(120), frame(100, centred()))  # newer than 0, older than 500
    assert d.recommendation is REQ and d.episode_onset


def test_old_source_stamp_is_not_a_reset_and_decision_time_cannot_go_back():
    p = ReassessmentPolicy(Mode.DETECTION)
    step(p, 1000, centred())
    assert Reason.FRAME_OUT_OF_ORDER in p.on_frame(ms(1030), frame(0, centred())).reasons
    with pytest.raises(ValueError, match='reset'):
        p.on_tick(ms(1000))


def test_sparse_votes_do_not_combine_after_a_long_gap():
    p = ReassessmentPolicy(Mode.DETECTION)
    step(p, 0, centred())
    d = step(p, 400, centred())  # 400 ms > 300 ms persistence span
    assert d.recommendation is MON and d.reasons == (Reason.PERSISTENCE_PENDING,)
    assert step(p, 500, centred()).recommendation is REQ


def test_window_counts_frames_not_ticks():
    p = ReassessmentPolicy(Mode.DETECTION)
    step(p, 0, centred())
    for t in range(30, 100, 10):
        assert p.on_tick(ms(t)).reasons == (Reason.PERSISTENCE_PENDING,)
    step(p, 100)  # empty frame: an opportunity without a vote
    step(p, 200)
    d = step(p, 300, centred())  # the vote at 0 has left the 3-frame window
    assert d.recommendation is MON


def test_two_of_three_with_one_empty_frame_between():
    p = ReassessmentPolicy(Mode.DETECTION)
    step(p, 0, centred())
    step(p, 100)
    assert step(p, 200, centred()).recommendation is REQ


def test_frame_delivered_after_its_age_budget_cannot_vote():
    p = ReassessmentPolicy(Mode.DETECTION)
    step(p, 0, centred())
    d = p.on_frame(ms(400), frame(100, centred()))  # age 300 ms on arrival
    assert (d.evidence, d.recommendation, d.reasons) == (Evidence.STALE, NO,
                                                         (Reason.EVIDENCE_EXPIRED,))


def test_explicit_reset_clears_the_session():
    p = ReassessmentPolicy(Mode.DETECTION)
    step(p, 1000, centred())
    assert step(p, 1100, centred()).recommendation is REQ
    p.reset()
    assert p.on_tick(0).evidence is Evidence.NONE
    d = step(p, 0, centred())  # an earlier stamp is valid in the new session
    assert d.recommendation is MON and d.reasons == (Reason.PERSISTENCE_PENDING,)


def test_expired_request_needs_genuinely_new_evidence():
    p = ReassessmentPolicy(Mode.DETECTION)
    step(p, 0, centred())
    step(p, 100, centred())
    assert p.on_tick(ms(400)).recommendation is NO
    assert step(p, 500, centred()).reasons == (Reason.PERSISTENCE_PENDING,)
    d = step(p, 600, centred())
    assert d.recommendation is REQ and d.episode_onset


def test_motion_tick_revokes_and_forward_travel_does_not_resurrect():
    p = ReassessmentPolicy(Mode.MOTION_DIRECTION)
    step(p, 0, centred())
    step(p, 100, centred())
    d = p.on_tick(ms(150), MotionSample(ms(150), 0.03, 0.0, 0.0, 0.0, 0.0))  # stopped
    assert d.recommendation is MON
    assert d.reasons == (Reason.MOTION_STOPPED, Reason.REQUEST_ENDED)
    assert p.on_tick(ms(170), moving(170)).recommendation is MON
    assert step(p, 200, centred()).reasons == (Reason.PERSISTENCE_PENDING,)
    assert step(p, 300, centred()).recommendation is REQ


def test_motion_tick_revokes_on_pose_change_since_the_supporting_frame():
    p = ReassessmentPolicy(Mode.MOTION_DIRECTION)
    step(p, 0, centred())
    step(p, 100, centred())
    turned = MotionSample(ms(160), 0.05, 0.0, math.radians(8.0), 0.3, 0.1)
    d = p.on_tick(ms(160), turned)
    assert d.recommendation is MON and Reason.EXCESSIVE_ROTATION in d.reasons


def test_ticks_never_promote():
    p = ReassessmentPolicy(Mode.MOTION)
    step(p, 0, centred())
    for t in range(30, 300, 10):
        assert p.on_tick(ms(t), moving(t)).recommendation is not REQ


@pytest.mark.parametrize('mode', ALL_MODES)
def test_current_frame_supports_every_asserted_request(mode):
    p = ReassessmentPolicy(mode)
    step(p, 0, centred())
    step(p, 100, centred())
    p.on_tick(ms(170), moving(170))
    d = step(p, 200)  # fresh empty
    assert d.recommendation is NO and d.reasons == (Reason.EMPTY_FRAME, Reason.REQUEST_ENDED)
    assert step(p, 300, centred()).recommendation is MON  # votes cleared on exit


def test_one_onset_per_episode():
    p = ReassessmentPolicy(Mode.MOTION_DIRECTION)
    stream = [centred()] * 5 + [None] + [centred()] * 3
    onsets = []
    for i, r in enumerate(stream):
        if i:
            p.on_tick(ms(100 * i - 30), moving(100 * i - 30))
        onsets.append(step(p, 100 * i, *([] if r is None else [r])).episode_onset)
    assert onsets == [False, True, False, False, False, False, False, True, False]


def test_provisional_monitor_casts_no_vote():
    with_provisional = ReassessmentPolicy(Mode.MOTION_DIRECTION)
    plain = ReassessmentPolicy(Mode.MOTION_DIRECTION)
    outputs = []
    for t in (0, 100, 200):
        if t:
            for policy in (with_provisional, plain):
                policy.on_tick(ms(t - 30), moving(t - 30))
        early = with_provisional.provisional(ms(t + 5), ms(t), 1)
        outputs.append(early.recommendation if early else None)
        assert step(with_provisional, t, centred()) == step(plain, t, centred())
    assert outputs == [MON, MON, None]  # nothing provisional while a request stands
    p = ReassessmentPolicy(Mode.DETECTION)
    assert p.provisional(ms(5), 0, 1).reasons == (Reason.PROVISIONAL,)
    step(p, 0)
    assert p.provisional(ms(30), 0, 1) is None  # already finalized
    assert p.provisional(ms(130), ms(100), 0) is None  # empty
    assert p.provisional(ms(450), ms(100), 1) is None  # stale


# --- Robustness and independence ---------------------------------------------------------

@pytest.mark.parametrize('changes', [
    {'entry_half_angle_rad': 0.4, 'maintenance_half_angle_rad': 0.3},
    {'required_votes': 4, 'window_frames': 3},
    {'max_age_ns': 0},
    {'max_age_ns': 0.3e9},
    {'persistence_span_ns': True},
    {'min_forward_speed_mps': math.nan},
    {'max_yaw_rate_radps': -0.1},
    {'maintenance_half_angle_rad': math.pi / 2},
    {'max_heading_change_rad': math.inf},
    {'current_motion_freshness_ns': True},
    {'current_motion_freshness_ns': 0},
    {'current_motion_freshness_ns': -1},
    {'current_motion_freshness_ns': 75e6},
])
def test_invalid_configuration_is_rejected(changes):
    with pytest.raises(ValueError):
        PolicyConfig(**changes)


@pytest.mark.parametrize('bad', [
    lambda p: p.on_tick(None),
    lambda p: p.on_tick(True),
    lambda p: p.on_tick(-1),
    lambda p: p.on_frame(0, Observation(None)),  # type: ignore[arg-type]
    lambda p: p.on_frame(0, Observation(0, (RegionSummary(1, False),))),
    lambda p: p.on_frame(0, Observation(0, (RegionSummary(0, 'no'),))),  # type: ignore[arg-type]
    lambda p: ReassessmentPolicy('detection'),  # type: ignore[arg-type]
])
def test_malformed_calls_are_rejected(bad):
    with pytest.raises((TypeError, ValueError)):
        bad(ReassessmentPolicy(Mode.DETECTION))


def _stream(p):
    out = [step(p, 0, centred()), step(p, 100, region(0, 12.0), region(1, -30.0)),
           p.on_tick(ms(170), moving(170)), step(p, 200, region(0, 18.0))]
    p.on_tick(ms(270), moving(270))
    out.extend([step(p, 300, region(0, 25.0)), p.on_tick(ms(700))])
    return out


def test_instances_are_independent_and_deterministic():
    alone = _stream(ReassessmentPolicy(Mode.MOTION_DIRECTION))
    a, b = ReassessmentPolicy(Mode.MOTION_DIRECTION), ReassessmentPolicy(Mode.MOTION_DIRECTION)
    interleaved = []
    for i, (da, db) in enumerate(zip(_stream(a), _stream(b))):
        interleaved.append(da)
        assert da == db
    assert interleaved == alone
    assert [d.recommendation for d in alone] == [MON, REQ, REQ, REQ, MON, NO]


def test_policy_imports_without_ros_numpy_or_opencv():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    code = ('import sys; sys.path.insert(0, sys.argv[1]); import hazard_awareness.policy\n'
            'bad = [m for m in ("rclpy", "numpy", "cv2", "hazard_interfaces", "gz") '
            'if m in sys.modules]\n'
            'assert not bad, bad')
    subprocess.run([sys.executable, '-I', '-c', code, root], check=True)


@pytest.mark.parametrize('stamp', [100, 50, 900])
def test_rejected_frame_observes_expiry_and_never_repeats_onset(stamp):
    p = ReassessmentPolicy(Mode.DETECTION)
    assert _two(p, centred()).episode_onset
    for now, expected in [(140, REQ), (400, NO)]:
        d = p.on_frame(ms(now), frame(stamp, centred()))
        assert d.recommendation is expected and not d.episode_onset


def test_gap_ends_episode_even_without_an_intervening_tick():
    p = ReassessmentPolicy(Mode.MOTION_DIRECTION)
    assert _two(p, centred()).episode_onset
    assert step(p, 1000, region(0, 18)).recommendation is MON
    assert step(p, 1100, centred()).recommendation is MON
    assert step(p, 1200, centred()).episode_onset


def test_delayed_fresh_frame_cannot_count_expired_vote():
    p = ReassessmentPolicy(Mode.DETECTION)
    step(p, 0, centred())
    assert step(p, 200, centred(), delay=100).recommendation is MON


@pytest.mark.parametrize('mode', [Mode.MOTION, Mode.MOTION_DIRECTION])
def test_odometry_has_an_independent_inclusive_freshness_boundary(mode):
    p = ReassessmentPolicy(mode)
    started = _two(p, centred())  # decided at 120 ms with the 120 ms sample
    assert started.expires_at_ns == ms(120 + 75) + 1
    assert p.on_tick(ms(195)).recommendation is REQ
    assert p.provisional(ms(196), ms(196), 1).recommendation is MON
    expired = p.on_tick(ms(195) + 1)
    assert expired.recommendation is MON and Reason.MOTION_UNAVAILABLE in expired.reasons
    assert expired.evidence is Evidence.FRESH_POSITIVE and not expired.episode_onset
    assert p.on_tick(ms(196), moving(196)).recommendation is MON  # cannot bridge the lapse
    assert step(p, 200, centred()).recommendation is MON


def test_config_keeps_positional_meanings_and_separates_the_two_tolerances():
    config = PolicyConfig(300_000_000, 50_000_000)
    assert (config.max_age_ns, config.motion_alignment_ns,
            config.current_motion_freshness_ns) == (ms(300), ms(50), ms(75))


def _second(mode, now_ns, acq, dec):
    """Second qualifying frame (acquired at 100 ms) decided at now_ns."""
    p = ReassessmentPolicy(mode)
    step(p, 0, centred())
    return p.on_frame(now_ns, frame(100, centred()), acq, dec)


@pytest.mark.parametrize('mode', [Mode.MOTION, Mode.MOTION_DIRECTION])
@pytest.mark.parametrize('acq_ns, now_ns, aligned', [
    (ms(50), ms(120), True),  # 50 ms before acquisition: inclusive
    (ms(50) - 1, ms(120), False),  # 50 ms + 1 ns before
    (ms(150), ms(150), True),  # 50 ms after acquisition, already available
    (ms(150) + 1, ms(160), False),
])
def test_acquisition_alignment_is_inclusive_at_50_ms(mode, acq_ns, now_ns, aligned):
    d = _second(mode, now_ns, MotionSample(acq_ns, 0.0, 0.0, 0.0, 0.3, 0.0),
                MotionSample(now_ns, 0.0, 0.0, 0.0, 0.3, 0.0))
    assert (d.recommendation is REQ) is aligned
    assert (Reason.MOTION_UNAVAILABLE in d.reasons) is not aligned


@pytest.mark.parametrize('mode', [Mode.MOTION, Mode.MOTION_DIRECTION])
@pytest.mark.parametrize('now_ns, fresh', [(ms(175), True), (ms(175) + 1, False)])
def test_current_motion_freshness_is_inclusive_at_75_ms(mode, now_ns, fresh):
    sample = MotionSample(ms(100), 0.0, 0.0, 0.0, 0.3, 0.0)
    d = _second(mode, now_ns, sample, sample)
    assert (d.recommendation is REQ) is fresh
    if fresh:
        assert d.expires_at_ns == ms(175) + 1 and d.expires_at_ns > now_ns
    else:
        assert Reason.MOTION_UNAVAILABLE in d.reasons
    assert _second(Mode.DETECTION, now_ns, sample, sample).expires_at_ns == ms(400)


@pytest.mark.parametrize('mode', [Mode.MOTION, Mode.MOTION_DIRECTION])
def test_a_sample_can_be_current_but_too_far_from_acquisition(mode):
    # The 140 ms sample is 65 ms old at 205 ms (current) but 60 ms from the 200 ms frame.
    sample = moving(140)
    ticked, framed = ReassessmentPolicy(mode), ReassessmentPolicy(mode)
    for p in (ticked, framed):
        assert _two(p, centred()).episode_onset
        assert p.on_tick(ms(140), sample).expires_at_ns == ms(215) + 1
    kept = ticked.on_tick(ms(205), sample)
    assert kept.recommendation is REQ  # still valid as current motion
    ended = framed.on_frame(ms(205), frame(200, centred()), sample, sample)
    assert ended.recommendation is MON
    assert ended.reasons == (Reason.MOTION_UNAVAILABLE, Reason.REQUEST_ENDED)


@pytest.mark.parametrize('mode', [Mode.MOTION, Mode.MOTION_DIRECTION])
@pytest.mark.parametrize('sample, reason', [
    (MotionSample(ms(150), 0.045, 0.0, 0.0, 0.0, 0.0), Reason.MOTION_STOPPED),
    (moving(150, w=0.5), Reason.MOTION_TURNING)])
def test_processed_stop_or_turn_revokes_inside_the_previous_freshness(mode, sample, reason):
    p = ReassessmentPolicy(mode)
    assert _two(p, centred()).expires_at_ns == ms(195) + 1  # 120 ms sample still fresh
    d = p.on_tick(ms(150), sample)
    assert d.recommendation is MON and d.reasons == (reason, Reason.REQUEST_ENDED)


def test_renewal_is_capped_by_thermal_freshness_and_never_extends_detection():
    motion, detection = ReassessmentPolicy(Mode.MOTION), ReassessmentPolicy(Mode.DETECTION)
    for p in (motion, detection):
        _two(p, centred())  # source 100 ms: thermal evidence expires at 400 ms
    for t in range(150, 380, 50):
        assert motion.on_tick(ms(t), moving(t)).expires_at_ns == min(ms(t + 75) + 1, ms(400))
    assert motion.on_tick(ms(380), moving(380)).expires_at_ns == ms(400)
    assert detection.on_tick(ms(380), moving(380)).expires_at_ns == ms(400)
    assert motion.on_tick(ms(400), moving(400)).recommendation is NO
    assert detection.on_tick(ms(400)).recommendation is NO


def test_duplicate_with_current_stop_can_revoke_but_never_vote():
    p = ReassessmentPolicy(Mode.MOTION)
    assert _two(p, centred()).episode_onset
    d = p.on_frame(ms(140), frame(100, centred()), moving(100), stopped(140))
    assert d.recommendation is MON
    assert Reason.MOTION_STOPPED in d.reasons and Reason.FRAME_DUPLICATE in d.reasons


@pytest.mark.parametrize('bad', ['100', (True, False, False), {'1': 1, '0': 2, '0.0': 3},
                                 (10**400, 0, 0)])
def test_malformed_ray_cannot_give_a_forward_vote(bad):
    assert azimuth(bad) is None
