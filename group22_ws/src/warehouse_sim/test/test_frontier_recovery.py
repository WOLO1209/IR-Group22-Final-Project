"""Exercise frontier action ownership and thermal recovery without moving a robot."""

import json
import math
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock

from action_msgs.msg import GoalStatus
from nav2_msgs.action import FollowPath
from warehouse_sim import frontier_explorer as fe
from warehouse_sim.frontier_explorer import (FrontierExplorer, OwnershipUnresolved, ThermalLatch,
                                             validate_settings)
from warehouse_sim.frontiers import Departure, FrontierGoal

SUCCEEDED, ABORTED, CANCELED = (GoalStatus.STATUS_SUCCEEDED, GoalStatus.STATUS_ABORTED,
                                GoalStatus.STATUS_CANCELED)
MS = 1_000_000
REQUEST = 'request_reassessment'
FINALIZED, TICK, PROVISIONAL = 2, 3, 4


def advisory(seq, decision, *, mode='motion', session=1, kind=FINALIZED, recommendation=REQUEST,
             onset=False, expires=None, source=None, has_expiry=True):
    """Return a ThermalHazardAdvisory-like message."""
    return SimpleNamespace(
        mode=mode, session=session, event_sequence=seq, event_kind=kind,
        recommendation=recommendation, episode_onset=onset, decision_time_ns=decision,
        has_expiry=has_expiry, expires_at_ns=decision + 300 * MS if expires is None else expires,
        has_source_time=source is not None, source_time_ns=0 if source is None else source)


class Future:
    """A controllable future."""

    def __init__(self):
        """Start unresolved."""
        self._done, self._value, self._error = False, None, None

    def done(self):
        """Return whether resolved."""
        return self._done

    def resolve(self, value=None, error=None):
        """Resolve once; later resolutions are ignored."""
        if not self._done:
            self._done, self._value, self._error = True, value, error

    def result(self):
        """Return the value or raise the error."""
        if self._error is not None:
            raise self._error
        return self._value


class Goal:
    """Server-side state of one sent goal."""

    def __init__(self, harness, index, request):
        """Create the futures of one goal."""
        self.index, self.request, self.cancel_calls = index, request, 0
        self.uuid = bytes([index + 1] * 16)
        self.accept, self.result, self.cancel = Future(), Future(), Future()
        self.on_cancel = cancel_confirmed
        self.handle = SimpleNamespace(accepted=True, goal_id=SimpleNamespace(uuid=self.uuid),
                                      get_result_async=lambda: self.result,
                                      cancel_goal_async=lambda: self._cancel(harness))

    def _cancel(self, harness):
        self.cancel_calls += 1
        self.on_cancel(harness, self)
        return self.cancel

    def finish(self, status, code=0):
        """Resolve the result with a terminal status."""
        self.result.resolve(SimpleNamespace(status=status, result=SimpleNamespace(
            error_code=code, error_msg='')))

    def ack(self, code=0):
        """Resolve the cancel response."""
        self.cancel.resolve(SimpleNamespace(return_code=code, goals_canceling=[
            SimpleNamespace(goal_id=SimpleNamespace(uuid=self.uuid))] if code == 0 else []))


def cancel_confirmed(h, g):
    """Acknowledge the cancel, then report CANCELED."""
    h.after(1, g.ack)
    h.after(2, lambda: g.finish(CANCELED))


def ordinary(status=SUCCEEDED, at=3, code=0):
    """Accept after one spin and finish after `at` spins."""
    def behave(h, g):
        h.after(1, lambda: g.accept.resolve(g.handle))
        if at is not None:
            h.after(at, lambda: g.finish(status, code))
    return behave


class Harness(FrontierExplorer):
    """FrontierExplorer with scripted futures, clocks, TF and selection (no ROS node)."""

    def __init__(self, enabled=False, response='stop', mode='motion', timeout=240.0):
        """Configure the real settings and seams."""
        self.events, self.messages, self.spins, self.actions = [], [], 0, []
        self.clock_ns, self.mono = 10_000 * MS, 0.0
        self.latest_map = SimpleNamespace(header=SimpleNamespace(frame_id='map'), n=0)
        self.stopping = False
        self.goals, self.behaviours = [], {}
        self.choices, self.choose_calls = [], []
        self.pose, self.heading, self.tf_stamps = (0.0, 0.0), 0.0, []
        self.seq = 0
        self.nav = SimpleNamespace(server_is_ready=lambda: True, send_goal_async=self._send)
        self.buffer = SimpleNamespace(can_transform=self._can, lookup_transform=self._lookup)
        self.configure(enabled, response, mode, timeout)

    # seams
    def get_logger(self):
        """Record log lines and R74 events."""
        def info(text):
            self.messages.append(text)
            if text.startswith('R74 '):
                self.events.append(json.loads(text[4:]))
        return SimpleNamespace(info=info, warn=info, error=info)

    def now_ns(self):
        """Return the scripted ROS clock."""
        return self.clock_ns

    def monotonic(self):
        """Return the scripted monotonic clock."""
        return self.mono

    def spin(self, timeout_s):
        """Advance both clocks by 100 ms, publish a new map and run due actions."""
        self.spins += 1
        self.mono += 0.1
        self.clock_ns += 100 * MS
        self.latest_map = SimpleNamespace(header=SimpleNamespace(frame_id='map'), n=self.spins)
        due = [a for a in self.actions if a[0] <= self.spins]
        self.actions = [a for a in self.actions if a[0] > self.spins]
        for _, action in due:
            action()

    def robot_pose(self, frame):
        """Return the scripted robot position."""
        return SimpleNamespace(x=self.pose[0], y=self.pose[1])

    def choose(self, attempted, departure_axis=None):
        """Return the next scripted selection."""
        self.choose_calls.append((list(attempted), departure_axis))
        return 'map', self.choices.pop(0) if self.choices else None

    def wait_for_tf_recovery(self, frame):
        """Record a post-TF-abort wait."""
        self.events.append({'ev': 'tf_recovery_wait'})

    def _can(self, frame, child, stamp):
        self.tf_stamps.append(stamp.nanoseconds)
        return True

    def _lookup(self, frame, child, stamp):
        h = self.heading
        return SimpleNamespace(transform=SimpleNamespace(
            translation=SimpleNamespace(x=self.pose[0], y=self.pose[1], z=0.0),
            rotation=SimpleNamespace(x=0.0, y=0.0, z=math.sin(h / 2), w=math.cos(h / 2))))

    def _send(self, request):
        goal = Goal(self, len(self.goals), request)
        self.goals.append(goal)
        self.behaviours.get(goal.index, ordinary())(self, goal)
        return goal.accept

    # scripting
    def after(self, spins, action):
        """Run action after this many further spins."""
        self.actions.append((self.spins + spins, action))

    def advise(self, *, onset=True, lifetime_ms=300, **kw):
        """Deliver one fresh request (or other advisory) now."""
        self.seq += 1
        kw.setdefault('source', self.clock_ns - 100 * MS)
        kw.setdefault('expires', self.clock_ns + lifetime_ms * MS)
        self.on_thermal_advisory(advisory(self.seq, self.clock_ns, onset=onset, **kw))

    def names(self):
        """Return the R74 event names in order."""
        return [e['ev'] for e in self.events]

    def first(self, name):
        """Return the first event with this name."""
        return next(e for e in self.events if e['ev'] == name)


def goal(x, departure=True):
    """Build a frontier goal, with recovery evidence when departure is true."""
    evidence = Departure(0.5, 0.5, 0.0, 0.0, 2) if departure else None
    return FrontierGoal(x, 0.0, 0.0, 1.0, 10, evidence)


class SettingsAndLatchTests(unittest.TestCase):
    """Startup validation and advisory authority, ordering and expiry."""

    def test_invalid_settings(self):
        """Reject unknown responses, modes and timeouts clearly."""
        validate_settings('stop', 'motion_direction', 240.0)
        validate_settings('recover', 'detection', 1)
        for args, text in ((('pause', 'motion', 1.0), 'thermal_response'),
                           (('stop', 'directional', 1.0), 'thermal_advisory_mode'),
                           (('stop', 'motion', 0.0), 'goal_timeout_s'),
                           (('stop', 'motion', float('nan')), 'goal_timeout_s')):
            with self.assertRaisesRegex(ValueError, text):
                validate_settings(*args)
        with self.assertRaisesRegex(ValueError, 'thermal_response'):
            Harness(True, 'Recover')
        settings = Harness(True).first('settings')
        self.assertEqual((settings['thermal_response'], settings['thermal_advisory_mode']),
                         ('stop', 'motion'))

    def test_authority_expiry_and_ordering(self):
        """Accept only fresh authoritative requests of the selected mode, in order."""
        latch = ThermalLatch('motion')
        t = 1000 * MS
        self.assertIsNone(latch.offer(advisory(1, t, mode='motion_direction'), t))
        self.assertIsNone(latch.offer(advisory(2, t, kind=PROVISIONAL), t))
        self.assertIsNone(latch.offer(advisory(3, t, has_expiry=False), t))
        self.assertIsNone(latch.offer(advisory(4, t, expires=t), t))       # invalid decision
        self.assertIsNone(latch.offer(advisory(5, t - 300 * MS), t))       # expired at receipt
        late = t + 300 * MS - 1                                            # last live instant
        self.assertEqual(latch.offer(advisory(6, t), late), 'new')         # missed onset
        self.assertIsNone(latch.offer(advisory(6, t), late))               # duplicate
        self.assertIsNone(latch.offer(advisory(5, t), late))               # older event
        # Sequence gaps (other modes, unpublished ticks) are renewals, not episodes.
        self.assertEqual(latch.offer(advisory(40, t + 100 * MS, kind=TICK), late), 'renewal')
        # An authoritative non-request ends the episode; the next request is new.
        latch.offer(advisory(41, t + 200 * MS, recommendation='monitor'), late)
        self.assertEqual(latch.offer(advisory(42, t + 300 * MS), t + 300 * MS), 'new')
        # A genuine onset is new even without an observed end.
        self.assertEqual(latch.offer(advisory(43, t + 400 * MS, onset=True), t + 400 * MS),
                         'new')
        # A request after the tracked one lapsed is new (missed end and onset).
        self.assertEqual(latch.offer(advisory(44, t + 800 * MS), t + 800 * MS), 'new')
        self.assertEqual(latch.discontinuities, 0)
        self.assertEqual(latch.episode, 4)
        self.assertEqual(latch.counts['renewal'], 1)

    def test_session_and_clock_discontinuity(self):
        """A new session or backward clock drops pending geometry and episode state."""
        latch = ThermalLatch('motion')
        t = 1000 * MS
        latch.offer(advisory(9, t), t)
        latch.pending = SimpleNamespace(cue=object(), cue_reason='captured')
        self.assertEqual(latch.offer(advisory(1, t + 10 * MS, session=2), t + 10 * MS), 'new')
        self.assertIsNone(latch.pending.cue)
        self.assertIn('new_session', latch.pending.cue_reason)
        self.assertIsNone(latch.offer(advisory(50, t, session=1), t + 20 * MS))  # old session
        self.assertEqual(latch.offer(advisory(2, t - 500 * MS, session=2), t - 500 * MS), 'new')
        self.assertEqual(latch.discontinuities, 2)


class OrdinaryRecoveryTests(unittest.TestCase):
    """Timeouts, aborts, the post-TF retry and the attempt limit (no thermal input)."""

    def test_tf_retry_then_invalid_path_then_limit(self):
        """One TF retry keeps exclusions; INVALID_PATH is excluded; --max-goals counts all."""
        h = Harness()
        h.choices = [goal(1.0, False), goal(1.0, False), goal(2.0, False)]
        h.behaviours = {0: ordinary(ABORTED, code=FollowPath.Result.TF_ERROR),
                        1: ordinary(ABORTED, code=FollowPath.Result.INVALID_PATH)}
        self.assertEqual(h.explore(True, 3), 'attempt limit')
        self.assertEqual([c[0] for c in h.choose_calls], [[], [], [(1.0, 0.0)]])
        self.assertEqual(h.names().count('tf_recovery_wait'), 1)
        self.assertEqual((h.mission.sent, h.mission.reached), (3, 1))

    def test_consecutive_tf_failure_and_one_goal_limit(self):
        """Persistent TF faults, or a one-goal limit, end the run without churning."""
        for limit, sends in ((0, 2), (1, 1)):
            h = Harness()
            h.choices = [goal(1.0, False)] * 2
            h.behaviours = {i: ordinary(ABORTED, code=FollowPath.Result.TF_ERROR)
                            for i in range(2)}
            with self.assertRaisesRegex(RuntimeError, 'no retry remaining'):
                h.explore(True, limit)
            self.assertEqual(len(h.goals), sends)

    def test_timeout_cancel_continues_elsewhere(self):
        """A confirmed timeout cancellation is ordinary: try elsewhere, not thermal."""
        h = Harness(True, 'recover', timeout=1.0)
        h.choices = [goal(1.0, False), goal(2.0, False)]
        h.behaviours = {0: ordinary(at=None)}
        self.assertEqual(h.explore(True, 2), 'attempt limit')
        self.assertEqual(h.goals[0].cancel_calls, 1)
        self.assertEqual(h.first('goal_result')['cause'], 'timeout')
        self.assertEqual(h.first('goal_result')['status'], 'CANCELED')
        self.assertIn('Frontier approach 1 timed out and is cancelled. Trying elsewhere.',
                      h.messages)
        self.assertNotIn('intervention', h.names())
        self.assertEqual(h.choose_calls[1][0], [(1.0, 0.0)])

    def test_transform_check_uses_a_post_abort_stamp(self):
        """The latest cached transform alone cannot satisfy the recovery check."""
        node = MagicMock()
        clock = node.get_clock.return_value
        stamps = [MagicMock(nanoseconds=n) for n in (100, 110, 120)]
        stamps[1].__gt__.return_value = True
        clock.now.side_effect = stamps
        node.buffer.can_transform.return_value = True
        node.wait.side_effect = lambda ready, seconds, description: ready()
        FrontierExplorer.wait_for_tf_recovery(node, 'map')
        node.buffer.can_transform.assert_called_once_with('map', 'base_link', stamps[2])


class OwnershipTests(unittest.TestCase):
    """Advice at send boundaries, during acceptance and racing results (stop response)."""

    def test_advice_during_acceptance_cancels_once(self):
        """Acceptance in flight is held; the accepted goal is then cancelled once."""
        h = Harness(True, 'stop')
        h.choices = [goal(1.0, False)]
        h.behaviours = {0: lambda h, g: (h.after(1, h.advise),
                                         h.after(3, lambda: g.accept.resolve(g.handle)))}
        self.assertEqual(h.explore(True, 0), 'thermal stop')
        self.assertEqual((len(h.goals), h.goals[0].cancel_calls), (1, 1))
        result = h.first('goal_result')
        self.assertEqual((result['cause'], result['status'], result['cancel']),
                         ('thermal', 'CANCELED', 'accepted'))

    def test_success_racing_cancel_keeps_the_request(self):
        """A success before the cancel ack settles ownership; the request still stops."""
        h = Harness(True, 'stop')
        h.choices = [goal(1.0, False)]

        def behave(h, g):
            ordinary(at=None)(h, g)
            h.after(3, h.advise)
            g.on_cancel = lambda h, g: h.after(1, lambda: g.finish(SUCCEEDED))
        h.behaviours = {0: behave}
        self.assertEqual(h.explore(True, 0), 'thermal stop')
        result = h.first('goal_result')
        self.assertEqual((result['status'], result['cancel']), ('SUCCEEDED', 'result_before_ack'))
        self.assertEqual((h.mission.sent, h.mission.reached, len(h.goals)), (1, 1, 1))

    def test_rejected_or_unanswered_cancel_sends_nothing_more(self):
        """Without a terminal result ownership is unresolved and no second goal is sent."""
        for on_cancel, disposition in ((lambda h, g: h.after(1, lambda: g.ack(1)), 'rejected'),
                                       (lambda h, g: None, 'ack_deadline')):
            h = Harness(True, 'recover')
            h.choices = [goal(1.0, False), goal(2.0)]

            def behave(h, g, on_cancel=on_cancel):
                ordinary(at=None)(h, g)
                h.after(3, h.advise)
                g.on_cancel = on_cancel
            h.behaviours = {0: behave}
            with self.assertRaisesRegex(OwnershipUnresolved, 'no terminal result'):
                h.explore(True, 0)
            self.assertEqual(len(h.goals), 1)
            self.assertEqual(h.first('ownership_unresolved')['cancel'], disposition)

    def test_between_goal_advice_suppresses_dispatch(self):
        """Advice between goals stops before the next send, without any cancel."""
        h = Harness(True, 'stop')
        h.choices = [goal(1.0, False), goal(2.0, False)]
        h.behaviours = {0: lambda h, g: (ordinary()(h, g), h.after(4, h.advise))}
        self.assertEqual(h.explore(True, 0), 'thermal stop')
        self.assertEqual((len(h.goals), h.goals[0].cancel_calls), (1, 0))
        self.assertFalse(h.first('intervention')['during_goal'])

    def test_operator_stop_cancels_and_never_replaces(self):
        """An operator stop cancels the owned goal and ends exploration."""
        h = Harness(True, 'recover')
        h.choices = [goal(1.0, False), goal(2.0)]
        h.behaviours = {0: lambda h, g: (ordinary(at=None)(h, g),
                                         h.after(3, lambda: setattr(h, 'stopping', True)))}
        with self.assertRaises(InterruptedError):
            h.explore(True, 0)
        self.assertEqual((len(h.goals), h.goals[0].cancel_calls), (1, 1))
        self.assertEqual(h.first('goal_result')['cause'], 'operator')

    def test_forward_approach_thermal_stop(self):
        """--test-forward-m stays single-goal and reports the thermal cancellation."""
        h = Harness(True, 'recover', 'motion_direction')
        h.behaviours = {0: lambda h, g: (ordinary(at=None)(h, g),
                                         h.after(3, lambda: h.advise(mode='motion_direction')))}
        self.assertEqual(fe.forward_approach(h, 3.0), 0)
        self.assertEqual(len(h.goals), 1)
        self.assertEqual(h.first('explorer_end')['reason'], 'thermal stop')


class ThermalRecoveryTests(unittest.TestCase):
    """The recover response: one replacement per encounter, then ordinary exploration."""

    def test_replacement_renewals_and_later_independent_encounter(self):
        """Renewals do not cancel the replacement; a later genuine onset is a new encounter."""
        h = Harness(True, 'recover')
        h.heading = 0.25
        h.choices = [goal(1.0, False), goal(-1.0), goal(3.0, False), goal(-2.0)]

        def renewals(h, g):
            ordinary(at=6)(h, g)
            for k in (2, 3, 4):  # same episode: renewed before the 2 s expiry lapses
                h.after(k, lambda: h.advise(onset=False, kind=TICK, lifetime_ms=2000))
        h.behaviours = {
            0: lambda h, g: (ordinary(at=None)(h, g),
                             h.after(3, lambda: h.advise(lifetime_ms=2000))),
            1: renewals,
            2: lambda h, g: (ordinary(at=None)(h, g), h.after(3, h.advise)),
            3: ordinary(),
        }
        self.assertEqual(h.explore(True, 0), 'no frontier')
        self.assertEqual([g.cancel_calls for g in h.goals], [1, 0, 1, 0])
        self.assertEqual([c[1] for c in h.choose_calls], [None, 0.25, None, 0.25, None])
        self.assertEqual(h.choose_calls[1][0], [(1.0, 0.0)])  # interrupted point excluded
        m = h.mission
        self.assertEqual((m.sent, m.reached, m.encounters, m.replacements_sent,
                          m.replacements_reached), (4, 2, 2, 2, 2))
        names = h.names()
        wanted = ('intervention', 'replacement_selected', 'goal_sent', 'recovered',
                  'resumed_ordinary_exploration')
        order = [n for n in names if n in wanted]
        self.assertEqual(order, ['goal_sent', 'intervention', 'replacement_selected',
                                 'goal_sent', 'recovered', 'goal_sent',
                                 'resumed_ordinary_exploration', 'intervention',
                                 'replacement_selected', 'goal_sent', 'recovered'])
        accepted = [e['episode'] for e in h.events if e['ev'] == 'thermal_accepted']
        self.assertEqual(accepted, [1, 2])
        self.assertEqual(h.latch.counts['renewal'], 3)
        self.assertTrue(h.first('thermal_accepted')['cue']['available'])

    def test_request_racing_success_reassesses_next_choice(self):
        """A request arriving with a success still leads to a recovery selection."""
        h = Harness(True, 'recover')
        h.choices = [goal(1.0, False), goal(-1.0), None]
        h.behaviours = {0: lambda h, g: (ordinary(at=None)(h, g),
                                         h.after(3, lambda: (g.finish(SUCCEEDED), h.advise())))}
        self.assertEqual(h.explore(True, 0), 'no frontier')
        self.assertEqual(h.goals[0].cancel_calls, 0)
        self.assertIsNotNone(h.choose_calls[1][1])
        self.assertEqual(h.mission.replacements_reached, 1)

    def test_new_intervention_during_replacement_stops(self):
        """A distinct new episode cancels the replacement and stops unresolved."""
        h = Harness(True, 'recover')
        h.choices = [goal(1.0, False), goal(-1.0)]
        h.behaviours = {0: lambda h, g: (ordinary(at=None)(h, g), h.after(3, h.advise)),
                        1: lambda h, g: (ordinary(at=None)(h, g), h.after(3, h.advise))}
        reason = h.explore(True, 0)
        self.assertEqual(reason, 'recovery unresolved: a new thermal intervention '
                                 'interrupted the replacement')
        self.assertEqual([g.cancel_calls for g in h.goals], [1, 1])
        self.assertEqual(h.mission.replacements_reached, 0)

    def test_unresolved_recovery_reasons(self):
        """Missing geometry, a distant robot, no alternative or a failed replacement stop."""
        cases = {
            'no source': ({'source': None}, (0.0, 0.0), [goal(-1.0)], 0),
            'zero source': ({'source': 0}, (0.0, 0.0), [goal(-1.0)], 0),
            'moved': ({}, (1.5, 0.0), [goal(-1.0)], 0),
            'no alternative': ({}, (0.0, 0.0), [None], 0),
            'replacement failed': ({}, (0.0, 0.0), [goal(-1.0)], 1),
        }
        expected = {'no source': 'no source time', 'zero source': 'latest TF',
                    'moved': 'moved 1.50 m', 'no alternative': 'no suitable alternative',
                    'replacement failed': 'replacement ended ABORTED'}
        for name, (advice, pose, choices, replacements) in cases.items():
            h = Harness(True, 'recover')
            h.choices = [goal(1.0, False)] + choices

            def first(h, g, advice=advice, pose=pose):
                ordinary(at=None)(h, g)
                h.after(3, lambda: (h.advise(**advice), setattr(h, 'pose', pose)))
            h.behaviours = {0: first, 1: ordinary(ABORTED, code=FollowPath.Result.INVALID_PATH)}
            reason = h.explore(True, 0)
            self.assertIn(expected[name], reason, name)
            self.assertTrue(reason.startswith('recovery unresolved'), name)
            self.assertEqual(h.mission.replacements_sent, replacements, name)
            self.assertEqual(len(h.goals), 1 + replacements, name)
        # The cue is looked up at the source acquisition time, never at time 0 (latest).
        h = Harness(True, 'recover')
        h.advise(source=4321 * MS)
        self.assertEqual(set(h.tf_stamps), {4321 * MS})

    def test_attempt_limit_precedes_replacement(self):
        """--max-goals is honoured before any replacement is dispatched."""
        h = Harness(True, 'recover')
        h.choices = [goal(1.0, False), goal(-1.0)]
        h.behaviours = {0: lambda h, g: (ordinary(at=None)(h, g), h.after(3, h.advise))}
        self.assertEqual(h.explore(True, 1), 'attempt limit')
        self.assertEqual(len(h.goals), 1)

    def test_operator_stop_during_recovery_is_not_a_failure(self):
        """An operator stop while recovering is recorded as an interruption."""
        h = Harness(True, 'recover')
        h.choices = [goal(1.0, False), goal(-1.0)]
        h.behaviours = {0: lambda h, g: (ordinary(at=None)(h, g), h.after(3, h.advise)),
                        1: lambda h, g: (ordinary(at=None)(h, g),
                                         h.after(3, lambda: setattr(h, 'stopping', True)))}
        with self.assertRaises(InterruptedError):
            h.explore(True, 0)
        self.assertEqual(h.first('recovery_interrupted')['cause'], 'operator')
        self.assertEqual([g.cancel_calls for g in h.goals], [1, 1])
