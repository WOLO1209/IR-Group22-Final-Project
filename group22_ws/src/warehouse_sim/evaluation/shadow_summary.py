"""Validate and score thermal shadow trials from the supervisor trace and driver record."""
import bisect
import hashlib
import json
import math
import sys

from outputs import open_output, output_path
from warehouse_sim.thermal_shadow_coordinator import EVENT_NAMES, MODES, replay_trace

SCORING_VERSION = 'r63-score-2'
AUTHORITATIVE = ('session_start', 'finalized', 'tick')
KIND_CODES = {name: code for code, name in EVENT_NAMES.items()}
REQUEST = 'request_reassessment'
MODE_NAMES = [m.value for m in MODES]
FIXTURE = 'shadow_trial_source'
S = 1_000_000_000
ENDING_CLASSES = (
    ('evidence_expired', 'thermal_expiry'), ('empty_frame', 'empty_frame'),
    ('motion_stopped', 'motion_change'), ('motion_reverse', 'motion_change'),
    ('motion_turning', 'motion_change'), ('excessive_rotation', 'motion_change'),
    ('excessive_translation', 'motion_change'), ('motion_unavailable', 'motion_support_lapse'),
    ('direction_unavailable', 'missing_rays'), ('lateral_clipping', 'direction_change'),
    ('off_axis', 'direction_change'))


class InvalidTrial(ValueError):
    """The recording or truth cannot support primary scoring."""


def union_length(intervals, start, end):
    """Measure of the union of half-open intervals intersected with [start, end)."""
    total, cursor = 0, start
    for a, b in sorted((max(a, start), min(b, end)) for a, b in intervals):
        if b <= a or b <= cursor:
            continue
        total += b - max(a, cursor)
        cursor = b
    return total


def request_intervals(states, capture_end):
    """[(start, end, onset)]: each request holds until min(expiry, next state, capture_end)."""
    out = []
    for i, (t, d) in enumerate(states):
        if d['recommendation'] != REQUEST:
            continue
        until = states[i + 1][0] if i + 1 < len(states) else capture_end
        end = min(d['expires'], until, capture_end)
        if end > t:
            out.append((t, end, bool(d['onset'])))
        elif d['onset']:
            out.append((t, t, True))  # an onset that earned nothing (stale on receipt)
    return out


def window_metrics(intervals, start, end):
    """Credit of one mode's request intervals in [start, end)."""
    covered = union_length([(a, b) for a, b, _ in intervals], start, end)
    # An onset exactly at start belongs to this window. A boundary renewal
    # continues a carry-in only when the preceding interval reaches start.
    carry_in = any(a < start < b for a, b, _ in intervals) or (
        any(a < start == b for a, b, _ in intervals)
        and any(a == start < b and not onset for a, b, onset in intervals))
    onsets = sum(1 for a, b, onset in intervals if onset and b > a and start <= a < end)
    first = min((max(a, start) for a, b, _ in intervals if b > start and a < end and b > a),
                default=None)
    return {'valid_ns': covered, 'coverage': covered / (end - start), 'any': covered > 0,
            'carry_in': carry_in, 'new_onsets': onsets,
            'latency_ns': None if (first is None or carry_in) else first - start}


def trace_events(rows, require_meta=True):
    """Check the trace chain and replay; return its events (raises InvalidTrial)."""
    events = [r for r in rows if r.get('t') == 'event']
    if require_meta and (not rows or rows[0].get('t') != 'meta'):
        raise InvalidTrial('trace has no metadata record (not an R6.3 recording)')
    if [r['seq'] for r in events] != list(range(1, len(events) + 1)):
        raise InvalidTrial('incomplete event sequence in the trace')
    pubs = [r['seq'] for r in rows if r.get('t') == 'pub']
    if pubs != [r['seq'] for r in events if r['published']]:
        raise InvalidTrial('trace publication records do not match published events')
    if any(r.get('t') == 'reset' for r in rows) or len({r['session'] for r in events}) != 1:
        raise InvalidTrial('reset or more than one session')
    last = 0
    for r in events:
        if r['prev_pub'] != last:
            raise InvalidTrial(f'event {r["seq"]}: previous published {r["prev_pub"]} != {last}')
        if r['published']:
            last = r['seq']
    mismatches = replay_trace(rows)
    if mismatches:
        raise InvalidTrial(f'replay mismatch: {mismatches[0]}')
    return events


def policy_states(events):
    """Per mode, the ordered (decision time, decision) of every authoritative event."""
    states = {m: [] for m in MODE_NAMES}
    for r in events:
        if r['kind'] in AUTHORITATIVE:
            for d in r['decisions']:
                states[d['mode']].append((r['ros'], d))
    return states


def clock_bounds(clock, steady_ns):
    """Return observer /clock stamps sampled at or before and at or after receipt."""
    steadies = [c[0] for c in clock]
    i = bisect.bisect_right(steadies, steady_ns)
    lower = clock[i - 1][1] if i > 0 else None
    j = bisect.bisect_left(steadies, steady_ns)
    upper = clock[j][1] if j < len(clock) else None
    return lower, upper


def delivered_groups(events, receipts, clock, capture_start, capture_end):
    """
    Check receipts against the trace; return (complete groups, problems, notes).

    Published events decided within the capture must arrive complete. Before the
    capture starts (driver still connecting) the delivered state is unknown.
    """
    if any(b[0] < a[0] or b[1] < a[1] for a, b in zip(clock, clock[1:])):
        return [], ['observer clock record goes backwards'], {}
    expected = {r['seq']: r for r in events if r['published']}
    got, duplicates, problems = {}, 0, []
    session = events[0]['session']
    for m in receipts:
        event = expected.get(m['seq'])
        if m['session'] != session or event is None:
            problems.append(f'receipt for unpublished event {m["session"]}/{m["seq"]}')
            continue
        decision = next((d for d in event['decisions'] if d['mode'] == m['mode']), None)
        if decision is None or m['count'] != len(event['decisions']) or \
                m['kind'] != KIND_CODES[event['kind']] or m['decision'] != event['ros'] or \
                m['recommendation'] != decision['recommendation'] or \
                m['expires'] != decision['expires'] or m['onset'] != decision['onset']:
            problems.append(f'receipt {m["seq"]}/{m["mode"]} differs from the trace')
            continue
        group = got.setdefault(m['seq'], {})
        if m['mode'] in group:
            duplicates += 1
            continue
        group[m['mode']] = m
    groups, incomplete = [], []
    for seq, event in sorted(expected.items()):
        modes = {d['mode'] for d in event['decisions']}
        have = got.get(seq, {})
        if set(have) != modes:
            if capture_start <= event['ros'] <= capture_end:
                incomplete.append(seq)
            continue
        steady = max(m['steady'] for m in have.values())
        lower, upper = clock_bounds(clock, steady)
        groups.append({'seq': seq, 'kind': event['kind'], 'decision': event['ros'],
                       'steady': steady, 'lower': lower, 'upper': upper,
                       'pub_steady': None, 'decisions': event['decisions']})
    if incomplete:
        problems.append(f'{len(incomplete)} published groups missing or incomplete '
                        f'(first {incomplete[0]})')
    if any(g['upper'] is None or g['lower'] is None for g in groups
           if capture_start <= g['decision'] <= capture_end):
        problems.append('a receipt lies outside the observer clock record')
    return groups, problems, {'duplicate_receipts': duplicates}


def delivered_states(groups, bound='upper'):
    """Per mode, ordered (receipt sim time, decision) of complete authoritative groups."""
    states = {m: [] for m in MODE_NAMES}
    for g in groups:  # sequence order = publication order
        if g['kind'] not in AUTHORITATIVE or g[bound] is None:
            continue
        for d in g['decisions']:
            states[d['mode']].append((max(g[bound], g['decision']), d))
    for mode in states:  # a later group cannot have an earlier receipt
        fixed, last = [], None
        for t, d in states[mode]:
            last = t if last is None else max(last, t)
            fixed.append((last, d))
        states[mode] = fixed
    return states


def _integrate(pose, v, w, dt):
    x, y, yaw = pose
    if abs(w) < 1e-12:
        return x + v * dt * math.cos(yaw), y + v * dt * math.sin(yaw), yaw
    r = v / w
    return (x + r * (math.sin(yaw + w * dt) - math.sin(yaw)),
            y - r * (math.cos(yaw + w * dt) - math.cos(yaw)), yaw + w * dt)


def nominal_segments(trial):
    """[(label, duration s, v, w, start pose)] of the scripted drive from the start pose."""
    pose = (trial['start']['x'], trial['start']['y'], trial['start']['yaw'])
    out = []
    for seg in trial['segments']:
        s, v, w = seg.get('s', 0.0), seg.get('v', 0.0), seg.get('w', 0.0)
        out.append((seg['label'], s, v, w, pose))
        pose = _integrate(pose, v, w, s)
    return out


def nominal_pose_at(trial, marks, t):
    """Nominal pose at sim time t, each segment anchored at its own command mark."""
    times = {label: ns for label, ns, _ in marks}
    current = None
    for label, s, v, w, pose in nominal_segments(trial):
        if label in times and times[label] <= t:
            current = _integrate(pose, v, w, min((t - times[label]) / S, s))
    return current


def pose_at(poses, t, max_gap_ns):
    """Linearly interpolated (x, y, yaw) at t, or None outside coverage or across a gap."""
    stamps = [p[0] for p in poses]
    i = bisect.bisect_left(stamps, t)
    if i < len(poses) and stamps[i] == t:
        return tuple(poses[i][2:5])
    if i == 0 or i == len(poses) or stamps[i] - stamps[i - 1] > max_gap_ns:
        return None
    a, b = poses[i - 1], poses[i]
    f = (t - a[0]) / (b[0] - a[0])
    dyaw = math.remainder(b[4] - a[4], 2 * math.pi)
    return a[2] + f * (b[2] - a[2]), a[3] + f * (b[3] - a[3]), a[4] + f * dyaw


def coverage_gap(poses, start, end):
    """Largest gap between pose samples covering [start, end] (inf if not covered)."""
    inside = [p[0] for p in poses if start <= p[0] <= end]
    before = [p[0] for p in poses if p[0] < start][-1:]
    after = [p[0] for p in poses if p[0] > end][:1]
    stamps = before + inside + after
    if not before or not after:
        return math.inf
    return max(b - a for a, b in zip(stamps, stamps[1:]))


def first_entry(poses, fixture, radius, since):
    """(T, bracket gap ns, index) of the first entry after since, or None."""
    prev = None
    for i, p in enumerate(poses):
        if p[0] < since:
            continue
        d = math.hypot(p[2] - fixture['x'], p[3] - fixture['y'])
        if prev is not None and prev[1] > radius >= d:
            t = prev[0] + (prev[1] - radius) / (prev[1] - d) * (p[0] - prev[0])
            return int(round(t)), p[0] - prev[0], i
        prev = (p[0], d)
    return None


def encounter(trial, rules, driver):
    """Return (window, details); raises InvalidTrial for ambiguous or off-script truth."""
    poses = driver['poses']
    if (not poses or any(len(p) != 5 or not all(math.isfinite(x) for x in p) for p in poses)
            or any(b[0] <= a[0] for a, b in zip(poses, poses[1:]))):
        raise InvalidTrial('invalid or unordered world poses')
    marks = _marks(driver)
    fixture = trial['fixture']
    radius = rules['zone_radius_m']
    margin = rules['clearance_margin_m']
    gap = int(rules['max_pose_gap_s'] * S)
    capture_end = marks['end']
    window = trial['window']

    def distance(t):
        p = pose_at(poses, t, gap)
        return None if p is None else math.hypot(p[0] - fixture['x'], p[1] - fixture['y'])

    details = {}
    if window['kind'] == 'entry':
        created = marks['fixture_verified']
        if coverage_gap(poses, created, created) > gap or distance(created) <= radius:
            raise InvalidTrial('positive trial: missing or already inside at verification')
        found = first_entry(poses, fixture, radius, marks['fixture_verified'])
        if found is None:
            raise InvalidTrial('positive trial: no measured entry into the zone')
        entry, bracket, index = found
        if bracket > gap:
            raise InvalidTrial('positive trial: entry bracket exceeds the pose gap limit')
        hold = entry + int(rules['inside_hold_s'] * S)
        if capture_end < hold or any(
                math.hypot(p[2] - fixture['x'], p[3] - fixture['y']) > radius
                for p in poses[index:] if p[0] <= hold):
            raise InvalidTrial('positive trial: entry is not followed by a held inside interval')
        start = entry + int(rules['positive_window_s'][0] * S)
        end = entry + int(rules['positive_window_s'][1] * S)
        late = (entry + int(rules['late_window_s'][0] * S),
                entry + int(rules['late_window_s'][1] * S))
        d0 = distance(start)
        if d0 is None or d0 < radius + margin:
            raise InvalidTrial('positive trial: not clearly outside the zone at window start')
        details.update(entry_ns=entry, bracket_ns=bracket, late=late, distance_at_start=d0)
        check_end = max(hold, late[1])
        guard_end = max(check_end, entry + int(rules['end_guard_s'] * S))
    else:
        start = marks[window['segment']] + int(window['offset_s'] * S)
        end = start + int(rules['negative_window_duration_s'] * S)
        check_end = end + int(rules['lookahead_s'] * S)
        guard_end = check_end
        inside = [p for p in poses if start <= p[0] <= check_end
                  and math.hypot(p[2] - fixture['x'], p[3] - fixture['y']) < radius + margin]
        if inside:
            raise InvalidTrial('negative trial: robot within zone + margin before the look-ahead '
                               'ends')
        entered = first_entry(poses, fixture, radius, marks['fixture_verified'])
        if entered is not None and entered[0] < check_end:
            raise InvalidTrial('negative trial: entered the zone')
    if start < marks['fixture_verified'] + int(rules['warmup_guard_s'] * S):
        raise InvalidTrial('window starts before the fixture warm-up guard')
    if capture_end < guard_end:
        raise InvalidTrial('recording ends before the end guard (truncated)')
    if coverage_gap(poses, marks['fixture_verified'], check_end) > gap:
        raise InvalidTrial('world-pose coverage gap in the scored interval')
    # Compare at matching times: a stationary robot on the nominal path
    # cannot stand in for a pass. Include the guard and interpolated ends.
    samples = [(t, x, y, yaw) for t, _, x, y, yaw in poses if start < t < check_end]
    samples.extend((t, *pose_at(poses, t, gap)) for t in (start, check_end))
    deviation = 0.0
    headings = []
    for t, x, y, yaw in samples:
        nominal = nominal_pose_at(trial, driver['marks'], t)
        deviation = max(deviation, math.hypot(x - nominal[0], y - nominal[1]))
        headings.append(abs(math.degrees(math.remainder(yaw - nominal[2], 2 * math.pi))))
    if window['kind'] == 'entry' and distance(hold) > radius:
        raise InvalidTrial('positive trial: outside at the end of the inside hold')
    if window['kind'] != 'entry' and min(distance(start), distance(check_end)) < radius + margin:
        raise InvalidTrial('negative trial: clearance margin violated at a boundary')
    details.update(path_deviation_m=deviation, heading_deviation_deg=max(headings))
    if deviation > rules['path_tolerance_m'] or max(headings) > rules['heading_tolerance_deg']:
        raise InvalidTrial(f'off-script trajectory: path {deviation:.3f} m, heading '
                           f'{max(headings):.1f} deg')
    return (start, end), details


def ending_class(reasons):
    for reason, label in ENDING_CLASSES:
        if reason in reasons:
            return label
    return 'other'


def episodes(states, start, end, max_age_ns):
    """Onsets and classified endings (policy time) of each mode within [start, end)."""
    out = {}
    for mode, seq in states.items():
        onsets, endings = 0, {}
        previous = None
        for t, d in seq:
            if previous is not None:
                last_valid = previous['expires']
                label = None
                ending = t
                if t >= last_valid:
                    ending = last_valid
                    label = ('thermal_expiry' if ending == previous['source'] + max_age_ns
                             else 'motion_support_lapse')
                elif d['recommendation'] != REQUEST:
                    label = ending_class(d['reasons'])
                if label and start <= ending < end:
                    endings[label] = endings.get(label, 0) + 1
            previous = d if d['recommendation'] == REQUEST else None
            if previous is not None and d['onset'] and start <= t < end:
                onsets += 1
        out[mode] = {'onsets': onsets, 'endings': endings}
    return out


def _stats(values, scale=1e6):
    if not values:
        return {'n': 0}
    v = sorted(values)
    return {'n': len(v), 'median': v[len(v) // 2] / scale,
            'p95': v[min(len(v) - 1, int(math.ceil(0.95 * len(v))) - 1)] / scale,
            'max': v[-1] / scale}


def input_diagnostics(rows, events, freshness_ns, start, end):
    """Availability and timing of inputs whose decisions fall in [start, end)."""
    fin = [r for r in events if r['kind'] == 'finalized' and start <= r['ros'] < end]
    odom = [r for r in rows if r.get('t') == 'in' and r['kind'] == 'odom'
            and r['result'] == 'accepted' and r['ros'] is not None and start <= r['ros'] < end]
    stamps = sorted(r['stamp'] for r in odom)
    gaps = [b - a for a, b in zip(stamps, stamps[1:])]
    joins = {}
    for r in fin:
        joins[r['join']] = joins.get(r['join'], 0) + 1
    positive = [r for r in fin if r['regions']]
    counts = {}
    for r in rows:
        if r.get('t') == 'count' and r.get('stamp') is not None and start <= r['stamp'] < end:
            counts[r['key']] = counts.get(r['key'], 0) + 1
    return {
        'finalized': len(fin), 'joins': joins, 'positive_frames': len(positive),
        'positive_with_directions': sum(1 for r in positive
                                        if all(d is not None for _, d in r['regions'])),
        'positive_clipped': sum(1 for r in positive if any(c for c, _ in r['regions'])),
        'source_to_decision_ms': _stats([r['ros'] - r['frame'] for r in fin]),
        'odom_processing_age_ms': _stats([r['ros'] - r['stamp'] for r in odom]),
        'odom_gaps_ms': _stats(gaps),
        'odom_gaps_over_freshness': sum(1 for g in gaps if g > freshness_ns),
        'counted_drops': counts}


def publication_timing(rows, events, groups, start, end):
    pubs = {r['seq']: r['steady'] for r in rows if r.get('t') == 'pub'}
    ev = {r['seq']: r for r in events}
    sel = [g for g in groups if start <= g['decision'] < end]
    return {
        'decision_to_publication_steady_ms': _stats(
            [(pubs[s] - ev[s]['steady']) * S for s in pubs if start <= ev[s]['ros'] < end]),
        'publication_to_receipt_steady_ms': _stats(
            [g['steady'] - pubs[g['seq']] * S for g in sel if g['seq'] in pubs]),
        'decision_to_receipt_sim_ms': _stats([g['upper'] - g['decision'] for g in sel
                                              if g['upper'] is not None]),
        'receipt_clock_uncertainty_ms': _stats([g['upper'] - g['lower'] for g in sel
                                                if g['upper'] is not None
                                                and g['lower'] is not None])}


def clock_stall(clock, start, end):
    """Longest steady interval (s) without sim-time advance among samples in [start, end]."""
    worst, last_advance, last_sim = 0, None, None
    for steady, sim in clock:
        if sim < start or sim > end:
            continue
        if last_sim is None or sim > last_sim:
            if last_advance is not None:
                worst = max(worst, steady - last_advance)
            last_advance, last_sim = steady, sim
    return worst / S


def measured_motion(poses, start, end):
    """Mean measured forward speed (m/s) and yaw rate (rad/s) of world poses in [start, end)."""
    sel = [p for p in poses if start <= p[0] < end]
    if len(sel) < 2:
        return None
    dt = (sel[-1][0] - sel[0][0]) / S
    dyaw = sum(math.remainder(b[4] - a[4], 2 * math.pi) for a, b in zip(sel, sel[1:]))
    forward = sum((b[2] - a[2]) * math.cos(a[4]) + (b[3] - a[3]) * math.sin(a[4])
                  for a, b in zip(sel, sel[1:]))
    return {'speed_mps': forward / dt, 'yaw_rate_radps': dyaw / dt}


def segment_report(rows, events, policy, driver, config):
    """Per scripted segment: measured motion, inputs and policy-time episodes."""
    marks = [(label, ns) for label, ns, _ in driver['marks']]
    poses = sorted(driver['poses'])
    out = []
    for (label, start), (_, end) in zip(marks, marks[1:]):
        if end <= start:
            continue
        out.append({'segment': label, 'start': start, 'end': end,
                    'measured': measured_motion(poses, start, end),
                    'episodes': episodes(policy, start, end, config['max_age_ns']),
                    'inputs': input_diagnostics(rows, events,
                                                config['current_motion_freshness_ns'],
                                                start, end)})
    return out


def _marks(driver):
    return {label: ns for label, ns, _ in driver['marks']}


def driver_problems(driver, trial, rules):
    checks = driver['checks']
    marks = _marks(driver)
    problems = []
    for label in ('fixture_verified', 'end'):
        if label not in marks:
            problems.append(f'missing {label} mark')
    fixture = driver.get('fixture')
    if fixture is None or (fixture['x'], fixture['y'], fixture['kelvin']) != (
            trial['fixture']['x'], trial['fixture']['y'], trial['fixture']['kelvin']):
        problems.append('fixture not created as declared')
    if checks.get('heated_models_start') != [] or \
            checks.get('heated_models_end') != [FIXTURE] or \
            checks.get('fixture_present_end') != trial['fixture']['kelvin']:
        problems.append('ambiguous fixture: other heated models or fixture not present at end')
    if checks.get('paused_start') or checks.get('paused_end'):
        problems.append('simulation paused')
    if checks.get('cmd_vel_publishers_start') != 1 or checks.get('cmd_vel_publishers_end') != 1:
        problems.append('motion ownership not exclusive')
    if not problems:
        stall = clock_stall(driver['clock'], marks['fixture_verified'], marks['end'])
        if stall > rules['max_clock_stall_s']:
            problems.append(f'unplanned pause: sim time stalled {stall:.2f} s')
    return problems


def score_trial(rows, driver, rules):
    """Validate one trial and score every mode; returns a report dict (never raises)."""
    trial = driver['trial']
    report = {'scoring_version': SCORING_VERSION, 'trial_id': driver['trial_id'],
              'family': trial['family'], 'label': trial['label'], 'valid': False,
              'invalid_reasons': []}
    try:
        problems = driver_problems(driver, trial, rules)
        if problems:
            raise InvalidTrial('; '.join(problems))
        events = trace_events(rows)
        config = report['policy_config'] = rows[0]['policy']
        marks = _marks(driver)
        capture_end = marks['end']
        if events[-1]['ros'] < capture_end:
            raise InvalidTrial('trace ends before the capture end (missing tail)')
        capture_start = driver['marks'][0][1]
        groups, problems, notes = delivered_groups(events, driver['receipts'], driver['clock'],
                                                   capture_start, capture_end)
        report.update(notes)
        widest = max((g['upper'] - g['lower'] for g in groups if g['upper'] is not None
                      and g['lower'] is not None
                      and capture_start <= g['decision'] <= capture_end), default=0)
        if widest > rules['max_receipt_clock_uncertainty_s'] * S:
            problems.append(f'observer clock sample spacing {widest / 1e6:.0f} ms is too coarse')
        if problems:
            raise InvalidTrial('; '.join(problems))
        policy = policy_states(events)
        report['segments'] = segment_report(rows, events, policy, driver, config)
        report['timing'] = publication_timing(rows, events, groups, marks['fixture_verified'],
                                              capture_end)
        report['observer_clock_stall_s'] = clock_stall(driver['clock'], marks['fixture_verified'],
                                                       capture_end)
        report['episodes_whole_trial'] = episodes(
            policy, marks['fixture_verified'], capture_end, config['max_age_ns'])
        if trial['window']['kind'] == 'none':  # development diagnostics only
            report['valid'] = True
            return report
        (start, end), details = encounter(trial, rules, driver)
    except InvalidTrial as error:
        report['invalid_reasons'].append(str(error))
        return report
    report['valid'] = True
    report['window'] = [start, end]
    report['truth'] = details
    delivered = {b: delivered_states(groups, b) for b in ('upper', 'lower')}
    late = details.get('late')
    modes = {}
    for mode in MODE_NAMES:
        p_int = request_intervals(policy[mode], capture_end)
        d_int = request_intervals(delivered['upper'][mode], capture_end)
        d_low = request_intervals(delivered['lower'][mode], capture_end)
        primary = window_metrics(d_int, start, end)
        entry = {'delivered': primary, 'policy_time': window_metrics(p_int, start, end),
                 'delivered_lower_bound': window_metrics(d_low, start, end)}
        if trial['label'] == 'positive':
            late_any = union_length([(a, b) for a, b, _ in d_int], *late) > 0
            entry['outcome'] = ('timely_carry_in' if primary['carry_in'] else
                                'timely_new' if primary['any'] else
                                'late_only' if late_any else 'absent')
        else:
            entry['outcome'] = 'nuisance' if primary['any'] else 'clear'
        entry['sensitive'] = (entry['delivered_lower_bound']['any'] != primary['any']
                              or entry['delivered_lower_bound']['carry_in']
                              != primary['carry_in'])
        modes[mode] = entry
    report['modes'] = modes
    report['episodes_in_window'] = episodes(policy, start, end, config['max_age_ns'])
    report['inputs_in_window'] = input_diagnostics(
        rows, events, config['current_motion_freshness_ns'], start, end)
    return report


def aggregate(reports):
    """Paired family-level summary of trial reports (invalid trials listed, not scored)."""
    valid = [r for r in reports if r['valid']]
    if len({r['trial_id'] for r in valid}) != len(valid):
        raise InvalidTrial('multiple valid attempts for one trial id')
    out = {'attempted': len(reports), 'valid': len(valid),
           'invalid': [[r['trial_id'], r['invalid_reasons']] for r in reports if not r['valid']],
           'modes': {}}
    pos = [r for r in valid if r['label'] == 'positive']
    neg = [r for r in valid if r['label'] == 'negative']
    neg_s = sum(r['window'][1] - r['window'][0] for r in neg) / S
    for mode in MODE_NAMES:
        outcomes = {}
        for r in pos:
            o = r['modes'][mode]['outcome']
            outcomes[o] = outcomes.get(o, 0) + 1
        active = sum(r['modes'][mode]['delivered']['valid_ns'] for r in neg) / S
        out['modes'][mode] = {
            'positives': len(pos), 'positive_outcomes': outcomes,
            'timely': sum(r['modes'][mode]['delivered']['any'] for r in pos),
            'mean_positive_coverage': (sum(r['modes'][mode]['delivered']['coverage']
                                           for r in pos) / len(pos)) if pos else None,
            'negatives': len(neg),
            'negatives_with_request': sum(r['modes'][mode]['delivered']['any'] for r in neg),
            'nuisance_active_per_negative_s': active / neg_s if neg_s else None,
            'nuisance_new_onsets': sum(r['modes'][mode]['delivered']['new_onsets'] for r in neg),
            'nuisance_carry_ins': sum(r['modes'][mode]['delivered']['carry_in'] for r in neg),
            'sensitive_trials': [r['trial_id'] for r in valid if r['modes'][mode]['sensitive']]}
    families = {}
    for r in valid:
        fam = families.setdefault(r['family'], {m: {} for m in MODE_NAMES})
        for mode in MODE_NAMES:
            o = r['modes'][mode]['outcome']
            fam[mode][o] = fam[mode].get(o, 0) + 1
    out['families'] = families
    out['pairs'] = {}
    for a, b in (('motion', 'detection'), ('motion_direction', 'motion')):
        rows = []
        for r in valid:
            ma, mb = r['modes'][a]['delivered'], r['modes'][b]['delivered']
            rows.append({'trial_id': r['trial_id'], 'family': r['family'], 'label': r['label'],
                         a: ma['any'], b: mb['any'],
                         'coverage_difference': ma['coverage'] - mb['coverage']})
        out['pairs'][f'{a}_vs_{b}'] = {
            'trials': rows,
            'discordant': {f'{a}_only': sum(x[a] and not x[b] for x in rows),
                           f'{b}_only': sum(x[b] and not x[a] for x in rows)}}
    return out


def summarize(rows, marks=()):
    """Policy-time requests per driver segment; also reads headerless R6.2 traces."""
    events = trace_events(rows, require_meta=False)
    if not any(r['kind'] == 'finalized' for r in events):
        raise InvalidTrial('no finalized observations in trace')
    states = policy_states(events)
    last = max(r['ros'] for r in events)
    intervals = [(a[0], a[1], b[1]) for a, b in zip(marks, marks[1:])]
    intervals.append(('whole_trace', min(r['ros'] for r in events), last))
    result = {}
    for label, start, end in intervals:
        metrics = {}
        for mode in MODE_NAMES:
            spans = request_intervals(states[mode], last)
            metrics[mode] = {
                'onsets': sum(1 for a, b, onset in spans if onset and b > a and start <= a < end),
                'request_ns': union_length([(a, b) for a, b, _ in spans], start, end)}
        result[label] = metrics
    return result


def check_geometry(trial, rules, obstacles, interior, step_s=0.01):
    """Problems of a trial's nominal drive against the warehouse geometry and its window."""
    problems = []
    fixture, radius = trial['fixture'], rules['zone_radius_m']
    clearance = rules['obstacle_clearance_m']
    t, samples = 0.0, []
    for label, s, v, w, pose in nominal_segments(trial):
        n = max(1, int(math.ceil(s / step_s)))
        for k in range(n + 1):
            x, y, yaw = _integrate(pose, v, w, s * k / n)
            samples.append((t + s * k / n, x, y, yaw, label))
        t += s
    for _, x, y, _, label in samples:
        if not (interior['x'][0] + clearance <= x <= interior['x'][1] - clearance
                and interior['y'][0] + clearance <= y <= interior['y'][1] - clearance):
            problems.append(f'{label}: leaves the interior at ({x:.2f}, {y:.2f})')
            break
        hit = next((o['name'] for o in obstacles
                    if o['x'][0] - clearance < x < o['x'][1] + clearance
                    and o['y'][0] - clearance < y < o['y'][1] + clearance), None)
        if hit:
            problems.append(f'{label}: within {clearance} m of {hit} at ({x:.2f}, {y:.2f})')
            break
    marks, t = {}, 0.0
    for seg in trial['segments']:
        marks.setdefault(seg['label'], t)
        t += seg.get('s', 0.0)
    created = marks['create_fixture']

    def dist(sample):
        return math.hypot(sample[1] - fixture['x'], sample[2] - fixture['y'])

    def bearing(sample):
        return math.degrees(math.remainder(
            math.atan2(fixture['y'] - sample[2], fixture['x'] - sample[1]) - sample[3],
            2 * math.pi))
    window = trial['window']
    info = {}
    if window['kind'] == 'entry':
        entry = next((s for s, p in zip(samples[1:], samples) if dist(p) > radius >= dist(s)),
                     None)
        if entry is None:
            return problems + ['positive trial never enters the zone'], info
        start = entry[0] + rules['positive_window_s'][0]
        end = entry[0] + rules['positive_window_s'][1]
        info['entry_s'] = round(entry[0], 2)
        if dist(min(samples, key=lambda s: abs(s[0] - start))) < radius + rules[
                'clearance_margin_m']:
            problems.append('not clearly outside at window start')
        horizon = entry[0] + rules['end_guard_s']
    else:
        start = marks[window['segment']] + window['offset_s']
        end = start + rules['negative_window_duration_s']
        horizon = end + rules['lookahead_s']
        near = min(dist(s) for s in samples if start <= s[0] <= horizon)
        info['min_distance_through_lookahead_m'] = round(near, 3)
        if near < radius + rules['clearance_margin_m']:
            problems.append(f'negative window + look-ahead comes within {near:.2f} m')
    if start < created + rules['warmup_guard_s']:
        problems.append('window starts inside the warm-up guard')
    if horizon > t:
        problems.append('script ends before the end guard / look-ahead')
    in_window = [s for s in samples if start <= s[0] < end]
    bearings = [bearing(s) for s in in_window]
    info.update(window_s=[round(start, 2), round(end, 2)],
                bearing_deg=[round(min(bearings), 1), round(max(bearings), 1)],
                distance_m=[round(min(map(dist, in_window)), 2),
                            round(max(map(dist, in_window)), 2)],
                script_s=round(t, 2))
    return problems, info


def score_recording(raw_protocol, rows, driver):
    """Bind a full trial report to the chosen scenario and frozen settings."""
    protocol = json.loads(raw_protocol)
    freeze = protocol.get('freeze')
    if driver['trial'] != protocol['trials'].get(driver['trial_id']):
        raise InvalidTrial('driver trial differs from the selected scenario')
    if driver.get('scenarios_sha256') != hashlib.sha256(raw_protocol).hexdigest():
        raise InvalidTrial('scenario file digest differs from capture')
    if freeze:
        if (not rows or rows[0].get('policy') != freeze['policy_config']
                or rows[0].get('settings') != freeze['coordinator_settings']
                or SCORING_VERSION != freeze['scoring_version']):
            raise InvalidTrial('recording or scorer differs from freeze')
        xy = driver.get('verified_fixture_xy', [])
        target = driver['trial']['fixture']
        if len(xy) != 2 or not math.hypot(xy[0] - target['x'], xy[1] - target['y']) <= 1e-5:
            raise InvalidTrial('missing or inconsistent measured fixture position')
    return score_trial(rows, driver, protocol['rules'])


def _load_json(path, lines=False):
    with open(path) as stream:
        return [json.loads(line) for line in stream] if lines else json.load(stream)


def main(args):
    """Write the requested result to an explicit JSON file; return the exit status."""
    status = 0
    if args[:1] == ['--aggregate'] and len(args) >= 3:  # OUT REPORT.json...
        out = output_path(args[1])
        result = aggregate([_load_json(path) for path in args[2:]])
    elif args[:1] == ['--segments'] and len(args) in (3, 4):  # OUT TRACE [DRIVER]
        out = output_path(args[1])
        marks = [m[:2] for m in _load_json(args[3])['marks']] if len(args) == 4 else []
        result = summarize(_load_json(args[2], lines=True), marks)
    elif len(args) == 4 and not args[0].startswith('--'):  # SCENARIOS TRACE DRIVER OUT
        out = output_path(args[3])
        with open(args[0], 'rb') as stream:
            protocol = stream.read()
        driver = _load_json(args[2])
        try:
            result = score_recording(protocol, _load_json(args[1], lines=True), driver)
        except (KeyError, TypeError, ValueError) as error:
            result = {'trial_id': driver.get('trial_id'), 'valid': False,
                      'invalid_reasons': [str(error)]}
        status = 0 if result['valid'] else 1
    else:
        sys.exit('usage: shadow_summary.py SCENARIOS.json TRACE.jsonl DRIVER.json REPORT.json\n'
                 '       shadow_summary.py --aggregate OUT.json REPORT.json...\n'
                 '       shadow_summary.py --segments OUT.json TRACE.jsonl [DRIVER.json]')
    with open_output(out) as stream:
        json.dump(result, stream, indent=1)
        stream.write('\n')
    return status


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
