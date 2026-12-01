"""
Offline trajectory metrics in simulation time (evaluation only, no ROS or Gazebo).

Input: robot reference-point samples (t_ns, x, y) in one simulation-time
domain and one planar world frame, and a half-open interval [start_ns,
end_ns). Conventions (METRIC_CONVENTIONS is recorded with every summary):

- Timestamps are integer nanoseconds. A decrease anywhere is a clock reset and
  makes the input invalid. Equal timestamps with the same position are one
  sample (counted as merged); with different positions they are invalid.
- Positions must be finite. Between samples the position is linearly
  interpolated; nothing is extrapolated. The interval must be bracketed by a
  sample at or before start_ns and one at or after end_ns, and no two
  consecutive samples spanning any part of the interval may be more than
  max_gap_ns apart. Otherwise the result is 'incomplete' and no metric is
  reported (incomplete coverage is never reported as a measured zero).
- Thermal zone: an open disc (strict interior) of zone_radius_m around one
  thermal-source centre. Crossings are found by line-circle intersection on
  every segment, so a pass between two outside samples counts. Exposure
  intervals are merged when they meet at a shared vertex (within 1 ns, the
  timestamp resolution); pieces shorter than 1 ns are numerical tangency
  and are dropped. An entry is the start of a merged interval after
  start_ns: a pure tangent is no entry and no entry is assigned at the window
  start (starts_inside reports that case). Without a thermal source the
  minimum distance is None (unavailable) and exposure and entries are zero.
- Distance travelled is the summed horizontal segment length. Stationary
  time is the summed duration of segments whose mean translational speed is
  at most speed_tolerance_mps (pure rotation is stationary).
- Configuration numbers (interval, gap, speed tolerance, centre, radius) must be
  finite and not Boolean; malformed configuration or samples give a structured
  'invalid' result, never an exception.
- The zone radius is an evaluator convention, not a validated safety distance.
"""
import math

NS = 1_000_000_000
EPS_NS = 1.0  # timestamp resolution: merge/drop threshold for exposure pieces

METRIC_CONVENTIONS = {
    'version': 1,
    'time': 'integer simulation ns; half-open interval [start_ns, end_ns)',
    'interpolation': 'linear between samples; no extrapolation; max_gap_ns bound',
    'duplicates': 'equal t and equal (x, y) merged; equal t with other (x, y) invalid',
    'reset': 'any decreasing timestamp invalidates the input',
    'zone': 'open disc (strict interior) of zone_radius_m around one thermal centre',
    'entries': 'outside-to-inside transitions after start_ns; tangents and window start '
               'excluded; contiguous exposure through shared vertices merged (1 ns)',
    'stationary': 'segments with mean translational speed <= speed_tolerance_mps',
    'zone_radius_is_safety_distance': False,
}


class Incomplete(Exception):
    """Coverage of the interval is insufficient; no metric is reported."""


class Invalid(Exception):
    """The input cannot be a single valid trajectory."""


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value):
    """Return True for a finite real number that is not a Boolean."""
    return isinstance(value, (int, float)) and not isinstance(value, bool) \
        and math.isfinite(value)


def clean_samples(samples):
    """Return ([(t, x, y)], merged duplicate count) or raise Invalid."""
    if not isinstance(samples, (list, tuple)):
        raise Invalid(f'samples must be a list of (t_ns, x, y), not {type(samples).__name__}')
    out = []
    merged = 0
    for index, sample in enumerate(samples):
        if not isinstance(sample, (list, tuple)) or len(sample) != 3:
            raise Invalid(f'sample {index} is not (t_ns, x, y)')
        t, x, y = sample
        if not _is_int(t):
            raise Invalid(f'sample {index} timestamp {t!r} is not integer ns')
        if not (_is_number(x) and _is_number(y)):
            raise Invalid(f'sample {index} position ({x!r}, {y!r}) is not finite')
        if out and t < out[-1][0]:
            raise Invalid(f'timestamp decreases at sample {index} ({out[-1][0]} -> {t}): '
                          f'clock reset')
        if out and t == out[-1][0]:
            if (x, y) != out[-1][1:]:
                raise Invalid(f'conflicting duplicate samples at t={t}')
            merged += 1
            continue
        out.append((t, float(x), float(y)))
    return out, merged


def _interpolate(a, b, t):
    ta, xa, ya = a
    tb, xb, yb = b
    if t == ta:
        return a
    if t == tb:
        return b
    f = (t - ta) / (tb - ta)
    return (t, xa + f * (xb - xa), ya + f * (yb - ya))


def clip(samples, start_ns, end_ns, max_gap_ns):
    """Return the clipped polyline [(t, x, y)] covering [start_ns, end_ns], or raise."""
    problems = []
    if not samples or samples[0][0] > start_ns:
        problems.append('no pose sample at or before the interval start')
    if not samples or samples[-1][0] < end_ns:
        problems.append('no pose sample at or after the interval end')
    gaps = [(a[0], b[0] - a[0]) for a, b in zip(samples, samples[1:])
            if b[0] > start_ns and a[0] < end_ns and b[0] - a[0] > max_gap_ns]
    for t, gap in gaps[:5]:
        problems.append(f'pose gap of {gap / 1e6:.1f} ms after t={t} exceeds '
                        f'{max_gap_ns / 1e6:.1f} ms')
    if len(gaps) > 5:
        problems.append(f'{len(gaps) - 5} further pose gaps exceed the limit')
    if problems:
        raise Incomplete('; '.join(problems))
    out = []
    for a, b in zip(samples, samples[1:]):
        if b[0] <= start_ns or a[0] >= end_ns:
            continue
        p = _interpolate(a, b, max(a[0], start_ns))
        q = _interpolate(a, b, min(b[0], end_ns))
        if not out:
            out.append(p)
        out.append(q)
    if not out:  # a sample exactly at start == end cannot happen (end > start)
        raise Incomplete('no pose segment intersects the interval')
    return out


def _segment_distance(a, b, centre):
    ax, ay = a[1] - centre[0], a[2] - centre[1]
    dx, dy = b[1] - a[1], b[2] - a[2]
    length2 = dx * dx + dy * dy
    if length2 == 0.0:
        return math.hypot(ax, ay)
    s = min(1.0, max(0.0, -(ax * dx + ay * dy) / length2))
    return math.hypot(ax + s * dx, ay + s * dy)


def _inside(point, centre, radius):
    return math.hypot(point[1] - centre[0], point[2] - centre[1]) < radius


def _segment_exposure(a, b, centre, radius):
    """Return (t_in, t_out) of the strict-interior part of segment a-b, or None."""
    ta, tb = a[0], b[0]
    a_in, b_in = _inside(a, centre, radius), _inside(b, centre, radius)
    ax, ay = a[1] - centre[0], a[2] - centre[1]
    dx, dy = b[1] - a[1], b[2] - a[2]
    length2 = dx * dx + dy * dy
    if length2 == 0.0:
        return (ta, tb) if a_in else None
    length = math.sqrt(length2)
    # Perpendicular distance from the cross product: exact for an axis-aligned tangent.
    h = abs(dx * ay - dy * ax) / length
    if h >= radius and not (a_in or b_in):
        return None  # line misses the disc or is tangent to it
    mid = -(ax * dx + ay * dy) / length2
    half = math.sqrt(max(0.0, radius * radius - h * h)) / length
    lo = 0.0 if a_in else max(0.0, mid - half)
    hi = 1.0 if b_in else min(1.0, mid + half)
    if hi <= lo:
        return None
    t_in = ta if lo == 0.0 else ta + lo * (tb - ta)
    t_out = tb if hi == 1.0 else ta + hi * (tb - ta)
    return (t_in, t_out) if t_out - t_in >= EPS_NS else None


def zone_metrics(path, centre, radius):
    """Minimum distance, exposure (s), entries and starts_inside on a clipped path."""
    if centre is None:
        return {'min_thermal_distance_m': None, 'thermal_exposure_s': 0.0,
                'thermal_entries': 0, 'starts_inside': False}
    minimum = min(_segment_distance(a, b, centre) for a, b in zip(path, path[1:]))
    pieces = [p for p in (_segment_exposure(a, b, centre, radius)
                          for a, b in zip(path, path[1:])) if p is not None]
    merged = []
    for t_in, t_out in pieces:
        if merged and t_in - merged[-1][1] <= EPS_NS:
            merged[-1][1] = max(merged[-1][1], t_out)
        else:
            merged.append([t_in, t_out])
    start = path[0][0]
    return {
        'min_thermal_distance_m': minimum,
        'thermal_exposure_s': sum(t_out - t_in for t_in, t_out in merged) / NS,
        'thermal_entries': sum(1 for t_in, _ in merged if t_in - start > EPS_NS),
        'starts_inside': _inside(path[0], centre, radius),
    }


def motion_metrics(path, speed_tolerance_mps):
    """Horizontal distance travelled (m) and translationally stationary time (s)."""
    travelled = 0.0
    stationary_ns = 0
    for a, b in zip(path, path[1:]):
        step = math.hypot(b[1] - a[1], b[2] - a[2])
        travelled += step
        dt = b[0] - a[0]
        if step <= speed_tolerance_mps * dt / NS:
            stationary_ns += dt
    return {'distance_travelled_m': travelled, 'stationary_s': stationary_ns / NS}


def trajectory_metrics(samples, start_ns, end_ns, *, max_gap_ns, speed_tolerance_mps,
                       thermal_centre=None, zone_radius_m=None):
    """
    Score one trajectory over [start_ns, end_ns); never raises for bad input.

    Returns {'status': 'complete' | 'incomplete' | 'invalid', 'problems',
    'interval_ns', 'parameters', 'coverage', 'metrics'}; 'metrics' is None
    unless the status is 'complete'.
    """
    centre_ok = isinstance(thermal_centre, (list, tuple)) and len(thermal_centre) == 2 \
        and all(_is_number(v) for v in thermal_centre)
    result = {
        'status': 'invalid', 'problems': [], 'interval_ns': [start_ns, end_ns],
        'parameters': {'max_gap_ns': max_gap_ns, 'speed_tolerance_mps': speed_tolerance_mps,
                       'thermal_centre': list(thermal_centre) if centre_ok
                       else None if thermal_centre is None else repr(thermal_centre),
                       'zone_radius_m': zone_radius_m},
        'coverage': None, 'metrics': None}
    try:
        if not (_is_int(start_ns) and _is_int(end_ns)) or end_ns <= start_ns:
            raise Invalid(f'interval [{start_ns!r}, {end_ns!r}) is not a positive integer-ns '
                          f'interval')
        if not _is_int(max_gap_ns) or max_gap_ns <= 0:
            raise Invalid(f'max_gap_ns {max_gap_ns!r} is not a positive integer')
        if not (_is_number(speed_tolerance_mps) and speed_tolerance_mps >= 0):
            raise Invalid(f'speed tolerance {speed_tolerance_mps!r} is not a finite number >= 0')
        if zone_radius_m is not None and not (_is_number(zone_radius_m) and zone_radius_m > 0):
            raise Invalid(f'zone radius {zone_radius_m!r} is not a finite number > 0')
        if thermal_centre is not None and not (centre_ok and zone_radius_m is not None):
            raise Invalid(f'thermal centre {thermal_centre!r} needs two finite, non-Boolean '
                          f'coordinates and a zone radius')
        cleaned, merged = clean_samples(samples)
        result['coverage'] = {
            'samples': len(cleaned), 'duplicates_merged': merged,
            'first_ns': cleaned[0][0] if cleaned else None,
            'last_ns': cleaned[-1][0] if cleaned else None,
            'largest_gap_in_interval_ns': max(
                (b[0] - a[0] for a, b in zip(cleaned, cleaned[1:])
                 if b[0] > start_ns and a[0] < end_ns), default=None)}
        path = clip(cleaned, start_ns, end_ns, max_gap_ns)
    except Invalid as error:
        result['problems'].append(str(error))
        return result
    except Incomplete as error:
        result['status'] = 'incomplete'
        result['problems'].append(str(error))
        return result
    metrics = {'duration_s': (end_ns - start_ns) / NS}
    metrics.update(zone_metrics(path, thermal_centre, zone_radius_m))
    metrics.update(motion_metrics(path, speed_tolerance_mps))
    result['status'] = 'complete'
    result['metrics'] = metrics
    return result
