# Acceptance check: recorded thermal observations against their rays (R1-R3.1).
#
# Usage: check_rays.py [--startup-missing N] INPUT [[--startup-missing N] INPUT ...]
#
# INPUT is a capture folder (index.json plus one <encounter>.json per entry,
# from capture.py) or a recorder file (live.json, from rec.py). Both store
# parallel lists: 'stamps' (image acquisition stamp, ns), 'live_obs' and
# 'live_rays'. The recorders joined /thermal/observations and /thermal/rays by
# header stamp, so entry i of all three lists shares one stamp by
# construction; this tool checks that the join key is a valid acquisition
# time (an int in [0, MAX_STAMP_NS], the contract source_stamp_ns has in
# warehouse_sim/thermal_observation_ros.py; bool and float are rejected), unique
# and increasing. It is not an independent ray stamp (none was recorded).
#
# Each frame must have an observation (thermal_link) and a ray frame
# (base_link output, thermal_link source) with one ray per region, in region
# order: [index, ox, oy, oz, dx, dy, dz]. Every value must be finite; the
# origin must be thermal_link in base_link; each direction must be a unit
# vector equal to the pinhole ray through the region centroid with the
# R1-validated intrinsics. Frames with no regions are counted as valid empty
# frames. A missing ray frame fails, except within the first N frames of an
# input that follows --startup-missing N (documented start-up gaps only).
#
# Exit 0 only if every input has at least one frame and nothing failed.
import json
import math
import os
import sys

FX = FY = 277.19135641132203  # R1-validated thermal intrinsics (320 x 240)
CX, CY = 159.5, 119.5  # published principal point with the -0.5 px shift
ORIGIN = (0.185, -0.04, 0.13)  # thermal_link in base_link (model.sdf, static TF)
# Recorded values are JSON round trips of float64; R1-R3.1 geometry tests use
# 1e-12 on synthetic inputs and 1e-9 where TF is involved.
ORIGIN_TOL = DIRECTION_TOL = NORM_TOL = 1e-9
# Same bound as thermal_observation_ros.MAX_STAMP_NS (int32 sec, 1e9 ns), kept
# here so this offline tool needs no ROS packages; a test checks they agree.
NS_PER_SECOND = 1_000_000_000
MAX_STAMP_NS = (2**31 - 1) * NS_PER_SECOND + (NS_PER_SECOND - 1)


def load(path):
    """Return [(name, record)] for a capture folder or a recorder file."""
    if os.path.isdir(path):
        with open(os.path.join(path, 'index.json')) as f:
            index = json.load(f)
        records = []
        for eid in index:
            with open(os.path.join(path, eid + '.json')) as f:
                records.append((f'{path}/{eid}', json.load(f)))
        return records
    with open(path) as f:
        return [(path, json.load(f))]


def expected_direction(u, v):
    d = (1.0, (CX - u) / FX, (CY - v) / FY)
    n = math.sqrt(sum(c * c for c in d))
    return tuple(c / n for c in d)


def finite(values):
    return all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)
               for x in values)


def check_frame(obs, rays, totals):
    """Return a problem string, or None. Updates the error maxima."""
    if obs.get('frame_id') != 'thermal_link':
        return f"observation frame {obs.get('frame_id')!r}"
    if rays.get('frame_id') != 'base_link' or rays.get('source_frame') != 'thermal_link':
        return f"ray frames {rays.get('frame_id')!r} / {rays.get('source_frame')!r}"
    regions, items = obs.get('regions'), rays.get('rays')
    if not isinstance(regions, list) or not isinstance(items, list):
        return 'regions or rays not a list'
    if not rays.get('n') == len(items) == len(regions):
        return f"{len(regions)} regions, {len(items)} rays, n={rays.get('n')}"
    for i, (region, ray) in enumerate(zip(regions, items)):
        if len(region) != 8 or len(ray) != 7:
            return f'region {i}: {len(region)} region fields, {len(ray)} ray fields'
        if not finite(region) or not finite(ray):
            return f'region {i}: non-finite value'
        if ray[0] != i:
            return f'ray {i} has index {ray[0]}'
        origin, direction = ray[1:4], ray[4:7]
        e_origin = max(abs(a - b) for a, b in zip(origin, ORIGIN))
        e_norm = abs(math.sqrt(sum(c * c for c in direction)) - 1.0)
        e_dir = max(abs(a - b) for a, b in zip(direction, expected_direction(*region[4:6])))
        totals['max_origin_err'] = max(totals['max_origin_err'], e_origin)
        totals['max_norm_err'] = max(totals['max_norm_err'], e_norm)
        totals['max_direction_err'] = max(totals['max_direction_err'], e_dir)
        if e_origin > ORIGIN_TOL or e_norm > NORM_TOL or e_dir > DIRECTION_TOL:
            return (f'ray {i}: origin err {e_origin:.3g}, norm err {e_norm:.3g}, '
                    f'direction err {e_dir:.3g}')
    return None


def check_record(name, record, startup_missing, totals, problems):
    try:
        stamps, observations, ray_frames = (
            record['stamps'], record['live_obs'], record['live_rays'])
    except KeyError as missing:
        problems.append(f'{name}: missing {missing}')
        return
    if not stamps:
        problems.append(f'{name}: no frames')
        return
    if not len(stamps) == len(observations) == len(ray_frames):
        problems.append(f'{name}: {len(stamps)} stamps, {len(observations)} observations, '
                        f'{len(ray_frames)} ray frames')
        return
    invalid = next((i for i, s in enumerate(stamps)
                    if type(s) is not int or not 0 <= s <= MAX_STAMP_NS), None)
    if invalid is not None:
        problems.append(f'{name}[{invalid}]: stamp {stamps[invalid]!r} is not an int '
                        f'in [0, {MAX_STAMP_NS}]')
        return
    if any(b <= a for a, b in zip(stamps, stamps[1:])):
        problems.append(f'{name}: stamps not unique, increasing integers')
        return
    if record.get('rays_without_obs', 0):
        problems.append(f"{name}: {record['rays_without_obs']} ray frames had no observation")
    totals['inputs'] += 1
    for i, (stamp, obs, rays) in enumerate(zip(stamps, observations, ray_frames)):
        if obs is None:
            problems.append(f'{name}[{i}] stamp {stamp}: image without observation')
            continue
        totals['observation_frames'] += 1
        if rays is None:
            if i < startup_missing and all(r is None for r in ray_frames[:i]):
                totals['documented_startup_missing'] += 1
            else:
                problems.append(f'{name}[{i}] stamp {stamp}: no ray frame')
            continue
        problem = check_frame(obs, rays, totals)
        if problem:
            problems.append(f'{name}[{i}] stamp {stamp}: {problem}')
            continue
        n = len(obs['regions'])
        totals['matched_frame_pairs'] += 1
        totals['empty_frames' if n == 0 else 'frames_with_regions'] += 1
        totals['multi_region_frames'] += n > 1
        totals['rays'] += n


def main(argv):
    totals = {'inputs': 0, 'observation_frames': 0, 'matched_frame_pairs': 0,
              'empty_frames': 0, 'frames_with_regions': 0, 'multi_region_frames': 0,
              'rays': 0, 'documented_startup_missing': 0, 'max_origin_err': 0.0,
              'max_norm_err': 0.0, 'max_direction_err': 0.0}
    problems: list[str] = []
    startup_missing, paths = 0, []
    args = list(argv)
    while args:
        arg = args.pop(0)
        if arg == '--startup-missing':
            startup_missing = int(args.pop(0))
            continue
        paths.append((arg, startup_missing))
        startup_missing = 0
    if not paths:
        print(__doc__ or 'usage: check_rays.py [--startup-missing N] INPUT ...')
        return 2
    for path, allowed in paths:
        try:
            records = load(path)
        except (OSError, ValueError) as error:
            problems.append(f'{path}: {error}')
            continue
        if not records:
            problems.append(f'{path}: no records')
        for name, record in records:
            check_record(name, record, allowed, totals, problems)
    if totals['observation_frames'] == 0:
        problems.append('no frames checked')
    print(json.dumps({'totals': totals, 'problems': len(problems)}, indent=1))
    for problem in problems[:20]:
        print('FAIL', problem)
    return 1 if problems else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
