# Offline, paired scoring of detector thresholds on captured frames.
#
# Usage: score.py frames_dir set(dev|heldout|char) out.json [thresholds...]
#
# Ground truth (source poses, robot pose) is used ONLY here, offline, to label
# recordings. The detector itself is replayed exactly: one
# extract_thermal_regions(image, threshold=t) per frame, as fire_detection does,
# with the legacy warning rule hot_pixel_count > 50.
import json
import math
import os
import sys
from types import SimpleNamespace

from hazard_perception.thermal_regions import extract_thermal_regions
import numpy as np
from warehouse_sim.hazard_discovery import discovered_hazard_indices

# ---- Declared scoring rule (frozen before held-out scoring) -------------------
FX = FY = 277.19135641132203       # R1-validated thermal intrinsics
CX, CY = 159.5, 119.5             # published (160, 120) with the -0.5 px shift
CAM = (0.185, -0.04, 0.13)        # thermal_link in base_link
CONE_RADIUS, CONE_HEIGHT = 0.25, 0.6
MATCH_MARGIN_PX = 4               # region centroid inside projected bbox +- 4 px
SCORED_FRAMES = 10                # static encounters: first 10 frames after creation
MIN_POSITIVE_FRAMES = 8           # 'repeatable' within an encounter: >= 8 of 10
DEADLINE_S = 1.0                  # first positive within 1 s of first eligible frame
MOVING_MAX_RANGE_M = 7.5          # moving pass: eligible while range <= 7.5 m
MOVING_MIN_FRACTION = 0.8         # and >= 80 % of eligible frames positive
WARNING_MIN_HOT = 50              # fire_detection: warn if hot_pixel_count > 50
DISCOVERY_MIN_AREA = 50


def project_cone(robot, source_xy):
    """Projected (u0, u1, v0, v1) image bbox of the source cone, or None if not in view."""
    rx, ry, rz, yaw = robot
    c, s = math.cos(yaw), math.sin(yaw)
    cam = (rx + c * CAM[0] - s * CAM[1], ry + s * CAM[0] + c * CAM[1], rz + CAM[2])
    us, vs = [], []
    for k in range(36):
        a = 2 * math.pi * k / 36
        for z, r in ((0.0, CONE_RADIUS), (CONE_HEIGHT / 2, CONE_RADIUS / 2)):
            us_vs = _project(cam, c, s, source_xy[0] + r * math.cos(a),
                             source_xy[1] + r * math.sin(a), z)
            if us_vs:
                us.append(us_vs[0])
                vs.append(us_vs[1])
    apex = _project(cam, c, s, source_xy[0], source_xy[1], CONE_HEIGHT)
    if apex:
        us.append(apex[0])
        vs.append(apex[1])
    if not us:
        return None
    u0, u1 = max(min(us), 0.0), min(max(us), 319.0)
    v0, v1 = max(min(vs), 0.0), min(max(vs), 239.0)
    if u0 > u1 or v0 > v1:
        return None
    return u0, u1, v0, v1


def _project(cam, c, s, x, y, z):
    dx, dy, dz = x - cam[0], y - cam[1], z - cam[2]
    xb, yb = c * dx + s * dy, -s * dx + c * dy  # body frame: x forward, y left
    if xb <= 0.05:
        return None
    return CX - FX * yb / xb, CY - FY * dz / xb


def source_range(robot, source_xy):
    rx, ry, _, yaw = robot
    cx = rx + math.cos(yaw) * CAM[0] - math.sin(yaw) * CAM[1]
    cy = ry + math.sin(yaw) * CAM[0] + math.cos(yaw) * CAM[1]
    return math.hypot(source_xy[0] - cx, source_xy[1] - cy)


def matches(region, bbox):
    u0, u1, v0, v1 = bbox
    u, v = region.centroid_xy
    return (u0 - MATCH_MARGIN_PX <= u <= u1 + MATCH_MARGIN_PX
            and v0 - MATCH_MARGIN_PX <= v <= v1 + MATCH_MARGIN_PX)


def robot_at(meta, stamp_ns):
    track = meta.get('robot_track')
    if not track:
        return meta['robot_world']
    t = stamp_ns * 1e-9
    best = min(track, key=lambda row: abs(row[0] - t) if row[1] else 1e9)
    return best[1]


def discovery_names(extraction, robot, sources):
    obs = SimpleNamespace(image_width=extraction.image_width, regions=[
        SimpleNamespace(area_px=r.area_px, centroid_x=r.centroid_xy[0])
        for r in extraction.regions])
    odom = SimpleNamespace(position=SimpleNamespace(x=0.0, y=0.0),
                           orientation=SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0))
    info = SimpleNamespace(k=[FX, 0, CX, 0, FY, CY, 0, 0, 1], width=320)
    origin = (robot[0], robot[1], robot[3])
    return discovered_hazard_indices(obs, info, odom, [tuple(s['xy']) for s in sources], origin)


def score_encounter(images, meta, threshold):
    stamps = meta['stamps']
    moving = meta['kind'] in ('moving', 'negative_moving')
    n = len(stamps) if moving else min(SCORED_FRAMES, len(stamps))
    sources = meta['sources']
    per_source = [{'celsius': s['celsius'], 'eligible': [], 'positive': [], 'areas': [],
                   'peak': [], 'discovered': []} for s in sources]
    warnings = nuisance = hot_frames = 0
    wrong_names = 0
    for i in range(n):
        ext = extract_thermal_regions(images[i], threshold=threshold)
        robot = robot_at(meta, stamps[i])
        hot_frames += ext.hot_pixel_count > 0
        warnings += ext.hot_pixel_count > WARNING_MIN_HOT
        matched = set()
        for j, src in enumerate(sources):
            bbox = project_cone(robot, src['xy'])
            eligible = bbox is not None and (
                not moving or source_range(robot, src['xy']) <= MOVING_MAX_RANGE_M)
            hit = [k for k, r in enumerate(ext.regions) if bbox and matches(r, bbox)]
            matched.update(hit)
            ps = per_source[j]
            if eligible:
                ps['eligible'].append(stamps[i])
                if hit:
                    ps['positive'].append(stamps[i])
                    ps['areas'].append(sum(ext.regions[k].area_px for k in hit))
                    ps['peak'].append(max(ext.regions[k].max_intensity for k in hit))
        nuisance += len(ext.regions) - len(matched)
        if sources:
            names = discovery_names(ext, robot, sources)
            for j in set(names):
                per_source[j - 1]['discovered'].append(stamps[i])
            # Wrong-name check: every large matched region should name its own source.
            for k, r in enumerate(ext.regions):
                if r.area_px < DISCOVERY_MIN_AREA:
                    continue
                boxes = [project_cone(robot, src['xy']) for src in sources]
                own = [j for j, bbox in enumerate(boxes) if bbox and matches(r, bbox)]
                single = SimpleNamespace(image_width=320, regions=[
                    SimpleNamespace(area_px=r.area_px, centroid_x=r.centroid_xy[0])])
                got = discovered_hazard_indices(
                    single, SimpleNamespace(k=[FX], width=320),
                    SimpleNamespace(position=SimpleNamespace(x=0.0, y=0.0),
                                    orientation=SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0)),
                    [tuple(s['xy']) for s in sources], (robot[0], robot[1], robot[3]))
                if got and own and got[0] - 1 not in own:
                    wrong_names += 1
    results = []
    for ps in per_source:
        el, pos = ps['eligible'], ps['positive']
        first_el = el[0] if el else None
        first_pos = pos[0] if pos else None
        latency = (first_pos - first_el) * 1e-9 if first_pos is not None else None
        if moving:
            detected = bool(el) and latency is not None and latency <= DEADLINE_S \
                and len(pos) >= MOVING_MIN_FRACTION * len(el)
        else:
            detected = len(pos) >= MIN_POSITIVE_FRAMES and latency is not None \
                and latency <= DEADLINE_S
        results.append({'celsius': ps['celsius'], 'eligible_frames': len(el),
                        'positive_frames': len(pos), 'latency_s': latency,
                        'detected': detected,
                        'area_px_median': float(np.median(ps['areas'])) if ps['areas'] else None,
                        'peak_px': max(ps['peak']) if ps['peak'] else None,
                        'discovery_frames': len(ps['discovered'])})
    return {'frames': n, 'warning_frames': warnings, 'hot_frames': hot_frames,
            'nuisance_regions': nuisance, 'wrong_discovery_names': wrong_names,
            'sources': results}


def main():
    frames_dir, which, out = sys.argv[1], sys.argv[2], sys.argv[3]
    thresholds = [int(t) for t in sys.argv[4:]] or [180]
    index = json.load(open(os.path.join(frames_dir, 'index.json')))
    report = {'set': which, 'thresholds': thresholds, 'encounters': {}}
    for eid in index:
        meta = json.load(open(os.path.join(frames_dir, eid + '.json')))
        if meta['set'] != which:
            continue
        images = np.load(os.path.join(frames_dir, eid + '.npz'))['images']
        entry = {'kind': meta['kind'], 'by_threshold': {}}
        # Replay check: offline extraction at the live threshold must equal the live observation.
        mismatches = 0
        for i, live in enumerate(meta['live_obs']):
            if live is None:
                continue
            ext = extract_thermal_regions(images[i], threshold=live['threshold'])
            offline = [[r.bbox_xywh[0], r.bbox_xywh[1], r.bbox_xywh[2], r.bbox_xywh[3],
                        r.centroid_xy[0], r.centroid_xy[1], r.area_px, r.max_intensity]
                       for r in ext.regions]
            mismatches += (offline != live['regions']) or (ext.hot_pixel_count != live['hot'])
        with_live = sum(o is not None for o in meta['live_obs'])
        entry['live_replay'] = {'frames_with_live_obs': with_live,
                                'mismatches': mismatches}
        values, counts = np.unique(images[:SCORED_FRAMES], return_counts=True)
        entry['pixel_histogram'] = {int(v): int(c) for v, c in zip(values, counts)}
        for t in thresholds:
            entry['by_threshold'][t] = score_encounter(images, meta, t)
        report['encounters'][eid] = entry
    json.dump(report, open(out, 'w'), indent=1)


if __name__ == '__main__':
    main()
