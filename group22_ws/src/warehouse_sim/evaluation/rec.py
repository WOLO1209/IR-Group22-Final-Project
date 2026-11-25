# Record live observations, rays, discovery events and spawner topics.
# Usage: rec.py seconds out_dir
import json
import os
import sys
import time
from typing import Any

from geometry_msgs.msg import PoseArray
from hazard_interfaces.msg import ThermalFrameObservation, ThermalRayFrame
from outputs import open_output, output_path
import rclpy
from rclpy.parameter import Parameter
from std_msgs.msg import String

duration, out = float(sys.argv[1]), output_path(sys.argv[2])  # never inside evaluation/
os.makedirs(out, exist_ok=True)
rclpy.init()
node = rclpy.create_node('r5_recorder', parameter_overrides=[
    Parameter('use_sim_time', Parameter.Type.BOOL, True)])
obs, rays, events, fires, boxes = {}, {}, [], [], []


def ns(s):
    return s.sec * 10**9 + s.nanosec


def now():
    return node.get_clock().now().nanoseconds


def on_observation(m):
    obs[ns(m.header.stamp)] = {
        'threshold': m.threshold, 'min_area_px': m.min_area_px, 'hot': m.hot_pixel_count,
        'frame_id': m.header.frame_id,
        'regions': [[r.bbox_x, r.bbox_y, r.bbox_width, r.bbox_height, r.centroid_x,
                     r.centroid_y, r.area_px, r.max_intensity] for r in m.regions]}


def on_rays(m):
    rays[ns(m.header.stamp)] = {
        'frame_id': m.header.frame_id, 'source_frame': m.source_frame_id, 'n': len(m.rays),
        'rays': [[r.region_index, r.origin.x, r.origin.y, r.origin.z, r.direction.x,
                  r.direction.y, r.direction.z] for r in m.rays]}


def on_event(m: Any) -> None:
    events.append((now(), m.data))


def poses(m):
    return (now(), m.header.frame_id, [(p.position.x, p.position.y) for p in m.poses])


node.create_subscription(ThermalFrameObservation, '/thermal/observations', on_observation, 50)
node.create_subscription(ThermalRayFrame, '/thermal/rays', on_rays, 50)
node.create_subscription(String, '/hazards/discovered', on_event, 10)
node.create_subscription(PoseArray, '/hazards/poses', lambda m: fires.append(poses(m)), 10)
node.create_subscription(PoseArray, '/boxes/poses', lambda m: boxes.append(poses(m)), 10)
# R5.1: start only once both perception topics are matched (bounded), so the
# first ray frames cannot arrive without their observations, and drain
# briefly at the end. Ray frames without an observation are kept by stamp.
deadline = time.monotonic() + 10.0
while time.monotonic() < deadline and not (
        node.count_publishers('/thermal/observations') and node.count_publishers('/thermal/rays')):
    rclpy.spin_once(node, timeout_sec=0.05)
end = time.monotonic() + duration
while time.monotonic() < end:
    rclpy.spin_once(node, timeout_sec=0.05)
drain = time.monotonic() + 0.5
while time.monotonic() < drain:
    rclpy.spin_once(node, timeout_sec=0.05)
# The two subscriptions start and stop matching at slightly different times,
# so the recording window runs from the first to the last stamp received on
# both topics; edge messages outside it are counted, not kept. Gaps inside
# the window are kept (check_rays.py fails on them).
both = sorted(set(obs) & set(rays))
lo, hi = (both[0], both[-1]) if both else (0, -1)
stamps = [s for s in sorted(obs) if lo <= s <= hi]
inside_rays = {s for s in rays if lo <= s <= hi}
meta: dict[str, Any] = {
    'stamps': stamps, 'live_obs': [obs[s] for s in stamps],
    'live_rays': [rays.get(s) for s in stamps], 'events': events,
    'fire_poses_msgs': fires, 'box_poses_msgs': boxes,
    'rays_without_obs': len(inside_rays - set(obs)),
    'rays_without_obs_stamps': sorted(inside_rays - set(obs)),
    'edge_trimmed': {'observations': len(obs) - len(stamps),
                     'ray_frames': len(rays) - len(inside_rays)}}
json.dump(meta, open_output(os.path.join(out, 'live.json')))
hot = [o for o in meta['live_obs'] if o['regions']]
print('observations', len(stamps), 'hot frames', len(hot), 'max regions',
      max((len(o['regions']) for o in hot), default=0),
      'thresholds', sorted({o['threshold'] for o in meta['live_obs']}),
      'rays', sum(r is not None for r in meta['live_rays']), 'events', events)
print('fire poses msgs', fires)
print('box poses msgs', boxes)
