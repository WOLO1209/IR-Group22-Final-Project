# Capture thermal frames for the threshold experiment. Usage: capture.py plan.json out_dir
#
# Fresh launch required: random_hazards:=false hazard_discovery:=false (legacy detector
# threshold, so the live observations can validate the offline replay).
# Each encounter: teleport the robot, create fixed-temperature sources (names that
# the heat manager ignores, so ECM and rendered temperature agree) and boxes, record
# the next frames with raw pixels, the live observation and the live ray frame for
# the same stamp, plus ECM ground truth; then remove everything.
import json
import math
import os
import subprocess
import sys
import time
from typing import Any

sys.path.insert(0, os.path.dirname(__file__))
from geometry_msgs.msg import Twist  # noqa: E402
import gzsim  # noqa: E402
from hazard_interfaces.msg import ThermalFrameObservation, ThermalRayFrame  # noqa: E402
import numpy as np  # noqa: E402
from outputs import open_output, output_path  # noqa: E402
import rclpy  # noqa: E402
from sensor_msgs.msg import Image  # noqa: E402

plan = json.load(open(sys.argv[1]))
OUT = output_path(sys.argv[2])  # never inside evaluation/
os.makedirs(OUT, exist_ok=True)
share = subprocess.run(['ros2', 'pkg', 'prefix', 'warehouse_sim'], capture_output=True,
                       text=True).stdout.strip() + '/share/warehouse_sim'
FIRE = share + '/models/fire/model.sdf'
BOX = open(share + '/models/box/model.sdf').read()
CAM = (0.185, -0.04, 0.13)

rclpy.init()
node = rclpy.create_node('r5_capture')
frames: list[Any] = []
observations: dict[int, Any] = {}
rays: dict[int, Any] = {}


def ns(stamp):
    return stamp.sec * 10**9 + stamp.nanosec


node.create_subscription(Image, '/thermal/image_raw', frames.append, 50)


def keep_by_stamp(store):
    def callback(m: Any) -> None:
        store[ns(m.header.stamp)] = m
    return callback


node.create_subscription(ThermalFrameObservation, '/thermal/observations',
                         keep_by_stamp(observations), 50)
node.create_subscription(ThermalRayFrame, '/thermal/rays', keep_by_stamp(rays), 50)
cmd = node.create_publisher(Twist, '/cmd_vel', 10)


def spin(sec):
    end = time.monotonic() + sec
    while time.monotonic() < end:
        rclpy.spin_once(node, timeout_sec=0.02)


def robot_pose():
    t, ents, _ = gzsim.state()
    for e in ents.values():
        if e.get(gzsim.TYPE['Name']) == b'warehouse_robot' and gzsim.TYPE['Model'] in e:
            # Serialized as text: x y z roll pitch yaw (gz::math::Pose3d stream).
            x, y, z, _, _, yaw = (float(v) for v in e[gzsim.TYPE['Pose']].split())
            return t, [x, y, z, yaw]
    return t, None


def camera_xy(robot):
    x, y, _, yaw = robot
    return (x + math.cos(yaw) * CAM[0] - math.sin(yaw) * CAM[1],
            y + math.sin(yaw) * CAM[0] + math.cos(yaw) * CAM[1])


def summarise_obs(m):
    return {'threshold': m.threshold, 'min_area_px': m.min_area_px, 'hot': m.hot_pixel_count,
            'frame_id': m.header.frame_id,
            'regions': [[r.bbox_x, r.bbox_y, r.bbox_width, r.bbox_height, r.centroid_x,
                         r.centroid_y, r.area_px, r.max_intensity] for r in m.regions]}


def summarise_rays(m):
    return {'frame_id': m.header.frame_id, 'source_frame': m.source_frame_id,
            'n': len(m.rays),
            'rays': [[r.region_index, r.origin.x, r.origin.y, r.origin.z,
                      r.direction.x, r.direction.y, r.direction.z] for r in m.rays]}


def record(encounter, n_frames, created_ns, poses=None):
    # Frames whose acquisition stamp is at or after the sources' creation.
    picked = []
    deadline = time.monotonic() + 20
    while len(picked) < n_frames and time.monotonic() < deadline:
        spin(0.05)
        picked = [f for f in frames if ns(f.header.stamp) >= created_ns]
        if poses is not None:
            poses.append(robot_pose())
    spin(0.6)  # let the matching observations and rays arrive
    picked = picked[:n_frames]
    images = np.stack([np.frombuffer(bytes(f.data), np.uint8).reshape(f.height, f.step)
                       for f in picked]) if picked else np.zeros((0, 240, 320), np.uint8)
    stamps = [ns(f.header.stamp) for f in picked]
    meta = {'encounter': encounter, 'created_ns': created_ns, 'stamps': stamps,
            'encodings': sorted({f.encoding for f in picked}),
            'frame_ids': sorted({f.header.frame_id for f in picked}),
            'live_obs': [summarise_obs(observations[s]) if s in observations else None
                         for s in stamps],
            'live_rays': [summarise_rays(rays[s]) if s in rays else None for s in stamps]}
    if poses is not None:
        meta['robot_track'] = [(round(t, 3), p) for t, p in poses]
    return images, meta


index = []
for enc in plan['encounters']:
    eid = enc['id']
    rx, ry, ryaw = enc['robot']
    assert gzsim.set_pose('warehouse_robot', rx, ry, 0.0, ryaw)
    spin(1.5)
    t_r, robot = robot_pose()
    cx, cy = camera_xy(robot)
    created = []
    for i, (bx, by) in enumerate(enc.get('boxes', [])):
        name = f'{eid}_box{i}'
        gzsim.create_verified(BOX.replace('box_hazard', name), name, bx, by)
        created.append(name)
    sources = []
    if enc.get('boxes'):
        spin(1.0)
    frames.clear()
    t_create = gzsim.state()[0]
    for i, src in enumerate(enc.get('sources', [])):
        if 'xy' in src:
            sx, sy = src['xy']
        else:
            sx = cx + src['range'] * math.cos(robot[3] + src['bearing'])
            sy = cy + src['range'] * math.sin(robot[3] + src['bearing'])
        name = f'{eid}_src{i}'
        kelvin = src['celsius'] + 273.15
        sdf = gzsim.fire_sdf(kelvin, FIRE).replace('fire_hazard', name)
        gzsim.create_verified(sdf, name, sx, sy)
        created.append(name)
        sources.append({'name': name, 'celsius': src['celsius'], 'xy': [sx, sy]})
    created_ns = int(round(t_create * 1e9))
    poses: list[Any] | None = None
    if 'drive' in enc:
        poses = []
        tw = Twist()
        tw.linear.x, tw.angular.z = enc['drive']
        for _ in range(5):
            cmd.publish(tw)
            spin(0.02)
    images, meta = record(eid, enc.get('frames', 10), created_ns, poses)
    if 'drive' in enc:
        stop = Twist()
        for _ in range(5):
            cmd.publish(stop)
            spin(0.05)
    t_gt, ents, _ = gzsim.state()
    meta.update({'set': enc['set'], 'kind': enc['kind'], 'robot_cmd': enc['robot'],
                 'robot_world': robot, 'robot_world_time': t_r, 'camera_world': [cx, cy],
                 'sources': sources, 'boxes': enc.get('boxes', []),
                 'ecm_sources': {k: v['kelvin'] for k, v in gzsim.thermal_visuals(ents).items()
                                 if k and k.startswith(eid)}})
    for name in created:
        gzsim.remove(name)
    spin(0.5)
    with open_output(os.path.join(OUT, f'{eid}.npz'), 'wb') as archive:
        np.savez_compressed(archive, images=images)
    json.dump(meta, open_output(os.path.join(OUT, f'{eid}.json')))
    index.append(eid)
    # Held-out content is not printed: it is scored only after the rule is frozen.
    detail = ('' if enc['set'] != 'dev' else
              f' max px {int(images.max()) if len(images) else None}')
    print(eid, enc['set'], len(meta['stamps']), 'frames,',
          sum(o is not None for o in meta['live_obs']), 'live obs,',
          sum(r is not None for r in meta['live_rays']), 'live rays' + detail, flush=True)
json.dump(index, open_output(os.path.join(OUT, 'index.json')))
