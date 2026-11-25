# Discovery-feedback trials. Usage: discovery_trial.py scenario.json out.json
#
# Fresh launch required with hazard_discovery:=true random_hazards:=false. Fires are
# created through Gazebo's blocking create and verified present (R5.1; R5 used the
# CLI exit code), then their world positions are published on /hazards/poses in
# spawn order, cumulatively, with the spawner's PoseArray contract. Records
# /hazards/discovered (ROS side) and the ECM temperature of every fire_hazard_*
# model against simulation time.
import json
import os
import subprocess
import sys
import time
from typing import Any

sys.path.insert(0, os.path.dirname(__file__))
from geometry_msgs.msg import Pose, PoseArray  # noqa: E402
import gzsim  # noqa: E402
from outputs import open_output, output_path  # noqa: E402
import rclpy  # noqa: E402
from std_msgs.msg import String  # noqa: E402

scenario = json.load(open(sys.argv[1]))
OUT = output_path(sys.argv[2])  # never inside evaluation/
share = subprocess.run(['ros2', 'pkg', 'prefix', 'warehouse_sim'], capture_output=True,
                       text=True).stdout.strip() + '/share/warehouse_sim'
rclpy.init()
node = rclpy.create_node('r5_discovery_driver')
events: list[tuple[float, str]] = []


def on_event(m: Any) -> None:
    events.append((round(gzsim.state()[0], 3), m.data))


node.create_subscription(String, '/hazards/discovered', on_event, 10)
poses_pub = node.create_publisher(PoseArray, '/hazards/poses', 10)
spawned: list[tuple[str, float, float]] = []  # (name, x, y) in successful spawn order
log: dict[str, Any] = {'scenario': scenario, 'steps': [], 'trace': []}


def spin(sec):
    end = time.monotonic() + sec
    while time.monotonic() < end:
        rclpy.spin_once(node, timeout_sec=0.05)


def sample(tag=''):
    t, ents, _ = gzsim.state()
    visuals = gzsim.thermal_visuals(ents).items()
    temps = {k: (round(v['kelvin'], 3), v['visibility']) for k, v in visuals
             if k and k.startswith('fire_hazard_')}
    log['trace'].append({'sim_time': round(t, 3), 'tag': tag, 'fires': temps,
                         'events_so_far': list(events)})


def publish_poses():
    msg = PoseArray()
    msg.header.frame_id = 'world'
    msg.header.stamp = node.get_clock().now().to_msg()
    for _, x, y in spawned:
        p = Pose()
        p.position.x, p.position.y = x, y
        p.orientation.w = 1.0
        msg.poses.append(p)
    poses_pub.publish(msg)


while gzsim.state()[0] < 10.0:
    time.sleep(0.5)
deadline = time.monotonic() + 20
while poses_pub.get_subscription_count() == 0 and time.monotonic() < deadline:
    spin(0.2)
log['discovery_subscribed'] = poses_pub.get_subscription_count()

for step in scenario['steps']:
    kind = step['do']
    rec = {'step': step, 'sim_time': round(gzsim.state()[0], 3)}
    if kind == 'spawn':
        # R5.1: publish only a fire Gazebo executed and that exists (R5 published
        # on the CLI exit code, which is 0 for a queued or rejected request).
        sdf = gzsim.fire_sdf(step['K'], share + '/models/fire/model.sdf')
        rec['entity'] = gzsim.create_verified(sdf, step['name'], step['x'], step['y'])
        spawned.append((step['name'], step['x'], step['y']))
        publish_poses()
    elif kind == 'inject':
        rec['connected'] = gzsim.publish_discovery(step['name'])
    elif kind == 'remove':
        rec['removed'] = gzsim.remove(step['name'])
    elif kind == 'wait':
        for _ in range(int(step['sec'] / 0.5)):
            spin(0.5)
            sample(step.get('tag', ''))
    log['steps'].append(rec)
    sample('after_' + kind)
log['events'] = events
log['models_end'] = gzsim.model_names()
json.dump(log, open_output(OUT), indent=1)
print('events', events)
for rec in log['steps']:
    print(rec)
first, last = log['trace'][0], log['trace'][-1]
for name in sorted(last['fires']):
    rows = [r for r in log['trace'] if name in r['fires']]
    k0, k1 = rows[0]['fires'][name][0], rows[-1]['fires'][name][0]
    print(name, 'K', k0, '->', k1, 'over sim', rows[0]['sim_time'], '->', rows[-1]['sim_time'],
          'vis', rows[-1]['fires'][name][1])
