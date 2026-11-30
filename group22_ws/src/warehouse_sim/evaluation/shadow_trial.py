"""Drive one scripted thermal shadow trial and record independent simulator truth."""
import hashlib
import json
import math
import os
import signal
import subprocess
import sys
import time

from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import Twist
from gz.msgs10.pose_v_pb2 import Pose_V
import gzsim
from hazard_interfaces.msg import ThermalHazardAdvisory
from outputs import open_output, output_path
import rclpy
from rclpy.qos import qos_profile_sensor_data
from rosgraph_msgs.msg import Clock

ROBOT = 'warehouse_robot'
POSE_TOPIC = f'/world/{gzsim.WORLD}/dynamic_pose/info'
FIXTURE = 'shadow_trial_source'
START_TOLERANCE_M = 0.05
START_TOLERANCE_RAD = math.radians(2.0)
DRAIN_S = 1.0  # keep receiving after the end mark so the final groups arrive


def load_trial(path, trial_id):
    with open(path, 'rb') as stream:
        raw = stream.read()
    trials = json.loads(raw)['trials']
    if trial_id not in trials:
        raise KeyError(f'{trial_id} is not in {path}')
    labels = [s['label'] for s in trials[trial_id]['segments']]
    if len(set(labels)) != len(labels) or 'create_fixture' not in labels:
        raise ValueError(f'{trial_id}: segment labels must be unique and create the fixture')
    return trials[trial_id], hashlib.sha256(raw).hexdigest()


def record_poses(path):
    """Append the robot's world pose per SceneBroadcaster message until SIGINT/SIGTERM."""
    stream = open_output(path, 'x')

    def on_poses(msg):
        stamp = msg.header.stamp.sec * 10**9 + msg.header.stamp.nsec
        for p in msg.pose:
            if p.name == ROBOT:
                q = p.orientation
                yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
                stream.write(json.dumps([stamp, time.monotonic_ns(), p.position.x,
                                         p.position.y, yaw]) + '\n')
                stream.flush()
                return

    stop = []
    signal.signal(signal.SIGINT, lambda *_: stop.append(1))
    signal.signal(signal.SIGTERM, lambda *_: stop.append(1))
    gzsim._node.subscribe(Pose_V, POSE_TOPIC, on_poses)
    while not stop:
        time.sleep(0.05)
    gzsim._node.unsubscribe(POSE_TOPIC)
    stream.close()


def _read_poses(path):
    try:
        with open(path) as stream:
            return [json.loads(line) for line in stream if line.endswith('\n')]
    except FileNotFoundError:
        return []


def main(scenarios, trial_id, result_path):
    result_path = output_path(result_path)
    trial, digest = load_trial(scenarios, trial_id)
    pose_path = output_path(result_path + '.poses.jsonl')
    # In one Python process a Gazebo subscription stops gz service replies (state, create).
    recorder = subprocess.Popen([sys.executable, os.path.abspath(__file__), '--poses', pose_path])
    rclpy.init()
    node = rclpy.create_node('shadow_trial_driver')
    rec = {'scenarios': os.path.basename(scenarios), 'scenarios_sha256': digest,
           'trial_id': trial_id, 'trial': trial, 'marks': [], 'clock': [], 'poses': [],
           'receipts': [], 'checks': {}}
    clock_ns = None

    def on_clock(msg):
        nonlocal clock_ns
        clock_ns = msg.clock.sec * 10**9 + msg.clock.nanosec
        rec['clock'].append([time.monotonic_ns(), clock_ns])

    def on_advisory(m):
        rec['receipts'].append({
            'steady': time.monotonic_ns(), 'clock': clock_ns, 'session': m.session,
            'seq': m.event_sequence, 'prev': m.previous_published_sequence,
            'kind': m.event_kind, 'count': m.event_message_count, 'mode': m.mode,
            'decision': m.decision_time_ns,
            'expires': m.expires_at_ns if m.has_expiry else None,
            'recommendation': m.recommendation, 'onset': m.episode_onset,
            'reasons': list(m.reasons)})

    node.create_subscription(Clock, '/clock', on_clock, qos_profile_sensor_data)
    node.create_subscription(ThermalHazardAdvisory, '/hazard_awareness/advisory', on_advisory,
                             100)
    cmd = node.create_publisher(Twist, '/cmd_vel', 10)

    def mark(label, sim_ns=None):
        rec['marks'].append([label, clock_ns if sim_ns is None else sim_ns,
                             time.monotonic_ns()])

    def segment(label, seconds, speed=0.0, yaw_rate=0.0):
        start = clock_ns
        mark(label)
        deadline = time.monotonic() + 180 + seconds
        twist = Twist()
        twist.linear.x, twist.angular.z = float(speed), float(yaw_rate)
        next_cmd = 0.0
        while clock_ns - start < seconds * 1e9:
            if time.monotonic() >= deadline:
                raise TimeoutError(f'{label}: simulation clock stalled')
            if time.monotonic() >= next_cmd:
                cmd.publish(twist)
                next_cmd = time.monotonic() + 0.05
            rclpy.spin_once(node, timeout_sec=0.01)

    driving = False
    try:
        deadline = time.monotonic() + 20
        while clock_ns is None or not rec['receipts'] or not _read_poses(pose_path) \
                or cmd.get_subscription_count() == 0:
            if time.monotonic() >= deadline:
                raise TimeoutError('clock, poses, drive bridge or advisory unavailable')
            rclpy.spin_once(node, timeout_sec=0.1)
        checks = rec['checks']
        checks['cmd_vel_publishers_start'] = node.count_publishers('/cmd_vel')
        if checks['cmd_vel_publishers_start'] != 1:
            raise RuntimeError('trial requires exclusive motion ownership')
        _, entities, paused = gzsim.state()
        checks['paused_start'] = paused
        checks['heated_models_start'] = sorted(n for n in gzsim.thermal_visuals(entities) if n)
        _, _, x, y, yaw = _read_poses(pose_path)[-1]
        start = trial['start']
        checks['start_pose'] = [x, y, yaw]
        if math.hypot(x - start['x'], y - start['y']) > START_TOLERANCE_M or \
                abs(math.remainder(yaw - start['yaw'], 2 * math.pi)) > START_TOLERANCE_RAD:
            raise RuntimeError(f'robot starts at {(x, y, yaw)}, not {start}')
        driving = True
        fixture = trial['fixture']
        template = os.path.join(get_package_share_directory('warehouse_sim'),
                                'models', 'fire', 'model.sdf')
        for seg in trial['segments']:
            if seg['label'] == 'create_fixture':
                sdf = gzsim.fire_sdf(fixture['kelvin'], template).replace('fire_hazard', FIXTURE)
                mark('create_fixture')
                entity = gzsim.create_verified(sdf, FIXTURE, fixture['x'], fixture['y'])
                # Gazebo blocks this process during its requests (no /clock is processed),
                # so the verification time is Gazebo's own sim time of a state containing it.
                sim_s, entities, _ = gzsim.state()
                if gzsim._name(entities.get(entity, {})) != FIXTURE:
                    raise RuntimeError(f'{FIXTURE} vanished after creation')
                fx, fy = map(float, entities[entity][gzsim.TYPE['Pose']].split()[:2])
                if math.hypot(fx - fixture['x'], fy - fixture['y']) <= 1e-5:
                    rec['verified_fixture_xy'] = [fx, fy]
                else:
                    raise RuntimeError('fixture world position differs from requested position')
                mark('fixture_verified', int(round(sim_s * 1e9)))
                rec['fixture'] = {'name': FIXTURE, 'entity': entity, **fixture}
                # Do not anchor the next segment to a stale pre-create clock.
                deadline = time.monotonic() + 5
                while clock_ns < rec['marks'][-1][1]:
                    if time.monotonic() >= deadline:
                        raise TimeoutError('observer clock did not catch up to verified fixture')
                    rclpy.spin_once(node, timeout_sec=0.02)
            else:
                segment(seg['label'], seg['s'], seg.get('v', 0.0), seg.get('w', 0.0))
        mark('end')
        cmd.publish(Twist())
        _, entities, paused = gzsim.state()
        visuals = gzsim.thermal_visuals(entities)
        checks['paused_end'] = paused
        checks['fixture_present_end'] = visuals.get(FIXTURE, {}).get('kelvin')
        checks['heated_models_end'] = sorted(n for n in visuals if n)
        checks['cmd_vel_publishers_end'] = node.count_publishers('/cmd_vel')
        drain = time.monotonic() + DRAIN_S
        while time.monotonic() < drain:
            rclpy.spin_once(node, timeout_sec=0.01)
        recorder.send_signal(signal.SIGINT)
        recorder.wait(timeout=10)
        rec['poses'] = _read_poses(pose_path)
        with open_output(result_path, 'x') as stream:
            json.dump(rec, stream, separators=(',', ':'))
    finally:
        if driving:
            cmd.publish(Twist())
        if recorder.poll() is None:
            recorder.kill()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    if sys.argv[1:2] == ['--poses']:
        record_poses(output_path(sys.argv[2]))
    else:
        main(*sys.argv[1:])
