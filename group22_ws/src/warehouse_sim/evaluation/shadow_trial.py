"""Drive a single centred or off-axis shadow trial in its own fresh launch."""
import json
import os
import sys
import time

from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import Twist
import gzsim
from hazard_interfaces.msg import ThermalHazardAdvisory
from outputs import open_output, output_path
import rclpy
from rclpy.qos import qos_profile_sensor_data
from rosgraph_msgs.msg import Clock


def main(scenario, result_path):
    """Record segment times and independent advisory receipts alongside the node trace."""
    result_path = output_path(result_path)
    if scenario not in ('centred', 'offaxis'):
        raise ValueError('choose centred or offaxis')
    rclpy.init()
    node = rclpy.create_node('shadow_trial_driver')
    clock_ns = None
    receipts = []
    marks = []

    def clock(msg):
        nonlocal clock_ns
        clock_ns = msg.clock.sec * 10**9 + msg.clock.nanosec

    def advisory(msg):
        receipts.append([msg.session, msg.event_sequence, msg.mode, time.monotonic_ns(),
                         clock_ns, msg.recommendation, msg.episode_onset])

    node.create_subscription(Clock, '/clock', clock, qos_profile_sensor_data)
    topic = '/hazard_awareness/advisory'
    node.create_subscription(ThermalHazardAdvisory, topic, advisory, 100)
    cmd = node.create_publisher(Twist, '/cmd_vel', 10)

    def segment(label, seconds, speed=0.0, yaw_rate=0.0):
        start = clock_ns
        marks.append((label, start))
        deadline = time.monotonic() + 30
        twist = Twist()
        twist.linear.x, twist.angular.z = speed, yaw_rate
        next_cmd = 0.0
        while clock_ns - start < seconds * 1e9:
            if time.monotonic() >= deadline:
                raise TimeoutError(f'{label}: simulation clock stalled')
            if time.monotonic() >= next_cmd:
                cmd.publish(twist)
                next_cmd = time.monotonic() + 0.05
            rclpy.spin_once(node, timeout_sec=0.02)

    driving = False
    try:
        deadline = time.monotonic() + 20
        while clock_ns is None or not receipts or cmd.get_subscription_count() == 0:
            if time.monotonic() >= deadline:
                raise TimeoutError('clock, drive bridge or advisory unavailable')
            rclpy.spin_once(node, timeout_sec=0.1)
        if node.count_publishers('/cmd_vel') != 1:
            raise RuntimeError('trial requires exclusive motion ownership')
        driving = True
        segment('cold', 2)
        x, y = (-1.0, 0.0) if scenario == 'centred' else (-0.815, 1.23)
        template = os.path.join(get_package_share_directory('warehouse_sim'),
                                'models', 'fire', 'model.sdf')
        name = 'shadow_trial_source'
        sdf = gzsim.fire_sdf(473.15, template).replace('fire_hazard', name)
        entity = gzsim.create_verified(sdf, name, x, y)
        segment('stationary_visible', 2)
        segment('advance', 5 if scenario == 'centred' else 2.5,
                0.2 if scenario == 'centred' else 0.15)
        segment('stop', 1.5)
        if scenario == 'centred':
            segment('turning', 0.8, yaw_rate=0.5)
            segment('stop_after_turn', 1.5)
        marks.append(('end', clock_ns))
        with open_output(result_path, 'x') as stream:
            json.dump({'scenario': scenario, 'marks': marks, 'receipts': receipts,
                       'fixture': [name, entity, x, y, 473.15]}, stream)
    finally:
        if driving:
            cmd.publish(Twist())
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main(*sys.argv[1:])
