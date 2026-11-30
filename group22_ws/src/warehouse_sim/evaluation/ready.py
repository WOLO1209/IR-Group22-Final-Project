# Bounded readiness check for run_trial.sh: exit 0 once /clock and a thermal
# image have arrived over ROS (bridge, world and robot sensors are up), else 1.
# Usage: ready.py TIMEOUT_S
import sys
import time

import rclpy
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import Image

seen: set[str] = set()
rclpy.init()
node = rclpy.create_node('r5_trial_ready')
node.create_subscription(Clock, '/clock', lambda m: seen.add('clock'), 1)
node.create_subscription(Image, '/thermal/image_raw', lambda m: seen.add('thermal'), 1)
deadline = time.monotonic() + float(sys.argv[1])
while seen != {'clock', 'thermal'} and time.monotonic() < deadline:
    rclpy.spin_once(node, timeout_sec=0.2)
print('ready' if seen == {'clock', 'thermal'} else f'not ready, saw {sorted(seen)}')
sys.exit(0 if seen == {'clock', 'thermal'} else 1)
