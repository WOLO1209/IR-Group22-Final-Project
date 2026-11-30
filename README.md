# IR-Group22-Final-Project

Intelligent Robotics Final Project, Group 22: a robot that explores an unknown warehouse.

Part 1 (simulation and robot, Yichen Wang) is the `warehouse_sim` package: two warehouse worlds, the robot model and one launch file.

## Run

Tested on ROS 2 Lyrical / Gazebo Jetty; files are kept compatible with ROS 2 Jazzy / Gazebo Harmonic. Needs `ros-<distro>-ros-gz`.

```bash
cd group22_ws
colcon build
source install/setup.bash
ros2 launch warehouse_sim warehouse_robot.launch.py
```

Build from a path with only ASCII characters (rosidl fails otherwise). Re-run `colcon build` after any change in `src/`.

| Argument | Default | Meaning |
|---|---|---|
| `world` | `warehouse_a.sdf` | `warehouse_a.sdf` or `warehouse_b.sdf` |
| `x`, `y`, `yaw` | `-4.0`, `0.0`, `0.0` | Robot start pose in the world frame (m, rad) |

```bash
ros2 launch warehouse_sim warehouse_robot.launch.py world:=warehouse_b.sdf x:=-2.0 y:=-2.0 yaw:=0.0
```

Drive by keyboard: `ros2 run teleop_twist_keyboard teleop_twist_keyboard`.

## Topics and frames

All nodes should use `use_sim_time:=true`.

| Topic | Type | Notes |
|---|---|---|
| `/cmd_vel` | `geometry_msgs/Twist` | Input. Max 0.5 m/s, 1.0 rad/s |
| `/odom` | `nav_msgs/Odometry` | Wheel odometry, 20 Hz |
| `/scan` | `sensor_msgs/LaserScan` | 2D lidar, 360°, 1° steps, 0.12–10 m, 10 Hz, at 0.21 m height |
| `/camera/image_raw`, `/camera/camera_info` | `sensor_msgs/Image`, `CameraInfo` | RGB 640×480, 60° FOV, 15 Hz |
| `/thermal/image_raw`, `/thermal/camera_info` | `sensor_msgs/Image`, `CameraInfo` | Thermal 320×240 L8, 60° FOV, 10 Hz |
| `/tf`, `/clock` | | |

TF: `odom → base_link → {lidar_link, camera_link, thermal_link}`. There is no `base_footprint` and no `map` frame (SLAM publishes `map → odom`). `odom` starts at the robot's start pose, not at the world origin.

Robot: SDF model (`models/warehouse_robot/model.sdf`), round differential drive, footprint radius about 0.2 m, wheel separation 0.34 m, wheel radius 0.08 m. Sensors are noise-free.

## Worlds and ground truth

Both worlds are 14 × 10 m inside the walls (x −7…7, y −5…5), world origin at the centre, x east, y north.

- **warehouse_a**: open area in the west, three 6 m racks along y in the east (1.4 m aisles), four pallet stacks.
- **warehouse_b**: partition wall at y = 0 with two doorways, a closed office in the north-east, racks, pillars and a dock strip in the south that is reachable only through a 0.7 m gap at the east wall.

Ground-truth obstacle positions for evaluation are in `warehouse_sim/config/ground_truth_a.yaml` and `ground_truth_b.yaml` (installed to the package share directory). Each obstacle has its floor footprint `x: [min, max]`, `y: [min, max]` and height, taken from the `<collision>` blocks in the world files. Each file also lists free start poses. Fires and boxes are spawned at random at run time and are not in these files.

```python
import os, yaml
from ament_index_python.packages import get_package_share_directory
path = os.path.join(get_package_share_directory('warehouse_sim'), 'config', 'ground_truth_a.yaml')
truth = yaml.safe_load(open(path))
```

## Rules for editing the simulation files

- No absolute paths; find files with `get_package_share_directory('warehouse_sim')`.
- `<sdf version="1.9">` and plugin names without version numbers (e.g. `gz-sim-diff-drive-system`).
- Every world needs the `gz-sim-sensors-system` plugin, or the sensors publish nothing.
- Keep both `<frame_id>` and `<gz_frame_id>` on each sensor (Jetty reads one, Harmonic the other).
- If you move a sensor in `model.sdf`, update its `static_tf(...)` line in the launch file. If you change an obstacle in a world, update its ground-truth yaml.
