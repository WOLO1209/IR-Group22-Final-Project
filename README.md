# IR-Group22-Final-Project

Intelligent Robotics Final Project, Group 22: a robot that explores an unknown warehouse.

## Examiner starting point

The [integrated submission and examiner guide](https://github.com/WOLO1209/IR-Group22-Final-Project/tree/integration/group22-final#readme) contains the fresh-checkout build, mixed-hazard and fixed-S1 demonstrations, automated tests and final results. Start there to run the assessed system.

| Branch | Purpose |
|---|---|
| `integration/group22-final` | Complete integrated system. The [evaluated production revision](https://github.com/WOLO1209/IR-Group22-Final-Project/tree/a10dfe7e174a7fdada5a0cf760edc3c26252ef18) predates the examiner documentation and results publication. |
| `main` | Shared project entry point and the team's component documentation below. |
| `integration/r72-warehouse-a` | Earlier Warehouse A integration retained for preliminary experimental provenance. |
| `buffer`, `integration/thermal-nav2` | Development history. The examiner can build and demonstrate the submission directly from the final integration branch. |

The [completed 90-mission analysis archive](https://github.com/WOLO1209/IR-Group22-Final-Project/blob/integration/group22-final/results/Warehouse_A_90_Mission_Results.zip) and [corrected recovery accounting](https://github.com/WOLO1209/IR-Group22-Final-Project/blob/integration/group22-final/results/recovery_accounting.csv) accompany the final report. Pilot and component evaluations remain available as preliminary evidence.

---

Part 1 (simulation and robot, Yichen Wang) is the `warehouse_sim` package: two warehouse worlds, the robot model and one launch file.

What Part 1 built:
- Two warehouse worlds (`worlds/warehouse_a.sdf`, `warehouse_b.sdf`) with walls, racks, pallets and narrow gaps for testing navigation.
- The robot (`models/warehouse_robot/model.sdf`): differential drive with a 2D lidar, an RGB camera and a thermal camera.
- One launch file that starts Gazebo, spawns the robot at any start pose, bridges all topics to ROS 2 and publishes the sensor TFs.
- Ground-truth obstacle positions and start poses for both worlds (`config/`), used for evaluation.
- `safe_spawn.py`: random fires and boxes are placed only on free floor, never on obstacles or the robot.

## Run

Needs `ros-<distro>-ros-gz`.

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

Add `random_hazards:=false` to start without random fires and boxes.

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

## Tests

```bash
cd group22_ws/src/warehouse_sim && python3 -m pytest test/test_safe_spawn.py
```

Checks that random fires and boxes never spawn on an obstacle or the robot start.

## Rules for editing the simulation files

- No absolute paths; find files with `get_package_share_directory('warehouse_sim')`.
- `<sdf version="1.9">` and plugin names without version numbers (e.g. `gz-sim-diff-drive-system`).
- Every world needs the `gz-sim-sensors-system` plugin, or the sensors publish nothing.
- Keep both `<frame_id>` and `<gz_frame_id>` on each sensor (Jetty reads one, Harmonic the other).
- If you move a sensor in `model.sdf`, update its `static_tf(...)` line in the launch file. If you change an obstacle in a world, update its ground-truth yaml.
