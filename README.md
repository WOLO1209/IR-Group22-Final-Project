# IR-Group22-Final-Project

Intelligent Robotics Final Project, Group 22: a robot that explores an unknown warehouse.

## Examiner guide · integrated submission

Use branch `integration/group22-final` for the complete system. The 90-mission evaluation used production commit [`a10dfe7e174a7fdada5a0cf760edc3c26252ef18`](https://github.com/WOLO1209/IR-Group22-Final-Project/tree/a10dfe7e174a7fdada5a0cf760edc3c26252ef18). The guide, fixed-placement demonstration helper and results bundle were added after evaluation. The workspace combines the Warehouse A/B worlds, differential-drive robot, LiDAR SLAM, Nav2 frontier exploration, thermal detection and directional perception, motion-gated advisories and goal cancellation/recovery.

### Fresh checkout and build

Use Ubuntu 24.04, ROS 2 Jazzy and Gazebo Harmonic. Use Bash and system Python in a terminal with no other ROS workspace sourced. Configure the official ROS apt repository following the [Jazzy Ubuntu installation guide](https://docs.ros.org/en/jazzy/Installation/Ubuntu-Install-Debs.html). The following includes Gazebo development packages required by the warehouse heat-manager plugin as well as the simulation and navigation runtime.

```bash
sudo apt update
sudo apt install -y git build-essential cmake unzip ros-dev-tools ros-jazzy-desktop \
  ros-jazzy-ros-gz ros-jazzy-navigation2 ros-jazzy-nav2-bringup ros-jazzy-slam-toolbox \
  ros-jazzy-gz-sim-vendor ros-jazzy-gz-plugin-vendor ros-jazzy-gz-transport-vendor \
  ros-jazzy-gz-math-vendor ros-jazzy-gz-msgs-vendor ros-jazzy-sdformat-vendor
git clone --branch integration/group22-final \
  https://github.com/WOLO1209/IR-Group22-Final-Project.git ~/group22-submission
cd ~/group22-submission/group22_ws
source /opt/ros/jazzy/setup.bash
test -f /etc/ros/rosdep/sources.list.d/20-default.list || sudo rosdep init
rosdep update
rosdep install --from-paths src --ignore-src --rosdistro jazzy -y
colcon build --event-handlers console_direct+
source install/setup.bash
ros2 pkg prefix warehouse_sim
ros2 pkg prefix warehouse_hazards
```

The last two paths should point into the new workspace's `install/` directory. A clean build from the evaluated tree alone is also possible by cloning the repository into a separate directory and checking out the production hash above before building. The production code on this branch is unchanged from the evaluated revision identified above.

### Demonstrate the integrated robot

From the repository root, choose **one** demonstration. Both start Gazebo and SLAM, wait for a map and active Nav2, then start the frontier explorer in Thermal Recovery mode. The explorer owns the navigation goals. Watch its terminal output for accepted advisories, cancellation, replacement dispatch and subsequent ordinary goals. When `READY` appears, the launcher prints a command to open RViz in a second terminal. Ctrl+C in the launch terminal shuts down the session. It prints its log directory under `~/.ros/group22-mixed/`.

| Demonstration | Command from `~/group22-submission` | What to look for |
|---|---|---|
| Mixed hazards | `./scripts/mixed_hazard_session.sh` | Random fires and boxes, discovery and autonomous exploration. Encounter order varies. |
| Fixed S1 | `./scripts/fixed_s1_demo.sh` | One persistent 473.15 K source on the southwest route at (−5.60, −1.50) m. Observe how the explorer departs after a qualifying advisory. |

The fixed-S1 helper inserts the production fire model into a temporary copy of Warehouse A before launch. The robot starts at (−4, 0) m facing east. Random spawning and discovery-triggered removal are disabled. Placement is reproducible. ROS discovery, SLAM and navigation timing can still change the trajectory or the recovery outcome. The controlled campaign used a separate evaluator and a fixed 90-s measurement window. For a guaranteed example of recovery, inspect recorded mission M004 below.

Use a spare ROS domain (default 61). For example, `ROS_DOMAIN_ID=62 ./scripts/fixed_s1_demo.sh` selects domain 62. For server-only rendering append `gz_flags:='-s --headless-rendering -v 3'` to either command. Thermal cameras still require working rendering support. If bring-up fails, inspect the session's `sim.log` and `nav.log` before interpreting explorer behaviour.

### Automated tests

From a terminal with the new workspace built:

```bash
cd ~/group22-submission/group22_ws
source /opt/ros/jazzy/setup.bash
source install/setup.bash
colcon test --return-code-on-test-failure --event-handlers console_direct+
colcon test-result --verbose
```

The independent acceptance run of the production commit reported 1,159 tests, zero failures or errors, and one existing skip. These are software tests. The experimental sample comprises 90 simulated missions.

### Read the final experimental results

Download the [final A6.1 analysis ZIP](results/Warehouse_A_90_Mission_Results.zip) or open it locally. Reading the published results requires neither ROS nor a simulation. From the repository root:

```bash
cd ~/group22-submission
printf '%s  %s\n' 87f094a4fab28a47f2ed050182b5f6183ac0787a125ed0b53ab8b46b96271064 \
  results/Warehouse_A_90_Mission_Results.zip | sha256sum --check
out=$(mktemp -d)
unzip -q results/Warehouse_A_90_Mission_Results.zip -d "$out"
analysis="$out/analysis_out/a6_1_20261205T095347477355834Z"
ls "$analysis/binding/stats"
```

| File within the extracted analysis | Examiner use |
|---|---|
| `binding/stats/trial_table.csv` | One row per scheduled assignment. Follow `analysed_attempt` to its evidence. |
| `binding/stats/attempt_ledger.csv`, `missingness.csv` (same directory) | Attempt-level accounting, retries and endpoint availability. |
| `binding/stats/scenario_summary.csv`, `contrasts.csv`, `stats_manifest.json` | Scenario summaries, predeclared policy differences, bootstrap intervals and analysis settings. Use the all-measured estimates for the principal comparison. |
| `reanalysis/<attempt>/classification_a6.json` and `evidence_a6.json` | Authoritative scientific decision and per-attempt evidence. The operational classifier governed collection and retries. |
| [Corrected recovery accounting CSV](results/recovery_accounting.csv) (beside the ZIP) | One row per selected Thermal Recovery mission, including missions with zero interventions. Replacement UUIDs link each disposition to its event record. |

Each of ten rounds included one mission per policy at each of three predetermined Warehouse A placements. Of 92 launches, two infrastructure failures preceded mission start and both assignments succeeded on retry. All 90 selected missions had both endpoints. Exposure is simulation time strictly inside a 1 m evaluation disc. Mapped growth is the change in observed free-cell area. Overall estimates weight placements equally, with 95% percentile intervals from 10,000 whole-block resamples within placement.

| Final policy | Missions | Mean exposure (s) | Missions exposed | Mean mapped growth (m²) |
|---|---:|---:|---:|---:|
| A · Nav2 Baseline | 30 | 3.194 | 9 | 74.237 |
| B · Thermal Stop | 30 | 0.000 | 0 | 63.414 |
| C · Thermal Recovery | 30 | 0.265 | 2 | 77.306 |

All positive exposure occurred in S1. Relative to baseline, recovery reduced mean exposure by 2.929 s (C − A, 95% CI −4.452 to −1.501 s). Relative to stopping, recovery gained 13.893 m² of mapped growth (95% CI 10.727 to 16.646 m²). These findings concern a geometric exposure proxy and exploration progress in the tested warehouse.

**Inspect a recorded recovery.** M004 was the first scheduled S1 Recovery mission. Its ordinary goal recorded a thermal terminal cancellation at 9.226 s, its replacement succeeded at 17.159 s and a subsequent ordinary goal succeeded at 24.525 s. Times are relative to mission start. To inspect the UUIDs and original evidence references:

```bash
python3 - "$analysis/reanalysis/M004-R01-S1-C-a0/evidence_a6.json" <<'PY'
import json, sys
with open(sys.argv[1]) as src:
    for event in json.load(src)["secondary"]["events"]:
        if event["state"] in {"advisory_accepted", "terminal_cancellation",
                              "replacement_dispatched", "terminal_success"}:
            print(event)
PY
```

**Recovery denominators.** Nineteen of 30 Recovery missions intervened. All 22 episodes had an acknowledged and terminal ordinary-goal cancellation. Five selections failed before dispatch. Of 17 accepted replacements, 13 succeeded within the window and four were demonstrably outstanding at 90 s. There were zero failed, cancelled or unknown replacement outcomes. Eleven missions subsequently dispatched ordinary goals and ten recorded a subsequent success (70 successes from 82 dispatches).

The archived `binding/stats/recovery_flow.csv` retains the original export, whose censoring counter alone cannot establish that a goal was outstanding. The separate corrected CSV uses `secondary.events` for episode and goal dispositions and the individual send records for subsequent ordinary dispatches. Its `ack` column counts accepted dispositions matched to in-window thermal terminal cancellations. Individual acknowledgement timestamps were unavailable. The standard-library [generator](results/recovery_accounting.py) reads the shipped ZIP and verifies each selected evidence-file hash. Reproduce and compare from the checkout root:

```bash
python3 results/recovery_accounting.py > "$out/recovery_accounting.csv" &&
  cmp results/recovery_accounting.csv "$out/recovery_accounting.csv"
```

**Evidence scope.** The ZIP contains the completed scientific analysis, including per-attempt derived evidence and replay reports. Original host paths and raw-log line references identify provenance. The full raw captures, installed overlay and external campaign executor are retained separately by the team. A fresh checkout supports the integrated demonstrations, automated tests and inspection of final results. Exact re-execution of the controlled campaign requires those external materials. The earlier eight valid preliminary missions, pilot evidence and [component evaluations](group22_ws/src/warehouse_sim/evaluation/README.md) are separate datasets. The final figures and estimates use only the fresh 90-mission cohort.

---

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
