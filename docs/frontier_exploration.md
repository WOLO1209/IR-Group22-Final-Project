# Frontier exploration

Start Warehouse A or B with live SLAM, hazards disabled, and the warehouse
Nav2 launch. Use the same ROS environment and domain for the explorer.
Finish any manual goal and stop teleop before giving the explorer control.

```bash
ros2 run warehouse_sim frontier_explorer
ros2 run warehouse_sim frontier_explorer --navigate --max-goals 1
ros2 run warehouse_sim frontier_explorer --navigate
```

The first command reads the latest map and prints a proposed pose. The second
attempts one goal. The third runs successive goals until the available
approaches are exhausted. Ctrl+C requests cancellation of the current goal.
Each process starts its own attempt history.

If the controller aborts with a TF error, the explorer checks that simulation
time advances and that a map-to-robot transform is available at a timestamp
after the abort. After the next map publication it selects again from the
current robot pose. The failed location stays eligible. Two consecutive TF
aborts or a recovery timeout end the run. Each submission counts toward
`--max-goals`, including one that ends in a TF error.

A frontier is a known-free cell next to an unknown cell. The selector groups
frontier cells, discards clusters smaller than 0.20 m measured in cell widths,
and searches for the nearest reachable viewpoint on the known side. It uses
the warehouse navigation radius of 0.22 m. Nav2 performs the actual planning,
control and obstacle avoidance. After each result, the explorer waits for the
next map publication before choosing again. It skips approaches within 0.50 m
of a previous attempt in that session.

For a partial-map smoke test, leave some accessible floor unexplored and
inspect the first proposed pose in the map frame. For an end-to-end coverage
trial, start a fresh simulation with live SLAM, run continuous exploration
from the initial map, and record the final map for evaluation. Exhausting the
selector's eligible viewpoints is a stopping condition. Measuring the proposal's
90% reachable-area target requires an independent reachable-area reference.

An invalid controller path (Nav2 error 103) excludes that approach for the
current run. The explorer selects another reachable frontier after the map updates.

### RGB box discoveries during exploration

The robot launch starts the RGB detector and box localisation node. Detection
uses tan regions in RGB frames. Localisation projects LiDAR returns into the
RGB image using camera calibration and TF at each sensor's timestamp. It emits
a stamped surface point on `/boxes/observed_surface` in `odom`. Two sightings
at nearby positions on consecutive observations confirm a discovery on
`/boxes/sensor_discoveries`. Repeat views within 0.75 m of a reported surface
are suppressed for that session. These positions estimate the visible surface.
Close boxes can merge and similarly coloured objects can produce candidates.

Start a fresh simulation with `spawn_hazards:=false slam:=true`, start Nav2,
and monitor both topics while sending frontier goals or running the aisle
trial. The trial JSONL records RGB frame stamps and pixel boxes (including
empty frames), measured surfaces and new discoveries independently of goal success. The fixed aisle box can be
observed even when the random spawner is disabled. A fresh launch starts
a new discovery history.

With random hazards enabled, a separate simulation scoring node associates
surface observations with unambiguous spawned box centres and publishes the
legacy String IDs on `/boxes/discovered`. Use the sensor topics above for
robot-side observations. Published box poses are evaluation data.
