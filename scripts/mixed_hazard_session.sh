#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/.."
source /opt/ros/jazzy/setup.bash
source group22_ws/install/local_setup.bash
export FASTDDS_BUILTIN_TRANSPORTS=UDPv4
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-61}"
export GZ_PARTITION="group22_mixed_${ROS_DOMAIN_ID}_$$"

run="$PWD/test-results/warehouse-a-mixed-$(date +%Y%m%d-%H%M%S)-$$"
mkdir -p "$run"
echo "Logs: $run"

cleanup() {
  for pid in ${nav_pid:-} ${sim_pid:-}; do
    kill -TERM "$pid" 2>/dev/null || true
  done
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

ros2 launch warehouse_sim warehouse_robot.launch.py \
  world:=warehouse_a.sdf slam:=true random_hazards:=true \
  hazard_discovery:=false thermal_shadow_supervisor:=true >"$run/gazebo.log" 2>&1 &
sim_pid=$!

echo "Waiting for the SLAM map..."
timeout 120s ros2 topic echo /map nav_msgs/msg/OccupancyGrid --once \
  --qos-durability transient_local --field info >"$run/initial-map.txt" ||
  { echo "No map. Check $run/gazebo.log"; exit 1; }

ros2 launch warehouse_sim warehouse_navigation.launch.py >"$run/nav2.log" 2>&1 &
nav_pid=$!

echo "Waiting for Nav2..."
if ! timeout 150s bash -c '
  until grep -qF "Managed nodes are active" "$1"; do
    kill -0 "$2" 2>/dev/null || exit 1
    sleep 1
  done
' _ "$run/nav2.log" "$nav_pid"; then
  tail -n 20 "$run/nav2.log"
  exit 1
fi

ros2 param get /controller_server general_goal_checker.xy_goal_tolerance |
  tee "$run/goal-tolerance.log"

echo "READY domain=$ROS_DOMAIN_ID. Starting box-aware exploration."
ros2 run warehouse_sim frontier_explorer --navigate --ros-args \
  -p box_aware:=true -p stop_on_thermal_advisory:=false \
  2>&1 | tee "$run/explorer.log"
