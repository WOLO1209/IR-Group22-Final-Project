#!/usr/bin/env bash
set -e
set -o pipefail

cd "$(dirname "$0")/.."
source /opt/ros/jazzy/setup.bash
source group22_ws/install/local_setup.bash

export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-44}"
export GZ_PARTITION="group22_mapping_${ROS_DOMAIN_ID}_$$"

run_dir="$PWD/test-results/warehouse-a-explore-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$run_dir"

cleanup() {
    if [[ -n "${nav_pid:-}" ]]; then
        kill -TERM "$nav_pid" 2>/dev/null || true
    fi
    if [[ -n "${sim_pid:-}" ]]; then
        kill -TERM "$sim_pid" 2>/dev/null || true
    fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

echo "Starting Warehouse A with live SLAM. Logs: $run_dir"
ros2 launch warehouse_sim warehouse_robot.launch.py \
    world:=warehouse_a.sdf slam:=true random_hazards:=false \
    hazard_discovery:=false thermal_shadow_supervisor:=false \
    >"$run_dir/gazebo.log" 2>&1 &
sim_pid=$!

echo "Waiting for the first SLAM map..."
if ! timeout 120s ros2 topic echo /map nav_msgs/msg/OccupancyGrid --once \
    --qos-durability transient_local --field info >"$run_dir/initial-map.txt"; then
    echo "No map received. Check $run_dir/gazebo.log"
    exit 1
fi

ros2 launch warehouse_sim warehouse_navigation.launch.py \
    >"$run_dir/nav2.log" 2>&1 &
nav_pid=$!

echo "Waiting for Nav2 to become active..."
ready=false
for attempt in {1..120}; do
    if kill -0 "$nav_pid" 2>/dev/null && grep -Fq "Managed nodes are active" "$run_dir/nav2.log"; then
        ready=true
        break
    fi
    sleep 1
done

if [[ "$ready" != true ]]; then
    echo "Nav2 did not become active. Check $run_dir/nav2.log"
    exit 1
fi

echo "Exploring autonomously."
explorer_status=0
ros2 run warehouse_sim frontier_explorer --navigate 2>&1 \
    | tee "$run_dir/explorer.log" || explorer_status=$?

echo "Saving the latest SLAM map..."
if ! timeout 30s ros2 run nav2_map_server map_saver_cli \
    -f "$run_dir/warehouse_a_map" --ros-args -p save_map_timeout:=15.0 >"$run_dir/map-save.log" 2>&1; then
    echo "Map save failed. Check $run_dir/map-save.log"
fi

echo "Run files: $run_dir"
exit "$explorer_status"
