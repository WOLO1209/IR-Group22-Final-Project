#!/usr/bin/env bash
# Warehouse A with live SLAM and Nav2 only. Run the explorer and trials from other terminals.
set -e
set -o pipefail
cd "$(dirname "$0")/.."
source /opt/ros/jazzy/setup.bash
source group22_ws/install/local_setup.bash
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-47}"
export GZ_PARTITION="group22_aisle_${ROS_DOMAIN_ID}"
run_dir="$PWD/test-results/aisle-session-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$run_dir"
cleanup() {
    [[ -n "${nav_pid:-}" ]] && kill -TERM "$nav_pid" 2>/dev/null || true
    [[ -n "${sim_pid:-}" ]] && kill -TERM "$sim_pid" 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
ros2 launch warehouse_sim warehouse_robot.launch.py \
    world:=warehouse_a.sdf slam:=true random_hazards:=false \
    hazard_discovery:=false thermal_shadow_supervisor:=false \
    ${GZ_FLAGS:+gz_flags:="$GZ_FLAGS"} \
    >"$run_dir/gazebo.log" 2>&1 &
sim_pid=$!
echo "Waiting for the first SLAM map..."
timeout 120s ros2 topic echo /map nav_msgs/msg/OccupancyGrid --once \
    --qos-durability transient_local --field info >"$run_dir/initial-map.txt" \
    || { echo "No map. Check $run_dir/gazebo.log"; exit 1; }
ros2 launch warehouse_sim warehouse_navigation.launch.py >"$run_dir/nav2.log" 2>&1 &
nav_pid=$!
ready=false
for attempt in {1..120}; do
    if kill -0 "$nav_pid" 2>/dev/null && grep -Fq "Managed nodes are active" "$run_dir/nav2.log"; then
        ready=true; break
    fi
    sleep 1
done
[[ "$ready" == true ]] || { echo "Nav2 not active. Check $run_dir/nav2.log"; exit 1; }
echo "READY  domain=$ROS_DOMAIN_ID  partition=$GZ_PARTITION  logs=$run_dir"
wait "$sim_pid"
