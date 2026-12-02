#!/usr/bin/env bash
# Group 22 Warehouse A mixed-hazard demo: one simulation (SLAM, random fires
# and boxes, fire and box discovery, thermal shadow supervisor), one Nav2 and
# one frontier explorer, the only NavigateToPose client.
#
#   scripts/mixed_hazard_session.sh [warehouse_robot.launch.py args...]
#   e.g. scripts/mixed_hazard_session.sh gz_flags:='-s --headless-rendering -v 3'
#
# Environment (all optional):
#   G22_OVERLAY        absolute path of the install's setup.bash
#                      (default: <this checkout>/group22_ws/install/setup.bash)
#   ROS_DOMAIN_ID      ROS domain (default 61); one session per domain
#   G22_LOG_ROOT       parent of the per-session log directory (default ~/.ros/group22-mixed)
#   G22_MAP_S          bound for the first SLAM map in s (default 120)
#   G22_NAV_S          bound for active Nav2 lifecycle in s (default 150)
#   G22_EXPLORER_ARGS  extra explorer arguments, e.g. "--max-goals 40"
#
# RViz is optional; run it in a second terminal with the same overlay and
# domain once this script prints READY (the exact command is printed too).
# Ctrl+C stops the explorer first (it cancels its own goal), then Nav2, then
# the simulation. Only processes started here are signalled.
set -u
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
die() { echo "mixed_hazard_session: $*" >&2; exit 2; }

overlay=${G22_OVERLAY:-$root/group22_ws/install/setup.bash}
case "$overlay" in /*) ;; *) die "G22_OVERLAY must be an absolute path: $overlay" ;; esac
[ -f "$overlay" ] || die "overlay not found: $overlay (build the workspace or set G22_OVERLAY)"
domain=${ROS_DOMAIN_ID:-61}
case "$domain" in ''|*[!0-9]*) die "ROS_DOMAIN_ID must be a number: $domain" ;; esac
map_s=${G22_MAP_S:-120}
nav_s=${G22_NAV_S:-150}

# Decided before sourcing: Jazzy's ros_environment sets SUBNET when this is unset.
range=${ROS_AUTOMATIC_DISCOVERY_RANGE:-LOCALHOST}

exec 9>> "${XDG_RUNTIME_DIR:-/tmp}/g22_mixed_domain_$domain.lock" || die "cannot open lock"
flock -n 9 || die "a mixed-hazard session already runs in ROS domain $domain"

set +u  # ROS setup scripts are not nounset-clean
# shellcheck disable=SC1090
source /opt/ros/jazzy/setup.bash && source "$overlay" || die "cannot source $overlay"
set -u
export ROS_DOMAIN_ID=$domain
export ROS_AUTOMATIC_DISCOVERY_RANGE=$range
export GZ_PARTITION="g22_mixed_${domain}_$$"
prefix=$(ros2 pkg prefix warehouse_sim) || die "warehouse_sim is not in $overlay"

# Another stack (this script, a trial or a manual launch) in the same domain
# would share Nav2 and the hazard topics.
others=$(timeout 20 ros2 node list --no-daemon --spin-time 3 2>/dev/null |
         grep -E '^/(hazard_spawner|frontier_explorer|controller_server|bt_navigator|slam_toolbox)$')
[ -z "$others" ] || die "ROS domain $domain already has $(echo $others); choose another ROS_DOMAIN_ID"

log_root=${G22_LOG_ROOT:-$HOME/.ros/group22-mixed}
mkdir -p -- "$log_root" || die "cannot create $log_root"
log=$(mktemp -d "$log_root/warehouse-a-$(date +%Y%m%d-%H%M%S)-XXXX") || die "no log directory"
{
  echo "overlay=$overlay"
  echo "warehouse_sim=$prefix"
  echo "ROS_DOMAIN_ID=$domain ROS_AUTOMATIC_DISCOVERY_RANGE=$ROS_AUTOMATIC_DISCOVERY_RANGE"
  echo "GZ_PARTITION=$GZ_PARTITION"
  echo "logs=$log"
} | tee "$log/session.txt"

# Each part runs in its own session so it can be stopped as a whole.
start() {  # start NAME COMMAND... ; sets ${NAME}_sid
  local sid_file=$log/$1.sid
  local name=$1; shift
  setsid bash -c 'echo $$ > "$0"; exec "$@"' "$sid_file" "$@" > "$log/$name.log" 2>&1 < /dev/null &
  for _ in $(seq 40); do [ -s "$sid_file" ] && break; sleep 0.05; done
  printf -v "${name}_pid" '%s' "$!"
  printf -v "${name}_sid" '%s' "$(cat "$sid_file" 2>/dev/null)"
}
alive() { [ -n "$1" ] && pgrep -s "$1" > /dev/null; }
stop() {  # stop SID GRACE_S: INT, then KILL after GRACE_S
  [ -n "$1" ] || return 0
  kill -INT -- "-$1" 2>/dev/null
  for _ in $(seq $(( $2 * 4 ))); do alive "$1" || return 0; sleep 0.25; done
  pkill -KILL -s "$1" 2>/dev/null
  sleep 0.5
  ! alive "$1"
}
cleanup() {
  trap - EXIT INT TERM
  [ -n "${helper_pid:-}" ] && kill "$helper_pid" 2>/dev/null
  local part grace var survivors=
  for part in explorer:30 nav:20 sim:20; do
    grace=${part#*:}; part=${part%:*}; var=${part}_sid
    stop "${!var:-}" "$grace" || survivors="$survivors $part"
  done
  if [ -n "$survivors" ]; then
    echo "cleanup: processes survive in:$survivors" | tee -a "$log/session.txt" >&2
  else
    echo "cleanup: all started processes stopped" | tee -a "$log/session.txt"
  fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

start sim ros2 launch warehouse_sim warehouse_robot.launch.py world:=warehouse_a.sdf \
  slam:=true random_hazards:=true hazard_discovery:=true box_discovery:=true \
  thermal_shadow_supervisor:=true "$@"
[ -n "${sim_sid:-}" ] || die "the simulation did not start"

echo "Waiting up to ${map_s} s for the first SLAM map..."
timeout "$map_s" ros2 topic echo --no-daemon --once /map nav_msgs/msg/OccupancyGrid \
  --qos-durability transient_local --qos-reliability reliable --field info \
  > "$log/initial-map.txt" 2>&1 &
helper_pid=$!
wait $helper_pid || { tail -n 20 "$log/sim.log"; echo "No map within ${map_s} s; see $log"; exit 3; }
alive "$sim_sid" || { echo "The simulation stopped; see $log/sim.log"; exit 3; }

start nav ros2 launch warehouse_sim warehouse_navigation.launch.py
echo "Waiting up to ${nav_s} s for active Nav2 lifecycle..."
timeout "$nav_s" python3 - "$nav_s" > "$log/nav-active.txt" 2>&1 <<'EOF' &
import sys
import time

import rclpy
from std_srvs.srv import Trigger

rclpy.init()
node = rclpy.create_node('g22_session_nav_check')
client = node.create_client(Trigger, '/lifecycle_manager_navigation/is_active')
deadline = time.monotonic() + float(sys.argv[1])
while time.monotonic() < deadline:
    if client.wait_for_service(timeout_sec=1.0):
        future = client.call_async(Trigger.Request())
        rclpy.spin_until_future_complete(node, future, timeout_sec=5.0)
        if future.done() and future.result().success:
            print('lifecycle_manager_navigation is_active: success=True')
            sys.exit(0)
    time.sleep(1.0)
print('lifecycle_manager_navigation never reported success=True')
sys.exit(1)
EOF
helper_pid=$!
wait $helper_pid || { tail -n 20 "$log/nav.log"; echo "Nav2 is not active; see $log"; exit 3; }
alive "$sim_sid" && alive "$nav_sid" || { echo "A launch stopped; see $log"; exit 3; }

# The live goal checker; a fresh CLI process may need a few seconds of discovery.
for param in goal_checker_plugins general_goal_checker.plugin \
             general_goal_checker.xy_goal_tolerance general_goal_checker.yaw_goal_tolerance; do
  for _ in 1 2 3; do
    value=$(timeout 30 ros2 param get --no-daemon --spin-time 5 /controller_server "$param" 2>&1)
    case "$value" in *"value is"*|*"values are"*) break ;; esac
  done
  echo "$param: $value"
done | tee "$log/goal-checker.txt"
grep -q 'xy_goal_tolerance: Double value is' "$log/goal-checker.txt" ||
  echo "WARNING: could not read the live goal tolerance; see $log/goal-checker.txt"

cat <<EOT
READY ($(date +%T)). Optional RViz, in a second terminal:
  source /opt/ros/jazzy/setup.bash && source $overlay
  export ROS_DOMAIN_ID=$domain ROS_AUTOMATIC_DISCOVERY_RANGE=$ROS_AUTOMATIC_DISCOVERY_RANGE
  rviz2 -d $root/scripts/group22-mixed-hazard.rviz --ros-args -p use_sim_time:=true
Starting the frontier explorer (Ctrl+C stops everything).
EOT
read -r -a explorer_args <<< "${G22_EXPLORER_ARGS:-}"
start explorer ros2 run warehouse_sim frontier_explorer --navigate "${explorer_args[@]}" \
  --ros-args -p stop_on_thermal_advisory:=true -p thermal_response:=recover \
  -p thermal_advisory_mode:=motion
helper_pid=
tail -n +1 -f --pid="$explorer_pid" "$log/explorer.log" &
wait "$explorer_pid"
rc=$?
sleep 0.5
echo "The explorer exited with status $rc; see $log/explorer.log"
exit $rc
