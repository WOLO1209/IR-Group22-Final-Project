#!/bin/bash
# Run one evaluation trial in an isolated, headless Gazebo + ROS 2 session, then stop it.
#
#   run_trial.sh OUT_DIR "LAUNCH_ARGS" DRIVER.py [DRIVER_ARGS...]
#
# Paths: run from any directory. OUT_DIR and every path argument are relative
# to the directory you run this from (the wrapper never changes directory).
# DRIVER.py is a file name in this evaluation/ folder or a path. Put driver
# outputs inside OUT_DIR. Before anything is launched, outputs.py rejects an
# OUT_DIR, or an output argument of a supported driver (outputs.DRIVER_OUTPUTS),
# that resolves inside this evaluation/ folder (after '..' and
# symlinks), and a *.json input that does not exist; the drivers check their
# outputs again when they open them. Unsupported drivers get only the OUT_DIR
# check. This guards the retained evidence against the supported drivers'
# output arguments; it is not a sandbox.
#
# Environment:
#   R5_OVERLAY        required: setup.bash of a fresh install of all four packages
#   R5_ROS_DOMAIN_ID  ROS domain (default 85); one trial per domain at a time
#                     (enforced with a lock); use different domains in parallel
#   R5_READY_S        readiness bound in s (default 120)
#   R5_DRIVER_S       driver bound in s (default 1800)
#
# One full relaunch is the independent-trial boundary (never a Gazebo reset).
# Discard a scored trial in which a hazard_spawner create stayed unresolved or
# was pending at shutdown (README.md, "Trial validity"); this wrapper does not
# detect that itself.
# Exit status: the driver's, or 2 for a usage/input error, 3 if not ready.
set -u
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
protected=$(realpath -- "$here")  # physical path, so symlink aliases compare equal
die() { echo "run_trial.sh: $*" >&2; exit 2; }

[ $# -ge 3 ] || die "usage: run_trial.sh OUT_DIR \"LAUNCH_ARGS\" DRIVER.py [DRIVER_ARGS...]"
out=$1; launch_args=$2; driver=$3; shift 3
[ -n "${R5_OVERLAY:-}" ] || die "set R5_OVERLAY to the setup.bash of a fresh install"
[ -f "$R5_OVERLAY" ] || die "R5_OVERLAY not found: $R5_OVERLAY"
driver_arg=$driver
[ -f "$driver" ] || driver=$here/$driver
[ -f "$driver" ] || die "driver not found: $driver_arg"
out=$(realpath -m -- "$out")
case "$out/" in "$protected"/*) die "OUT_DIR must be outside the evaluation folder: $out" ;; esac
python3 "$here/outputs.py" "$out" "$driver" "$@" || exit 2
mkdir -p -- "$out" || die "cannot create $out"

domain=${R5_ROS_DOMAIN_ID:-85}
exec 9>> "${XDG_RUNTIME_DIR:-/tmp}/r5_trial_domain_$domain.lock" || die "cannot open lock"
flock -n 9 || die "ROS domain $domain is in use by another trial; set R5_ROS_DOMAIN_ID"

# ROS setup scripts are not nounset-clean.
set +u
# shellcheck disable=SC1090
source /opt/ros/jazzy/setup.bash && source "$R5_OVERLAY" || die "cannot source $R5_OVERLAY"
set -u
export ROS_DOMAIN_ID=$domain ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
export PYTHONDONTWRITEBYTECODE=1  # keep __pycache__ out of the evaluation folder
export GZ_PARTITION="r5_trial_${domain}_$$"
echo "trial: out=$out domain=$domain partition=$GZ_PARTITION" \
     "warehouse_sim=$(ros2 pkg prefix warehouse_sim)" | tee "$out/trial.txt"

# The launch runs in its own session (LAUNCH_ARGS is split on whitespace).
# setsid may fork, so the session leader records its own id; cleanup signals
# only that session.
read -r -a extra <<< "$launch_args"
sid_file=$out/launch.sid
rm -f -- "$sid_file"
setsid bash -c 'echo $$ > "$0"; exec "$@"' "$sid_file" \
  ros2 launch warehouse_sim warehouse_robot.launch.py \
  gz_flags:='-s --headless-rendering -v 4' "${extra[@]}" > "$out/launch.log" 2>&1 < /dev/null &
for _ in $(seq 40); do [ -s "$sid_file" ] && break; sleep 0.05; done
session=$(cat "$sid_file" 2>/dev/null) || die "launch did not start"
stop_session() {  # INT, then KILL after 15 s, for every process in session $1
  [ -n "$1" ] || return 0
  kill -INT -- "-$1" 2>/dev/null
  for _ in $(seq 60); do pgrep -s "$1" > /dev/null || return 0; sleep 0.25; done
  pkill -KILL -s "$1" 2>/dev/null
  sleep 0.5
  ! pgrep -s "$1" > /dev/null
}
cleanup() {
  trap - EXIT INT TERM
  stop_session "${step:-}"
  if stop_session "$session"; then
    echo "cleanup: session $session stopped" >> "$out/trial.txt"
  else
    echo "cleanup: processes of session $session survive" | tee -a "$out/trial.txt" >&2
  fi
}
trap cleanup EXIT
trap 'exit 130' INT TERM

# Each step runs in its own session so an interrupt stops it (and anything it
# started) at once; 'wait' returns as soon as a trapped signal arrives.
run_step() {
  setsid bash -c 'echo $$ > "$0"; exec "$@"' "$out/step.sid" "$@" < /dev/null &
  local pid=$!
  for _ in $(seq 40); do [ -s "$out/step.sid" ] && break; sleep 0.05; done
  step=$(cat "$out/step.sid" 2>/dev/null)
  wait "$pid"
  local rc=$?
  step=
  rm -f -- "$out/step.sid"
  return $rc
}

run_step timeout "${R5_READY_S:-120}" python3 "$here/ready.py" "${R5_READY_S:-120}" || exit 3
run_step timeout --signal=INT --kill-after=10 "${R5_DRIVER_S:-1800}" python3 "$driver" "$@"
