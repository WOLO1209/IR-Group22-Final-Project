#!/usr/bin/env bash
# Stop all simulator, Nav2, SLAM and warehouse_sim processes, then clear stale DDS shared memory.
pat='group22_ws/install/warehouse_sim/lib|ros2 launch|ros_gz|gz sim|gz_tools_vendor|nav2_|slam_toolbox|rviz2|frontier_explorer|static_transform_publisher'
pkill -TERM -f "$pat" 2>/dev/null
sleep 6
pkill -KILL -f "$pat" 2>/dev/null
sleep 1
if pgrep -f "$pat" >/dev/null; then
    echo "STILL RUNNING:"; pgrep -af "$pat" | cut -c1-120; exit 1
fi
rm -f /dev/shm/fastrtps_* /dev/shm/sem.fastrtps_*
echo clean
