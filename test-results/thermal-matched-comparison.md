# Warehouse A matched thermal comparison

Both runs used a 2.7 m forward goal from (-4.0, 0.0), yaw 0, and a 473.15 K heat source at world position (-0.5, 0.0).

| Response | Published motion_direction requests | Goal outcome | Closest sampled distance | Run commit |
|---|---:|---|---:|---|
| Off | 156 | Goal reached | 1.029 m | `0c55491` |
| On | 6 | Goal cancelled | 3.320 m | `e0c5498` |

Request counts include repeated publications within an advisory episode.
Distance is the closest sampled odometry estimate from the robot centre to the heat source across each trace. It assumes the odometry origin and axes match the specified spawn pose. This is one matched pair.
