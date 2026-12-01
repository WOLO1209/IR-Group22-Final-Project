"""Ask Nav2 for plans without driving, and report whether each plan goes through the rack_1/rack_2 aisle."""
import math

X0, X1, Y0, Y1 = 5.85, 7.15, -3.0, 3.0   # aisle in the map frame (mapped free run)
CASES = [   # name, start (x, y), goal (x, y), all in the map frame
    ("south mouth to north mouth", (6.5, -3.8), (6.5, 3.8)),
    ("south mouth to mid aisle", (6.5, -3.4), (6.5, 1.8)),
    ("mid aisle to north mouth", (6.5, -1.8), (6.5, 3.8)),
]


def analyse(xy):
    """Summarise one plan against the aisle bounds."""
    inside = [p for p in xy if X0 <= p[0] <= X1 and Y0 <= p[1] <= Y1]
    length = sum(math.dist(a, b) for a, b in zip(xy, xy[1:]))
    ys = [p[1] for p in inside]
    return dict(poses=len(xy), length=length, inside=len(inside),
                y_min=min(ys) if ys else None, y_max=max(ys) if ys else None,
                from_south=bool(ys) and min(ys) <= Y0 + 0.5,
                to_north=bool(ys) and max(ys) >= Y1 - 0.5)


def main():
    import rclpy
    from geometry_msgs.msg import PoseStamped
    from nav2_msgs.action import ComputePathToPose
    from rclpy.action import ActionClient
    from rclpy.parameter import Parameter

    def stamped(x, y):
        p = PoseStamped()
        p.header.frame_id = "map"
        p.pose.position.x, p.pose.position.y = x, y
        p.pose.orientation.z, p.pose.orientation.w = math.sin(math.pi / 4), math.cos(math.pi / 4)
        return p

    rclpy.init()
    node = rclpy.create_node("aisle_plan_check",
                             parameter_overrides=[Parameter("use_sim_time", value=True)])
    client = ActionClient(node, ComputePathToPose, "compute_path_to_pose")
    if not client.wait_for_server(timeout_sec=10):
        raise SystemExit("compute_path_to_pose is not available. Wait for Nav2 to be active.")
    for name, start, goal in CASES:
        request = ComputePathToPose.Goal()
        request.start, request.goal, request.use_start = stamped(*start), stamped(*goal), True
        request.planner_id = "GridBased"
        future = client.send_goal_async(request)
        rclpy.spin_until_future_complete(node, future, timeout_sec=10)
        handle = future.result()
        if handle is None or not handle.accepted:
            print(f"{name}: goal not accepted")
            continue
        result_future = handle.get_result_async()
        rclpy.spin_until_future_complete(node, result_future, timeout_sec=20)
        response = result_future.result()
        if response is None:
            print(f"{name}: no result within 20 s")
            continue
        xy = [(p.pose.position.x, p.pose.position.y) for p in response.result.path.poses]
        if not xy:
            print(f"{name}: plan has 0 poses (status {response.status})")
            continue
        a = analyse(xy)
        print(f"{name}: start {start} goal {goal}")
        print(f"   {a['poses']} poses, {a['length']:.1f} m, {a['inside']} inside the aisle bounds, "
              f"inside y {a['y_min']} to {a['y_max']}, from_south={a['from_south']} to_north={a['to_north']}")
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
