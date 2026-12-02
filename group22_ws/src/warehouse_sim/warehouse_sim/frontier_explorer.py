"""Preview frontier goals or drive to them one at a time with Nav2."""

import argparse
import math
import signal
import time

from types import SimpleNamespace
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PointStamped
from hazard_interfaces.msg import ThermalHazardAdvisory
from nav2_msgs.action import ComputePathToPose, FollowPath, NavigateToPose
from nav_msgs.msg import OccupancyGrid, Path
import numpy as np
import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from rclpy.time import Time
from rclpy.utilities import remove_ros_args
from tf2_ros import Buffer, TransformException, TransformListener

from .frontiers import GridFrame, select_goal


def yaw(q):
    """Return planar heading from a ROS quaternion."""
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y ** 2 + q.z ** 2))


class WaitTimeout(RuntimeError):
    """A ROS operation did not complete before its wall-clock deadline."""


class FrontierExplorer(Node):
    """Run a sensor-map exploration session in a single ROS executor."""

    def __init__(self):
        """Subscribe to the live map and TF; create the Nav2 action client."""
        super().__init__('frontier_explorer', parameter_overrides=[
            Parameter('use_sim_time', value=True)])
        self.latest_map = None
        self.stopping = False
        self.buffer = Buffer()
        self.listener = TransformListener(self.buffer, self)
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(OccupancyGrid, '/map', self.on_map, qos)
        self.nav = ActionClient(self, NavigateToPose, '/navigate_to_pose')
        self.declare_parameter('goal_timeout_s', 240.0)

        self.box_aware = self.declare_parameter('box_aware', False).value
        self.active_plan = None
        self.box_sample = None
        self.box_blocked_since = None
        if self.box_aware:
            self.create_subscription(Path, '/plan', self.on_plan, qos_profile_sensor_data)
            self.create_subscription(PointStamped, '/boxes/observed_surface',
                                     self.on_box, qos_profile_sensor_data)

        self.declare_parameter('stop_on_thermal_advisory', False)
        if self.get_parameter('stop_on_thermal_advisory').value:
            self.thermal_subscription = self.create_subscription(
                ThermalHazardAdvisory,
                '/hazard_awareness/advisory',
                self.on_thermal_advisory,
                10,
            )

    def on_plan(self, msg):
        self.active_plan = msg

    def on_box(self, msg):
        self.box_sample = msg

    def box_blocks_goal(self, frame, goal, started):
        """Require a fresh box on the remaining route for three simulation seconds."""
        now = self.get_clock().now().nanoseconds
        plan, sample = self.active_plan, self.box_sample
        if not (plan and plan.poses and sample and plan.header.frame_id == frame):
            self.box_blocked_since = None
            return False
        plan_stamp = Time.from_msg(plan.header.stamp).nanoseconds
        sample_stamp = Time.from_msg(sample.header.stamp)
        if (plan_stamp < started or not 0 <= now - plan_stamp <= 2_000_000_000
                or not 0 <= now - sample_stamp.nanoseconds <= 600_000_000):
            self.box_blocked_since = None
            return False
        endpoint = plan.poses[-1].pose.position
        if math.hypot(endpoint.x - goal.x, endpoint.y - goal.y) > 0.5:
            self.box_blocked_since = None
            return False
        try:
            tf = self.buffer.lookup_transform(frame, sample.header.frame_id,
                                              sample_stamp).transform
            base = self.buffer.lookup_transform(frame, 'base_link', Time()).transform.translation
        except TransformException:
            self.box_blocked_since = None
            return False
        angle = yaw(tf.rotation)
        x = tf.translation.x + math.cos(angle) * sample.point.x - math.sin(angle) * sample.point.y
        y = tf.translation.y + math.sin(angle) * sample.point.x + math.cos(angle) * sample.point.y
        route = [pose.pose.position for pose in plan.poses]
        ahead = min(range(len(route)), key=lambda i: math.hypot(route[i].x-base.x,
                                                               route[i].y-base.y))
        if not any(math.hypot(pos.x-x, pos.y-y) <= 0.35 for pos in route[ahead:]):
            self.box_blocked_since = None
            return False
        if self.box_blocked_since is None:
            self.box_blocked_since = now
        return now - self.box_blocked_since >= 3_000_000_000

    def on_thermal_advisory(self, msg):
        """End exploration on a fresh, actionable thermal advisory."""
        if self.stopping or msg.mode != msg.MODE_MOTION_DIRECTION:
            return
        if msg.event_kind not in (msg.EVENT_FINALIZED, msg.EVENT_TICK):
            return
        if msg.recommendation != msg.RECOMMENDATION_REQUEST_REASSESSMENT:
            return
        if not msg.has_expiry or self.get_clock().now().nanoseconds >= msg.expires_at_ns:
            return

        self.get_logger().warn('Thermal advisory received. Stopping exploration.')
        self.stopping = True

    def on_map(self, msg):
        """Store the latest complete map."""
        self.latest_map = msg

    def wait(self, condition, seconds, description, allow_stop=True):
        """Spin until ready, using monotonic time for startup and cancellation deadlines."""
        deadline = time.monotonic() + seconds
        while not condition():
            if allow_stop and self.stopping:
                raise InterruptedError
            if time.monotonic() >= deadline:
                raise WaitTimeout(f'Timed out waiting for {description}.')
            rclpy.spin_once(self, timeout_sec=0.1)

    def choose(self, attempted):
        """Locate the robot at decision time and select a viewpoint in the map frame."""
        msg = self.latest_map
        frame = msg.header.frame_id
        self.wait(lambda: self.buffer.can_transform(frame, 'base_link', Time()),
                  10, f'{frame} to base_link')
        pose = self.buffer.lookup_transform(frame, 'base_link', Time()).transform.translation
        origin = msg.info.origin
        geometry = GridFrame(origin.position.x, origin.position.y,
                             yaw(origin.orientation), msg.info.resolution)
        grid = np.asarray(msg.data, dtype=np.int8).reshape(msg.info.height, msg.info.width)
        return frame, select_goal(grid, geometry, (pose.x, pose.y), attempted)

    def navigate(self, frame, point):
        """Return the terminal result and the timeout and box cancellation flags."""
        goal = NavigateToPose.Goal()
        goal.pose.header.frame_id = frame
        goal.pose.pose.position.x = point.x
        goal.pose.pose.position.y = point.y
        goal.pose.pose.orientation.z = math.sin(point.yaw / 2)
        goal.pose.pose.orientation.w = math.cos(point.yaw / 2)
        if self.stopping:
            raise InterruptedError
        self.active_plan = None
        self.box_blocked_since = None
        started = self.get_clock().now().nanoseconds
        pending = self.nav.send_goal_async(goal)
        # Acquire the handle even if Ctrl+C arrives while acceptance is in flight.
        self.wait(pending.done, 15, 'Nav2 goal acknowledgement; check Nav2 status', False)
        handle = pending.result()
        if not handle.accepted:
            raise RuntimeError('Nav2 rejected the goal. Check its lifecycle state.')
        result = handle.get_result_async()
        timed_out = False
        box_blocked = False

        def finished_or_blocked():
            nonlocal box_blocked
            if result.done():
                return True
            if self.box_aware and not self.stopping:
                box_blocked = self.box_blocks_goal(frame, point, started)
            return box_blocked

        try:
            self.wait(finished_or_blocked, self.get_parameter('goal_timeout_s').value,
                      'Nav2 result')
            if box_blocked:
                self.get_logger().warn('Box still blocks the active route. Cancelling the goal.')
        except WaitTimeout:
            timed_out = True
            self.get_logger().warn('Nav2 result timed out. Cancelling the active goal.')
        finally:
            if not result.done():
                cancel = handle.cancel_goal_async()
                self.wait(cancel.done, 8, 'Nav2 cancellation acknowledgement', False)
                self.wait(result.done, 8, 'Nav2 to finish the canceled goal', False)
        response = result.result()
        if response.status not in (GoalStatus.STATUS_SUCCEEDED, GoalStatus.STATUS_ABORTED,
                                   GoalStatus.STATUS_CANCELED):
            raise RuntimeError(f'Nav2 returned an unconfirmed terminal status: {response.status}.')
        return response, timed_out, box_blocked

    def wait_for_tf_recovery(self, frame):
        """Wait for a transform at a post-abort sim timestamp, including fresh odometry."""
        clock = self.get_clock()
        failed_at = clock.now()
        self.wait(lambda: clock.now() > failed_at, 10, 'the clock to advance after TF failure')
        target = clock.now()
        self.wait(lambda: self.buffer.can_transform(frame, 'base_link', target),
                  10, f'{frame} to base_link at post-abort time {target.nanoseconds * 1e-9:.3f}')

    def explore(self, execute, limit):
        """Preview once, or navigate until stopped, exhausted, or the attempt limit is hit."""
        attempted = []
        reached = 0
        sent = 0
        retrying_tf = False
        self.wait(lambda: self.latest_map is not None, 15, 'a live /map')
        if execute:
            self.wait(self.nav.server_is_ready, 15, 'the Nav2 action server')
        while not self.stopping:
            frame, point = self.choose(attempted)
            if point is None:
                self.get_logger().info(f'No further eligible reachable frontier. '
                                       f'{reached}/{sent} goals reached.')
                return
            self.get_logger().info(
                f'Frontier approach in {frame}: x={point.x:.2f}, y={point.y:.2f}, '
                f'yaw={point.yaw:.2f}, grid route={point.route_m:.2f} m, '
                f'boundary={point.boundary_cells} cells.')
            if not execute:
                self.get_logger().info('Preview complete. No navigation goal sent.')
                return
            response, timed_out, box_blocked = self.navigate(frame, point)
            sent += 1
            code = response.result.error_code
            if response.status == GoalStatus.STATUS_ABORTED and code == FollowPath.Result.TF_ERROR:
                if retrying_tf or (limit and sent >= limit):
                    raise RuntimeError(f'Nav2 TF error {code} on attempt {sent}; '
                                       f'no retry remaining. {response.result.error_msg}')
                self.get_logger().warn(f'Nav2 TF error {code} on attempt {sent}. '
                                       'Waiting for fresh TF before selecting once more.')
                retrying_tf = True
                self.wait_for_tf_recovery(frame)
                previous = self.latest_map
                self.wait(lambda: self.latest_map is not previous, 15,
                          'a map update after TF recovery')
                continue
            attempted.append((point.x, point.y))
            retrying_tf = False
            if response.status == GoalStatus.STATUS_SUCCEEDED:
                reached += 1
                self.get_logger().info(f'Reached frontier approach {sent}.')
            elif box_blocked and response.status == GoalStatus.STATUS_CANCELED:
                self.get_logger().warn(
                    f'Box blocked frontier approach {sent}. Trying elsewhere.')
            elif timed_out and response.status == GoalStatus.STATUS_CANCELED:
                self.get_logger().warn(
                    f'Frontier approach {sent} timed out and is cancelled. Trying elsewhere.')
            elif (response.status == GoalStatus.STATUS_ABORTED and
                  code in (FollowPath.Result.INVALID_PATH,
                           FollowPath.Result.PATIENCE_EXCEEDED,
                           FollowPath.Result.FAILED_TO_MAKE_PROGRESS,
                           FollowPath.Result.NO_VALID_CONTROL,
                           ComputePathToPose.Result.NO_VALID_PATH,
                           ComputePathToPose.Result.GOAL_OCCUPIED)):
                self.get_logger().warn(f'Approach unavailable (Nav2 {code}); trying elsewhere.')
            else:
                raise RuntimeError(f'Nav2 stopped: status={response.status}, error={code}, '
                                   f'{response.result.error_msg}')
            if limit and sent >= limit:
                self.get_logger().info(f'Attempt limit reached: {reached}/{limit} goals reached.')
                return
            previous = self.latest_map
            self.wait(lambda: self.latest_map is not previous, 15, 'a map update after navigation')


def main(args=None):
    """Start the explorer. Default to a read-only preview."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--navigate', action='store_true', help='send goals to Nav2')
    parser.add_argument('--max-goals', type=int, default=0,
                        help='maximum goal attempts (0 runs to exhaustion)')
    parser.add_argument('--test-forward-m', type=float,
                        help='send one goal this far ahead in Gazebo')
    options = parser.parse_args(remove_ros_args(args=args)[1:])
    if options.max_goals < 0:
        parser.error('--max-goals must be nonnegative')
    if options.test_forward_m is not None:
        if not options.navigate or not 0.0 < options.test_forward_m <= 3.0:
            parser.error('--test-forward-m requires --navigate and a distance above 0 and up to 3 m')

    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    node = FrontierExplorer()

    def stop(signum, frame):
        node.stopping = True

    previous = {sig: signal.signal(sig, stop) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        if options.test_forward_m is None:
            node.explore(options.navigate, options.max_goals)
        else:
            distance = options.test_forward_m
            node.wait(lambda: node.latest_map is not None, 15, 'a live /map')
            node.wait(node.nav.server_is_ready, 15, 'the Nav2 action server')
            frame = node.latest_map.header.frame_id
            node.wait(lambda: node.buffer.can_transform(frame, 'base_link', Time()),
                      10, f'{frame} to base_link')
            pose = node.buffer.lookup_transform(frame, 'base_link', Time()).transform
            heading = yaw(pose.rotation)
            point = SimpleNamespace(
                x=pose.translation.x + distance * math.cos(heading),
                y=pose.translation.y + distance * math.sin(heading),
                yaw=heading,
            )
            result, _, _ = node.navigate(frame, point)
            node.get_logger().info(f'Controlled approach ended with status {result.status}.')
            if result.status != GoalStatus.STATUS_SUCCEEDED:
                return 1
    except InterruptedError:
        node.get_logger().info('Exploration interrupted.')
    except (RuntimeError, TransformException, ValueError) as exc:
        node.get_logger().error(str(exc))
        return 1
    finally:
        node.destroy_node()
        rclpy.shutdown()
        for sig, handler in previous.items():
            signal.signal(sig, handler)
    return 0
