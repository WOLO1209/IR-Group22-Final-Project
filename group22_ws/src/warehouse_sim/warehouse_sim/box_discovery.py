"""Associate RGB box detections with spawned box poses for simulation discovery."""
import math

from geometry_msgs.msg import PoseArray
from nav_msgs.msg import Odometry
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo
from std_msgs.msg import String
from vision_msgs.msg import Detection2DArray


BEARING_TOLERANCE_RAD = 0.18


def matched_box_indices(detections, camera_info, odom_pose, boxes):
    """Return 1-based indices of nearest boxes aligned with detected image boxes."""
    # CameraInfo.k is a NumPy array in rclpy, so test its length, not its truth value.
    if len(camera_info.k) < 9:
        return []
    fx = camera_info.k[0]
    cx = camera_info.k[2]
    if fx <= 0.0:
        return []

    q = odom_pose.orientation
    yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                     1.0 - 2.0 * (q.y * q.y + q.z * q.z))
    # RGB lens pose from warehouse_robot/model.sdf: 0.185 m forward, 0.04 m left.
    camera_x = odom_pose.position.x + 0.185 * math.cos(yaw) - 0.04 * math.sin(yaw)
    camera_y = odom_pose.position.y + 0.185 * math.sin(yaw) + 0.04 * math.cos(yaw)

    matches = []
    for detection in detections.detections:
        center_x = detection.bbox.center.position.x
        # Image-right is robot-right, so negate the pixel bearing to use the
        # same positive-left convention as the world-frame bearing below.
        image_bearing = -math.atan2(center_x - cx, fx)
        candidates = []
        for index, (box_x, box_y) in enumerate(boxes, start=1):
            dx, dy = box_x - camera_x, box_y - camera_y
            box_bearing = math.atan2(dy, dx) - yaw
            difference = math.atan2(
                math.sin(box_bearing - image_bearing),
                math.cos(box_bearing - image_bearing))
            if abs(difference) < BEARING_TOLERANCE_RAD:
                candidates.append((math.hypot(dx, dy), index))
        if candidates:
            matches.append(min(candidates)[1])
    return matches


class BoxDiscovery(Node):
    def __init__(self):
        super().__init__('box_discovery')
        self._boxes = []
        self._odom = None
        self._camera_info = None
        self._reported = set()
        self.publisher = self.create_publisher(String, '/boxes/discovered', 10)
        self.create_subscription(PoseArray, '/boxes/poses', self._boxes_callback, 10)
        self.create_subscription(Odometry, '/odom', self._odom_callback, 10)
        self.create_subscription(
            CameraInfo, '/camera/camera_info', self._camera_info_callback, 10)
        self.create_subscription(
            Detection2DArray, '/boxes/detections', self._detections_callback, 10)
        self.get_logger().info('Box discovery (simulation ground truth) started')

    def _boxes_callback(self, msg: PoseArray):
        self._boxes = [(pose.position.x, pose.position.y) for pose in msg.poses]

    def _odom_callback(self, msg: Odometry):
        self._odom = msg.pose.pose

    def _camera_info_callback(self, msg: CameraInfo):
        self._camera_info = msg

    def _detections_callback(self, msg: Detection2DArray):
        if self._odom is None or self._camera_info is None or not self._boxes:
            return
        for index in matched_box_indices(
                msg, self._camera_info, self._odom, self._boxes):
            name = f'box_hazard_{index:03d}'
            if name in self._reported:
                continue
            self._reported.add(name)
            event = String()
            event.data = name
            self.publisher.publish(event)
            self.get_logger().info(
                f'Box detected! Removing box hazard: {name}')


def main(args=None):
    rclpy.init(args=args)
    node = BoxDiscovery()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
