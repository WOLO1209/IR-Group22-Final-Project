"""Fuse time-matched camera detections and laser returns without simulator poses."""
from collections import deque

from geometry_msgs.msg import PointStamped
from hazard_perception.camera_geometry import rotation_from_quaternion
from message_filters import ApproximateTimeSynchronizer, Subscriber
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, LaserScan
from tf2_ros import Buffer, TransformException, TransformListener
from vision_msgs.msg import Detection2DArray
from warehouse_sim.box_geometry import box_surfaces, BoxSightings


def rigid_transform(transform):
    """Return rotation and translation from a TF transform."""
    q = transform.rotation
    p = transform.translation
    return np.array(rotation_from_quaternion(q.x, q.y, q.z, q.w)), np.array([p.x, p.y, p.z])


class BoxLocalisation(Node):
    """Publish observed surfaces and first confirmed sightings in odometry coordinates."""

    def __init__(self):
        super().__init__('box_localisation')
        self.info = None
        self.pending = deque(maxlen=16)
        self.sightings = BoxSightings()
        self.last_now = 0
        self.buffer = Buffer(node=self)
        self.listener = TransformListener(self.buffer, self)
        self.observed = self.create_publisher(PointStamped, '/boxes/observed_surface', 10)
        self.discovered = self.create_publisher(PointStamped, '/boxes/sensor_discoveries', 10)
        self.create_subscription(CameraInfo, '/camera/camera_info', self.set_info,
                                 qos_profile_sensor_data)
        detections = Subscriber(self, Detection2DArray, '/boxes/detections')
        scans = Subscriber(self, LaserScan, '/scan', qos_profile=qos_profile_sensor_data)
        self.sync = ApproximateTimeSynchronizer([detections, scans], queue_size=12, slop=0.06)
        self.sync.registerCallback(self.enqueue)
        self.create_timer(0.05, self.drain)

    def set_info(self, info):
        """Accept the simulated raw, undistorted body-frame RGB camera calibration."""
        self.info = info if (info.header.frame_id == 'camera_link' and
                             info.width > 0 and info.height > 0 and not any(info.d) and
                             info.k[0] > 0 and info.k[4] > 0) else None

    def enqueue(self, detections, scan):
        """Retain a bounded number of pairs while timestamped TF arrives."""
        if self.info is not None and detections.header.frame_id == self.info.header.frame_id:
            self.pending.append((detections, scan, self.info))

    def drain(self):
        """Process observations in order and expire pairs after one simulation second."""
        now = self.get_clock().now().nanoseconds
        if now < self.last_now:
            self.pending.clear()
            self.sightings = BoxSightings()
        self.last_now = now
        while self.pending:
            detections, scan, info = self.pending[0]
            scan_t = Time.from_msg(scan.header.stamp)
            image_t = Time.from_msg(detections.header.stamp)
            if (min(scan_t.nanoseconds, image_t.nanoseconds) <= 0 or
                    abs(now - scan_t.nanoseconds) > 1_000_000_000):
                self.pending.popleft()
                continue
            try:
                positions = self.locate(detections, scan, info, scan_t, image_t)
            except TransformException:
                return
            except ValueError as exc:
                self.get_logger().warn(f'Invalid sensor geometry: {exc}', throttle_duration_sec=5.)
                self.pending.popleft()
                continue
            self.pending.popleft()
            for point in positions:
                self.publish_point(self.observed, point, scan.header.stamp)
            for point in self.sightings.update(scan_t.nanoseconds * 1e-9, positions):
                self.publish_point(self.discovered, point, scan.header.stamp)

    def locate(self, detections, scan, info, scan_t, image_t):
        """Project measured laser points into the camera at image exposure time."""
        if (not detections.detections or not scan.header.frame_id or
                not np.isfinite([scan.angle_min, scan.angle_increment]).all() or
                scan.angle_increment == 0 or not 0 <= scan.range_min < scan.range_max):
            return []
        laser = self.buffer.lookup_transform('odom', scan.header.frame_id, scan_t)
        camera = self.buffer.lookup_transform('odom', info.header.frame_id, image_t)
        laser_r, laser_p = rigid_transform(laser.transform)
        cam_r, cam_p = rigid_transform(camera.transform)
        ranges = np.asarray(scan.ranges)
        angles = scan.angle_min + np.arange(len(ranges)) * scan.angle_increment
        valid = np.isfinite(ranges) & (ranges >= scan.range_min) & (ranges <= scan.range_max)
        r, a = ranges[valid], angles[valid]
        xyz = np.column_stack((r * np.cos(a), r * np.sin(a), np.zeros(len(r))))
        odom = xyz @ laser_r.T + laser_p
        body = (odom - cam_p) @ cam_r
        boxes = [d.bbox for d in detections.detections
                 if any(h.hypothesis.class_id == 'box' for h in d.results)]
        rectangles = [(b.center.position.x, b.center.position.y, b.size_x, b.size_y)
                      for b in boxes]
        k = info.k
        surfaces = box_surfaces(xyz, body, (k[0], k[4], k[2], k[5]), rectangles)
        return [tuple(p @ laser_r.T + laser_p) for p in surfaces]

    @staticmethod
    def publish_point(publisher, xyz, stamp):
        """Publish a surface sample with its laser acquisition stamp."""
        msg = PointStamped()
        msg.header.frame_id = 'odom'
        msg.header.stamp = stamp
        msg.point.x, msg.point.y, msg.point.z = map(float, xyz)
        publisher.publish(msg)


def main(args=None):
    """Start the sensor-only RGB and LiDAR localisation node."""
    rclpy.init(args=args)
    node = BoxLocalisation()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()
