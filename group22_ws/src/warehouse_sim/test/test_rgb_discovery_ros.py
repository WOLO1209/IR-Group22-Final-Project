"""Test the RGB-to-discovery topic chain with real ROS messages in an isolated domain."""
import time
from unittest.mock import MagicMock

import numpy as np
import pytest
from ros_stand_ins import any_stand_ins_installed


@pytest.mark.skipif(any_stand_ins_installed(), reason='requires a built ROS workspace')
def test_sensor_discovery_without_spawner(monkeypatch):
    """Publish an image and scan and receive a confirmed point without scenario topics."""
    from cv_bridge import CvBridge
    from geometry_msgs.msg import PointStamped, TransformStamped
    import rclpy
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import CameraInfo, Image, LaserScan
    from tf2_ros import StaticTransformBroadcaster
    from warehouse_sim.box_detection import BoxDetection
    from warehouse_sim.box_localisation import BoxLocalisation

    monkeypatch.setenv('ROS_AUTOMATIC_DISCOVERY_RANGE', 'LOCALHOST')
    rclpy.init(domain_id=78)
    executor = SingleThreadedExecutor()
    nodes = []
    try:
        harness = rclpy.create_node('rgb_test_harness')
        nodes.append(harness)
        nodes.append(BoxDetection())
        nodes.append(BoxLocalisation())
        for node in nodes:
            executor.add_node(node)
        broadcaster = StaticTransformBroadcaster(harness)
        for child in ('lidar_link', 'camera_link'):
            tf = TransformStamped()
            tf.header.stamp = harness.get_clock().now().to_msg()
            tf.header.frame_id = 'odom'
            tf.child_frame_id = child
            tf.transform.rotation.w = 1.
            broadcaster.sendTransform(tf)
        info_pub = harness.create_publisher(CameraInfo, '/camera/camera_info',
                                            qos_profile_sensor_data)
        image_pub = harness.create_publisher(Image, '/camera/image_raw', qos_profile_sensor_data)
        scan_pub = harness.create_publisher(LaserScan, '/scan', qos_profile_sensor_data)
        received = []
        harness.create_subscription(PointStamped, '/boxes/sensor_discoveries', received.append, 10)
        info = CameraInfo()
        info.header.frame_id = 'camera_link'
        info.width, info.height = 120, 80
        info.k = [100., 0., 60., 0., 100., 40., 0., 0., 1.]
        scene = np.zeros((80, 120, 3), dtype=np.uint8)
        # Current box model face as rendered live in Warehouse A (BGR; HSV 15, 36, 85),
        # detected with the detector's default colour profile.
        scene[30:50, 49:72] = (73, 79, 85)
        image = CvBridge().cv2_to_imgmsg(scene, encoding='bgr8')
        image.header.frame_id = 'camera_link'
        scan = LaserScan()
        scan.header.frame_id = 'lidar_link'
        scan.range_min, scan.range_max = 0.05, 8.
        scan.angle_min, scan.angle_increment = -0.15, 0.01
        scan.angle_max = 0.15
        scan.ranges = [2.] * 31
        deadline = time.monotonic() + 10
        last_send = 0.
        while not received and time.monotonic() < deadline:
            if time.monotonic() - last_send >= 0.1:
                stamp = harness.get_clock().now().to_msg()
                info.header.stamp = image.header.stamp = scan.header.stamp = stamp
                info_pub.publish(info)
                image_pub.publish(image)
                scan_pub.publish(scan)
                last_send = time.monotonic()
            executor.spin_once(timeout_sec=0.02)
        assert received, 'No sensor discovery from RGB, calibration, TF and laser scan'
        assert received[0].header.frame_id == 'odom'
        assert abs(received[0].point.x - 2.) < 0.02
    finally:
        executor.shutdown()
        for node in nodes:
            node.destroy_node()
        rclpy.try_shutdown()


@pytest.mark.skipif(any_stand_ins_installed(), reason='requires a built ROS workspace')
def test_box_spawner_uses_its_own_publisher():
    """A box event cannot overwrite the fire pose array."""
    from warehouse_sim.hazard_spawner import HazardSpawner

    spawner = MagicMock()
    HazardSpawner._publish_box_hazards(spawner)
    spawner._pose_array.assert_called_once_with(
        spawner.box_hazards, spawner.get_clock().now().to_msg())
    spawner.box_publisher.publish.assert_called_once_with(spawner._pose_array.return_value)
    spawner.hazard_publisher.publish.assert_not_called()
