"""Detect tan box models in the RGB camera stream using colour and rectangular regions."""
import cv2
from cv_bridge import CvBridge, CvBridgeError
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from vision_msgs.msg import (
    Detection2D,
    Detection2DArray,
    ObjectHypothesisWithPose,
)
from warehouse_sim.box_regions import box_regions


class BoxDetection(Node):
    def __init__(self):
        super().__init__('box_detection')
        self.bridge = CvBridge()
        self.declare_parameter('min_area_px', 50.0)
        self.declare_parameter('hue_min', 10)
        self.declare_parameter('hue_max', 20)
        self.declare_parameter('saturation_min', 20)
        self.declare_parameter('saturation_max', 55)
        self.declare_parameter('value_min', 35)
        self.declare_parameter('fill_ratio_min', 0.55)

        self.publisher = self.create_publisher(
            Detection2DArray, '/boxes/detections', 10)
        self.subscription = self.create_subscription(
            Image, '/camera/image_raw', self.image_callback, qos_profile_sensor_data)
        self.frame_count = 0
        self.get_logger().info('RGB box detector started')

    def image_callback(self, msg: Image):
        try:
            image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except (CvBridgeError, TypeError, ValueError) as error:
            self.get_logger().error(
                f'RGB frame dropped: cannot convert {msg.encoding!r} '
                f'{msg.width}x{msg.height} image to bgr8 '
                f'({type(error).__name__}: {error})')
            return

        detections = self.detect_boxes(image, msg.header)
        self.publisher.publish(detections)
        self.frame_count += 1
        if detections.detections and self.frame_count % 30 == 0:
            self.get_logger().info(
                f'RGB frame contains {len(detections.detections)} box candidate(s)')

    def detect_boxes(self, image, header):
        output = Detection2DArray()
        output.header = header
        if image is None or image.size == 0:
            return output

        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        lower = np.array([
            int(self.get_parameter('hue_min').value),
            int(self.get_parameter('saturation_min').value),
            int(self.get_parameter('value_min').value),
        ], dtype=np.uint8)
        upper = np.array([
            int(self.get_parameter('hue_max').value),
            int(self.get_parameter('saturation_max').value), 255,
        ], dtype=np.uint8)
        mask = cv2.inRange(hsv, lower, upper)
        min_area = float(self.get_parameter('min_area_px').value)
        min_fill = float(self.get_parameter('fill_ratio_min').value)
        for x, y, width, height, fill_ratio in box_regions(mask > 0, min_area, min_fill):
            detection = Detection2D()
            detection.header = header
            detection.id = 'box'
            detection.bbox.center.position.x = x + width / 2.0
            detection.bbox.center.position.y = y + height / 2.0
            detection.bbox.center.theta = 0.0
            detection.bbox.size_x = float(width)
            detection.bbox.size_y = float(height)
            hypothesis = ObjectHypothesisWithPose()
            hypothesis.hypothesis.class_id = 'box'
            hypothesis.hypothesis.score = min(1.0, max(0.0, fill_ratio))
            detection.results.append(hypothesis)
            output.detections.append(detection)
        return output


def main(args=None):
    rclpy.init(args=args)
    node = BoxDetection()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
