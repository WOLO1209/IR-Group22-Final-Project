"""Detect tan box models in the RGB camera stream using color and contour shape."""
import cv2
from cv_bridge import CvBridge, CvBridgeError
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from vision_msgs.msg import (
    Detection2D,
    Detection2DArray,
    ObjectHypothesisWithPose,
)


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
            Image, '/camera/image_raw', self.image_callback, 10)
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
        kernel = np.ones((3, 3), dtype=np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(
            mask, cv2.MORPH_CLOSE, np.ones((7, 7), dtype=np.uint8))

        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        min_area = float(self.get_parameter('min_area_px').value)
        min_fill = float(self.get_parameter('fill_ratio_min').value)
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < min_area:
                continue
            x, y, width, height = cv2.boundingRect(contour)
            if width <= 0 or height <= 0:
                continue
            aspect = width / float(height)
            fill_ratio = area / float(width * height)
            # Reject narrow strips and irregular regions; allow perspective distortion.
            if not 0.25 <= aspect <= 4.0 or fill_ratio < min_fill:
                continue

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
