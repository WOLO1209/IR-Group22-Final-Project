from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from ros_stand_ins import any_stand_ins_installed

if any_stand_ins_installed():
    pytest.skip('requires a built and sourced ROS 2 workspace', allow_module_level=True)

from std_msgs.msg import Header  # noqa: E402
from warehouse_sim.box_detection import BoxDetection  # noqa: E402


class RecordingPublisher:

    def __init__(self):
        self.published = []

    def publish(self, message):
        self.published.append(message)


class RecordingLogger:

    def __init__(self):
        self.records = []

    def info(self, message, **kwargs):
        self.records.append(('info', message))

    def error(self, message, **kwargs):
        self.records.append(('error', message))


class DetectorHarness:
    """Run the real detector methods without constructing an rclpy Node."""

    detect_boxes = BoxDetection.detect_boxes
    image_callback = BoxDetection.image_callback

    def __init__(self, bridge=None, **overrides):
        self.parameters = {
            'min_area_px': 50.0,
            'hue_min': 10,
            'hue_max': 20,
            'saturation_min': 20,
            'saturation_max': 55,
            'value_min': 35,
            'fill_ratio_min': 0.55,
        }
        self.parameters.update(overrides)
        self.bridge = bridge
        self.publisher = RecordingPublisher()
        self.logger = RecordingLogger()
        self.frame_count = 0

    def get_parameter(self, name):
        return SimpleNamespace(value=self.parameters[name])

    def get_logger(self):
        return self.logger


def _header():
    header = Header()
    header.frame_id = 'camera_link'
    return header


def _bgr_from_hsv(hue, saturation, value):
    hsv = np.array([[[hue, saturation, value]]], dtype=np.uint8)
    return tuple(int(channel) for channel in
                 cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0])


def _image_with_rectangle(hsv=(15, 40, 150), bounds=(40, 30, 70, 60)):
    image = np.full((100, 120, 3), _bgr_from_hsv(0, 0, 70), dtype=np.uint8)
    x0, y0, x1, y1 = bounds
    cv2.rectangle(image, (x0, y0), (x1, y1), _bgr_from_hsv(*hsv), thickness=-1)
    return image


def test_detects_tan_box_and_populates_pose2d_center_fields():
    detector = DetectorHarness()
    header = _header()

    detections = detector.detect_boxes(_image_with_rectangle(), header)

    assert detections.header.frame_id == 'camera_link'
    assert len(detections.detections) == 1
    detection = detections.detections[0]
    assert detection.id == 'box'
    assert detection.bbox.center.position.x == pytest.approx(55.5)
    assert detection.bbox.center.position.y == pytest.approx(45.5)
    assert detection.bbox.size_x == 31.0
    assert detection.bbox.size_y == 31.0
    assert detection.results[0].hypothesis.class_id == 'box'
    assert 0.55 <= detection.results[0].hypothesis.score <= 1.0


@pytest.mark.parametrize('hsv', [
    (30, 40, 150),  # hue outside the spawned-box band
    (15, 10, 150),  # saturation below the spawned-box band
    (15, 40, 20),   # value below the detector's minimum
])
def test_rejects_regions_outside_box_colour_thresholds(hsv):
    detector = DetectorHarness()

    detections = detector.detect_boxes(_image_with_rectangle(hsv=hsv), _header())

    assert detections.detections == []


def test_rejects_regions_below_minimum_area():
    # The rectangle's contour area is 900 px², so the cutoff must be above it.
    detector = DetectorHarness(min_area_px=1000.0)

    detections = detector.detect_boxes(_image_with_rectangle(), _header())

    assert detections.detections == []


def test_rejects_thin_regions_even_when_their_area_is_large_enough():
    detector = DetectorHarness()
    image = _image_with_rectangle(bounds=(10, 40, 100, 44))

    detections = detector.detect_boxes(image, _header())

    assert detections.detections == []


def test_image_callback_converts_bgr8_publishes_and_logs_candidates():
    class Bridge:

        def __init__(self):
            self.encodings = []

        def imgmsg_to_cv2(self, message, desired_encoding):
            self.encodings.append(desired_encoding)
            return _image_with_rectangle()

    bridge = Bridge()
    detector = DetectorHarness(bridge=bridge)
    detector.frame_count = 29
    message = SimpleNamespace(
        encoding='rgb8', width=120, height=100, header=_header())

    detector.image_callback(message)

    assert bridge.encodings == ['bgr8']
    assert detector.frame_count == 30
    assert len(detector.publisher.published) == 1
    assert len(detector.publisher.published[0].detections) == 1
    assert detector.logger.records == [('info', 'RGB frame contains 1 box candidate(s)')]
