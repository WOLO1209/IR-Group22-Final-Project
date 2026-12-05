import math
from types import SimpleNamespace

import pytest
from ros_stand_ins import any_stand_ins_installed

if any_stand_ins_installed():
    pytest.skip('requires a built and sourced ROS 2 workspace', allow_module_level=True)

from warehouse_sim.box_discovery import (  # noqa: E402
    BoxDiscovery,
    matched_box_indices,
)


FX = 100.0
CX = 50.0


class FakePublisher:

    def __init__(self):
        self.published = []

    def publish(self, message):
        self.published.append(message.data)


class RecordingLogger:

    def __init__(self):
        self.records = []

    def info(self, message, **kwargs):
        self.records.append(('info', message))


class DiscoveryHarness:
    """Run the real discovery callback without initializing a ROS node."""

    detections_callback = BoxDiscovery._detections_callback

    def __init__(self, boxes, odom, camera_info, odom_origin=(0.0, 0.0, 0.0)):
        self._boxes = list(boxes)
        self._odom = odom
        self._camera_info = camera_info
        self._odom_origin = odom_origin
        self._reported = set()
        self.publisher = FakePublisher()
        self.logger = RecordingLogger()

    def get_logger(self):
        return self.logger


def _pose(x=0.0, y=0.0, yaw=0.0):
    return SimpleNamespace(
        position=SimpleNamespace(x=x, y=y),
        orientation=SimpleNamespace(
            x=0.0, y=0.0, z=math.sin(yaw / 2.0), w=math.cos(yaw / 2.0)),
    )


def _camera_info(fx=FX, cx=CX, matrix_length=9):
    matrix = [fx, 0.0, cx, 0.0, fx, 0.0, 0.0, 0.0, 1.0][:matrix_length]
    return SimpleNamespace(k=matrix)


def _detection(center_x=CX):
    return SimpleNamespace(
        bbox=SimpleNamespace(center=SimpleNamespace(
            position=SimpleNamespace(x=center_x, y=40.0))))


def _detection_array(center_x=CX):
    return SimpleNamespace(detections=[_detection(center_x)])


def _ahead_box(odom_pose, odom_origin, distance):
    """World position of a box at `distance` along the RGB camera axis."""
    origin_x, origin_y, origin_yaw = odom_origin
    c, s = math.cos(origin_yaw), math.sin(origin_yaw)
    robot_x = origin_x + c * odom_pose.position.x - s * odom_pose.position.y
    robot_y = origin_y + s * odom_pose.position.x + c * odom_pose.position.y
    q = odom_pose.orientation
    odom_yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                          1.0 - 2.0 * (q.y * q.y + q.z * q.z))
    yaw = origin_yaw + odom_yaw
    camera_x = robot_x + 0.185 * math.cos(yaw) - 0.04 * math.sin(yaw)
    camera_y = robot_y + 0.185 * math.sin(yaw) + 0.04 * math.cos(yaw)
    return camera_x + distance * math.cos(yaw), camera_y + distance * math.sin(yaw)


def test_matches_centered_detection_to_box_ahead():
    odom = _pose()
    boxes = [_ahead_box(odom, (0.0, 0.0, 0.0), 3.0)]

    matches = matched_box_indices(_detection_array(), _camera_info(), odom, boxes)

    assert matches == [1]


def test_selects_nearest_box_when_multiple_boxes_share_a_bearing():
    odom = _pose()
    boxes = [
        _ahead_box(odom, (0.0, 0.0, 0.0), 8.0),
        _ahead_box(odom, (0.0, 0.0, 0.0), 2.0),
    ]

    matches = matched_box_indices(_detection_array(), _camera_info(), odom, boxes)

    assert matches == [2]


def test_spawn_translation_and_yaw_are_applied_before_box_matching():
    odom = _pose(x=1.0, yaw=0.2)
    origin = (-4.0, 2.0, math.pi / 2.0)
    boxes = [_ahead_box(odom, origin, 4.0)]

    matches = matched_box_indices(
        _detection_array(), _camera_info(), odom, boxes, odom_origin=origin)

    assert matches == [1]
    assert matched_box_indices(_detection_array(), _camera_info(), odom, boxes) == []


def test_off_centre_detection_matches_box_on_the_same_side():
    odom = _pose()
    center_x = 80.0  # right of image centre means negative-left bearing
    image_bearing = -math.atan2(center_x - CX, FX)
    camera_x, camera_y = _ahead_box(odom, (0.0, 0.0, 0.0), 0.0)
    boxes = [
        (camera_x + 3.0 * math.cos(image_bearing),
         camera_y + 3.0 * math.sin(image_bearing)),
    ]

    matches = matched_box_indices(
        _detection_array(center_x), _camera_info(), odom, boxes)

    assert matches == [1]


@pytest.mark.parametrize('camera_info', [
    SimpleNamespace(k=[]),
    _camera_info(fx=0.0),
    _camera_info(matrix_length=8),
])
def test_invalid_camera_intrinsics_produce_no_matches(camera_info):
    odom = _pose()
    boxes = [_ahead_box(odom, (0.0, 0.0, 0.0), 3.0)]

    assert matched_box_indices(_detection_array(), camera_info, odom, boxes) == []


def test_discovery_publishes_spawn_name_and_reports_it_only_once():
    odom = _pose()
    boxes = [_ahead_box(odom, (0.0, 0.0, 0.0), 3.0)]
    node = DiscoveryHarness(boxes, odom, _camera_info())
    message = _detection_array()

    node.detections_callback(message)
    node.detections_callback(message)

    assert node.publisher.published == ['box_hazard_001']
    assert node.logger.records == [
        ('info', 'Box detected! Removing box hazard: box_hazard_001')]


def test_no_event_is_published_when_detection_does_not_match_a_box():
    odom = _pose()
    node = DiscoveryHarness(
        boxes=[(0.0, 10.0)], odom=odom, camera_info=_camera_info())

    node.detections_callback(_detection_array())

    assert node.publisher.published == []
