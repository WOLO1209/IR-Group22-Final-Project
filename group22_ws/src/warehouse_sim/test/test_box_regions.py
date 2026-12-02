"""Regress the rack and aisle box merger observed in the Warehouse A camera."""
from pathlib import Path

import numpy as np
from warehouse_sim.box_regions import box_regions


def test_distant_box_and_border():
    """Retain a small, solid candidate touching the image edge."""
    mask = np.zeros((40, 60), dtype=bool)
    mask[:8, :9] = True
    assert list(box_regions(mask, 50, 0.55)) == [(0, 0, 9, 8, 1.0)]


def test_gap_between_similar_boxes():
    """Preserve a narrow visible gap between two tan faces."""
    mask = np.zeros((30, 50), dtype=bool)
    mask[5:25, 2:22] = True
    mask[5:25, 24:44] = True
    assert list(box_regions(mask, 50, 0.55)) == [
        (2, 5, 20, 20, 1.0), (24, 5, 20, 20, 1.0)]


# The recorded frame shows buffer's historical box (diffuse 0.72 0.55 0.35), which
# renders at about HSV (18, 75, 85), like the rack cartons. The current model renders
# at about (15, 36, 85) and the default profile (saturation <= 55) excludes both
# cartons and this legacy box, so the frame is checked with its own historical profile.
HISTORICAL_PROFILE = {'hue_min': 5, 'hue_max': 22, 'saturation_min': 35,
                      'saturation_max': 255, 'value_min': 35}


def test_recorded_rgb_aisle_frame():
    """Detect the visible centre box independently of the flanking racks."""
    import cv2
    import pytest
    from ros_stand_ins import any_stand_ins_installed

    if any_stand_ins_installed():
        pytest.skip('requires generated ROS messages for the detector callback')
    import rclpy
    from rclpy.parameter import Parameter
    from std_msgs.msg import Header
    from warehouse_sim.box_detection import BoxDetection

    frame = cv2.imread(str(Path(__file__).parent / 'data' / 'aisle_box_rgb.png'))
    assert frame is not None
    rclpy.init(domain_id=78)
    try:
        detector = BoxDetection()
        try:
            results = detector.set_parameters(
                [Parameter(k, value=v) for k, v in HISTORICAL_PROFILE.items()])
            assert all(r.successful for r in results)
            result = detector.detect_boxes(frame, Header())
        finally:
            detector.destroy_node()
    finally:
        rclpy.try_shutdown()
    boxes = [d.bbox for d in result.detections]
    assert all(b.size_x < frame.shape[1] for b in boxes)
    assert any(abs(b.center.position.x - 334) < 6 and abs(b.center.position.y - 206) < 6
               and abs(b.size_x - 212) < 10 and abs(b.size_y - 159) < 10 for b in boxes)
