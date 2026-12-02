"""Exercise RGB/laser association and discovery independently of ROS."""
import math
import unittest

import numpy as np
from warehouse_sim.box_geometry import box_surfaces, BoxSightings, world_box_index


class BoxGeometryTests(unittest.TestCase):
    """Use analytically placed returns in the forward-left-up camera frame."""

    def setUp(self):
        """Build a left-hand object with a camera offset from the laser."""
        self.xyz = np.array([[2.2, y, 0] for y in (0.42, 0.44, 0.46, 0.48, 0.50)])
        self.camera = self.xyz - [0.2, 0.04, -0.08]
        self.k = (100., 100., 60., 40.)
        self.rect = (39., 36., 14., 10.)

    def test_surface_uses_both_image_axes_and_camera_offset(self):
        """Only a return in the rectangle in both dimensions supplies depth."""
        surface, = box_surfaces(self.xyz, self.camera, self.k, [self.rect])
        np.testing.assert_allclose(surface, self.xyz[2])
        for rect in [(81., 36., 14., 10.), (39., 65., 14., 10.)]:
            self.assertEqual(box_surfaces(self.xyz, self.camera, self.k, [rect]), [])

    def test_missing_and_ambiguous_ranges(self):
        """Reject sparse returns, points behind the camera and conflicting depths."""
        self.assertEqual(box_surfaces(self.xyz[:2], self.camera[:2], self.k, [self.rect]), [])
        self.assertEqual(box_surfaces(self.xyz, -self.camera, self.k, [self.rect]), [])
        mixed = self.camera.copy()
        mixed[:2] *= 3
        self.assertEqual(box_surfaces(self.xyz, mixed, self.k, [self.rect]), [])
        self.assertEqual(box_surfaces(self.xyz, self.camera, (0, 1, 2, 3), [self.rect]), [])

    def test_confirmation_and_revisit(self):
        """Require consecutive nearby samples and count each surface neighbourhood once."""
        tracker = BoxSightings()
        p = (1., 2., 0.)
        self.assertEqual(tracker.update(1., [p]), [])
        self.assertEqual(tracker.update(1., [p]), [])
        self.assertEqual(tracker.update(4., [p]), [])
        self.assertEqual(tracker.update(4.1, [p]), [p])
        self.assertEqual(tracker.update(4.2, [p]), [])
        other = (2., 2., 0.)
        self.assertEqual(tracker.update(4.3, [other]), [])
        self.assertEqual(tracker.update(4.4, [other]), [other])

    def test_scoring_world_origin_and_ambiguity(self):
        """Translate and rotate local observations and reject ambiguous simulator IDs."""
        pose = (-4., 1., math.pi / 2)
        boxes = [(2., 0.), (-4., 3.2)]
        self.assertEqual(world_box_index((2., 0.), boxes, pose), 2)
        self.assertIsNone(world_box_index((2., 0.), boxes + [(-3.9, 3.)], pose))
        self.assertIsNone(world_box_index((0., 0.), boxes, pose))
