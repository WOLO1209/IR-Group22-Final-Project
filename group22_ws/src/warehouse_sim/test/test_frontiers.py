"""Regression tests for map-derived frontier goals."""

import math
import unittest

import numpy as np

from warehouse_sim.frontiers import departure_check, GridFrame, select_goal


class FrontierTests(unittest.TestCase):
    """Exercise footprint clearance, reachability and map frame handling."""

    def setUp(self):
        """Create a partially observed ten-centimetre grid."""
        self.frame = GridFrame(-1.0, 2.0, 0.0, 0.10)
        self.grid = np.full((40, 60), 100, dtype=np.int8)
        self.grid[2:-2, 2:40] = 0
        self.grid[2:-2, 40:-2] = -1
        self.robot = self.frame.point(20, 12)

    def test_approach_known_side_and_face_unknown(self):
        """Choose a known-free cell with clearance from the unseen area."""
        goal = select_goal(self.grid, self.frame, self.robot)
        row, col = self.frame.cell(goal.x, goal.y)
        self.assertEqual(row, 20)
        self.assertTrue(34 <= col <= 37)
        self.assertEqual(self.grid[row, col], 0)
        self.assertAlmostEqual(goal.yaw, 0)
        self.assertAlmostEqual(goal.route_m, (col - 12) * 0.10)
        self.assertEqual(goal.boundary_cells, 36)

    def test_disconnected_and_too_narrow(self):
        """A thin opening and a closed wall both disconnect the viewpoint."""
        self.grid[:, 25] = 100
        self.assertIsNone(select_goal(self.grid, self.frame, self.robot))
        self.grid[19:21, 25] = 0
        self.assertIsNone(select_goal(self.grid, self.frame, self.robot))
        self.grid[15:26, 25] = 0
        self.assertIsNotNone(select_goal(self.grid, self.frame, self.robot))

    def test_repeat_and_completed_map(self):
        """Skip recently attempted locations and report a completely known map."""
        first = select_goal(self.grid, self.frame, self.robot)
        other = select_goal(self.grid, self.frame, self.robot, [(first.x, first.y)])
        self.assertGreater(math.hypot(other.x - first.x, other.y - first.y), 0.50)
        self.grid[self.grid == -1] = 0
        self.assertIsNone(select_goal(self.grid, self.frame, self.robot))

    def test_rotated_origin(self):
        """Preserve the physical target cell and rotate the goal heading."""
        rotated = GridFrame(5.0, -4.0, math.pi / 2, 0.10)
        goal = select_goal(self.grid, rotated, rotated.point(20, 12))
        reference = select_goal(self.grid, self.frame, self.robot)
        self.assertEqual(rotated.cell(goal.x, goal.y), self.frame.cell(reference.x, reference.y))
        self.assertAlmostEqual(goal.yaw, math.pi / 2)

    def test_unsafe_start(self):
        """Report an invalid start instead of picking a disconnected replacement."""
        with self.assertRaisesRegex(ValueError, 'footprint'):
            select_goal(self.grid, self.frame, self.frame.point(20, 1))


class DepartureTests(unittest.TestCase):
    """Recovery-only screen of the grid route's initial departure."""

    def setUp(self):
        """Create a 1 m wide east-west corridor with unknown space at both ends."""
        self.frame = GridFrame(-1.0, 2.0, 0.0, 0.10)
        self.grid = np.full((30, 80), 100, dtype=np.int8)
        self.grid[10:20, 6:70] = 0
        self.grid[10:20, 2:6] = -1
        self.grid[10:20, 70:78] = -1
        self.cell = (15, 50)
        self.robot = self.frame.point(*self.cell)

    def test_alternative_departure_and_unchanged_baseline(self):
        """Skip the nearer forward frontier and choose the one behind; baseline unchanged."""
        baseline = select_goal(self.grid, self.frame, self.robot)
        self.assertGreater(baseline.x, self.robot[0])
        self.assertIsNone(baseline.departure)
        self.assertEqual(select_goal(self.grid, self.frame, self.robot, departure_axis=None),
                         baseline)
        goal = select_goal(self.grid, self.frame, self.robot, departure_axis=0.0)
        self.assertLess(goal.x, self.robot[0] - 3.0)
        self.assertAlmostEqual(goal.departure.prefix_m, 0.5)
        self.assertAlmostEqual(goal.departure.displacement_m, 0.5)
        self.assertAlmostEqual(goal.departure.angle_from_reverse_deg, 0.0)
        self.assertLessEqual(goal.departure.max_forward_m, 0.0)
        self.assertGreater(goal.departure.rejected_candidates, 0)
        # Ordinary eligibility is preserved: excluding it leaves no passing approach,
        # because every other rear candidate lies within 0.50 m of it.
        self.assertIsNone(select_goal(self.grid, self.frame, self.robot, [(goal.x, goal.y)],
                                      departure_axis=0.0))

    def test_forward_only_has_no_alternative(self):
        """With only a forward frontier, recovery selects nothing."""
        self.grid[10:20, 2:6] = 100
        self.assertIsNotNone(select_goal(self.grid, self.frame, self.robot))
        self.assertIsNone(select_goal(self.grid, self.frame, self.robot, departure_axis=0.0))
        # The same frontier passes when it lies behind the observed axis.
        self.assertIsNotNone(select_goal(self.grid, self.frame, self.robot,
                                         departure_axis=math.pi))

    def test_misleading_endpoint_behind_a_wall(self):
        """A goal behind the robot whose route first heads forward is rejected."""
        grid = np.full((60, 80), 100, dtype=np.int8)
        grid[2:58, 10:78] = 0
        grid[2:58, 2:10] = -1          # the only frontier, west of the robot
        grid[20:41, 30] = 100          # pocket open to the east only
        grid[20, 30:46] = 100
        grid[40, 30:46] = 100
        robot = self.frame.point(30, 36)
        baseline = select_goal(grid, self.frame, robot)
        self.assertLess(baseline.x, robot[0] - 1.0)   # endpoint lies in the reverse direction
        self.assertIsNone(select_goal(grid, self.frame, robot, departure_axis=0.0))

    def test_rotated_origin(self):
        """Departure is judged in the map frame, including the origin rotation."""
        rotated = GridFrame(5.0, -4.0, math.pi / 2, 0.10)
        reference = select_goal(self.grid, self.frame, self.robot, departure_axis=0.0)
        goal = select_goal(self.grid, rotated, rotated.point(*self.cell),
                           departure_axis=math.pi / 2)
        self.assertEqual(rotated.cell(goal.x, goal.y), self.frame.cell(reference.x, reference.y))
        # The opposite map-frame axis selects the other end of the corridor.
        other = select_goal(self.grid, rotated, rotated.point(*self.cell),
                            departure_axis=-math.pi / 2)
        self.assertGreater(rotated.cell(other.x, other.y)[1], self.cell[1])

    def test_departure_check_bounds(self):
        """Zero displacement, a forward step and a wide angle all fail the screen."""
        resolution = 0.1
        self.assertIsNone(departure_check([(0.0, 0.0), (0.0, 0.0)], 0.0, resolution))
        self.assertIsNone(departure_check([(0.0, 0.0), (0.11, 0.0), (-0.3, 0.0)], 0.0,
                                          resolution))
        self.assertIsNotNone(departure_check([(0.0, 0.0), (0.1, 0.0), (-0.3, 0.0)], 0.0,
                                             resolution))
        for degrees, passes in ((59.0, True), (61.0, False)):
            angle = math.radians(180.0 - degrees)
            path = [(0.0, 0.0), (0.4 * math.cos(angle), 0.4 * math.sin(angle))]
            self.assertEqual(departure_check(path, 0.0, resolution) is not None, passes)
