from math import pi
from unittest import TestCase

from obstacle_heuristics import ObstacleHeuristic, ObstaclePenalty
from obstacle_rays import ObstacleFrame, Segment, corridor_segments
from world import Box


COUNT = ObstacleHeuristic(count_crossings=True, add_thickness=False)
THICKNESS = ObstacleHeuristic(count_crossings=False, add_thickness=True)
BOTH = ObstacleHeuristic(count_crossings=True, add_thickness=True)
CORRIDOR = ObstacleHeuristic(count_crossings=True, add_thickness=True, corridor=True)


class RayGeometryTests(TestCase):
    def test_chord_is_thickness_along_the_ray(self):
        wall = ObstacleFrame.of(Box(2.0, 0.0, 0.4, 2.0))
        self.assertAlmostEqual(wall.chord(Segment(0, 0, 4, 0)), 0.4)
        self.assertAlmostEqual(wall.chord(Segment(0, 5, 4, 5)), 0.0)
        self.assertAlmostEqual(wall.chord(Segment(0, 0, 2.1, 0)), 0.3)

    def test_chord_respects_box_rotation(self):
        wall = ObstacleFrame.of(Box(2.0, 0.0, 0.4, 2.0, pi / 2))
        # Rotated a quarter turn, the 2 m side now lies along x.
        self.assertAlmostEqual(wall.chord(Segment(0, 0, 4, 0)), 2.0)

    def test_corridor_edges_are_offset_by_half_width(self):
        middle, left, right = corridor_segments((0, 0), (4, 0), 0.2)
        self.assertEqual(middle, Segment(0, 0, 4, 0))
        self.assertAlmostEqual(left.ay, 0.2)
        self.assertAlmostEqual(right.by, -0.2)
        self.assertEqual(corridor_segments((1, 1), (1, 1), 0.2), (Segment(1, 1, 1, 1),))


class ObstaclePenaltyTests(TestCase):
    walls = (Box(1.0, 0.0, 0.2, 1.0), Box(2.0, 0.0, 0.5, 1.0), Box(3.0, 0.3, 0.3, 0.3))

    def penalty(self, variant):
        return ObstaclePenalty(variant, self.walls, (4.0, 0.0), step_cost=0.4, half_width=0.25)

    def test_variants_combine_count_and_thickness(self):
        self.assertAlmostEqual(self.penalty(COUNT)(0, 0), 2 * 0.4)
        self.assertAlmostEqual(self.penalty(THICKNESS)(0, 0), 0.2 + 0.5)
        self.assertAlmostEqual(self.penalty(BOTH)(0, 0), 2 * 0.4 + 0.7)

    def test_corridor_catches_obstacles_beside_the_center_ray(self):
        # The third box only touches the left edge ray at y = 0.25.
        self.assertAlmostEqual(self.penalty(CORRIDOR)(0, 0), 3 * 0.4 + 0.2 + 0.5 + 0.3)

    def test_no_obstacles_means_no_penalty(self):
        self.assertEqual(self.penalty(BOTH)(0, 3), 0.0)
