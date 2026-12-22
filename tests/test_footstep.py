from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from xml.etree import ElementTree as ET

from footstep import FootstepGraph, PLANNERS, ROBOT_PROFILES, Robot, Status, plan
from world import Box, Terrain, presets, write_sdf


class PlanningTests(TestCase):
    def setUp(self):
        (self.stones, self.narrow, self.sparse, self.dead_end, self.maze,
         self.original, self.clutter) = presets()
        self.robot = Robot()

    def solve(self, world, robot=None, algorithm="A*", budget=120_000, record=False):
        return plan(world, robot or self.robot, world.start, world.goal,
                    algorithm, budget=budget, record=record)

    def assert_valid_plan(self, world, result):
        graph = FootstepGraph(world, self.robot, world.goal)
        self.assertIs(result.status, Status.FOUND)
        self.assertIn(result.path[0], graph.initial(*world.start))
        self.assertTrue(graph.is_goal(result.path[-1]))
        cost = 0
        for previous, following in zip(result.path, result.path[1:]):
            self.assertNotEqual(previous.support_left, following.support_left)
            edges = dict(graph.successors(previous))
            self.assertIn(following, edges)
            cost += edges[following]
        self.assertAlmostEqual(result.cost, cost)

    def test_presets_return_valid_optimal_plans(self):
        # The 10 x 10 m maze exceeds Dijkstra's default budget; it has its own test.
        for world in (self.stones, self.narrow, self.sparse, self.dead_end, self.original):
            with self.subTest(world=world.key):
                results = [self.solve(world, algorithm=algorithm) for algorithm in PLANNERS]
                for result in results:
                    self.assert_valid_plan(world, result)
                self.assertAlmostEqual(results[0].cost, results[1].cost)

    def test_missing_stone_and_short_steps_report_no_path(self):
        broken = self.stones.without_object_at(1.39, 1.72)
        for world, robot in ((broken, self.robot), (self.stones, replace(self.robot, forward=0.20))):
            for algorithm in PLANNERS:
                with self.subTest(world=world, algorithm=algorithm):
                    result = self.solve(world, robot, algorithm)
                    self.assertIs(result.status, Status.NO_PATH)
                    self.assertEqual(result.path, ())
                    self.assertIsNone(result.cost)

    def test_stones_keep_reachable_landings_when_limits_increase(self):
        defaults = FootstepGraph(self.stones, self.robot, self.stones.goal)
        for robot in (replace(self.robot, forward=0.70), replace(self.robot, max_width=0.45)):
            with self.subTest(robot=robot):
                wider = FootstepGraph(self.stones, robot, self.stones.goal)
                for key, offsets in defaults.offsets.items():
                    self.assertTrue(set(offsets).issubset(wider.offsets[key]))
                result = self.solve(self.stones, robot)
                self.assertIs(result.status, Status.FOUND)

    def test_stones_allow_a_longer_foot_that_still_fits(self):
        result = self.solve(self.stones, replace(self.robot, foot_length=0.18))
        self.assertIs(result.status, Status.FOUND)

    def test_body_dimensions_block_passage(self):
        wide = replace(self.robot, body_length=0.49, body_width=0.52)
        self.assertIs(self.solve(self.narrow).status, Status.FOUND)
        self.assertIs(self.solve(self.narrow, wide).status, Status.NO_PATH)

    def test_robot_profiles_distinguish_passage_and_foothold_constraints(self):
        expected = {
            "Standard": (Status.FOUND, Status.FOUND),
            "Wide torso / short reach": (Status.NO_PATH, Status.NO_PATH),
            "Slim torso / long reach": (Status.FOUND, Status.FOUND),
            "Large feet": (Status.NO_PATH, Status.FOUND),
        }
        for name, statuses in expected.items():
            for world, status in zip((self.stones, self.narrow), statuses):
                with self.subTest(profile=name, map=world.key):
                    result = self.solve(world, ROBOT_PROFILES[name])
                    self.assertIs(result.status, status)
        for world in (self.stones, self.narrow):
            standard = self.solve(world, ROBOT_PROFILES["Standard"])
            slim = self.solve(world, ROBOT_PROFILES["Slim torso / long reach"])
            self.assertLess(len(slim.path), len(standard.path))

    def test_cluttered_comparison_uses_different_foot_positions_at_equal_cost(self):
        astar = self.solve(self.clutter)
        dijkstra = self.solve(self.clutter, algorithm="Dijkstra")
        self.assertIs(astar.status, Status.FOUND)
        self.assertIs(dijkstra.status, Status.FOUND)
        self.assertAlmostEqual(astar.cost, dijkstra.cost)

        astar_landings = {(step.support.i, step.support.j) for step in astar.path[1:]}
        dijkstra_landings = {(step.support.i, step.support.j) for step in dijkstra.path[1:]}
        self.assertEqual(len(astar_landings - dijkstra_landings), 3)
        self.assertEqual(len(dijkstra_landings - astar_landings), 3)

    def test_maze_distinguishes_equal_expansion_budgets(self):
        astar = self.solve(self.maze, budget=26_000, record=True)
        dijkstra = self.solve(self.maze, algorithm="Dijkstra", budget=26_000, record=True)
        self.assertIs(astar.status, Status.FOUND)
        self.assertIs(dijkstra.status, Status.LIMIT)
        self.assertEqual(dijkstra.expanded, 26_000)
        self.assertEqual(dijkstra.path, ())
        self.assertEqual(len(astar.trace), astar.expanded)
        self.assertEqual(len(dijkstra.trace), dijkstra.expanded)
    def test_maze_rewards_obstacle_penalties_under_equal_budgets(self):
        budget = 26_000
        results = {
            algorithm: self.solve(self.maze, algorithm=algorithm, budget=budget, record=True)
            for algorithm in ("A*", "Dijkstra", "A* + count + thickness")
        }
        for algorithm in ("A*", "Dijkstra"):
            self.assertIs(results[algorithm].status, Status.LIMIT)
            self.assertEqual(results[algorithm].expanded, budget)
            self.assertEqual(results[algorithm].path, ())
        guided = results["A* + count + thickness"]
        self.assert_valid_plan(self.maze, guided)
        for result in results.values():
            self.assertEqual(len(result.trace), result.expanded)
        optimal = self.solve(self.maze)
        self.assert_valid_plan(self.maze, optimal)
        self.assertLessEqual(optimal.cost, guided.cost)

    def test_invalid_input_and_cancellation_are_distinct(self):
        invalid = replace(self.narrow, start=(-1, 0, 0))
        self.assertIs(self.solve(invalid).status, Status.INVALID)
        result = plan(self.narrow, self.robot, self.narrow.start, self.narrow.goal,
                      cancelled=lambda: True)
        self.assertIs(result.status, Status.CANCELLED)
        self.assertEqual(result.expanded, 0)


class WorldExportTests(TestCase):
    def test_edited_world_exports_collision_and_visual_geometry(self):
        world = presets()[0]
        wall = Terrain("wall", Box(0.2, 0.3, 0.25, 0.10, 0.31))
        edited = world.with_object(wall)
        self.assertEqual(edited.without_object_at(0.2, 0.3), world)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "edited.sdf"
            write_sdf(edited, path)
            root = ET.parse(path)
        scene = root.find("world")
        self.assertEqual(scene.get("name"), world.key)
        self.assertIsNone(scene.find("model[@name='gap_background']/link/collision"))
        exported = scene.find(f"model[@name='wall_{len(world.objects)}']")
        self.assertEqual(exported.findtext("pose").split()[:2], ["0.2", "0.3"])
        self.assertEqual(float(exported.findtext("pose").split()[-1]), wall.box.yaw)
        link = exported.find("link")
        size = "0.25 0.1 0.3"
        self.assertEqual(link.findtext("collision/geometry/box/size"), size)
        self.assertEqual(link.findtext("visual/geometry/box/size"), size)
