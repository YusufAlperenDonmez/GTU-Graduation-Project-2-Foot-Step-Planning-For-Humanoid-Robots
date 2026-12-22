"""Finite 2D stance graph and interchangeable footstep searches."""

from dataclasses import dataclass, fields, replace
from enum import Enum
from functools import cache, cached_property, lru_cache
import heapq
from itertools import count, product
from math import ceil, cos, hypot, isfinite, pi, radians, sin
from time import perf_counter

from obstacle_heuristics import OBSTACLE_HEURISTICS, ObstaclePenalty
from world import Box, EPSILON


GRID = 0.10
SWEEP_INTERVAL = 0.05
HEADINGS = 12
ANGLE = 2 * pi / HEADINGS
GOAL_RADIUS = 0.16
GOAL_YAW = ANGLE / 2 + EPSILON
STEP_COST = 0.065


@dataclass(frozen=True, slots=True)
class Robot:
    foot_length: float = 0.16
    foot_width: float = 0.10
    forward: float = 0.35
    backward: float = 0.15
    min_width: float = 0.14
    max_width: float = 0.29
    max_turn: float = 30.0
    body_length: float = 0.24
    body_width: float = 0.34
    clearance: float = 0.01

    def __post_init__(self):
        if not all(isfinite(getattr(self, f.name)) for f in fields(self)):
            raise ValueError("Robot values must be finite")
        if min(self.foot_length, self.foot_width, self.body_length, self.body_width,
               self.forward, self.min_width) <= 0:
            raise ValueError("Dimensions, forward reach and minimum width must be positive")
        if min(self.backward, self.clearance) < 0 or self.max_width < self.min_width:
            raise ValueError("Invalid backward reach, clearance or width range")
        if not 0 <= self.max_turn <= 90:
            raise ValueError("Max turn must be between 0° and 90°")


STANDARD_ROBOT = Robot()
ROBOT_PROFILES = {
    "Standard": STANDARD_ROBOT,
    "Wide torso / short reach": replace(
        STANDARD_ROBOT, body_width=0.52, body_length=0.49, forward=0.20, backward=0.10,
    ),
    "Slim torso / long reach": replace(
        STANDARD_ROBOT, body_width=0.22, body_length=0.26, forward=0.65, backward=0.23,
        foot_length=0.14, foot_width=0.09,
    ),
    "Large feet": replace(
        STANDARD_ROBOT, body_width=0.30, forward=0.40, min_width=0.18,
        foot_length=0.27, foot_width=0.16,
    ),
}


@dataclass(frozen=True, slots=True)
class Foot:
    i: int
    j: int
    heading: int

    @property
    def x(self):
        return self.i * GRID

    @property
    def y(self):
        return self.j * GRID

    @property
    def yaw(self):
        return self.heading * ANGLE


@dataclass(frozen=True, slots=True)
class Stance:
    left: Foot
    right: Foot
    support_left: bool

    @property
    def support(self):
        return self.left if self.support_left else self.right


def angle_delta(a, b):
    return (b - a + pi) % (2 * pi) - pi


def stance_pose(stance):
    left, right = stance.left, stance.right
    return ((left.i + right.i) * GRID / 2, (left.j + right.j) * GRID / 2,
            left.yaw + angle_delta(left.yaw, right.yaw) / 2)


@cache
def heading_axes(heading):
    return cos(heading * ANGLE), sin(heading * ANGLE)


def step_coordinates(dx, dy, heading):
    c, s = heading_axes(heading)
    return dx * c + dy * s, dy * c - dx * s


class FootstepGraph:
    def __init__(self, world, robot, goal):
        self.world = world
        self.robot = robot
        self.goal = goal
        self.stones = tuple(obj.box for obj in world.objects if obj.kind == "stone")
        self.obstacles = tuple(obj.box for obj in world.objects if obj.kind != "stone")
        self.walls = tuple(obj.box for obj in world.objects if obj.kind == "wall")
        self.max_angle = radians(robot.max_turn)
        self.sweep_radius = hypot(robot.body_length / 2 + robot.clearance,
                                  robot.body_width / 2 + robot.clearance)
        self.landing_valid = lru_cache(maxsize=32768)(self.landing_valid)
        self.stance_valid = lru_cache(maxsize=65536)(self.stance_valid)

    @cached_property
    def offsets(self):
        return self.build_stone_offsets() if self.world.gaps else self.build_offsets()

    def stride_bound(self, starts):
        if self.world.gaps:
            # Each foot is within this distance of the retained foot.
            robot = self.robot
            return max(GRID, hypot(max(robot.forward, robot.backward), robot.max_width))
        # Reverse each incoming offset around the foot that stays in place.
        incoming = {(heading, side): [(0, 0)] for heading, side in self.offsets}
        for (heading, side), moves in self.offsets.items():
            for i, j, next_heading in moves:
                incoming[next_heading, -side].append((-i, -j))
        for stance in starts:
            base = stance.support
            other = stance.right if stance.support_left else stance.left
            side = -1 if stance.support_left else 1
            incoming[base.heading, side].append((other.i - base.i, other.j - base.j))
        max_stride = max((hypot(i - a, j - b) * GRID / 2
                          for key, moves in self.offsets.items()
                          for i, j, _ in moves
                          for a, b in incoming[key]), default=0)
        return max(max_stride, GRID)

    def foot_box(self, foot):
        return Box(foot.x, foot.y, self.robot.foot_length, self.robot.foot_width, foot.yaw)

    def in_bounds(self, x, y, forward, side, yaw):
        c, s = abs(cos(yaw)), abs(sin(yaw))
        dx = c * forward + s * side
        dy = s * forward + c * side
        limit = self.world.size
        return (x - dx >= -EPSILON and y - dy >= -EPSILON
                and x + dx <= limit + EPSILON and y + dy <= limit + EPSILON)

    def landing_valid(self, foot):
        box = self.foot_box(foot)
        if not self.in_bounds(box.x, box.y, box.length / 2, box.width / 2, box.yaw):
            return False
        if self.world.gaps:
            corners = box.corners()
            if not any(
                stone.contains(box.x, box.y) and all(stone.contains(*p) for p in corners)
                for stone in self.stones
            ):
                return False
        return not any(box.overlaps(box2, self.robot.clearance) for box2 in self.obstacles)

    def body_valid(self, x, y, yaw, walls):
        robot = self.robot
        if not self.in_bounds(x, y, robot.body_length / 2 + robot.clearance,
                              robot.body_width / 2 + robot.clearance, yaw):
            return False
        body = Box(x, y, robot.body_length, robot.body_width, yaw)
        return not any(body.overlaps(wall, robot.clearance) for wall in walls)

    def stance_valid(self, left, right):
        if not self.landing_valid(left) or not self.landing_valid(right):
            return False
        if self.foot_box(left).overlaps(self.foot_box(right)):
            return False
        return self.body_valid(*stance_pose(Stance(left, right, True)), self.walls)

    def transition_valid(self, x, y, yaw, nx, ny, nyaw):
        """Check the intervening projected torso poses at regular intervals."""
        radius = self.sweep_radius
        relevant = tuple(
            wall for wall in self.walls
            if abs(wall.x - (x + nx) / 2) <= abs(nx - x) / 2 + radius + (wall.length + wall.width) / 2
            and abs(wall.y - (y + ny) / 2) <= abs(ny - y) / 2 + radius + (wall.length + wall.width) / 2
        )
        delta = angle_delta(yaw, nyaw)
        steps = max(1, ceil(hypot(nx - x, ny - y) / SWEEP_INTERVAL), ceil(abs(delta) / (ANGLE / 3)))
        return all(
            self.body_valid(x + (nx - x) * k / steps, y + (ny - y) * k / steps,
                            yaw + delta * k / steps, relevant)
            for k in range(1, steps)
        )

    def step_in_range(self, i, j, heading, side):
        forward, width = step_coordinates(i * GRID, j * GRID, heading)
        width *= side
        return (-self.robot.backward - EPSILON <= forward <= self.robot.forward + EPSILON
                and self.robot.min_width - EPSILON <= width <= self.robot.max_width + EPSILON)

    def initial(self, x, y, yaw):
        heading = round(yaw / ANGLE) % HEADINGS
        c, s = heading_axes(heading)
        widths = ((self.robot.min_width + self.robot.max_width) / 2,
                  self.robot.min_width, self.robot.max_width)
        for width in widths:
            dx, dy = -s * width / 2, c * width / 2
            left = Foot(round((x + dx) / GRID), round((y + dy) / GRID), heading)
            right = Foot(round((x - dx) / GRID), round((y - dy) / GRID), heading)
            if (self.step_in_range(left.i - right.i, left.j - right.j, heading, 1)
                    and self.stance_valid(left, right)):
                return (Stance(left, right, True), Stance(left, right, False))
        return ()

    def build_stone_offsets(self):
        """Keep every reachable offset so widening a limit preserves stone landings."""
        robot = self.robot
        reach = hypot(max(robot.forward, robot.backward), robot.max_width)
        radius = ceil(min(reach, self.world.size) / GRID)
        choices = tuple(product(range(-radius, radius + 1), repeat=2))
        max_turn = int((self.max_angle + EPSILON) / ANGLE)
        return {
            (heading, side): tuple(
                (i, j, (heading + turn) % HEADINGS)
                for i, j in choices if self.step_in_range(i, j, heading, side)
                for turn in range(-max_turn, max_turn + 1)
            )
            for heading, side in product(range(HEADINGS), (-1, 1))
        }

    def build_offsets(self):
        robot = self.robot
        mid_width = (robot.min_width + robot.max_width) / 2
        outside_width = max(robot.min_width, robot.max_width - GRID / 2)
        moves = [(robot.forward, mid_width, 0), (robot.forward * 0.70, mid_width, 0),
                 (robot.forward * 0.55, mid_width, 0), (-robot.backward, mid_width, 0),
                 (0, mid_width, 0), (robot.forward * 0.70, outside_width, 0)]
        turns = tuple(
            sign * step for step in range(1, HEADINGS // 4 + 1)
            if step * ANGLE <= self.max_angle + EPSILON for sign in (-1, 1)
        )
        moves.extend(product((robot.forward * 0.52, 0.0), (mid_width,), turns))

        offsets = {}
        for heading, side in product(range(HEADINGS), (-1, 1)):
            c, s = heading_axes(heading)
            choices = {}
            for forward, width, yaw in moves:
                i = round((forward * c - width * side * s) / GRID)
                j = round((forward * s + width * side * c) / GRID)
                if not self.step_in_range(i, j, heading, side):
                    # Rounding at either edge can move a primitive outside the configured range.
                    nearby = ((i + di, j + dj) for di, dj in product((-1, 0, 1), repeat=2))
                    valid = [
                        (a, b) for a, b in nearby if self.step_in_range(a, b, heading, side)
                    ]
                    if not valid:
                        continue
                    desired_x = (forward * c - width * side * s) / GRID
                    desired_y = (forward * s + width * side * c) / GRID
                    i, j = min(valid, key=lambda p: (p[0] - desired_x) ** 2 + (p[1] - desired_y) ** 2)
                choices[i, j, (heading + yaw) % HEADINGS] = None
            offsets[heading, side] = tuple(choices)
        return offsets

    def successors(self, stance):
        base = stance.support
        x, y, yaw = stance_pose(stance)
        side = -1 if stance.support_left else 1
        for i, j, heading in self.offsets[base.heading, side]:
            foot = Foot(base.i + i, base.j + j, heading)
            child = (
                Stance(base, foot, False) if stance.support_left else Stance(foot, base, True)
            )
            if child.left == stance.left and child.right == stance.right:
                # A weight transfer in place lets the opposite foot move next.
                yield child, STEP_COST
            elif self.stance_valid(child.left, child.right):
                nx, ny, nyaw = stance_pose(child)
                if self.transition_valid(x, y, yaw, nx, ny, nyaw):
                    yield child, hypot(x - nx, y - ny) + STEP_COST

    def is_goal(self, stance):
        x, y, yaw = stance_pose(stance)
        gx, gy, gyaw = self.goal
        return hypot(x - gx, y - gy) <= GOAL_RADIUS and abs(angle_delta(yaw, gyaw)) <= GOAL_YAW

    def lower_bound(self, stance, max_stride):
        x, y, _ = stance_pose(stance)
        gx, gy, _ = self.goal
        distance = max(0.0, hypot(x - gx, y - gy) - GOAL_RADIUS)
        return distance + ceil(distance / max_stride - EPSILON) * STEP_COST


class Status(Enum):
    FOUND = "Plan found"
    NO_PATH = "No path"
    LIMIT = "Expansion budget reached"
    INVALID = "Invalid start or goal"
    CANCELLED = "Cancelled"


@dataclass(frozen=True, slots=True)
class Expansion:
    stance: Stance
    discovered: tuple[Stance, ...]


@dataclass(frozen=True, slots=True)
class Plan:
    status: Status
    path: tuple[Stance, ...]
    trace: tuple[Expansion, ...]
    expanded: int
    milliseconds: float
    cost: float | None
    starts: tuple[Stance, ...] = ()


def best_first(graph, starts, heuristic, budget, cancelled, record, started):
    sequence = count()
    costs = {start: 0.0 for start in starts}
    parents = {start: None for start in starts}
    queue = [(heuristic(start), next(sequence), 0.0, start) for start in starts]
    heapq.heapify(queue)
    trace = []
    expanded = 0

    def result(status, path=(), cost=None):
        return Plan(status, path, tuple(trace), expanded, (perf_counter() - started) * 1000, cost, starts if record else ())

    while queue:
        if cancelled():
            return result(Status.CANCELLED)
        _, _, cost, stance = heapq.heappop(queue)
        if cost > costs[stance] + EPSILON:
            continue
        if expanded >= budget:
            return result(Status.LIMIT)
        expanded += 1
        if graph.is_goal(stance):
            if record:
                trace.append(Expansion(stance, ()))
            path = [stance]
            while parents[path[-1]] is not None:
                path.append(parents[path[-1]])
            return result(Status.FOUND, tuple(reversed(path)), cost)
        discovered = []
        for child, edge in graph.successors(stance):
            new_cost = cost + edge
            if new_cost + EPSILON < costs.get(child, float("inf")):
                if record and child not in costs:
                    discovered.append(child)
                costs[child] = new_cost
                parents[child] = stance
                heapq.heappush(queue, (new_cost + heuristic(child), next(sequence), new_cost, child))
        if record:
            trace.append(Expansion(stance, tuple(discovered)))
    return result(Status.NO_PATH)


def astar(graph, starts, budget, cancelled, record, started):
    max_stride = graph.stride_bound(starts)
    return best_first(graph, starts, lambda stance: graph.lower_bound(stance, max_stride),
                      budget, cancelled, record, started)


def dijkstra(graph, starts, budget, cancelled, record, started):
    return best_first(graph, starts, lambda _: 0.0, budget, cancelled, record, started)


def obstacle_aware_astar(variant):
    """A* whose distance estimate also charges for obstacles on the way to the goal."""

    def search(graph, starts, budget, cancelled, record, started):
        max_stride = graph.stride_bound(starts)
        robot = graph.robot
        # One nominal footstep: a full forward stride plus the per-step cost.
        penalty = ObstaclePenalty(variant, graph.obstacles, graph.goal[:2],
                                  step_cost=robot.forward + STEP_COST,
                                  half_width=robot.body_width / 2)

        def heuristic(stance):
            x, y, _ = stance_pose(stance)
            return graph.lower_bound(stance, max_stride) + penalty(x, y)

        return best_first(graph, starts, heuristic, budget, cancelled, record, started)

    return search


PLANNERS = {
    "A*": astar,
    "Dijkstra": dijkstra,
    **{name: obstacle_aware_astar(variant) for name, variant in OBSTACLE_HEURISTICS.items()},
}


def plan(world, robot, start, goal, algorithm="A*", budget=200_000, cancelled=lambda: False,
         record=True):
    started = perf_counter()
    if budget < 1:
        raise ValueError("Expansion budget must be positive")
    if not all(isfinite(value) for value in (*start, *goal)):
        raise ValueError("Start and goal coordinates must be finite")
    graph = FootstepGraph(world, robot, goal)
    starts = graph.initial(*start)
    if not starts or not graph.body_valid(*goal, graph.walls):
        return Plan(Status.INVALID, (), (), 0, (perf_counter() - started) * 1000, None)
    return PLANNERS[algorithm](graph, starts, budget, cancelled, record, started)
