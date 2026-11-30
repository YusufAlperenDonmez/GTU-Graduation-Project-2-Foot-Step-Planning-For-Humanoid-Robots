"""Finite 2D stance graph and interchangeable footstep searches."""

from dataclasses import dataclass, fields
from enum import Enum
from functools import cache, lru_cache
import heapq
from itertools import count, product
from math import ceil, cos, hypot, isfinite, pi, radians, sin
from time import perf_counter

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
        self.offsets = self.build_offsets()
        # Incoming poses are reversed into the frame of the retained support foot.
        incoming = {(heading, side): [(0, 0)] for heading, side in self.offsets}
        for (heading, side), moves in self.offsets.items():
            for i, j, next_heading in moves:
                incoming[next_heading, -side].append((-i, -j))
        max_stride = max((hypot(i - a, j - b) * GRID / 2
                          for key, moves in self.offsets.items()
                          for i, j, _ in moves
                          for a, b in incoming[key]), default=0)
        self.max_stride = max(max_stride, GRID)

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
        c, s = heading_axes(heading)
        dx, dy = i * GRID, j * GRID
        forward = dx * c + dy * s
        width = (dy * c - dx * s) * side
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
            if self.step_in_range(left.i - right.i, left.j - right.j, heading, 1):
                if self.stance_valid(left, right):
                    for base, other, side in ((left, right, -1), (right, left, 1)):
                        for i, j, _ in self.offsets[base.heading, side]:
                            stride = hypot(i + base.i - other.i, j + base.j - other.j) * GRID / 2
                            self.max_stride = max(self.max_stride, stride)
                    return (Stance(left, right, True), Stance(left, right, False))
        return ()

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

    def lower_bound(self, stance):
        x, y, _ = stance_pose(stance)
        gx, gy, _ = self.goal
        distance = max(0.0, hypot(x - gx, y - gy) - GOAL_RADIUS)
        return distance + ceil(distance / self.max_stride - EPSILON) * STEP_COST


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
    return best_first(graph, starts, graph.lower_bound, budget, cancelled, record, started)


def dijkstra(graph, starts, budget, cancelled, record, started):
    return best_first(graph, starts, lambda _: 0.0, budget, cancelled, record, started)


PLANNERS = {"A*": astar, "Dijkstra": dijkstra}


def plan(world, robot, start, goal, algorithm="A*", budget=120_000, cancelled=lambda: False,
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
