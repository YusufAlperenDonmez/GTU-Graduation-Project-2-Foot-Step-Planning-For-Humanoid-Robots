"""Obstacle penalties added to the A* distance estimate.

Each variant casts rays from a stance center toward the goal and adds a cost
for the obstacles they cross:

* crossing count: one nominal footstep of cost for each obstacle crossed;
* obstacle thickness: the length of ray inside each obstacle;
* both of the above;
* corridor: both terms over three rays (center, left edge and right edge of a
  band as wide as the robot). An obstacle hit by several of the rays counts
  once, with its thickest chord.

The penalties can overestimate the remaining cost, so these searches are not
guaranteed to return the optimal plan. They trade optimality for fewer
expansions around obstacles.
"""

from dataclasses import dataclass

from obstacle_rays import ObstacleFrame, Segment, corridor_segments


@dataclass(frozen=True, slots=True)
class ObstacleHeuristic:
    count_crossings: bool
    add_thickness: bool
    corridor: bool = False


OBSTACLE_HEURISTICS = {
    "A* + obstacle count": ObstacleHeuristic(count_crossings=True, add_thickness=False),
    "A* + obstacle thickness": ObstacleHeuristic(count_crossings=False, add_thickness=True),
    "A* + count + thickness": ObstacleHeuristic(count_crossings=True, add_thickness=True),
    "A* + robot-width corridor": ObstacleHeuristic(
        count_crossings=True, add_thickness=True, corridor=True,
    ),
}


class ObstaclePenalty:
    """Extra estimated cost from a stance center to the goal, cached per center."""

    def __init__(self, variant, obstacles, goal, step_cost, half_width):
        self.variant = variant
        self.frames = tuple(ObstacleFrame.of(box) for box in obstacles)
        self.goal = goal
        self.step_cost = step_cost
        self.half_width = half_width if variant.corridor else 0.0
        self.cache = {}

    def __call__(self, x, y):
        key = (round(x, 6), round(y, 6))
        value = self.cache.get(key)
        if value is None:
            value = self.cache[key] = self.compute(x, y)
        return value

    def crossings(self, x, y):
        """Thickest chord of every obstacle that any ray crosses, by obstacle index."""
        if self.half_width:
            segments = corridor_segments((x, y), self.goal, self.half_width)
        else:
            segments = (Segment(x, y, *self.goal),)
        chords = {}
        for segment in segments:
            for index, frame in enumerate(self.frames):
                length = frame.chord(segment)
                if length > chords.get(index, 0.0):
                    chords[index] = length
        return chords

    def compute(self, x, y):
        chords = self.crossings(x, y)
        penalty = 0.0
        if self.variant.count_crossings:
            penalty += len(chords) * self.step_cost
        if self.variant.add_thickness:
            penalty += sum(chords.values())
        return penalty
