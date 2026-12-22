"""Segment geometry for the obstacle-aware heuristics.

A heuristic ray is a straight segment from a stance center to the goal. The
functions here measure how a ray meets an oriented rectangular obstacle.
"""

from dataclasses import dataclass
from math import cos, hypot, sin

from world import EPSILON


@dataclass(frozen=True, slots=True)
class Segment:
    ax: float
    ay: float
    bx: float
    by: float

    @property
    def length(self):
        return hypot(self.bx - self.ax, self.by - self.ay)


@dataclass(frozen=True, slots=True)
class ObstacleFrame:
    """An obstacle box with its rotation precomputed for repeated ray tests."""

    x: float
    y: float
    cos_yaw: float
    sin_yaw: float
    half_length: float
    half_width: float

    @classmethod
    def of(cls, box):
        return cls(box.x, box.y, cos(box.yaw), sin(box.yaw), box.length / 2, box.width / 2)

    def chord(self, segment):
        """Length of the part of the segment inside the box; 0 when they miss.

        This is the obstacle thickness the ray passes through. Liang-Barsky
        clipping is applied in the box's local frame.
        """
        c, s = self.cos_yaw, self.sin_yaw
        dx, dy = segment.ax - self.x, segment.ay - self.y
        ex, ey = segment.bx - segment.ax, segment.by - segment.ay
        start = (dx * c + dy * s, dy * c - dx * s)
        direction = (ex * c + ey * s, ey * c - ex * s)
        enter, leave = 0.0, 1.0
        for position, velocity, half in zip(start, direction, (self.half_length, self.half_width)):
            if abs(velocity) < EPSILON:
                if abs(position) > half:
                    return 0.0
                continue
            near, far = (-half - position) / velocity, (half - position) / velocity
            if near > far:
                near, far = far, near
            enter, leave = max(enter, near), min(leave, far)
            if enter >= leave:
                return 0.0
        return (leave - enter) * hypot(ex, ey)


def corridor_segments(center, goal, half_width):
    """Center, left-edge and right-edge rays of a band as wide as the robot.

    The edge rays are the center ray shifted sideways by ``half_width``. When
    the center already reaches the goal only the center ray is returned.
    """
    (ax, ay), (bx, by) = center, goal
    middle = Segment(ax, ay, bx, by)
    length = middle.length
    if length < EPSILON or half_width <= 0:
        return (middle,)
    # Unit normal to the left of the travel direction, scaled to the half-width.
    nx, ny = -(by - ay) / length * half_width, (bx - ax) / length * half_width
    left = Segment(ax + nx, ay + ny, bx + nx, by + ny)
    right = Segment(ax - nx, ay - ny, bx - nx, by - ny)
    return (middle, left, right)
