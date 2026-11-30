"""Draw the robot's contact poses and torso in the top-down view."""

from PyQt6.QtCore import QRectF, Qt
from PyQt6.QtGui import QColor, QPen, QPolygonF

from footstep import stance_pose
from world import Box


LEFT = QColor("#59e3db")
RIGHT = QColor("#ff9581")
OUTLINE = QColor("#eaf4f3")
DARK = QColor("#142930")


def draw_box(painter, pixel, box, color, outline, style=Qt.PenStyle.SolidLine):
    painter.setPen(QPen(outline, 1.4, style))
    painter.setBrush(color)
    painter.drawPolygon(QPolygonF([pixel(*point) for point in box.corners()]))


def draw_footprint(painter, pixel, scale, robot, foot, left, color, outline):
    sole = Box(foot.x, foot.y, robot.foot_length, robot.foot_width, foot.yaw)
    draw_box(painter, pixel, sole, color, outline)
    if robot.foot_width * scale >= 11:
        point = pixel(foot.x, foot.y)
        painter.setPen(QPen(DARK))
        painter.drawText(QRectF(point.x() - 8, point.y() - 8, 16, 16),
                         Qt.AlignmentFlag.AlignCenter, "L" if left else "R")


def draw_planned_footprints(painter, pixel, scale, robot, plan, active=None):
    footprints = dict.fromkeys(
        (foot, left)
        for stance in plan
        for foot, left in ((stance.left, True), (stance.right, False))
    )
    for foot, left in footprints:
        outline = LEFT if left else RIGHT
        color = QColor(outline)
        color.setAlpha(140)
        draw_footprint(painter, pixel, scale, robot, foot, left, color, outline)
    if active is not None:
        color = LEFT if active.support_left else RIGHT
        draw_footprint(painter, pixel, scale, robot, active.support,
                       active.support_left, color, OUTLINE)


def draw_robot(painter, pixel, scale, robot, stance):
    x, y, yaw = stance_pose(stance)
    length, width = robot.body_length, robot.body_width
    if robot.clearance > 0:
        envelope = Box(x, y, length + robot.clearance * 2, width + robot.clearance * 2, yaw)
        draw_box(painter, pixel, envelope, Qt.BrushStyle.NoBrush, OUTLINE, Qt.PenStyle.DotLine)
    draw_box(painter, pixel, Box(x, y, length, width, yaw), DARK, OUTLINE)

    for foot, left, color in ((stance.left, True, LEFT), (stance.right, False, RIGHT)):
        outline = OUTLINE if left == stance.support_left else DARK
        draw_footprint(painter, pixel, scale, robot, foot, left, color, outline)
